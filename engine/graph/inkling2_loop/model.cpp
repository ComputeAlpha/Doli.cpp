#include "graph/inkling2_loop/model.h"

#include <cmath>
#include <initializer_list>

#include "backend/cpu/quant.h"

namespace doli::inkling {

using gguf::GgmlType;

namespace {

class Binder {
 public:
  explicit Binder(const gguf::GgufFile& f) : f_(f) {}

  const gguf::TensorInfo& tensor(const std::string& name,
                                 std::initializer_list<std::int64_t> ne) const {
    const auto* t = f_.find_tensor(name);
    if (!t) throw ModelError("missing tensor " + name);
    std::size_t i = 0;
    for (const auto d : ne) {
      if (t->ne[i] != d) {
        throw ModelError("tensor " + name + " has dim " + std::to_string(i) + " = " +
                         std::to_string(t->ne[i]) + ", expected " + std::to_string(d));
      }
      ++i;
    }
    for (; i < 4; ++i) {
      if (t->ne[i] != 1) throw ModelError("tensor " + name + " has too many dimensions");
    }
    return *t;
  }

  bool has(const std::string& name) const { return f_.find_tensor(name) != nullptr; }

  const float* f32(const std::string& name, std::initializer_list<std::int64_t> ne) const {
    const auto& t = tensor(name, ne);
    if (t.type != GgmlType::F32) throw ModelError("tensor " + name + " is not F32");
    return reinterpret_cast<const float*>(t.data);
  }

  // 2D matrix [n_in, n_out], or 3D stacked experts [n_in, n_out, n_expert].
  cpu::Weight matrix(const std::string& name, std::int64_t n_in, std::int64_t n_out,
                     std::int64_t n_stack = 0) const {
    const auto& t = n_stack ? tensor(name, {n_in, n_out, n_stack}) : tensor(name, {n_in, n_out});
    if (!cpu::can_dequantize(t.type)) {
      throw ModelError("tensor " + name + " has unsupported type " +
                       std::string(gguf::type_traits(t.type).name));
    }
    cpu::Weight w;
    w.type = t.type;
    w.n_in = n_in;
    w.n_out = n_out;
    w.row_stride = cpu::row_bytes(t.type, n_in);
    w.data = t.data;
    return w;
  }

 private:
  const gguf::GgufFile& f_;
};

std::string blk(int il, const char* name) { return "blk." + std::to_string(il) + "." + name; }

int get_int(const gguf::GgufFile& f, const std::string& key) {
  return static_cast<int>(f.require_int("inkling2_loop." + key));
}

float get_float(const gguf::GgufFile& f, const std::string& key) {
  return static_cast<float>(f.require_float("inkling2_loop." + key));
}

int uniform_int_array(const gguf::GgufFile& f, const std::string& key, int n) {
  const auto& a = f.require_array("inkling2_loop." + key);
  const auto v = a.as_ints();
  if (!v || static_cast<int>(v->size()) != n)
    throw ModelError(key + ": expected " + std::to_string(n) + " values");
  for (auto x : *v) {
    if (x != (*v)[0]) throw ModelError(key + ": per-layer values differ (not supported)");
  }
  return static_cast<int>((*v)[0]);
}

}  // namespace

int Model::slot_layer(int slot) const {
  if (slot < hp.n_layer) return slot;
  return hp.loop_start + (slot - hp.n_layer) % hp.loop_len();
}

Model Model::load(const gguf::GgufFile& f) {
  if (f.require_string("general.architecture") != "inkling2_loop") {
    throw ModelError("not an inkling2_loop model");
  }
  Model m;
  HParams& hp = m.hp;
  hp.n_layer = get_int(f, "block_count");
  hp.n_embd = get_int(f, "embedding_length");
  hp.n_head = uniform_int_array(f, "attention.head_count", hp.n_layer);
  hp.n_head_kv = uniform_int_array(f, "attention.head_count_kv", hp.n_layer);
  hp.head_dim = get_int(f, "attention.key_length");
  if (get_int(f, "attention.value_length") != hp.head_dim)
    throw ModelError("K and V head sizes differ");
  hp.n_expert = get_int(f, "expert_count");
  hp.n_expert_used = get_int(f, "expert_used_count");
  hp.n_ff_exp = get_int(f, "expert_feed_forward_length");
  hp.n_vocab = get_int(f, "vocab_size_unpadded");
  hp.n_vocab_padded = get_int(f, "vocab_size");
  hp.n_swa = get_int(f, "attention.sliding_window");
  hp.n_rel = get_int(f, "attention.relative_length");
  hp.rel_extent = get_int(f, "attention.relative_extent");
  hp.n_conv = get_int(f, "shortconv.l_cache");
  hp.res_block = get_int(f, "attn_res.block_size");
  hp.loop_start = get_int(f, "loop.start");
  hp.loop_end = get_int(f, "loop.end");
  hp.loop_passes = get_int(f, "loop.count");
  hp.gate_rank = get_int(f, "loop.gate_rank");
  hp.rms_eps = get_float(f, "attention.layer_norm_rms_epsilon");
  hp.qk_clip = get_float(f, "attention.qk_clip");
  hp.rel_clip = get_float(f, "attention.relative_clip");
  hp.log_scale_floor = static_cast<float>(f.require_int("inkling2_loop.attention.log_scale_floor"));
  hp.log_scale_alpha = get_float(f, "attention.log_scale_alpha");
  hp.situ_beta = get_float(f, "activation.situ_beta");
  hp.situ_linear_beta = get_float(f, "activation.situ_linear_beta");
  if (auto s = f.get_float("inkling2_loop.expert_weights_scale"))
    hp.expert_weights_scale = static_cast<float>(*s);
  if (auto s = f.get_float("inkling2_loop.final_logit_softcapping"))
    hp.logit_softcap = static_cast<float>(*s);
  if (f.get_bool("inkling2_loop.loop.varying").value_or(false)) {
    throw ModelError("variable loop counts are not supported");
  }
  const auto pattern = f.require_array("inkling2_loop.attention.sliding_window_pattern").as_bools();
  if (!pattern || static_cast<int>(pattern->size()) != hp.n_layer)
    throw ModelError("bad sliding_window_pattern");
  hp.is_swa = *pattern;

  if (hp.n_head % hp.n_head_kv || hp.loop_passes < 2 || hp.loop_start <= 0 ||
      hp.loop_end <= hp.loop_start || hp.loop_end > hp.n_layer || hp.loop_start % hp.res_block ||
      hp.loop_end % hp.res_block || hp.n_vocab > hp.n_vocab_padded || hp.n_conv < 2) {
    throw ModelError("inconsistent hyperparameters");
  }

  const Binder b(f);
  const std::int64_t E = hp.n_embd, Hq = hp.n_head * hp.head_dim, Hkv = hp.n_embd_kv();

  m.token_embd = b.matrix("token_embd.weight", E, hp.n_vocab_padded);
  m.token_embd_norm = b.f32("token_embd_norm.weight", {E});
  m.output = b.matrix("output.weight", E, hp.n_vocab_padded);
  m.output.n_out = hp.n_vocab;  // padded rows are dropped after the LM head anyway
  m.output_norm = b.f32("output_norm.weight", {E});
  m.output_res_query = b.f32("output_res_query.weight", {E});

  m.layers.resize(static_cast<std::size_t>(hp.n_layer));
  for (int il = 0; il < hp.n_layer; ++il) {
    auto& L = m.layers[static_cast<std::size_t>(il)];
    L.is_swa = hp.is_swa[static_cast<std::size_t>(il)];
    const std::int64_t extent = L.is_swa ? hp.n_swa : hp.rel_extent;
    L.wq = b.matrix(blk(il, "attn_q.weight"), E, Hq);
    L.wk = b.matrix(blk(il, "attn_k.weight"), E, Hkv);
    L.wv = b.matrix(blk(il, "attn_v.weight"), E, Hkv);
    L.wo = b.matrix(blk(il, "attn_output.weight"), Hq, E);
    L.w_gate = b.matrix(blk(il, "attn_gate.weight"), E, Hq);
    L.w_rel = b.matrix(blk(il, "attn_rel.weight"), E, std::int64_t{hp.n_rel} * hp.n_head);
    L.w_sink = b.matrix(blk(il, "attn_sink_proj.weight"), E, hp.n_head);
    L.q_clip = b.f32(blk(il, "attn_q_clip.weight"), {hp.head_dim, hp.n_head});
    L.rel_bias = b.f32(blk(il, "attn_rel_bias.weight"), {hp.n_rel, extent});
    L.rel_clip = b.f32(blk(il, "attn_rel_clip.weight"), {hp.n_rel, hp.n_head});
    L.k_conv = b.f32(blk(il, "attn_k_conv.weight"), {hp.n_conv, Hkv});
    L.v_conv = b.f32(blk(il, "attn_v_conv.weight"), {hp.n_conv, Hkv});
    L.attn_post_conv = b.f32(blk(il, "attn_post_conv.weight"), {hp.n_conv, E});
    L.ffn_post_conv = b.f32(blk(il, "ffn_post_conv.weight"), {hp.n_conv, E});
    if (L.is_swa) {
      L.attn_norm = b.f32(blk(il, "attn_norm.weight"), {E});
    } else {
      L.q_inp_norm = b.f32(blk(il, "attn_q_inp_norm.weight"), {E});
      L.k_inp_norm = b.f32(blk(il, "attn_k_inp_norm.weight"), {E});
      L.v_inp_norm = b.f32(blk(il, "attn_v_inp_norm.weight"), {E});
      L.w_k_conv_proj =
          b.matrix(blk(il, "attn_k_conv_proj.weight"), E, std::int64_t{hp.n_conv} * hp.n_head_kv);
      L.w_v_conv_proj =
          b.matrix(blk(il, "attn_v_conv_proj.weight"), E, std::int64_t{hp.n_conv} * hp.n_head_kv);
    }
    if (il > 0) {
      L.attn_res_n_q = L.is_swa ? 1 : 3;
      L.attn_res_query = L.is_swa ? b.f32(blk(il, "attn_res_query.weight"), {E})
                                  : b.f32(blk(il, "attn_res_query.weight"), {E, 3});
    }
    L.ffn_res_query = b.f32(blk(il, "ffn_res_query.weight"), {E});
    L.ffn_norm = b.f32(blk(il, "ffn_norm.weight"), {E});
    L.router = b.matrix(blk(il, "ffn_gate_inp.weight"), E, hp.n_expert);
    if (L.router.type != GgmlType::F32) throw ModelError("router must be F32");
    if (b.has(blk(il, "exp_probs_b.bias")))
      L.expert_bias = b.f32(blk(il, "exp_probs_b.bias"), {hp.n_expert});
    L.gate_up_exps =
        b.matrix(blk(il, "ffn_gate_up_exps.weight"), E, 2 * std::int64_t{hp.n_ff_exp}, hp.n_expert);
    L.down_exps = b.matrix(blk(il, "ffn_down_exps.weight"), hp.n_ff_exp, E, hp.n_expert);
    if (b.has(blk(il, "ffn_gate_up_exps.scale"))) {
      L.gate_up_scale = b.f32(blk(il, "ffn_gate_up_exps.scale"), {hp.n_expert});
    }
    if (b.has(blk(il, "ffn_down_exps.scale"))) {
      L.down_scale = b.f32(blk(il, "ffn_down_exps.scale"), {hp.n_expert});
    }
  }

  static constexpr const char* kCtrl[4] = {"q", "k", "v", "ffn"};
  m.loop.resize(static_cast<std::size_t>(hp.loop_len()));
  for (int il = hp.loop_start; il < hp.loop_end; ++il) {
    auto& lw = m.loop[static_cast<std::size_t>(il - hp.loop_start)];
    lw.msg_query = b.f32(blk(il, "loop_msg_query.weight"), {E, 4});
    for (int c = 0; c < 4; ++c) {
      const std::string p = std::string("loop_") + kCtrl[c] + "_ctrl_";
      lw.ctrl_down[static_cast<std::size_t>(c)] =
          b.matrix(blk(il, (p + "down.weight").c_str()), 2 * E, hp.gate_rank);
      lw.ctrl_gain[static_cast<std::size_t>(c)] =
          b.matrix(blk(il, (p + "gain.weight").c_str()), hp.gate_rank, E);
      lw.ctrl_forget[static_cast<std::size_t>(c)] =
          b.matrix(blk(il, (p + "forget.weight").c_str()), hp.gate_rank, E);
    }
  }
  return m;
}

}  // namespace doli::inkling
