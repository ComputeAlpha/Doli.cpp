#include "graph/qwen4/model.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "backend/cpu/quant.h"
#include "graph/binder.h"

namespace doli::qwen4 {

namespace {

using Binder = graph::BasicBinder<ModelError>;

constexpr const char* kArch = "qwen4exp";

std::string key(const char* k) { return std::string(kArch) + "." + k; }
std::string blk(int il, const char* name) { return "blk." + std::to_string(il) + "." + name; }

int get_int(const gguf::GgufFile& f, const char* k) {
  return static_cast<int>(f.require_int(key(k)));
}

std::vector<std::int64_t> int_array(const gguf::GgufFile& f, const char* k) {
  const auto v = f.require_array(key(k)).as_ints();
  if (!v) throw ModelError(key(k) + ": not an integer array");
  return *v;
}

// One layer's weights apart from the n-gram path.
void bind_layer(const Binder& b, const HParams& hp, int il, bool recurrent, LayerWeights& L) {
  const std::int64_t E = hp.n_embd, HW = hp.hc_width(), R = hp.hc_rank;
  const std::int64_t D = hp.head_dim, H = hp.n_head, KV = hp.n_embd_kv();
  const std::int64_t I = hp.idx_dim, C = hp.ssm_channels(), V = hp.ssm_v();
  L.recurrent = recurrent;
  L.hc_attn_norm = b.f32(blk(il, "hc_attn_norm.weight"), {HW});
  L.hc_attn_down_inject = b.matrix(blk(il, "hc_attn_down_inject.weight"), HW, R + hp.hc);
  L.hc_attn_up = b.matrix(blk(il, "hc_attn_up.weight"), R, HW);
  L.hc_ffn_norm = b.f32(blk(il, "hc_ffn_norm.weight"), {HW});
  L.hc_ffn_down_inject = b.matrix(blk(il, "hc_ffn_down_inject.weight"), HW, R + hp.hc);
  L.hc_ffn_up = b.matrix(blk(il, "hc_ffn_up.weight"), R, HW);

  if (L.recurrent) {
    L.qkv_gate = b.matrix(blk(il, "attn_qkv_gate.weight"), E, C + V);
    L.ssm_conv1d = b.f32(blk(il, "ssm_conv1d.weight"), {hp.ssm_conv, C});
    L.ssm_dt_bias = b.f32(blk(il, "ssm_dt.bias"), {hp.ssm_v_heads});
    L.ssm_a = b.f32(blk(il, "ssm_a"), {hp.ssm_v_heads});
    L.ssm_beta_alpha = b.matrix(blk(il, "ssm_beta_alpha.weight"), E, 2 * hp.ssm_v_heads);
    L.ssm_norm = b.f32(blk(il, "ssm_norm.weight"), {hp.ssm_dim});
    L.ssm_out = b.matrix(blk(il, "ssm_out.weight"), V, E);
    for (int h = 0; h < hp.ssm_v_heads; ++h) {
      if (!(L.ssm_a[h] < 0.0f)) throw ModelError(blk(il, "ssm_a") + " must be negative (-exp(A_log))");
    }
  } else {
    L.wq = b.matrix(blk(il, "attn_q.weight"), E, H * 2 * D);
    L.wk = b.matrix(blk(il, "attn_k.weight"), E, KV);
    L.wv = b.matrix(blk(il, "attn_v.weight"), E, KV);
    L.wo = b.matrix(blk(il, "attn_output.weight"), H * D, E);
    L.q_norm = b.f32(blk(il, "attn_q_norm.weight"), {D});
    L.k_norm = b.f32(blk(il, "attn_k_norm.weight"), {D});
    L.idx_q = b.matrix(blk(il, "indexer.q_proj.weight"), E, hp.idx_head * I);
    L.idx_k = b.matrix(blk(il, "indexer.k_proj.weight"), E, I);
    L.idx_q_norm = b.f32(blk(il, "indexer.q_norm.weight"), {I});
    L.idx_k_norm = b.f32(blk(il, "indexer.k_norm.weight"), {I});
  }

  L.gate_inp = b.matrix(blk(il, "ffn_gate_inp.weight"), E, hp.n_expert);
  L.gate_exps = b.matrix(blk(il, "ffn_gate_exps.weight"), E, hp.n_ff_exp, hp.n_expert);
  L.up_exps = b.matrix(blk(il, "ffn_up_exps.weight"), E, hp.n_ff_exp, hp.n_expert);
  L.down_exps = b.matrix(blk(il, "ffn_down_exps.weight"), hp.n_ff_exp, E, hp.n_expert);
  L.gate_inp_shexp = b.f32(blk(il, "ffn_gate_inp_shexp.weight"), {E});
  L.gate_shexp = b.matrix(blk(il, "ffn_gate_shexp.weight"), E, hp.n_ff_shexp);
  L.up_shexp = b.matrix(blk(il, "ffn_up_shexp.weight"), E, hp.n_ff_shexp);
  L.down_shexp = b.matrix(blk(il, "ffn_down_shexp.weight"), hp.n_ff_shexp, E);
}

}  // namespace

const float* Model::own(const cpu::Weight& w) {
  auto buf = std::make_shared<std::vector<float>>(static_cast<std::size_t>(w.n_in * w.n_out));
  for (std::int64_t r = 0; r < w.n_out; ++r) {
    cpu::dequantize_row(w.type, w.row(r), buf->data() + r * w.n_in, w.n_in);
  }
  owned_.push_back(buf);
  return buf->data();
}

Model Model::load(const gguf::GgufFile& f) {
  if (f.require_string("general.architecture") != kArch) throw ModelError("not a qwen4exp model");
  Model m;
  HParams& hp = m.hp;
  hp.n_layer = get_int(f, "block_count");
  hp.n_embd = get_int(f, "embedding_length");
  hp.rms_eps = static_cast<float>(f.require_float(key("attention.layer_norm_rms_epsilon")));
  hp.hc = get_int(f, "hyper_connection.count");
  hp.hc_rank = get_int(f, "hyper_connection.low_rank");
  hp.n_head = get_int(f, "attention.head_count");
  hp.n_head_kv = get_int(f, "attention.head_count_kv");
  hp.head_dim = get_int(f, "attention.key_length");
  if (get_int(f, "attention.value_length") != hp.head_dim) throw ModelError("K and V head sizes differ");
  hp.n_rot = get_int(f, "rope.dimension_count");
  hp.rope_base = static_cast<float>(f.require_float(key("rope.freq_base")));
  {
    const auto s = int_array(f, "rope.dimension_sections");
    if (s.size() < 3 || s.size() > 4) throw ModelError("rope.dimension_sections: expected 3 or 4 values");
    for (std::size_t i = 0; i < s.size(); ++i) hp.rope_sections[i] = static_cast<int>(s[i]);
    if (2 * (hp.rope_sections[0] + hp.rope_sections[1] + hp.rope_sections[2] + hp.rope_sections[3]) >
        hp.n_rot)
      throw ModelError("rope sections exceed the rotated dimensions");
  }
  hp.idx_head = get_int(f, "attention.indexer.head_count");
  hp.idx_dim = get_int(f, "attention.indexer.key_length");
  hp.idx_top_k = get_int(f, "attention.indexer.top_k");
  hp.ssm_conv = get_int(f, "ssm.conv_kernel");
  hp.ssm_dim = get_int(f, "ssm.state_size");
  hp.ssm_k_heads = get_int(f, "ssm.group_count");
  hp.ssm_v_heads = get_int(f, "ssm.time_step_rank");
  if (get_int(f, "ssm.inner_size") != hp.ssm_v()) throw ModelError("ssm.inner_size mismatch");
  if (hp.ssm_v_heads % hp.ssm_k_heads != 0) throw ModelError("value heads not a multiple of key heads");
  hp.n_expert = get_int(f, "expert_count");
  hp.n_expert_used = get_int(f, "expert_used_count");
  hp.n_ff_exp = get_int(f, "expert_feed_forward_length");
  hp.n_ff_shexp = get_int(f, "expert_shared_feed_forward_length");

  {
    const auto* a = f.get_array(key("attention.recurrent_layers"));
    const auto v = a ? a->as_bools() : std::nullopt;
    if (!v || static_cast<int>(v->size()) != hp.n_layer)
      throw ModelError("attention.recurrent_layers: expected one flag per layer");
    hp.is_recurrent = *v;
  }
  {
    const auto r = int_array(f, "attention.compress_ratios");
    if (static_cast<int>(r.size()) != hp.n_layer) throw ModelError("compress_ratios: one per layer");
    for (int il = 0; il < hp.n_layer; ++il) {
      const bool qsa = !hp.is_recurrent[static_cast<std::size_t>(il)];
      if (!qsa && r[static_cast<std::size_t>(il)] != 0) throw ModelError("compress ratio on a GDN layer");
      if (!qsa) continue;
      if (r[static_cast<std::size_t>(il)] <= 1) throw ModelError("QSA layer without a block size");
      if (hp.kpool && r[static_cast<std::size_t>(il)] != hp.kpool)
        throw ModelError("QSA layers must share one block size");
      hp.kpool = static_cast<int>(r[static_cast<std::size_t>(il)]);
    }
    if (hp.kpool == 0 || hp.idx_top_k % hp.kpool != 0) throw ModelError("bad indexer block size");
  }

  // N-gram embeddings.
  {
    const auto layers = int_array(f, "ple.layers");
    if (layers.size() != 1) throw ModelError("exactly one n-gram (PLE) layer is supported");
    hp.ple_layer = static_cast<int>(layers[0]);
    if (hp.ple_layer < 0 || hp.ple_layer >= hp.n_layer ||
        !hp.is_recurrent[static_cast<std::size_t>(hp.ple_layer)])
      throw ModelError("the n-gram layer must be a GDN layer");
    hp.ple_ngram = get_int(f, "ple.ngram_size");
    hp.ple_heads_per_ngram = get_int(f, "ple.heads_per_ngram");
    hp.ple_conv_kernel = get_int(f, "ple.conv_kernel");
    hp.ple_eos = static_cast<std::int32_t>(f.require_int(key("ple.eos_token_id")));
    hp.ple_image = static_cast<std::int32_t>(f.get_int(key("ple.image_token_id")).value_or(0));
    if (hp.ple_image == 0) hp.ple_image = hp.ple_eos;
    hp.ple_head_dim = get_int(f, "embedding_length_per_layer_input");
    if (hp.ple_ngram < 2 || hp.ple_ngram > kMaxNgram) throw ModelError("n-gram size out of range");
    const auto mult = int_array(f, "ple.layer_multipliers");
    const auto off = int_array(f, "ple.head_offsets");
    const auto voc = int_array(f, "ple.head_vocab_sizes");
    const auto nh = static_cast<std::size_t>(hp.n_ple_heads());
    if (mult.size() < static_cast<std::size_t>(hp.ple_ngram) || off.size() < nh || voc.size() < nh)
      throw ModelError("n-gram hash constants are short");
    for (int i = 0; i < hp.ple_ngram; ++i)
      hp.ple_multipliers.push_back(static_cast<std::uint64_t>(mult[static_cast<std::size_t>(i)]));
    for (std::size_t h = 0; h < nh; ++h) {
      if (voc[h] <= 0 || off[h] < 0 || off[h] + voc[h] > INT32_MAX)
        throw ModelError("n-gram head range does not fit an int32 row index");
      hp.ple_offsets.push_back(static_cast<std::uint32_t>(off[h]));
      hp.ple_vocab.push_back(static_cast<std::uint32_t>(voc[h]));
    }
  }

  const Binder b(f);
  const std::int64_t E = hp.n_embd, HW = hp.hc_width(), R = hp.hc_rank;
  {
    const auto* t = f.find_tensor("token_embd.weight");
    if (!t) throw ModelError("missing tensor token_embd.weight");
    hp.n_vocab = static_cast<int>(t->ne[1]);
  }
  m.tok_embd = b.matrix("token_embd.weight", E, hp.n_vocab);
  m.output = b.matrix("output.weight", E, hp.n_vocab);
  m.out_hc_norm = b.f32("output_hc_norm.weight", {HW});
  m.out_hc_down = b.matrix("output_hc_down.weight", HW, R);
  m.out_hc_up = b.matrix("output_hc_up.weight", R, HW);
  {
    std::int64_t rows = 0;
    for (std::size_t h = 0; h < hp.ple_offsets.size(); ++h)
      rows = std::max<std::int64_t>(rows, std::int64_t{hp.ple_offsets[h]} + hp.ple_vocab[h]);
    const auto* t = f.find_tensor("per_layer_token_embd.weight");
    if (!t) throw ModelError("missing tensor per_layer_token_embd.weight");
    if (t->ne[1] < rows) throw ModelError("n-gram table has too few rows for the hash ranges");
    if (b.has("per_layer_token_embd.scale"))
      throw ModelError("scaled (FP8) n-gram tables are not supported");
    m.ple_table = b.matrix("per_layer_token_embd.weight", hp.ple_head_dim, t->ne[1]);
  }

  m.layers.resize(static_cast<std::size_t>(hp.n_layer));
  for (int il = 0; il < hp.n_layer; ++il) {
    LayerWeights& L = m.layers[static_cast<std::size_t>(il)];
    bind_layer(b, hp, il, hp.is_recurrent[static_cast<std::size_t>(il)], L);
    if (il == hp.ple_layer) {
      L.ple_key = b.matrix(blk(il, "ple_key.weight"), hp.ple_width(), HW);
      L.ple_value = b.matrix(blk(il, "ple_value.weight"), hp.ple_width(), E);
      L.ple_norm_key = b.f32(blk(il, "ple_norm_key.weight"), {HW});
      L.ple_norm_query = b.f32(blk(il, "ple_norm_query.weight"), {HW});
      L.ple_norm_conv = b.f32(blk(il, "ple_norm_conv.weight"), {HW});
      L.ple_conv1d = m.own(b.matrix(blk(il, "ple_conv1d.weight"), hp.ple_conv_kernel, HW));
    }
  }
  return m;
}

MtpWeights MtpWeights::load(const gguf::GgufFile& f, const HParams& hp) {
  if (f.require_string("general.architecture") != kArch) throw ModelError("MTP sidecar: not a qwen4exp file");
  const int blocks = get_int(f, "block_count");
  if (f.get_int(key("nextn_predict_layers")).value_or(0) != 1 || blocks != hp.n_layer + 1)
    throw ModelError("MTP sidecar: expected one MTP block after the trunk's layers");
  auto same = [&](const char* k, int v) {
    if (get_int(f, k) != v) throw ModelError(std::string("MTP sidecar: ") + k + " differs from the model's");
  };
  same("embedding_length", hp.n_embd);
  same("hyper_connection.count", hp.hc);
  same("hyper_connection.low_rank", hp.hc_rank);
  same("attention.head_count", hp.n_head);
  same("attention.head_count_kv", hp.n_head_kv);
  same("attention.key_length", hp.head_dim);
  same("attention.indexer.head_count", hp.idx_head);
  same("attention.indexer.key_length", hp.idx_dim);
  same("attention.indexer.top_k", hp.idx_top_k);
  same("expert_count", hp.n_expert);
  same("expert_used_count", hp.n_expert_used);
  same("expert_feed_forward_length", hp.n_ff_exp);
  same("expert_shared_feed_forward_length", hp.n_ff_shexp);
  {
    const auto r = int_array(f, "attention.compress_ratios");
    if (static_cast<int>(r.size()) != blocks || r.back() != hp.kpool)
      throw ModelError("MTP sidecar: the block's indexer block size differs from the model's");
  }
  const Binder b(f);
  const int il = hp.n_layer;
  const std::int64_t E = hp.n_embd, HW = hp.hc_width(), R = hp.hc_rank;
  MtpWeights w;
  bind_layer(b, hp, il, false, w.layer);
  w.eh_proj = b.matrix(blk(il, "nextn.eh_proj.weight"), 2 * E, E);
  w.enorm = b.f32(blk(il, "nextn.enorm.weight"), {E});
  w.hnorm = b.f32(blk(il, "nextn.hnorm.weight"), {HW});
  w.hc_head_norm = b.f32(blk(il, "nextn.hc_head_norm.weight"), {HW});
  w.hc_head_down = b.matrix(blk(il, "nextn.hc_head_down.weight"), HW, R);
  w.hc_head_up = b.matrix(blk(il, "nextn.hc_head_up.weight"), R, HW);
  return w;
}

}  // namespace doli::qwen4
