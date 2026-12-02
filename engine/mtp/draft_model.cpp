#include "mtp/draft_model.h"

#include <string>

#include "graph/inkling2_loop/binder.h"

namespace doli::mtp {

using inkling::ModelError;

namespace {

std::string blk(int il, const char* name) { return "blk." + std::to_string(il) + "." + name; }

int get_int(const gguf::GgufFile& f, const std::string& key) {
  return static_cast<int>(f.require_int("dflash." + key));
}

std::size_t bytes_of(const cpu::Weight& w) {
  return w.row_stride * static_cast<std::size_t>(w.n_out);
}

}  // namespace

int DraftModel::feature_of_visit(int visit) const {
  for (int k = 0; k < hp.n_features(); ++k) {
    if (hp.target_layers[static_cast<std::size_t>(k)] == visit) return k;
  }
  return -1;
}

std::size_t DraftModel::weight_bytes() const {
  std::size_t b = bytes_of(markov_w1) + bytes_of(markov_w2) + bytes_of(joint_proj);
  for (const auto& L : layers) {
    for (const auto* w :
         {&L.wq, &L.wk, &L.wv, &L.wo, &L.gate, &L.up, &L.down, &L.wk_ctx, &L.wv_ctx})
      b += bytes_of(*w);
  }
  // Norms, mixes, biases and mask rows: well under 1 MiB.
  return b + (std::size_t{1} << 20);
}

DraftModel DraftModel::load(const gguf::GgufFile& f, const inkling::Model& target) {
  if (f.require_string("general.architecture") != "dflash")
    throw ModelError("not a DSpark/DFlash drafter (general.architecture != dflash)");
  if (!f.get_bool("dflash.has_markov_context").value_or(false))
    throw ModelError("drafter without Markov context state is not supported");
  if (f.get_bool("dflash.sample_from_anchor").value_or(true))
    throw ModelError("drafter with sample_from_anchor is not supported");
  if (f.get_bool("dflash.has_confidence_head").value_or(false))
    throw ModelError("drafter with a confidence head is not supported");
  if (f.find_tensor("d2t") || f.find_tensor("output.weight") || f.find_tensor("token_embd.weight"))
    throw ModelError("drafter with its own vocabulary or head is not supported");
  if (f.find_tensor("fc.weight")) throw ModelError("drafter with a shared fc is not supported");

  DraftModel m;
  DraftHParams& hp = m.hp;
  const auto& th = target.hp;
  hp.n_layer = get_int(f, "block_count");
  hp.n_embd = get_int(f, "embedding_length");
  hp.n_head = get_int(f, "attention.head_count");
  hp.n_head_kv = get_int(f, "attention.head_count_kv");
  hp.head_dim = get_int(f, "attention.key_length");
  if (get_int(f, "attention.value_length") != hp.head_dim)
    throw ModelError("drafter K and V head sizes differ");
  if (get_int(f, "rope.dimension_count") != hp.head_dim)
    throw ModelError("drafter partial RoPE is not supported");
  hp.n_ff = get_int(f, "feed_forward_length");
  hp.n_swa = get_int(f, "attention.sliding_window");
  hp.block_size = get_int(f, "block_size");
  hp.rope_base = static_cast<float>(f.require_float("dflash.rope.freq_base"));
  hp.rms_eps = static_cast<float>(f.require_float("dflash.attention.layer_norm_rms_epsilon"));
  hp.logit_softcap =
      static_cast<float>(f.get_float("dflash.final_logit_softcapping").value_or(0.0));
  if (f.get_float("dflash.embedding_scale") || f.get_float("dflash.attention.scale") ||
      f.get_float("dflash.logit_scale"))
    throw ModelError("drafter embedding/attention/logit scales are not supported");
  if (auto act = f.get_string("dflash.hidden_act"); act && *act != "silu")
    throw ModelError("drafter activation is not SiLU");

  const auto pattern = f.require_array("dflash.attention.sliding_window_pattern").as_bools();
  if (!pattern || static_cast<int>(pattern->size()) != hp.n_layer)
    throw ModelError("drafter: bad sliding_window_pattern");
  hp.is_swa = *pattern;
  const auto targets = f.require_array("dflash.target_layers").as_ints();
  if (!targets || targets->empty()) throw ModelError("drafter: no target_layers");
  for (auto v : *targets) {
    if (v < 0 || v > th.n_slots()) throw ModelError("drafter: target layer out of range");
    hp.target_layers.push_back(static_cast<int>(v));
  }
  for (std::size_t i = 1; i < hp.target_layers.size(); ++i) {
    if (hp.target_layers[i] <= hp.target_layers[i - 1])
      throw ModelError("drafter: target_layers must ascend");
  }

  if (hp.n_embd != th.n_embd || hp.head_dim <= 0 || hp.n_head % hp.n_head_kv || hp.block_size < 2 ||
      hp.n_swa <= 0) {
    throw ModelError("drafter hyperparameters do not fit the target model");
  }

  const inkling::Binder b(f);
  const std::int64_t E = hp.n_embd, Hq = std::int64_t{hp.n_head} * hp.head_dim,
                     Hkv = hp.n_embd_kv(), D = hp.head_dim, NF = hp.n_features();
  const std::int64_t V = th.n_vocab;

  m.token_embd_norm = b.f32("token_embd_norm.weight", {E});
  m.mask_embd = b.f32("mask_embd.weight", {E, hp.block_size - 1});
  m.output_norm = b.f32("output_norm.weight", {E});

  const auto* w1t = f.find_tensor("markov_w1.weight");
  if (!w1t) throw ModelError("drafter: missing markov_w1.weight");
  hp.rank = static_cast<int>(w1t->ne[0]);
  const std::int64_t R = hp.rank;
  m.markov_w1 = b.matrix("markov_w1.weight", R, V);
  m.markov_w2 = b.matrix("markov_w2.weight", R, V);
  if (b.has("markov_w2.bias")) m.markov_w2_b = b.f32("markov_w2.bias", {V});
  if (b.has("markov_w2.scale")) throw ModelError("drafter: markov_w2 scale is not supported");
  m.joint_proj = b.matrix("joint_proj.weight", 2 * E + 2 * R, 3 * R);
  m.joint_proj_b = b.f32("joint_proj.bias", {3 * R});
  m.markov_ctx_mix = b.f32("markov_ctx_mix.weight", {NF});
  m.markov_ctx_norm = b.f32("markov_ctx_norm.weight", {E});

  m.layers.resize(static_cast<std::size_t>(hp.n_layer));
  for (int il = 0; il < hp.n_layer; ++il) {
    auto& L = m.layers[static_cast<std::size_t>(il)];
    L.is_swa = hp.is_swa[static_cast<std::size_t>(il)];
    L.attn_norm = b.f32(blk(il, "attn_norm.weight"), {E});
    L.wq = b.matrix(blk(il, "attn_q.weight"), E, Hq);
    L.wk = b.matrix(blk(il, "attn_k.weight"), E, Hkv);
    L.wv = b.matrix(blk(il, "attn_v.weight"), E, Hkv);
    L.wo = b.matrix(blk(il, "attn_output.weight"), Hq, E);
    L.q_norm = b.f32(blk(il, "attn_q_norm.weight"), {D});
    L.k_norm = b.f32(blk(il, "attn_k_norm.weight"), {D});
    L.ffn_norm = b.f32(blk(il, "ffn_norm.weight"), {E});
    L.gate = b.matrix(blk(il, "ffn_gate.weight"), E, hp.n_ff);
    L.up = b.matrix(blk(il, "ffn_up.weight"), E, hp.n_ff);
    L.down = b.matrix(blk(il, "ffn_down.weight"), hp.n_ff, E);
    L.ctx_mix = b.f32(blk(il, "ctx_mix.weight"), {NF});
    L.ctx_norm = b.f32(blk(il, "ctx_norm.weight"), {E});
    L.wk_ctx = b.matrix(blk(il, "attn_k_ctx.weight"), E, Hkv);
    L.wv_ctx = b.matrix(blk(il, "attn_v_ctx.weight"), E, Hkv);
    L.k_ctx_norm = b.f32(blk(il, "attn_k_ctx_norm.weight"), {D});
    for (const char* opt : {"attn_post_norm.weight", "ffn_post_norm.weight", "attn_sinks.weight",
                            "layer_out_scale.weight", "rope_freqs.weight"}) {
      if (b.has(blk(il, opt))) throw ModelError(std::string("drafter: unsupported tensor ") + opt);
    }
  }
  return m;
}

}  // namespace doli::mtp
