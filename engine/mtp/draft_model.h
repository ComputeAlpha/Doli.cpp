#pragma once

// The Inkling 2 block drafter (spec 5.7): llama.cpp's DSpark format
// (general.architecture = dflash, Markov head with context state). Weights
// stay in the memory-mapped GGUF file. It has no embedding table or LM head
// of its own and uses the target model's.
//
// Semantics follow llama.cpp build 12779 (src/models/dflash.cpp,
// src/models/dspark.cpp, common/speculative.cpp, DSpark driver):
//
// Injection, for every committed position p, from the target features
// f = [f_0 .. f_3] (n_embd each; the target's layer-visit inputs listed in
// target_layers, the last entry n_slots meaning the final-norm output):
//   per layer: c = rms_norm(sum_k ctx_mix[k] f_k) * ctx_norm
//              K = rope(rms_norm_head(wk_ctx c) * k_ctx_norm, p), V = wv_ctx c
//   context state: f_rnn(p) = rms_norm(sum_k markov_ctx_mix[k] f_k) * markov_ctx_norm
//
// Draft block at positions pos0 .. pos0+B-1 (B <= block_size): row 0 is the
// last committed token (normed embedding), rows 1.. the mask embeddings.
// Three dense layers with non-causal attention over the injected context and
// the block; every row uses the anchor's sliding window. The target's LM head
// gives base logits; a gated low-rank recurrent Markov head adds a bias row
// by row, conditioned on the previous draft token and f_rnn(pos0-1):
//   joint = proj([state, w1[prev], hidden_i, f_rnn]) + b         (3R)
//   state = cand + sigmoid(j0) (state - cand), cand = tanh(j1)
//   logits_i = softcap(base_i + w2 tanh(j2) + w2_b);  prev = argmax
// Draft token i (1 <= i < B) is prev after row i.

#include <cstdint>
#include <vector>

#include "backend/cpu/ops.h"
#include "gguf/gguf.h"
#include "graph/inkling2_loop/model.h"

namespace doli::mtp {

struct DraftHParams {
  int n_layer = 0;     // 3
  int n_embd = 0;      // 2304, equal to the target's
  int n_head = 0;      // 24
  int n_head_kv = 0;   // 8
  int head_dim = 0;    // 128
  int n_ff = 0;        // 9216
  int n_swa = 0;       // 1025 (keys with anchor - pos < n_swa are visible)
  int block_size = 0;  // 8: anchor + up to 7 drafted tokens
  int rank = 0;        // Markov rank, 256
  float rope_base = 0;
  float rms_eps = 0;
  float logit_softcap = 0;
  std::vector<int> target_layers;  // layer visits whose input the drafter reads
  std::vector<bool> is_swa;

  int n_embd_kv() const { return n_head_kv * head_dim; }
  int n_features() const { return static_cast<int>(target_layers.size()); }
  int max_draft() const { return block_size - 1; }
};

struct DraftLayer {
  bool is_swa = false;
  const float* attn_norm = nullptr;
  cpu::Weight wq, wk, wv, wo;
  const float* q_norm = nullptr;  // [head_dim]
  const float* k_norm = nullptr;
  const float* ffn_norm = nullptr;
  cpu::Weight gate, up, down;
  // Context K/V from the target features.
  const float* ctx_mix = nullptr;  // [n_features]
  const float* ctx_norm = nullptr;
  cpu::Weight wk_ctx, wv_ctx;
  const float* k_ctx_norm = nullptr;  // [head_dim]
};

class DraftModel {
 public:
  // Binds and validates every tensor against the target model.
  static DraftModel load(const gguf::GgufFile& file, const inkling::Model& target);

  DraftHParams hp;
  const float* token_embd_norm = nullptr;  // anchor embedding norm
  const float* mask_embd = nullptr;        // [block_size - 1][n_embd]
  const float* output_norm = nullptr;
  std::vector<DraftLayer> layers;
  // Markov head.
  cpu::Weight markov_w1;  // [n_vocab rows of rank]
  cpu::Weight markov_w2;  // [rank -> n_vocab]
  const float* markov_w2_b = nullptr;
  cpu::Weight joint_proj;  // [2 n_embd + 2 rank -> 3 rank]
  const float* joint_proj_b = nullptr;
  const float* markov_ctx_mix = nullptr;  // [n_features]
  const float* markov_ctx_norm = nullptr;

  // Target layer visit -> feature index, -1 if not read. The visit
  // n_slots (one past the last layer visit) is the final-norm output.
  int feature_of_visit(int visit) const;

  // Bytes of weights a device holds for the drafter (excludes the shared
  // LM head and embeddings).
  std::size_t weight_bytes() const;
};

}  // namespace doli::mtp
