#pragma once

// Inkling 2 Mini (GGUF architecture inkling2_loop): hyperparameters and
// weight bindings. Weights stay in the memory-mapped GGUF file.
//
// Forward-pass semantics follow llama.cpp build 12779
// (src/models/inkling2.cpp, src/models/inkling2-loop.cpp); see
// docs/reports/m1.1-cpu-reference.md for the written-out description.

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "backend/cpu/ops.h"
#include "gguf/gguf.h"

namespace doli::inkling {

class ModelError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

struct HParams {
  int n_layer = 0;         // physical layers (24)
  int n_embd = 0;          // 2304
  int n_head = 0;          // 24
  int n_head_kv = 0;       // 8
  int head_dim = 0;        // 128
  int n_expert = 0;        // 128
  int n_expert_used = 0;   // 8
  int n_ff_exp = 0;        // 1152
  int n_vocab = 0;         // unpadded (200058)
  int n_vocab_padded = 0;  // 201024
  int n_swa = 0;           // 1024
  int n_rel = 0;           // 16
  int rel_extent = 0;      // 1024
  int n_conv = 0;          // 4
  int res_block = 0;       // 6
  int loop_start = 0;      // 6
  int loop_end = 0;        // 18 (exclusive)
  int loop_passes = 0;     // 3
  int gate_rank = 0;       // 64
  float rms_eps = 0;
  float qk_clip = 0;
  float rel_clip = 0;
  float log_scale_floor = 0;
  float log_scale_alpha = 0;
  float situ_beta = 0;
  float situ_linear_beta = 0;
  float expert_weights_scale = 1;
  float logit_softcap = 0;
  std::vector<bool> is_swa;  // per physical layer

  int n_embd_kv() const { return n_head_kv * head_dim; }
  int loop_len() const { return loop_end - loop_start; }
  // Cache slots: one per layer evaluation (48 for Inkling 2 Mini).
  int n_slots() const { return n_layer + (loop_passes - 1) * loop_len(); }
  // Conv-state channels per slot: K, V, attention output, FFN output.
  int n_conv_channels() const { return 2 * n_embd_kv() + 2 * n_embd; }
};

struct LayerWeights {
  bool is_swa = true;
  // Attention.
  cpu::Weight wq, wk, wv, wo, w_gate, w_rel, w_sink;
  cpu::Weight w_k_conv_proj, w_v_conv_proj;  // global layers only
  const float* q_clip = nullptr;             // [n_head][head_dim]
  const float* rel_bias = nullptr;           // [extent][n_rel]
  const float* rel_clip = nullptr;           // [n_head][n_rel]
  const float* k_conv = nullptr;             // [n_embd_kv][n_conv]
  const float* v_conv = nullptr;
  const float* attn_post_conv = nullptr;  // [n_embd][n_conv]
  const float* ffn_post_conv = nullptr;
  const float* attn_norm = nullptr;   // SWA layers
  const float* q_inp_norm = nullptr;  // global layers
  const float* k_inp_norm = nullptr;
  const float* v_inp_norm = nullptr;
  // Depth mixing ("block attention residuals").
  const float* attn_res_query = nullptr;  // [n_q][n_embd], n_q = 1 (SWA) or 3; null for layer 0
  int attn_res_n_q = 0;
  const float* ffn_res_query = nullptr;  // [n_embd]
  // MoE.
  const float* ffn_norm = nullptr;
  cpu::Weight router;                    // F32 [n_embd -> n_expert]
  const float* expert_bias = nullptr;    // [n_expert], selection only
  cpu::Weight gate_up_exps;              // per expert: [n_embd -> 2 n_ff]
  cpu::Weight down_exps;                 // per expert: [n_ff -> n_embd]
  const float* gate_up_scale = nullptr;  // [n_expert] or null
  const float* down_scale = nullptr;

  // View of one expert's matrix inside a stacked 3D tensor.
  static cpu::Weight expert(const cpu::Weight& stacked, int e) {
    cpu::Weight w = stacked;
    w.data = stacked.data + static_cast<std::size_t>(e) * static_cast<std::size_t>(stacked.n_out) *
                                stacked.row_stride;
    return w;
  }
};

// Cross-pass controller of a looped layer (passes 2 and 3).
struct LoopWeights {
  const float* msg_query = nullptr;        // [4][n_embd]: Q, K, V, FFN messages
  std::array<cpu::Weight, 4> ctrl_down;    // [2 n_embd -> rank]
  std::array<cpu::Weight, 4> ctrl_gain;    // [rank -> n_embd]
  std::array<cpu::Weight, 4> ctrl_forget;  // [rank -> n_embd]
};

class Model {
 public:
  // Binds and validates every tensor. The file must outlive the model.
  static Model load(const gguf::GgufFile& file);

  HParams hp;
  cpu::Weight token_embd;  // Q8_0 [n_embd x n_vocab_padded]
  const float* token_embd_norm = nullptr;
  cpu::Weight output;  // LM head, restricted to the unpadded vocabulary
  const float* output_norm = nullptr;
  const float* output_res_query = nullptr;
  std::vector<LayerWeights> layers;  // physical
  std::vector<LoopWeights> loop;     // layers loop_start .. loop_end-1

  // Physical layer evaluated in cache slot `slot`.
  int slot_layer(int slot) const;
};

}  // namespace doli::inkling
