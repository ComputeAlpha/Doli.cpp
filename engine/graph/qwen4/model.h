#pragma once

// Qwen4-35B-A3B (GGUF architecture qwen4exp): hyperparameters and weight
// bindings. Weights stay in the memory-mapped GGUF file; the few small
// tensors stored in BF16 that the forward pass reads elementwise are
// converted to f32 at load.
//
// Forward-pass semantics follow llama.cpp build 13415
// (src/models/qwen4exp.cpp, src/models/delta-net-base.cpp, ggml-cpu ops);
// spec qwen4 section 3 and docs/reports/q1-cpu-reference.md describe them.

#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "backend/cpu/ops.h"
#include "gguf/gguf.h"

namespace doli::qwen4 {

class ModelError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

inline constexpr int kMaxNgram = 8;  // longest n-gram the hash supports

struct HParams {
  int n_layer = 0;   // 40
  int n_embd = 0;    // 2048
  int n_vocab = 0;   // 248320 (padded)
  float rms_eps = 0;

  // Hyper-connections: hc residual streams of n_embd, bottleneck hc_rank.
  int hc = 0;        // 4
  int hc_rank = 0;   // 256

  // QSA layers (full attention with a block indexer).
  int n_head = 0;     // 16
  int n_head_kv = 0;  // 2
  int head_dim = 0;   // 256
  int n_rot = 0;      // 64 rotated dimensions per head
  std::array<int, 4> rope_sections{};  // [11, 11, 10, 0] pairs for t, h, w, e
  float rope_base = 0;                 // 1e7
  int idx_head = 0;   // 4 indexer query heads
  int idx_dim = 0;    // 128
  int idx_top_k = 0;  // 2048 tokens
  int kpool = 0;      // 4 tokens per indexer block

  // Gated DeltaNet layers.
  int ssm_conv = 0;     // 4
  int ssm_dim = 0;      // 128 per head (state size)
  int ssm_k_heads = 0;  // 16 query/key heads
  int ssm_v_heads = 0;  // 32 value heads
  std::vector<bool> is_recurrent;  // per layer

  // MoE.
  int n_expert = 0;       // 256
  int n_expert_used = 0;  // 8
  int n_ff_exp = 0;       // 512
  int n_ff_shexp = 0;     // 512

  // N-gram (PLE) embeddings, read at one layer.
  int ple_layer = -1;            // 1
  int ple_ngram = 0;             // 3
  int ple_heads_per_ngram = 0;   // 8
  int ple_conv_kernel = 0;       // 4
  int ple_head_dim = 0;          // 128
  std::int32_t ple_eos = -1;     // 248044: resets the n-gram window
  std::int32_t ple_image = -1;   // 248056: stands in for image positions
  std::vector<std::uint64_t> ple_multipliers;  // [ple_ngram]
  std::vector<std::uint32_t> ple_offsets;      // [n_ple_heads()]
  std::vector<std::uint32_t> ple_vocab;        // [n_ple_heads()]

  int n_ple_heads() const { return (ple_ngram - 1) * ple_heads_per_ngram; }
  int ple_width() const { return n_ple_heads() * ple_head_dim; }  // 2048
  int ple_hist() const { return (ple_conv_kernel - 1) * ple_ngram; }  // 9
  int hc_width() const { return hc * n_embd; }                        // 8192
  int ssm_qk() const { return ssm_k_heads * ssm_dim; }                // 2048
  int ssm_v() const { return ssm_v_heads * ssm_dim; }                 // 4096
  int ssm_channels() const { return 2 * ssm_qk() + ssm_v(); }         // 8192
  int n_embd_kv() const { return n_head_kv * head_dim; }              // 512
};

struct LayerWeights {
  bool recurrent = true;

  // Hyper-connection mixers before the token mixer (attn) and the MoE (ffn).
  const float* hc_attn_norm = nullptr;  // [hc][n_embd]
  cpu::Weight hc_attn_down_inject;      // hc_width -> hc_rank + hc
  cpu::Weight hc_attn_up;               // hc_rank -> hc_width
  const float* hc_ffn_norm = nullptr;
  cpu::Weight hc_ffn_down_inject, hc_ffn_up;

  // Gated DeltaNet.
  cpu::Weight qkv_gate;                  // n_embd -> ssm_channels + ssm_v (q|k|v, then z)
  const float* ssm_conv1d = nullptr;     // [ssm_channels][ssm_conv]
  const float* ssm_dt_bias = nullptr;    // [ssm_v_heads]
  const float* ssm_a = nullptr;          // [ssm_v_heads], -exp(A_log)
  cpu::Weight ssm_beta_alpha;            // n_embd -> 2 * ssm_v_heads (beta, then alpha)
  const float* ssm_norm = nullptr;       // [ssm_dim]
  cpu::Weight ssm_out;                   // ssm_v -> n_embd

  // QSA attention.
  cpu::Weight wq;  // n_embd -> n_head * 2 * head_dim, query and gate interleaved per head
  cpu::Weight wk, wv;  // n_embd -> n_embd_kv
  cpu::Weight wo;      // n_head * head_dim -> n_embd
  const float* q_norm = nullptr;  // [head_dim]
  const float* k_norm = nullptr;
  cpu::Weight idx_q;  // n_embd -> idx_head * idx_dim
  cpu::Weight idx_k;  // n_embd -> idx_dim
  const float* idx_q_norm = nullptr;  // [idx_dim]
  const float* idx_k_norm = nullptr;

  // N-gram embeddings (ple_layer only).
  cpu::Weight ple_key;    // ple_width -> hc_width
  cpu::Weight ple_value;  // ple_width -> n_embd
  const float* ple_norm_key = nullptr;    // [hc][n_embd]
  const float* ple_norm_query = nullptr;  // [hc][n_embd]
  const float* ple_norm_conv = nullptr;   // [hc][n_embd]
  const float* ple_conv1d = nullptr;      // [hc_width][ple_conv_kernel] (converted from BF16)

  // MoE.
  cpu::Weight gate_inp;  // n_embd -> n_expert (F32)
  cpu::Weight gate_exps, up_exps;  // [n_expert] x (n_embd -> n_ff_exp)
  cpu::Weight down_exps;           // [n_expert] x (n_ff_exp -> n_embd)
  const float* gate_inp_shexp = nullptr;  // [n_embd]
  cpu::Weight gate_shexp, up_shexp, down_shexp;

  // One expert's matrix out of a stacked [n_expert] tensor.
  static cpu::Weight expert(const cpu::Weight& stacked, int e) {
    cpu::Weight w = stacked;
    w.data = stacked.data + static_cast<std::size_t>(e) * static_cast<std::size_t>(stacked.n_out) *
                                stacked.row_stride;
    return w;
  }
};

// The multi-token prediction block (spec qwen4 8.4), from the sidecar GGUF
// (`mtp-*.gguf`, block n_layer): one QSA layer with a 256-expert MoE, fed by
// eh_proj([rms(embedding(x_p)); rms(h_{p-1})]) per hyper-connection stream,
// where h is the trunk's residual after its last layer (all streams, before
// the final mixer). Its own mixer (hc_head_*) replaces the final one; the LM
// head and token embeddings are the main model's
// (mtp_use_dedicated_embeddings = false). llama.cpp: qwen4exp graph_mtp.
struct MtpWeights {
  LayerWeights layer;          // a QSA layer
  cpu::Weight eh_proj;         // 2 n_embd -> n_embd, applied per stream
  const float* enorm = nullptr;         // [n_embd]
  const float* hnorm = nullptr;         // [hc][n_embd]
  const float* hc_head_norm = nullptr;  // [hc][n_embd]
  cpu::Weight hc_head_down;             // hc_width -> hc_rank
  cpu::Weight hc_head_up;               // hc_rank -> hc_width

  // Binds the block from the sidecar; its hyperparameters must match the
  // trunk's. `file` must outlive the result.
  static MtpWeights load(const gguf::GgufFile& file, const HParams& trunk);
};

struct Model {
  HParams hp;
  cpu::Weight tok_embd;  // n_embd x n_vocab
  cpu::Weight output;    // n_embd -> n_vocab
  // Final mixer (replaces the output norm).
  const float* out_hc_norm = nullptr;  // [hc][n_embd]
  cpu::Weight out_hc_down;             // hc_width -> hc_rank
  cpu::Weight out_hc_up;               // hc_rank -> hc_width
  // N-gram table: rows of ple_head_dim values (IQ4_NL in the published files).
  cpu::Weight ple_table;
  std::vector<LayerWeights> layers;

  static Model load(const gguf::GgufFile& file);

 private:
  // f32 copies of small BF16 tensors (stable addresses).
  std::vector<std::shared_ptr<std::vector<float>>> owned_;
  const float* own(const cpu::Weight& w);
};

}  // namespace doli::qwen4
