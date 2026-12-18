#pragma once

// CPU reference forward pass for Qwen4-35B-A3B (spec qwen4 14, Q1): f32
// activations, weights dequantized on the fly, FP16 K/V rows and indexer
// keys (the precision of the oracle's cache), f32 recurrent state. Single
// sequence. This is the correctness reference the CUDA kernels are compared
// against (main spec 5.9); it is not built for speed.

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "backend/cpu/thread_pool.h"
#include "graph/qwen4/model.h"
#include "graph/qwen4/positions.h"
#include "graph/session.h"

namespace doli::qwen4 {

class CpuSession final : public graph::Session {
 public:
  struct Options {
    std::int64_t max_ctx = 8192;  // K/V cache length
    int ubatch = 512;             // tokens per forward chunk during prefill
    // Debug: round each matmul's activations as ggml's CPU backend does
    // (to its vec_dot_type: Q8_0, Q8_K, BF16 or F16) and attention queries
    // to F16, so a forward pass can be compared with llama.cpp's CPU one
    // tensor by tensor. Off: exact f32 activations (the reference).
    bool ggml_rounding = false;
  };

  // Optional per-stage hook for debugging: (stage, layer, data, n_tokens, width).
  // Stages, named as llama.cpp's graph names them: per layer "hc_mixed_attn"
  // and "hc_mixed_ffn" (the mixers' outputs), "conv_output_silu",
  // "attn_output", "final_output" and "linear_attn_out" (GDN layers),
  // "ffn_moe_logits", "ffn_out", "l_out" (the hc residual, width
  // hc * n_embd); then "result_norm" (layer -1, the final mixer's output).
  // The data is writable: a debug hook may replace "l_out" (the residual the
  // next layer reads) to test one layer at a time on another engine's input.
  using Trace = std::function<void(const char*, int, float*, std::int64_t, std::int64_t)>;

  CpuSession(const Model& model, cpu::ThreadPool& pool, Options options);
  ~CpuSession() override;

  // Appends tokens to the sequence and returns logits ([n_vocab] floats per
  // returned position): for the last token only, or for every token when
  // all_logits is set.
  std::vector<float> decode(std::span<const std::int32_t> tokens, bool all_logits = false) override;
  void reset() override;
  std::int64_t n_past() const noexcept override { return n_past_; }

  void set_trace(Trace t) { trace_ = std::move(t); }
  const Model& model() const noexcept { return model_; }

  // The 16 n-gram table rows the token at the end of `history` reads
  // (history: the sequence so far, oldest first; the n-gram window resets at
  // the PLE EOS token and before the start). Exposed for tests.
  static std::vector<std::int32_t> ngram_rows(const HParams& hp, std::span<const std::int32_t> history);

 protected:
  std::int64_t n_embd_rows() const noexcept override { return model_.hp.n_embd; }

 private:
  struct Impl;

  enum class Rows { kNone, kLast, kAll };  // which positions get logits
  std::vector<float> forward(std::span<const std::int32_t> tokens, std::int64_t first, Rows rows);

  const Model& model_;
  cpu::ThreadPool& pool_;
  Options opt_;
  std::int64_t n_past_ = 0;
  Positions positions_;  // rotary positions (images: M-RoPE)
  Trace trace_;
  std::unique_ptr<Impl> impl_;
};

}  // namespace doli::qwen4
