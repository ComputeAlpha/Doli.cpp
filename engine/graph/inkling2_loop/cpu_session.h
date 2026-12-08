#pragma once

// CPU reference forward pass for Inkling 2 Mini: f32 activations and caches,
// weights dequantized on the fly. Single sequence. This is the correctness
// reference the CUDA engine is compared against (spec 5.9); it is not built
// for speed.

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "backend/cpu/thread_pool.h"
#include "graph/inkling2_loop/model.h"
#include "graph/inkling2_loop/session.h"

namespace doli::inkling {

class CpuSession final : public Session {
 public:
  struct Options {
    std::int64_t max_ctx = 8192;  // global-attention cache length
    int ubatch = 64;              // tokens per forward chunk during prefill
  };

  // Optional per-stage hook for debugging: (stage, visit index, data, n_tokens).
  // Stages: "l_out" after each layer visit (data [n_tokens][n_embd]), "result_norm".
  using Trace = std::function<void(const char*, int, const float*, std::int64_t)>;

  CpuSession(const Model& model, cpu::ThreadPool& pool, Options options);
  ~CpuSession() override;

  // Appends tokens to the sequence and returns logits ([n_vocab] floats per
  // returned position, after soft-capping): for the last token only, or for
  // every token when all_logits is set.
  std::vector<float> decode(std::span<const std::int32_t> tokens, bool all_logits = false) override;

  std::int64_t n_past() const noexcept override { return n_past_; }

 protected:
  std::int64_t n_embd_rows() const noexcept override { return model_.hp.n_embd; }

 public:
  void reset() override;
  void set_trace(Trace t) { trace_ = std::move(t); }

  const Model& model() const noexcept { return model_; }

 private:
  struct Impl;

  const Model& model_;
  cpu::ThreadPool& pool_;
  Options opt_;
  std::int64_t n_past_ = 0;
  Trace trace_;
  std::unique_ptr<Impl> impl_;
};

}  // namespace doli::inkling
