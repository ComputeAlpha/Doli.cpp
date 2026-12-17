#pragma once

// The drafter on the CUDA device that holds the target's LM head (the Titan V
// in the dual-GPU plan, spec 5.7). Same semantics as CpuDrafter. Its work is
// enqueued on the caller's stream (the target session's head stream), so
// injection follows the target forward pass without a host round trip.

#include <cstdint>
#include <memory>
#include <vector>

#include <cuda_runtime.h>

#include "graph/inkling2_loop/cuda_model.h"
#include "kv/kv.h"
#include "mtp/draft_model.h"
#include "mtp/drafter.h"

namespace doli::mtp {

class CudaDrafter final : public Drafter {
 public:
  struct Options {
    std::int64_t max_ctx = 8192;
    int ubatch = 256;  // rows per injection call
    kv::Storage kv = kv::Storage::F16;
  };

  // `head` must hold the target's LM head; the drafter lives on its device.
  CudaDrafter(const DraftModel& draft, const inkling::CudaModel& head, Options options);
  ~CudaDrafter() override;

  // Device bytes: weights, KV caches and scratch.
  static std::size_t device_bytes(const DraftModel& draft, const inkling::HParams& target,
                                  const Options& options);

  int device() const noexcept override;

  // Injects positions p0 .. p0+n-1 from device features [n][n_features][n_embd]
  // (any n: more than ubatch rows are injected in pieces). Enqueued on s.
  void inject(std::int64_t p0, std::int64_t n, const float* features, cudaStream_t s);
  void inject(std::int64_t p0, std::int64_t n, const float* features, void* s) override {
    inject(p0, n, features, static_cast<cudaStream_t>(s));
  }

  // Drafts n_draft tokens after `anchor` at pos0 (positions < pos0 injected).
  // Enqueued on s; synchronizes s to return the tokens.
  std::vector<std::int32_t> draft(std::int32_t anchor, std::int64_t pos0, int n_draft,
                                  cudaStream_t s);
  std::vector<std::int32_t> draft(std::int32_t anchor, std::int64_t pos0, int n_draft,
                                  void* s) override {
    return draft(anchor, pos0, n_draft, static_cast<cudaStream_t>(s));
  }
  // Logits of the last draft ([n_draft][n_vocab], copied to the host; tests).
  std::vector<float> last_logits(cudaStream_t s) const;

  void reset() override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace doli::mtp
