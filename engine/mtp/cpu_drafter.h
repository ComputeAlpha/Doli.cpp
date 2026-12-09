#pragma once

// CPU reference of the drafter (see draft_model.h for the semantics): f32
// activations and caches, weights dequantized on the fly. The CUDA drafter is
// tested against it.

#include <cstdint>
#include <memory>
#include <vector>

#include "backend/cpu/thread_pool.h"
#include "graph/inkling2_loop/model.h"
#include "mtp/draft_model.h"

namespace doli::mtp {

class CpuDrafter {
 public:
  CpuDrafter(const DraftModel& draft, const inkling::Model& target, cpu::ThreadPool& pool,
             std::int64_t max_ctx);
  ~CpuDrafter();

  // Writes the context K/V and state of positions p0 .. p0+n-1 from their
  // target features ([n][n_features * n_embd], target_layers order).
  void inject(std::int64_t p0, std::int64_t n, const float* features);

  struct Draft {
    std::vector<std::int32_t> tokens;  // n_draft greedy tokens
    std::vector<float> logits;         // [n_draft][n_vocab], biased and soft-capped
  };
  // Drafts n_draft (<= block_size - 1) tokens after `anchor`, the last
  // committed token at position pos0. Positions < pos0 must be injected.
  Draft draft(std::int32_t anchor, std::int64_t pos0, int n_draft);

  void reset();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace doli::mtp
