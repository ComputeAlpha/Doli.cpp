#pragma once

// Routed experts of one Inkling layer evaluation on the CPU, with the fast
// quantized kernels (backend/cpu/qmatmul). Used by the fast CPU session for
// every expert, and by the GPU sessions for experts held in host RAM and
// executed on the CPU (tier T3, qwen4 spec 6.3 and 17.2).
//
// Semantics match CpuSession's MoE: gate_up, the SITU activation, down,
// scaled by the routing weight and the per-expert scales, summed per token
// in routing-slot order. Deterministic: each output value is computed by one
// task in a fixed order.

#include <cstdint>
#include <functional>
#include <vector>

#include "backend/cpu/q8_gemm.h"
#include "backend/cpu/thread_pool.h"
#include "graph/inkling2_loop/model.h"

namespace doli::inkling {

class CpuMoe {
 public:
  // h: [T][n_embd] normalised MoE input; sel/wsel: [T][n_expert_used]
  // routed experts and routing weights. Adds sum_k wsel * expert(h) over the
  // routing slots whose expert passes `run` (all when empty) into out
  // [T][n_embd]. Slots not run contribute nothing.
  void apply(cpu::ThreadPool& pool, const HParams& hp, const LayerWeights& L, const float* h,
             std::int64_t T, const int* sel, const float* wsel, float* out,
             const std::function<bool(int)>& run = {});

 private:
  cpu::QuantizedActs qh_, qact_;
  std::vector<std::int32_t> toks_, pair_of_row_, first_, order_;
  std::vector<float> gu_, act_, dn_;
};

}  // namespace doli::inkling
