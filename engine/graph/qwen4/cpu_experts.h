#pragma once

// Qwen4's routed experts on the CPU (tier T3, spec qwen4 6.3): the experts
// one layer holds in host RAM, evaluated on the CPU for the routing slots
// that select them. The GPU session calls it from a host callback for
// the layers with cold experts; the CPU session could use it for all.
//
// Qwen4-specific: separate gate and up matrices (n_embd -> 512) computed in
// one pass over the shared input, SiLU, then down.
//
// Activations (Precision). Default kF32: weights decoded to f32 rows and
// dotted with the f32 activations, the CPU reference's arithmetic (its
// results are bit-identical). At decode (one or two tokens per expert) it is
// also the fastest: the cost is decoding the weights once. The quantized
// paths run the fast kernels (backend/cpu/qmatmul: weights decoded in
// registers, VNNI) on q8(x) and, for kQ8x2/kQ8x3, on the rounding
// residuals as well (max error about 1e-2, 3e-5 and 1.3e-6 of the output's
// maximum for 1, 2 and 3 levels; measured by CpuExpertPrecision). They pay
// off for long prefill chunks; Qwen4's routing amplifies the one-level
// rounding beyond the 5.9 bands, and even 1e-6 can flip a router tie.
//
// Deterministic: every output value is computed by one task in a fixed
// order, and the per-token sum runs in routing-slot order.

#include <cstdint>
#include <vector>

#include "backend/cpu/ops.h"
#include "backend/cpu/q8_gemm.h"
#include "backend/cpu/thread_pool.h"
#include "graph/qwen4/model.h"

namespace doli::qwen4 {

// Where one layer's host-side experts are: expert e's gate, up and down
// matrices, or null when the expert is not held here (it runs elsewhere).
struct HostExperts {
  cpu::Weight gate, up, down;  // shapes and types; data unused
  std::vector<const std::byte*> gate_p, up_p, down_p;  // [n_expert]
  bool has(int e) const noexcept { return gate_p[static_cast<std::size_t>(e)] != nullptr; }
  int count() const noexcept;
};

class CpuExperts {
 public:
  enum class Precision { kQ8x3, kQ8x2, kQ8, kF32 };
  Precision precision = Precision::kF32;

  // h: [T][n_embd] MoE input; sel/wsel: [T][n_expert_used] routing. Writes
  // out[t] = sum over the slots k whose expert is held in `x` of
  // wsel[t][k] * expert(h[t]) (zero when none). Returns the number of
  // (token, expert) evaluations.
  // skip_min_tokens > 0: experts routed to at least that many tokens are
  // left out (another path computes them).
  int apply(cpu::ThreadPool& pool, const HParams& hp, const HostExperts& x, const float* h,
            std::int64_t T, const int* sel, const float* wsel, float* out, int skip_min_tokens = 0);

 private:
  std::vector<cpu::QuantizedActs> qh_, qact_;  // per level
  std::vector<std::vector<float>> hr_, ar_;     // residuals per level (level 0 unused)
  std::vector<float> lo_;
  std::vector<std::int32_t> toks_, slot_of_row_, first_, ident_, order_;
  std::vector<std::uint8_t> held_;
  std::vector<float> g_, u_, act_, dn_, xg_;
};

}  // namespace doli::qwen4
