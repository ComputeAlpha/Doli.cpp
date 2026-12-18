#pragma once

// Fast quantized mat-mul for the CPU runtime (qwen4 spec 17.2; plan H0):
// weights are read in their file layout and decoded in registers;
// activations are quantized to Q8_0 per 32 values (QuantizedActs). Each
// 64-value chunk becomes one VNNI integer dot product per (row, token),
// combined in f32 with the weight and activation scales.
//
//   Q8_0   two blocks per chunk, signed
//   Q5_K   two 32-value sub-blocks per chunk, unsigned with a per-sub-block
//          minimum (applied through the activation block sums)
//   Q4_K   as Q5_K without the high bits (Qwen4's routed experts)
//   NVFP4  one block per chunk: E2M1 values (stored doubled, as ggml) with
//          four UE4M3 sub-block scales
//
// Other weight types (F32, F16, BF16, and rows not a multiple of 64) take an
// f32 path over the unquantized activations.
//
// Determinism: every output value is computed by one call, in a fixed order
// that depends only on the shapes; splitting rows over threads does not
// change results.

#include <cstdint>

#include "backend/cpu/ops.h"
#include "backend/cpu/q8_gemm.h"

namespace doli::cpu {

// Whether the weight goes through the quantized path (its activations must
// then be given as QuantizedActs).
bool qmm_quantized(const Weight& w) noexcept;

// Activations of one mat-mul: the f32 rows always, and their Q8_0
// quantization when the weight is quantized.
struct QmmInput {
  const float* f = nullptr;  // [n][f_stride]
  std::int64_t f_stride = 0;
  const QuantizedActs* q = nullptr;
};

// y[i * y_stride + r] = sum_k w[r][k] * x[tok(i)][k] for r in [r0, r1) and
// i < n, where tok(i) = toks ? toks[i] : i. Single-threaded; callers split
// rows.
void qmm_rows(const Weight& w, const QmmInput& x, const std::int32_t* toks, std::int64_t n,
              std::int64_t r0, std::int64_t r1, float* y, std::int64_t y_stride);

// Rows per task that keeps a task's decoded weights small (callers split
// work in multiples of this).
inline constexpr std::int64_t kQmmRowTile = 4;

}  // namespace doli::cpu
