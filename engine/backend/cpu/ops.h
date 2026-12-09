#pragma once

// Reference CPU operators. Accuracy over speed: f32 activations, f32 (or
// dequantized-to-f32) weights, double accumulation for reductions that feed
// normalisation.

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "backend/cpu/thread_pool.h"
#include "gguf/ggml_types.h"

namespace doli::cpu {

// A 2D weight matrix in ggml layout: n_out rows of n_in contiguous elements.
struct Weight {
  gguf::GgmlType type = gguf::GgmlType::F32;
  std::int64_t n_in = 0;       // ne[0]
  std::int64_t n_out = 0;      // ne[1]
  std::size_t row_stride = 0;  // bytes between rows
  const std::byte* data = nullptr;

  const std::byte* row(std::int64_t r) const noexcept {
    return data + static_cast<std::size_t>(r) * row_stride;
  }
};

// y[t, r] = sum_k w[r, k] * x[t, k] for t < n_tok, r < w.n_out.
// x rows are x_stride floats apart, y rows y_stride floats apart.
void matmul(ThreadPool& pool, const Weight& w, const float* x, std::int64_t n_tok,
            std::int64_t x_stride, float* y, std::int64_t y_stride);

// Same, single-threaded (for callers that parallelise at a higher level).
void matmul_serial(const Weight& w, const float* x, std::int64_t n_tok, std::int64_t x_stride,
                   float* y, std::int64_t y_stride);

// Dense f32 dot product.
float dot(const float* a, const float* b, std::int64_t n) noexcept;

// y = x / sqrt(mean(x^2) + eps) [* w]. In place allowed. w may be null.
void rms_norm(const float* x, const float* w, float* y, std::int64_t n, float eps) noexcept;

// x * t / max(|x|, t): scales x down to an L2 norm of at most t.
void l2_clip(float* x, std::int64_t n, float t) noexcept;

// In-place softmax over n values.
void softmax(float* x, std::int64_t n) noexcept;

inline float sigmoid(float x) noexcept { return 1.0f / (1.0f + std::exp(-x)); }

}  // namespace doli::cpu
