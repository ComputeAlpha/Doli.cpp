#pragma once

// Int8 GEMM for Q8_0 weights on AVX-512 VNNI (aux role: Qwen3 on the CPU).
//
// Numerics follow ggml's CPU path for Q8_0 weights: activations are quantized
// to Q8_0 per 32-element block (d = amax / 127 rounded to FP16, values rounded
// to nearest), each block's integer dot product is exact, and blocks are
// combined in FP32 with the product of the two FP16 scales.
//
// Weights are repacked once at load. Weight bytes are stored as w + 128
// (unsigned) so that vpdpbusd can take them as its unsigned operand; the
// activation side carries 128 * sum(x) per block to remove the offset.

#include <cstddef>
#include <cstdint>
#include <memory>

#include "backend/cpu/ops.h"
#include "backend/cpu/thread_pool.h"

namespace doli::cpu {

inline constexpr int kQ8Rows = 16;  // weight rows per packed group (one zmm of int32)

class PackedQ8 {
 public:
  PackedQ8() = default;
  // Repacks a Q8_0 weight. n_in must be a multiple of 32 and n_out of 16.
  static PackedQ8 pack(const Weight& w);
  static bool packable(const Weight& w) noexcept;

  std::int64_t n_in() const noexcept { return n_in_; }
  std::int64_t n_out() const noexcept { return n_out_; }
  std::size_t bytes() const noexcept;

  // Group g, block b: 8 x 64 bytes. Byte (j, r, i) is row g*16 + r, element
  // b*32 + 4j + i, plus 128.
  const std::uint8_t* q(std::int64_t g, std::int64_t b) const noexcept {
    return q_.get() + (static_cast<std::size_t>(g * blocks_ + b) << 9);
  }
  // 16 row scales of group g, block b.
  const float* d(std::int64_t g, std::int64_t b) const noexcept {
    return d_.get() + static_cast<std::size_t>(g * blocks_ + b) * kQ8Rows;
  }

 private:
  struct Free {
    void operator()(void* p) const noexcept;
  };
  std::int64_t n_in_ = 0, n_out_ = 0, blocks_ = 0;
  std::unique_ptr<std::uint8_t[], Free> q_;
  std::unique_ptr<float[], Free> d_;
};

// Activations quantized to Q8_0, one row per token.
class QuantizedActs {
 public:
  // Quantizes n_tok rows of n_in floats (x rows x_stride floats apart).
  void quantize(ThreadPool& pool, const float* x, std::int64_t n_tok, std::int64_t x_stride,
                std::int64_t n_in);
  // Same, on the calling thread (pool null) or the pool.
  void quantize(ThreadPool* pool, const float* x, std::int64_t n_tok, std::int64_t x_stride,
                std::int64_t n_in);

  std::int64_t n_tok() const noexcept { return n_tok_; }
  std::int64_t n_in() const noexcept { return n_in_; }
  const std::int8_t* q(std::int64_t t) const noexcept {
    return q_.get() + static_cast<std::size_t>(t * n_in_);
  }
  // Per block: scale and -128 * sum(q).
  const float* d(std::int64_t t) const noexcept {
    return d_.get() + static_cast<std::size_t>(t * blocks_);
  }
  const std::int32_t* corr(std::int64_t t) const noexcept {
    return corr_.get() + static_cast<std::size_t>(t * blocks_);
  }

 private:
  std::int64_t n_tok_ = 0, n_in_ = 0, blocks_ = 0;
  std::size_t cap_ = 0, cap_blocks_ = 0;
  std::unique_ptr<std::int8_t[]> q_;
  std::unique_ptr<float[]> d_;
  std::unique_ptr<std::int32_t[]> corr_;
};

// y[t, r] = sum_k w[r, k] * x[t, k] over the quantized activations.
void gemm_q8(ThreadPool& pool, const PackedQ8& w, const QuantizedActs& x, float* y,
             std::int64_t y_stride);

// Quantizes one row exactly as ggml's quantize_row_q8_0 (reference path):
// d = fp16(amax / 127), q = round(x / d). Exposed for tests.
void quantize_row_q8_0(const float* x, std::int8_t* q, float* d, std::int64_t n);

}  // namespace doli::cpu
