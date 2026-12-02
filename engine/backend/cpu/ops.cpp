#include "backend/cpu/ops.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include <immintrin.h>

#include "backend/cpu/quant.h"

namespace doli::cpu {

namespace {

constexpr int kRowBlock = 4;  // weight rows dequantized together

inline float hsum(__m512 v) { return _mm512_reduce_add_ps(v); }

// Four dot products of x against rows r0..r3 (each n floats).
inline void dot4(const float* r0, const float* r1, const float* r2, const float* r3, const float* x,
                 std::int64_t n, float* out) {
  __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
  __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
  std::int64_t k = 0;
  for (; k + 16 <= n; k += 16) {
    const __m512 xv = _mm512_loadu_ps(x + k);
    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r0 + k), xv, a0);
    a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r1 + k), xv, a1);
    a2 = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + k), xv, a2);
    a3 = _mm512_fmadd_ps(_mm512_loadu_ps(r3 + k), xv, a3);
  }
  if (k < n) {
    const __mmask16 m = static_cast<__mmask16>((1u << (n - k)) - 1u);
    const __m512 xv = _mm512_maskz_loadu_ps(m, x + k);
    a0 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(m, r0 + k), xv, a0);
    a1 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(m, r1 + k), xv, a1);
    a2 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(m, r2 + k), xv, a2);
    a3 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(m, r3 + k), xv, a3);
  }
  out[0] = hsum(a0);
  out[1] = hsum(a1);
  out[2] = hsum(a2);
  out[3] = hsum(a3);
}

// Rows [r_begin, r_end) of y = w x, using `scratch` (kRowBlock * n_in floats).
void matmul_rows(const Weight& w, const float* x, std::int64_t n_tok, std::int64_t x_stride,
                 float* y, std::int64_t y_stride, std::int64_t r_begin, std::int64_t r_end,
                 float* scratch) {
  const std::int64_t n = w.n_in;
  const bool direct = w.type == gguf::GgmlType::F32;
  for (std::int64_t r = r_begin; r < r_end; r += kRowBlock) {
    const int nr = static_cast<int>(std::min<std::int64_t>(kRowBlock, r_end - r));
    const float* rows[kRowBlock];
    for (int i = 0; i < kRowBlock; ++i) {
      const int ri = std::min(i, nr - 1);  // pad with the last row; results discarded
      if (direct) {
        rows[i] = reinterpret_cast<const float*>(w.row(r + ri));
      } else {
        rows[i] = scratch + static_cast<std::size_t>(ri) * static_cast<std::size_t>(n);
        if (i < nr) dequantize_row(w.type, w.row(r + i), scratch + i * n, n);
      }
    }
    for (std::int64_t t = 0; t < n_tok; ++t) {
      float out[kRowBlock];
      dot4(rows[0], rows[1], rows[2], rows[3], x + t * x_stride, n, out);
      float* yt = y + t * y_stride + r;
      for (int i = 0; i < nr; ++i) yt[i] = out[i];
    }
  }
}

thread_local std::vector<float> tls_scratch;

float* scratch_for(std::int64_t n_in) {
  const auto need = static_cast<std::size_t>(kRowBlock * n_in);
  if (tls_scratch.size() < need) tls_scratch.resize(need);
  return tls_scratch.data();
}

}  // namespace

void matmul_serial(const Weight& w, const float* x, std::int64_t n_tok, std::int64_t x_stride,
                   float* y, std::int64_t y_stride) {
  if (n_tok <= 0) return;
  matmul_rows(w, x, n_tok, x_stride, y, y_stride, 0, w.n_out, scratch_for(w.n_in));
}

void matmul(ThreadPool& pool, const Weight& w, const float* x, std::int64_t n_tok,
            std::int64_t x_stride, float* y, std::int64_t y_stride) {
  if (n_tok <= 0) return;
  if (!can_dequantize(w.type)) {
    throw std::invalid_argument("matmul: unsupported weight type " +
                                std::string(gguf::type_traits(w.type).name));
  }
  // Grain: whole row blocks, sized so each thread gets several chunks.
  const std::int64_t blocks = (w.n_out + kRowBlock - 1) / kRowBlock;
  const std::int64_t grain = std::max<std::int64_t>(1, blocks / (pool.size() * 8));
  pool.parallel_for(blocks, grain, [&](std::int64_t b0, std::int64_t b1, int) {
    const std::int64_t r0 = b0 * kRowBlock;
    const std::int64_t r1 = std::min(w.n_out, b1 * kRowBlock);
    matmul_rows(w, x, n_tok, x_stride, y, y_stride, r0, r1, scratch_for(w.n_in));
  });
}

float dot(const float* a, const float* b, std::int64_t n) noexcept {
  __m512 acc = _mm512_setzero_ps();
  std::int64_t k = 0;
  for (; k + 16 <= n; k += 16) {
    acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + k), _mm512_loadu_ps(b + k), acc);
  }
  float s = hsum(acc);
  for (; k < n; ++k) s += a[k] * b[k];
  return s;
}

void rms_norm(const float* x, const float* w, float* y, std::int64_t n, float eps) noexcept {
  double sum = 0.0;
  for (std::int64_t i = 0; i < n; ++i) sum += static_cast<double>(x[i]) * x[i];
  const float scale = static_cast<float>(1.0 / std::sqrt(sum / static_cast<double>(n) + eps));
  if (w) {
    for (std::int64_t i = 0; i < n; ++i) y[i] = x[i] * scale * w[i];
  } else {
    for (std::int64_t i = 0; i < n; ++i) y[i] = x[i] * scale;
  }
}

void l2_clip(float* x, std::int64_t n, float t) noexcept {
  double sum = 0.0;
  for (std::int64_t i = 0; i < n; ++i) sum += static_cast<double>(x[i]) * x[i];
  const double norm = std::sqrt(sum);
  const float scale = static_cast<float>(t / std::max(norm, static_cast<double>(t)));
  for (std::int64_t i = 0; i < n; ++i) x[i] *= scale;
}

void softmax(float* x, std::int64_t n) noexcept {
  float mx = -std::numeric_limits<float>::infinity();
  for (std::int64_t i = 0; i < n; ++i) mx = std::max(mx, x[i]);
  double sum = 0.0;
  for (std::int64_t i = 0; i < n; ++i) {
    x[i] = std::exp(x[i] - mx);
    sum += x[i];
  }
  const float inv = static_cast<float>(1.0 / sum);
  for (std::int64_t i = 0; i < n; ++i) x[i] *= inv;
}

}  // namespace doli::cpu
