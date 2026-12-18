#pragma once

// Element-wise helpers shared by Qwen4's CPU reference and its fast CPU
// session, so both compute these steps identically (moved from
// cpu_session.cpp unchanged, H1).

#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include <immintrin.h>

#include "graph/qwen4/model.h"

namespace doli::qwen4::cpu_ops {

using i64 = std::int64_t;
inline std::size_t sz(i64 v) { return static_cast<std::size_t>(v); }

// Elementwise functions as ggml computes them (ggml-cpu vec.h, unary-ops).
inline float silu(float x) { return x / (1.0f + std::exp(-x)); }
inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float softplus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

// FP16 storage: round to nearest even, as the oracle's F16 cache rows.
inline std::uint16_t to_f16(float x) {
  return static_cast<std::uint16_t>(_cvtss_sh(x, _MM_FROUND_TO_NEAREST_INT));
}
inline float from_f16(std::uint16_t h) { return _cvtsh_ss(h); }

inline void store_f16(const float* x, std::uint16_t* y, i64 n) {
  i64 i = 0;
  for (; i + 16 <= n; i += 16) {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i),
                        _mm512_cvtps_ph(_mm512_loadu_ps(x + i), _MM_FROUND_TO_NEAREST_INT));
  }
  for (; i < n; ++i) y[i] = to_f16(x[i]);
}

// Dot product of f32 a with f16 b; n a multiple of 16.
inline float dot_f16(const float* a, const std::uint16_t* b, i64 n) {
  __m512 acc = _mm512_setzero_ps();
  for (i64 i = 0; i < n; i += 16) {
    const __m512 bv = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i)));
    acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), bv, acc);
  }
  return _mm512_reduce_add_ps(acc);
}

// y += a * x, x in f16; n a multiple of 16.
inline void axpy_f16(float* y, const std::uint16_t* x, float a, i64 n) {
  const __m512 av = _mm512_set1_ps(a);
  for (i64 i = 0; i < n; i += 16) {
    const __m512 xv = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i)));
    _mm512_storeu_ps(y + i, _mm512_fmadd_ps(av, xv, _mm512_loadu_ps(y + i)));
  }
}

// ggml_rms_norm: the mean of squares accumulated in double, the scale in float.
// rms_finish applies it given the sum (so a caller can form several rows'
// sums at once; each is the same sequential double sum).
inline void rms_finish(const float* x, const float* w, float* y, i64 n, float eps, double sum) {
  const float mean = static_cast<float>(sum / static_cast<double>(n));
  const float scale = 1.0f / std::sqrt(mean + eps);
  if (w) {
    for (i64 i = 0; i < n; ++i) y[i] = x[i] * scale * w[i];
  } else {
    for (i64 i = 0; i < n; ++i) y[i] = x[i] * scale;
  }
}
inline void rms_norm(const float* x, const float* w, float* y, i64 n, float eps) {
  double sum = 0.0;
  for (i64 i = 0; i < n; ++i) sum += static_cast<double>(x[i]) * x[i];
  rms_finish(x, w, y, n, eps, sum);
}
// rms_norm of rows x[r] (r < n_rows <= 8) with weights w[r] into y[r]: the
// rows' double sums advance together (independent chains, so the core
// overlaps them), each the same sequential sum as rms_norm's.
inline void rms_norm_rows(const float* const* x, const float* const* w, float* const* y, int n_rows, i64 n,
                          float eps) {
  double sum[8] = {};
  for (i64 i = 0; i < n; ++i) {
    for (int r = 0; r < n_rows; ++r) sum[r] += static_cast<double>(x[r][i]) * x[r][i];
  }
  for (int r = 0; r < n_rows; ++r) rms_finish(x[r], w[r], y[r], n, eps, sum[r]);
}
// Rotary embedding of the first n_rot dimensions of a head (NEOX pairing:
// i with i + n_rot / 2), as ggml's interleaved M-RoPE computes it. The angle
// of pair i comes from one of the time, height and width positions (sector i
// modulo 3, within 3 * section); text tokens use the same position for all.
// Angles are built by repeated multiplication in float, as ggml does.
struct Rope {
  std::vector<float> cs;  // [n_rot / 2][cos, sin]

  Rope(const HParams& hp, const std::int64_t pos[4]) : cs(sz(hp.n_rot)) {
    const int n_dims = hp.n_rot;
    const float theta_scale = std::pow(hp.rope_base, -2.0f / static_cast<float>(n_dims));
    const auto& s = hp.rope_sections;
    const int sect_dims = s[0] + s[1] + s[2] + s[3];
    float th[4] = {static_cast<float>(pos[0]), static_cast<float>(pos[1]),
                   static_cast<float>(pos[2]), static_cast<float>(pos[3])};
    for (int i0 = 0; i0 < n_dims; i0 += 2) {
      const int sector = (i0 / 2) % sect_dims;
      float theta;
      if (sector % 3 == 1 && sector < 3 * s[1]) theta = th[1];
      else if (sector % 3 == 2 && sector < 3 * s[2]) theta = th[2];
      else if (sector % 3 == 0 && sector < 3 * s[0]) theta = th[0];
      else theta = th[3];
      cs[sz(i0)] = std::cos(theta);
      cs[sz(i0 + 1)] = std::sin(theta);
      for (float& t : th) t *= theta_scale;
    }
  }

  void apply(float* x, int n_rot) const {
    const int half = n_rot / 2;
    for (int i = 0; i < half; ++i) {
      const float c = cs[sz(2 * i)], s = cs[sz(2 * i + 1)];
      const float x0 = x[i], x1 = x[i + half];
      x[i] = x0 * c - x1 * s;
      x[i + half] = x0 * s + x1 * c;
    }
  }
};

inline Rope text_rope(const HParams& hp, i64 p) {
  const std::int64_t pos[4] = {p, p, p, 0};
  return Rope(hp, pos);
}

// Rotation to a (time, height, width) position (Positions::at).
inline Rope mrope(const HParams& hp, const std::array<std::int64_t, 3>& p) {
  const std::int64_t pos[4] = {p[0], p[1], p[2], 0};
  return Rope(hp, pos);
}


}  // namespace doli::qwen4::cpu_ops
