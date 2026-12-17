#pragma once

// AVX-512 helpers shared by CPU graphs.

#include <cmath>

#include <cstdint>
#include <immintrin.h>

namespace doli::cpu {

// Mask of the first n of 16 lanes (n clamped to [0, 16]).
inline __mmask16 lane_mask(std::int64_t n) noexcept {
  if (n >= 16) return static_cast<__mmask16>(0xFFFFu);
  if (n <= 0) return static_cast<__mmask16>(0u);
  return static_cast<__mmask16>((1u << static_cast<unsigned>(n)) - 1u);
}

// exp(x) for 16 floats: ggml's ggml_v_expf (ggml-cpu/vec.h, AVX-512 path),
// adapted from Arm's optimized routines. Max error 1.45 + 0.5 ulp; above 88.38
// gives +inf, below -103.97 gives 0.
inline __m512 v_expf(__m512 x) {
  const __m512 r = _mm512_set1_ps(0x1.8p23f);
  const __m512 z = _mm512_fmadd_ps(x, _mm512_set1_ps(0x1.715476p+0f), r);
  const __m512 n = _mm512_sub_ps(z, r);
  const __m512 b = _mm512_fnmadd_ps(n, _mm512_set1_ps(0x1.7f7d1cp-20f),
                                    _mm512_fnmadd_ps(n, _mm512_set1_ps(0x1.62e4p-1f), x));
  const __mmask16 d = _mm512_cmp_ps_mask(_mm512_abs_ps(n), _mm512_set1_ps(192), _CMP_GT_OQ);
  const __m512 u = _mm512_mul_ps(b, b);
  const __m512 j = _mm512_fmadd_ps(
      _mm512_fmadd_ps(_mm512_fmadd_ps(_mm512_set1_ps(0x1.0e4020p-7f), b, _mm512_set1_ps(0x1.573e2ep-5f)),
                      u, _mm512_fmadd_ps(_mm512_set1_ps(0x1.555e66p-3f), b, _mm512_set1_ps(0x1.fffdb6p-2f))),
      u, _mm512_fmadd_ps(_mm512_set1_ps(0x1.ffffecp-1f), b, _mm512_set1_ps(1.0F)));
  const __m512 res = _mm512_scalef_ps(j, n);
  if (_mm512_kortestz(d, d)) return res;
  const __m512 zero = _mm512_setzero_ps();
  const __m512 alt = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(n, zero, _CMP_LE_OQ),
                                          _mm512_set1_ps(INFINITY), zero);
  return _mm512_mask_blend_ps(d, res, alt);
}

// tanh(x) = sign(x) (1 - e) / (1 + e), e = exp(-2|x|). Absolute error about
// 1e-7 (relative error grows near 0, where tanh(x) ~ x is tiny).
inline __m512 v_tanh(__m512 x) {
  const __m512 ax = _mm512_abs_ps(x);
  const __m512 e = v_expf(_mm512_mul_ps(ax, _mm512_set1_ps(-2.0f)));
  const __m512 one = _mm512_set1_ps(1.0f);
  const __m512 t = _mm512_div_ps(_mm512_sub_ps(one, e), _mm512_add_ps(one, e));
  // Copy the sign of x onto t.
  const __m512i sign = _mm512_and_si512(_mm512_castps_si512(x), _mm512_set1_epi32(INT32_MIN));
  return _mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(t), sign));
}

// silu(x) = x / (1 + exp(-x)), as ggml_v_silu.
inline __m512 v_silu(__m512 x) {
  const __m512 e = v_expf(_mm512_sub_ps(_mm512_setzero_ps(), x));
  return _mm512_div_ps(x, _mm512_add_ps(_mm512_set1_ps(1.0f), e));
}

}  // namespace doli::cpu
