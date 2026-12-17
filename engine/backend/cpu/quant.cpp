#include "backend/cpu/quant.h"

#include <cmath>
#include <stdexcept>
#include <string>

#include <immintrin.h>

namespace doli::cpu {

using gguf::GgmlType;

namespace {

// 2x the E2M1 values (ggml's kvalues_fp4).
constexpr std::int8_t kFp4Values[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

void get_scale_min_k4(int j, const std::uint8_t* q, std::uint8_t* d, std::uint8_t* m) {
  if (j < 4) {
    *d = q[j] & 63;
    *m = q[j + 4] & 63;
  } else {
    *d = static_cast<std::uint8_t>((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
    *m = static_cast<std::uint8_t>((q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4));
  }
}

void dequant_f16(const std::uint16_t* x, float* y, std::int64_t n) {
  std::int64_t i = 0;
  for (; i + 16 <= n; i += 16) {
    const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
    _mm512_storeu_ps(y + i, _mm512_cvtph_ps(h));
  }
  for (; i < n; ++i) y[i] = fp16_to_fp32(x[i]);
}

void dequant_bf16(const std::uint16_t* x, float* y, std::int64_t n) {
  std::int64_t i = 0;
  for (; i + 16 <= n; i += 16) {
    const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
    const __m512i w = _mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16);
    _mm512_storeu_ps(y + i, _mm512_castsi512_ps(w));
  }
  for (; i < n; ++i) y[i] = bf16_to_fp32(x[i]);
}

void dequant_q8_0(const BlockQ8_0* x, float* y, std::int64_t nb) {
  for (std::int64_t i = 0; i < nb; ++i) {
    const __m512 d = _mm512_set1_ps(fp16_to_fp32(x[i].d));
    const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x[i].qs));
    const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x[i].qs + 16));
    _mm512_storeu_ps(y + i * 32, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0)), d));
    _mm512_storeu_ps(y + i * 32 + 16,
                     _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1)), d));
  }
}

void dequant_iq4_nl(const BlockIq4Nl* x, float* y, std::int64_t nb) {
  for (std::int64_t i = 0; i < nb; ++i) {
    const float d = fp16_to_fp32(x[i].d);
    for (int j = 0; j < kQK4_NL / 2; ++j) {
      y[j] = d * kIq4NlValues[x[i].qs[j] & 0xF];
      y[j + kQK4_NL / 2] = d * kIq4NlValues[x[i].qs[j] >> 4];
    }
    y += kQK4_NL;
  }
}

void dequant_q4_k(const BlockQ4_K* x, float* y, std::int64_t nb) {
  for (std::int64_t i = 0; i < nb; ++i) {
    const std::uint8_t* q = x[i].qs;
    const float d = fp16_to_fp32(x[i].d);
    const float min = fp16_to_fp32(x[i].dmin);
    int is = 0;
    std::uint8_t sc, m;
    for (int j = 0; j < kQK_K; j += 64) {
      get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
      const float d1 = d * sc;
      const float m1 = min * m;
      get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
      const float d2 = d * sc;
      const float m2 = min * m;
      for (int l = 0; l < 32; ++l) *y++ = d1 * static_cast<float>(q[l] & 0xF) - m1;
      for (int l = 0; l < 32; ++l) *y++ = d2 * static_cast<float>(q[l] >> 4) - m2;
      q += 32;
      is += 2;
    }
  }
}

void dequant_q5_k(const BlockQ5_K* x, float* y, std::int64_t nb) {
  for (std::int64_t i = 0; i < nb; ++i) {
    const std::uint8_t* ql = x[i].qs;
    const std::uint8_t* qh = x[i].qh;
    const float d = fp16_to_fp32(x[i].d);
    const float min = fp16_to_fp32(x[i].dmin);
    int is = 0;
    std::uint8_t sc, m;
    std::uint8_t u1 = 1, u2 = 2;
    for (int j = 0; j < kQK_K; j += 64) {
      get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
      const float d1 = d * sc;
      const float m1 = min * m;
      get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
      const float d2 = d * sc;
      const float m2 = min * m;
      for (int l = 0; l < 32; ++l) {
        *y++ = d1 * static_cast<float>((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
      }
      for (int l = 0; l < 32; ++l) {
        *y++ = d2 * static_cast<float>((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
      }
      ql += 32;
      is += 2;
      u1 = static_cast<std::uint8_t>(u1 << 2);
      u2 = static_cast<std::uint8_t>(u2 << 2);
    }
  }
}

void dequant_q6_k(const BlockQ6_K* x, float* y, std::int64_t nb) {
  for (std::int64_t i = 0; i < nb; ++i) {
    const float d = fp16_to_fp32(x[i].d);
    const std::uint8_t* ql = x[i].ql;
    const std::uint8_t* qh = x[i].qh;
    const std::int8_t* sc = x[i].scales;
    for (int n = 0; n < kQK_K; n += 128) {
      for (int l = 0; l < 32; ++l) {
        const int is = l / 16;
        const int q1 = static_cast<int>((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
        const int q2 = static_cast<int>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
        const int q3 = static_cast<int>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
        const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
        y[l + 0] = d * static_cast<float>(sc[is + 0] * q1);
        y[l + 32] = d * static_cast<float>(sc[is + 2] * q2);
        y[l + 64] = d * static_cast<float>(sc[is + 4] * q3);
        y[l + 96] = d * static_cast<float>(sc[is + 6] * q4);
      }
      y += 128;
      ql += 64;
      qh += 32;
      sc += 8;
    }
  }
}

void dequant_nvfp4(const BlockNvfp4* x, float* y, std::int64_t nb) {
  // Lookup through a permute: the 16 FP4 codes as floats in one register.
  alignas(64) float table[16];
  for (int k = 0; k < 16; ++k) table[k] = static_cast<float>(kFp4Values[k]);
  const __m512 lut = _mm512_load_ps(table);
  const __m128i lo_mask = _mm_set1_epi8(0x0F);
  for (std::int64_t i = 0; i < nb; ++i) {
    for (int s = 0; s < kQK_NVFP4 / kQK_NVFP4_SUB; ++s) {
      const __m512 d = _mm512_set1_ps(ue4m3_to_fp32_half(x[i].d[s]));
      // 8 bytes hold the 16 values of one sub-block: low nibbles are
      // elements 0..7, high nibbles elements 8..15.
      const __m128i b = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(x[i].qs + s * 8));
      const __m128i lo = _mm_and_si128(b, lo_mask);
      const __m128i hi = _mm_and_si128(_mm_srli_epi16(b, 4), lo_mask);
      const __m128i idx8 = _mm_unpacklo_epi64(lo, hi);  // 16 codes in element order
      const __m512i idx = _mm512_cvtepu8_epi32(idx8);
      const __m512 v = _mm512_permutexvar_ps(idx, lut);
      _mm512_storeu_ps(y + i * kQK_NVFP4 + s * kQK_NVFP4_SUB, _mm512_mul_ps(v, d));
    }
  }
}

}  // namespace

float ue4m3_to_fp32_half(std::uint8_t x) {
  if (x == 0 || x == 0x7F) return 0.0f;
  const int exp = (x >> 3) & 0xF;
  const int man = x & 0x7;
  float raw;
  if (exp == 0) {
    raw = std::ldexp(static_cast<float>(man), -9);
  } else {
    raw = std::ldexp(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
  }
  return raw * 0.5f;
}

bool can_dequantize(GgmlType type) noexcept {
  switch (type) {
    case GgmlType::F32:
    case GgmlType::F16:
    case GgmlType::BF16:
    case GgmlType::Q8_0:
    case GgmlType::Q4_K:
    case GgmlType::IQ4_NL:
    case GgmlType::Q5_K:
    case GgmlType::Q6_K:
    case GgmlType::NVFP4:
      return true;
    default:
      return false;
  }
}

std::size_t row_bytes(GgmlType type, std::int64_t n) {
  const auto& t = gguf::type_traits(type);
  if (n % t.block_size != 0) {
    throw std::invalid_argument("row length " + std::to_string(n) + " is not a multiple of the " +
                                std::string(t.name) + " block size");
  }
  return static_cast<std::size_t>(n / t.block_size) * t.type_size;
}

void dequantize_row(GgmlType type, const void* src, float* dst, std::int64_t n) {
  const auto& t = gguf::type_traits(type);
  if (n % t.block_size != 0) {
    throw std::invalid_argument("dequantize_row: length is not a multiple of the block size");
  }
  const std::int64_t nb = n / t.block_size;
  switch (type) {
    case GgmlType::F32:
      std::memcpy(dst, src, static_cast<std::size_t>(n) * sizeof(float));
      return;
    case GgmlType::F16:
      dequant_f16(static_cast<const std::uint16_t*>(src), dst, n);
      return;
    case GgmlType::BF16:
      dequant_bf16(static_cast<const std::uint16_t*>(src), dst, n);
      return;
    case GgmlType::Q8_0:
      dequant_q8_0(static_cast<const BlockQ8_0*>(src), dst, nb);
      return;
    case GgmlType::Q4_K:
      dequant_q4_k(static_cast<const BlockQ4_K*>(src), dst, nb);
      return;
    case GgmlType::IQ4_NL:
      dequant_iq4_nl(static_cast<const BlockIq4Nl*>(src), dst, nb);
      return;
    case GgmlType::Q5_K:
      dequant_q5_k(static_cast<const BlockQ5_K*>(src), dst, nb);
      return;
    case GgmlType::Q6_K:
      dequant_q6_k(static_cast<const BlockQ6_K*>(src), dst, nb);
      return;
    case GgmlType::NVFP4:
      dequant_nvfp4(static_cast<const BlockNvfp4*>(src), dst, nb);
      return;
    default:
      throw std::invalid_argument("dequantize_row: unsupported type " + std::string(t.name));
  }
}

}  // namespace doli::cpu
