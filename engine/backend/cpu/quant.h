#pragma once

// Weight formats the CPU reference backend can read, and row dequantization.
//
// Layouts follow ggml (ggml-common.h, ggml-quants.c at llama.cpp build 12779).
// Every function here is exact: dequantized values equal ggml's reference
// dequantize_row_* bit for bit.

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "gguf/ggml_types.h"

namespace doli::cpu {

// ---------------------------------------------------------------------------
// Scalar conversions
// ---------------------------------------------------------------------------

inline float fp16_to_fp32(std::uint16_t h) {
  const std::uint32_t sign = (static_cast<std::uint32_t>(h) & 0x8000u) << 16;
  std::uint32_t exp = (h >> 10) & 0x1Fu;
  std::uint32_t man = h & 0x3FFu;
  std::uint32_t bits;
  if (exp == 0) {
    if (man == 0) {
      bits = sign;
    } else {  // subnormal: normalise
      int e = -1;
      do {
        ++e;
        man <<= 1;
      } while ((man & 0x400u) == 0);
      bits = sign | (static_cast<std::uint32_t>(127 - 15 - e) << 23) | ((man & 0x3FFu) << 13);
    }
  } else if (exp == 0x1F) {
    bits = sign | 0x7F800000u | (man << 13);
  } else {
    bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
  }
  float f;
  std::memcpy(&f, &bits, sizeof f);
  return f;
}

inline float bf16_to_fp32(std::uint16_t b) {
  const std::uint32_t bits = static_cast<std::uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &bits, sizeof f);
  return f;
}

// Unsigned E4M3 NVFP4 sub-block scale. Returns value * 0.5, matching ggml,
// whose FP4 table holds 2x the E2M1 values.
float ue4m3_to_fp32_half(std::uint8_t x);

// ---------------------------------------------------------------------------
// Block layouts
// ---------------------------------------------------------------------------

inline constexpr int kQK8_0 = 32;
struct BlockQ8_0 {
  std::uint16_t d;  // fp16
  std::int8_t qs[kQK8_0];
};
static_assert(sizeof(BlockQ8_0) == 34);

inline constexpr int kQK_K = 256;
inline constexpr int kKScaleSize = 12;

struct BlockQ4_K {
  std::uint16_t d;
  std::uint16_t dmin;
  std::uint8_t scales[kKScaleSize];
  std::uint8_t qs[kQK_K / 2];
};
static_assert(sizeof(BlockQ4_K) == 144);

struct BlockQ5_K {
  std::uint16_t d;
  std::uint16_t dmin;
  std::uint8_t scales[kKScaleSize];
  std::uint8_t qh[kQK_K / 8];
  std::uint8_t qs[kQK_K / 2];
};
static_assert(sizeof(BlockQ5_K) == 176);

struct BlockQ6_K {
  std::uint8_t ql[kQK_K / 2];
  std::uint8_t qh[kQK_K / 4];
  std::int8_t scales[kQK_K / 16];
  std::uint16_t d;
};
static_assert(sizeof(BlockQ6_K) == 210);

inline constexpr int kQK4_NL = 32;
struct BlockIq4Nl {
  std::uint16_t d;              // fp16
  std::uint8_t qs[kQK4_NL / 2];  // indices into kIq4NlValues: low nibbles 0..15, high 16..31
};
static_assert(sizeof(BlockIq4Nl) == 18);

// The IQ4_NL non-linear code book (ggml kvalues_iq4nl).
inline constexpr std::int8_t kIq4NlValues[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                                 1,    13,   25,  38,  53,  69,  89,  113};

inline constexpr int kQK_NVFP4 = 64;
inline constexpr int kQK_NVFP4_SUB = 16;
struct BlockNvfp4 {
  std::uint8_t d[kQK_NVFP4 / kQK_NVFP4_SUB];  // UE4M3 scales
  std::uint8_t qs[kQK_NVFP4 / 2];             // packed E2M1
};
static_assert(sizeof(BlockNvfp4) == 36);

// ---------------------------------------------------------------------------
// Row dequantization
// ---------------------------------------------------------------------------

// True when dequantize_row supports the type.
bool can_dequantize(gguf::GgmlType type) noexcept;

// Bytes occupied by a row of n elements. n must be a multiple of the block size.
std::size_t row_bytes(gguf::GgmlType type, std::int64_t n);

// Dequantizes n consecutive elements starting at src (which must be the start
// of a block). Throws std::invalid_argument for unsupported types or a length
// that is not a multiple of the block size.
void dequantize_row(gguf::GgmlType type, const void* src, float* dst, std::int64_t n);

}  // namespace doli::cpu
