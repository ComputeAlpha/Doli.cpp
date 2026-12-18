#pragma once

// Device-side weight decoding. Every format is read in groups of 8
// consecutive values of one row (8 divides every block size we use), so the
// mat-vec and the tiled mat-mul share one decoder per type. Values equal the
// CPU reference (backend/cpu/quant.h) bit for bit: the decode itself is exact
// in f32.

#include <cstdint>

#include <cuda_fp16.h>

namespace doli::cuda::q {

struct BlockQ8_0 {
  std::uint16_t d;
  std::int8_t qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34);

struct BlockQ4_K {
  std::uint16_t d;
  std::uint16_t dmin;
  std::uint8_t scales[12];
  std::uint8_t qs[128];
};
static_assert(sizeof(BlockQ4_K) == 144);

struct BlockQ5_K {
  std::uint16_t d;
  std::uint16_t dmin;
  std::uint8_t scales[12];
  std::uint8_t qh[32];
  std::uint8_t qs[128];
};
static_assert(sizeof(BlockQ5_K) == 176);

struct BlockNvfp4 {
  std::uint8_t d[4];
  std::uint8_t qs[32];
};
static_assert(sizeof(BlockNvfp4) == 36);

// Type tags for templates (values mirror gguf::GgmlType where it matters only
// for dispatch; kernels never see the enum).
enum class WType { F32, F16, BF16, Q8_0, Q4_K, Q5_K, NVFP4 };

__device__ __forceinline__ float h2f(std::uint16_t h) { return __half2float(__ushort_as_half(h)); }
__device__ __forceinline__ float bf2f(std::uint16_t b) {
  return __uint_as_float(static_cast<std::uint32_t>(b) << 16);
}

// UE4M3 scale times 0.5 (ggml stores FP4 values doubled). Exact.
__device__ __forceinline__ float ue4m3_half(std::uint8_t x) {
  if (x == 0 || x == 0x7F) return 0.0f;
  const std::uint32_t e = (x >> 3) & 0xF, m = x & 7;
  if (e == 0) return static_cast<float>(m) * (1.0f / 1024.0f);  // m * 2^-9 * 0.5
  // (1 + m/8) * 2^(e-7) * 0.5 = 2^(e-8) * (1 + m/8)
  return __uint_as_float(((e + 119u) << 23) | (m << 20));
}

// 2x the E2M1 value of a 4-bit code {0,1,2,3,4,6,8,12} with sign bit 8.
// The code's (exponent, mantissa) placed in the low exponent and top mantissa
// bits of an FP16 is that value times 2^-15, for normal and subnormal codes
// alike, so this is exact.
__device__ __forceinline__ float fp4x2(std::uint32_t code) {
  const auto h = static_cast<unsigned short>(((code & 0x7u) << 9) | ((code & 0x8u) << 12));
  return __half2float(__ushort_as_half(h)) * 32768.0f;
}

__device__ __forceinline__ void scale_min_k4(int j, const std::uint8_t* q, float& d, float& m) {
  if (j < 4) {
    d = static_cast<float>(q[j] & 63);
    m = static_cast<float>(q[j + 4] & 63);
  } else {
    d = static_cast<float>((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
    m = static_cast<float>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
  }
}

// Decodes values [k, k+8) of a row starting at `row` (k a multiple of 8).
template <WType T>
__device__ __forceinline__ void dq8(const void* row, int k, float (&v)[8]);

template <>
__device__ __forceinline__ void dq8<WType::F32>(const void* row, int k, float (&v)[8]) {
  const float4* p = reinterpret_cast<const float4*>(static_cast<const float*>(row) + k);
  const float4 a = p[0], b = p[1];
  v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
}

template <>
__device__ __forceinline__ void dq8<WType::F16>(const void* row, int k, float (&v)[8]) {
  const uint4 u = *reinterpret_cast<const uint4*>(static_cast<const std::uint16_t*>(row) + k);
  const std::uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[2 * i] = h2f(static_cast<std::uint16_t>(w[i] & 0xFFFF));
    v[2 * i + 1] = h2f(static_cast<std::uint16_t>(w[i] >> 16));
  }
}

template <>
__device__ __forceinline__ void dq8<WType::BF16>(const void* row, int k, float (&v)[8]) {
  const uint4 u = *reinterpret_cast<const uint4*>(static_cast<const std::uint16_t*>(row) + k);
  const std::uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[2 * i] = __uint_as_float(w[i] << 16);
    v[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
  }
}

template <>
__device__ __forceinline__ void dq8<WType::Q8_0>(const void* row, int k, float (&v)[8]) {
  const BlockQ8_0* b = static_cast<const BlockQ8_0*>(row) + (k >> 5);
  const float d = h2f(b->d);
  // qs + 8s is 2-byte aligned only.
  const std::uint16_t* q = reinterpret_cast<const std::uint16_t*>(b->qs + (k & 31));
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const std::uint16_t w = q[i];
    v[2 * i] = d * static_cast<float>(static_cast<std::int8_t>(w & 0xFF));
    v[2 * i + 1] = d * static_cast<float>(static_cast<std::int8_t>(w >> 8));
  }
}

template <>
__device__ __forceinline__ void dq8<WType::NVFP4>(const void* row, int k, float (&v)[8]) {
  const BlockNvfp4* b = static_cast<const BlockNvfp4*>(row) + (k >> 6);
  const int s = (k >> 4) & 3;   // sub-block of 16
  const int hi = (k >> 3) & 1;  // low nibbles: values 0..7, high nibbles: 8..15
  const float d = ue4m3_half(b->d[s]);
  const std::uint32_t* q = reinterpret_cast<const std::uint32_t*>(b->qs + s * 8);
  const std::uint32_t w0 = q[0], w1 = q[1];
  const int sh = hi * 4;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = d * fp4x2((w0 >> (8 * i + sh)) & 0xF);
    v[4 + i] = d * fp4x2((w1 >> (8 * i + sh)) & 0xF);
  }
}

template <>
__device__ __forceinline__ void dq8<WType::Q4_K>(const void* row, int k, float (&v)[8]) {
  const BlockQ4_K* b = static_cast<const BlockQ4_K*>(row) + (k >> 8);
  const int i = k & 255;
  const int j = i >> 5;  // sub-block of 32: low nibbles for even j, high for odd
  const int l = i & 31;  // multiple of 8
  float sc, mn;
  scale_min_k4(j, b->scales, sc, mn);
  const float d = h2f(b->d) * sc;
  const float m = h2f(b->dmin) * mn;
  const uint2 ql = *reinterpret_cast<const uint2*>(b->qs + (j >> 1) * 32 + l);
  const std::uint32_t qlw[2] = {ql.x, ql.y};
  const int sh = (j & 1) * 4;
#pragma unroll
  for (int w = 0; w < 2; ++w) {
#pragma unroll
    for (int t = 0; t < 4; ++t) v[4 * w + t] = d * static_cast<float>((qlw[w] >> (8 * t + sh)) & 0xF) - m;
  }
}

template <>
__device__ __forceinline__ void dq8<WType::Q5_K>(const void* row, int k, float (&v)[8]) {
  const BlockQ5_K* b = static_cast<const BlockQ5_K*>(row) + (k >> 8);
  const int i = k & 255;
  const int j = i >> 5;  // sub-block of 32
  const int l = i & 31;  // multiple of 8
  float sc, mn;
  scale_min_k4(j, b->scales, sc, mn);
  const float d = h2f(b->d) * sc;
  const float m = h2f(b->dmin) * mn;
  const uint2 ql = *reinterpret_cast<const uint2*>(b->qs + (j >> 1) * 32 + l);
  const uint2 qh = *reinterpret_cast<const uint2*>(b->qh + l);
  const std::uint32_t qlw[2] = {ql.x, ql.y}, qhw[2] = {qh.x, qh.y};
  const int sh = (j & 1) * 4;
#pragma unroll
  for (int w = 0; w < 2; ++w) {
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const std::uint32_t lo = (qlw[w] >> (8 * t + sh)) & 0xF;
      const std::uint32_t h = (qhw[w] >> (8 * t + j)) & 1;
      v[4 * w + t] = d * static_cast<float>(lo + 16 * h) - m;
    }
  }
}

// Mat-vec unit: a lane reads kUnit<T> consecutive values per step and adds
// their dot product with x to acc. NVFP4 uses whole 16-value sub-blocks and
// factors the scale out of the sum; the others decode 8 values with dq8.
template <WType T>
inline constexpr int kUnit = 8;
template <>
inline constexpr int kUnit<WType::NVFP4> = 16;

__device__ __forceinline__ float dot8x(const float (&w)[8], const float* x) {
  const float4 a = reinterpret_cast<const float4*>(x)[0];
  const float4 b = reinterpret_cast<const float4*>(x)[1];
  float s = w[0] * a.x;
  s = fmaf(w[1], a.y, s);
  s = fmaf(w[2], a.z, s);
  s = fmaf(w[3], a.w, s);
  s = fmaf(w[4], b.x, s);
  s = fmaf(w[5], b.y, s);
  s = fmaf(w[6], b.z, s);
  s = fmaf(w[7], b.w, s);
  return s;
}

// E2M1 codes of one byte (low nibble: element j, high nibble: element j+8)
// as two FP16 values. Placing (exponent, mantissa) in the low exponent and
// top mantissa bits of an FP16 gives the doubled E2M1 value times 2^-15 for
// normal and subnormal codes alike, so value = half * 2^15, exactly.
__device__ __forceinline__ float2 fp4_pair(std::uint32_t b) {
  const auto lo = static_cast<unsigned short>(((b & 0x7u) << 9) | ((b & 0x8u) << 12));
  const auto hi = static_cast<unsigned short>(((b & 0x70u) << 5) | ((b & 0x80u) << 8));
  return __half22float2(__halves2half2(__ushort_as_half(lo), __ushort_as_half(hi)));
}

template <WType T, int NT>
struct Unit {
  static __device__ __forceinline__ void dot(const void* row, int u, const float* x,
                                             long long x_stride, float (&acc)[NT]) {
    float v[8];
    dq8<T>(row, u * 8, v);
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] += dot8x(v, x + t * x_stride + u * 8);
  }
  // Same, with one pointer per token row.
  static __device__ __forceinline__ void dotp(const void* row, int u, const float* const (&xp)[NT],
                                              float (&acc)[NT]) {
    float v[8];
    dq8<T>(row, u * 8, v);
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] += dot8x(v, xp[t] + u * 8);
  }
};

template <int NT>
struct Unit<WType::NVFP4, NT> {
  static __device__ __forceinline__ void dot(const void* row, int u, const float* x,
                                             long long x_stride, float (&acc)[NT]) {
    const BlockNvfp4* b = static_cast<const BlockNvfp4*>(row) + (u >> 2);
    const int s = u & 3;
    const float d = ue4m3_half(b->d[s]) * 32768.0f;
    const std::uint32_t* q = reinterpret_cast<const std::uint32_t*>(b->qs + s * 8);
    const std::uint32_t w0 = q[0], w1 = q[1];
    float2 f[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) f[j] = fp4_pair(((j < 4 ? w0 : w1) >> (8 * (j & 3))) & 0xFFu);
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = fmaf(dot16(f, x + t * x_stride + u * 16), d, acc[t]);
  }
  static __device__ __forceinline__ void dotp(const void* row, int u, const float* const (&xp)[NT],
                                              float (&acc)[NT]) {
    const BlockNvfp4* b = static_cast<const BlockNvfp4*>(row) + (u >> 2);
    const int s = u & 3;
    const float d = ue4m3_half(b->d[s]) * 32768.0f;
    const std::uint32_t* q = reinterpret_cast<const std::uint32_t*>(b->qs + s * 8);
    const std::uint32_t w0 = q[0], w1 = q[1];
    float2 f[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) f[j] = fp4_pair(((j < 4 ? w0 : w1) >> (8 * (j & 3))) & 0xFFu);
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = fmaf(dot16(f, xp[t] + u * 16), d, acc[t]);
  }
  // The 16 values of one unit against x[0..16): low halves pair with x[0..8),
  // high halves with x[8..16).
  static __device__ __forceinline__ float dot16(const float2 (&f)[8], const float* x) {
    {
      const float4* xv = reinterpret_cast<const float4*>(x);
      const float4 x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];
      const float xs[16] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w,
                            x2.x, x2.y, x2.z, x2.w, x3.x, x3.y, x3.z, x3.w};
      float sum = 0.0f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        sum = fmaf(f[j].x, xs[j], sum);
        sum = fmaf(f[j].y, xs[j + 8], sum);
      }
      return sum;
    }
  }
};

}  // namespace doli::cuda::q
