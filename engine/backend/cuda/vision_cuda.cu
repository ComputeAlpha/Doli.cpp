// Qwen4 vision tower on CUDA (vision_cuda.h). Two kernel sets: portable WMMA
// kernels (16x16x16 FP16, FP32 accumulate; sm_70, the Titan V) and sm_80+
// kernels on mma.sync / ldmatrix / cp.async (the 3080 Ti), which keep the
// flash-attention state in registers and accumulate the low FP16 parts in
// FP16 within a K step. DOLI_VISION_PORTABLE=1 forces the WMMA set.

#include "backend/cuda/vision_cuda.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>

#include <cuda_fp16.h>
#include <mma.h>

#include "backend/cuda/cuda_check.h"

namespace doli::cuda {

namespace {

using namespace nvcuda;
using i64 = std::int64_t;

constexpr int kWarp = 32;
constexpr int kD = 72;     // head size this path handles
constexpr int kDP = 80;    // head rows padded to a multiple of 16
constexpr int kQuarter = kD / 4;
constexpr int kChunkRows = 2048;  // tokens per QKV / FFN pass (bounds the scratch buffer)

inline std::size_t align_up(std::size_t v, std::size_t a) { return (v + a - 1) / a * a; }
inline i64 round_up(i64 v, i64 a) { return (v + a - 1) / a * a; }

// True if the calling thread has a current CUDA context (driver API
// cuCtxGetCurrent, through the runtime's entry-point lookup).
bool thread_has_context() {
  using Fn = int (*)(void**);
  static const Fn fn = [] {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q{};
    if (cudaGetDriverEntryPoint("cuCtxGetCurrent", &p, cudaEnableDefault, &q) != cudaSuccess ||
        q != cudaDriverEntryPointSuccess)
      return Fn{nullptr};
    return reinterpret_cast<Fn>(p);
  }();
  void* ctx = nullptr;
  return fn ? fn(&ctx) == 0 && ctx != nullptr : true;
}

// Makes `dev` current and restores the caller's device afterwards, but only
// if the thread had a context: setting device 0 back by default would create
// a context (about 250 MB) on a card the configuration does not use.
struct DeviceGuard {
  int prev = -1;
  bool restore = false;
  explicit DeviceGuard(int dev) {
    if (thread_has_context()) {
      DOLI_CUDA_CHECK(cudaGetDevice(&prev));
      restore = prev != dev;
    }
    DOLI_CUDA_CHECK(cudaSetDevice(dev));
  }
  ~DeviceGuard() {
    if (restore) cudaSetDevice(prev);
  }
};

// ---------------------------------------------------------------------------
// Device helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
#if __CUDA_ARCH__ >= 800
  const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
  const int n = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(n));
#else
  *reinterpret_cast<uint4*>(smem) = valid ? *reinterpret_cast<const uint4*>(gmem) : make_uint4(0, 0, 0, 0);
#endif
}
__device__ __forceinline__ void cp_async_commit() {
#if __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::);
#endif
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}

// mma.sync / ldmatrix (sm_80 kernels only).
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma_f32(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
#if __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ void mma_f16(unsigned (&d)[2], const unsigned (&a)[4], unsigned b0, unsigned b1) {
#if __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
               : "+r"(d[0]), "+r"(d[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ void mma_k8_f32(float (&d)[4], unsigned a0, unsigned a1, unsigned b0) {
#if __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(b0));
#endif
}
__device__ __forceinline__ void mma_k8_f16(unsigned (&d)[2], unsigned a0, unsigned a1, unsigned b0) {
#if __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
               : "+r"(d[0]), "+r"(d[1])
               : "r"(a0), "r"(a1), "r"(b0));
#endif
}
__device__ __forceinline__ void ldsm_x4(unsigned (&r)[4], const void* p) {
#if __CUDA_ARCH__ >= 800
  const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(s));
#endif
}
__device__ __forceinline__ void ldsm_x4_t(unsigned (&r)[4], const void* p) {
#if __CUDA_ARCH__ >= 800
  const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(s));
#endif
}
__device__ __forceinline__ unsigned pack_half2(__half a, __half b) {
  return static_cast<unsigned>(__half_as_ushort(a)) | (static_cast<unsigned>(__half_as_ushort(b)) << 16);
}
__device__ __forceinline__ float2 unpack_half2(unsigned v) {
  return __half22float2(*reinterpret_cast<const __half2*>(&v));
}

#endif  // sm_80 helpers

// FP32 -> high and low FP16 parts; flags values FP16 cannot hold (and NaN).
__device__ __forceinline__ void split_half(float v, __half& hi, __half& lo, int* ovf) {
  if (!(fabsf(v) <= 65504.0f)) *ovf = 1;
  hi = __float2half_rn(v);
  lo = __float2half_rn(v - __half2float(hi));
}

// ggml's CPU GELU (GGML_GELU_FP16): x <= -10 -> 0, x >= 10 -> x, otherwise
// its FP16 table of the tanh form.
__device__ __forceinline__ float gelu_ggml(float v, const float* tab) {
  if (v <= -10.0f) return 0.0f;
  if (v >= 10.0f) return v;
  return tab[__half_as_ushort(__float2half_rn(v))];
}

// ---------------------------------------------------------------------------
// GEMM: Y[m][n] = sum_k A[m][k] W[n][k], A as FP16 high (+ low) parts, W FP16.
// Portable (WMMA) version: 128 x 64 tile per block of 8 warps (4 x 2, 32 x 32
// each), K steps of 32, kStages-deep cp.async pipeline (synchronous copies
// before sm_80). N % 64 == 0, K % 32 == 0; rows past M read
// as zero and are not written.
// ---------------------------------------------------------------------------

constexpr int kBM = 128, kBN = 64, kBK = 32, kLd = kBK + 8, kStages = 3, kStLd = kBN + 4;

enum Epilogue { kStore = 0, kAdd = 1, kGeluSplit = 2 };

struct GemmArgs {
  const __half* ahi = nullptr;
  const __half* alo = nullptr;
  int lda = 0;
  const __half* w = nullptr;  // [N][K]
  int M = 0, N = 0, K = 0;
  const float* bias = nullptr;  // [N] or null
  float* y = nullptr;           // kStore / kAdd
  int ldy = 0;
  __half* yhi = nullptr;  // kGeluSplit
  __half* ylo = nullptr;
  const float* gelu = nullptr;
  int* ovf = nullptr;
};

template <bool kLo>
constexpr int gemm_smem_bytes() {
  const int loop = kStages * ((kLo ? 2 : 1) * kBM + kBN) * kLd * 2;
  const int stage = kBM * kStLd * 4;
  return loop > stage ? loop : stage;
}

template <bool kLo, int kEp>
__global__ void __launch_bounds__(256) gemm_kernel(const GemmArgs a) {
  extern __shared__ __align__(128) unsigned char smem[];
  __half* sa = reinterpret_cast<__half*>(smem);           // [kStages][kBM][kLd]
  __half* sl = sa + kStages * kBM * kLd;                  // low part (kLo)
  __half* sb = sl + (kLo ? kStages * kBM * kLd : 0);      // [kStages][kBN][kLd]
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid / kWarp;
  const int wm = warp & 3, wn = warp >> 2;
  const int m0 = static_cast<int>(blockIdx.y) * kBM;
  const int n0 = static_cast<int>(blockIdx.x) * kBN;

  constexpr int kCpr = kBK / 8;  // 16-byte chunks per tile row
  auto load = [&](int st, int k0) {
#pragma unroll
    for (int i = 0; i < kBM * kCpr / 256; ++i) {
      const int c = tid + i * 256;
      const int r = c / kCpr, kc = (c % kCpr) * 8;
      const bool ok = m0 + r < a.M;
      const std::size_t off = static_cast<std::size_t>(ok ? m0 + r : 0) * a.lda + k0 + kc;
      cp_async16(sa + (st * kBM + r) * kLd + kc, a.ahi + off, ok);
      if constexpr (kLo) cp_async16(sl + (st * kBM + r) * kLd + kc, a.alo + off, ok);
    }
#pragma unroll
    for (int i = 0; i < kBN * kCpr / 256; ++i) {
      const int c = tid + i * 256;
      const int r = c / kCpr, kc = (c % kCpr) * 8;
      cp_async16(sb + (st * kBN + r) * kLd + kc, a.w + static_cast<std::size_t>(n0 + r) * a.K + k0 + kc, true);
    }
  };

  const int nk = a.K / kBK;
#pragma unroll
  for (int s = 0; s < kStages - 1; ++s) {
    if (s < nk) load(s, s * kBK);
    cp_async_commit();
  }
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

  for (int kt = 0; kt < nk; ++kt) {
    cp_async_wait<kStages - 2>();
    __syncthreads();
    const int nx = kt + kStages - 1;
    if (nx < nk) load(nx % kStages, nx * kBK);
    cp_async_commit();
    const int st = kt % kStages;
    // Each K block into a fresh accumulator, then added in IEEE f32 (inside
    // an MMA a large running sum would truncate the products it absorbs).
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> part[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < 2; ++j) wmma::fill_fragment(part[i][j], 0.0f);
#pragma unroll
    for (int kk = 0; kk < kBK; kk += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> ah[2], al[2];
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        wmma::load_matrix_sync(ah[i], sa + (st * kBM + wm * 32 + i * 16) * kLd + kk, kLd);
        if constexpr (kLo) wmma::load_matrix_sync(al[i], sl + (st * kBM + wm * 32 + i * 16) * kLd + kk, kLd);
      }
#pragma unroll
      for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(b[j], sb + (st * kBN + wn * 32 + j * 16) * kLd + kk, kLd);
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          if constexpr (kLo) wmma::mma_sync(part[i][j], al[i], b[j], part[i][j]);
          wmma::mma_sync(part[i][j], ah[i], b[j], part[i][j]);
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int e = 0; e < acc[i][j].num_elements; ++e) acc[i][j].x[e] += part[i][j].x[e];
  }
  cp_async_wait<0>();
  __syncthreads();
  float* st = reinterpret_cast<float*>(smem);  // [kBM][kStLd]
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 2; ++j)
      wmma::store_matrix_sync(st + (wm * 32 + i * 16) * kStLd + wn * 32 + j * 16, acc[i][j], kStLd,
                              wmma::mem_row_major);
  __syncthreads();
  for (int idx = tid; idx < kBM * kBN; idx += 256) {
    const int r = idx / kBN, c = idx % kBN;
    const int m = m0 + r, n = n0 + c;
    if (m >= a.M) continue;
    float v = st[r * kStLd + c];
    if (a.bias) v += a.bias[n];
    if constexpr (kEp == kStore) {
      a.y[static_cast<std::size_t>(m) * a.ldy + n] = v;
    } else if constexpr (kEp == kAdd) {
      float& o = a.y[static_cast<std::size_t>(m) * a.ldy + n];
      o = o + v;
    } else {
      __half h, l;
      split_half(gelu_ggml(v, a.gelu), h, l, a.ovf);
      a.yhi[static_cast<std::size_t>(m) * a.ldy + n] = h;
      a.ylo[static_cast<std::size_t>(m) * a.ldy + n] = l;
    }
  }
}

// ---------------------------------------------------------------------------
// GEMM for sm_80 and newer: 128 x 128 tile per block of 8 warps (2 x 4, 64 x
// 32 each), K steps of 32, 3-stage cp.async pipeline, mma.sync + ldmatrix.
// The low part accumulates in FP16 within each K step (2^-11 of the result;
// half the MMA cost on GA102), the high part in a fresh FP32 accumulator;
// both join the running FP32 sum after each K step. N % 128 == 0.
// ---------------------------------------------------------------------------

constexpr int k8BM = 128, k8BN = 128, k8StLd = k8BN + 4;

template <bool kLo>
constexpr int gemm80_smem_bytes() {
  const int loop = kStages * ((kLo ? 2 : 1) * k8BM + k8BN) * kLd * 2;
  const int stage = k8BM * k8StLd * 4;
  return loop > stage ? loop : stage;
}

template <bool kLo, int kEp>
__global__ void __launch_bounds__(256, 1) gemm80_kernel(const GemmArgs a) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  extern __shared__ __align__(128) unsigned char smem[];
  __half* sa = reinterpret_cast<__half*>(smem);       // [kStages][k8BM][kLd]
  __half* sl = sa + kStages * k8BM * kLd;             // low part (kLo)
  __half* sb = sl + (kLo ? kStages * k8BM * kLd : 0);  // [kStages][k8BN][kLd]
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid / kWarp, lane = tid % kWarp;
  const int wm = warp & 1, wn = warp >> 1;
  const int lm = lane >> 3, lr = lane & 7;
  const int m0 = static_cast<int>(blockIdx.y) * k8BM;
  const int n0 = static_cast<int>(blockIdx.x) * k8BN;
  constexpr int kCpr = kBK / 8;

  auto load = [&](int st, int k0) {
#pragma unroll
    for (int i = 0; i < k8BM * kCpr / 256; ++i) {
      const int c = tid + i * 256;
      const int r = c / kCpr, kc = (c % kCpr) * 8;
      const bool ok = m0 + r < a.M;
      const std::size_t off = static_cast<std::size_t>(ok ? m0 + r : 0) * a.lda + k0 + kc;
      cp_async16(sa + (st * k8BM + r) * kLd + kc, a.ahi + off, ok);
      if constexpr (kLo) cp_async16(sl + (st * k8BM + r) * kLd + kc, a.alo + off, ok);
    }
#pragma unroll
    for (int i = 0; i < k8BN * kCpr / 256; ++i) {
      const int c = tid + i * 256;
      const int r = c / kCpr, kc = (c % kCpr) * 8;
      cp_async16(sb + (st * k8BN + r) * kLd + kc, a.w + static_cast<std::size_t>(n0 + r) * a.K + k0 + kc, true);
    }
  };

  const int nk = a.K / kBK;
#pragma unroll
  for (int s = 0; s < kStages - 1; ++s) {
    if (s < nk) load(s, s * kBK);
    cp_async_commit();
  }
  float acc[4][4][4] = {};
  for (int kt = 0; kt < nk; ++kt) {
    cp_async_wait<kStages - 2>();
    __syncthreads();
    const int nx = kt + kStages - 1;
    if (nx < nk) load(nx % kStages, nx * kBK);
    cp_async_commit();
    const int st = kt % kStages;
    float part[4][4][4] = {};
    unsigned lo[4][4][2] = {};
#pragma unroll
    for (int kk = 0; kk < kBK; kk += 16) {
      unsigned b[2][4];
#pragma unroll
      for (int p = 0; p < 2; ++p)
        ldsm_x4(b[p], sb + (st * k8BN + wn * 32 + p * 16 + (lm >> 1) * 8 + lr) * kLd + kk + (lm & 1) * 8);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int row = st * k8BM + wm * 64 + i * 16 + (lm & 1) * 8 + lr;
        unsigned ah[4];
        ldsm_x4(ah, sa + row * kLd + kk + (lm >> 1) * 8);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          mma_f32(part[i][2 * p], ah, b[p][0], b[p][1]);
          mma_f32(part[i][2 * p + 1], ah, b[p][2], b[p][3]);
        }
        if constexpr (kLo) {
          unsigned al[4];
          ldsm_x4(al, sl + row * kLd + kk + (lm >> 1) * 8);
#pragma unroll
          for (int p = 0; p < 2; ++p) {
            mma_f16(lo[i][2 * p], al, b[p][0], b[p][1]);
            mma_f16(lo[i][2 * p + 1], al, b[p][2], b[p][3]);
          }
        }
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 x = unpack_half2(lo[i][j][0]), y = unpack_half2(lo[i][j][1]);
        acc[i][j][0] += part[i][j][0] + x.x;
        acc[i][j][1] += part[i][j][1] + x.y;
        acc[i][j][2] += part[i][j][2] + y.x;
        acc[i][j][3] += part[i][j][3] + y.y;
      }
  }
  cp_async_wait<0>();
  __syncthreads();
  float* stg = reinterpret_cast<float*>(smem);  // [k8BM][k8StLd]
  {
    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float* p = stg + (wm * 64 + i * 16 + g) * k8StLd + wn * 32 + j * 8 + 2 * t;
        *reinterpret_cast<float2*>(p) = make_float2(acc[i][j][0], acc[i][j][1]);
        *reinterpret_cast<float2*>(p + 8 * k8StLd) = make_float2(acc[i][j][2], acc[i][j][3]);
      }
  }
  __syncthreads();
  // Two adjacent columns per thread.
  for (int idx = tid; idx < k8BM * k8BN / 2; idx += 256) {
    const int r = idx / (k8BN / 2), c = (idx % (k8BN / 2)) * 2;
    const int m = m0 + r, n = n0 + c;
    if (m >= a.M) continue;
    float v0 = stg[r * k8StLd + c], v1 = stg[r * k8StLd + c + 1];
    if (a.bias) {
      v0 += a.bias[n];
      v1 += a.bias[n + 1];
    }
    const std::size_t o = static_cast<std::size_t>(m) * a.ldy + n;
    if constexpr (kEp == kStore) {
      *reinterpret_cast<float2*>(a.y + o) = make_float2(v0, v1);
    } else if constexpr (kEp == kAdd) {
      const float2 y = *reinterpret_cast<const float2*>(a.y + o);
      *reinterpret_cast<float2*>(a.y + o) = make_float2(y.x + v0, y.y + v1);
    } else {
      __half h0, l0, h1, l1;
      split_half(gelu_ggml(v0, a.gelu), h0, l0, a.ovf);
      split_half(gelu_ggml(v1, a.gelu), h1, l1, a.ovf);
      *reinterpret_cast<unsigned*>(a.yhi + o) = pack_half2(h0, h1);
      *reinterpret_cast<unsigned*>(a.ylo + o) = pack_half2(l0, l1);
    }
  }
#endif
}

// ---------------------------------------------------------------------------
// Flash attention, one head and 64 queries per block of 4 warps (16 queries
// each), 64-key tiles. q (high and low part), k, v: [H][Tp][kDP] FP16 rows,
// zero past T and past kD. Output: [T][H * kD] as FP16 high and low parts.
// Per tile: S = Q K^T (WMMA, f32), staged to the warp's scratch; online
// softmax there (lane pair per row); P as FP16 high and low parts; P V
// into fresh accumulators, added to the f32 O rows the lanes hold.
// ---------------------------------------------------------------------------

constexpr int kAttnQ = 64, kAttnKV = 64, kKvLd = kDP + 8, kSLd = kAttnKV + 4, kOLd = kDP + 4, kPLd = kAttnKV + 8;
constexpr int kScratchFloats = 16 * kOLd;  // also holds S [16][kSLd] and P (2 x [16][kPLd] halves)
constexpr int kAttnSmem = 2 * kAttnKV * kKvLd * 2 + 4 * kScratchFloats * 4;
static_assert(16 * kSLd <= kScratchFloats && 2 * 16 * kPLd * 2 <= kScratchFloats * 4);

__global__ void __launch_bounds__(128, 2)
    attn_kernel(const __half* __restrict__ qh, const __half* __restrict__ ql, const __half* __restrict__ kg,
                const __half* __restrict__ vg, int T, int Tp, int H, float scale, __half* __restrict__ ohi,
                __half* __restrict__ olo, int* ovf) {
  extern __shared__ __align__(128) unsigned char smem[];
  __half* ks = reinterpret_cast<__half*>(smem);  // [kAttnKV][kKvLd]
  __half* vs = ks + kAttnKV * kKvLd;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid / kWarp, lane = tid % kWarp;
  float* scr = reinterpret_cast<float*>(vs + kAttnKV * kKvLd) + warp * kScratchFloats;
  __half* ph = reinterpret_cast<__half*>(scr);
  __half* pl = ph + 16 * kPLd;
  const int hd = static_cast<int>(blockIdx.y);
  const int q0 = static_cast<int>(blockIdx.x) * kAttnQ + warp * 16;
  const std::size_t head = static_cast<std::size_t>(hd) * Tp;

  wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qa[kDP / 16], qb[kDP / 16];
#pragma unroll
  for (int s = 0; s < kDP / 16; ++s) {
    wmma::load_matrix_sync(qa[s], qh + (head + q0) * kDP + s * 16, kDP);
    wmma::load_matrix_sync(qb[s], ql + (head + q0) * kDP + s * 16, kDP);
  }
  const int r = lane >> 1, c = lane & 1;
  float o[kDP / 2];
#pragma unroll
  for (int i = 0; i < kDP / 2; ++i) o[i] = 0.0f;
  float m = -INFINITY, l = 0.0f;

  for (int j0 = 0; j0 < T; j0 += kAttnKV) {
    __syncthreads();  // previous tile's K and V no longer read
    for (int idx = tid; idx < 2 * kAttnKV * (kDP / 8); idx += 128) {
      const int which = idx / (kAttnKV * (kDP / 8));
      const int rem = idx % (kAttnKV * (kDP / 8));
      const int row = rem / (kDP / 8), col = (rem % (kDP / 8)) * 8;
      const __half* src = (which ? vg : kg) + (head + j0 + row) * kDP + col;
      *reinterpret_cast<uint4*>((which ? vs : ks) + row * kKvLd + col) = *reinterpret_cast<const uint4*>(src);
    }
    __syncthreads();
    {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> sacc[kAttnKV / 16];
#pragma unroll
      for (int j = 0; j < kAttnKV / 16; ++j) wmma::fill_fragment(sacc[j], 0.0f);
#pragma unroll
      for (int s = 0; s < kDP / 16; ++s) {
#pragma unroll
        for (int j = 0; j < kAttnKV / 16; ++j) {
          wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kb;
          wmma::load_matrix_sync(kb, ks + j * 16 * kKvLd + s * 16, kKvLd);
          wmma::mma_sync(sacc[j], qb[s], kb, sacc[j]);
          wmma::mma_sync(sacc[j], qa[s], kb, sacc[j]);
        }
      }
#pragma unroll
      for (int j = 0; j < kAttnKV / 16; ++j)
        wmma::store_matrix_sync(scr + j * 16, sacc[j], kSLd, wmma::mem_row_major);
    }
    __syncwarp();
    // Online softmax: lane (r, c) takes keys c, c + 2, ... of row r.
    float sv[kAttnKV / 2];
    float tmax = -INFINITY;
#pragma unroll
    for (int j = 0; j < kAttnKV / 2; ++j) {
      const int col = 2 * j + c;
      const float s = j0 + col < T ? scr[r * kSLd + col] * scale : -INFINITY;
      sv[j] = s;
      tmax = fmaxf(tmax, s);
    }
    tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
    const float mnew = fmaxf(m, tmax);
    const float alpha = expf(m - mnew);
    float sum = 0.0f;
    __syncwarp();  // S read before P overwrites it
#pragma unroll
    for (int j = 0; j < kAttnKV / 2; ++j) {
      const int col = 2 * j + c;
      const float p = expf(sv[j] - mnew);
      sum += p;
      const __half h = __float2half_rn(p);
      ph[r * kPLd + col] = h;
      pl[r * kPLd + col] = __float2half_rn(p - __half2float(h));
    }
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    l = l * alpha + sum;
    m = mnew;
    __syncwarp();
    {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> pv[kDP / 16];
#pragma unroll
      for (int n = 0; n < kDP / 16; ++n) wmma::fill_fragment(pv[n], 0.0f);
#pragma unroll
      for (int s = 0; s < kAttnKV / 16; ++s) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa, pb;
        wmma::load_matrix_sync(pa, ph + s * 16, kPLd);
        wmma::load_matrix_sync(pb, pl + s * 16, kPLd);
#pragma unroll
        for (int n = 0; n < kDP / 16; ++n) {
          wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb;
          wmma::load_matrix_sync(vb, vs + s * 16 * kKvLd + n * 16, kKvLd);
          wmma::mma_sync(pv[n], pb, vb, pv[n]);
          wmma::mma_sync(pv[n], pa, vb, pv[n]);
        }
      }
      __syncwarp();  // P read before the P V rows overwrite it
#pragma unroll
      for (int n = 0; n < kDP / 16; ++n) wmma::store_matrix_sync(scr + n * 16, pv[n], kOLd, wmma::mem_row_major);
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < kDP / 2; ++i) o[i] = o[i] * alpha + scr[r * kOLd + c * (kDP / 2) + i];
    __syncwarp();
  }
  const int t = q0 + r;
  if (t < T) {
    const float inv = l == 0.0f ? 0.0f : 1.0f / l;
    const std::size_t base = static_cast<std::size_t>(t) * H * kD + static_cast<std::size_t>(hd) * kD;
#pragma unroll
    for (int i = 0; i < kDP / 2; ++i) {
      const int d = c * (kDP / 2) + i;
      if (d < kD) {
        __half h, lo;
        split_half(o[i] * inv, h, lo, ovf);
        ohi[base + d] = h;
        olo[base + d] = lo;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Flash attention for sm_80 and newer: the same tiling and math, with
// mma.sync m16n8k16 so S, P and O stay in registers (FlashAttention-2
// layout: the S accumulators of a key pair are P's A fragment). The low
// parts (Q low times K, P low times V) accumulate in FP16 inside a tile
// (they are 2^-11 of the result; on GA102 an FP16-accumulate MMA costs half)
// and join the FP32 sums when the tile is done. K and V tiles double-
// buffered with cp.async.
// ---------------------------------------------------------------------------

constexpr int kF2Smem = 2 * 2 * kAttnKV * kKvLd * 2;


__global__ void __launch_bounds__(128, 2)
    attn_sm80_kernel(const __half* __restrict__ qh, const __half* __restrict__ ql, const __half* __restrict__ kg,
                     const __half* __restrict__ vg, int T, int Tp, int H, float scale, __half* __restrict__ ohi,
                     __half* __restrict__ olo, int* ovf) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  extern __shared__ __align__(128) unsigned char smem[];
  __half* kv = reinterpret_cast<__half*>(smem);  // [2 stages][K, V][kAttnKV][kKvLd]
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid / kWarp, lane = tid % kWarp;
  const int g = lane >> 2, t = lane & 3;
  const int hd = static_cast<int>(blockIdx.y);
  const int q0 = static_cast<int>(blockIdx.x) * kAttnQ + warp * 16;
  const std::size_t head = static_cast<std::size_t>(hd) * Tp;

  unsigned qa[kDP / 16][4], qb[kDP / 16][4];
#pragma unroll
  for (int s = 0; s < kDP / 16; ++s) {
    const std::size_t o = (head + q0 + g) * kDP + 16 * s + 2 * t;
    qa[s][0] = *reinterpret_cast<const unsigned*>(qh + o);
    qa[s][1] = *reinterpret_cast<const unsigned*>(qh + o + 8 * kDP);
    qa[s][2] = *reinterpret_cast<const unsigned*>(qh + o + 8);
    qa[s][3] = *reinterpret_cast<const unsigned*>(qh + o + 8 * kDP + 8);
    qb[s][0] = *reinterpret_cast<const unsigned*>(ql + o);
    qb[s][1] = *reinterpret_cast<const unsigned*>(ql + o + 8 * kDP);
    qb[s][2] = *reinterpret_cast<const unsigned*>(ql + o + 8);
    qb[s][3] = *reinterpret_cast<const unsigned*>(ql + o + 8 * kDP + 8);
  }
  float o[kDP / 8][4];
#pragma unroll
  for (int n = 0; n < kDP / 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

  auto load = [&](int st, int j0) {
    for (int idx = tid; idx < 2 * kAttnKV * (kDP / 8); idx += 128) {
      const int which = idx / (kAttnKV * (kDP / 8));
      const int rem = idx % (kAttnKV * (kDP / 8));
      const int row = rem / (kDP / 8), col = (rem % (kDP / 8)) * 8;
      cp_async16(kv + ((st * 2 + which) * kAttnKV + row) * kKvLd + col,
                 (which ? vg : kg) + (head + j0 + row) * kDP + col, true);
    }
    cp_async_commit();
  };
  const int n_tiles = (T + kAttnKV - 1) / kAttnKV;
  load(0, 0);
  const int lm = lane >> 3, lr = lane & 7;  // ldmatrix: this lane's matrix and row
  for (int it = 0; it < n_tiles; ++it) {
    if (it + 1 < n_tiles) {
      load((it + 1) & 1, (it + 1) * kAttnKV);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();
    const __half* ks = kv + ((it & 1) * 2) * kAttnKV * kKvLd;
    const __half* vs = ks + kAttnKV * kKvLd;
    const int j0 = it * kAttnKV;

    float sc[kAttnKV / 8][4];
    unsigned sl[kAttnKV / 8][2];
#pragma unroll
    for (int n = 0; n < kAttnKV / 8; ++n) {
      sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.0f;
      sl[n][0] = sl[n][1] = 0u;
    }
    // Head dims 0..63 in k16 steps, 64..71 in one k8 step (72..79 are pad).
#pragma unroll
    for (int s = 0; s < kDP / 16; ++s) {
#pragma unroll
      for (int p = 0; p < kAttnKV / 16; ++p) {
        unsigned b[4];
        ldsm_x4(b, ks + (16 * p + (lm >> 1) * 8 + lr) * kKvLd + 16 * s + (lm & 1) * 8);
        if (16 * s + 16 <= kD) {
          mma_f32(sc[2 * p], qa[s], b[0], b[1]);
          mma_f16(sl[2 * p], qb[s], b[0], b[1]);
          mma_f32(sc[2 * p + 1], qa[s], b[2], b[3]);
          mma_f16(sl[2 * p + 1], qb[s], b[2], b[3]);
        } else {
          mma_k8_f32(sc[2 * p], qa[s][0], qa[s][1], b[0]);
          mma_k8_f16(sl[2 * p], qb[s][0], qb[s][1], b[0]);
          mma_k8_f32(sc[2 * p + 1], qa[s][0], qa[s][1], b[2]);
          mma_k8_f16(sl[2 * p + 1], qb[s][0], qb[s][1], b[2]);
        }
      }
    }
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int n = 0; n < kAttnKV / 8; ++n) {
      const float2 a = unpack_half2(sl[n][0]), b = unpack_half2(sl[n][1]);
      const int key = j0 + n * 8 + 2 * t;
      sc[n][0] = key < T ? (sc[n][0] + a.x) * scale : -INFINITY;
      sc[n][1] = key + 1 < T ? (sc[n][1] + a.y) * scale : -INFINITY;
      sc[n][2] = key < T ? (sc[n][2] + b.x) * scale : -INFINITY;
      sc[n][3] = key + 1 < T ? (sc[n][3] + b.y) * scale : -INFINITY;
      mx0 = fmaxf(mx0, fmaxf(sc[n][0], sc[n][1]));
      mx1 = fmaxf(mx1, fmaxf(sc[n][2], sc[n][3]));
    }
#pragma unroll
    for (int x = 1; x <= 2; x <<= 1) {
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, x));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, x));
    }
    const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
    const float al0 = expf(m0 - mn0), al1 = expf(m1 - mn1);
    m0 = mn0;
    m1 = mn1;
    float rs0 = 0.0f, rs1 = 0.0f;
    unsigned pa[kAttnKV / 16][4], pb[kAttnKV / 16][4];
#pragma unroll
    for (int n = 0; n < kAttnKV / 8; ++n) {
      const float p0 = expf(sc[n][0] - mn0), p1 = expf(sc[n][1] - mn0);
      const float p2 = expf(sc[n][2] - mn1), p3 = expf(sc[n][3] - mn1);
      rs0 += p0 + p1;
      rs1 += p2 + p3;
      const __half h0 = __float2half_rn(p0), h1 = __float2half_rn(p1);
      const __half h2 = __float2half_rn(p2), h3 = __float2half_rn(p3);
      const int ks16 = n >> 1, hi = (n & 1) * 2;
      pa[ks16][hi] = pack_half2(h0, h1);
      pa[ks16][hi + 1] = pack_half2(h2, h3);
      pb[ks16][hi] = pack_half2(__float2half_rn(p0 - __half2float(h0)), __float2half_rn(p1 - __half2float(h1)));
      pb[ks16][hi + 1] = pack_half2(__float2half_rn(p2 - __half2float(h2)), __float2half_rn(p3 - __half2float(h3)));
    }
#pragma unroll
    for (int x = 1; x <= 2; x <<= 1) {
      rs0 += __shfl_xor_sync(0xffffffffu, rs0, x);
      rs1 += __shfl_xor_sync(0xffffffffu, rs1, x);
    }
    l0 = l0 * al0 + rs0;
    l1 = l1 * al1 + rs1;

    float pv[kDP / 8][4];
    unsigned pvl[kDP / 8][2];
#pragma unroll
    for (int n = 0; n < kDP / 8; ++n) {
      pv[n][0] = pv[n][1] = pv[n][2] = pv[n][3] = 0.0f;
      pvl[n][0] = pvl[n][1] = 0u;
    }
#pragma unroll
    for (int s = 0; s < kAttnKV / 16; ++s) {
#pragma unroll
      for (int p = 0; p < kDP / 16; ++p) {
        unsigned b[4];
        ldsm_x4_t(b, vs + (16 * s + (lm & 1) * 8 + lr) * kKvLd + 16 * p + (lm >> 1) * 8);
        mma_f32(pv[2 * p], pa[s], b[0], b[1]);
        mma_f16(pvl[2 * p], pb[s], b[0], b[1]);
        if (2 * p + 1 < kD / 8) {  // n tile 9 (dims 72..79) is pad
          mma_f32(pv[2 * p + 1], pa[s], b[2], b[3]);
          mma_f16(pvl[2 * p + 1], pb[s], b[2], b[3]);
        }
      }
    }
#pragma unroll
    for (int n = 0; n < kDP / 8; ++n) {
      const float2 a = unpack_half2(pvl[n][0]), b = unpack_half2(pvl[n][1]);
      o[n][0] = o[n][0] * al0 + (pv[n][0] + a.x);
      o[n][1] = o[n][1] * al0 + (pv[n][1] + a.y);
      o[n][2] = o[n][2] * al1 + (pv[n][2] + b.x);
      o[n][3] = o[n][3] * al1 + (pv[n][3] + b.y);
    }
    __syncthreads();  // this stage is reloaded next iteration
  }
  const float inv0 = l0 == 0.0f ? 0.0f : 1.0f / l0, inv1 = l1 == 0.0f ? 0.0f : 1.0f / l1;
#pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
    const int tok = q0 + g + rr * 8;
    if (tok >= T) continue;
    const float inv = rr ? inv1 : inv0;
    const std::size_t base = static_cast<std::size_t>(tok) * H * kD + static_cast<std::size_t>(hd) * kD;
#pragma unroll
    for (int n = 0; n < kD / 8; ++n) {
      const int d = n * 8 + 2 * t;
      __half h0, l0h, h1, l1h;
      split_half(o[n][rr * 2] * inv, h0, l0h, ovf);
      split_half(o[n][rr * 2 + 1] * inv, h1, l1h, ovf);
      *reinterpret_cast<unsigned*>(ohi + base + d) = pack_half2(h0, h1);
      *reinterpret_cast<unsigned*>(olo + base + d) = pack_half2(l0h, l1h);
    }
  }
#endif
}

// ---------------------------------------------------------------------------
// Element-wise kernels
// ---------------------------------------------------------------------------

// Patch row / column of the patch at merge-order index p.
__device__ __forceinline__ void patch_yx(int p, int gw, int& py, int& px) {
  const int g = p >> 2, q = p & 3;
  py = (g / gw) * 2 + (q >> 1);
  px = (g % gw) * 2 + (q & 1);
}

// LayerNorm (ggml_norm with double sums, then * w + b), one warp per row,
// output split into FP16 high and low parts.
__global__ void ln_split_kernel(const float* __restrict__ x, int rows, int E, const float* __restrict__ w,
                                const float* __restrict__ b, float eps, __half* __restrict__ hi,
                                __half* __restrict__ lo, int* ovf) {
  const int row = static_cast<int>(blockIdx.x) * (blockDim.x / kWarp) + static_cast<int>(threadIdx.x) / kWarp;
  const int lane = static_cast<int>(threadIdx.x) % kWarp;
  if (row >= rows) return;
  const float* xr = x + static_cast<std::size_t>(row) * E;
  double s = 0;
  for (int i = lane; i < E; i += kWarp) s += xr[i];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const float mean = static_cast<float>(s / E);
  double v = 0;
  for (int i = lane; i < E; i += kWarp) {
    const float d = xr[i] - mean;
    v += static_cast<double>(d * d);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const float scale = 1.0f / sqrtf(static_cast<float>(v / E) + eps);
  for (int i = lane; i < E; i += kWarp) {
    const float y = __fadd_rn(__fmul_rn(__fmul_rn(xr[i] - mean, scale), w[i]), b[i]);
    __half h, l;
    split_half(y, h, l, ovf);
    hi[static_cast<std::size_t>(row) * E + i] = h;
    lo[static_cast<std::size_t>(row) * E + i] = l;
  }
}

// h = (h + bias) + position embedding, bilinearly resized (align corners).
__global__ void pos_bias_kernel(float* __restrict__ h, const float* __restrict__ bias,
                                const float* __restrict__ pos, int gw, int pw, int ph, int S, int E) {
  const int p = static_cast<int>(blockIdx.x);
  int py, px;
  patch_yx(p, gw, py, px);
  float* dst = h + static_cast<std::size_t>(p) * E;
  if (pw == S && ph == S) {
    const float* s = pos + (static_cast<std::size_t>(py) * S + px) * E;
    for (int i = static_cast<int>(threadIdx.x); i < E; i += static_cast<int>(blockDim.x))
      dst[i] = (dst[i] + bias[i]) + s[i];
    return;
  }
  const float sfx = pw > 1 && S > 1 ? static_cast<float>(pw - 1) / static_cast<float>(S - 1)
                                    : static_cast<float>(pw) / static_cast<float>(S);
  const float sfy = ph > 1 && S > 1 ? static_cast<float>(ph - 1) / static_cast<float>(S - 1)
                                    : static_cast<float>(ph) / static_cast<float>(S);
  const float fy = static_cast<float>(py) / sfy;
  const float fx = static_cast<float>(px) / sfx;
  int y0 = static_cast<int>(floorf(fy)), x0 = static_cast<int>(floorf(fx));
  int y1 = y0 + 1, x1 = x0 + 1;
  y0 = min(max(y0, 0), S - 1);
  y1 = min(max(y1, 0), S - 1);
  x0 = min(max(x0, 0), S - 1);
  x1 = min(max(x1, 0), S - 1);
  const float dy = fminf(fmaxf(fy - static_cast<float>(y0), 0.0f), 1.0f);
  const float dx = fminf(fmaxf(fx - static_cast<float>(x0), 0.0f), 1.0f);
  const float* pa = pos + (static_cast<std::size_t>(y0) * S + x0) * E;
  const float* pb = pos + (static_cast<std::size_t>(y0) * S + x1) * E;
  const float* pc = pos + (static_cast<std::size_t>(y1) * S + x0) * E;
  const float* pd = pos + (static_cast<std::size_t>(y1) * S + x1) * E;
  for (int i = static_cast<int>(threadIdx.x); i < E; i += static_cast<int>(blockDim.x)) {
    const float pv = pa[i] * (1 - dx) * (1 - dy) + pb[i] * dx * (1 - dy) + pc[i] * (1 - dx) * dy + pd[i] * dx * dy;
    dst[i] = (dst[i] + bias[i]) + pv;
  }
}

// Splits n rows of fused QKV (tokens t0 ...) into per-head rows: vision RoPE
// on Q and K (pair (i, i + 36), i < 18 by the patch row, else the column),
// Q split into FP16 high and low parts, K and V rounded to FP16.
__global__ void rope_split_kernel(const float* __restrict__ qkv, int t0, int gw, int E, int H, int Tp,
                                  const float* __restrict__ cs, const float* __restrict__ sn,
                                  __half* __restrict__ qh, __half* __restrict__ ql, __half* __restrict__ kh,
                                  __half* __restrict__ vh, int* ovf) {
  const int i = static_cast<int>(blockIdx.x);
  const int t = t0 + i;
  int py, px;
  patch_yx(t, gw, py, px);
  const float* rq = qkv + static_cast<std::size_t>(i) * 3 * E;
  const float* rk = rq + E;
  const float* rv = rq + 2 * E;
  for (int w = static_cast<int>(threadIdx.x); w < H * (kD / 2); w += static_cast<int>(blockDim.x)) {
    const int hd = w / (kD / 2), ii = w % (kD / 2);
    const int tab = ii < kQuarter ? py * kQuarter + ii : px * kQuarter + ii - kQuarter;
    const float co = cs[tab], si = sn[tab];
    const int a = hd * kD + ii, b = a + kD / 2;
    const std::size_t dst = (static_cast<std::size_t>(hd) * Tp + t) * kDP + ii;
    {
      const float x0 = rq[a], x1 = rq[b];
      const float y0 = __fsub_rn(__fmul_rn(x0, co), __fmul_rn(x1, si));
      const float y1 = __fadd_rn(__fmul_rn(x0, si), __fmul_rn(x1, co));
      __half h, l;
      split_half(y0, h, l, ovf);
      qh[dst] = h;
      ql[dst] = l;
      split_half(y1, h, l, ovf);
      qh[dst + kD / 2] = h;
      ql[dst + kD / 2] = l;
    }
    {
      const float x0 = rk[a], x1 = rk[b];
      kh[dst] = __float2half_rn(__fsub_rn(__fmul_rn(x0, co), __fmul_rn(x1, si)));
      kh[dst + kD / 2] = __float2half_rn(__fadd_rn(__fmul_rn(x0, si), __fmul_rn(x1, co)));
    }
    vh[dst] = __float2half_rn(rv[a]);
    vh[dst + kD / 2] = __float2half_rn(rv[b]);
  }
}

// ---------------------------------------------------------------------------
// Host side
// ---------------------------------------------------------------------------

// DOLI_VISION_PORTABLE=1 runs the portable (WMMA, sm_70) kernels on sm_80+
// too (tests compare both).
bool portable_kernels() {
  static const bool v = [] {
    const char* e = std::getenv("DOLI_VISION_PORTABLE");
    return e && *e == '1';
  }();
  return v;
}

// sm: the device's compute capability (mma.sync from 80 on).
template <bool kLo, int kEp>
void gemm(const GemmArgs& a, int sm, cudaStream_t s) {
  if (sm >= 80 && !portable_kernels() && a.N % k8BN == 0) {
    const dim3 grid(static_cast<unsigned>(a.N / k8BN), static_cast<unsigned>((a.M + k8BM - 1) / k8BM));
    gemm80_kernel<kLo, kEp><<<grid, 256, gemm80_smem_bytes<kLo>(), s>>>(a);
  } else {
    const dim3 grid(static_cast<unsigned>(a.N / kBN), static_cast<unsigned>((a.M + kBM - 1) / kBM));
    gemm_kernel<kLo, kEp><<<grid, 256, gemm_smem_bytes<kLo>(), s>>>(a);
  }
  DOLI_CUDA_CHECK(cudaGetLastError());
}

template <bool kLo, int kEp>
void gemm_attr() {
  DOLI_CUDA_CHECK(cudaFuncSetAttribute(gemm_kernel<kLo, kEp>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       gemm_smem_bytes<kLo>()));
}
template <bool kLo, int kEp>
void gemm80_attr() {
  DOLI_CUDA_CHECK(cudaFuncSetAttribute(gemm80_kernel<kLo, kEp>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       gemm80_smem_bytes<kLo>()));
}

// A run of weights streamed as one copy, and where its tensors sit in it.
struct Chunk {
  std::size_t off = 0, bytes = 0;  // in the pinned buffer
};

struct LayerLayout {  // offsets within a layer chunk
  std::size_t ln1_w, ln1_b, ln2_w, ln2_b, qkv_w, qkv_b, o_w, o_b, up_w, up_b, down_w, down_b;
};

}  // namespace

struct QwenVisionTower::Impl {
  int dev = 0;
  int sm = 0;  // compute capability, e.g. 86
  int E = 0, H = 0, F = 0, Fp = 0, K = 0, S = 0, L = 0, n_mm = 0, n_out = 0;
  float eps = 0, theta = 0;
  void* host = nullptr;  // pinned
  std::size_t host_bytes = 0, slot_bytes = 0;
  std::vector<Chunk> chunks;  // stem, layers, proj A, proj B, proj C
  LayerLayout ll{};
  std::size_t st_w0 = 0, st_w1 = 0, st_b = 0, st_pos = 0;        // stem
  std::size_t pa_post_w = 0, pa_post_b = 0, pa_b = 0, pa_w = 0;  // proj A: mm0 first half
  std::size_t pb_b = 0, pb_w = 0;                                // proj B: mm0 second half
  std::size_t pc_w = 0, pc_b = 0;                                // proj C: mm2
  std::vector<float> gelu;
  cudaStream_t sc = nullptr, sx = nullptr;
  cudaEvent_t up[2] = {}, done[2] = {};
  double ms = 0;

  ~Impl() {
    for (auto& e : up)
      if (e) cudaEventDestroy(e);
    for (auto& e : done)
      if (e) cudaEventDestroy(e);
    if (sc) cudaStreamDestroy(sc);
    if (sx) cudaStreamDestroy(sx);
    if (host) cudaFreeHost(host);
  }

  struct Work {
    std::size_t slots = 0, h = 0, xhi = 0, xlo = 0, scratch = 0, q = 0, ql = 0, k = 0, v = 0, rope = 0,
                gelu = 0, ovf = 0, total = 0;
  };
  // Workspace for T patches, n_p RoPE positions.
  Work work_layout(i64 T, i64 n_p) const {
    const i64 Tp = round_up(T, kAttnQ);
    const i64 chunk = std::min<i64>(T, kChunkRows);
    const i64 Nt = T / 4;
    Work w;
    std::size_t at = 0;
    auto take = [&](std::size_t bytes) {
      const std::size_t o = at;
      at = align_up(at + bytes, 256);
      return o;
    };
    w.slots = take(2 * slot_bytes);
    w.h = take(static_cast<std::size_t>(T) * E * 4);
    w.xhi = take(static_cast<std::size_t>(T) * E * 2);
    w.xlo = take(static_cast<std::size_t>(T) * E * 2);
    const std::size_t scratch = std::max({static_cast<std::size_t>(chunk) * 3 * E * 4,
                                          static_cast<std::size_t>(chunk) * Fp * 2 * 2,
                                          static_cast<std::size_t>(T) * K * 2,
                                          static_cast<std::size_t>(Nt) * n_out * 4});
    w.scratch = take(scratch);
    const std::size_t qb = static_cast<std::size_t>(H) * Tp * kDP * 2;
    w.q = take(qb);
    w.ql = take(qb);
    w.k = take(qb);
    w.v = take(qb);
    w.rope = take(static_cast<std::size_t>(2) * n_p * kQuarter * 4);
    w.gelu = take(65536 * 4);
    w.ovf = take(4);
    w.total = at;
    return w;
  }
};

QwenVisionTower::QwenVisionTower(int device, const QwenVisionWeights& w) : impl_(std::make_unique<Impl>()) {
  auto& I = *impl_;
  if (w.head_dim != kD || w.n_head * w.head_dim != w.n_embd || w.n_embd % kBN != 0 || w.n_mm != 4 * w.n_embd ||
      w.n_mm % (2 * kBN) != 0 || w.n_out % kBN != 0 || (3 * w.patch * w.patch) % kBK != 0 ||
      static_cast<int>(w.layers.size()) != w.n_layer) {
    throw std::invalid_argument("cuda vision: unsupported tower shape");
  }
  I.dev = device;
  I.E = w.n_embd;
  I.H = w.n_head;
  I.F = w.n_ff;
  I.Fp = static_cast<int>(round_up(w.n_ff, kBN));
  I.K = 3 * w.patch * w.patch;
  I.S = w.pos_side;
  I.L = w.n_layer;
  I.n_mm = w.n_mm;
  I.n_out = w.n_out;
  I.eps = w.eps;
  I.theta = w.rope_theta;
  I.gelu.assign(w.gelu_table, w.gelu_table + 65536);
  const std::size_t E = I.E, Fp = I.Fp, F = I.F, K = I.K, S = I.S, n_mm = I.n_mm, n_out = I.n_out;

  // Layout: each chunk a run of 256-byte aligned tensors.
  std::size_t at = 0;
  auto chunk_begin = [&]() { I.chunks.push_back({at, 0}); };
  auto place = [&](std::size_t bytes) {
    const std::size_t o = at - I.chunks.back().off;
    at = align_up(at + bytes, 256);
    I.chunks.back().bytes = at - I.chunks.back().off;
    return o;
  };
  chunk_begin();
  I.st_w0 = place(E * K * 2);
  I.st_w1 = place(E * K * 2);
  I.st_b = place(E * 4);
  I.st_pos = place(S * S * E * 4);
  for (int il = 0; il < I.L; ++il) {
    chunk_begin();
    LayerLayout ll;
    ll.ln1_w = place(E * 4);
    ll.ln1_b = place(E * 4);
    ll.ln2_w = place(E * 4);
    ll.ln2_b = place(E * 4);
    ll.qkv_w = place(3 * E * E * 2);
    ll.qkv_b = place(3 * E * 4);
    ll.o_w = place(E * E * 2);
    ll.o_b = place(E * 4);
    ll.up_w = place(Fp * E * 2);
    ll.up_b = place(Fp * 4);
    ll.down_w = place(E * Fp * 2);
    ll.down_b = place(E * 4);
    I.ll = ll;
  }
  const std::size_t half_mm = n_mm / 2;
  chunk_begin();
  I.pa_post_w = place(E * 4);
  I.pa_post_b = place(E * 4);
  I.pa_b = place(half_mm * 4);
  I.pa_w = place(half_mm * n_mm * 2);
  chunk_begin();
  I.pb_b = place(half_mm * 4);
  I.pb_w = place(half_mm * n_mm * 2);
  chunk_begin();
  I.pc_w = place(n_out * n_mm * 2);
  I.pc_b = place(n_out * 4);
  I.host_bytes = at;
  for (const auto& c : I.chunks) I.slot_bytes = std::max(I.slot_bytes, c.bytes);

  DeviceGuard g(device);
  DOLI_CUDA_CHECK(cudaHostAlloc(&I.host, I.host_bytes, cudaHostAllocPortable));
  std::memset(I.host, 0, I.host_bytes);
  auto* base = static_cast<unsigned char*>(I.host);
  auto put = [&](std::size_t chunk, std::size_t off, const void* src, std::size_t bytes) {
    std::memcpy(base + I.chunks[chunk].off + off, src, bytes);
  };
  put(0, I.st_w0, w.patch_w0, E * K * 2);
  put(0, I.st_w1, w.patch_w1, E * K * 2);
  put(0, I.st_b, w.patch_b, E * 4);
  put(0, I.st_pos, w.pos, S * S * E * 4);
  for (int il = 0; il < I.L; ++il) {
    const auto& L = w.layers[static_cast<std::size_t>(il)];
    const std::size_t c = 1 + static_cast<std::size_t>(il);
    const auto& ll = I.ll;
    put(c, ll.ln1_w, L.ln1_w, E * 4);
    put(c, ll.ln1_b, L.ln1_b, E * 4);
    put(c, ll.ln2_w, L.ln2_w, E * 4);
    put(c, ll.ln2_b, L.ln2_b, E * 4);
    put(c, ll.qkv_w, L.qkv_w, 3 * E * E * 2);
    put(c, ll.qkv_b, L.qkv_b, 3 * E * 4);
    put(c, ll.o_w, L.o_w, E * E * 2);
    put(c, ll.o_b, L.o_b, E * 4);
    put(c, ll.up_w, L.up_w, F * E * 2);  // rows F .. Fp stay zero
    put(c, ll.up_b, L.up_b, F * 4);
    for (std::size_t r = 0; r < E; ++r)  // columns F .. Fp stay zero
      put(c, ll.down_w + r * Fp * 2, L.down_w + r * F, F * 2);
    put(c, ll.down_b, L.down_b, E * 4);
  }
  const std::size_t ca = 1 + static_cast<std::size_t>(I.L);
  put(ca, I.pa_post_w, w.post_w, E * 4);
  put(ca, I.pa_post_b, w.post_b, E * 4);
  put(ca, I.pa_b, w.mm0_b, half_mm * 4);
  put(ca, I.pa_w, w.mm0_w, half_mm * n_mm * 2);
  put(ca + 1, I.pb_b, w.mm0_b + half_mm, half_mm * 4);
  put(ca + 1, I.pb_w, w.mm0_w + half_mm * n_mm, half_mm * n_mm * 2);
  put(ca + 2, I.pc_w, w.mm2_w, n_out * n_mm * 2);
  put(ca + 2, I.pc_b, w.mm2_b, n_out * 4);

  {
    int major = 0, minor = 0;
    DOLI_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    DOLI_CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
    I.sm = major * 10 + minor;
  }
  DOLI_CUDA_CHECK(cudaStreamCreateWithFlags(&I.sc, cudaStreamNonBlocking));
  DOLI_CUDA_CHECK(cudaStreamCreateWithFlags(&I.sx, cudaStreamNonBlocking));
  for (int i = 0; i < 2; ++i) {
    DOLI_CUDA_CHECK(cudaEventCreateWithFlags(&I.up[i], cudaEventDisableTiming));
    DOLI_CUDA_CHECK(cudaEventCreateWithFlags(&I.done[i], cudaEventDisableTiming));
  }
  gemm_attr<true, kStore>();
  gemm_attr<true, kAdd>();
  gemm_attr<true, kGeluSplit>();
  gemm_attr<false, kStore>();
  gemm_attr<false, kAdd>();
  if (I.sm >= 80) {
    gemm80_attr<true, kStore>();
    gemm80_attr<true, kAdd>();
    gemm80_attr<true, kGeluSplit>();
    gemm80_attr<false, kStore>();
    gemm80_attr<false, kAdd>();
  }
}

QwenVisionTower::~QwenVisionTower() {
  if (impl_) {
    try {
      DeviceGuard g(impl_->dev);
      impl_.reset();
    } catch (...) {
    }
  }
}

int QwenVisionTower::device() const noexcept { return impl_->dev; }
double QwenVisionTower::last_ms() const noexcept { return impl_->ms; }

std::size_t QwenVisionTower::device_bytes(std::int64_t n_patches) const {
  return impl_->work_layout(n_patches, n_patches).total;
}

void QwenVisionTower::encode(const std::uint16_t* patches, int gw, int gh, float* out) {
  auto& I = *impl_;
  const auto t_start = std::chrono::steady_clock::now();
  const int pw = gw * 2, ph = gh * 2;
  const i64 T = i64{pw} * ph;
  const i64 Nt = T / 4;
  const i64 Tp = round_up(T, kAttnQ);
  if (T <= 0) throw std::invalid_argument("cuda vision: empty grid");
  const int E = I.E, H = I.H, Fp = I.Fp;
  const int n_p = std::max(pw, ph);

  // RoPE table exactly as the CPU path builds it.
  std::vector<float> rope(static_cast<std::size_t>(2) * n_p * kQuarter);
  {
    const float theta_scale = std::pow(I.theta, -2.0f / static_cast<float>(kD / 2));
    for (int p = 0; p < n_p; ++p) {
      float theta = static_cast<float>(p);
      for (int i = 0; i < kQuarter; ++i) {
        rope[static_cast<std::size_t>(p) * kQuarter + i] = std::cos(theta);
        rope[static_cast<std::size_t>(n_p + p) * kQuarter + i] = std::sin(theta);
        theta *= theta_scale;
      }
    }
  }

  DeviceGuard g(I.dev);
  const Impl::Work wl = I.work_layout(T, n_p);
  unsigned char* dbase = nullptr;
  DOLI_CUDA_CHECK(cudaMalloc(&dbase, wl.total));
  struct Free {
    unsigned char* p;
    ~Free() { cudaFree(p); }
  } free_guard{dbase};
  auto at = [&](std::size_t off) { return dbase + off; };
  unsigned char* slot[2] = {at(wl.slots), at(wl.slots) + I.slot_bytes};
  float* h = reinterpret_cast<float*>(at(wl.h));
  auto* xhi = reinterpret_cast<__half*>(at(wl.xhi));
  auto* xlo = reinterpret_cast<__half*>(at(wl.xlo));
  unsigned char* scratch = at(wl.scratch);
  auto* qh = reinterpret_cast<__half*>(at(wl.q));
  auto* ql = reinterpret_cast<__half*>(at(wl.ql));
  auto* kh = reinterpret_cast<__half*>(at(wl.k));
  auto* vh = reinterpret_cast<__half*>(at(wl.v));
  auto* cs = reinterpret_cast<float*>(at(wl.rope));
  float* sn = cs + static_cast<std::size_t>(n_p) * kQuarter;
  auto* gtab = reinterpret_cast<float*>(at(wl.gelu));
  int* ovf = reinterpret_cast<int*>(at(wl.ovf));
  cudaStream_t sc = I.sc, sx = I.sx;

  // A chunk's upload into its slot, once the compute two chunks back is done
  // with that slot.
  const int n_chunks = static_cast<int>(I.chunks.size());
  auto upload = [&](int i) {
    if (i >= n_chunks) return;
    const int s = i % 2;
    if (i >= 2) DOLI_CUDA_CHECK(cudaStreamWaitEvent(sx, I.done[s], 0));
    DOLI_CUDA_CHECK(cudaMemcpyAsync(slot[s], static_cast<unsigned char*>(I.host) + I.chunks[static_cast<std::size_t>(i)].off,
                                    I.chunks[static_cast<std::size_t>(i)].bytes, cudaMemcpyHostToDevice, sx));
    DOLI_CUDA_CHECK(cudaEventRecord(I.up[s], sx));
  };
  auto begin_chunk = [&](int i) -> unsigned char* {
    upload(i + 1);
    DOLI_CUDA_CHECK(cudaStreamWaitEvent(sc, I.up[i % 2], 0));
    return slot[i % 2];
  };
  auto end_chunk = [&](int i) { DOLI_CUDA_CHECK(cudaEventRecord(I.done[i % 2], sc)); };

  const std::size_t qbytes = static_cast<std::size_t>(H) * Tp * kDP * 2;
  DOLI_CUDA_CHECK(cudaMemsetAsync(qh, 0, 4 * align_up(qbytes, 256), sc));  // q, ql, k, v are adjacent
  DOLI_CUDA_CHECK(cudaMemsetAsync(ovf, 0, 4, sc));
  DOLI_CUDA_CHECK(cudaMemcpyAsync(gtab, I.gelu.data(), 65536 * 4, cudaMemcpyHostToDevice, sc));
  DOLI_CUDA_CHECK(cudaMemcpyAsync(cs, rope.data(), rope.size() * 4, cudaMemcpyHostToDevice, sc));
  DOLI_CUDA_CHECK(cudaMemcpyAsync(scratch, patches, static_cast<std::size_t>(T) * I.K * 2, cudaMemcpyHostToDevice, sc));
  upload(0);  // the workspace is new and both streams idle: no wait

  // Stem: patch embedding (both temporal kernels), bias, positions.
  {
    unsigned char* wb = begin_chunk(0);
    GemmArgs a;
    a.ahi = reinterpret_cast<const __half*>(scratch);
    a.lda = I.K;
    a.M = static_cast<int>(T);
    a.N = E;
    a.K = I.K;
    a.y = h;
    a.ldy = E;
    a.w = reinterpret_cast<const __half*>(wb + I.st_w0);
    gemm<false, kStore>(a, I.sm, sc);
    a.w = reinterpret_cast<const __half*>(wb + I.st_w1);
    gemm<false, kAdd>(a, I.sm, sc);
    pos_bias_kernel<<<static_cast<unsigned>(T), 256, 0, sc>>>(h, reinterpret_cast<const float*>(wb + I.st_b),
                                                              reinterpret_cast<const float*>(wb + I.st_pos), gw, pw,
                                                              ph, I.S, E);
    DOLI_CUDA_CHECK(cudaGetLastError());
    end_chunk(0);
  }

  const float scale = 1.0f / std::sqrt(static_cast<float>(kD));
  auto ln = [&](const float* x, i64 rows, const float* w, const float* b) {
    ln_split_kernel<<<static_cast<unsigned>((rows + 7) / 8), 256, 0, sc>>>(x, static_cast<int>(rows), E, w, b, I.eps,
                                                                          xhi, xlo, ovf);
    DOLI_CUDA_CHECK(cudaGetLastError());
  };
  for (int il = 0; il < I.L; ++il) {
    const int ci = 1 + il;
    unsigned char* wb = begin_chunk(ci);
    auto F32 = [&](std::size_t off) { return reinterpret_cast<const float*>(wb + off); };
    auto F16 = [&](std::size_t off) { return reinterpret_cast<const __half*>(wb + off); };
    const auto& ll = I.ll;
    ln(h, T, F32(ll.ln1_w), F32(ll.ln1_b));
    for (i64 c0 = 0; c0 < T; c0 += kChunkRows) {
      const i64 n = std::min<i64>(kChunkRows, T - c0);
      GemmArgs a;
      a.ahi = xhi + c0 * E;
      a.alo = xlo + c0 * E;
      a.lda = E;
      a.w = F16(ll.qkv_w);
      a.M = static_cast<int>(n);
      a.N = 3 * E;
      a.K = E;
      a.bias = F32(ll.qkv_b);
      a.y = reinterpret_cast<float*>(scratch);
      a.ldy = 3 * E;
      gemm<true, kStore>(a, I.sm, sc);
      rope_split_kernel<<<static_cast<unsigned>(n), 256, 0, sc>>>(reinterpret_cast<const float*>(scratch),
                                                                   static_cast<int>(c0), gw, E, H, static_cast<int>(Tp),
                                                                   cs, sn, qh, ql, kh, vh, ovf);
      DOLI_CUDA_CHECK(cudaGetLastError());
    }
    const dim3 agrid(static_cast<unsigned>(Tp / kAttnQ), static_cast<unsigned>(H));
    if (I.sm >= 80 && !portable_kernels())
      attn_sm80_kernel<<<agrid, 128, kF2Smem, sc>>>(qh, ql, kh, vh, static_cast<int>(T), static_cast<int>(Tp), H, scale,
                                                    xhi, xlo, ovf);
    else
      attn_kernel<<<agrid, 128, kAttnSmem, sc>>>(qh, ql, kh, vh, static_cast<int>(T), static_cast<int>(Tp), H, scale,
                                                 xhi, xlo, ovf);
    DOLI_CUDA_CHECK(cudaGetLastError());
    {
      GemmArgs a;
      a.ahi = xhi;
      a.alo = xlo;
      a.lda = E;
      a.w = F16(ll.o_w);
      a.M = static_cast<int>(T);
      a.N = E;
      a.K = E;
      a.bias = F32(ll.o_b);
      a.y = h;
      a.ldy = E;
      gemm<true, kAdd>(a, I.sm, sc);
    }
    ln(h, T, F32(ll.ln2_w), F32(ll.ln2_b));
    auto* fhi = reinterpret_cast<__half*>(scratch);
    auto* flo = fhi + static_cast<std::size_t>(std::min<i64>(T, kChunkRows)) * Fp;
    for (i64 c0 = 0; c0 < T; c0 += kChunkRows) {
      const i64 n = std::min<i64>(kChunkRows, T - c0);
      GemmArgs up;
      up.ahi = xhi + c0 * E;
      up.alo = xlo + c0 * E;
      up.lda = E;
      up.w = F16(ll.up_w);
      up.M = static_cast<int>(n);
      up.N = Fp;
      up.K = E;
      up.bias = F32(ll.up_b);
      up.yhi = fhi;
      up.ylo = flo;
      up.ldy = Fp;
      up.gelu = gtab;
      up.ovf = ovf;
      gemm<true, kGeluSplit>(up, I.sm, sc);
      GemmArgs dn;
      dn.ahi = fhi;
      dn.alo = flo;
      dn.lda = Fp;
      dn.w = F16(ll.down_w);
      dn.M = static_cast<int>(n);
      dn.N = E;
      dn.K = Fp;
      dn.bias = F32(ll.down_b);
      dn.y = h + c0 * E;
      dn.ldy = E;
      gemm<true, kAdd>(dn, I.sm, sc);
    }
    end_chunk(ci);
  }

  // Merger: post-LN, then 4 consecutive patch rows form a token's input.
  const int ca = 1 + I.L;
  auto* mhi = qh;  // q buffers are free now; each holds Nt * n_mm halves
  auto* mlo = ql;
  {
    unsigned char* wb = begin_chunk(ca);
    ln(h, T, reinterpret_cast<const float*>(wb + I.pa_post_w), reinterpret_cast<const float*>(wb + I.pa_post_b));
    GemmArgs a;
    a.ahi = xhi;
    a.alo = xlo;
    a.lda = I.n_mm;
    a.w = reinterpret_cast<const __half*>(wb + I.pa_w);
    a.M = static_cast<int>(Nt);
    a.N = I.n_mm / 2;
    a.K = I.n_mm;
    a.bias = reinterpret_cast<const float*>(wb + I.pa_b);
    a.yhi = mhi;
    a.ylo = mlo;
    a.ldy = I.n_mm;
    a.gelu = gtab;
    a.ovf = ovf;
    gemm<true, kGeluSplit>(a, I.sm, sc);
    end_chunk(ca);
  }
  {
    unsigned char* wb = begin_chunk(ca + 1);
    GemmArgs a;
    a.ahi = xhi;
    a.alo = xlo;
    a.lda = I.n_mm;
    a.w = reinterpret_cast<const __half*>(wb + I.pb_w);
    a.M = static_cast<int>(Nt);
    a.N = I.n_mm / 2;
    a.K = I.n_mm;
    a.bias = reinterpret_cast<const float*>(wb + I.pb_b);
    a.yhi = mhi + I.n_mm / 2;
    a.ylo = mlo + I.n_mm / 2;
    a.ldy = I.n_mm;
    a.gelu = gtab;
    a.ovf = ovf;
    gemm<true, kGeluSplit>(a, I.sm, sc);
    end_chunk(ca + 1);
  }
  float* y = reinterpret_cast<float*>(scratch);
  {
    unsigned char* wb = begin_chunk(ca + 2);
    GemmArgs a;
    a.ahi = mhi;
    a.alo = mlo;
    a.lda = I.n_mm;
    a.w = reinterpret_cast<const __half*>(wb + I.pc_w);
    a.M = static_cast<int>(Nt);
    a.N = I.n_out;
    a.K = I.n_mm;
    a.bias = reinterpret_cast<const float*>(wb + I.pc_b);
    a.y = y;
    a.ldy = I.n_out;
    gemm<true, kStore>(a, I.sm, sc);
    end_chunk(ca + 2);
  }
  int flag = 0;
  DOLI_CUDA_CHECK(cudaMemcpyAsync(&flag, ovf, 4, cudaMemcpyDeviceToHost, sc));
  DOLI_CUDA_CHECK(cudaMemcpyAsync(out, y, static_cast<std::size_t>(Nt) * I.n_out * 4, cudaMemcpyDeviceToHost, sc));
  DOLI_CUDA_CHECK(cudaStreamSynchronize(sc));
  DOLI_CUDA_CHECK(cudaStreamSynchronize(sx));
  I.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
  if (flag) throw VisionOverflow("cuda vision: an activation exceeds the FP16 range");
}

}  // namespace doli::cuda
