// Kernels for hybrid models (hybrid.h). Each mirrors one step of the Qwen4
// CPU reference (graph/qwen4/cpu_session.cpp) in the same order of
// operations where that is cheap; reductions run as trees, so results agree
// with the reference to float rounding, not bit for bit.

#include "backend/cuda/hybrid.h"

#include <algorithm>
#include <stdexcept>

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <mma.h>

#include "backend/cuda/cuda_check.h"
#include "backend/cuda/quant.cuh"

namespace doli::cuda {

namespace {

constexpr int kWarp = 32;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ int warp_sum_i(int v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

// Sum over the block (blockDim.x a multiple of 32). Every thread gets it.
__device__ float block_sum(float v) {
  __shared__ float sh[32];
  const int lane = static_cast<int>(threadIdx.x) % kWarp;
  const int warp = static_cast<int>(threadIdx.x) / kWarp;
  const int n_warps = static_cast<int>(blockDim.x) / kWarp;
  __syncthreads();
  v = warp_sum(v);
  if (lane == 0) sh[warp] = v;
  __syncthreads();
  v = lane < n_warps ? sh[lane] : 0.0f;
  return warp_sum(v);
}

__device__ float block_max(float v) {
  __shared__ float sh[32];
  const int lane = static_cast<int>(threadIdx.x) % kWarp;
  const int warp = static_cast<int>(threadIdx.x) / kWarp;
  const int n_warps = static_cast<int>(blockDim.x) / kWarp;
  __syncthreads();
  v = warp_max(v);
  if (lane == 0) sh[warp] = v;
  __syncthreads();
  v = lane < n_warps ? sh[lane] : -INFINITY;
  return warp_max(v);
}

__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float siluf_(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float softplusf_(float x) { return x > 20.0f ? x : log1pf(expf(x)); }
__device__ __forceinline__ float h2f(std::uint16_t h) { return __half2float(__ushort_as_half(h)); }
__device__ __forceinline__ std::uint16_t f2h(float f) {
  return __half_as_ushort(__float2half_rn(f));
}

inline unsigned blocks_for(i64 n, int threads) {
  return static_cast<unsigned>((n + threads - 1) / threads);
}

void check_launch() { DOLI_CUDA_CHECK(cudaGetLastError()); }

// RMS scale of n values spread over the block (each thread adds its part).
__device__ float rms_scale(float partial_sq, i64 n, float eps) {
  const float sum = block_sum(partial_sq);
  const float mean = sum / static_cast<float>(n);
  return 1.0f / sqrtf(mean + eps);
}

// Rotates x[0..n_rot) (shared memory, NEOX pairs) to slot p's position:
// p itself on every axis, or the axes of r.pos[p] (M-RoPE, as the CPU
// reference's Rope).
__device__ void rope_shared(float* x, i64 p, const RopeParams& r) {
  const int half = r.n_rot / 2;
  const int i = static_cast<int>(threadIdx.x);
  float c = 1.0f, sn = 0.0f;
  if (i < half) {
    float th = static_cast<float>(p);
    if (r.pos) {
      const int* q = r.pos + 3 * p;
      const int* s = r.sections;
      const int sect = s[0] + s[1] + s[2] + s[3];
      const int sector = i % sect;
      if (sector % 3 == 1 && sector < 3 * s[1]) th = static_cast<float>(q[1]);
      else if (sector % 3 == 2 && sector < 3 * s[2]) th = static_cast<float>(q[2]);
      else if (sector % 3 == 0 && sector < 3 * s[0]) th = static_cast<float>(q[0]);
      else th = 0.0f;
    }
    for (int j = 0; j < i; ++j) th *= r.theta_scale;
    c = cosf(th);
    sn = sinf(th);
  }
  __syncthreads();
  if (i < half) {
    const float x0 = x[i], x1 = x[i + half];
    x[i] = x0 * c - x1 * sn;
    x[i + half] = x0 * sn + x1 * c;
  }
  __syncthreads();
}

// ---------------------------------------------------------------------------
// Hyper-connections
// ---------------------------------------------------------------------------

__global__ void hc_norm_kernel(const float* res, const float* gamma, int hc, i64 n, float eps,
                               float* xn) {
  const i64 row = blockIdx.x;  // t * hc + s
  const int s = static_cast<int>(row % hc);
  const float* x = res + row * n;
  float sq = 0.0f;
  for (i64 i = threadIdx.x; i < n; i += blockDim.x) sq += x[i] * x[i];
  const float sc = rms_scale(sq, n, eps);
  const float* g = gamma + s * n;
  for (i64 i = threadIdx.x; i < n; i += blockDim.x) xn[row * n + i] = x[i] * sc * g[i];
}

__global__ void hc_lowrank_kernel(float* lo, i64 n_lo, int rank, int hc, float* inject) {
  const i64 t = blockIdx.x;
  float* l = lo + t * n_lo;
  const float inv = 1.0f / static_cast<float>(hc);
  for (i64 j = threadIdx.x; j < n_lo; j += blockDim.x) {
    const float v = l[j] * inv;
    if (j < rank) {
      l[j] = siluf_(v);
    } else {
      l[j] = v;
      if (inject) inject[t * hc + (j - rank)] = v;
    }
  }
}

__global__ void hc_mix_out_kernel(const float* xn, const float* gate, i64 T, int hc, i64 n,
                                  float* cur) {
  const i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= T * n) return;
  const i64 t = i / n, d = i % n;
  const float* x = xn + t * hc * n + d;
  const float* g = gate + t * hc * n + d;
  float o = x[0] * sigmoidf_(g[0]);
  for (int s = 1; s < hc; ++s) o += x[s * n] * sigmoidf_(g[s * n]);
  cur[i] = o * (1.0f / static_cast<float>(hc));
}

__global__ void hc_combine_kernel(float* res, const float* out, const float* inject, i64 T, int hc,
                                  i64 n) {
  const i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= T * hc * n) return;
  const i64 d = i % n, ts = i / n, t = ts / hc;
  const float w = 2.0f * sigmoidf_(inject[ts]);
  res[i] += out[t * n + d] * w;
}

__global__ void hc_broadcast_kernel(const float* emb, i64 T, int hc, i64 n, float* res) {
  const i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= T * hc * n) return;
  const i64 d = i % n, t = i / (hc * n);
  res[i] = emb[t * n + d];
}

// ---------------------------------------------------------------------------
// Gated DeltaNet
// ---------------------------------------------------------------------------

constexpr int kMaxConv = 8;

__global__ void gdn_conv_kernel(const float* x, i64 x_stride, i64 T, i64 C, const float* w, int K,
                                float* state, float* out, bool write_state) {
  const i64 c = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= C) return;
  float win[kMaxConv];  // the K-1 previous inputs, oldest first
  float wk[kMaxConv];
  for (int k = 0; k < K; ++k) wk[k] = w[c * K + k];
  for (int k = 0; k < K - 1; ++k) win[k] = state[k * C + c];
  for (i64 t = 0; t < T; ++t) {
    const float xt = x[t * x_stride + c];
    float sum = 0.0f;
    for (int k = 0; k < K - 1; ++k) sum += win[k] * wk[k];
    sum += xt * wk[K - 1];
    out[t * C + c] = siluf_(sum);
    for (int k = 0; k + 1 < K - 1; ++k) win[k] = win[k + 1];
    if (K > 1) win[K - 2] = xt;
  }
  if (write_state)
    for (int k = 0; k < K - 1; ++k) state[k * C + c] = win[k];
}

__global__ void l2_norm_heads_kernel(float* x, i64 stride, int n_heads, int D, float eps) {
  const i64 t = blockIdx.x / n_heads;
  const int h = static_cast<int>(blockIdx.x % n_heads);
  float* p = x + t * stride + static_cast<i64>(h) * D;
  float sq = 0.0f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) sq += p[i] * p[i];
  const float sc = rms_scale(sq, D, eps / static_cast<float>(D));
  const float inv = 1.0f / sqrtf(static_cast<float>(D));
  for (int i = threadIdx.x; i < D; i += blockDim.x) p[i] = p[i] * sc * inv;
}

// One warp per value head and slice of kCols value columns: lane j holds
// column c0 + j of the state (S[.][c0 + j], row c0 + j of the stored
// transposed state) in registers. Value columns update independently, so
// the slices need no communication and the arithmetic is the one-block-per-
// head form's (the CPU reference's order). The state slice moves through
// shared memory so global reads and writes are coalesced; the next token's
// inputs load while the current token computes.
template <int D, int kCols>
__global__ void __launch_bounds__(kCols) gdn_recurrence_kernel(const float* conv, i64 C,
                                                               const float* ba, i64 T, int hk, int hv,
                                                               const float* dt_bias, const float* a,
                                                               float* state, float* o,
                                                               bool write_state) {
  static_assert(kCols == kWarp, "one warp per slice");
  constexpr int kPer = D / kCols;  // q and k values each lane loads
  const int h = static_cast<int>(blockIdx.x) / (D / kCols);
  const int c0 = (static_cast<int>(blockIdx.x) % (D / kCols)) * kCols;
  const int lane = static_cast<int>(threadIdx.x);
  const int j = c0 + lane;
  const int g = h % hk;
  __shared__ float tile[kCols][D + 1];
  __shared__ float qs[D], ks[D];
  float* st = state + (static_cast<i64>(h) * D + c0) * D;
  for (int e = lane; e < kCols * D; e += kCols) tile[e / D][e % D] = st[e];
  __syncwarp();
  float s[D];
#pragma unroll
  for (int i = 0; i < D; ++i) s[i] = tile[lane][i];
  const float scale = 1.0f / sqrtf(static_cast<float>(D));
  const float bias = dt_bias[h], ah = a[h];
  float nq[kPer], nk[kPer], nv = 0.0f, nb = 0.0f, na = 0.0f;
  auto load = [&](i64 t) {
    const float* row = conv + t * C;
#pragma unroll
    for (int r = 0; r < kPer; ++r) {
      nq[r] = row[static_cast<i64>(g) * D + r * kCols + lane];
      nk[r] = row[static_cast<i64>(hk) * D + static_cast<i64>(g) * D + r * kCols + lane];
    }
    nv = row[2 * static_cast<i64>(hk) * D + static_cast<i64>(h) * D + j];
    nb = ba[t * 2 * hv + h];
    na = ba[t * 2 * hv + hv + h];
  };
  load(0);
  for (i64 t = 0; t < T; ++t) {
    __syncwarp();
#pragma unroll
    for (int r = 0; r < kPer; ++r) {
      qs[r * kCols + lane] = nq[r];
      ks[r * kCols + lane] = nk[r];
    }
    const float v = nv;
    const float beta = sigmoidf_(nb);
    const float decay = expf(softplusf_(na + bias) * ah);
    __syncwarp();
    if (t + 1 < T) load(t + 1);
    float kv = 0.0f;
#pragma unroll
    for (int i = 0; i < D; ++i) {
      s[i] *= decay;
      kv = fmaf(s[i], ks[i], kv);
    }
    const float delta = (v - kv) * beta;
    float out = 0.0f;
#pragma unroll
    for (int i = 0; i < D; ++i) {
      s[i] = fmaf(ks[i], delta, s[i]);
      out = fmaf(s[i], qs[i], out);
    }
    o[t * static_cast<i64>(hv) * D + static_cast<i64>(h) * D + j] = out * scale;
  }
  if (!write_state) return;
#pragma unroll
  for (int i = 0; i < D; ++i) tile[lane][i] = s[i];
  __syncwarp();
  for (int e = lane; e < kCols * D; e += kCols) st[e] = tile[e / D][e % D];
}

__global__ void gdn_gate_norm_kernel(float* o, const float* z, i64 z_stride, int hv, int D,
                                     const float* norm, float eps) {
  const i64 t = blockIdx.x / hv;
  const int h = static_cast<int>(blockIdx.x % hv);
  float* x = o + (t * hv + h) * D;
  const float* zz = z + t * z_stride + static_cast<i64>(h) * D;
  float sq = 0.0f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) sq += x[i] * x[i];
  const float sc = rms_scale(sq, D, eps);
  for (int i = threadIdx.x; i < D; i += blockDim.x) x[i] = x[i] * sc * norm[i] * sigmoidf_(zz[i]);
}

// ---------------------------------------------------------------------------
// QSA
// ---------------------------------------------------------------------------

constexpr int kPrepThreads = 256;
constexpr int kMaxHead = 256;

__host__ __device__ __forceinline__ std::size_t kv_head_bytes_d(KvFormat f, int D) {
  if (f == KvFormat::F16) return static_cast<std::size_t>(D) * 2;
  if (f == KvFormat::Q8) return static_cast<std::size_t>(D / 32) * 2 + static_cast<std::size_t>(D);
  return 4 + static_cast<std::size_t>(D / 64) * 36;
}
__host__ __device__ __forceinline__ std::size_t idx_key_bytes_d(IdxFormat f, int I) {
  return f == IdxFormat::F16 ? static_cast<std::size_t>(I) * 2 : static_cast<std::size_t>(I) + 4;
}

// Normalises a head of n values (n <= blockDim.x) from src into dst with
// weight w, then rotates it to position p.
__device__ void norm_rope_head(const float* src, float* dst, int n, const float* w, float eps,
                               i64 p, const RopeParams& r) {
  __shared__ float x[kMaxHead];
  const int i = static_cast<int>(threadIdx.x);
  const float v = i < n ? src[i] : 0.0f;
  const float sc = rms_scale(v * v, n, eps);
  if (i < n) x[i] = v * sc * w[i];
  __syncthreads();
  rope_shared(x, p, r);
  if (i < n) dst[i] = x[i];
}

__global__ void __launch_bounds__(kPrepThreads) qsa_prep_kernel(QsaPrep p) {
  const i64 t = blockIdx.x;
  const int head = blockIdx.y;  // query heads, then key heads, then indexer heads
  const i64 pos = p.p0 + t;
  if (head < p.H) {
    norm_rope_head(p.qf + (t * p.H + head) * 2 * p.D, p.q + (t * p.H + head) * p.D, p.D, p.q_norm,
                   p.eps, pos, p.rope);
  } else if (head < p.H + p.Hkv) {
    float* k = p.k + (t * p.Hkv + (head - p.H)) * p.D;
    norm_rope_head(k, k, p.D, p.k_norm, p.eps, pos, p.rope);
  } else {
    float* q = p.iq + (t * p.IH + (head - p.H - p.Hkv)) * p.I;
    norm_rope_head(q, q, p.I, p.iq_norm, p.eps, pos, p.rope);
  }
}

// --- Cache formats ----------------------------------------------------------

constexpr int kNvfp4Block = 64;

// Nearest UE4M3 code of s >= 0 (saturating at 448).
__device__ __forceinline__ std::uint8_t ue4m3_encode(float s) {
  if (!(s > 0.0f)) return 0;
  if (s >= 448.0f) return 0x7E;
  if (s < 0.015625f) return static_cast<std::uint8_t>(min(__float2int_rn(s * 512.0f), 8));  // m * 2^-9
  int e;
  const float f = frexpf(s, &e);  // s = f 2^e, f in [0.5, 1): (1 + m/8) 2^(E-7) with E = e + 6
  int m = __float2int_rn((f * 2.0f - 1.0f) * 8.0f);
  int E = e + 6;
  if (m == 8) {
    m = 0;
    ++E;
  }
  return static_cast<std::uint8_t>(min((E << 3) | m, 0x7E));
}

// Nearest E2M1 code of r >= 0 among {0, .5, 1, 1.5, 2, 3, 4, 6}.
__device__ __forceinline__ unsigned e2m1_code(float r) {
  return r < 0.25f ? 0u : r < 0.75f ? 1u : r < 1.25f ? 2u : r < 1.75f ? 3u
       : r < 2.5f  ? 4u : r < 3.5f  ? 5u : r < 5.0f  ? 6u : 7u;
}

__device__ __forceinline__ const unsigned char* kv_row(const KvRows& kv, i64 pos) {
  const i64 mask = (i64{1} << kv.block_shift) - 1;
  return static_cast<const unsigned char*>(kv.blocks[pos >> kv.block_shift]) +
         static_cast<std::size_t>(pos & mask) * (2 * kv.half);
}

// Element i of one head row.
__device__ __forceinline__ float kv_elem(const unsigned char* head, int i, KvFormat f, int D) {
  if (f == KvFormat::F16) return h2f(reinterpret_cast<const std::uint16_t*>(head)[i]);
  if (f == KvFormat::Q8) {
    const float d = h2f(reinterpret_cast<const std::uint16_t*>(head)[i >> 5]);
    return d * static_cast<float>(reinterpret_cast<const std::int8_t*>(head + 2 * (D / 32))[i]);
  }
  const float gs = *reinterpret_cast<const float*>(head);
  const auto* b = reinterpret_cast<const q::BlockNvfp4*>(head + 4) + (i >> 6);
  const int sb = (i >> 4) & 3, j = i & 15;
  const std::uint8_t byte = b->qs[sb * 8 + (j & 7)];
  const std::uint32_t code = j < 8 ? (byte & 15u) : (byte >> 4);
  return gs * (q::ue4m3_half(b->d[sb]) * q::fp4x2(code));
}

__device__ __forceinline__ float fp8_to_f(std::uint8_t x) {
  return __half2float(__half(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(x), __NV_E4M3)));
}

// E4M3 bytes 0 and 2 (lo) and 1 and 3 (hi) of u as FP16 pairs holding the
// values divided by 256, exactly: the E4M3 bits shifted into FP16 position
// (normal and subnormal alike; no NaN, the keys are written saturating).
// sm_70 and sm_86 have no FP8 conversion instruction.
__device__ __forceinline__ void fp8x4_div256(std::uint32_t u, __half2& lo, __half2& hi) {
  const std::uint32_t a = ((u & 0x00800080u) << 8) | ((u & 0x007F007Fu) << 7);
  const std::uint32_t b = (u & 0x80008000u) | ((u & 0x7F007F00u) >> 1);
  lo = *reinterpret_cast<const __half2*>(&a);
  hi = *reinterpret_cast<const __half2*>(&b);
}

// Block (t, head): K heads then V heads; D threads.
__global__ void kv_store_kernel(const float* k, const float* v, i64 stride, i64 p0, KvRows kv) {
  const i64 t = blockIdx.x;
  const int hh = static_cast<int>(blockIdx.y);
  const bool is_v = hh >= kv.Hkv;
  const int h = is_v ? hh - kv.Hkv : hh;
  const int i = static_cast<int>(threadIdx.x);
  const float x = (is_v ? v : k)[t * stride + static_cast<i64>(h) * kv.D + i];
  auto* head = const_cast<unsigned char*>(kv_row(kv, p0 + t)) + (is_v ? kv.half : 0) +
               static_cast<std::size_t>(h) * kv.head_bytes;
  if (kv.fmt == KvFormat::F16) {
    reinterpret_cast<std::uint16_t*>(head)[i] = f2h(x);
    return;
  }
  if (kv.fmt == KvFormat::Q8) {
    float a = fabsf(x);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const std::uint16_t dh = f2h(a / 127.0f);
    const float d = h2f(dh);
    const float qv = d > 0.0f ? fminf(fmaxf(rintf(x / d), -127.0f), 127.0f) : 0.0f;
    reinterpret_cast<std::int8_t*>(head + 2 * (kv.D / 32))[i] = static_cast<std::int8_t>(qv);
    if ((i & 31) == 0) reinterpret_cast<std::uint16_t*>(head)[i >> 5] = dh;
    return;
  }
  const float amax = block_max(fabsf(x));
  const float gs = amax > 0.0f ? amax / (6.0f * 448.0f) : 1.0f;
  float sub = fabsf(x);
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) sub = fmaxf(sub, __shfl_xor_sync(0xffffffffu, sub, o));
  const std::uint8_t sc = ue4m3_encode(sub / 6.0f / gs);
  const float scale = gs * (2.0f * q::ue4m3_half(sc));
  unsigned code = scale > 0.0f ? e2m1_code(fabsf(x) / scale) : 0u;
  if (x < 0.0f && code) code |= 8u;
  const unsigned partner = __shfl_xor_sync(0xffffffffu, code, 8);
  auto* b = reinterpret_cast<q::BlockNvfp4*>(head + 4) + (i >> 6);
  const int sb = (i >> 4) & 3, j = i & 15;
  if (j < 8) b->qs[sb * 8 + j] = static_cast<std::uint8_t>(code | (partner << 4));
  if (j == 0) b->d[sb] = sc;
  if (i == 0) *reinterpret_cast<float*>(head) = gs;
}

__global__ void kv_load_kernel(KvRows kv, i64 p0, float* out) {
  const i64 t = blockIdx.x;
  const int hh = static_cast<int>(blockIdx.y);
  const bool is_v = hh >= kv.Hkv;
  const int h = is_v ? hh - kv.Hkv : hh;
  const unsigned char* head = kv_row(kv, p0 + t) + (is_v ? kv.half : 0) +
                              static_cast<std::size_t>(h) * kv.head_bytes;
  const i64 KV = static_cast<i64>(kv.Hkv) * kv.D;
  for (int i = static_cast<int>(threadIdx.x); i < kv.D; i += static_cast<int>(blockDim.x))
    out[(t * 2 + (is_v ? 1 : 0)) * KV + static_cast<i64>(h) * kv.D + i] = kv_elem(head, i, kv.fmt, kv.D);
}

__global__ void idx_pool_kernel(const float* raw, i64 raw_p0, i64 b0, int P, int I,
                                const float* k_norm, float eps, RopeParams rope, IdxFormat fmt,
                                unsigned char* pool) {
  const i64 b = b0 + blockIdx.x;
  const int d = static_cast<int>(threadIdx.x);
  __shared__ float acc[kMaxHead];
  float v = 0.0f;
  if (d < I) {
    // Raw keys as the reference caches them, in FP16.
    const float* r = raw + (b * P - raw_p0) * I;
    v = h2f(f2h(r[d]));
    for (int j = 1; j < P; ++j) v += h2f(f2h(r[j * I + d]));
    v *= 1.0f / static_cast<float>(P);
  }
  const float sc = rms_scale(d < I ? v * v : 0.0f, I, eps);
  if (d < I) acc[d] = v * sc * k_norm[d];
  __syncthreads();
  rope_shared(acc, b * P, rope);
  unsigned char* key = pool + static_cast<std::size_t>(b) * idx_key_bytes_d(fmt, I);
  if (fmt == IdxFormat::F16) {
    if (d < I) reinterpret_cast<std::uint16_t*>(key)[d] = f2h(acc[d]);
    return;
  }
  const float amax = block_max(d < I ? fabsf(acc[d]) : 0.0f);
  const float ks = amax > 0.0f ? amax / 448.0f : 1.0f;
  if (d < I)
    key[d] = static_cast<unsigned char>(__nv_cvt_float_to_fp8(acc[d] / ks, __NV_SATFINITE, __NV_E4M3));
  if (d == 0) *reinterpret_cast<float*>(key + I) = ks;
}

// Order-preserving map of a float to an unsigned key (larger float, larger key).
__device__ __forceinline__ unsigned fkey(float f) {
  const unsigned u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

constexpr int kSelThreads = 1024;
constexpr int kMaxIdxHeads = 8;

__device__ __forceinline__ int dist_bin(i64 d) {
  return d < 4096 ? 0 : d < 32768 ? 1 : d < 262144 ? 2 : 3;
}

// One block per query; blockIdx.x is the query's index from t0; scores of
// this launch's query j at scores + j * stride.
constexpr int kScoreThreads = 256;

// Scores of the visible blocks for query t0 + blockIdx.y, one thread per
// block key: sum_h relu(ks * iq[h] . key) / sqrt(I), the dot products in
// dimension order.
__global__ void __launch_bounds__(kScoreThreads) idx_score_kernel(IdxSelect p, i64 t0, i64 stride) {
  const i64 t = t0 + blockIdx.y;
  const i64 pos = p.p0 + t;
  const i64 n_vis = (pos + 1) / p.P;
  if (n_vis <= p.n_top) return;
  __shared__ float qs[kMaxIdxHeads * kMaxHead];
  for (int i = static_cast<int>(threadIdx.x); i < p.IH * p.I; i += kScoreThreads) qs[i] = p.iq[t * p.IH * p.I + i];
  __syncthreads();
  const i64 b = static_cast<i64>(blockIdx.x) * kScoreThreads + threadIdx.x;
  if (b >= n_vis) return;
  const std::size_t kb = idx_key_bytes_d(p.fmt, p.I);
  const auto* key = static_cast<const unsigned char*>(p.pool) + static_cast<std::size_t>(b) * kb;
  float d[kMaxIdxHeads];
#pragma unroll
  for (int h = 0; h < kMaxIdxHeads; ++h) d[h] = 0.0f;
  float ks = 1.0f;
  const auto* w32 = reinterpret_cast<const std::uint32_t*>(key);
  if (p.fmt == IdxFormat::F16) {
    for (int i = 0; i < p.I; i += 2) {
      const std::uint32_t u = w32[i / 2];
      const float k0 = h2f(static_cast<std::uint16_t>(u & 0xFFFFu)), k1 = h2f(static_cast<std::uint16_t>(u >> 16));
#pragma unroll
      for (int h = 0; h < kMaxIdxHeads; ++h) {
        if (h < p.IH) {
          d[h] = fmaf(qs[h * p.I + i], k0, d[h]);
          d[h] = fmaf(qs[h * p.I + i + 1], k1, d[h]);
        }
      }
    }
  } else {
    for (int i = 0; i < p.I; i += 4) {
      const std::uint32_t u = w32[i / 4];
      float k[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) k[j] = fp8_to_f(static_cast<std::uint8_t>(u >> (8 * j)));
#pragma unroll
      for (int h = 0; h < kMaxIdxHeads; ++h) {
        if (h < p.IH) {
#pragma unroll
          for (int j = 0; j < 4; ++j) d[h] = fmaf(qs[h * p.I + i + j], k[j], d[h]);
        }
      }
    }
    ks = *reinterpret_cast<const float*>(key + p.I);
  }
  const float w = 1.0f / sqrtf(static_cast<float>(p.I));
  float sc = 0.0f;
#pragma unroll
  for (int h = 0; h < kMaxIdxHeads; ++h)
    if (h < p.IH) sc += w * fmaxf(d[h] * ks, 0.0f);
  p.scores[static_cast<i64>(blockIdx.y) * stride + b] = sc;
}

// Decode scores over FP8 keys (I = 128, up to 4 heads): eight lanes share a
// key, each lane 16 dimensions (coalesced reads); the lane sums in dimension
// order, the eight partial sums in a butterfly. Each CTA also counts its
// scores into a per-query histogram of the top kHistBits of the order key,
// which the selection reads instead of scanning all scores (p.hist).
constexpr int kHistBits = 12, kHistBins = 1 << kHistBits, kHistShift = 32 - kHistBits;
constexpr int kScore8Keys = 256, kScore8I = 128, kScore8Heads = 4;

constexpr int kSelChunk = 2048, kSelCandG = 16384, kSelCtrl = 8;
struct SelScratch {
  unsigned* hist;  // [kHistBins]
  int* ctrl;       // top_bin, need_in_bin, cand_n, thr, need_eq, fallback
  int* above;      // [chunks] blocks above the bin
  int* off;        // [chunks] first output slot
  int* eqb;        // [chunks] keys equal to thr before the chunk
  unsigned* cand;  // [kSelCandG][2] key, block
};
__host__ __device__ inline std::size_t sel_chunks(i64 max_blocks) {
  return static_cast<std::size_t>((max_blocks + kSelChunk - 1) / kSelChunk);
}
__host__ __device__ inline std::size_t sel_scratch_words(i64 max_blocks) {
  return kHistBins + kSelCtrl + 3 * sel_chunks(max_blocks) + 2 * static_cast<std::size_t>(kSelCandG);
}
__device__ inline SelScratch sel_scratch(unsigned* base, i64 max_blocks, int q) {
  unsigned* b = base + static_cast<std::size_t>(q) * sel_scratch_words(max_blocks);
  const std::size_t nc = sel_chunks(max_blocks);
  SelScratch r;
  r.hist = b;
  r.ctrl = reinterpret_cast<int*>(b + kHistBins);
  r.above = r.ctrl + kSelCtrl;
  r.off = r.above + nc;
  r.eqb = r.off + nc;
  r.cand = reinterpret_cast<unsigned*>(r.eqb + nc);
  return r;
}

__global__ void __launch_bounds__(256) idx_score8_kernel(IdxSelect p, i64 t0, i64 stride) {
  const i64 t = t0 + blockIdx.y;
  const i64 pos = p.p0 + t;
  const i64 n_vis = (pos + 1) / p.P;
  if (n_vis <= p.n_top) return;
  const i64 b_begin = static_cast<i64>(blockIdx.x) * kScore8Keys;
  if (b_begin >= n_vis) return;
  __shared__ unsigned hist[kHistBins];
  const int tid = static_cast<int>(threadIdx.x), lane = tid % kWarp, warp = tid / kWarp;
  const int sub = lane & 7, slot = lane >> 3;
  for (int i = tid; i < kHistBins; i += 256) hist[i] = 0;
  float q[kScore8Heads][16];
#pragma unroll
  for (int h = 0; h < kScore8Heads; ++h)
#pragma unroll
    for (int j = 0; j < 16; ++j) q[h][j] = h < p.IH ? p.iq[(t * p.IH + h) * kScore8I + sub * 16 + j] : 0.0f;
  __syncthreads();
  constexpr std::size_t kb = kScore8I + 4;
  const auto* pool = static_cast<const unsigned char*>(p.pool);
  const float w = 1.0f / sqrtf(static_cast<float>(kScore8I));
  for (int it = 0; it < kScore8Keys / 32; ++it) {
    const i64 b = b_begin + it * 32 + warp * 4 + slot;
    const bool valid = b < n_vis;
    std::uint32_t u[4] = {0, 0, 0, 0};
    float ks = 0.0f;
    if (valid) {
      const auto* key = reinterpret_cast<const std::uint32_t*>(pool + static_cast<std::size_t>(b) * kb);
#pragma unroll
      for (int r = 0; r < 4; ++r) u[r] = key[sub * 4 + r];
      ks = __uint_as_float(key[kScore8I / 4]) * 256.0f;  // keys below arrive divided by 256
    }
    float d[kScore8Heads];
#pragma unroll
    for (int h = 0; h < kScore8Heads; ++h) d[h] = 0.0f;
    float kv[16];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      __half2 lo, hi;
      fp8x4_div256(u[r], lo, hi);
      const float2 l = __half22float2(lo), h2 = __half22float2(hi);
      kv[4 * r] = l.x, kv[4 * r + 1] = h2.x, kv[4 * r + 2] = l.y, kv[4 * r + 3] = h2.y;
    }
#pragma unroll
    for (int j = 0; j < 16; ++j)
#pragma unroll
      for (int h = 0; h < kScore8Heads; ++h) d[h] = fmaf(q[h][j], kv[j], d[h]);
#pragma unroll
    for (int o = 4; o >= 1; o >>= 1)
#pragma unroll
      for (int h = 0; h < kScore8Heads; ++h) d[h] += __shfl_xor_sync(0xffffffffu, d[h], o);
    if (valid && sub == 0) {
      float sc = 0.0f;
#pragma unroll
      for (int h = 0; h < kScore8Heads; ++h)
        if (h < p.IH) sc += w * fmaxf(d[h] * ks, 0.0f);
      p.scores[static_cast<i64>(blockIdx.y) * stride + b] = sc;
      atomicAdd(&hist[fkey(sc) >> kHistShift], 1u);
    }
  }
  __syncthreads();
  unsigned* gh = sel_scratch(p.hist, p.hist_max_blocks, static_cast<int>(blockIdx.y)).hist;
  for (int i = tid; i < kHistBins; i += 256)
    if (hist[i]) atomicAdd(&gh[i], hist[i]);
}

// Prefill scores on tensor cores (FP8 keys): rows of (query, head) pairs
// against pooled keys, each FP8 key exact in FP16, each query split into a
// high and a low FP16 part (about f32 precision), f32 accumulation. Block:
// kTcRows rows (kTcRows / IH queries) x kTcKeys keys; 8 warps, one 16 x 16
// output fragment each. The epilogue applies the key scale, the ReLU and the
// head sum.
constexpr int kTcRows = 32, kTcKeys = 64, kTcMaxI = 128, kTcLd = kTcMaxI + 8, kTcOutLd = kTcKeys + 4;

__global__ void __launch_bounds__(256) idx_score_tc_kernel(IdxSelect p, i64 t0, i64 n_q, i64 stride) {
  using namespace nvcuda;
  __shared__ __align__(32) __half qh[kTcRows * kTcLd], ql[kTcRows * kTcLd];
  __shared__ __align__(32) __half kh[kTcKeys * kTcLd];
  __shared__ float ks[kTcKeys];
  __shared__ __align__(32) float out[kTcRows * kTcOutLd];
  const int tid = static_cast<int>(threadIdx.x), warp = tid / kWarp;
  const int IH = p.IH, I = p.I, QPT = kTcRows / IH;
  const i64 q0 = static_cast<i64>(blockIdx.y) * QPT;  // first query of the tile, within the group
  const i64 b0 = static_cast<i64>(blockIdx.x) * kTcKeys;
  const std::size_t kb = idx_key_bytes_d(p.fmt, I);
  const auto* pool = static_cast<const unsigned char*>(p.pool);
  // Queries: hi and lo parts.
  for (int e = tid; e < kTcRows * I; e += 256) {
    const int r = e / I, i = e % I;
    const i64 ql_i = q0 + r / IH;
    float x = 0.0f;
    if (ql_i < n_q) x = p.iq[((t0 + ql_i) * IH + r % IH) * I + i];
    const __half h = __float2half_rn(x);
    qh[r * kTcLd + i] = h;
    ql[r * kTcLd + i] = __float2half_rn(x - __half2float(h));
  }
  // Keys: FP8 to FP16 (exact), four per thread and step.
  for (int e = tid; e < kTcKeys * (I / 4); e += 256) {
    const int k = e / (I / 4), i = (e % (I / 4)) * 4;
    const i64 b = b0 + k;
    std::uint32_t u = 0;
    if (b < stride) u = reinterpret_cast<const std::uint32_t*>(pool + static_cast<std::size_t>(b) * kb)[i / 4];
    __half2 lo, hi;
    fp8x4_div256(u, lo, hi);  // keys divided by 256, exactly; the scale below makes up for it
    kh[k * kTcLd + i] = lo.x;
    kh[k * kTcLd + i + 1] = hi.x;
    kh[k * kTcLd + i + 2] = lo.y;
    kh[k * kTcLd + i + 3] = hi.y;
  }
  for (int k = tid; k < kTcKeys; k += 256) {
    const i64 b = b0 + k;
    ks[k] = b < stride ? *reinterpret_cast<const float*>(pool + static_cast<std::size_t>(b) * kb + I) * 256.0f : 0.0f;
  }
  __syncthreads();
  const int fr = warp / (kTcKeys / 16), fc = warp % (kTcKeys / 16);
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
  wmma::fill_fragment(acc, 0.0f);
  for (int k = 0; k < I; k += 16) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> ah, al;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bf;
    wmma::load_matrix_sync(ah, &qh[fr * 16 * kTcLd + k], kTcLd);
    wmma::load_matrix_sync(al, &ql[fr * 16 * kTcLd + k], kTcLd);
    wmma::load_matrix_sync(bf, &kh[fc * 16 * kTcLd + k], kTcLd);
    wmma::mma_sync(acc, al, bf, acc);
    wmma::mma_sync(acc, ah, bf, acc);
  }
  wmma::store_matrix_sync(&out[fr * 16 * kTcOutLd + fc * 16], acc, kTcOutLd, wmma::mem_row_major);
  __syncthreads();
  const float w = 1.0f / sqrtf(static_cast<float>(I));
  for (int e = tid; e < QPT * kTcKeys; e += 256) {
    const int qq = e / kTcKeys, k = e % kTcKeys;
    const i64 ql_i = q0 + qq, b = b0 + k;
    if (ql_i >= n_q || b >= stride) continue;
    float sc = 0.0f;
    for (int h = 0; h < IH; ++h) sc += w * fmaxf(out[(qq * IH + h) * kTcOutLd + k] * ks[k], 0.0f);
    p.scores[ql_i * stride + b] = sc;
  }
}

// Selection for query t0 + blockIdx.x from its scores: radix select of the
// n_top-th largest (8 bits a pass, warp-aggregated histogram), then the
// blocks above it and the first of those equal to it, in block order.
// Warp 0: the bin, from the top of 256, whose suffix count first reaches
// *need; *need becomes the count still to take inside that bin.
__device__ void find_bin(const unsigned* hist, int lane, unsigned* bin_out, int* need_io) {
  int need = *need_io;
  unsigned found_bin = 0;
  int found_need = need;
  bool done = false;
  for (int c = 7; c >= 0 && !done; --c) {
    const int bin = c * 32 + lane;
    const int v = static_cast<int>(hist[bin]);
    int suf = v;  // inclusive suffix sum within the chunk (higher lanes first)
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int x = __shfl_down_sync(0xffffffffu, suf, o);
      if (lane + o < 32) suf += x;
    }
    const unsigned hit = __ballot_sync(0xffffffffu, suf >= need);
    if (hit) {
      const int l = 31 - __clz(hit);  // highest lane whose suffix reaches need
      const int above = __shfl_sync(0xffffffffu, suf - v, l);
      found_bin = static_cast<unsigned>(c * 32 + l);
      found_need = need - above;
      done = true;
    } else {
      need -= __shfl_sync(0xffffffffu, suf, 0);
    }
  }
  if (lane == 0) {
    *bin_out = found_bin;
    *need_io = found_need;
  }
}

constexpr int kCandCap = 6144;
constexpr int kSelBatch = 8;  // loads in flight per thread in the passes over the scores

__global__ void __launch_bounds__(kSelThreads) idx_select_kernel(IdxSelect p, i64 t0, i64 stride, bool use_hist) {
  const i64 t = t0 + blockIdx.x;
  const i64 pos = p.p0 + t;
  const i64 P = p.P;
  const i64 n_vis = (pos + 1) / P;
  int* out = p.sel + t * p.max_sel;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid % kWarp, warp = tid / kWarp;
  constexpr int n_warps = kSelThreads / kWarp;
  __shared__ int s_base;  // rows written so far
  __shared__ unsigned s_dist[4];
  if (tid < 4) s_dist[tid] = 0;
  auto note = [&](i64 b) {
    if (p.counts) atomicAdd(&p.counts[(b * P) >> p.count_shift], 1);
    if (p.dist) atomicAdd(&s_dist[dist_bin(pos - b * P)], 1u);
  };

  if (n_vis > p.n_top) {
    const float* sc = p.scores + static_cast<i64>(blockIdx.x) * stride;
    __shared__ unsigned hist[256];
    __shared__ unsigned s_prefix, s_mask;
    __shared__ int s_need;  // how many of the remaining candidates still to take
    if (tid == 0) {
      s_prefix = 0;
      s_mask = 0;
      s_need = p.n_top;
    }
    bool full_radix = true;
    if (use_hist) {
      // Threshold bin from the score kernels' histogram (kHistBins bins,
      // thread tid owns the four bins kHistBins - 4 tid - 1 down to - 4),
      // read and cleared for the next step.
      __shared__ unsigned cand[kCandCap];
      __shared__ int s_cand_n, s_wsum[n_warps];
      __shared__ unsigned s_top_bin;
      static_assert(kHistBins == 4 * kSelThreads, "four bins per thread");
      unsigned* gh = sel_scratch(p.hist, p.hist_max_blocks, static_cast<int>(blockIdx.x)).hist;
      unsigned v[4];
      int mine = 0;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int bin = kHistBins - 4 * tid - 1 - j;
        v[j] = gh[bin];
        gh[bin] = 0;
        mine += static_cast<int>(v[j]);
      }
      int incl = mine;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int x = __shfl_up_sync(0xffffffffu, incl, o);
        if (lane >= o) incl += x;
      }
      if (lane == 31) s_wsum[warp] = incl;
      if (tid == 0) s_cand_n = 0;
      __syncthreads();
      for (int w = 0; w < warp; ++w) incl += s_wsum[w];
      const int excl = incl - mine;
      if (excl < p.n_top && incl >= p.n_top) {
        int acc = excl;
        for (int j = 0; j < 4; ++j) {
          if (acc + static_cast<int>(v[j]) >= p.n_top) {
            s_top_bin = static_cast<unsigned>(kHistBins - 4 * tid - 1 - j);
            s_need = p.n_top - acc;
            break;
          }
          acc += static_cast<int>(v[j]);
        }
      }
      __syncthreads();
      const unsigned top_bin = s_top_bin;
      for (i64 b8 = 0; b8 < n_vis; b8 += kSelThreads * kSelBatch) {
        unsigned kk[kSelBatch];
#pragma unroll
        for (int u = 0; u < kSelBatch; ++u) {
          const i64 b = b8 + u * kSelThreads + tid;
          kk[u] = b < n_vis ? fkey(sc[b]) : 0u;
        }
#pragma unroll
        for (int u = 0; u < kSelBatch; ++u) {
        const i64 b = b8 + u * kSelThreads + tid;
        const unsigned k = kk[u];
        const bool in = b < n_vis && (k >> kHistShift) == top_bin;
        const unsigned m = __ballot_sync(0xffffffffu, in);
        int base = 0;
        if (lane == 0 && m) base = atomicAdd(&s_cand_n, __popc(m));
        base = __shfl_sync(0xffffffffu, base, 0);
        if (in) {
          const int idx = base + __popc(m & ((1u << lane) - 1u));
          if (idx < kCandCap) cand[idx] = k;
        }
        }
      }
      __syncthreads();
      const int n_c = s_cand_n;
      if (n_c <= kCandCap) {
        full_radix = false;
        // Radix select inside the bin over the low bits: 8, 8 and 4 bits.
        unsigned prefix = top_bin << kHistShift, mask = ~0u << kHistShift;
        for (int pass = 0; pass < 3; ++pass) {
          const int shift = pass == 0 ? 12 : pass == 1 ? 4 : 0;
          const unsigned dmask = pass == 2 ? 15u : 255u;
          for (int i = tid; i < 256; i += kSelThreads) hist[i] = 0;
          __syncthreads();
          for (int i = tid; i < n_c; i += kSelThreads) {
            const unsigned k = cand[i];
            if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & dmask], 1u);
          }
          __syncthreads();
          if (warp == 0) {
            unsigned bin;
            int need = s_need;
            find_bin(hist, lane, &bin, &need);
            if (lane == 0) {
              s_need = need;
              s_prefix = prefix | (bin << shift);
              s_mask = mask | (dmask << shift);
            }
          }
          __syncthreads();
          prefix = s_prefix;
          mask = s_mask;
        }
      } else if (tid == 0) {
        s_prefix = 0;
        s_mask = 0;
        s_need = p.n_top;
      }
      __syncthreads();
    }
    for (int shift = 24; full_radix && shift >= 0; shift -= 8) {
      for (int i = tid; i < 256; i += kSelThreads) hist[i] = 0;
      __syncthreads();
      const unsigned prefix = s_prefix, mask = s_mask;
      for (i64 b8 = 0; b8 < n_vis; b8 += kSelThreads * kSelBatch) {
        unsigned kk[kSelBatch];
#pragma unroll
        for (int u = 0; u < kSelBatch; ++u) {
          const i64 b = b8 + u * kSelThreads + tid;
          kk[u] = b < n_vis ? fkey(sc[b]) : 0u;
        }
#pragma unroll
        for (int u = 0; u < kSelBatch; ++u) {
          const i64 b = b8 + u * kSelThreads + tid;
          const unsigned k = kk[u];
          const bool in = b < n_vis && (k & mask) == prefix;
          const unsigned act = __ballot_sync(0xffffffffu, in);
          if (in) {
            const unsigned bin = (k >> shift) & 255u;
            const unsigned peers = __match_any_sync(act, bin);
            if (lane == __ffs(peers) - 1) atomicAdd(&hist[bin], static_cast<unsigned>(__popc(peers)));
          }
        }
      }
      __syncthreads();
      if (warp == 0) {
        unsigned bin;
        int need = s_need;
        find_bin(hist, lane, &bin, &need);
        if (lane == 0) {
          s_need = need;
          s_prefix = prefix | (bin << shift);
          s_mask = mask | (255u << shift);
        }
      }
      __syncthreads();
    }
    const unsigned thr = s_prefix;
    const int need_eq = s_need;  // keys equal to thr to take, lowest blocks first

    // Compaction in block order: each warp owns a contiguous range.
    __shared__ int w_take[n_warps], w_eq[n_warps];
    const i64 per = (n_vis + n_warps - 1) / n_warps;
    const i64 r0 = static_cast<i64>(warp) * per, r1 = std::min<i64>(n_vis, r0 + per);
    int n_take = 0, n_eq = 0;
    for (i64 b8 = r0; b8 < r1; b8 += kWarp * kSelBatch) {
      unsigned kk[kSelBatch];
#pragma unroll
      for (int u = 0; u < kSelBatch; ++u) {
        const i64 b = b8 + u * kWarp + lane;
        kk[u] = b < r1 ? fkey(sc[b]) : 0u;
      }
#pragma unroll
      for (int u = 0; u < kSelBatch; ++u) {
        const bool ok = b8 + u * kWarp + lane < r1;
        n_take += ok && kk[u] > thr;
        n_eq += ok && kk[u] == thr;
      }
    }
    n_take = warp_sum_i(n_take);
    n_eq = warp_sum_i(n_eq);
    if (lane == 0) w_take[warp] = n_take, w_eq[warp] = n_eq;
    __syncthreads();
    int base = 0, eq_before = 0;
    for (int w = 0; w < warp; ++w) eq_before += w_eq[w];
    // Rows of earlier warps: their strict takes plus their share of ties.
    for (int w = 0; w < warp; ++w) {
      int eb = 0;
      for (int v = 0; v < w; ++v) eb += w_eq[v];
      base += w_take[w] + max(0, min(w_eq[w], need_eq - eb));
    }
    for (i64 b8 = r0; b8 < r1; b8 += kWarp * kSelBatch) {
      unsigned kk[kSelBatch];
#pragma unroll
      for (int u = 0; u < kSelBatch; ++u) {
        const i64 b = b8 + u * kWarp + lane;
        kk[u] = b < r1 ? fkey(sc[b]) : 0u;
      }
#pragma unroll
      for (int u = 0; u < kSelBatch; ++u) {
      const i64 b = b8 + u * kWarp + lane;
      const unsigned k = kk[u];
      const bool is_eq = b < r1 && k == thr;
      const unsigned eqm = __ballot_sync(0xffffffffu, is_eq);
      const int eq_rank = eq_before + __popc(eqm & ((1u << lane) - 1u));
      const bool take = b < r1 && (k > thr || (is_eq && eq_rank < need_eq));
      const unsigned tm = __ballot_sync(0xffffffffu, take);
      if (take) {
        const int slot = base + __popc(tm & ((1u << lane) - 1u));
        for (i64 j = 0; j < P; ++j) out[slot * P + j] = static_cast<int>(b * P + j);
        note(b);
      }
      base += __popc(tm);
      eq_before += __popc(eqm);
      }
    }
    if (tid == 0) s_base = p.n_top;
    __syncthreads();
  } else {
    for (i64 r = tid; r < n_vis * P; r += kSelThreads) out[r] = static_cast<int>(r);
    for (i64 b = tid; b < n_vis; b += kSelThreads) note(b);
    if (tid == 0) s_base = static_cast<int>(n_vis);
    __syncthreads();
  }
  const i64 n_blk_rows = static_cast<i64>(s_base) * P;
  for (i64 pp = n_vis * P + tid; pp <= pos; pp += kSelThreads)
    out[n_blk_rows + (pp - n_vis * P)] = static_cast<int>(pp);
  if (tid == 0) p.n_sel[t] = static_cast<int>(n_blk_rows + (pos + 1 - n_vis * P));
  if (p.dist) {
    __syncthreads();
    if (tid < 4 && s_dist[tid]) atomicAdd(&p.dist[tid], static_cast<unsigned long long>(s_dist[tid]));
  }
}

// --- Decode selection over many CTAs (histogram path) -------------------------
// Per query, after idx_score8_kernel filled its histogram:
//   sel_bin:   one CTA: the bin holding the n_top-th score, how many to take
//              inside it; clears the histogram.
//   sel_cand:  CTA per chunk of kSelChunk blocks: counts the blocks above the
//              bin, appends the bin's blocks (key, index) to a candidate list.
//   sel_thr:   one CTA: the exact threshold and how many keys equal to it to
//              take (radix over the candidates; with too many candidates, over
//              all scores), each chunk's first output slot and the ties
//              before it; the trailing rows and n_sel.
//   sel_write: CTA per chunk: its blocks above the threshold, and its share of
//              the ties, in block order.
// The result equals idx_select_kernel's: blocks in block order, ties to the
// earlier blocks.
__global__ void __launch_bounds__(kSelThreads) sel_bin_kernel(IdxSelect p, i64 t0, i64 max_blocks) {
  const i64 pos = p.p0 + t0 + blockIdx.y;
  if ((pos + 1) / p.P <= p.n_top) return;
  const SelScratch sc = sel_scratch(p.hist, max_blocks, static_cast<int>(blockIdx.y));
  const int tid = static_cast<int>(threadIdx.x), lane = tid % kWarp, warp = tid / kWarp;
  __shared__ int s_wsum[kSelThreads / kWarp];
  unsigned v[4];
  int mine = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int bin = kHistBins - 4 * tid - 1 - j;
    v[j] = sc.hist[bin];
    sc.hist[bin] = 0;
    mine += static_cast<int>(v[j]);
  }
  int incl = mine;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int x = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += x;
  }
  if (lane == 31) s_wsum[warp] = incl;
  __syncthreads();
  for (int w = 0; w < warp; ++w) incl += s_wsum[w];
  const int excl = incl - mine;
  if (excl < p.n_top && incl >= p.n_top) {
    int acc = excl;
    for (int j = 0; j < 4; ++j) {
      if (acc + static_cast<int>(v[j]) >= p.n_top) {
        sc.ctrl[0] = kHistBins - 4 * tid - 1 - j;
        sc.ctrl[1] = p.n_top - acc;
        break;
      }
      acc += static_cast<int>(v[j]);
    }
  }
  if (tid == 0) sc.ctrl[2] = 0;
}

__global__ void __launch_bounds__(256) sel_cand_kernel(IdxSelect p, i64 t0, i64 stride, i64 max_blocks) {
  const i64 pos = p.p0 + t0 + blockIdx.y;
  const i64 n_vis = (pos + 1) / p.P;
  if (n_vis <= p.n_top) return;
  const SelScratch sc = sel_scratch(p.hist, max_blocks, static_cast<int>(blockIdx.y));
  const i64 c0 = static_cast<i64>(blockIdx.x) * kSelChunk;
  if (c0 >= n_vis) return;
  const float* scores = p.scores + static_cast<i64>(blockIdx.y) * stride;
  const unsigned top = static_cast<unsigned>(sc.ctrl[0]);
  const int tid = static_cast<int>(threadIdx.x), lane = tid % kWarp;
  int above = 0;
  constexpr int kPer = kSelChunk / 256;
  unsigned kk[kPer];
#pragma unroll
  for (int u = 0; u < kPer; ++u) {
    const i64 b = c0 + u * 256 + tid;
    kk[u] = b < n_vis ? fkey(scores[b]) : 0u;
  }
#pragma unroll
  for (int u = 0; u < kPer; ++u) {
    const i64 b = c0 + u * 256 + tid;
    const bool ok = b < n_vis;
    const unsigned bin = kk[u] >> kHistShift;
    above += ok && bin > top;
    const bool in = ok && bin == top;
    const unsigned m = __ballot_sync(0xffffffffu, in);
    int base = 0;
    if (lane == 0 && m) base = atomicAdd(&sc.ctrl[2], __popc(m));
    base = __shfl_sync(0xffffffffu, base, 0);
    if (in) {
      const int idx = base + __popc(m & ((1u << lane) - 1u));
      if (idx < kSelCandG) {
        sc.cand[2 * idx] = kk[u];
        sc.cand[2 * idx + 1] = static_cast<unsigned>(b);
      }
    }
  }
  above = warp_sum_i(above);
  __shared__ int s_above[8];
  if (lane == 0) s_above[tid / kWarp] = above;
  __syncthreads();
  if (tid == 0) {
    int a = 0;
    for (int w = 0; w < 8; ++w) a += s_above[w];
    sc.above[blockIdx.x] = a;
  }
}

__global__ void __launch_bounds__(kSelThreads) sel_thr_kernel(IdxSelect p, i64 t0, i64 stride, i64 max_blocks) {
  const i64 t = t0 + blockIdx.y;
  const i64 pos = p.p0 + t;
  const i64 P = p.P;
  const i64 n_vis = (pos + 1) / P;
  int* out = p.sel + t * p.max_sel;
  const int tid = static_cast<int>(threadIdx.x), lane = tid % kWarp, warp = tid / kWarp;
  if (n_vis <= p.n_top) return;  // idx_select_kernel handles short contexts
  const SelScratch sc = sel_scratch(p.hist, max_blocks, static_cast<int>(blockIdx.y));
  const float* scores = p.scores + static_cast<i64>(blockIdx.y) * stride;
  const int n_chunks = static_cast<int>((n_vis + kSelChunk - 1) / kSelChunk);
  __shared__ unsigned hist[256];
  __shared__ unsigned s_prefix, s_mask;
  __shared__ int s_need;
  __shared__ int s_take[1024], s_eq[1024];  // per chunk (n_chunks <= 1024: 2M blocks)
  const int n_c = sc.ctrl[2];
  const bool fallback = n_c > kSelCandG;
  for (int c = tid; c < n_chunks; c += kSelThreads) {
    s_take[c] = fallback ? 0 : sc.above[c];
    s_eq[c] = 0;
  }
  if (tid == 0) {
    if (fallback) {
      s_prefix = 0;
      s_mask = 0;
      s_need = p.n_top;
    } else {
      s_prefix = static_cast<unsigned>(sc.ctrl[0]) << kHistShift;
      s_mask = ~0u << kHistShift;
      s_need = sc.ctrl[1];
    }
  }
  __syncthreads();
  // Radix passes: over the candidates (low 20 bits: 8, 8, 4) or, after an
  // overflow, over all scores (8 bits at a time from the top).
  const int passes = fallback ? 4 : 3;
  for (int pass = 0; pass < passes; ++pass) {
    const int shift = fallback ? 24 - 8 * pass : pass == 0 ? 12 : pass == 1 ? 4 : 0;
    const unsigned dmask = (!fallback && pass == 2) ? 15u : 255u;
    for (int i = tid; i < 256; i += kSelThreads) hist[i] = 0;
    __syncthreads();
    const unsigned prefix = s_prefix, mask = s_mask;
    if (fallback) {
      for (i64 b = tid; b < n_vis; b += kSelThreads) {
        const unsigned k = fkey(scores[b]);
        if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & dmask], 1u);
      }
    } else {
      for (int i = tid; i < n_c; i += kSelThreads) {
        const unsigned k = sc.cand[2 * i];
        if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & dmask], 1u);
      }
    }
    __syncthreads();
    if (warp == 0) {
      unsigned bin;
      int need = s_need;
      find_bin(hist, lane, &bin, &need);
      if (lane == 0) {
        s_need = need;
        s_prefix = prefix | (bin << shift);
        s_mask = mask | (dmask << shift);
      }
    }
    __syncthreads();
  }
  const unsigned thr = s_prefix;
  const int need_eq = s_need;
  // Per-chunk counts above the threshold and equal to it.
  if (fallback) {
    for (i64 b = tid; b < n_vis; b += kSelThreads) {
      const unsigned k = fkey(scores[b]);
      if (k > thr) atomicAdd(&s_take[b / kSelChunk], 1);
      if (k == thr) atomicAdd(&s_eq[b / kSelChunk], 1);
    }
  } else {
    for (int i = tid; i < n_c; i += kSelThreads) {
      const unsigned k = sc.cand[2 * i];
      const int c = static_cast<int>(sc.cand[2 * i + 1] / kSelChunk);
      if (k > thr) atomicAdd(&s_take[c], 1);
      if (k == thr) atomicAdd(&s_eq[c], 1);
    }
  }
  __syncthreads();
  if (tid == 0) {
    int base = 0, eqb = 0;
    for (int c = 0; c < n_chunks; ++c) {
      sc.off[c] = base;
      sc.eqb[c] = eqb;
      base += s_take[c] + max(0, min(s_eq[c], need_eq - eqb));
      eqb += s_eq[c];
    }
    sc.ctrl[3] = static_cast<int>(thr);
    sc.ctrl[4] = need_eq;
  }
  // Trailing rows (the partial block) and the count.
  const i64 n_blk_rows = static_cast<i64>(p.n_top) * P;
  for (i64 pp = n_vis * P + tid; pp <= pos; pp += kSelThreads) out[n_blk_rows + (pp - n_vis * P)] = static_cast<int>(pp);
  if (tid == 0) p.n_sel[t] = static_cast<int>(n_blk_rows + (pos + 1 - n_vis * P));
}

__global__ void __launch_bounds__(256) sel_write_kernel(IdxSelect p, i64 t0, i64 stride, i64 max_blocks) {
  const i64 t = t0 + blockIdx.y;
  const i64 pos = p.p0 + t;
  const i64 P = p.P;
  const i64 n_vis = (pos + 1) / P;
  if (n_vis <= p.n_top) return;
  const i64 c0 = static_cast<i64>(blockIdx.x) * kSelChunk;
  if (c0 >= n_vis) return;
  const SelScratch sc = sel_scratch(p.hist, max_blocks, static_cast<int>(blockIdx.y));
  const float* scores = p.scores + static_cast<i64>(blockIdx.y) * stride;
  int* out = p.sel + t * p.max_sel;
  const unsigned thr = static_cast<unsigned>(sc.ctrl[3]);
  const int need_eq = sc.ctrl[4];
  const int tid = static_cast<int>(threadIdx.x), lane = tid % kWarp, warp = tid / kWarp;
  constexpr int kW = 8, kPerWarp = kSelChunk / kW;  // each warp a contiguous range
  const i64 r0 = c0 + static_cast<i64>(warp) * kPerWarp, r1 = std::min<i64>(n_vis, r0 + kPerWarp);
  __shared__ int w_take[kW], w_eq[kW];
  __shared__ unsigned s_dist[4];
  if (tid < 4) s_dist[tid] = 0;
  int n_take = 0, n_eq = 0;
  constexpr int kB = kPerWarp / kWarp;  // 8 per lane
  unsigned kk[kB];
#pragma unroll
  for (int u = 0; u < kB; ++u) {
    const i64 b = r0 + u * kWarp + lane;
    kk[u] = b < r1 ? fkey(scores[b]) : 0u;
  }
#pragma unroll
  for (int u = 0; u < kB; ++u) {
    const bool ok = r0 + u * kWarp + lane < r1;
    n_take += ok && kk[u] > thr;
    n_eq += ok && kk[u] == thr;
  }
  n_take = warp_sum_i(n_take);
  n_eq = warp_sum_i(n_eq);
  if (lane == 0) w_take[warp] = n_take, w_eq[warp] = n_eq;
  __syncthreads();
  int eq_before = sc.eqb[blockIdx.x], base = sc.off[blockIdx.x];
  for (int w = 0; w < warp; ++w) {
    base += w_take[w] + max(0, min(w_eq[w], need_eq - eq_before));
    eq_before += w_eq[w];
  }
#pragma unroll
  for (int u = 0; u < kB; ++u) {
    const i64 b = r0 + u * kWarp + lane;
    const bool ok = b < r1;
    const bool is_eq = ok && kk[u] == thr;
    const unsigned eqm = __ballot_sync(0xffffffffu, is_eq);
    const int eq_rank = eq_before + __popc(eqm & ((1u << lane) - 1u));
    const bool take = ok && (kk[u] > thr || (is_eq && eq_rank < need_eq));
    const unsigned tm = __ballot_sync(0xffffffffu, take);
    if (take) {
      const int slot = base + __popc(tm & ((1u << lane) - 1u));
      for (i64 j = 0; j < P; ++j) out[slot * P + j] = static_cast<int>(b * P + j);
      if (p.counts) atomicAdd(&p.counts[(b * P) >> p.count_shift], 1);
      if (p.dist) atomicAdd(&s_dist[dist_bin(pos - b * P)], 1u);
    }
    base += __popc(tm);
    eq_before += __popc(eqm);
  }
  if (p.dist) {
    __syncthreads();
    if (tid < 4 && s_dist[tid]) atomicAdd(&p.dist[tid], static_cast<unsigned long long>(s_dist[tid]));
  }
}

// --- Staged host selections ------------------------------------------------------
__device__ __forceinline__ bool kv_in_host(const KvStage& st, const KvRows& kv, i64 row) {
  const auto* b = static_cast<const unsigned char*>(kv.blocks[row >> kv.block_shift]);
  return b >= st.host_lo && b < st.host_hi;
}

// One thread per (query, group of P selected rows): the first to see a host
// group claims the next slot.
__global__ void kv_stage_claim_kernel(KvStage st, KvRows kv, const int* sel, const int* n_sel, i64 max_sel, int P,
                                      int groups_per_q) {
  const i64 t = blockIdx.y;
  const int gi = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (gi >= groups_per_q || gi * P >= n_sel[t]) return;
  const int r = sel[t * max_sel + gi * P];
  if (r % P != 0 || !kv_in_host(st, kv, r)) return;  // trailing rows are never host rows
  const int g = r / P;
  if (atomicCAS(&st.slot[g], -1, -2) != -1) return;
  const int k = atomicAdd(st.count, 1);
  st.list[k] = g;
  st.slot[g] = k < st.cap_groups ? k : -3;
}

// Copies the claimed groups (P contiguous rows each) into the stage, 16
// bytes per thread.
__global__ void kv_stage_gather_kernel(KvStage st, KvRows kv, int P) {
  const int n = min(*st.count, st.cap_groups);
  const std::size_t gbytes = static_cast<std::size_t>(P) * (2 * kv.half);
  const int per = static_cast<int>(gbytes / 16);
  const i64 mask = (i64{1} << kv.block_shift) - 1;
  for (int k = blockIdx.x; k < n; k += gridDim.x) {
    const i64 r = static_cast<i64>(st.list[k]) * P;
    const auto* src = reinterpret_cast<const uint4*>(static_cast<const unsigned char*>(kv.blocks[r >> kv.block_shift]) +
                                                     static_cast<std::size_t>(r & mask) * (2 * kv.half));
    auto* dst = reinterpret_cast<uint4*>(st.buf + static_cast<std::size_t>(k) * gbytes);
    for (int i = threadIdx.x; i < per; i += blockDim.x) dst[i] = src[i];
  }
}

__global__ void kv_stage_rewrite_kernel(KvStage st, int* sel, const int* n_sel, i64 max_sel, int P) {
  const i64 t = blockIdx.y;
  const int j = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (j >= n_sel[t]) return;
  const int r = sel[t * max_sel + j];
  const int k = st.slot[r / P];
  if (k >= 0) sel[t * max_sel + j] = static_cast<int>(st.virt_row + static_cast<i64>(k) * P + r % P);
}

__global__ void kv_stage_reset_kernel(KvStage st) {
  const int n = *st.count;
  if (st.total && blockIdx.x == 0 && threadIdx.x == 0) {
    st.total[0] += static_cast<unsigned long long>(min(n, st.cap_groups));
    st.total[1] += static_cast<unsigned long long>(max(0, n - st.cap_groups));
  }
  for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < n; k += gridDim.x * blockDim.x) st.slot[st.list[k]] = -1;
}

__global__ void zero_int_kernel(int* p) { *p = 0; }


// --- T3 fast lane --------------------------------------------------------------

__global__ void __launch_bounds__(256) t3_post_kernel(T3Mailbox mb, const float* cur, const int* sel,
                                                      const float* wsel, i64 n_cur, i64 n_sel, int layer,
                                                      i64 T, unsigned seq) {
  for (i64 i = threadIdx.x; i < n_cur; i += 256) mb.h_cur[i] = cur[i];
  for (i64 i = threadIdx.x; i < n_sel; i += 256) {
    mb.h_sel[i] = sel[i];
    mb.h_wsel[i] = wsel[i];
  }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    volatile unsigned* r = mb.req;
    r[1] = static_cast<unsigned>(layer);
    r[2] = static_cast<unsigned>(T);
    __threadfence_system();
    r[0] = seq;
    __threadfence_system();
  }
}

__global__ void __launch_bounds__(1024) t3_wait_add_kernel(T3Mailbox mb, float* out, i64 n, unsigned seq) {
  if (threadIdx.x == 0) {
    const volatile unsigned* d = mb.done;
    while (static_cast<int>(*d - seq) < 0) __nanosleep(256);
    __threadfence_system();
  }
  __syncthreads();
  for (i64 i = threadIdx.x; i < n; i += 1024) out[i] += __ldcv(mb.h_out + i);
}

constexpr int kAttnThreads = 256;
constexpr int kAttnWarps = kAttnThreads / kWarp;
constexpr int kMaxGroup = 8;  // query heads per KV head

// Eight consecutive elements i0..i0+7 of one head row (i0 % 8 == 0).
__device__ __forceinline__ void kv_elem8(const unsigned char* head, int i0, KvFormat f, int D, float* o) {
  if (f == KvFormat::Q8) {
    const float d = h2f(reinterpret_cast<const std::uint16_t*>(head)[i0 >> 5]);
    const auto* w = reinterpret_cast<const std::uint32_t*>(head + 2 * (D / 32) + i0);
#pragma unroll
    for (int j = 0; j < 8; ++j)
      o[j] = d * static_cast<float>(static_cast<std::int8_t>((w[j >> 2] >> (8 * (j & 3))) & 255u));
    return;
  }
  if (f == KvFormat::F16) {
    const auto* w = reinterpret_cast<const std::uint32_t*>(head) + i0 / 2;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const std::uint32_t u = w[j];
      o[2 * j] = h2f(static_cast<std::uint16_t>(u & 0xFFFFu));
      o[2 * j + 1] = h2f(static_cast<std::uint16_t>(u >> 16));
    }
    return;
  }
  const float gs = *reinterpret_cast<const float*>(head);
  const auto* b = reinterpret_cast<const q::BlockNvfp4*>(head + 4) + (i0 >> 6);
  const int sb = (i0 >> 4) & 3;
  const float sc = gs * q::ue4m3_half(b->d[sb]);
  const auto* w = reinterpret_cast<const std::uint32_t*>(b->qs + sb * 8);
  const unsigned hi = (i0 & 8) ? 4u : 0u;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const std::uint32_t byte = (w[j >> 2] >> (8 * (j & 3))) & 255u;
    o[j] = sc * q::fp4x2((byte >> hi) & 15u);
  }
}

// Block (query t0 + blockIdx.z, KV head blockIdx.y, split blockIdx.x): rows
// [x * kQsaSplitRows, ...) of the query's selection for the G query heads of
// the KV head; a warp per row at a time, each lane 8 of the D elements;
// online softmax per head. Writes per head (max, sum, acc[D]) to part.
__global__ void __launch_bounds__(kAttnThreads) qsa_split_kernel(QsaAttn p, i64 t0, int n_split) {
  const i64 t = t0 + blockIdx.z;
  const int g = static_cast<int>(blockIdx.y);
  const KvRows& kv = p.kv;
  const int G = p.H / kv.Hkv, D = kv.D;
  const int tid = static_cast<int>(threadIdx.x), lane = tid % kWarp, warp = tid / kWarp;
  __shared__ float qs[kMaxGroup * kMaxHead];
  __shared__ float s_m[kAttnWarps][kMaxGroup], s_l[kAttnWarps][kMaxGroup];
  __shared__ float s_acc[kMaxGroup * kMaxHead];
  for (int i = tid; i < G * D; i += kAttnThreads) {
    qs[i] = p.q[(t * p.H + g * G) * D + i];
    s_acc[i] = 0.0f;
  }
  __syncthreads();
  const int n = p.n_sel[t];
  const int* cells = p.sel + t * p.max_sel;
  const int j0 = static_cast<int>(blockIdx.x) * kQsaSplitRows;
  const int j1 = min(n, j0 + kQsaSplitRows);
  const std::size_t k_off = static_cast<std::size_t>(g) * kv.head_bytes, v_off = kv.half + k_off;
  const float scale = 1.0f / sqrtf(static_cast<float>(D));
  const int i0 = lane * 8;
  const bool act = i0 < D;
  float m[kMaxGroup], l[kMaxGroup], acc[kMaxGroup][8];
#pragma unroll
  for (int h = 0; h < kMaxGroup; ++h) {
    m[h] = -INFINITY;
    l[h] = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[h][j] = 0.0f;
  }
  for (int j = j0 + warp; j < j1; j += kAttnWarps) {
    const unsigned char* row = kv_row(kv, cells[j]);
    float k8[8] = {}, v8[8] = {};
    if (act) {
      kv_elem8(row + k_off, i0, kv.fmt, D, k8);
      kv_elem8(row + v_off, i0, kv.fmt, D, v8);
    }
#pragma unroll
    for (int h = 0; h < kMaxGroup; ++h) {
      if (h >= G) break;
      float d = 0.0f;
      if (act)
#pragma unroll
        for (int e = 0; e < 8; ++e) d = fmaf(qs[h * D + i0 + e], k8[e], d);
      d = warp_sum(d) * scale;
      const float mn = fmaxf(m[h], d);
      const float corr = expf(m[h] - mn), pr = expf(d - mn);
      l[h] = l[h] * corr + pr;
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[h][e] = fmaf(pr, v8[e], acc[h][e] * corr);
      m[h] = mn;
    }
  }
  // Merge the warps: the CTA max per head, then rescaled sums.
  if (lane == 0)
    for (int h = 0; h < G; ++h) s_m[warp][h] = m[h], s_l[warp][h] = l[h];
  __syncthreads();
  // In warp order, so the sums do not depend on scheduling.
  for (int w = 0; w < kAttnWarps; ++w) {
    if (warp == w && act) {
#pragma unroll
      for (int h = 0; h < kMaxGroup; ++h) {
        if (h >= G) break;
        float M = -INFINITY;
        for (int v = 0; v < kAttnWarps; ++v) M = fmaxf(M, s_m[v][h]);
        if (m[h] == -INFINITY) continue;
        const float f = expf(m[h] - M);
#pragma unroll
        for (int e = 0; e < 8; ++e) s_acc[h * D + i0 + e] += acc[h][e] * f;
      }
    }
    __syncthreads();
  }
  const i64 stride = static_cast<i64>(D) + 2;
  float* part = p.part + ((blockIdx.z * p.H + static_cast<i64>(g) * G) * n_split + blockIdx.x) * stride;
  for (int h = 0; h < G; ++h) {
    float* ph = part + static_cast<i64>(h) * n_split * stride;
    if (tid == 0) {
      float M = -INFINITY;
      for (int w = 0; w < kAttnWarps; ++w) M = fmaxf(M, s_m[w][h]);
      float L = 0.0f;
      if (M != -INFINITY)
        for (int w = 0; w < kAttnWarps; ++w)
          if (s_m[w][h] != -INFINITY) L += s_l[w][h] * expf(s_m[w][h] - M);
      ph[0] = M;
      ph[1] = L;
    }
    for (int i = tid; i < D; i += kAttnThreads) ph[2 + i] = s_acc[h * D + i];
  }
}

// Prefill attention on tensor cores (Qwen4: 8 query heads per KV head, head
// size 256). Same grid and partial-sum layout as qsa_split_kernel: one CTA
// per (64 selected rows, KV head, query), 4 warps. The 8 query heads are the
// m8 side of wmma m8n32k16 tiles.
//  - K and V rows are staged as FP16 values that hold them exactly: F16 rows
//    as is; Q8 rows (int8 x FP16 scale, 19 bits) as high and low FP16 parts;
//    NVFP4 rows as E2M1 x E4M3 (at most 6 bits) with the row's f32 scale
//    applied to the score and to the probability instead.
//  - The query and the probabilities are split into high and low FP16 parts.
//  - Each k-step is summed into a fresh accumulator, smallest products
//    first, and added to the running sum in IEEE f32 (Ampere's in-MMA
//    accumulation truncates).
// Scores and outputs equal the scalar kernel's to about 1e-6 relative.
constexpr int kTcaD = 256, kTcaG = 8, kTcaStage = 32, kTcaLd = kTcaD + 8, kTcaPLd = kTcaStage + 8;
constexpr int kTcaWarps = 4, kTcaThreads = kTcaWarps * kWarp;
struct TcaSmem {
  __half qh[kTcaG * kTcaLd], ql[kTcaG * kTcaLd];
  __half sh[kTcaStage * kTcaLd], sl[kTcaStage * kTcaLd];  // staged K or V rows
  float part[kTcaWarps][kTcaG][kTcaStage];
  float S[kTcaG][kQsaSplitRows];
  float rs[kQsaSplitRows], rv[kTcaStage];  // K and V row scales (NVFP4); 1 otherwise
  __half ph[kTcaG * kTcaPLd], pl[kTcaG * kTcaPLd];
  float M[kTcaG], L[kTcaG];
};

// Stages rows j0 + [0, kTcaStage) of the selection (K or V half) as exact
// FP16 parts; rows past n are zeros. Returns via rs the NVFP4 row scales.
// kV: NVFP4 value rows staged whole (row scale included) times `mult`, a
// power of two that keeps the split's largest value near 2^15, as high and
// low parts (22 bits) instead of exact parts and a scale: the scale folded
// into the probabilities would push them into FP16's subnormal range.
template <KvFormat F, bool kV = false>
__device__ void tca_stage(TcaSmem& sm, const KvRows& kv, const int* cells, int j0, int n, std::size_t off,
                          float* rs, float mult = 1.0f) {
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kPer = kTcaD / 8;  // 8-element groups per row
  for (int e = tid; e < kTcaStage * kPer; e += kTcaThreads) {
    const int r = e / kPer, i0 = (e % kPer) * 8;
    const int j = j0 + r;
    float x[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float rsc = 1.0f;
    if (j < n) {
      const unsigned char* head = kv_row(kv, cells[j]) + off;
      if constexpr (F == KvFormat::NVFP4) {
        rsc = *reinterpret_cast<const float*>(head);
        const auto* b = reinterpret_cast<const q::BlockNvfp4*>(head + 4) + (i0 >> 6);
        const int sb = (i0 >> 4) & 3;
        const float sc = kV ? rsc * q::ue4m3_half(b->d[sb]) : q::ue4m3_half(b->d[sb]);
        const auto* w = reinterpret_cast<const std::uint32_t*>(b->qs + sb * 8);
        const unsigned hi = (i0 & 8) ? 4u : 0u;
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) {
          const std::uint32_t byte = (w[jj >> 2] >> (8 * (jj & 3))) & 255u;
          x[jj] = sc * q::fp4x2((byte >> hi) & 15u);
          if constexpr (kV) x[jj] *= mult;
        }
      } else {
        kv_elem8(head, i0, F, kTcaD, x);
      }
    }
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) {
      const __half h = __float2half_rn(x[jj]);
      sm.sh[r * kTcaLd + i0 + jj] = h;
      if constexpr (F == KvFormat::Q8 || kV) sm.sl[r * kTcaLd + i0 + jj] = __float2half_rn(x[jj] - __half2float(h));
    }
    if (i0 == 0) rs[r] = rsc;
  }
}

template <KvFormat F>
__global__ void __launch_bounds__(kTcaThreads) qsa_split_tc_kernel(QsaAttn p, i64 t0, int n_split) {
  using namespace nvcuda;
  extern __shared__ __align__(128) unsigned char tca_raw[];
  TcaSmem& sm = *reinterpret_cast<TcaSmem*>(tca_raw);
  const i64 t = t0 + blockIdx.z;
  const int g = static_cast<int>(blockIdx.y);
  const KvRows& kv = p.kv;
  const int tid = static_cast<int>(threadIdx.x), warp = tid / kWarp, lane = tid % kWarp;
  for (int i = tid; i < kTcaG * kTcaD; i += kTcaThreads) {
    const int h = i / kTcaD, d = i % kTcaD;
    const float x = p.q[(t * p.H + g * kTcaG) * kTcaD + i];
    const __half hh = __float2half_rn(x);
    sm.qh[h * kTcaLd + d] = hh;
    sm.ql[h * kTcaLd + d] = __float2half_rn(x - __half2float(hh));
  }
  const int n = p.n_sel[t];
  const int* cells = p.sel + t * p.max_sel;
  const int j0 = static_cast<int>(blockIdx.x) * kQsaSplitRows;
  const std::size_t k_off = static_cast<std::size_t>(g) * kv.head_bytes, v_off = kv.half + k_off;
  const float scale = 1.0f / sqrtf(static_cast<float>(kTcaD));
  const i64 stride = static_cast<i64>(kTcaD) + 2;
  float* part = p.part + ((blockIdx.z * p.H + static_cast<i64>(g) * kTcaG) * n_split + blockIdx.x) * stride;
  if (j0 >= n) {  // nothing selected here
    for (int i = tid; i < kTcaG * stride; i += kTcaThreads) {
      const int h = i / static_cast<int>(stride), c = i % static_cast<int>(stride);
      part[static_cast<i64>(h) * n_split * stride + c] = c == 0 ? -INFINITY : 0.0f;
    }
    return;
  }
  // --- Scores: two stages of 32 rows; warp w sums k-steps [4w, 4w + 4). ---
  for (int st = 0; st < kQsaSplitRows / kTcaStage; ++st) {
    __syncthreads();
    tca_stage<F>(sm, kv, cells, j0 + st * kTcaStage, n, k_off, sm.rs + st * kTcaStage);
    __syncthreads();
    wmma::fragment<wmma::accumulator, 8, 32, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    for (int ks = warp * 4; ks < warp * 4 + 4; ++ks) {
      const int k = ks * 16;
      wmma::fragment<wmma::matrix_a, 8, 32, 16, __half, wmma::row_major> ah, al;
      wmma::fragment<wmma::matrix_b, 8, 32, 16, __half, wmma::col_major> bh;
      wmma::load_matrix_sync(ah, sm.qh + k, kTcaLd);
      wmma::load_matrix_sync(al, sm.ql + k, kTcaLd);
      wmma::load_matrix_sync(bh, sm.sh + k, kTcaLd);
      wmma::fragment<wmma::accumulator, 8, 32, 16, float> f;
      wmma::fill_fragment(f, 0.0f);
      wmma::mma_sync(f, al, bh, f);
      if constexpr (F == KvFormat::Q8) {
        wmma::fragment<wmma::matrix_b, 8, 32, 16, __half, wmma::col_major> bl;
        wmma::load_matrix_sync(bl, sm.sl + k, kTcaLd);
        wmma::mma_sync(f, ah, bl, f);
      }
      wmma::mma_sync(f, ah, bh, f);
#pragma unroll
      for (int e = 0; e < acc.num_elements; ++e) acc.x[e] += f.x[e];
    }
    wmma::store_matrix_sync(&sm.part[warp][0][0], acc, kTcaStage, wmma::mem_row_major);
    __syncthreads();
    for (int i = tid; i < kTcaG * kTcaStage; i += kTcaThreads) {
      const int h = i / kTcaStage, r = i % kTcaStage;
      const int j = st * kTcaStage + r;
      float d = sm.part[0][h][r];
#pragma unroll
      for (int w = 1; w < kTcaWarps; ++w) d += sm.part[w][h][r];
      if constexpr (F == KvFormat::NVFP4) d *= sm.rs[j];
      sm.S[h][j] = j0 + j < n ? d * scale : -INFINITY;
    }
  }
  __syncthreads();
  // --- Softmax over the 64 rows per head (warp w: heads 2w, 2w + 1). ---
  for (int h = warp * 2; h < warp * 2 + 2; ++h) {
    float m = fmaxf(sm.S[h][lane], sm.S[h][lane + 32]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float p0 = expf(sm.S[h][lane] - m), p1 = expf(sm.S[h][lane + 32] - m);
    float l = p0 + p1;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
    sm.S[h][lane] = p0;
    sm.S[h][lane + 32] = p1;
    if (lane == 0) sm.M[h] = m, sm.L[h] = l;
  }
  // --- Values: warp w owns output dims [64w, 64w + 64): two n-tiles. ---
  constexpr bool kVSplit = F == KvFormat::Q8 || F == KvFormat::NVFP4;
  float mult = 1.0f;
  if constexpr (F == KvFormat::NVFP4) {
    // |value| <= row scale x 2880 < 2^(E + 12) for the largest row scale
    // m 2^E (m in [0.5, 1)): mult = 2^(3 - E) keeps values below 2^15.
    __shared__ float s_rmax[kTcaWarps];
    float r = 0.0f;
    for (int j = tid; j < kQsaSplitRows; j += kTcaThreads)
      if (j0 + j < n) r = fmaxf(r, fabsf(*reinterpret_cast<const float*>(kv_row(kv, cells[j0 + j]) + v_off)));
#pragma unroll
    for (int o2 = 16; o2 > 0; o2 >>= 1) r = fmaxf(r, __shfl_xor_sync(0xffffffffu, r, o2));
    if (lane == 0) s_rmax[warp] = r;
    __syncthreads();
    float rm = 0.0f;
#pragma unroll
    for (int w = 0; w < kTcaWarps; ++w) rm = fmaxf(rm, s_rmax[w]);
    int E = 0;
    if (rm > 0.0f) (void)frexpf(rm, &E);
    mult = ldexpf(1.0f, 3 - E);
  }
  wmma::fragment<wmma::accumulator, 8, 32, 16, float> o[2];
  wmma::fill_fragment(o[0], 0.0f);
  wmma::fill_fragment(o[1], 0.0f);
  for (int st = 0; st < kQsaSplitRows / kTcaStage; ++st) {
    __syncthreads();
    tca_stage<F, F == KvFormat::NVFP4>(sm, kv, cells, j0 + st * kTcaStage, n, v_off, sm.rv, mult);
    __syncthreads();
    for (int i = tid; i < kTcaG * kTcaStage; i += kTcaThreads) {
      const int h = i / kTcaStage, r = i % kTcaStage;
      const float pr = sm.S[h][st * kTcaStage + r];
      const __half hh = __float2half_rn(pr);
      sm.ph[h * kTcaPLd + r] = hh;
      sm.pl[h * kTcaPLd + r] = __float2half_rn(pr - __half2float(hh));
    }
    __syncthreads();
    for (int ks = 0; ks < kTcaStage / 16; ++ks) {
      wmma::fragment<wmma::matrix_a, 8, 32, 16, __half, wmma::row_major> ah, al;
      wmma::load_matrix_sync(ah, sm.ph + ks * 16, kTcaPLd);
      wmma::load_matrix_sync(al, sm.pl + ks * 16, kTcaPLd);
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int n0 = warp * 64 + nt * 32;
        wmma::fragment<wmma::matrix_b, 8, 32, 16, __half, wmma::row_major> bh;
        wmma::load_matrix_sync(bh, sm.sh + ks * 16 * kTcaLd + n0, kTcaLd);
        wmma::fragment<wmma::accumulator, 8, 32, 16, float> f;
        wmma::fill_fragment(f, 0.0f);
        wmma::mma_sync(f, al, bh, f);
        if constexpr (kVSplit) {
          wmma::fragment<wmma::matrix_b, 8, 32, 16, __half, wmma::row_major> bl;
          wmma::load_matrix_sync(bl, sm.sl + ks * 16 * kTcaLd + n0, kTcaLd);
          wmma::mma_sync(f, ah, bl, f);
        }
        wmma::mma_sync(f, ah, bh, f);
#pragma unroll
        for (int e = 0; e < f.num_elements; ++e) o[nt].x[e] += f.x[e];
      }
    }
  }
  __syncthreads();
  // Partial sums out: [head][M, L, acc[D]] through shared (the stage buffer).
  float* out_sh = reinterpret_cast<float*>(sm.sh);  // 8 x 264 floats fit in sh + sl
#pragma unroll
  for (int nt = 0; nt < 2; ++nt)
    wmma::store_matrix_sync(out_sh + warp * 64 + nt * 32, o[nt], kTcaLd, wmma::mem_row_major);
  __syncthreads();
  for (int i = tid; i < kTcaG * static_cast<int>(stride); i += kTcaThreads) {
    const int h = i / static_cast<int>(stride), c = i % static_cast<int>(stride);
    const float v = c == 0 ? sm.M[h] : c == 1 ? sm.L[h] : out_sh[h * kTcaLd + c - 2] / mult;
    part[static_cast<i64>(h) * n_split * stride + c] = v;
  }
}

// Block (query t0 + blockIdx.x / H, head blockIdx.x % H): merges the splits,
// normalises and gates.
__global__ void __launch_bounds__(kAttnThreads) qsa_combine_kernel(QsaAttn p, i64 t0, int n_split) {
  const i64 tl = blockIdx.x / p.H, t = t0 + tl;
  const int h = static_cast<int>(blockIdx.x % p.H);
  const int D = p.kv.D;
  const i64 stride = static_cast<i64>(D) + 2;
  const float* part = p.part + ((tl * p.H + h) * n_split) * stride;
  float M = -INFINITY;
  for (int s = 0; s < n_split; ++s) M = fmaxf(M, part[s * stride]);
  float L = 0.0f;
  for (int s = 0; s < n_split; ++s)
    if (part[s * stride] != -INFINITY) L += part[s * stride + 1] * expf(part[s * stride] - M);
  const float inv = 1.0f / L;
  for (int d = static_cast<int>(threadIdx.x); d < D; d += kAttnThreads) {
    float acc = 0.0f;
    for (int s = 0; s < n_split; ++s) {
      const float ms = part[s * stride];
      if (ms != -INFINITY) acc = fmaf(part[s * stride + 2 + d], expf(ms - M), acc);
    }
    const float gate = p.qf[(t * p.H + h) * 2 * D + D + d];
    p.out[(t * p.H + h) * D + d] = acc * inv * sigmoidf_(gate);
  }
}

// Telemetry: attention entropy per query head, split over the rows
// (kEntSplitRows per block; block: split blockIdx.x, KV head blockIdx.y,
// query blockIdx.z; a warp per row at a time, as qsa_split_kernel). With scores s_j, m = max,
// l = sum e^(s_j - m), u = sum e^(s_j - m) s_j: H = m + log l - u / l.
// Each block writes (m, l, u) per head to p.part; qsa_entropy_combine
// merges the splits.
constexpr int kEntSplitRows = kQsaSplitRows;  // finer splits measured slower (the merge)
__global__ void __launch_bounds__(kAttnThreads) qsa_entropy_kernel(QsaAttn p, int n_split) {
  const i64 t = blockIdx.z;
  const int g = static_cast<int>(blockIdx.y);
  const KvRows& kv = p.kv;
  const int G = p.H / kv.Hkv, D = kv.D;
  const int tid = static_cast<int>(threadIdx.x), lane = tid % kWarp, warp = tid / kWarp;
  __shared__ float qs[kMaxGroup * kMaxHead];
  __shared__ float s_m[kAttnWarps][kMaxGroup], s_l[kAttnWarps][kMaxGroup], s_u[kAttnWarps][kMaxGroup];
  for (int i = tid; i < G * D; i += kAttnThreads) qs[i] = p.q[(t * p.H + g * G) * D + i];
  __syncthreads();
  const int n = p.n_sel[t];
  const int* cells = p.sel + t * p.max_sel;
  const int j0 = static_cast<int>(blockIdx.x) * kEntSplitRows;
  const int j1 = min(n, j0 + kEntSplitRows);
  const std::size_t k_off = static_cast<std::size_t>(g) * kv.head_bytes;
  const float scale = 1.0f / sqrtf(static_cast<float>(D));
  const int i0 = lane * 8;
  const bool act = i0 < D;
  float m[kMaxGroup], l[kMaxGroup], u[kMaxGroup];
#pragma unroll
  for (int h = 0; h < kMaxGroup; ++h) m[h] = -INFINITY, l[h] = 0.0f, u[h] = 0.0f;
  for (int j = j0 + warp; j < j1; j += kAttnWarps) {
    const unsigned char* row = kv_row(kv, cells[j]);
    float k8[8] = {};
    if (act) kv_elem8(row + k_off, i0, kv.fmt, D, k8);
#pragma unroll
    for (int h = 0; h < kMaxGroup; ++h) {
      if (h >= G) break;
      float d = 0.0f;
      if (act)
#pragma unroll
        for (int e = 0; e < 8; ++e) d = fmaf(qs[h * D + i0 + e], k8[e], d);
      d = warp_sum(d) * scale;
      const float mn = fmaxf(m[h], d);
      const float corr = expf(m[h] - mn), pr = expf(d - mn);
      l[h] = l[h] * corr + pr;
      u[h] = u[h] * corr + pr * d;
      m[h] = mn;
    }
  }
  if (lane == 0)
    for (int h = 0; h < G; ++h) s_m[warp][h] = m[h], s_l[warp][h] = l[h], s_u[warp][h] = u[h];
  __syncthreads();
  if (tid < G) {
    const int h = tid;
    float M = -INFINITY;
    for (int w = 0; w < kAttnWarps; ++w) M = fmaxf(M, s_m[w][h]);
    float L = 0.0f, U = 0.0f;
    if (M != -INFINITY)
      for (int w = 0; w < kAttnWarps; ++w)
        if (s_m[w][h] != -INFINITY) {
          const float f = expf(s_m[w][h] - M);
          L += s_l[w][h] * f;
          U += s_u[w][h] * f;
        }
    float* part = p.part + ((static_cast<i64>(t) * p.H + g * G + h) * n_split + blockIdx.x) * 3;
    part[0] = M;
    part[1] = L;
    part[2] = U;
  }
}

// Thread per (query, head): merges the splits' (m, l, u).
__global__ void qsa_entropy_combine_kernel(QsaAttn p, int n_split, std::uint16_t* out, i64 out_stride) {
  const i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= p.T * p.H) return;
  const i64 t = i / p.H;
  const int h = static_cast<int>(i % p.H);
  const float* part = p.part + i * n_split * 3;
  float M = -INFINITY;
  for (int x = 0; x < n_split; ++x) M = fmaxf(M, part[x * 3]);
  float L = 0.0f, U = 0.0f;
  if (M != -INFINITY)
    for (int x = 0; x < n_split; ++x)
      if (part[x * 3] != -INFINITY) {
        const float f = expf(part[x * 3] - M);
        L += part[x * 3 + 1] * f;
        U += part[x * 3 + 2] * f;
      }
  const float H = L > 0.0f ? fmaxf(0.0f, M + logf(L) - U / L) : 0.0f;
  out[t * out_stride + h] = __half_as_ushort(__float2half(H));
}

// Telemetry: selection shares by distance and host-memory rows, a block per
// query.
__global__ void __launch_bounds__(256) qsa_select_tap_kernel(QsaSelTap p) {
  const i64 t = blockIdx.x;
  const i64 pos = p.p0 + t;
  const int tid = static_cast<int>(threadIdx.x);
  const int n = p.n_sel[t];
  const int* cells = p.sel + t * p.max_sel;
  const int own = static_cast<int>(pos % p.P) + 1;  // the query's own block, last
  const int n_blocks = max(0, (n - own) / p.P);
  __shared__ unsigned s_bin[4];
  __shared__ unsigned s_host;
  if (tid < 4) s_bin[tid] = 0;
  if (tid == 0) s_host = 0;
  __syncthreads();
  if (p.share) {
    for (int b = tid; b < n_blocks; b += 256) atomicAdd(&s_bin[dist_bin(pos - cells[b * p.P])], 1u);
  }
  if (p.host_rows && p.host_lo) {
    unsigned c = 0;
    for (int j = tid; j < n; j += 256) {
      const auto* blk = static_cast<const unsigned char*>(p.kv.blocks[cells[j] >> p.kv.block_shift]);
      c += blk >= p.host_lo && blk < p.host_hi ? 1u : 0u;
    }
    if (c) atomicAdd(&s_host, c);
  }
  __syncthreads();
  if (tid == 0) {
    if (p.share) {
      const float inv = n_blocks > 0 ? 1.0f / static_cast<float>(n_blocks) : 0.0f;
      for (int i = 0; i < 4; ++i)
        p.share[t * p.share_stride + i] = __half_as_ushort(__float2half(static_cast<float>(s_bin[i]) * inv));
    }
    if (p.host_rows) p.host_rows[t * p.host_stride] = s_host;
  }
}

// ---------------------------------------------------------------------------
// MoE
// ---------------------------------------------------------------------------

constexpr int kRouterThreads = 256;
constexpr int kMaxRouterK = 32;

__global__ void __launch_bounds__(kRouterThreads)
    router_softmax_topk_kernel(const float* logits, int n_expert, int k, int* sel, float* wsel,
                               SoftmaxRouterTap tap) {
  const i64 t = blockIdx.x;
  const float* l = logits + t * n_expert;
  const int tid = static_cast<int>(threadIdx.x);
  extern __shared__ float prob[];  // [n_expert]
  __shared__ float s_val[kRouterThreads / kWarp];
  __shared__ int s_idx[kRouterThreads / kWarp];
  __shared__ float top_p[kMaxRouterK];
  __shared__ int top_i[kMaxRouterK];
  float mx = -INFINITY;
  for (int e = tid; e < n_expert; e += kRouterThreads) mx = fmaxf(mx, l[e]);
  mx = block_max(mx);
  float sum = 0.0f;
  for (int e = tid; e < n_expert; e += kRouterThreads) {
    const float v = expf(l[e] - mx);
    prob[e] = v;
    sum += v;
  }
  sum = block_sum(sum);
  const float inv = 1.0f / sum;
  for (int e = tid; e < n_expert; e += kRouterThreads) prob[e] *= inv;
  __syncthreads();
  const int lane = tid % kWarp, warp = tid / kWarp;
  // Telemetry: each warp's share of the entropy of the softmax over all
  // experts (each thread reads the probabilities it wrote), handed over
  // with the first pick's barrier.
  __shared__ float s_h[kRouterThreads / kWarp];
  float h_part = 0.0f;
  if (tap.entropy) {
    for (int e = tid; e < n_expert; e += kRouterThreads) {
      const float q = prob[e];
      if (q > 0.0f) h_part -= q * logf(q);
    }
    h_part = warp_sum(h_part);
  }
  for (int r = 0; r < k; ++r) {
    // Arg-max, lower index on ties; picked experts are marked -1.
    float best = -1.0f;
    int bi = n_expert;
    for (int e = tid; e < n_expert; e += kRouterThreads) {
      const float v = prob[e];
      if (v > best || (v == best && e < bi)) best = v, bi = e;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, best, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > best || (ov == best && oi < bi)) best = ov, bi = oi;
    }
    if (lane == 0) s_val[warp] = best, s_idx[warp] = bi;
    if (r == 0 && lane == 0) s_h[warp] = h_part;
    __syncthreads();
    if (tid == 0) {
      float b = s_val[0];
      int i = s_idx[0];
      for (int w = 1; w < kRouterThreads / kWarp; ++w)
        if (s_val[w] > b || (s_val[w] == b && s_idx[w] < i)) b = s_val[w], i = s_idx[w];
      top_p[r] = b;
      top_i[r] = i;
      prob[i] = -1.0f;
    }
    __syncthreads();
  }
  if (tid == 0) {
    float s = 0.0f;
    for (int r = 0; r < k; ++r) s += top_p[r];
    s = fmaxf(s, 6.103515625e-5f);
    for (int r = 0; r < k; ++r) {
      sel[t * k + r] = top_i[r];
      wsel[t * k + r] = top_p[r] / s;
    }
  } else if (tap.ids && warp == 1 && lane < k) {
    // Telemetry, beside thread 0: lane r writes pick r (the weight with
    // thread 0's arithmetic), the lanes count the cold picks.
    float s = 0.0f;
    for (int r = 0; r < k; ++r) s += top_p[r];
    s = fmaxf(s, 6.103515625e-5f);
    const int e = top_i[lane];
    tap.ids[t * tap.row_stride + lane] = static_cast<std::uint8_t>(e);
    tap.gate[t * tap.row_stride + lane] = __half_as_ushort(__float2half(top_p[lane] / s));
    const unsigned lanes = k >= kWarp ? 0xffffffffu : (1u << k) - 1u;
    const unsigned cold = __ballot_sync(lanes, tap.resident != nullptr && tap.resident[e] == 0);
    if (lane == 0) {
      if (tap.cold) tap.cold[t * tap.entropy_stride] = static_cast<std::uint8_t>(__popc(cold));
      if (tap.entropy) {
        float h = 0.0f;
        for (int w = 0; w < kRouterThreads / kWarp; ++w) h += s_h[w];
        tap.entropy[t * tap.entropy_stride] = __half_as_ushort(__float2half(h));
      }
    }
  }
}

__global__ void count_ids_kernel(const int* ids, i64 n, int* counts) {
  const i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) atomicAdd(&counts[ids[i]], 1);
}

__global__ void add_sigmoid_gated_kernel(float* out, const float* y, const float* g, i64 g_stride,
                                         i64 T, i64 n) {
  const i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= T * n) return;
  out[i] += y[i] * sigmoidf_(g[(i / n) * g_stride]);
}

// ---------------------------------------------------------------------------
// N-gram path
// ---------------------------------------------------------------------------

constexpr int kPleThreads = 256;
constexpr int kPleVals = 16;  // values per thread: n <= 4096

__global__ void __launch_bounds__(kPleThreads)
    ple_gate_kernel(const float* key, const float* res, const float* value, const float* norm_key,
                    const float* norm_query, const float* norm_conv, int hc, i64 n, float eps,
                    float* gated, float* conv_in) {
  const i64 row = blockIdx.x;  // t * hc + s
  const i64 t = row / hc;
  const int s = static_cast<int>(row % hc);
  const float* kx = key + row * n;
  const float* qx = res + row * n;
  const float* vx = value + t * n;
  const int tid = static_cast<int>(threadIdx.x);
  float kv[kPleVals], qv[kPleVals];
  float ksq = 0.0f, qsq = 0.0f;
#pragma unroll
  for (int u = 0; u < kPleVals; ++u) {
    const i64 i = tid + static_cast<i64>(u) * kPleThreads;
    kv[u] = i < n ? kx[i] : 0.0f;
    qv[u] = i < n ? qx[i] : 0.0f;
    ksq += kv[u] * kv[u];
    qsq += qv[u] * qv[u];
  }
  const float ks = rms_scale(ksq, n, eps), qs = rms_scale(qsq, n, eps);
  float dot = 0.0f;
#pragma unroll
  for (int u = 0; u < kPleVals; ++u) {
    const i64 i = tid + static_cast<i64>(u) * kPleThreads;
    if (i < n) dot += (kv[u] * ks * norm_key[s * n + i]) * (qv[u] * qs * norm_query[s * n + i]);
  }
  dot = block_sum(dot);
  const float sc = dot / sqrtf(static_cast<float>(n));
  const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
  const float sgn = sc > 0.0f ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
  const float g = sigmoidf_(sgn * mag);
  float gsq = 0.0f;
#pragma unroll
  for (int u = 0; u < kPleVals; ++u) {
    const i64 i = tid + static_cast<i64>(u) * kPleThreads;
    kv[u] = i < n ? vx[i] * g : 0.0f;  // reuse: the gated value
    gsq += kv[u] * kv[u];
  }
  const float cs = rms_scale(gsq, n, eps);
#pragma unroll
  for (int u = 0; u < kPleVals; ++u) {
    const i64 i = tid + static_cast<i64>(u) * kPleThreads;
    if (i < n) {
      gated[row * n + i] = kv[u];
      conv_in[row * n + i] = kv[u] * cs * norm_conv[s * n + i];
    }
  }
}

__global__ void ple_conv_kernel(const float* padded, const float* w, int K, int dil, i64 T, i64 W,
                                const float* gated, float* res) {
  const i64 c = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= W) return;
  for (i64 t = 0; t < T; ++t) {
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) sum += w[c * K + k] * padded[(t + static_cast<i64>(k) * dil) * W + c];
    res[t * W + c] += gated[t * W + c] + siluf_(sum);
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// Launchers
// ---------------------------------------------------------------------------

void hc_norm(const float* res, const float* gamma, i64 T, int hc, i64 n, float eps, float* xn,
             cudaStream_t s) {
  if (T <= 0) return;
  hc_norm_kernel<<<static_cast<unsigned>(T * hc), 256, 0, s>>>(res, gamma, hc, n, eps, xn);
  check_launch();
}

void hc_lowrank(float* lo, i64 T, i64 n_lo, int rank, int hc, float* inject, cudaStream_t s) {
  if (T <= 0) return;
  hc_lowrank_kernel<<<static_cast<unsigned>(T), 256, 0, s>>>(lo, n_lo, rank, hc, inject);
  check_launch();
}

void hc_mix_out(const float* xn, const float* gate, i64 T, int hc, i64 n, float* cur,
                cudaStream_t s) {
  if (T <= 0) return;
  hc_mix_out_kernel<<<blocks_for(T * n, 256), 256, 0, s>>>(xn, gate, T, hc, n, cur);
  check_launch();
}

void hc_combine(float* res, const float* out, const float* inject, i64 T, int hc, i64 n,
                cudaStream_t s) {
  if (T <= 0) return;
  hc_combine_kernel<<<blocks_for(T * hc * n, 256), 256, 0, s>>>(res, out, inject, T, hc, n);
  check_launch();
}

void hc_broadcast(const float* emb, i64 T, int hc, i64 n, float* res, cudaStream_t s) {
  if (T <= 0) return;
  hc_broadcast_kernel<<<blocks_for(T * hc * n, 256), 256, 0, s>>>(emb, T, hc, n, res);
  check_launch();
}

void gdn_conv(const float* x, i64 x_stride, i64 T, i64 C, const float* w, int K, float* state,
              float* out, cudaStream_t s, bool write_state) {
  if (K < 1 || K > kMaxConv) throw std::invalid_argument("gdn_conv: kernel size out of range");
  if (T <= 0) return;
  gdn_conv_kernel<<<blocks_for(C, 256), 256, 0, s>>>(x, x_stride, T, C, w, K, state, out, write_state);
  check_launch();
}

void l2_norm_heads(float* x, i64 stride, i64 T, int n_heads, int D, float eps, cudaStream_t s) {
  if (T <= 0) return;
  l2_norm_heads_kernel<<<static_cast<unsigned>(T * n_heads), 128, 0, s>>>(x, stride, n_heads, D,
                                                                           eps);
  check_launch();
}

void gdn_recurrence(const float* conv, i64 C, const float* ba, i64 T, int hk, int hv, int D,
                    const float* dt_bias, const float* a, float* state, float* o, cudaStream_t s,
                    bool write_state) {
  if (D != 128) throw std::invalid_argument("gdn_recurrence: only head size 128 is built");
  if (T <= 0) return;
  gdn_recurrence_kernel<128, kWarp><<<static_cast<unsigned>(hv * (128 / kWarp)), kWarp, 0, s>>>(
      conv, C, ba, T, hk, hv, dt_bias, a, state, o, write_state);
  check_launch();
}

void gdn_gate_norm(float* o, const float* z, i64 z_stride, i64 T, int hv, int D, const float* norm,
                   float eps, cudaStream_t s) {
  if (T <= 0) return;
  gdn_gate_norm_kernel<<<static_cast<unsigned>(T * hv), 128, 0, s>>>(o, z, z_stride, hv, D, norm,
                                                                     eps);
  check_launch();
}

void qsa_prep(const QsaPrep& p, cudaStream_t s) {
  if (p.D > kMaxHead || p.I > kMaxHead || p.rope.n_rot > p.I || p.rope.n_rot > p.D)
    throw std::invalid_argument("qsa_prep: head size out of range");
  if (p.T <= 0) return;
  const dim3 grid(static_cast<unsigned>(p.T), static_cast<unsigned>(p.H + p.Hkv + p.IH));
  qsa_prep_kernel<<<grid, kPrepThreads, 0, s>>>(p);
  check_launch();
}

std::size_t kv_head_bytes(KvFormat f, int D) { return kv_head_bytes_d(f, D); }
std::size_t idx_key_bytes(IdxFormat f, int I) { return idx_key_bytes_d(f, I); }

KvRows kv_rows(void* const* blocks, int block_shift, KvFormat fmt, int Hkv, int D) {
  KvRows r;
  r.blocks = blocks;
  r.block_shift = block_shift;
  r.fmt = fmt;
  r.Hkv = Hkv;
  r.D = D;
  r.head_bytes = kv_head_bytes(fmt, D);
  r.half = r.head_bytes * static_cast<std::size_t>(Hkv);
  return r;
}

void kv_store(const float* k, const float* v, i64 stride, i64 T, i64 p0, const KvRows& kv,
              cudaStream_t s) {
  if (kv.D > kMaxHead || kv.D % kNvfp4Block != 0) throw std::invalid_argument("kv_store: head size");
  if (T <= 0) return;
  const dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>(2 * kv.Hkv));
  kv_store_kernel<<<grid, static_cast<unsigned>(kv.D), 0, s>>>(k, v, stride, p0, kv);
  check_launch();
}

void kv_load(const KvRows& kv, i64 p0, i64 n, float* out, cudaStream_t s) {
  if (n <= 0) return;
  const dim3 grid(static_cast<unsigned>(n), static_cast<unsigned>(2 * kv.Hkv));
  kv_load_kernel<<<grid, 128, 0, s>>>(kv, p0, out);
  check_launch();
}

void idx_pool(const float* raw, i64 raw_p0, i64 b0, i64 b1, int P, int I, const float* k_norm,
              float eps, const RopeParams& rope, IdxFormat fmt, void* pool, cudaStream_t s) {
  if (I > kMaxHead || rope.n_rot > I) throw std::invalid_argument("idx_pool: key size out of range");
  if (b1 <= b0) return;
  if (b0 * P < raw_p0) throw std::invalid_argument("idx_pool: raw keys start after the block");
  idx_pool_kernel<<<static_cast<unsigned>(b1 - b0), 128 * ((I + 127) / 128), 0, s>>>(
      raw, raw_p0, b0, P, I, k_norm, eps, rope, fmt, static_cast<unsigned char*>(pool));
  check_launch();
}


void t3_post(const T3Mailbox& mb, const float* cur, const int* sel, const float* wsel, i64 T, i64 E, int KU,
             int layer, unsigned seq, cudaStream_t s) {
  t3_post_kernel<<<1, 256, 0, s>>>(mb, cur, sel, wsel, T * E, T * KU, layer, T, seq);
  check_launch();
}

void t3_wait_add(const T3Mailbox& mb, float* out, i64 n, unsigned seq, cudaStream_t s) {
  t3_wait_add_kernel<<<1, 1024, 0, s>>>(mb, out, n, seq);
  check_launch();
}

std::size_t idx_hist_bytes(i64 max_blocks) { return sel_scratch_words(max_blocks) * sizeof(unsigned); }

void idx_select(const IdxSelect& p, cudaStream_t s) {
  if (p.T <= 0) return;
  if (p.I > kMaxHead) throw std::invalid_argument("idx_select: key size");
  const i64 stride = std::max<i64>(1, (p.p0 + p.T) / p.P);  // blocks visible to the last query
  const i64 group = std::min<i64>(p.T, p.score_cap / stride);
  if (group < 1 && (p.p0 + p.T) / p.P > p.n_top)
    throw std::invalid_argument("idx_select: score scratch too small");
  const i64 g = std::max<i64>(group, 1);
  if (p.IH > kMaxIdxHeads) throw std::invalid_argument("idx_select: indexer heads");
  const unsigned score_blocks = static_cast<unsigned>((stride + kScoreThreads - 1) / kScoreThreads);
  // Tensor cores for FP8 keys (prefill chunks); FP16 keys keep the exact
  // dimension-order sums of the CPU reference.
  const bool use_tc = p.fmt == IdxFormat::FP8 && p.I % 16 == 0 && p.I <= kTcMaxI && kTcRows % p.IH == 0;
  // Decode-sized groups over FP8 keys: coalesced scores and a histogram the
  // selection reads (zeroed at allocation, cleared again by each selection).
  const bool hist_ok = p.hist && p.fmt == IdxFormat::FP8 && p.I == kScore8I && p.IH <= kScore8Heads;
  for (i64 t0 = 0; t0 < p.T; t0 += g) {
    const i64 n = std::min(g, p.T - t0);
    if ((p.p0 + t0 + n) / p.P > p.n_top) {
      if (hist_ok && n <= p.hist_queries) {
        idx_score8_kernel<<<dim3(static_cast<unsigned>((stride + kScore8Keys - 1) / kScore8Keys), static_cast<unsigned>(n)),
                            256, 0, s>>>(p, t0, stride);
      } else if (use_tc && n >= 16) {
        const unsigned qt = static_cast<unsigned>((n + kTcRows / p.IH - 1) / (kTcRows / p.IH));
        idx_score_tc_kernel<<<dim3(static_cast<unsigned>((stride + kTcKeys - 1) / kTcKeys), qt), 256, 0, s>>>(
            p, t0, n, stride);
      } else {
        idx_score_kernel<<<dim3(score_blocks, static_cast<unsigned>(n)), kScoreThreads, 0, s>>>(p, t0, stride);
      }
    }
    const bool scored8 = hist_ok && n <= p.hist_queries && (p.p0 + t0 + n) / p.P > p.n_top;
    if (scored8 && (p.p0 + t0) / p.P > p.n_top) {
      // Every query of the group past n_top: the many-CTA selection.
      const unsigned chunks = static_cast<unsigned>((stride + kSelChunk - 1) / kSelChunk);
      sel_bin_kernel<<<dim3(1, static_cast<unsigned>(n)), kSelThreads, 0, s>>>(p, t0, p.hist_max_blocks);
      sel_cand_kernel<<<dim3(chunks, static_cast<unsigned>(n)), 256, 0, s>>>(p, t0, stride, p.hist_max_blocks);
      sel_thr_kernel<<<dim3(1, static_cast<unsigned>(n)), kSelThreads, 0, s>>>(p, t0, stride, p.hist_max_blocks);
      sel_write_kernel<<<dim3(chunks, static_cast<unsigned>(n)), 256, 0, s>>>(p, t0, stride, p.hist_max_blocks);
    } else {
      idx_select_kernel<<<static_cast<unsigned>(n), kSelThreads, 0, s>>>(p, t0, stride, scored8);
    }
  }
  check_launch();
}

void qsa_attention(const QsaAttn& p, cudaStream_t s) {
  if (p.kv.D > kMaxHead || p.kv.D % 8 != 0 || p.H % p.kv.Hkv != 0 || p.H / p.kv.Hkv > kMaxGroup)
    throw std::invalid_argument("qsa_attention: bad heads");
  if (p.T <= 0) return;
  const i64 per_q = qsa_part_floats(p.max_sel, p.H, p.kv.D);
  const i64 group = std::min<i64>(p.T, p.part_cap / per_q);
  if (group < 1) throw std::invalid_argument("qsa_attention: part scratch too small");
  const int n_split = static_cast<int>((p.max_sel + kQsaSplitRows - 1) / kQsaSplitRows);
  // Prefill-sized groups of Qwen4's shape on tensor cores.
  const bool tc = p.T >= 16 && p.kv.D == kTcaD && p.H / p.kv.Hkv == kTcaG;
  if (tc) {
    static bool attr_set[3][64] = {};
    int dev = 0;
    DOLI_CUDA_CHECK(cudaGetDevice(&dev));
    const int fi = static_cast<int>(p.kv.fmt);
    if (dev < 64 && !attr_set[fi][dev]) {
      const void* fn = p.kv.fmt == KvFormat::F16  ? reinterpret_cast<const void*>(qsa_split_tc_kernel<KvFormat::F16>)
                       : p.kv.fmt == KvFormat::Q8 ? reinterpret_cast<const void*>(qsa_split_tc_kernel<KvFormat::Q8>)
                                                  : reinterpret_cast<const void*>(qsa_split_tc_kernel<KvFormat::NVFP4>);
      DOLI_CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           static_cast<int>(sizeof(TcaSmem))));
      attr_set[fi][dev] = true;
    }
  }
  for (i64 t0 = 0; t0 < p.T; t0 += group) {
    const i64 n = std::min(group, p.T - t0);
    const dim3 grid(static_cast<unsigned>(n_split), static_cast<unsigned>(p.kv.Hkv), static_cast<unsigned>(n));
    if (tc) {
      const std::size_t smem = sizeof(TcaSmem);
      if (p.kv.fmt == KvFormat::F16)
        qsa_split_tc_kernel<KvFormat::F16><<<grid, kTcaThreads, smem, s>>>(p, t0, n_split);
      else if (p.kv.fmt == KvFormat::Q8)
        qsa_split_tc_kernel<KvFormat::Q8><<<grid, kTcaThreads, smem, s>>>(p, t0, n_split);
      else
        qsa_split_tc_kernel<KvFormat::NVFP4><<<grid, kTcaThreads, smem, s>>>(p, t0, n_split);
    } else {
      qsa_split_kernel<<<grid, kAttnThreads, 0, s>>>(p, t0, n_split);
    }
    qsa_combine_kernel<<<static_cast<unsigned>(n * p.H), kAttnThreads, 0, s>>>(p, t0, n_split);
  }
  check_launch();
}

void qsa_entropy(const QsaAttn& p, std::uint16_t* out, i64 out_stride, cudaStream_t s) {
  if (p.kv.D > kMaxHead || p.kv.D % 8 != 0 || p.H % p.kv.Hkv != 0 || p.H / p.kv.Hkv > kMaxGroup)
    throw std::invalid_argument("qsa_entropy: bad heads");
  if (p.T <= 0) return;
  const int n_split = static_cast<int>((p.max_sel + kEntSplitRows - 1) / kEntSplitRows);
  if (p.T * p.H * n_split * 3 > p.part_cap) throw std::invalid_argument("qsa_entropy: part scratch too small");
  const dim3 grid(static_cast<unsigned>(n_split), static_cast<unsigned>(p.kv.Hkv), static_cast<unsigned>(p.T));
  qsa_entropy_kernel<<<grid, kAttnThreads, 0, s>>>(p, n_split);
  qsa_entropy_combine_kernel<<<static_cast<unsigned>((p.T * p.H + 127) / 128), 128, 0, s>>>(p, n_split, out,
                                                                                           out_stride);
  check_launch();
}

void qsa_select_tap(const QsaSelTap& p, cudaStream_t s) {
  if (p.T <= 0 || (!p.share && !p.host_rows)) return;
  qsa_select_tap_kernel<<<static_cast<unsigned>(p.T), 256, 0, s>>>(p);
  check_launch();
}

void count_ids(const int* ids, i64 n, int* counts, cudaStream_t s) {
  if (n <= 0) return;
  count_ids_kernel<<<blocks_for(n, 256), 256, 0, s>>>(ids, n, counts);
  check_launch();
}

void router_softmax_topk(const float* logits, i64 T, int n_expert, int k, int* sel, float* wsel,
                         cudaStream_t s, const SoftmaxRouterTap* tap) {
  if (k > kMaxRouterK || k > n_expert) throw std::invalid_argument("router_softmax_topk: bad k");
  if (T <= 0) return;
  router_softmax_topk_kernel<<<static_cast<unsigned>(T), kRouterThreads,
                               static_cast<std::size_t>(n_expert) * sizeof(float), s>>>(
      logits, n_expert, k, sel, wsel, tap ? *tap : SoftmaxRouterTap{});
  check_launch();
}

void add_sigmoid_gated(float* out, const float* y, const float* g, i64 g_stride, i64 T, i64 n,
                       cudaStream_t s) {
  if (T <= 0) return;
  add_sigmoid_gated_kernel<<<blocks_for(T * n, 256), 256, 0, s>>>(out, y, g, g_stride, T, n);
  check_launch();
}

void ple_gate(const float* key, const float* res, const float* value, const float* norm_key,
              const float* norm_query, const float* norm_conv, i64 T, int hc, i64 n, float eps,
              float* gated, float* conv_in, cudaStream_t s) {
  if (n > static_cast<i64>(kPleThreads) * kPleVals) throw std::invalid_argument("ple_gate: n too large");
  if (T <= 0) return;
  ple_gate_kernel<<<static_cast<unsigned>(T * hc), kPleThreads, 0, s>>>(
      key, res, value, norm_key, norm_query, norm_conv, hc, n, eps, gated, conv_in);
  check_launch();
}

void ple_conv(const float* padded, const float* w, int K, int dil, i64 T, i64 W,
              const float* gated, float* res, cudaStream_t s) {
  if (T <= 0) return;
  ple_conv_kernel<<<blocks_for(W, 256), 256, 0, s>>>(padded, w, K, dil, T, W, gated, res);
  check_launch();
}

void kv_stage(const KvStage& st, const KvRows& kv, int* sel, const int* n_sel, i64 T, i64 max_sel, int P,
              cudaStream_t s) {
  if (T <= 0) return;
  if ((static_cast<std::size_t>(P) * kv.row_bytes()) % 16 != 0) throw std::invalid_argument("kv_stage: group size");
  const int groups_per_q = static_cast<int>((max_sel + P - 1) / P);
  const dim3 cg(static_cast<unsigned>((groups_per_q + 255) / 256), static_cast<unsigned>(T));
  kv_stage_claim_kernel<<<cg, 256, 0, s>>>(st, kv, sel, n_sel, max_sel, P, groups_per_q);
  kv_stage_gather_kernel<<<512, 128, 0, s>>>(st, kv, P);
  const dim3 rg(static_cast<unsigned>((max_sel + 255) / 256), static_cast<unsigned>(T));
  kv_stage_rewrite_kernel<<<rg, 256, 0, s>>>(st, sel, n_sel, max_sel, P);
  kv_stage_reset_kernel<<<64, 256, 0, s>>>(st);
  zero_int_kernel<<<1, 1, 0, s>>>(st.count);
  DOLI_CUDA_CHECK(cudaGetLastError());
}


__global__ void expert_tables_t2_kernel(const void* const* gate, const void* const* up, const void* const* down,
                                        const void* const* cold, const int* counts, int n_expert, int min_tokens,
                                        const void** out) {
  const int e = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (e >= n_expert) return;
  const bool take = counts[e] >= min_tokens;
  const void* const* base[3] = {gate, up, down};
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const void* p = base[k][e];
    out[k * n_expert + e] = p ? p : take ? cold[k * n_expert + e] : nullptr;
  }
}

void expert_tables_t2(const void* const* gate, const void* const* up, const void* const* down,
                      const void* const* cold, const int* counts, int n_expert, int min_tokens, const void** out,
                      cudaStream_t s) {
  expert_tables_t2_kernel<<<(n_expert + 127) / 128, 128, 0, s>>>(gate, up, down, cold, counts, n_expert, min_tokens,
                                                                  out);
  DOLI_CUDA_CHECK(cudaGetLastError());
}

}  // namespace doli::cuda
