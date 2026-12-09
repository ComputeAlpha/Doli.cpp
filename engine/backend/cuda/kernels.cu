// Element-wise, normalisation, attention and MoE-routing kernels.

#include <algorithm>
#include <climits>
#include <cmath>
#include <stdexcept>

#include <mma.h>

#include "backend/cuda/cuda_check.h"
#include "backend/cuda/kernels.h"
#include "backend/cuda/quant.cuh"

namespace doli::cuda {

namespace {

constexpr int kWarp = 32;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

// Sum over the block (blockDim.x a multiple of 32, at most 1024). Every
// thread gets the result.
__device__ float block_sum(float v) {
  __shared__ float sh[32];
  const int lane = static_cast<int>(threadIdx.x) % kWarp;
  const int warp = static_cast<int>(threadIdx.x) / kWarp;
  const int n_warps = static_cast<int>(blockDim.x) / kWarp;
  __syncthreads();  // sh may still be read from a previous call
  v = warp_sum(v);
  if (lane == 0) sh[warp] = v;
  __syncthreads();
  v = lane < n_warps ? sh[lane] : 0.0f;
  return warp_sum(v);
}

__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

inline unsigned blocks_for(i64 n, int threads) {
  return static_cast<unsigned>((n + threads - 1) / threads);
}

void check_launch() { DOLI_CUDA_CHECK(cudaGetLastError()); }

// ---------------------------------------------------------------------------
// Norms and element-wise
// ---------------------------------------------------------------------------

__global__ void rms_norm_kernel(const float* x, i64 x_stride, const float* w, float* y,
                                i64 y_stride, int n, float eps) {
  const float* xr = x + static_cast<i64>(blockIdx.x) * x_stride;
  float* yr = y + static_cast<i64>(blockIdx.x) * y_stride;
  float ss = 0.0f;
  for (int i = static_cast<int>(threadIdx.x); i < n; i += static_cast<int>(blockDim.x))
    ss += xr[i] * xr[i];
  ss = block_sum(ss);
  const float scale = 1.0f / sqrtf(ss / static_cast<float>(n) + eps);
  for (int i = static_cast<int>(threadIdx.x); i < n; i += static_cast<int>(blockDim.x)) {
    const float v = xr[i] * scale;
    yr[i] = w ? v * w[i] : v;
  }
}

__global__ void sigmoid_gate_kernel(float* x, const float* g, i64 n) {
  const i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) x[i] *= sigmoidf(g[i]);
}

__global__ void add_kernel(const float* a, const float* b, float* out, i64 n) {
  const i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = a[i] + b[i];
}

// One block: max, log-sum-exp, then k rounds of arg-max excluding earlier picks.
__global__ void top_k_kernel(const float* x, i64 stride, int n, int k, int* ids, float* logprobs,
                             int out_stride) {
  x += static_cast<i64>(blockIdx.x) * stride;
  ids += static_cast<i64>(blockIdx.x) * out_stride;
  logprobs += static_cast<i64>(blockIdx.x) * out_stride;
  const int tid = static_cast<int>(threadIdx.x);
  const int nt = static_cast<int>(blockDim.x);
  __shared__ float red_v[32];
  __shared__ int red_i[32];
  __shared__ int picked[kMaxTopK];
  __shared__ float mx_s, lse_s;
  const int lane = tid % kWarp, warp = tid / kWarp, n_warps = nt / kWarp;

  float mx = -INFINITY;
  for (int i = tid; i < n; i += nt) mx = fmaxf(mx, x[i]);
  mx = warp_max(mx);
  if (lane == 0) red_v[warp] = mx;
  __syncthreads();
  if (tid == 0) {
    float m = red_v[0];
    for (int w = 1; w < n_warps; ++w) m = fmaxf(m, red_v[w]);
    mx_s = m;
  }
  __syncthreads();
  float sum = 0.0f;
  for (int i = tid; i < n; i += nt) sum += expf(x[i] - mx_s);
  sum = block_sum(sum);
  if (tid == 0) lse_s = mx_s + logf(sum);

  for (int r = 0; r < k; ++r) {
    float bv = -INFINITY;
    int bi = INT_MAX;
    for (int i = tid; i < n; i += nt) {
      bool taken = false;
      for (int q = 0; q < r; ++q) taken |= picked[q] == i;
      if (!taken && (x[i] > bv || (x[i] == bv && i < bi))) {
        bv = x[i];
        bi = i;
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    __syncthreads();
    if (lane == 0) {
      red_v[warp] = bv;
      red_i[warp] = bi;
    }
    __syncthreads();
    if (tid == 0) {
      bv = red_v[0];
      bi = red_i[0];
      for (int w = 1; w < n_warps; ++w) {
        if (red_v[w] > bv || (red_v[w] == bv && red_i[w] < bi)) {
          bv = red_v[w];
          bi = red_i[w];
        }
      }
      picked[r] = bi;
      ids[r] = bi;
      logprobs[r] = x[bi] - lse_s;
    }
    __syncthreads();
  }
}

__global__ void softcap_kernel(float* x, i64 n, float cap) {
  const i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) x[i] = cap * tanhf(x[i] / cap);
}

// ---------------------------------------------------------------------------
// Depth mixing and the loop controller
// ---------------------------------------------------------------------------

// One block per (token, query): all state scores in one pass (each thread
// holds a float4 slice of every state), one reduction, softmax, then the
// weighted sum from the same registers when a single pass covers E.
__global__ void depth_mix_kernel(MixStates st, int E, const float* query, int n_q, float* out) {
  const int t = static_cast<int>(blockIdx.x) / n_q;
  const int q = static_cast<int>(blockIdx.x) % n_q;
  const int tid = static_cast<int>(threadIdx.x), nt = static_cast<int>(blockDim.x);
  const int lane = tid % kWarp, warp = tid / kWarp, n_warps = nt / kWarp;
  const int E4 = E / 4;
  const float4* qv = reinterpret_cast<const float4*>(query + static_cast<i64>(q) * E);
  const i64 off = static_cast<i64>(t) * E;
  __shared__ float part[kMaxMixStates][32];
  __shared__ float p[kMaxMixStates];
  float d[kMaxMixStates];
#pragma unroll
  for (int s = 0; s < kMaxMixStates; ++s) d[s] = 0.0f;
  for (int i = tid; i < E4; i += nt) {
    const float4 a = qv[i];
#pragma unroll
    for (int s = 0; s < kMaxMixStates; ++s) {
      if (s < st.n) {
        const float4 b = reinterpret_cast<const float4*>(st.p[s] + off)[i];
        d[s] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
      }
    }
  }
#pragma unroll
  for (int s = 0; s < kMaxMixStates; ++s) {
    if (s < st.n) {
      const float v = warp_sum(d[s]);
      if (lane == 0) part[s][warp] = v;
    }
  }
  __syncthreads();
  if (warp == 0) {
    const float inv = 1.0f / sqrtf(static_cast<float>(E));
    float mx = -INFINITY;
    float sc[kMaxMixStates];
#pragma unroll
    for (int s = 0; s < kMaxMixStates; ++s) {
      sc[s] = -INFINITY;
      if (s < st.n) {
        sc[s] = warp_sum(lane < n_warps ? part[s][lane] : 0.0f) * inv;
        mx = fmaxf(mx, sc[s]);
      }
    }
    float sum = 0.0f;
#pragma unroll
    for (int s = 0; s < kMaxMixStates; ++s) {
      if (s < st.n) {
        sc[s] = expf(sc[s] - mx);
        sum += sc[s];
      }
    }
    if (lane == 0) {
#pragma unroll
      for (int s = 0; s < kMaxMixStates; ++s)
        if (s < st.n) p[s] = sc[s] / sum;
    }
  }
  __syncthreads();
  float4* o = reinterpret_cast<float4*>(out + (static_cast<i64>(t) * n_q + q) * E);
  for (int i = tid; i < E4; i += nt) {
    float4 acc = make_float4(0, 0, 0, 0);
#pragma unroll
    for (int s = 0; s < kMaxMixStates; ++s) {
      if (s < st.n) {
        const float4 b = reinterpret_cast<const float4*>(st.p[s] + off)[i];
        acc.x += p[s] * b.x;
        acc.y += p[s] * b.y;
        acc.z += p[s] * b.z;
        acc.w += p[s] * b.w;
      }
    }
    o[i] = acc;
  }
}

__global__ void control_update_kernel(float* cur, i64 cs, const float* msg, i64 ms,
                                      const float* gain, const float* forget, int E, i64 n) {
  const i64 idx = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  const i64 t = idx / E, i = idx % E;
  float& x = cur[t * cs + i];
  const float f = tanhf(forget[idx]);
  const float g = tanhf(gain[idx]);
  x = (x - f * x) + g * msg[t * ms + i];
}

// Fused loop control for a few tokens (decode, verification), F32 weights.
// Down: block (r, t) computes d[t][r] = Wd[r] . [x / rms(x), m / rms(m)] in
// one pass (sums of squares and both half-dots together).
__global__ void control_down_kernel(const float* cur, i64 cs, const float* msg, i64 ms,
                                    const float* wd, std::size_t wd_stride, int E, float eps,
                                    float* dctl, int rank) {
  const int r = static_cast<int>(blockIdx.x), t = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x), nt = static_cast<int>(blockDim.x);
  const int lane = tid % kWarp, warp = tid / kWarp, n_warps = nt / kWarp;
  const float4* x = reinterpret_cast<const float4*>(cur + t * cs);
  const float4* m = reinterpret_cast<const float4*>(msg + t * ms);
  const float4* w = reinterpret_cast<const float4*>(
      reinterpret_cast<const char*>(wd) + static_cast<std::size_t>(r) * wd_stride);
  float sx = 0, sm = 0, dx = 0, dm = 0;
  for (int i = tid; i < E / 4; i += nt) {
    const float4 a = x[i], b = m[i], wa = w[i], wb = w[E / 4 + i];
    sx += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
    sm += b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
    dx += a.x * wa.x + a.y * wa.y + a.z * wa.z + a.w * wa.w;
    dm += b.x * wb.x + b.y * wb.y + b.z * wb.z + b.w * wb.w;
  }
  __shared__ float red[4][32];
  sx = warp_sum(sx), sm = warp_sum(sm), dx = warp_sum(dx), dm = warp_sum(dm);
  if (lane == 0) red[0][warp] = sx, red[1][warp] = sm, red[2][warp] = dx, red[3][warp] = dm;
  __syncthreads();
  if (warp == 0) {
    float v[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) v[k] = warp_sum(lane < n_warps ? red[k][lane] : 0.0f);
    if (lane == 0) {
      const float n = static_cast<float>(E);
      dctl[t * rank + r] = v[2] / sqrtf(v[0] / n + eps) + v[3] / sqrtf(v[1] / n + eps);
    }
  }
}

// Up and update: warp per channel i; lanes hold rank/32 weights of the gain
// and forget rows, reused for every token.
constexpr int kCtlMaxRank = 128;
__global__ void control_up_kernel(float* cur, i64 cs, const float* msg, i64 ms, const float* wg,
                                  std::size_t wg_stride, const float* wf, std::size_t wf_stride,
                                  const float* dctl, int rank, int E, int T) {
  const int lane = static_cast<int>(threadIdx.x) % kWarp;
  const int i = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) / kWarp) +
                static_cast<int>(threadIdx.x) / kWarp;
  if (i >= E) return;
  const float* g = reinterpret_cast<const float*>(reinterpret_cast<const char*>(wg) +
                                                  static_cast<std::size_t>(i) * wg_stride);
  const float* f = reinterpret_cast<const float*>(reinterpret_cast<const char*>(wf) +
                                                  static_cast<std::size_t>(i) * wf_stride);
  float gw[kCtlMaxRank / kWarp], fw[kCtlMaxRank / kWarp];
#pragma unroll
  for (int k = 0; k < kCtlMaxRank / kWarp; ++k) {
    const int r = lane + k * kWarp;
    gw[k] = r < rank ? g[r] : 0.0f;
    fw[k] = r < rank ? f[r] : 0.0f;
  }
  for (int t = 0; t < T; ++t) {
    float a = 0, b = 0;
#pragma unroll
    for (int k = 0; k < kCtlMaxRank / kWarp; ++k) {
      const int r = lane + k * kWarp;
      const float d = r < rank ? dctl[t * rank + r] : 0.0f;
      a = fmaf(gw[k], d, a);
      b = fmaf(fw[k], d, b);
    }
    a = warp_sum(a);
    b = warp_sum(b);
    if (lane == 0) {
      float& x = cur[t * cs + i];
      x = (x - tanhf(b) * x) + tanhf(a) * msg[t * ms + i];
    }
  }
}

// ---------------------------------------------------------------------------
// Short convolution
// ---------------------------------------------------------------------------

constexpr int kMaxConv = 8;

__global__ void short_conv_kernel(float* x, int C, int T, const float* w, int K, const float* dyn,
                                  int n_heads, float* state, float* hist, int hist_len) {
  const int ch = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (ch >= C) return;
  const int H = K - 1;
  float win[kMaxConv];  // win[0..H) history (oldest first), win[H] current
  for (int h = 0; h < H; ++h) win[h] = state[ch * H + h];
  float* hrow = hist ? hist + static_cast<i64>(ch) * hist_len : nullptr;
  if (hrow) {
    for (int h = 0; h < H; ++h) hrow[h] = win[h];
    for (int t = 0; t < T; ++t) hrow[H + t] = x[static_cast<i64>(t) * C + ch];
  }
  float wk[kMaxConv];
  for (int k = 0; k < K; ++k) wk[k] = w[ch * K + k];
  const float scale = 1.0f / sqrtf(static_cast<float>((dyn ? 2 : 1) * K + 1));
  const int per_head = dyn ? C / n_heads : 1;
  for (int t = 0; t < T; ++t) {
    const float xt = x[static_cast<i64>(t) * C + ch];
    win[H] = xt;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) acc += win[k] * wk[k];
    if (dyn) {
      const float* tap = dyn + (static_cast<i64>(t) * n_heads + ch / per_head) * K;
      for (int lag = 0; lag < K; ++lag) acc += win[H - lag] * tap[lag];
    }
    x[static_cast<i64>(t) * C + ch] = (xt + acc) * scale;
    for (int h = 0; h < H; ++h) win[h] = win[h + 1];
  }
  for (int h = 0; h < H; ++h) state[ch * H + h] = win[h];
}

// Chunk version (T > kConvSerialRows): block = kConvChans channels x
// kConvThreads / kConvChans time rows; the block walks the chunk in tiles of
// kConvTile rows held in shared memory with H rows of history in front. Only
// this block touches its channels, so the in-place update is safe. Per
// (row, channel) the arithmetic is the serial kernel's, in the same order.
constexpr int kConvChans = 32, kConvThreads = 256, kConvTile = 64, kConvSerialRows = 8;

__global__ void __launch_bounds__(kConvThreads)
    short_conv_tiled_kernel(float* x, int C, int T, const float* w, int K, const float* dyn,
                            int n_heads, float* state, float* hist, int hist_len) {
  __shared__ float xs[kConvTile + kMaxConv][kConvChans];
  const int cl = static_cast<int>(threadIdx.x) % kConvChans;
  const int tr = static_cast<int>(threadIdx.x) / kConvChans;
  constexpr int kRowsPerPass = kConvThreads / kConvChans;
  const int ch = static_cast<int>(blockIdx.x) * kConvChans + cl;
  const bool ok = ch < C;
  const int H = K - 1;
  float wk[kMaxConv];
  for (int k = 0; k < K; ++k) wk[k] = ok ? w[ch * K + k] : 0.0f;
  const float scale = 1.0f / sqrtf(static_cast<float>((dyn ? 2 : 1) * K + 1));
  const int per_head = dyn ? C / n_heads : 1;
  float* hrow = (hist && ok) ? hist + static_cast<i64>(ch) * hist_len : nullptr;
  if (tr == 0) {
    for (int h = 0; h < H; ++h) {
      const float v = ok ? state[ch * H + h] : 0.0f;
      xs[h][cl] = v;
      if (hrow) hrow[h] = v;
    }
  }
  for (int t0 = 0; t0 < T; t0 += kConvTile) {
    const int n = min(kConvTile, T - t0);
    for (int i = tr; i < n; i += kRowsPerPass) {
      const float v = ok ? x[static_cast<i64>(t0 + i) * C + ch] : 0.0f;
      xs[H + i][cl] = v;
      if (hrow) hrow[H + t0 + i] = v;
    }
    __syncthreads();
    for (int i = tr; i < n && ok; i += kRowsPerPass) {
      const int t = t0 + i;
      // win[k] = xs[i + k]: history oldest first, current last.
      float acc = 0.0f;
      for (int k = 0; k < K; ++k) acc += xs[i + k][cl] * wk[k];
      if (dyn) {
        const float* tap = dyn + (static_cast<i64>(t) * n_heads + ch / per_head) * K;
        for (int lag = 0; lag < K; ++lag) acc += xs[i + H - lag][cl] * tap[lag];
      }
      x[static_cast<i64>(t) * C + ch] = (xs[i + H][cl] + acc) * scale;
    }
    __syncthreads();
    // The last H inputs become the next tile's history.
    if (tr == 0) {
      for (int h = 0; h < H; ++h) xs[h][cl] = xs[n + h][cl];
    }
    __syncthreads();
  }
  if (tr == 0 && ok) {
    for (int h = 0; h < H; ++h) state[ch * H + h] = xs[h][cl];
  }
}

__global__ void conv_rollback_kernel(float* state, const float* hist, i64 n, int H, int hist_len,
                                     int keep) {
  const i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n * H) return;
  const i64 ch = i / H;
  const int h = static_cast<int>(i % H);
  state[i] = hist[ch * hist_len + keep + h];
}

// ---------------------------------------------------------------------------
// Attention preparation (clips, norms, position scale)
// ---------------------------------------------------------------------------

__global__ void attn_prep_kernel(PrepParams p) {
  const int t = static_cast<int>(blockIdx.x);
  int u = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(threadIdx.x);
  const i64 p0 = p.p0_dev ? *p.p0_dev : p.p0;
  const float pos1 = static_cast<float>(p0 + t) + 1.0f;
  const float tau =
      p.global ? p.log_scale_alpha * logf(fmaxf(1.0f, pos1 / p.log_scale_floor)) + 1.0f : 1.0f;

  float* x;
  int n;
  float scale = 1.0f, thresh = 0.0f, post = 1.0f;
  bool rms = false;
  if (u < p.H) {
    x = p.q + (static_cast<i64>(t) * p.H + u) * p.D;
    n = p.D;
    if (d < n) scale = p.q_clip[u * p.D + d];
    thresh = p.qk_clip;
    post = tau;
  } else if ((u -= p.H) < p.Hkv) {
    x = p.k + (static_cast<i64>(t) * p.Hkv + u) * p.D;
    n = p.D;
    thresh = p.qk_clip;
  } else if ((u -= p.Hkv) < p.Hkv) {
    x = p.v + (static_cast<i64>(t) * p.Hkv + u) * p.D;
    n = p.D;
    rms = true;
  } else {
    u -= p.Hkv;
    x = p.r + (static_cast<i64>(t) * p.H + u) * p.n_rel;
    n = p.n_rel;
    if (d < n) scale = p.rel_clip[u * p.n_rel + d];
    thresh = p.rel_clip_t;
    post = tau;
  }
  const float v = d < n ? x[d] * scale : 0.0f;
  const float ss = block_sum(v * v);
  if (d >= n) return;
  float f;
  if (rms) {
    f = 1.0f / sqrtf(ss / static_cast<float>(n) + p.rms_eps);
  } else {
    const float norm = sqrtf(ss);
    f = thresh / fmaxf(norm, thresh);
  }
  x[d] = v * f * post;
}

// ---------------------------------------------------------------------------
// KV storage
// ---------------------------------------------------------------------------

__device__ __forceinline__ char* kv_row(void* const* blocks, i64 row, int block_rows,
                                        std::size_t row_bytes) {
  return static_cast<char*>(blocks[row / block_rows]) +
         static_cast<std::size_t>(row % block_rows) * row_bytes;
}

__global__ void kv_store_f16_kernel(const float* k, const float* v, int T, int n, KvBlocks c,
                                    i64 p0, const i64* p0_dev) {
  if (p0_dev) p0 = *p0_dev;
  const i64 idx = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<i64>(T) * n) return;
  const i64 t = idx / n, i = idx % n;
  const i64 row = (p0 + t) % c.cap;
  const std::size_t rb = static_cast<std::size_t>(n) * 2;
  reinterpret_cast<__half*>(kv_row(c.k, row, c.block_rows, rb))[i] = __float2half_rn(k[idx]);
  reinterpret_cast<__half*>(kv_row(c.v, row, c.block_rows, rb))[i] = __float2half_rn(v[idx]);
}

// One warp per 32-value block, quantized as ggml's quantize_row_q8_0_ref, but
// stored in Doli's 8-bit KV row layout: the n int8 values first, then the
// n/32 FP16 scales (same size as Q8_0 blocks; 16-byte aligned value loads).
__global__ void kv_store_q8_kernel(const float* k, const float* v, int T, int n, KvBlocks c, i64 p0,
                                   const i64* p0_dev) {
  if (p0_dev) p0 = *p0_dev;
  const int lane = static_cast<int>(threadIdx.x) % kWarp;
  const i64 gw = (static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x) / kWarp;
  const int nb = n / 32;
  if (gw >= static_cast<i64>(T) * nb * 2) return;
  const bool is_v = gw >= static_cast<i64>(T) * nb;
  const i64 w = is_v ? gw - static_cast<i64>(T) * nb : gw;
  const i64 t = w / nb, b = w % nb;
  const float x = (is_v ? v : k)[t * n + b * 32 + lane];
  const float amax = warp_max(fabsf(x));
  const float dq = amax / 127.0f;
  const float id = dq != 0.0f ? 1.0f / dq : 0.0f;
  const i64 row = (p0 + t) % c.cap;
  char* rp = kv_row(is_v ? c.v : c.k, row, c.block_rows, static_cast<std::size_t>(nb) * 34);
  reinterpret_cast<std::int8_t*>(rp)[b * 32 + lane] = static_cast<std::int8_t>(roundf(x * id));
  if (lane == 0) reinterpret_cast<__half*>(rp + n)[b] = __float2half_rn(dq);
}

// ---------------------------------------------------------------------------
// Attention: split over keys, online softmax per warp, combined with the sink.
// ---------------------------------------------------------------------------

constexpr int kAttnD = 128;
constexpr int kAttnWarps = 4;
constexpr int kKeysPerSplit = 256;  // two 32-key batches per warp
constexpr int kMaxExtent = 1024;
constexpr int kMaxRel = 32;
constexpr i64 kMaxAttnBlocks = 65536;

// Four values of a cached row (row length n values) starting at col.
template <KvType KT>
__device__ __forceinline__ float4 load_kv4(const char* row, int col, int n);

template <>
__device__ __forceinline__ float4 load_kv4<KvType::F16>(const char* row, int col, int) {
  const __half2* p = reinterpret_cast<const __half2*>(reinterpret_cast<const __half*>(row) + col);
  const float2 a = __half22float2(p[0]), b = __half22float2(p[1]);
  return make_float4(a.x, a.y, b.x, b.y);
}

// 8-bit rows: n int8 values, then n/32 FP16 scales.
template <>
__device__ __forceinline__ float4 load_kv4<KvType::Q8_0>(const char* row, int col, int n) {
  const float d = __half2float(reinterpret_cast<const __half*>(row + n)[col / 32]);
  const char4 q = *reinterpret_cast<const char4*>(row + col);
  return make_float4(d * q.x, d * q.y, d * q.z, d * q.w);
}

// 16 consecutive values of one cached row, starting at `col` (a multiple of 16).
template <KvType KT>
__device__ __forceinline__ void load_kv16(const char* row, int col, int n, float (&v)[16]);

template <>
__device__ __forceinline__ void load_kv16<KvType::F16>(const char* row, int col, int,
                                                       float (&v)[16]) {
  const uint4* p = reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(row) + col);
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const uint4 u = p[i];
    const std::uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&w[k]));
      v[i * 8 + 2 * k] = f.x;
      v[i * 8 + 2 * k + 1] = f.y;
    }
  }
}

template <>
__device__ __forceinline__ void load_kv16<KvType::Q8_0>(const char* row, int col, int n,
                                                        float (&v)[16]) {
  const float d = __half2float(reinterpret_cast<const __half*>(row + n)[col / 32]);
  const uint4 u = *reinterpret_cast<const uint4*>(row + col);
  const std::uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int b = 0; b < 4; ++b)
      v[i * 4 + b] = d * static_cast<float>(static_cast<std::int8_t>((w[i] >> (8 * b)) & 0xFF));
  }
}

// Attention for the G query heads sharing one KV head, over one split of the
// keys. Block: 4 warps. Within a warp, 8 lanes work on one key (16
// dimensions each) and 4 keys are in flight; a warp takes 32 keys per batch
// (8 passes), folds them into its running softmax per head and accumulates
// their V rows, each lane owning 4 output dimensions per head. Every K and V
// row is read once for all G heads.
template <KvType KT, int G, bool kEntropy>
__global__ void __launch_bounds__(kAttnWarps* kWarp)
    attention_kernel(AttnParams p, int n_split, int split_len) {
  const int kvh = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(blockIdx.y);
  const int sp = static_cast<int>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid % kWarp, warp = tid / kWarp;
  const int sub = lane % 8, kg = lane / 8;  // 16-dim slice, key within a pass
  const int n_kv = p.Hkv * p.D;
  const int h0 = kvh * G;

  const i64 base_pos = p.p0_dev ? *p.p0_dev : p.p0;
  const i64 pos = base_pos + (p.block ? 0 : t);  // position of the window and bias
  const i64 key_end = p.block ? base_pos + p.T : pos + 1;
  const i64 j0 = p.swa ? max(static_cast<i64>(0), pos - p.n_swa + 1) : 0;
  const i64 ja = j0 + static_cast<i64>(sp) * split_len;
  const i64 jb = min(ja + split_len, key_end);
  const i64 pacc_base = static_cast<i64>(p.T) * p.H * n_split * 2;

  if (ja >= jb) return;  // past the current position: the combine step skips it

  __shared__ __align__(16) float q_s[G][kAttnD];
  __shared__ float r_s[G][kMaxRel];
  __shared__ float sink_s[G];
  __shared__ float bias_s[G][kMaxExtent];
#pragma unroll
  for (int g = 0; g < G; ++g) {
    q_s[g][tid] = p.q[(static_cast<i64>(t) * p.H + h0 + g) * p.D + tid];
    if (p.r && tid < p.n_rel)
      r_s[g][tid] = p.r[(static_cast<i64>(t) * p.H + h0 + g) * p.n_rel + tid];
    if (tid == 0) sink_s[g] = p.sinks ? p.sinks[static_cast<i64>(t) * p.H + h0 + g] : 0.0f;
  }
  __syncthreads();
  // Bias for the distances of this split that are inside the table.
  const bool has_bias = p.rel_bias != nullptr;
  const i64 dlo = pos - (jb - 1);
  const i64 dhi = has_bias ? min(pos - ja, p.extent - 1) : -1;
  const int nb = has_bias ? static_cast<int>(max(static_cast<i64>(0), dhi - dlo + 1)) : 0;
  for (int i = tid; i < nb; i += kAttnWarps * kWarp) {
    const float* row = p.rel_bias + (dlo + i) * p.n_rel;
#pragma unroll
    for (int g = 0; g < G; ++g) {
      float b = 0.0f;
      for (int c = 0; c < p.n_rel; ++c) b += row[c] * r_s[g][c];
      bias_s[g][i] = b - sink_s[g];
    }
  }
  __syncthreads();

  const float kq_scale = rsqrtf(static_cast<float>(p.D));
  const int col0 = kvh * p.D;
  const std::size_t row_bytes = KT == KvType::F16 ? static_cast<std::size_t>(n_kv) * 2
                                                  : static_cast<std::size_t>(n_kv / 32) * 34;
  // Positions stay far below 2^31; 32-bit index math avoids 64-bit division.
  const int cap = static_cast<int>(p.kv.cap), br = p.kv.block_rows;
  const int ipos = static_cast<int>(pos), ia = static_cast<int>(ja), ib = static_cast<int>(jb);
  // Without a bias table no distance is inside it; drafter blocks also see
  // keys after `pos` (negative distances), which the unsigned compare excludes.
  const unsigned ext = has_bias ? static_cast<unsigned>(p.extent) : 0u;
  const int idlo = static_cast<int>(dlo);
  auto row_of = [&](void* const* blocks, int j) {
    const int r = j % cap;
    const int b = r / br;
    return static_cast<const char*>(blocks[b]) + static_cast<std::size_t>(r - b * br) * row_bytes;
  };

  // This lane's 16-dimension slice of q for each head.
  float qv[G][16];
#pragma unroll
  for (int g = 0; g < G; ++g) {
#pragma unroll
    for (int i = 0; i < 16; ++i) qv[g][i] = q_s[g][sub * 16 + i];
  }

  float m[G], l[G], sl[G];  // sl: sum of e * score (attention entropy, Tier B)
  float4 acc[G];
#pragma unroll
  for (int g = 0; g < G; ++g) {
    m[g] = -INFINITY;
    l[g] = 0.0f;
    sl[g] = 0.0f;
    acc[g] = make_float4(0, 0, 0, 0);
  }
  constexpr int kPasses = kWarp / 4;  // 8 passes of 4 keys
  for (int base = ia + warp * kWarp; base < ib; base += kAttnWarps * kWarp) {
    float sc[G][kPasses];
    const char* vrow[kPasses];
#pragma unroll
    for (int ps = 0; ps < kPasses; ++ps) {
      const int j = base + ps * 4 + kg;
      const bool valid = j < ib;
      float part[G];
#pragma unroll
      for (int g = 0; g < G; ++g) part[g] = 0.0f;
      vrow[ps] = nullptr;
      if (valid) {
        float kv[16];
        load_kv16<KT>(row_of(p.kv.k, j), col0 + sub * 16, n_kv, kv);
#pragma unroll
        for (int g = 0; g < G; ++g) {
#pragma unroll
          for (int i = 0; i < 16; ++i) part[g] = fmaf(qv[g][i], kv[i], part[g]);
        }
        vrow[ps] = row_of(p.kv.v, j);
      }
#pragma unroll
      for (int g = 0; g < G; ++g) {
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) part[g] += __shfl_xor_sync(0xffffffffu, part[g], o);
        float sv = -INFINITY;
        if (valid) {
          const int dist = ipos - j;
          sv = part[g] * kq_scale +
               (static_cast<unsigned>(dist) < ext ? bias_s[g][dist - idlo] : -sink_s[g]);
        }
        sc[g][ps] = sv;
      }
    }
    // Online softmax per head over this batch (each key's score sits in the 8
    // lanes of its group; count it once via the sub == 0 lane).
    float e[G][kPasses];
#pragma unroll
    for (int g = 0; g < G; ++g) {
      float bm = -INFINITY;
#pragma unroll
      for (int ps = 0; ps < kPasses; ++ps) bm = fmaxf(bm, sc[g][ps]);
      const float m_new = fmaxf(m[g], warp_max(bm));
      const float c = expf(m[g] - m_new);
      float local = 0.0f, local_s = 0.0f;
#pragma unroll
      for (int ps = 0; ps < kPasses; ++ps) {
        e[g][ps] = sc[g][ps] == -INFINITY ? 0.0f : expf(sc[g][ps] - m_new);
        local += e[g][ps];
        if constexpr (kEntropy) {
          if (e[g][ps] > 0.0f) local_s += e[g][ps] * sc[g][ps];
        }
      }
      l[g] = l[g] * c + warp_sum(sub == 0 ? local : 0.0f);
      if constexpr (kEntropy) sl[g] = sl[g] * c + warp_sum(sub == 0 ? local_s : 0.0f);
      acc[g].x *= c;
      acc[g].y *= c;
      acc[g].z *= c;
      acc[g].w *= c;
      m[g] = m_new;
    }
    // V rows: key (pass ps, group k) lives in lane k*8.
#pragma unroll
    for (int ps = 0; ps < kPasses; ++ps) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const auto vp = reinterpret_cast<const char*>(
            __shfl_sync(0xffffffffu, reinterpret_cast<unsigned long long>(vrow[ps]), k * 8));
        if (!vp) continue;  // uniform across the warp
        const float4 v4 = load_kv4<KT>(vp, col0 + lane * 4, n_kv);
#pragma unroll
        for (int g = 0; g < G; ++g) {
          const float ek = __shfl_sync(0xffffffffu, e[g][ps], k * 8);
          acc[g].x = fmaf(ek, v4.x, acc[g].x);
          acc[g].y = fmaf(ek, v4.y, acc[g].y);
          acc[g].z = fmaf(ek, v4.z, acc[g].z);
          acc[g].w = fmaf(ek, v4.w, acc[g].w);
        }
      }
    }
  }

  // Combine the warps, per head.
  __shared__ float wm[kAttnWarps][G], wl[kAttnWarps][G], ws[kAttnWarps][G];
  __shared__ __align__(16) float wacc[kAttnWarps][G][kAttnD];
#pragma unroll
  for (int g = 0; g < G; ++g) {
    if (lane == 0) {
      wm[warp][g] = m[g];
      wl[warp][g] = l[g];
      if constexpr (kEntropy) ws[warp][g] = sl[g];
    }
    *reinterpret_cast<float4*>(&wacc[warp][g][lane * 4]) = acc[g];
  }
  __syncthreads();
#pragma unroll
  for (int g = 0; g < G; ++g) {
    float M = -INFINITY;
    for (int w = 0; w < kAttnWarps; ++w) M = fmaxf(M, wm[w][g]);
    float L = 0.0f, A = 0.0f, Sx = 0.0f;
    for (int w = 0; w < kAttnWarps; ++w) {
      if (wm[w][g] == -INFINITY) continue;
      const float f = expf(wm[w][g] - M);
      L += wl[w][g] * f;
      A += wacc[w][g][tid] * f;
      if constexpr (kEntropy) Sx += ws[w][g] * f;
    }
    const i64 slot = (static_cast<i64>(t) * p.H + h0 + g) * n_split + sp;
    if (tid == 0) {
      p.partial[slot * 2] = M;
      p.partial[slot * 2 + 1] = L;
      if constexpr (kEntropy)
        p.partial[pacc_base + static_cast<i64>(p.T) * p.H * n_split * kAttnD + slot] = Sx;
    }
    p.partial[pacc_base + slot * kAttnD + tid] = A;
  }
}

// Decode attention (a few rows, no drafter block; optional entropy): one KV
// head and up to kDecKeys keys per block. Half a warp per key with 16-byte
// loads, several keys in flight per lane: scores (bias included, n_rel <= 16)
// to shared memory, block softmax, then P V the same way. Writes the partials
// of attention_kernel.
constexpr int kDecWarps = 4;
constexpr int kDecKeys = 256;
constexpr int kDecUnroll = 8;  // keys in flight per half-warp

template <KvType KT>
__device__ __forceinline__ void load_kv8f(const char* row, int col, int n, float (&v)[8]);

template <>
__device__ __forceinline__ void load_kv8f<KvType::F16>(const char* row, int col, int,
                                                       float (&v)[8]) {
  const uint4 u = *reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(row) + col);
  const std::uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&w[k]));
    v[2 * k] = f.x;
    v[2 * k + 1] = f.y;
  }
}

template <>
__device__ __forceinline__ void load_kv8f<KvType::Q8_0>(const char* row, int col, int n,
                                                        float (&v)[8]) {
  const float d = __half2float(reinterpret_cast<const __half*>(row + n)[col / 32]);
  const uint2 u = *reinterpret_cast<const uint2*>(row + col);
  const std::uint32_t w[2] = {u.x, u.y};
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int b = 0; b < 4; ++b)
      v[i * 4 + b] = d * static_cast<float>(static_cast<std::int8_t>((w[i] >> (8 * b)) & 0xFF));
  }
}

// Split length for n keys over n_split splits (graph replay): at least 64.
__device__ __forceinline__ int dynamic_split_len(i64 n, int n_split) {
  return static_cast<int>(max(static_cast<i64>(64), (n + n_split - 1) / n_split));
}

template <KvType KT, int G, bool kEntropy>
__global__ void __launch_bounds__(kDecWarps* kWarp)
    attention_decode_kernel(AttnParams p, int n_split, int split_len) {
  constexpr int NT = kDecWarps * kWarp;
  constexpr int kWarpKeys = 2 * kDecUnroll, kStep = kDecWarps * kWarpKeys;
  const int kvh = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(blockIdx.y);
  const int sp = static_cast<int>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid % kWarp, warp = tid / kWarp;
  const int half = lane / 16, hl = lane % 16;
  const int n_kv = p.Hkv * p.D;
  const int h0 = kvh * G;

  const i64 base_pos = p.p0_dev ? *p.p0_dev : p.p0;
  const i64 pos = base_pos + t;
  const i64 j0 = p.swa ? max(static_cast<i64>(0), pos - p.n_swa + 1) : 0;
  // split_len <= 0: graph replay; the split length follows this row's keys.
  if (split_len <= 0) split_len = dynamic_split_len(pos + 1 - j0, n_split);
  const i64 ja = j0 + static_cast<i64>(sp) * split_len;
  const i64 jb = min(ja + split_len, pos + 1);
  if (ja >= jb) return;  // past the current position: the combine step skips it
  const int n = static_cast<int>(jb - ja);

  __shared__ float s_s[G][kDecKeys];
  __shared__ float red[kDecWarps][G], red_s[kDecWarps][G];
  __shared__ float stat[3][G];
  __shared__ __align__(16) float acc_s[kDecWarps][G][kAttnD];

  // This lane's 8 dimensions of q (pre-scaled), relative-bias query and sink per head.
  const float kq_scale = rsqrtf(static_cast<float>(p.D));
  const bool has_bias = p.rel_bias != nullptr;
  float qv[G][8], rv[G], sink[G];
#pragma unroll
  for (int g = 0; g < G; ++g) {
    const float* qr = p.q + (static_cast<i64>(t) * p.H + h0 + g) * p.D + hl * 8;
    const float4 a = *reinterpret_cast<const float4*>(qr);
    const float4 b = *reinterpret_cast<const float4*>(qr + 4);
    qv[g][0] = a.x * kq_scale, qv[g][1] = a.y * kq_scale, qv[g][2] = a.z * kq_scale;
    qv[g][3] = a.w * kq_scale, qv[g][4] = b.x * kq_scale, qv[g][5] = b.y * kq_scale;
    qv[g][6] = b.z * kq_scale, qv[g][7] = b.w * kq_scale;
    rv[g] = (has_bias && hl < p.n_rel)
                ? p.r[(static_cast<i64>(t) * p.H + h0 + g) * p.n_rel + hl]
                : 0.0f;
    sink[g] = p.sinks ? p.sinks[static_cast<i64>(t) * p.H + h0 + g] : 0.0f;
  }

  const int col = kvh * p.D + hl * 8;
  const std::size_t row_bytes = KT == KvType::F16 ? static_cast<std::size_t>(n_kv) * 2
                                                  : static_cast<std::size_t>(n_kv / 32) * 34;
  const int cap = static_cast<int>(p.kv.cap), br = p.kv.block_rows;
  // Ring row of the split's first key; key i of the split is r0 + i, wrapped.
  const int r0 = static_cast<int>(ja % cap);
  auto row_at = [&](void* const* blocks, int i) {
    int r = r0 + i;
    r = r >= cap ? r - cap : r;
    const int b = r / br;
    return static_cast<const char*>(blocks[b]) + static_cast<std::size_t>(r - b * br) * row_bytes;
  };
  const int ia = static_cast<int>(ja), ipos = static_cast<int>(pos);
  const unsigned ext = has_bias ? static_cast<unsigned>(p.extent) : 0u;

  // Scores: each step covers kStep keys, warp w the kWarpKeys from
  // k0 + w * kWarpKeys, two keys per load (one per half-warp).
  for (int k0 = 0; k0 < n; k0 += kStep) {
    const int kw = k0 + warp * kWarpKeys;
    if (kw >= n) break;
    float kv[kDecUnroll][8];
    // Unconditional loads (index clamped into the split) so all of them are
    // in flight together; rows past n are masked below.
#pragma unroll
    for (int u = 0; u < kDecUnroll; ++u)
      load_kv8f<KT>(row_at(p.kv.k, min(kw + 2 * u + half, n - 1)), col, n_kv, kv[u]);
    // Bias rows: clamped (always valid) loads, masked outside the table.
    float rbv[kDecUnroll];
#pragma unroll
    for (int u = 0; u < kDecUnroll; ++u) {
      rbv[u] = 0.0f;
      if (has_bias) {
        const unsigned dist = static_cast<unsigned>(ipos - (ia + min(kw + 2 * u + half, n - 1)));
        const unsigned dc = min(dist, ext - 1u);
        const float v = __ldg(p.rel_bias + static_cast<i64>(dc) * p.n_rel + min(hl, p.n_rel - 1));
        rbv[u] = (dist < ext && hl < p.n_rel) ? v : 0.0f;
      }
    }
#pragma unroll
    for (int u = 0; u < kDecUnroll; ++u) {
      const int i = kw + 2 * u + half;
      const float rb = rbv[u];
#pragma unroll
      for (int g = 0; g < G; ++g) {
        float a = rb * rv[g];
#pragma unroll
        for (int d = 0; d < 8; ++d) a = fmaf(qv[g][d], kv[u][d], a);
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (hl == 0 && i < kDecKeys) s_s[g][i] = i < n ? a - sink[g] : -INFINITY;
      }
    }
  }
  __syncthreads();

  // Softmax over the split, per head.
  float mx[G];
#pragma unroll
  for (int g = 0; g < G; ++g) {
    float v = -INFINITY;
    for (int i = tid; i < n; i += NT) v = fmaxf(v, s_s[g][i]);
    v = warp_max(v);
    if (lane == 0) red[warp][g] = v;
  }
  __syncthreads();
#pragma unroll
  for (int g = 0; g < G; ++g) {
    mx[g] = red[0][g];
#pragma unroll
    for (int w = 1; w < kDecWarps; ++w) mx[g] = fmaxf(mx[g], red[w][g]);
  }
  __syncthreads();
#pragma unroll
  for (int g = 0; g < G; ++g) {
    float v = 0.0f, vs = 0.0f;  // vs: sum of e * score (entropy, Tier B)
    for (int i = tid; i < n; i += NT) {
      const float sc = s_s[g][i];
      const float e = expf(sc - mx[g]);
      s_s[g][i] = e;
      v += e;
      if constexpr (kEntropy) {
        if (e > 0.0f) vs += e * sc;
      }
    }
    v = warp_sum(v);
    if (lane == 0) red[warp][g] = v;
    if constexpr (kEntropy) {
      vs = warp_sum(vs);
      if (lane == 0) red_s[warp][g] = vs;
    }
  }
  __syncthreads();
  if (tid < G) {
    float l = 0.0f, ls = 0.0f;
#pragma unroll
    for (int w = 0; w < kDecWarps; ++w) {
      l += red[w][tid];
      if constexpr (kEntropy) ls += red_s[w][tid];
    }
    stat[0][tid] = mx[tid];
    stat[1][tid] = l;
    stat[2][tid] = ls;
  }

  // P V: same key assignment; lane accumulates its 8 dimensions per head.
  float acc[G][8];
#pragma unroll
  for (int g = 0; g < G; ++g) {
#pragma unroll
    for (int d = 0; d < 8; ++d) acc[g][d] = 0.0f;
  }
  for (int k0 = 0; k0 < n; k0 += kStep) {
    const int kw = k0 + warp * kWarpKeys;
    if (kw >= n) break;
    float vv[kDecUnroll][8];
#pragma unroll
    for (int u = 0; u < kDecUnroll; ++u)
      load_kv8f<KT>(row_at(p.kv.v, min(kw + 2 * u + half, n - 1)), col, n_kv, vv[u]);
#pragma unroll
    for (int u = 0; u < kDecUnroll; ++u) {
      const int i = kw + 2 * u + half;
#pragma unroll
      for (int g = 0; g < G; ++g) {
        const float e = i < n ? s_s[g][i] : 0.0f;
#pragma unroll
        for (int d = 0; d < 8; ++d) acc[g][d] = fmaf(e, vv[u][d], acc[g][d]);
      }
    }
  }
#pragma unroll
  for (int g = 0; g < G; ++g) {
#pragma unroll
    for (int d = 0; d < 8; ++d) acc[g][d] += __shfl_xor_sync(0xffffffffu, acc[g][d], 16);
    if (half == 0) {
      *reinterpret_cast<float4*>(&acc_s[warp][g][hl * 8]) =
          make_float4(acc[g][0], acc[g][1], acc[g][2], acc[g][3]);
      *reinterpret_cast<float4*>(&acc_s[warp][g][hl * 8 + 4]) =
          make_float4(acc[g][4], acc[g][5], acc[g][6], acc[g][7]);
    }
  }
  __syncthreads();
  const i64 pacc_base = static_cast<i64>(p.T) * p.H * n_split * 2;
#pragma unroll
  for (int g = 0; g < G; ++g) {
    const i64 slot = (static_cast<i64>(t) * p.H + h0 + g) * n_split + sp;
    for (int d = tid; d < kAttnD; d += NT) {
      float a = 0.0f;
#pragma unroll
      for (int w = 0; w < kDecWarps; ++w) a += acc_s[w][g][d];
      p.partial[pacc_base + slot * kAttnD + d] = a;
    }
    if (tid == 0) {
      p.partial[slot * 2] = stat[0][g];
      p.partial[slot * 2 + 1] = stat[1][g];
      if constexpr (kEntropy)
        p.partial[pacc_base + static_cast<i64>(p.T) * p.H * n_split * kAttnD + slot] = stat[2][g];
    }
  }
}

// Probabilities of every key for one (row, head): scores as in
// attention_kernel, then softmax with the optional zero sink.
template <KvType KT>
__global__ void attention_probs_kernel(AttnParams p, float* out, i64 key_stride) {
  const int h = static_cast<int>(blockIdx.x), t = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x), nt = static_cast<int>(blockDim.x);
  const int kvh = h / (p.H / p.Hkv);
  const int n_kv = p.Hkv * p.D;
  const i64 base_pos = p.p0_dev ? *p.p0_dev : p.p0;
  const i64 pos = base_pos + (p.block ? 0 : t);
  const i64 key_end = p.block ? base_pos + p.T : pos + 1;
  const i64 j0 = p.swa ? max(static_cast<i64>(0), pos - p.n_swa + 1) : 0;
  float* o = out + (static_cast<i64>(t) * p.H + h) * key_stride;
  const float* q = p.q + (static_cast<i64>(t) * p.H + h) * p.D;
  const float sink = p.sinks ? p.sinks[static_cast<i64>(t) * p.H + h] : 0.0f;
  const float* r = p.r ? p.r + (static_cast<i64>(t) * p.H + h) * p.n_rel : nullptr;
  const std::size_t row_bytes = KT == KvType::F16 ? static_cast<std::size_t>(n_kv) * 2
                                                  : static_cast<std::size_t>(n_kv / 32) * 34;
  const float kq_scale = rsqrtf(static_cast<float>(p.D));
  for (i64 j = tid; j < key_stride; j += nt) {
    if (j < j0 || j >= key_end) {
      o[j] = -INFINITY;
      continue;
    }
    const i64 rr = j % p.kv.cap;
    const i64 b = rr / p.kv.block_rows;
    const char* row = static_cast<const char*>(p.kv.k[b]) + (rr - b * p.kv.block_rows) * row_bytes;
    float dot = 0.0f;
    for (int c = 0; c < p.D; c += 16) {
      float v[16];
      load_kv16<KT>(row, kvh * p.D + c, n_kv, v);
      for (int i = 0; i < 16; ++i) dot = fmaf(q[c + i], v[i], dot);
    }
    const i64 dist = pos - j;
    float bias = -sink;
    if (p.rel_bias && dist >= 0 && dist < p.extent) {
      float bb = 0.0f;
      for (int c = 0; c < p.n_rel; ++c) bb += p.rel_bias[dist * p.n_rel + c] * r[c];
      bias = bb - sink;
    }
    o[j] = dot * kq_scale + bias;
  }
  __syncthreads();
  float mx = p.zero_sink ? 0.0f : -INFINITY;
  for (i64 j = tid; j < key_stride; j += nt) mx = fmaxf(mx, o[j]);
  __shared__ float red[32];
  mx = warp_max(mx);
  if (tid % kWarp == 0) red[tid / kWarp] = mx;
  __syncthreads();
  mx = red[0];
  for (int w = 1; w < nt / kWarp; ++w) mx = fmaxf(mx, red[w]);
  float sum = 0.0f;
  for (i64 j = tid; j < key_stride; j += nt) sum += o[j] == -INFINITY ? 0.0f : expf(o[j] - mx);
  sum = block_sum(sum) + (p.zero_sink ? expf(-mx) : 0.0f);
  for (i64 j = tid; j < key_stride; j += nt)
    o[j] = o[j] == -INFINITY ? 0.0f : expf(o[j] - mx) / sum;
}

// Merges the splits that hold keys for this token (the others were not
// written), adding the zero sink logit. kCombineGroups groups of kAttnD
// threads each take every kCombineGroups-th split; the groups' sums are
// added at the end.
constexpr int kCombineGroups = 8;

template <bool kEntropy>
__global__ void __launch_bounds__(kAttnD* kCombineGroups)
    attention_combine_kernel(AttnParams p, int n_split, int split_len) {
  const int h = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(threadIdx.x) % kAttnD;
  const int grp = static_cast<int>(threadIdx.x) / kAttnD;
  const i64 base_pos = p.p0_dev ? *p.p0_dev : p.p0;
  const i64 pos = base_pos + (p.block ? 0 : t);
  const i64 last_key = p.block ? base_pos + p.T - 1 : pos;
  const i64 j0 = p.swa ? max(static_cast<i64>(0), pos - p.n_swa + 1) : 0;
  if (split_len <= 0) split_len = dynamic_split_len(last_key + 1 - j0, n_split);
  const int used =
      static_cast<int>(min(static_cast<i64>(n_split), (last_key - j0) / split_len + 1));
  const i64 base = (static_cast<i64>(t) * p.H + h) * n_split;
  const float* ml = p.partial + base * 2;
  const float* pacc = p.partial + static_cast<i64>(p.T) * p.H * n_split * 2 + base * kAttnD;

  __shared__ float s_max[kCombineGroups], s_l[kCombineGroups];
  __shared__ float s_acc[kCombineGroups][kAttnD];
  float M = p.zero_sink ? 0.0f : -INFINITY;  // the sink logit
  for (int s = grp; s < used; s += kCombineGroups) M = fmaxf(M, ml[2 * s]);
  if (d == 0) s_max[grp] = M;
  __syncthreads();
#pragma unroll
  for (int g = 0; g < kCombineGroups; ++g) M = fmaxf(M, s_max[g]);
  float L = 0.0f, A = 0.0f;
  for (int s = grp; s < used; s += kCombineGroups) {
    const float f = expf(ml[2 * s] - M);
    L += ml[2 * s + 1] * f;
    A += pacc[static_cast<i64>(s) * kAttnD + d] * f;
  }
  s_acc[grp][d] = A;
  if (d == 0) s_l[grp] = L;
  __syncthreads();
  if (grp != 0) return;
  L = p.zero_sink ? expf(-M) : 0.0f;
  A = 0.0f;
#pragma unroll
  for (int g = 0; g < kCombineGroups; ++g) {
    L += s_l[g];
    A += s_acc[g][d];
  }
  p.out[(static_cast<i64>(t) * p.H + h) * p.D + d] = A / L;
  if constexpr (kEntropy) {
    // H = log L + M - sum(e * s) / L; the sink's score is 0.
    if (d == 0) {
      const float* sxs = p.partial + static_cast<i64>(p.T) * p.H * n_split * (2 + kAttnD) + base;
      float Sx = 0.0f;
      for (int s = 0; s < used; ++s) Sx += sxs[s] * expf(ml[2 * s] - M);
      p.entropy[static_cast<i64>(t) * p.entropy_stride + h] =
          __half_as_ushort(__float2half(logf(L) + M - Sx / L));
    }
  }
}

// ---------------------------------------------------------------------------
// Tiled attention for prefill chunks (flash-style, tensor cores). Block: one
// KV head, kFlashRows consecutive tokens, one key split (same split layout as
// attention_kernel, so attention_combine_kernel merges the partials and adds
// the sink). Warp g handles query head kvh*G+g for the block's tokens: S =
// Q K^T and O += P V on WMMA tiles (FP16 operands, FP32 accumulate); scores,
// bias, masks and the online softmax in FP32 through shared memory. K/V tiles
// of kFlashKeys keys are loaded once per block for all G heads.
// ---------------------------------------------------------------------------

constexpr int kFlashRows = 16, kFlashKeys = 32;
constexpr int kFlashLd = kAttnD + 8;           // halves per Q/K/V smem row
constexpr int kFlashSLd = kFlashKeys + 4;      // floats per score row
constexpr int kFlashPLd = kFlashKeys + 8;      // halves per probability row
constexpr int kFlashOLd = kAttnD / 2 + 4;      // floats per output staging row (64 dims)
constexpr i64 kFlashMinRows = 16;              // chunks with fewer rows use attention_kernel
constexpr i64 kFlashOneSplitRows = 128;        // ... with at least this many: one key split
static_assert(kFlashRows * kFlashOLd * 4 <= kFlashRows * kFlashLd * 2);
// Relative bias of a 16 x 32 tile: dist = D0 + 31 + r - c spans 47 values;
// G[r][u] = R[r] . RB[D0 + u] for 48 values of u on the tensor cores.
constexpr int kFlashDist = 48, kFlashRelLd = 16 + 8, kFlashGLd = kFlashDist + 4;

template <int G>
struct alignas(32) FlashSmem {
  __half k[kFlashKeys][kFlashLd];
  __half v[kFlashKeys][kFlashLd];
  __half q[G][kFlashRows][kFlashLd];  // later: output staging
  __half q_lo[G][kFlashRows][kFlashLd];  // low FP16 part of Q
  float s[G][kFlashRows][kFlashSLd];
  __half p[G][kFlashRows][kFlashPLd];
  float corr[G][kFlashRows];
  // Bias operands, each split into a high and a low FP16 part.
  __half rb_hi[kFlashDist][kFlashRelLd], rb_lo[kFlashDist][kFlashRelLd];
  __half r_hi[G][kFlashRows][kFlashRelLd], r_lo[G][kFlashRows][kFlashRelLd];
  float g[G][kFlashRows][kFlashGLd];
};

template <KvType KT>
__device__ __forceinline__ void load_kv8_half(const char* row, int col, int n, __half (&h)[8]);

template <>
__device__ __forceinline__ void load_kv8_half<KvType::F16>(const char* row, int col, int,
                                                           __half (&h)[8]) {
  *reinterpret_cast<uint4*>(h) =
      *reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(row) + col);
}

template <>
__device__ __forceinline__ void load_kv8_half<KvType::Q8_0>(const char* row, int col, int n,
                                                            __half (&h)[8]) {
  const float d = __half2float(reinterpret_cast<const __half*>(row + n)[col / 32]);
  const uint2 u = *reinterpret_cast<const uint2*>(row + col);
  const std::uint32_t w[2] = {u.x, u.y};
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int b = 0; b < 4; ++b)
      h[i * 4 + b] =
          __float2half_rn(d * static_cast<float>(static_cast<std::int8_t>((w[i] >> (8 * b)) & 0xFF)));
  }
}

template <KvType KT, int G>
__global__ void __launch_bounds__(G* kWarp)
    attention_flash_kernel(AttnParams p, int n_split, int split_len) {
  using namespace nvcuda;
  constexpr int NT = G * kWarp;
  const int kvh = static_cast<int>(blockIdx.x);
  const int t0 = static_cast<int>(blockIdx.y) * kFlashRows;
  const int sp = static_cast<int>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid % kWarp, warp = tid / kWarp;
  const int n_kv = p.Hkv * p.D;
  const int h = kvh * G + warp;
  const int col0 = kvh * p.D;
  const int T = static_cast<int>(p.T);
  const i64 base_pos = p.p0_dev ? *p.p0_dev : p.p0;

  // Key range of token t in this split (the convention of attention_kernel).
  auto range = [&](int t, i64& lo, i64& hi) {
    const i64 pos = base_pos + t;
    const i64 j0 = p.swa ? max(static_cast<i64>(0), pos - p.n_swa + 1) : 0;
    lo = j0 + static_cast<i64>(sp) * split_len;
    hi = min(lo + split_len, pos + 1);
  };
  const int t_last = min(t0 + kFlashRows, T) - 1;
  i64 klo, khi, dummy;
  range(t0, klo, dummy);
  range(t_last, dummy, khi);
  if (klo >= khi) return;  // no token of the tile has keys in this split

  extern __shared__ __align__(32) unsigned char flash_smem[];
  FlashSmem<G>& sm = *reinterpret_cast<FlashSmem<G>*>(flash_smem);
  auto& k_s = sm.k;
  auto& v_s = sm.v;
  auto& q_s = sm.q;
  auto& s_s = sm.s;
  auto& p_s = sm.p;
  auto& corr_s = sm.corr;

  // Q rows of this warp's head (FP16); rows past the chunk are zero.
  for (int i = lane; i < kFlashRows * (kAttnD / 8); i += kWarp) {
    const int r = i / (kAttnD / 8), c = (i % (kAttnD / 8)) * 8;
    float v[8] = {};
    if (t0 + r < T) {
      const float* src = p.q + (static_cast<i64>(t0 + r) * p.H + h) * p.D + c;
      const float4 a = *reinterpret_cast<const float4*>(src);
      const float4 b = *reinterpret_cast<const float4*>(src + 4);
      v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
    }
    __half hq[8], lq[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      hq[j] = __float2half_rn(v[j]);
      lq[j] = __float2half_rn(v[j] - __half2float(hq[j]));
    }
    *reinterpret_cast<uint4*>(&q_s[warp][r][c]) = *reinterpret_cast<const uint4*>(hq);
    *reinterpret_cast<uint4*>(&sm.q_lo[warp][r][c]) = *reinterpret_cast<const uint4*>(lq);
  }

  // Softmax role: lane owns row r, key columns [c0, c0 + 16) of each tile.
  const int r = lane / 2, c0 = (lane % 2) * 16;
  const int t = t0 + r;
  const bool row_ok = t < T;
  i64 jlo = 0, jhi = 0;
  if (row_ok) range(t, jlo, jhi);
  const bool has_bias = p.rel_bias != nullptr;
  // This warp's relative-bias queries (n_rel <= 16, zero-padded), hi/lo.
  for (int i = lane; i < kFlashRows * 16; i += kWarp) {
    const int rr = i / 16, c = i % 16;
    const float v = (has_bias && t0 + rr < T && c < p.n_rel)
                        ? p.r[(static_cast<i64>(t0 + rr) * p.H + h) * p.n_rel + c]
                        : 0.0f;
    const __half hi = __float2half_rn(v);
    sm.r_hi[warp][rr][c] = hi;
    sm.r_lo[warp][rr][c] = __float2half_rn(v - __half2float(hi));
  }
  const float sink = (row_ok && p.sinks) ? p.sinks[static_cast<i64>(t) * p.H + h] : 0.0f;
  const float kq_scale = rsqrtf(static_cast<float>(p.D));
  float m = -INFINITY, l = 0.0f;

  // Row of each accumulator element (the fragment layout is not specified;
  // read it back from a fragment loaded from a matrix of row indices).
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> o[kAttnD / 16];
  for (int i = lane; i < 16 * 16; i += kWarp) s_s[warp][i / 16][i % 16] = static_cast<float>(i / 16);
  __syncwarp();
  wmma::load_matrix_sync(o[0], &s_s[warp][0][0], kFlashSLd, wmma::mem_row_major);
  int row_of[o[0].num_elements];
#pragma unroll
  for (int i = 0; i < o[0].num_elements; ++i) row_of[i] = static_cast<int>(o[0].x[i]);
#pragma unroll
  for (int n = 0; n < kAttnD / 16; ++n) wmma::fill_fragment(o[n], 0.0f);

  const std::size_t row_bytes = KT == KvType::F16 ? static_cast<std::size_t>(n_kv) * 2
                                                  : static_cast<std::size_t>(n_kv / 32) * 34;
  const int cap = static_cast<int>(p.kv.cap), br = p.kv.block_rows;
  auto row_ptr = [&](void* const* blocks, i64 j) {
    const int rr = static_cast<int>(j) % cap;
    const int b = rr / br;
    return static_cast<const char*>(blocks[b]) + static_cast<std::size_t>(rr - b * br) * row_bytes;
  };

  for (i64 kb = klo; kb < khi; kb += kFlashKeys) {
    __syncthreads();  // previous tile's K/V reads are done (and q_s is written)
    // Bias table rows for this tile's distances D0 .. D0 + 47 (zero outside
    // the table: farther keys have no bias, nearer ones are masked).
    const i64 d0 = base_pos + t0 - kb - (kFlashKeys - 1);
    const bool near = has_bias && d0 < p.extent && d0 + kFlashDist > 0;
    if (near) {
      for (int i = tid; i < kFlashDist * 16; i += NT) {
        const int u = i / 16, c = i % 16;
        const i64 dist = d0 + u;
        const float v = (dist >= 0 && dist < p.extent && c < p.n_rel)
                            ? __ldg(p.rel_bias + dist * p.n_rel + c)
                            : 0.0f;
        const __half hi = __float2half_rn(v);
        sm.rb_hi[u][c] = hi;
        sm.rb_lo[u][c] = __float2half_rn(v - __half2float(hi));
      }
    }
    for (int i = tid; i < kFlashKeys * (kAttnD / 8) * 2; i += NT) {
      const bool is_v = i >= kFlashKeys * (kAttnD / 8);
      const int ii = is_v ? i - kFlashKeys * (kAttnD / 8) : i;
      const int kr = ii / (kAttnD / 8), c = (ii % (kAttnD / 8)) * 8;
      const i64 j = min(kb + kr, khi - 1);  // rows past the range: any valid row (masked)
      __half hv[8];
      load_kv8_half<KT>(row_ptr(is_v ? p.kv.v : p.kv.k, j), col0 + c, n_kv, hv);
      *reinterpret_cast<uint4*>(is_v ? &v_s[kr][c] : &k_s[kr][c]) =
          *reinterpret_cast<const uint4*>(hv);
    }
    __syncthreads();

    // S = Q K^T for 16 rows x 32 keys.
#pragma unroll
    for (int nf = 0; nf < kFlashKeys / 16; ++nf) {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> sf;
      wmma::fill_fragment(sf, 0.0f);
#pragma unroll
      for (int kk = 0; kk < kAttnD; kk += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a, al;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
        wmma::load_matrix_sync(a, &q_s[warp][0][kk], kFlashLd);
        wmma::load_matrix_sync(al, &sm.q_lo[warp][0][kk], kFlashLd);
        wmma::load_matrix_sync(b, &k_s[nf * 16][kk], kFlashLd);
        wmma::mma_sync(sf, al, b, sf);
        wmma::mma_sync(sf, a, b, sf);
      }
      wmma::store_matrix_sync(&s_s[warp][0][nf * 16], sf, kFlashSLd, wmma::mem_row_major);
    }
    if (near) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> rh, rl;
      wmma::load_matrix_sync(rh, &sm.r_hi[warp][0][0], kFlashRelLd);
      wmma::load_matrix_sync(rl, &sm.r_lo[warp][0][0], kFlashRelLd);
#pragma unroll
      for (int nf = 0; nf < kFlashDist / 16; ++nf) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> gf;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bh, bl;
        wmma::fill_fragment(gf, 0.0f);
        wmma::load_matrix_sync(bh, &sm.rb_hi[nf * 16][0], kFlashRelLd);
        wmma::load_matrix_sync(bl, &sm.rb_lo[nf * 16][0], kFlashRelLd);
        wmma::mma_sync(gf, rl, bh, gf);
        wmma::mma_sync(gf, rh, bl, gf);
        wmma::mma_sync(gf, rh, bh, gf);
        wmma::store_matrix_sync(&sm.g[warp][0][nf * 16], gf, kFlashGLd, wmma::mem_row_major);
      }
    }
    __syncwarp();

    // Scores, masks and the online softmax for this lane's 16 keys.
    float sv[16];
    float tmax = -INFINITY;
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      const i64 j = kb + c0 + c;
      float x = -INFINITY;
      if (row_ok && j >= jlo && j < jhi) {
        const float b = near ? sm.g[warp][r][kFlashKeys - 1 + r - (c0 + c)] : 0.0f;
        x = s_s[warp][r][c0 + c] * kq_scale + b - sink;
      }
      sv[c] = x;
      tmax = fmaxf(tmax, x);
    }
    tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
    const float m_new = fmaxf(m, tmax);
    const float corr = m_new == -INFINITY ? 1.0f : expf(m - m_new);
    float sum = 0.0f;
    __half ph[16];
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      const float e = sv[c] == -INFINITY ? 0.0f : expf(sv[c] - m_new);
      sum += e;
      ph[c] = __float2half_rn(e);
    }
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    l = l * corr + sum;
    m = m_new;
    *reinterpret_cast<uint4*>(&p_s[warp][r][c0]) = *reinterpret_cast<const uint4*>(ph);
    *reinterpret_cast<uint4*>(&p_s[warp][r][c0 + 8]) = *reinterpret_cast<const uint4*>(ph + 8);
    if (lane % 2 == 0) corr_s[warp][r] = corr;
    __syncwarp();

    // O = O * corr + P V.
    float cr[o[0].num_elements];
#pragma unroll
    for (int i = 0; i < o[0].num_elements; ++i) cr[i] = corr_s[warp][row_of[i]];
#pragma unroll
    for (int n = 0; n < kAttnD / 16; ++n) {
#pragma unroll
      for (int i = 0; i < o[n].num_elements; ++i) o[n].x[i] *= cr[i];
    }
#pragma unroll
    for (int kk = 0; kk < kFlashKeys; kk += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
      wmma::load_matrix_sync(a, &p_s[warp][0][kk], kFlashPLd);
#pragma unroll
      for (int n = 0; n < kAttnD / 16; ++n) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b;
        wmma::load_matrix_sync(b, &v_s[kk][n * 16], kFlashLd);
        wmma::mma_sync(o[n], a, b, o[n]);
      }
    }
  }

  // Partials: max and sum per row, then the accumulators, 64 dimensions at a
  // time through this warp's (no longer needed) Q tile.
  if (row_ok && lane % 2 == 0 && n_split > 1) {
    const i64 slot = (static_cast<i64>(t) * p.H + h) * n_split + sp;
    p.partial[slot * 2] = m;
    p.partial[slot * 2 + 1] = l;
  }
  // One split: final output with the zero sink logit (scale per row).
  if (n_split == 1 && lane % 2 == 0) {
    const float M = fmaxf(m, 0.0f);
    const float f = expf(m - M);
    corr_s[warp][r] = f / (l * f + expf(-M));
  }
  const i64 pacc_base = static_cast<i64>(p.T) * p.H * n_split * 2;
  float* stage = reinterpret_cast<float*>(&q_s[warp][0][0]);
  __syncwarp();
#pragma unroll
  for (int half = 0; half < 2; ++half) {
#pragma unroll
    for (int n = 0; n < kAttnD / 32; ++n)
      wmma::store_matrix_sync(stage + n * 16, o[half * 4 + n], kFlashOLd, wmma::mem_row_major);
    __syncwarp();
    for (int i = lane; i < kFlashRows * (kAttnD / 2); i += kWarp) {
      const int rr = i / (kAttnD / 2), d = i % (kAttnD / 2);
      if (t0 + rr >= T) continue;
      if (n_split == 1) {
        p.out[(static_cast<i64>(t0 + rr) * p.H + h) * p.D + half * (kAttnD / 2) + d] =
            stage[rr * kFlashOLd + d] * corr_s[warp][rr];
        continue;
      }
      const i64 slot = (static_cast<i64>(t0 + rr) * p.H + h) * n_split + sp;
      p.partial[pacc_base + slot * kAttnD + half * (kAttnD / 2) + d] = stage[rr * kFlashOLd + d];
    }
    __syncwarp();
  }
}

// ---------------------------------------------------------------------------
// Tiled attention for prefill chunks on sm_80+ (FlashAttention-2 style):
// mma.sync m16n8k16 and ldmatrix, whose register layouts are specified, so
// scores, softmax and probabilities stay in registers and P feeds the P V
// product directly. Block: one KV head, kFa2Tok tokens, one key split; warp w
// takes head kvh*G + w / 2 and 16 tokens. K/V tiles of kFa2Keys keys in shared
// memory serve all warps. The relative bias of a tile is a Toeplitz product,
// G[r][u] = R[r] . RB[d0 + u], computed with MMAs (high/low FP16 split, close
// to FP32) into a per-warp table and gathered per score. Partials go to the
// layout attention_combine_kernel reads (same as attention_kernel).
// mma.sync fragment layouts (g = lane / 4, q = lane % 4):
//   A 16x16: a0 (g, 2q..), a1 (g+8, 2q..), a2 (g, 2q+8..), a3 (g+8, 2q+8..)
//   B 16x8:  b0 (k 2q.., n g), b1 (k 2q+8.., n g)
//   C 16x8:  c0 c1 (g, 2q, 2q+1), c2 c3 (g+8, 2q, 2q+1)
// ---------------------------------------------------------------------------

constexpr int kFa2Tok = 32, kFa2Keys = 32;
constexpr int kFa2Ld = kAttnD + 8;               // halves per K/V row (16-byte rows, no conflicts)
constexpr int kFa2Dist = kFa2Tok + kFa2Keys;     // bias table rows per block tile
constexpr int kFa2GW = 16 + kFa2Keys;            // per-warp distances: 47 used, 48 computed
constexpr int kFa2GLd = kFa2GW + 4;

__device__ __forceinline__ void mma16816(float (&c)[4], const std::uint32_t (&a)[4],
                                         std::uint32_t b0, std::uint32_t b1) {
#if __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
      "{%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

template <bool kTrans>
__device__ __forceinline__ void ldsm_x4(std::uint32_t (&r)[4], const void* smem_row) {
#if __CUDA_ARCH__ >= 800
  const auto a = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_row));
  if constexpr (kTrans) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
  } else {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
  }
#endif
}

__device__ __forceinline__ std::uint32_t pack_half2(float lo, float hi) {
  const __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const std::uint32_t*>(&h);
}

template <KvType KT, int G>
__global__ void __launch_bounds__(G * 2 * kWarp)
    attention_fa2_kernel(AttnParams p, int n_split, int split_len) {
  // Compiled for every architecture (the MMA helpers are empty below sm_80),
  // launched only on sm_80+.
  constexpr int NT = G * 2 * kWarp;
  const int kvh = static_cast<int>(blockIdx.x);
  const int t0 = static_cast<int>(blockIdx.y) * kFa2Tok;
  const int sp = static_cast<int>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid % kWarp, warp = tid / kWarp;
  const int gq = lane / 4, qq = lane % 4;
  const int hg = warp / 2, tt = warp % 2;
  const int h = kvh * G + hg;
  const int n_kv = p.Hkv * p.D;
  const int col0 = kvh * p.D;
  const int T = static_cast<int>(p.T);
  const i64 base_pos = p.p0_dev ? *p.p0_dev : p.p0;

  auto range = [&](int t, i64& lo, i64& hi) {
    const i64 pos = base_pos + t;
    const i64 j0 = p.swa ? max(static_cast<i64>(0), pos - p.n_swa + 1) : 0;
    lo = j0 + static_cast<i64>(sp) * split_len;
    hi = min(lo + split_len, pos + 1);
  };
  const int t_last = min(t0 + kFa2Tok, T) - 1;
  i64 klo, khi, unused;
  range(t0, klo, unused);
  range(t_last, unused, khi);
  if (klo >= khi) return;

  __shared__ __align__(16) __half k_s[kFa2Keys][kFa2Ld];
  __shared__ __align__(16) __half v_s[kFa2Keys][kFa2Ld];
  __shared__ __align__(16) __half rb_hi[kFa2Dist][24], rb_lo[kFa2Dist][24];
  __shared__ __align__(16) float g_s[G * 2][16][kFa2GLd];

  // This lane's two rows (g and g+8 of the warp's 16 tokens).
  const int wt0 = t0 + tt * 16;
  int tr[2];
  bool ok[2];
  i64 jlo[2] = {0, 0}, jhi[2] = {0, 0};
  float sink[2], m[2], l[2];
  for (int i = 0; i < 2; ++i) {
    tr[i] = wt0 + gq + 8 * i;
    ok[i] = tr[i] < T;
    if (ok[i]) range(tr[i], jlo[i], jhi[i]);
    sink[i] = (ok[i] && p.sinks) ? p.sinks[static_cast<i64>(tr[i]) * p.H + h] : 0.0f;
    m[i] = -INFINITY;
    l[i] = 0.0f;
  }
  // Q as A fragments (8 k-steps over 128 dimensions), split into a high and
  // a low FP16 part (scores close to FP32; K is FP16 already).
  std::uint32_t qa[kAttnD / 16][4], qa_lo[kAttnD / 16][4];
  auto qrow = [&](int i) {
    return p.q + (static_cast<i64>(tr[i]) * p.H + h) * p.D;
  };
#pragma unroll
  for (int ks = 0; ks < kAttnD / 16; ++ks) {
#pragma unroll
    for (int part = 0; part < 4; ++part) {
      const int i = part % 2;  // row g or g+8
      const int d = ks * 16 + 2 * qq + (part / 2) * 8;
      float2 v = make_float2(0.0f, 0.0f);
      if (ok[i]) v = *reinterpret_cast<const float2*>(qrow(i) + d);
      const __half2 hi = __floats2half2_rn(v.x, v.y);
      const float2 hf = __half22float2(hi);
      qa[ks][part] = *reinterpret_cast<const std::uint32_t*>(&hi);
      qa_lo[ks][part] = pack_half2(v.x - hf.x, v.y - hf.y);
    }
  }
  // Relative-bias queries as A fragments (n_rel <= 16), high and low parts.
  const bool has_bias = p.rel_bias != nullptr;
  std::uint32_t ra_hi[4] = {0, 0, 0, 0}, ra_lo[4] = {0, 0, 0, 0};
  if (has_bias) {
#pragma unroll
    for (int part = 0; part < 4; ++part) {
      const int i = part % 2;
      const int c = 2 * qq + (part / 2) * 8;
      float v0 = 0.0f, v1 = 0.0f;
      if (ok[i]) {
        const float* rr = p.r + (static_cast<i64>(tr[i]) * p.H + h) * p.n_rel;
        if (c < p.n_rel) v0 = rr[c];
        if (c + 1 < p.n_rel) v1 = rr[c + 1];
      }
      const __half h0 = __float2half_rn(v0), h1 = __float2half_rn(v1);
      ra_hi[part] = pack_half2(__half2float(h0), __half2float(h1));
      ra_lo[part] = pack_half2(v0 - __half2float(h0), v1 - __half2float(h1));
    }
  }

  float o[kAttnD / 8][4];
#pragma unroll
  for (int n = 0; n < kAttnD / 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;

  const float kq_scale = rsqrtf(static_cast<float>(p.D));
  const std::size_t row_bytes = KT == KvType::F16 ? static_cast<std::size_t>(n_kv) * 2
                                                  : static_cast<std::size_t>(n_kv / 32) * 34;
  const int cap = static_cast<int>(p.kv.cap), br = p.kv.block_rows;
  auto row_ptr = [&](void* const* blocks, i64 j) {
    const int rr = static_cast<int>(j) % cap;
    const int b = rr / br;
    return static_cast<const char*>(blocks[b]) + static_cast<std::size_t>(rr - b * br) * row_bytes;
  };

  for (i64 kb = klo; kb < khi; kb += kFa2Keys) {
    // Block bias rows: distance db + u for u in [0, kFa2Dist).
    const i64 db = base_pos + t0 - kb - (kFa2Keys - 1);
    const bool near = has_bias && db < p.extent && db + kFa2Dist > 0;
    __syncthreads();
    for (int i = tid; i < kFa2Keys * (kAttnD / 8) * 2; i += NT) {
      const bool is_v = i >= kFa2Keys * (kAttnD / 8);
      const int ii = is_v ? i - kFa2Keys * (kAttnD / 8) : i;
      const int kr = ii / (kAttnD / 8), c = (ii % (kAttnD / 8)) * 8;
      const i64 j = min(kb + kr, khi - 1);
      __half hv[8];
      load_kv8_half<KT>(row_ptr(is_v ? p.kv.v : p.kv.k, j), col0 + c, n_kv, hv);
      *reinterpret_cast<uint4*>(is_v ? &v_s[kr][c] : &k_s[kr][c]) =
          *reinterpret_cast<const uint4*>(hv);
    }
    if (near) {
      for (int i = tid; i < kFa2Dist * 16; i += NT) {
        const int u = i / 16, c = i % 16;
        const i64 dist = db + u;
        const float v = (dist >= 0 && dist < p.extent && c < p.n_rel)
                            ? __ldg(p.rel_bias + dist * p.n_rel + c)
                            : 0.0f;
        const __half hi = __float2half_rn(v);
        rb_hi[u][c] = hi;
        rb_lo[u][c] = __float2half_rn(v - __half2float(hi));
      }
    }
    __syncthreads();

    // S = Q K^T: 16 rows x 32 keys (4 n-tiles of 8 keys).
    float sc[kFa2Keys / 8][4];
#pragma unroll
    for (int j = 0; j < kFa2Keys / 8; ++j) sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
#pragma unroll
    for (int ks = 0; ks < kAttnD / 16; ++ks) {
#pragma unroll
      for (int j = 0; j < kFa2Keys / 8; j += 2) {
        std::uint32_t b[4];
        const int key = j * 8 + (lane / 16) * 8 + (lane % 8);
        const int dim = ks * 16 + ((lane / 8) % 2) * 8;
        ldsm_x4<false>(b, &k_s[key][dim]);
        mma16816(sc[j], qa_lo[ks], b[0], b[1]);
        mma16816(sc[j + 1], qa_lo[ks], b[2], b[3]);
        mma16816(sc[j], qa[ks], b[0], b[1]);
        mma16816(sc[j + 1], qa[ks], b[2], b[3]);
      }
    }
    // Bias table of this warp: distances db + 16 tt + u, u in [0, 48).
    if (near) {
#pragma unroll
      for (int n = 0; n < kFa2GW / 8; n += 2) {
        std::uint32_t bh[4], bl[4];
        const int u = tt * 16 + n * 8 + (lane / 16) * 8 + (lane % 8);
        const int c = ((lane / 8) % 2) * 8;
        ldsm_x4<false>(bh, &rb_hi[u][c]);
        ldsm_x4<false>(bl, &rb_lo[u][c]);
        float g0[4] = {0, 0, 0, 0}, g1[4] = {0, 0, 0, 0};
        mma16816(g0, ra_lo, bh[0], bh[1]);
        mma16816(g0, ra_hi, bl[0], bl[1]);
        mma16816(g0, ra_hi, bh[0], bh[1]);
        mma16816(g1, ra_lo, bh[2], bh[3]);
        mma16816(g1, ra_hi, bl[2], bl[3]);
        mma16816(g1, ra_hi, bh[2], bh[3]);
        *reinterpret_cast<float2*>(&g_s[warp][gq][n * 8 + 2 * qq]) = make_float2(g0[0], g0[1]);
        *reinterpret_cast<float2*>(&g_s[warp][gq + 8][n * 8 + 2 * qq]) = make_float2(g0[2], g0[3]);
        *reinterpret_cast<float2*>(&g_s[warp][gq][n * 8 + 8 + 2 * qq]) = make_float2(g1[0], g1[1]);
        *reinterpret_cast<float2*>(&g_s[warp][gq + 8][n * 8 + 8 + 2 * qq]) =
            make_float2(g1[2], g1[3]);
      }
      __syncwarp();
    }

    // Scores, masks, online softmax per row (4 lanes share a row).
    float corr[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int r = gq + 8 * i;
      float mx = -INFINITY;
#pragma unroll
      for (int j = 0; j < kFa2Keys / 8; ++j) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int c = j * 8 + 2 * qq + e;
          const i64 key = kb + c;
          float x = -INFINITY;
          if (ok[i] && key >= jlo[i] && key < jhi[i]) {
            const float b = near ? g_s[warp][r][kFa2Keys - 1 + r - c] : 0.0f;
            x = sc[j][2 * i + e] * kq_scale + b - sink[i];
          }
          sc[j][2 * i + e] = x;
          mx = fmaxf(mx, x);
        }
      }
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      const float m_new = fmaxf(m[i], mx);
      corr[i] = m_new == -INFINITY ? 1.0f : expf(m[i] - m_new);
      float sum = 0.0f;
#pragma unroll
      for (int j = 0; j < kFa2Keys / 8; ++j) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float x = sc[j][2 * i + e];
          const float ev = x == -INFINITY ? 0.0f : expf(x - m_new);
          sc[j][2 * i + e] = ev;
          sum += ev;
        }
      }
      sum += __shfl_xor_sync(0xffffffffu, sum, 1);
      sum += __shfl_xor_sync(0xffffffffu, sum, 2);
      l[i] = l[i] * corr[i] + sum;
      m[i] = m_new;
    }
#pragma unroll
    for (int n = 0; n < kAttnD / 8; ++n) {
      o[n][0] *= corr[0];
      o[n][1] *= corr[0];
      o[n][2] *= corr[1];
      o[n][3] *= corr[1];
    }
    // O += P V: P from the score registers (two 8-key tiles per k-step).
#pragma unroll
    for (int kk = 0; kk < kFa2Keys / 16; ++kk) {
      std::uint32_t pa[4];
      pa[0] = pack_half2(sc[2 * kk][0], sc[2 * kk][1]);
      pa[1] = pack_half2(sc[2 * kk][2], sc[2 * kk][3]);
      pa[2] = pack_half2(sc[2 * kk + 1][0], sc[2 * kk + 1][1]);
      pa[3] = pack_half2(sc[2 * kk + 1][2], sc[2 * kk + 1][3]);
#pragma unroll
      for (int n = 0; n < kAttnD / 8; n += 2) {
        std::uint32_t b[4];
        const int key = kk * 16 + ((lane / 8) % 2) * 8 + (lane % 8);
        const int dim = n * 8 + (lane / 16) * 8;
        ldsm_x4<true>(b, &v_s[key][dim]);
        mma16816(o[n], pa, b[0], b[1]);
        mma16816(o[n + 1], pa, b[2], b[3]);
      }
    }
  }

  // One split: the final output, with the zero sink logit (as the combine
  // step computes it). Otherwise partials: max and sum per row, then the
  // unnormalised accumulators.
  if (n_split == 1) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      if (!ok[i]) continue;
      const float M = fmaxf(m[i], 0.0f);
      const float f = expf(m[i] - M);
      const float scale = f / (l[i] * f + expf(-M));
      float* dst = p.out + (static_cast<i64>(tr[i]) * p.H + h) * p.D;
#pragma unroll
      for (int n = 0; n < kAttnD / 8; ++n)
        *reinterpret_cast<float2*>(dst + n * 8 + 2 * qq) =
            make_float2(o[n][2 * i] * scale, o[n][2 * i + 1] * scale);
    }
    return;
  }
  const i64 pacc_base = static_cast<i64>(p.T) * p.H * n_split * 2;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    if (!ok[i]) continue;
    const i64 slot = (static_cast<i64>(tr[i]) * p.H + h) * n_split + sp;
    if (qq == 0) {
      p.partial[slot * 2] = m[i];
      p.partial[slot * 2 + 1] = l[i];
    }
    float* dst = p.partial + pacc_base + slot * kAttnD;
#pragma unroll
    for (int n = 0; n < kAttnD / 8; ++n)
      *reinterpret_cast<float2*>(dst + n * 8 + 2 * qq) = make_float2(o[n][2 * i], o[n][2 * i + 1]);
  }
}

// sm_80 or newer (mma.sync m16n8k16, ldmatrix): per device, queried once.
bool device_has_mma16816() {
  static thread_local int cached[32] = {};  // 0 unknown, 1 no, 2 yes
  int dev = 0;
  DOLI_CUDA_CHECK(cudaGetDevice(&dev));
  if (dev < 0 || dev >= 32) return false;
  if (!cached[dev]) {
    int major = 0;
    DOLI_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    cached[dev] = major >= 8 ? 2 : 1;
  }
  return cached[dev] == 2;
}

// Shared memory above the 48 KB default needs a per-kernel, per-device opt-in.
template <KvType KT, int G>
void launch_flash(dim3 grid, const AttnParams& p, int n_split, int split_len, cudaStream_t s) {
  constexpr std::size_t smem = sizeof(FlashSmem<G>);
  static thread_local unsigned done_for = 0;
  int dev = 0;
  DOLI_CUDA_CHECK(cudaGetDevice(&dev));
  if (!(done_for & (1u << dev))) {
    DOLI_CUDA_CHECK(cudaFuncSetAttribute(attention_flash_kernel<KT, G>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         static_cast<int>(smem)));
    done_for |= 1u << dev;
  }
  attention_flash_kernel<KT, G><<<grid, G * kWarp, smem, s>>>(p, n_split, split_len);
}

int attention_splits(i64 T, int H, i64 n_keys) {
  i64 n = (n_keys + kKeysPerSplit - 1) / kKeysPerSplit;
  const i64 cap = std::max<i64>(1, kMaxAttnBlocks / (T * H));
  return static_cast<int>(std::max<i64>(1, std::min(n, cap)));
}

// ---------------------------------------------------------------------------
// MoE routing
// ---------------------------------------------------------------------------

constexpr int kMaxExperts = 256;

// Block per token; blockDim = n_expert rounded up to a warp multiple.
__global__ void router_topk_kernel(const float* logits, const float* bias, int n_expert, int k,
                                   float scale, int* sel, float* wsel, RouterTap tap) {
  const int t = static_cast<int>(blockIdx.x);
  const int e = static_cast<int>(threadIdx.x);
  const int lane = e % kWarp, warp = e / kWarp;
  __shared__ float prob[kMaxExperts];
  __shared__ float wkey[kWarp];
  __shared__ int widx[kWarp];
  __shared__ int chosen[kMaxExperts];
  float key = -INFINITY;
  if (e < n_expert) {
    const float pr = sigmoidf(logits[static_cast<i64>(t) * n_expert + e]);
    prob[e] = pr;
    key = pr + (bias ? bias[e] : 0.0f);
  }
  const int n_warps = static_cast<int>(blockDim.x) / kWarp;
  for (int r = 0; r < k; ++r) {
    // Arg-max with the lowest index on ties.
    float bk = key;
    int bi = e < n_expert ? e : INT_MAX;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ok = __shfl_xor_sync(0xffffffffu, bk, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ok > bk || (ok == bk && oi < bi)) {
        bk = ok;
        bi = oi;
      }
    }
    if (lane == 0) {
      wkey[warp] = bk;
      widx[warp] = bi;
    }
    __syncthreads();
    if (e == 0) {
      float best = wkey[0];
      int bidx = widx[0];
      for (int w = 1; w < n_warps; ++w) {
        if (wkey[w] > best || (wkey[w] == best && widx[w] < bidx)) {
          best = wkey[w];
          bidx = widx[w];
        }
      }
      chosen[r] = bidx;
    }
    __syncthreads();
    if (e == chosen[r]) key = -INFINITY;
  }
  if (e == 0) {
    float sum = 0.0f;
    for (int r = 0; r < k; ++r) sum += prob[chosen[r]];
    for (int r = 0; r < k; ++r) {
      sel[t * k + r] = chosen[r];
      wsel[t * k + r] = prob[chosen[r]] / (sum + 1e-20f) * scale;
      if (tap.ids) {
        tap.ids[t * tap.row_stride + r] = static_cast<std::uint8_t>(chosen[r]);
        tap.gate[t * tap.row_stride + r] = __half_as_ushort(__float2half(wsel[t * k + r]));
      }
    }
  }
  if (tap.entropy) {
    // Entropy of p_e = prob_e / sum(prob).
    const float pe = e < n_expert ? prob[e] : 0.0f;
    const float total = block_sum(pe);
    const float q = pe / total;
    const float h = block_sum(q > 0.0f ? -q * logf(q) : 0.0f);
    if (e == 0) tap.entropy[t * tap.entropy_stride] = __half_as_ushort(__float2half(h));
  }
}

__global__ void stamp_kernel(std::uint64_t* dst) {
  std::uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  *dst = t;
}

__global__ void row_norms_kernel(const float* a, const float* b, int n, float* out,
                                 i64 out_stride) {
  const i64 t = blockIdx.x;
  const float* ar = a + t * n;
  const float* br = b ? b + t * n : nullptr;
  float ss = 0.0f;
  for (int i = static_cast<int>(threadIdx.x); i < n; i += static_cast<int>(blockDim.x)) {
    const float v = br ? ar[i] - br[i] : ar[i];
    ss += v * v;
  }
  ss = block_sum(ss);
  if (threadIdx.x == 0) out[t * out_stride] = sqrtf(ss);
}

// Stable counting sort of the (token, expert) pairs by expert, one block:
// warp w counts its contiguous segment of pairs into hist[w][.], an
// exclusive scan over warps gives each warp's start within every expert, then
// each warp scatters its segment in rounds of 32 pairs, ranking equal experts
// within a round with __match_any_sync. Pairs keep their order within an
// expert (warp order, then lane order).
constexpr int kSortWarps = 32;

__global__ void __launch_bounds__(kSortWarps* kWarp)
    moe_sort_kernel(const int* sel, int n_pairs, int k, int n_expert, MoeSortOut o) {
  constexpr int NT = kSortWarps * kWarp;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid % kWarp, warp = tid / kWarp;
  __shared__ int hist[kSortWarps][kMaxExperts];
  __shared__ int cnt[kMaxExperts], off[kMaxExperts], tile0[kMaxExperts];
  for (int i = tid; i < kSortWarps * kMaxExperts; i += NT) (&hist[0][0])[i] = 0;
  __syncthreads();
  const int seg = (n_pairs + kSortWarps - 1) / kSortWarps;
  const int a = min(warp * seg, n_pairs), b = min(a + seg, n_pairs);
  for (int p = a + lane; p < b; p += kWarp) atomicAdd(&hist[warp][sel[p]], 1);
  __syncthreads();
  if (tid < n_expert) {
    int c = 0;
    for (int w = 0; w < kSortWarps; ++w) {
      const int v = hist[w][tid];
      hist[w][tid] = c;
      c += v;
    }
    cnt[tid] = c;
  }
  __syncthreads();
  if (tid == 0) {
    int sum = 0, nt = 0;
    for (int e = 0; e < n_expert; ++e) {
      off[e] = sum;
      sum += cnt[e];
      tile0[e] = nt;
      nt += (cnt[e] + kMoeTileRows - 1) / kMoeTileRows;
    }
    *o.n_tiles = nt;
  }
  __syncthreads();
  if (tid < n_expert) {
    o.counts[tid] = cnt[tid];
    o.offsets[tid] = off[tid];
    int t = tile0[tid];
    for (int m0 = 0; m0 < cnt[tid]; m0 += kMoeTileRows, ++t) {
      o.tile_expert[t] = tid;
      o.tile_row[t] = m0;
    }
  }
  const unsigned below = (1u << lane) - 1u;
  for (int base = a; base < b; base += kWarp) {
    const int p = base + lane;
    const bool valid = p < b;
    const int e = valid ? sel[p] : -1 - lane;  // invalid lanes match nobody
    const unsigned same = __match_any_sync(0xffffffffu, e);
    if (valid) {
      const int i = off[e] + hist[warp][e] + __popc(same & below);
      o.sorted_expert[i] = e;
      o.x_rows[i] = p / k;
      o.pos_of_pair[p] = i;
    }
    __syncwarp();
    if (valid && (same >> lane) == 1u) hist[warp][e] += __popc(same);  // last lane of the group
    __syncwarp();
  }
}

__global__ void situ_kernel(const float* gu, i64 n, int FF, const int* sorted_expert,
                            const float* scale, float beta, float lb, float* act) {
  const i64 idx = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n * FF) return;
  const i64 i = idx / FF;
  const int f = static_cast<int>(idx % FF);
  const float s = scale ? scale[sorted_expert[i]] : 1.0f;
  const float g = gu[i * 2 * FF + f] * s;
  float u = gu[i * 2 * FF + FF + f] * s;
  if (lb > 0.0f) u = lb * tanhf(u / lb);
  act[idx] = beta * tanhf(g / beta) * sigmoidf(g) * u;
}

__global__ void moe_combine_kernel(const float* y, const int* pos_of_pair, const int* sel,
                                   const float* wsel, const float* down_scale, i64 T, int k, int E,
                                   float* out) {
  const i64 idx = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= T * E) return;
  const i64 t = idx / E;
  const int d = static_cast<int>(idx % E);
  float acc = 0.0f;
  for (int j = 0; j < k; ++j) {
    const i64 pr = t * k + j;
    const float w = wsel[pr] * (down_scale ? down_scale[sel[pr]] : 1.0f);
    const float yk = y[static_cast<i64>(pos_of_pair[pr]) * E + d] * w;
    acc += yk;
  }
  out[idx] = acc;
}

// ---------------------------------------------------------------------------
// Drafter
// ---------------------------------------------------------------------------

__global__ void feature_mix_kernel(const float* feats, int n_feat, int E, const float* mix,
                                   const float* norm, float eps, float* out) {
  const int t = static_cast<int>(blockIdx.x);
  const float* f = feats + static_cast<i64>(t) * n_feat * E;
  float* o = out + static_cast<i64>(t) * E;
  float ss = 0.0f;
  for (int e = static_cast<int>(threadIdx.x); e < E; e += static_cast<int>(blockDim.x)) {
    float acc = 0.0f;
    for (int k = 0; k < n_feat; ++k) acc += mix[k] * f[k * E + e];
    o[e] = acc;
    ss += acc * acc;
  }
  ss = block_sum(ss);
  const float scale = 1.0f / sqrtf(ss / static_cast<float>(E) + eps);
  for (int e = static_cast<int>(threadIdx.x); e < E; e += static_cast<int>(blockDim.x))
    o[e] = o[e] * scale * norm[e];
}

// Block per (token, head); blockDim = D / 2 (one thread per rotated pair).
__global__ void head_norm_rope_kernel(float* x, int n_heads, int D, const float* norm, float eps,
                                      i64 p0, float rope_base) {
  const int t = static_cast<int>(blockIdx.x), h = static_cast<int>(blockIdx.y);
  const int i = static_cast<int>(threadIdx.x), half = D / 2;
  float* v = x + (static_cast<i64>(t) * n_heads + h) * D;
  float a = v[i], b = v[i + half];
  if (norm) {
    const float ss = block_sum(a * a + b * b);
    const float sc = 1.0f / sqrtf(ss / static_cast<float>(D) + eps);
    a = a * sc * norm[i];
    b = b * sc * norm[i + half];
  }
  const float theta = static_cast<float>(p0 + t) *
                      powf(rope_base, -2.0f * static_cast<float>(i) / static_cast<float>(D));
  float sn, cs;
  sincosf(theta, &sn, &cs);
  v[i] = a * cs - b * sn;
  v[i + half] = a * sn + b * cs;
}

__global__ void silu_mul_kernel(float* g, const float* u, i64 n) {
  const i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) g[i] = g[i] / (1.0f + expf(-g[i])) * u[i];
}

__global__ void gather_row_kernel(const char* data, std::size_t row_stride, int n, bool bf16,
                                  const int* row, float* out) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= n) return;
  const char* r = data + static_cast<std::size_t>(*row) * row_stride;
  out[i] = bf16 ? q::bf2f(reinterpret_cast<const std::uint16_t*>(r)[i])
                : reinterpret_cast<const float*>(r)[i];
}

__global__ void markov_update_kernel(const float* j, const float* bias, float* state, float* markov,
                                     int R) {
  const int r = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (r >= R) return;
  const float gate = sigmoidf(j[r] + bias[r]);
  const float cand = tanhf(j[R + r] + bias[R + r]);
  state[r] = cand + gate * (state[r] - cand);
  markov[r] = tanhf(j[2 * R + r] + bias[2 * R + r]);
}

__global__ void markov_logits_kernel(const float* base, float* bias, const float* b2, int V,
                                     float cap, int* token) {
  const int tid = static_cast<int>(threadIdx.x), nt = static_cast<int>(blockDim.x);
  float bv = -INFINITY;
  int bi = INT_MAX;
  for (int i = tid; i < V; i += nt) {
    float v = base[i] + bias[i] + (b2 ? b2[i] : 0.0f);
    if (cap > 0.0f) v = cap * tanhf(v / cap);
    bias[i] = v;
    if (v > bv || (v == bv && i < bi)) {
      bv = v;
      bi = i;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov;
      bi = oi;
    }
  }
  __shared__ float sv[32];
  __shared__ int si[32];
  const int lane = tid % kWarp, warp = tid / kWarp;
  if (lane == 0) {
    sv[warp] = bv;
    si[warp] = bi;
  }
  __syncthreads();
  if (tid == 0) {
    for (int w = 1; w < nt / kWarp; ++w) {
      if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) {
        bv = sv[w];
        bi = si[w];
      }
    }
    *token = bi;
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// Host wrappers
// ---------------------------------------------------------------------------

void rms_norm(const float* x, i64 x_stride, const float* w, float* y, i64 y_stride, i64 rows, i64 n,
              float eps, cudaStream_t s) {
  if (rows <= 0) return;
  rms_norm_kernel<<<static_cast<unsigned>(rows), 256, 0, s>>>(x, x_stride, w, y, y_stride,
                                                              static_cast<int>(n), eps);
  check_launch();
}

void depth_mix(const MixStates& states, i64 T, i64 E, const float* query, int n_q, float* out,
               cudaStream_t s) {
  if (states.n <= 0 || states.n > kMaxMixStates) throw std::invalid_argument("depth_mix: states");
  if (E % 4 != 0) throw std::invalid_argument("depth_mix: width not a multiple of 4");
  // One float4 per thread where possible (E = 2304: 576 threads).
  const int nt = static_cast<int>(std::min<i64>(1024, ((E / 4 + kWarp - 1) / kWarp) * kWarp));
  depth_mix_kernel<<<static_cast<unsigned>(T * n_q), static_cast<unsigned>(nt), 0, s>>>(
      states, static_cast<int>(E), query, n_q, out);
  check_launch();
}

void control_update(float* cur, i64 cur_stride, const float* msg, i64 msg_stride, const float* gain,
                    const float* forget, i64 T, i64 E, cudaStream_t s) {
  const i64 n = T * E;
  control_update_kernel<<<blocks_for(n, 256), 256, 0, s>>>(cur, cur_stride, msg, msg_stride, gain,
                                                           forget, static_cast<int>(E), n);
  check_launch();
}

bool loop_control_fusable(const Weight& down, const Weight& gain, const Weight& forget, i64 T,
                          i64 E, const float* cur, i64 cur_stride, const float* msg,
                          i64 msg_stride) {
  using gguf::GgmlType;
  const i64 rank = down.n_out;
  auto a16 = [](const void* q) { return reinterpret_cast<std::uintptr_t>(q) % 16 == 0; };
  return T <= kCtlMaxTokens && E % 4 == 0 && cur_stride % 4 == 0 && msg_stride % 4 == 0 &&
         a16(cur) && a16(msg) && a16(down.data) && down.type == GgmlType::F32 &&
         gain.type == GgmlType::F32 && forget.type == GgmlType::F32 && down.n_in == 2 * E &&
         gain.n_in == rank && forget.n_in == rank && gain.n_out == E && forget.n_out == E &&
         rank <= kCtlMaxRank && down.row_stride % 16 == 0;
}

void loop_control(float* cur, i64 cur_stride, const float* msg, i64 msg_stride, const Weight& down,
                  const Weight& gain, const Weight& forget, i64 T, i64 E, float eps, float* dctl,
                  cudaStream_t s) {
  if (!loop_control_fusable(down, gain, forget, T, E, cur, cur_stride, msg, msg_stride))
    throw std::invalid_argument("loop_control: unsupported shapes or weight types");
  const int rank = static_cast<int>(down.n_out);
  control_down_kernel<<<dim3(static_cast<unsigned>(rank), static_cast<unsigned>(T)), 256, 0, s>>>(
      cur, cur_stride, msg, msg_stride, static_cast<const float*>(down.data), down.row_stride,
      static_cast<int>(E), eps, dctl, rank);
  check_launch();
  constexpr int kRowsPerBlock = 8;
  control_up_kernel<<<blocks_for(E, kRowsPerBlock), kRowsPerBlock * kWarp, 0, s>>>(
      cur, cur_stride, msg, msg_stride, static_cast<const float*>(gain.data), gain.row_stride,
      static_cast<const float*>(forget.data), forget.row_stride, dctl, rank, static_cast<int>(E),
      static_cast<int>(T));
  check_launch();
}

void short_conv(float* x, i64 C, i64 T, const float* w, int K, const float* dyn, int n_heads,
                float* state, cudaStream_t s, float* hist, int hist_len) {
  if (K < 2 || K > kMaxConv - 1) throw std::invalid_argument("short_conv: kernel size");
  if (hist && hist_len < K - 1 + T) throw std::invalid_argument("short_conv: history too short");
  if (T > kConvSerialRows) {
    short_conv_tiled_kernel<<<blocks_for(C, kConvChans), kConvThreads, 0, s>>>(
        x, static_cast<int>(C), static_cast<int>(T), w, K, dyn, n_heads, state, hist, hist_len);
  } else {
    short_conv_kernel<<<blocks_for(C, 128), 128, 0, s>>>(
        x, static_cast<int>(C), static_cast<int>(T), w, K, dyn, n_heads, state, hist, hist_len);
  }
  check_launch();
}

void conv_rollback(float* state, const float* hist, i64 n_channels, int K, int hist_len, int keep,
                   cudaStream_t s) {
  if (keep < 0 || keep + K - 1 > hist_len) throw std::invalid_argument("conv_rollback: keep");
  conv_rollback_kernel<<<blocks_for(n_channels * (K - 1), 256), 256, 0, s>>>(
      state, hist, n_channels, K - 1, hist_len, keep);
  check_launch();
}

void attn_prep(const PrepParams& p, cudaStream_t s) {
  if (p.D > 1024 || p.D % kWarp != 0 || p.n_rel > p.D)
    throw std::invalid_argument("attn_prep: head size");
  const dim3 grid(static_cast<unsigned>(p.T), static_cast<unsigned>(2 * p.H + 2 * p.Hkv));
  attn_prep_kernel<<<grid, static_cast<unsigned>(p.D), 0, s>>>(p);
  check_launch();
}

std::size_t kv_row_bytes(KvType t, i64 n) {
  return t == KvType::F16 ? static_cast<std::size_t>(n) * 2 : static_cast<std::size_t>(n / 32) * 34;
}

void kv_store(const float* k, const float* v, i64 T, i64 n, const KvBlocks& cache, i64 p0,
              cudaStream_t s, const i64* p0_dev) {
  if (cache.block_rows <= 0 || cache.cap <= 0) throw std::invalid_argument("kv_store: cache");
  if (cache.type == KvType::F16) {
    kv_store_f16_kernel<<<blocks_for(T * n, 256), 256, 0, s>>>(
        k, v, static_cast<int>(T), static_cast<int>(n), cache, p0, p0_dev);
  } else {
    if (n % 32) throw std::invalid_argument("kv_store: row not a multiple of 32");
    const i64 warps = T * (n / 32) * 2;
    kv_store_q8_kernel<<<blocks_for(warps * kWarp, 256), 256, 0, s>>>(
        k, v, static_cast<int>(T), static_cast<int>(n), cache, p0, p0_dev);
  }
  check_launch();
}

// Decode kernel: 64 to kDecKeys keys per split, shorter splits while the
// launch has fewer than kDecMinBlocks blocks (short and local windows).
constexpr i64 kDecMinBlocks = 256;
int decode_splits(i64 T, int Hkv, i64 n_keys) {
  const i64 lo = (n_keys + kDecKeys - 1) / kDecKeys;
  const i64 hi = (n_keys + 63) / 64;
  const i64 want = (kDecMinBlocks + T * Hkv - 1) / (T * Hkv);
  return static_cast<int>(std::max<i64>(1, std::max(lo, std::min(hi, want))));
}

std::size_t attention_scratch_floats(i64 T, int H, int D, i64 n_keys) {
  // The larger of the two split rules (decode splits bounded with Hkv = 1).
  const i64 dec_cap = std::max<i64>(1, kMaxAttnBlocks / (T * H));  // as attention() requires
  const int n_split = std::max<int>(attention_splits(T, H, n_keys),
                                    static_cast<int>(std::min<i64>(decode_splits(T, 1, n_keys), dec_cap)));
  // Per split: max, sum, the D accumulators, and the entropy sum.
  return static_cast<std::size_t>(T * H * n_split) * static_cast<std::size_t>(D + 3);
}

void attention(const AttnParams& p, cudaStream_t s) {
  if (p.D != kAttnD) throw std::invalid_argument("attention: head size must be 128");
  if (p.extent > kMaxExtent || p.n_rel > kMaxRel || p.H % p.Hkv)
    throw std::invalid_argument("attention: unsupported shape");
  if (p.T <= 0) return;
  if (p.p0_dev && p.max_keys <= 0) throw std::invalid_argument("attention: p0_dev needs max_keys");
  const i64 last = p.p0_dev ? p.max_keys : p.p0 + p.T;
  const i64 n_keys = p.swa ? std::min(p.n_swa + (p.block ? p.T - 1 : 0), last) : last;
  // Prefill chunks: tiled tensor-core kernel (no telemetry, no drafter blocks).
  // Chunks of kFlashOneSplitRows or more fill the device without splitting
  // the keys; the kernel then writes the output itself (no combine step).
  const bool flash = p.T >= kFlashMinRows && !p.block && !p.entropy && p.zero_sink &&
                     (p.rel_bias == nullptr || p.n_rel <= 16) && p.H / p.Hkv <= 3;
  const int dec_split = decode_splits(p.T, p.Hkv, n_keys);
  const bool decode = !flash && !p.block &&
                      (p.rel_bias == nullptr || p.n_rel <= 16) &&
                      (n_keys + dec_split - 1) / dec_split <= kDecKeys &&
                      p.T * p.H * dec_split <= kMaxAttnBlocks;
  const int n_split = flash && p.T >= kFlashOneSplitRows ? 1
                      : decode                           ? dec_split
                                                         : attention_splits(p.T, p.H, n_keys);
  // Decode graphs launch for max_keys; the kernels size splits from the live position.
  const int split_len = decode && p.p0_dev ? 0 : static_cast<int>((n_keys + n_split - 1) / n_split);
  if (attention_scratch_floats(p.T, p.H, p.D, n_keys) > p.partial_floats)
    throw std::invalid_argument("attention: scratch too small");
  const dim3 grid(static_cast<unsigned>(p.Hkv), static_cast<unsigned>(p.T),
                  static_cast<unsigned>(n_split));
  if (p.kv.block_rows <= 0) throw std::invalid_argument("attention: cache");
  const int group = p.H / p.Hkv;
  auto launch = [&]<int G>() {
    if constexpr (G <= 3) {  // shared memory of the tiled kernel fits 3 heads per block
    if (flash) {
      const dim3 fgrid(static_cast<unsigned>(p.Hkv),
                       static_cast<unsigned>((p.T + kFlashRows - 1) / kFlashRows),
                       static_cast<unsigned>(n_split));
      if (device_has_mma16816()) {
        const dim3 g2(static_cast<unsigned>(p.Hkv),
                      static_cast<unsigned>((p.T + kFa2Tok - 1) / kFa2Tok),
                      static_cast<unsigned>(n_split));
        if (p.kv.type == KvType::F16) {
          attention_fa2_kernel<KvType::F16, G><<<g2, G * 2 * kWarp, 0, s>>>(p, n_split, split_len);
        } else {
          attention_fa2_kernel<KvType::Q8_0, G><<<g2, G * 2 * kWarp, 0, s>>>(p, n_split, split_len);
        }
      } else if (p.kv.type == KvType::F16) {
        launch_flash<KvType::F16, G>(fgrid, p, n_split, split_len, s);
      } else {
        launch_flash<KvType::Q8_0, G>(fgrid, p, n_split, split_len, s);
      }
      return;
    }
    }
    const unsigned th = kAttnWarps * kWarp;
    if (decode) {
      const unsigned dt = kDecWarps * kWarp;
      if (p.kv.type == KvType::F16) {
        if (p.entropy) {
          attention_decode_kernel<KvType::F16, G, true><<<grid, dt, 0, s>>>(p, n_split, split_len);
        } else {
          attention_decode_kernel<KvType::F16, G, false><<<grid, dt, 0, s>>>(p, n_split, split_len);
        }
      } else if (p.entropy) {
        attention_decode_kernel<KvType::Q8_0, G, true><<<grid, dt, 0, s>>>(p, n_split, split_len);
      } else {
        attention_decode_kernel<KvType::Q8_0, G, false><<<grid, dt, 0, s>>>(p, n_split, split_len);
      }
      return;
    }
    if (p.kv.type == KvType::F16) {
      if (p.entropy) {
        attention_kernel<KvType::F16, G, true><<<grid, th, 0, s>>>(p, n_split, split_len);
      } else {
        attention_kernel<KvType::F16, G, false><<<grid, th, 0, s>>>(p, n_split, split_len);
      }
    } else {
      if (p.entropy) {
        attention_kernel<KvType::Q8_0, G, true><<<grid, th, 0, s>>>(p, n_split, split_len);
      } else {
        attention_kernel<KvType::Q8_0, G, false><<<grid, th, 0, s>>>(p, n_split, split_len);
      }
    }
  };
  switch (group) {
    case 1:
      launch.template operator()<1>();
      break;
    case 2:
      launch.template operator()<2>();
      break;
    case 3:
      launch.template operator()<3>();
      break;
    case 4:
      launch.template operator()<4>();
      break;
    default:
      throw std::invalid_argument("attention: query heads per KV head must be 1-4");
  }
  check_launch();
  if (flash && n_split == 1) return;
  const dim3 cgrid(static_cast<unsigned>(p.H), static_cast<unsigned>(p.T));
  if (p.entropy) {
    attention_combine_kernel<true><<<cgrid, kAttnD * kCombineGroups, 0, s>>>(p, n_split, split_len);
  } else {
    attention_combine_kernel<false>
        <<<cgrid, kAttnD * kCombineGroups, 0, s>>>(p, n_split, split_len);
  }
  check_launch();
}

void attention_probs(const AttnParams& p, float* out, i64 key_stride, cudaStream_t s) {
  if (p.D % 16 || p.H % p.Hkv) throw std::invalid_argument("attention_probs: shape");
  if (p.T <= 0) return;
  const dim3 grid(static_cast<unsigned>(p.H), static_cast<unsigned>(p.T));
  if (p.kv.type == KvType::F16) {
    attention_probs_kernel<KvType::F16><<<grid, 256, 0, s>>>(p, out, key_stride);
  } else {
    attention_probs_kernel<KvType::Q8_0><<<grid, 256, 0, s>>>(p, out, key_stride);
  }
  check_launch();
}

void sigmoid_gate(float* x, const float* gate, i64 n, cudaStream_t s) {
  sigmoid_gate_kernel<<<blocks_for(n, 256), 256, 0, s>>>(x, gate, n);
  check_launch();
}

void add(const float* a, const float* b, float* out, i64 n, cudaStream_t s) {
  add_kernel<<<blocks_for(n, 256), 256, 0, s>>>(a, b, out, n);
  check_launch();
}

void softcap(float* x, i64 n, float cap, cudaStream_t s) {
  softcap_kernel<<<blocks_for(n, 256), 256, 0, s>>>(x, n, cap);
  check_launch();
}

void top_k_logprobs(const float* logits, i64 n, int k, int* ids, float* logprobs, cudaStream_t s) {
  top_k_logprobs_rows(logits, 1, n, n, k, ids, logprobs, k, s);
}

void top_k_logprobs_rows(const float* logits, i64 rows, i64 stride, i64 n, int k, int* ids,
                         float* logprobs, int out_stride, cudaStream_t s) {
  if (k < 1 || k > kMaxTopK || out_stride < k) throw std::invalid_argument("top_k_logprobs: k");
  if (rows <= 0) return;
  top_k_kernel<<<static_cast<unsigned>(rows), 1024, 0, s>>>(logits, stride, static_cast<int>(n), k,
                                                            ids, logprobs, out_stride);
  check_launch();
}

void router_topk(const float* logits, const float* bias, i64 T, int n_expert, int k, float scale,
                 int* sel, float* wsel, cudaStream_t s, const RouterTap* tap) {
  if (n_expert > kMaxExperts || k > n_expert) throw std::invalid_argument("router_topk: shape");
  const int threads = (n_expert + kWarp - 1) / kWarp * kWarp;
  router_topk_kernel<<<static_cast<unsigned>(T), static_cast<unsigned>(threads), 0, s>>>(
      logits, bias, n_expert, k, scale, sel, wsel, tap ? *tap : RouterTap{});
  check_launch();
}

void stamp(std::uint64_t* dst, cudaStream_t s) {
  stamp_kernel<<<1, 1, 0, s>>>(dst);
  check_launch();
}

void row_norms(const float* x, i64 T, i64 n, float* out, i64 out_stride, cudaStream_t s) {
  if (T <= 0) return;
  row_norms_kernel<<<static_cast<unsigned>(T), 256, 0, s>>>(x, nullptr, static_cast<int>(n), out,
                                                            out_stride);
  check_launch();
}

void diff_norms(const float* a, const float* b, i64 T, i64 n, float* out, i64 out_stride,
                cudaStream_t s) {
  if (T <= 0) return;
  row_norms_kernel<<<static_cast<unsigned>(T), 256, 0, s>>>(a, b, static_cast<int>(n), out,
                                                            out_stride);
  check_launch();
}

void moe_sort(const int* sel, i64 T, int k, int n_expert, const MoeSortOut& out, cudaStream_t s) {
  if (n_expert > kMaxExperts) throw std::invalid_argument("moe_sort: too many experts");
  const int n_pairs = static_cast<int>(T * k);
  moe_sort_kernel<<<1, kSortWarps * kWarp, 0, s>>>(sel, n_pairs, k, n_expert, out);
  check_launch();
}

MoeRows moe_rows(const MoeSortOut& o, i64 T, int k, int n_expert) {
  MoeRows r;
  r.sorted_expert = o.sorted_expert;
  r.x_rows = o.x_rows;
  r.offsets = o.offsets;
  r.counts = o.counts;
  r.tile_expert = o.tile_expert;
  r.tile_row = o.tile_row;
  r.n_tiles = o.n_tiles;
  r.n_rows = static_cast<int>(T * k);
  r.n_expert = n_expert;
  return r;
}

void situ(const float* gu, i64 n, i64 FF, const int* sorted_expert, const float* scale, float beta,
          float linear_beta, float* act, cudaStream_t s) {
  situ_kernel<<<blocks_for(n * FF, 256), 256, 0, s>>>(gu, n, static_cast<int>(FF), sorted_expert,
                                                      scale, beta, linear_beta, act);
  check_launch();
}

void moe_combine(const float* y_sorted, const int* pos_of_pair, const int* sel, const float* wsel,
                 const float* down_scale, i64 T, int k, i64 E, float* out, cudaStream_t s) {
  moe_combine_kernel<<<blocks_for(T * E, 256), 256, 0, s>>>(
      y_sorted, pos_of_pair, sel, wsel, down_scale, T, k, static_cast<int>(E), out);
  check_launch();
}

void feature_mix(const float* feats, i64 T, int n_feat, i64 E, const float* mix, const float* norm,
                 float eps, float* out, cudaStream_t s) {
  if (T <= 0) return;
  feature_mix_kernel<<<static_cast<unsigned>(T), 256, 0, s>>>(feats, n_feat, static_cast<int>(E),
                                                              mix, norm, eps, out);
  check_launch();
}

void head_norm_rope(float* x, i64 T, int n_heads, int D, const float* norm, float eps, i64 p0,
                    float rope_base, cudaStream_t s) {
  if (D % 64 != 0 || D > 2048) throw std::invalid_argument("head_norm_rope: head size");
  if (T <= 0) return;
  head_norm_rope_kernel<<<dim3(static_cast<unsigned>(T), static_cast<unsigned>(n_heads)),
                          static_cast<unsigned>(D / 2), 0, s>>>(x, n_heads, D, norm, eps, p0,
                                                                rope_base);
  check_launch();
}

void silu_mul(float* gate, const float* up, i64 n, cudaStream_t s) {
  silu_mul_kernel<<<blocks_for(n, 256), 256, 0, s>>>(gate, up, n);
  check_launch();
}

void gather_row(const Weight& w, const int* row, float* out, cudaStream_t s) {
  const bool bf16 = w.type == gguf::GgmlType::BF16;
  if (!bf16 && w.type != gguf::GgmlType::F32) throw std::invalid_argument("gather_row: type");
  gather_row_kernel<<<blocks_for(w.n_in, 256), 256, 0, s>>>(
      static_cast<const char*>(w.data), w.row_stride, static_cast<int>(w.n_in), bf16, row, out);
  check_launch();
}

void markov_update(const float* j, const float* bias, float* state, float* markov, int R,
                   cudaStream_t s) {
  markov_update_kernel<<<blocks_for(R, 256), 256, 0, s>>>(j, bias, state, markov, R);
  check_launch();
}

void markov_logits(const float* base, float* bias, const float* b2, i64 V, float cap, int* token,
                   cudaStream_t s) {
  markov_logits_kernel<<<1, 1024, 0, s>>>(base, bias, b2, static_cast<int>(V), cap, token);
  check_launch();
}

}  // namespace doli::cuda
