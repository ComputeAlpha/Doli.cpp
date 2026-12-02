// Element-wise, normalisation, attention and MoE-routing kernels.

#include <algorithm>
#include <climits>
#include <cmath>
#include <stdexcept>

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
__global__ void top_k_kernel(const float* x, int n, int k, int* ids, float* logprobs) {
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

__global__ void depth_mix_kernel(MixStates st, int E, const float* query, int n_q, float* out) {
  const int t = static_cast<int>(blockIdx.x) / n_q;
  const int q = static_cast<int>(blockIdx.x) % n_q;
  const float* qv = query + static_cast<i64>(q) * E;
  __shared__ float p[kMaxMixStates];
  for (int s = 0; s < st.n; ++s) {
    const float* sv = st.p[s] + static_cast<i64>(t) * E;
    float d = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < E; i += static_cast<int>(blockDim.x))
      d += sv[i] * qv[i];
    d = block_sum(d);
    if (threadIdx.x == 0) p[s] = d * (1.0f / sqrtf(static_cast<float>(E)));
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float mx = -INFINITY;
    for (int s = 0; s < st.n; ++s) mx = fmaxf(mx, p[s]);
    float sum = 0.0f;
    for (int s = 0; s < st.n; ++s) {
      p[s] = expf(p[s] - mx);
      sum += p[s];
    }
    for (int s = 0; s < st.n; ++s) p[s] /= sum;
  }
  __syncthreads();
  float* o = out + (static_cast<i64>(t) * n_q + q) * E;
  for (int i = static_cast<int>(threadIdx.x); i < E; i += static_cast<int>(blockDim.x)) {
    float acc = 0.0f;
    for (int s = 0; s < st.n; ++s) acc += p[s] * st.p[s][static_cast<i64>(t) * E + i];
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

// ---------------------------------------------------------------------------
// Short convolution
// ---------------------------------------------------------------------------

constexpr int kMaxConv = 8;

__global__ void short_conv_kernel(float* x, int C, int T, const float* w, int K, const float* dyn,
                                  int n_heads, float* state) {
  const int ch = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (ch >= C) return;
  const int H = K - 1;
  float win[kMaxConv];  // win[0..H) history (oldest first), win[H] current
  for (int h = 0; h < H; ++h) win[h] = state[ch * H + h];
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
constexpr int kKeysPerSplit = 128;  // one 32-key batch per warp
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
template <KvType KT, int G>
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

  const i64 pos = (p.p0_dev ? *p.p0_dev : p.p0) + t;
  const i64 j0 = p.swa ? max(static_cast<i64>(0), pos - p.n_swa + 1) : 0;
  const i64 ja = j0 + static_cast<i64>(sp) * split_len;
  const i64 jb = min(ja + split_len, pos + 1);
  const i64 pacc_base = static_cast<i64>(p.T) * p.H * n_split * 2;

  if (ja >= jb) return;  // past the current position: the combine step skips it

  __shared__ __align__(16) float q_s[G][kAttnD];
  __shared__ float r_s[G][kMaxRel];
  __shared__ float sink_s[G];
  __shared__ float bias_s[G][kMaxExtent];
#pragma unroll
  for (int g = 0; g < G; ++g) {
    q_s[g][tid] = p.q[(static_cast<i64>(t) * p.H + h0 + g) * p.D + tid];
    if (tid < p.n_rel) r_s[g][tid] = p.r[(static_cast<i64>(t) * p.H + h0 + g) * p.n_rel + tid];
    if (tid == 0) sink_s[g] = p.sinks[static_cast<i64>(t) * p.H + h0 + g];
  }
  __syncthreads();
  // Bias for the distances of this split that are inside the table.
  const i64 dlo = pos - (jb - 1);
  const i64 dhi = min(pos - ja, p.extent - 1);
  const int nb = static_cast<int>(max(static_cast<i64>(0), dhi - dlo + 1));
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
  const int ext = static_cast<int>(p.extent), idlo = static_cast<int>(dlo);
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

  float m[G], l[G];
  float4 acc[G];
#pragma unroll
  for (int g = 0; g < G; ++g) {
    m[g] = -INFINITY;
    l[g] = 0.0f;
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
          sv = part[g] * kq_scale + (dist < ext ? bias_s[g][dist - idlo] : -sink_s[g]);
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
      float local = 0.0f;
#pragma unroll
      for (int ps = 0; ps < kPasses; ++ps) {
        e[g][ps] = sc[g][ps] == -INFINITY ? 0.0f : expf(sc[g][ps] - m_new);
        local += e[g][ps];
      }
      l[g] = l[g] * c + warp_sum(sub == 0 ? local : 0.0f);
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
  __shared__ float wm[kAttnWarps][G], wl[kAttnWarps][G];
  __shared__ __align__(16) float wacc[kAttnWarps][G][kAttnD];
#pragma unroll
  for (int g = 0; g < G; ++g) {
    if (lane == 0) {
      wm[warp][g] = m[g];
      wl[warp][g] = l[g];
    }
    *reinterpret_cast<float4*>(&wacc[warp][g][lane * 4]) = acc[g];
  }
  __syncthreads();
#pragma unroll
  for (int g = 0; g < G; ++g) {
    float M = -INFINITY;
    for (int w = 0; w < kAttnWarps; ++w) M = fmaxf(M, wm[w][g]);
    float L = 0.0f, A = 0.0f;
    for (int w = 0; w < kAttnWarps; ++w) {
      if (wm[w][g] == -INFINITY) continue;
      const float f = expf(wm[w][g] - M);
      L += wl[w][g] * f;
      A += wacc[w][g][tid] * f;
    }
    const i64 slot = (static_cast<i64>(t) * p.H + h0 + g) * n_split + sp;
    if (tid == 0) {
      p.partial[slot * 2] = M;
      p.partial[slot * 2 + 1] = L;
    }
    p.partial[pacc_base + slot * kAttnD + tid] = A;
  }
}

// Merges the splits that hold keys for this token (the others were not
// written), adding the zero sink logit.
__global__ void attention_combine_kernel(AttnParams p, int n_split, int split_len) {
  const int h = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(threadIdx.x);
  const i64 pos = (p.p0_dev ? *p.p0_dev : p.p0) + t;
  const i64 j0 = p.swa ? max(static_cast<i64>(0), pos - p.n_swa + 1) : 0;
  const int used = static_cast<int>(min(static_cast<i64>(n_split), (pos - j0) / split_len + 1));
  const i64 base = (static_cast<i64>(t) * p.H + h) * n_split;
  const float* ml = p.partial + base * 2;
  const float* pacc = p.partial + static_cast<i64>(p.T) * p.H * n_split * 2 + base * kAttnD;
  float M = 0.0f;  // the sink logit
  for (int s = 0; s < used; ++s) M = fmaxf(M, ml[2 * s]);
  float L = expf(-M), A = 0.0f;
  for (int s = 0; s < used; ++s) {
    const float f = expf(ml[2 * s] - M);
    L += ml[2 * s + 1] * f;
    A += pacc[static_cast<i64>(s) * kAttnD + d] * f;
  }
  p.out[(static_cast<i64>(t) * p.H + h) * p.D + d] = A / L;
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
                                   float scale, int* sel, float* wsel) {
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
    }
  }
}

__global__ void moe_sort_kernel(const int* sel, int n_pairs, int k, int n_expert, MoeSortOut o) {
  const int e = static_cast<int>(threadIdx.x);
  __shared__ int cnt[kMaxExperts];
  __shared__ int off[kMaxExperts];
  if (e < n_expert) {
    int c = 0;
    for (int p = 0; p < n_pairs; ++p) c += sel[p] == e;
    cnt[e] = c;
  }
  __syncthreads();
  if (e == 0) {
    int s = 0, nt = 0;
    for (int i = 0; i < n_expert; ++i) {
      off[i] = s;
      s += cnt[i];
      for (int m0 = 0; m0 < cnt[i]; m0 += kMoeTileRows) {
        o.tile_expert[nt] = i;
        o.tile_row[nt] = m0;
        ++nt;
      }
    }
    *o.n_tiles = nt;
  }
  __syncthreads();
  if (e >= n_expert) return;
  o.counts[e] = cnt[e];
  o.offsets[e] = off[e];
  int i = off[e];
  for (int p = 0; p < n_pairs; ++p) {
    if (sel[p] != e) continue;
    o.sorted_expert[i] = e;
    o.x_rows[i] = p / k;
    o.pos_of_pair[p] = i;
    ++i;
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
  depth_mix_kernel<<<static_cast<unsigned>(T * n_q), 256, 0, s>>>(states, static_cast<int>(E),
                                                                  query, n_q, out);
  check_launch();
}

void control_update(float* cur, i64 cur_stride, const float* msg, i64 msg_stride, const float* gain,
                    const float* forget, i64 T, i64 E, cudaStream_t s) {
  const i64 n = T * E;
  control_update_kernel<<<blocks_for(n, 256), 256, 0, s>>>(cur, cur_stride, msg, msg_stride, gain,
                                                           forget, static_cast<int>(E), n);
  check_launch();
}

void short_conv(float* x, i64 C, i64 T, const float* w, int K, const float* dyn, int n_heads,
                float* state, cudaStream_t s) {
  if (K < 2 || K > kMaxConv - 1) throw std::invalid_argument("short_conv: kernel size");
  short_conv_kernel<<<blocks_for(C, 128), 128, 0, s>>>(x, static_cast<int>(C), static_cast<int>(T),
                                                       w, K, dyn, n_heads, state);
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

std::size_t attention_scratch_floats(i64 T, int H, int D, i64 n_keys) {
  const int n_split = attention_splits(T, H, n_keys);
  return static_cast<std::size_t>(T * H * n_split) * static_cast<std::size_t>(D + 2);
}

void attention(const AttnParams& p, cudaStream_t s) {
  if (p.D != kAttnD) throw std::invalid_argument("attention: head size must be 128");
  if (p.extent > kMaxExtent || p.n_rel > kMaxRel || p.H % p.Hkv)
    throw std::invalid_argument("attention: unsupported shape");
  if (p.T <= 0) return;
  if (p.p0_dev && p.max_keys <= 0) throw std::invalid_argument("attention: p0_dev needs max_keys");
  const i64 last = p.p0_dev ? p.max_keys : p.p0 + p.T;
  const i64 n_keys = p.swa ? std::min(p.n_swa, last) : last;
  const int n_split = attention_splits(p.T, p.H, n_keys);
  const int split_len = static_cast<int>((n_keys + n_split - 1) / n_split);
  if (attention_scratch_floats(p.T, p.H, p.D, n_keys) > p.partial_floats)
    throw std::invalid_argument("attention: scratch too small");
  const dim3 grid(static_cast<unsigned>(p.Hkv), static_cast<unsigned>(p.T),
                  static_cast<unsigned>(n_split));
  if (p.kv.block_rows <= 0) throw std::invalid_argument("attention: cache");
  const int group = p.H / p.Hkv;
  auto launch = [&]<int G>() {
    if (p.kv.type == KvType::F16) {
      attention_kernel<KvType::F16, G><<<grid, kAttnWarps * kWarp, 0, s>>>(p, n_split, split_len);
    } else {
      attention_kernel<KvType::Q8_0, G><<<grid, kAttnWarps * kWarp, 0, s>>>(p, n_split, split_len);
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
  attention_combine_kernel<<<dim3(static_cast<unsigned>(p.H), static_cast<unsigned>(p.T)), kAttnD,
                             0, s>>>(p, n_split, split_len);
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
  if (k < 1 || k > kMaxTopK) throw std::invalid_argument("top_k_logprobs: k");
  top_k_kernel<<<1, 1024, 0, s>>>(logits, static_cast<int>(n), k, ids, logprobs);
  check_launch();
}

void router_topk(const float* logits, const float* bias, i64 T, int n_expert, int k, float scale,
                 int* sel, float* wsel, cudaStream_t s) {
  if (n_expert > kMaxExperts || k > n_expert) throw std::invalid_argument("router_topk: shape");
  const int threads = (n_expert + kWarp - 1) / kWarp * kWarp;
  router_topk_kernel<<<static_cast<unsigned>(T), static_cast<unsigned>(threads), 0, s>>>(
      logits, bias, n_expert, k, scale, sel, wsel);
  check_launch();
}

void moe_sort(const int* sel, i64 T, int k, int n_expert, const MoeSortOut& out, cudaStream_t s) {
  if (n_expert > kMaxExperts) throw std::invalid_argument("moe_sort: too many experts");
  const int threads = (n_expert + kWarp - 1) / kWarp * kWarp;
  moe_sort_kernel<<<1, static_cast<unsigned>(threads), 0, s>>>(sel, static_cast<int>(T * k), k,
                                                               n_expert, out);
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

}  // namespace doli::cuda
