// Kernels for hybrid models (hybrid.h). Each mirrors one step of the Qwen4
// CPU reference (graph/qwen4/cpu_session.cpp) in the same order of
// operations where that is cheap; reductions run as trees, so results agree
// with the reference to float rounding, not bit for bit.

#include "backend/cuda/hybrid.h"

#include <stdexcept>

#include <cuda_fp16.h>

#include "backend/cuda/cuda_check.h"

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

// Exclusive prefix sum over the block; *total gets the block's sum.
__device__ int block_scan(int v, int* total) {
  __shared__ int sh[32];
  const int lane = static_cast<int>(threadIdx.x) % kWarp;
  const int warp = static_cast<int>(threadIdx.x) / kWarp;
  const int n_warps = static_cast<int>(blockDim.x) / kWarp;
  int x = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, x, o);
    if (lane >= o) x += y;
  }
  __syncthreads();
  if (lane == 31) sh[warp] = x;
  __syncthreads();
  if (warp == 0) {
    int w = lane < n_warps ? sh[lane] : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int y = __shfl_up_sync(0xffffffffu, w, o);
      if (lane >= o) w += y;
    }
    sh[lane] = w;  // inclusive per warp
  }
  __syncthreads();
  const int before = warp > 0 ? sh[warp - 1] : 0;
  *total = sh[n_warps - 1];
  return before + x - v;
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

// Rotates x[0..n_rot) (shared memory, NEOX pairs) to position p.
__device__ void rope_shared(float* x, i64 p, const RopeParams& r) {
  const int half = r.n_rot / 2;
  const int i = static_cast<int>(threadIdx.x);
  float c = 1.0f, sn = 0.0f;
  if (i < half) {
    float th = static_cast<float>(p);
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
                                float* state, float* out) {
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

// One block per value head, thread j holds row j of the transposed state
// (S[.][j]) in registers.
template <int D>
__global__ void __launch_bounds__(D) gdn_recurrence_kernel(const float* conv, i64 C,
                                                           const float* ba, i64 T, int hk, int hv,
                                                           const float* dt_bias, const float* a,
                                                           float* state, float* o) {
  const int h = blockIdx.x;
  const int j = threadIdx.x;
  const int g = h % hk;
  __shared__ float qs[D], ks[D];
  float s[D];
  float* st = state + (static_cast<i64>(h) * D + j) * D;
#pragma unroll
  for (int i = 0; i < D; ++i) s[i] = st[i];
  const float scale = 1.0f / sqrtf(static_cast<float>(D));
  const float bias = dt_bias[h], ah = a[h];
  for (i64 t = 0; t < T; ++t) {
    const float* row = conv + t * C;
    __syncthreads();
    qs[j] = row[static_cast<i64>(g) * D + j];
    ks[j] = row[static_cast<i64>(hk) * D + static_cast<i64>(g) * D + j];
    const float v = row[2 * static_cast<i64>(hk) * D + static_cast<i64>(h) * D + j];
    __syncthreads();
    const float beta = sigmoidf_(ba[t * 2 * hv + h]);
    const float decay = expf(softplusf_(ba[t * 2 * hv + hv + h] + bias) * ah);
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
#pragma unroll
  for (int i = 0; i < D; ++i) st[i] = s[i];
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

__global__ void store_f16_kernel(const float* src, i64 src_stride, i64 T, i64 n,
                                 std::uint16_t* dst, i64 p0) {
  const i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= T * n) return;
  const i64 t = i / n, c = i % n;
  dst[(p0 + t) * n + c] = f2h(src[t * src_stride + c]);
}

__global__ void idx_pool_kernel(const std::uint16_t* raw, i64 b0, int P, int I,
                                const float* k_norm, float eps, RopeParams rope,
                                std::uint16_t* pool) {
  const i64 b = b0 + blockIdx.x;
  const int d = static_cast<int>(threadIdx.x);
  __shared__ float acc[kMaxHead];
  float v = 0.0f;
  if (d < I) {
    v = h2f(raw[(b * P) * I + d]);
    for (int j = 1; j < P; ++j) v += h2f(raw[(b * P + j) * I + d]);
    v *= 1.0f / static_cast<float>(P);
  }
  const float sc = rms_scale(d < I ? v * v : 0.0f, I, eps);
  if (d < I) acc[d] = v * sc * k_norm[d];
  __syncthreads();
  rope_shared(acc, b * P, rope);
  if (d < I) pool[b * I + d] = f2h(acc[d]);
}

// Order-preserving map of a float to an unsigned key (larger float, larger key).
__device__ __forceinline__ unsigned fkey(float f) {
  const unsigned u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

constexpr int kSelThreads = 1024;

__global__ void __launch_bounds__(kSelThreads) idx_select_kernel(IdxSelect p) {
  const i64 t = blockIdx.x;
  const i64 pos = p.p0 + t;
  const i64 P = p.P;
  const i64 n_vis = (pos + 1) / P;
  int* out = p.sel + t * p.max_sel;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid % kWarp, warp = tid / kWarp;
  const int n_warps = kSelThreads / kWarp;
  __shared__ int s_base;  // rows written so far

  if (n_vis > p.n_top) {
    // Scores, one warp per block.
    float* sc = p.scores + t * p.max_blocks;
    const float w = 1.0f / sqrtf(static_cast<float>(p.I));
    for (i64 b = warp; b < n_vis; b += n_warps) {
      const std::uint16_t* key = p.pool + b * p.I;
      float s = 0.0f;
      for (int h = 0; h < p.IH; ++h) {
        const float* q = p.iq + (t * p.IH + h) * p.I;
        float d = 0.0f;
        for (int i = lane; i < p.I; i += kWarp) d = fmaf(q[i], h2f(key[i]), d);
        d = warp_sum(d);
        s += w * fmaxf(d, 0.0f);
      }
      if (lane == 0) sc[b] = s;
    }
    __syncthreads();

    // Radix select of the n_top-th largest key, 8 bits at a time.
    __shared__ unsigned hist[256];
    __shared__ unsigned s_prefix, s_mask;
    __shared__ int s_need;  // how many of the remaining candidates still to take
    if (tid == 0) {
      s_prefix = 0;
      s_mask = 0;
      s_need = p.n_top;
    }
    for (int shift = 24; shift >= 0; shift -= 8) {
      for (int i = tid; i < 256; i += kSelThreads) hist[i] = 0;
      __syncthreads();
      const unsigned prefix = s_prefix, mask = s_mask;
      for (i64 b = tid; b < n_vis; b += kSelThreads) {
        const unsigned k = fkey(sc[b]);
        if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255u], 1u);
      }
      __syncthreads();
      if (tid == 0) {
        int need = s_need;
        int bin = 255;
        for (; bin > 0; --bin) {
          if (static_cast<int>(hist[bin]) >= need) break;
          need -= static_cast<int>(hist[bin]);
        }
        s_need = need;
        s_prefix = prefix | (static_cast<unsigned>(bin) << shift);
        s_mask = mask | (255u << shift);
      }
      __syncthreads();
    }
    const unsigned thr = s_prefix;
    const int need_eq = s_need;  // keys equal to thr to take, lowest blocks first

    // Compaction in block order.
    if (tid == 0) s_base = 0;
    int eq_before = 0;
    for (i64 b0 = 0; b0 < n_vis; b0 += kSelThreads) {
      const i64 b = b0 + tid;
      unsigned k = 0;
      if (b < n_vis) k = fkey(sc[b]);
      const int is_eq = b < n_vis && k == thr ? 1 : 0;
      int eq_total;
      const int eq_rank = eq_before + block_scan(is_eq, &eq_total);
      const int take = b < n_vis && (k > thr || (is_eq && eq_rank < need_eq)) ? 1 : 0;
      int take_total;
      const int slot = block_scan(take, &take_total);
      const int base = s_base;
      if (take) {
        for (i64 j = 0; j < P; ++j) out[(base + slot) * P + j] = static_cast<int>(b * P + j);
      }
      __syncthreads();
      if (tid == 0) s_base = base + take_total;
      eq_before += eq_total;
      __syncthreads();
    }
  } else {
    for (i64 r = tid; r < n_vis * P; r += kSelThreads) out[r] = static_cast<int>(r);
    if (tid == 0) s_base = static_cast<int>(n_vis);
    __syncthreads();
  }
  const i64 n_blk_rows = static_cast<i64>(s_base) * P;
  for (i64 pp = n_vis * P + tid; pp <= pos; pp += kSelThreads)
    out[n_blk_rows + (pp - n_vis * P)] = static_cast<int>(pp);
  if (tid == 0) p.n_sel[t] = static_cast<int>(n_blk_rows + (pos + 1 - n_vis * P));
}

constexpr int kAttnThreads = 256;

__global__ void __launch_bounds__(kAttnThreads) qsa_attention_kernel(QsaAttn p) {
  extern __shared__ float wts[];  // [max_sel]
  __shared__ float qh[kMaxHead];
  const i64 t = blockIdx.x / p.H;
  const int h = static_cast<int>(blockIdx.x % p.H);
  const int g = h / (p.H / p.Hkv);
  const int D = p.D;
  const i64 KV = static_cast<i64>(p.Hkv) * D;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid % kWarp, warp = tid / kWarp;
  const int n_warps = kAttnThreads / kWarp;
  const int* cells = p.sel + t * p.max_sel;
  const int n = p.n_sel[t];
  for (int d = tid; d < D; d += kAttnThreads) qh[d] = p.q[(t * p.H + h) * D + d];
  __syncthreads();
  const float kq_scale = 1.0f / sqrtf(static_cast<float>(D));
  for (int j = warp; j < n; j += n_warps) {
    const std::uint16_t* kr = p.k + static_cast<i64>(cells[j]) * KV + static_cast<i64>(g) * D;
    float d = 0.0f;
    for (int i = lane; i < D; i += kWarp) d = fmaf(qh[i], h2f(kr[i]), d);
    d = warp_sum(d);
    if (lane == 0) wts[j] = d * kq_scale;
  }
  __syncthreads();
  float mx = -INFINITY;
  for (int j = tid; j < n; j += kAttnThreads) mx = fmaxf(mx, wts[j]);
  mx = block_max(mx);
  float sum = 0.0f;
  for (int j = tid; j < n; j += kAttnThreads) {
    const float e = expf(wts[j] - mx);
    wts[j] = e;
    sum += e;
  }
  sum = block_sum(sum);
  const float inv = 1.0f / sum;
  for (int d = tid; d < D; d += kAttnThreads) {
    float acc = 0.0f;
    for (int j = 0; j < n; ++j) {
      const std::uint16_t* vr = p.v + static_cast<i64>(cells[j]) * KV + static_cast<i64>(g) * D;
      acc = fmaf(h2f(vr[d]), wts[j] * inv, acc);
    }
    const float gate = p.qf[(t * p.H + h) * 2 * D + D + d];
    p.out[(t * p.H + h) * D + d] = acc * sigmoidf_(gate);
  }
}

// ---------------------------------------------------------------------------
// MoE
// ---------------------------------------------------------------------------

constexpr int kRouterThreads = 256;
constexpr int kMaxRouterK = 32;

__global__ void __launch_bounds__(kRouterThreads)
    router_softmax_topk_kernel(const float* logits, int n_expert, int k, int* sel, float* wsel) {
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
  }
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
              float* out, cudaStream_t s) {
  if (K < 1 || K > kMaxConv) throw std::invalid_argument("gdn_conv: kernel size out of range");
  if (T <= 0) return;
  gdn_conv_kernel<<<blocks_for(C, 256), 256, 0, s>>>(x, x_stride, T, C, w, K, state, out);
  check_launch();
}

void l2_norm_heads(float* x, i64 stride, i64 T, int n_heads, int D, float eps, cudaStream_t s) {
  if (T <= 0) return;
  l2_norm_heads_kernel<<<static_cast<unsigned>(T * n_heads), 128, 0, s>>>(x, stride, n_heads, D,
                                                                           eps);
  check_launch();
}

void gdn_recurrence(const float* conv, i64 C, const float* ba, i64 T, int hk, int hv, int D,
                    const float* dt_bias, const float* a, float* state, float* o, cudaStream_t s) {
  if (D != 128) throw std::invalid_argument("gdn_recurrence: only head size 128 is built");
  if (T <= 0) return;
  gdn_recurrence_kernel<128><<<static_cast<unsigned>(hv), 128, 0, s>>>(conv, C, ba, T, hk, hv,
                                                                       dt_bias, a, state, o);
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

void store_f16_rows(const float* src, i64 src_stride, i64 T, i64 n, std::uint16_t* dst, i64 p0,
                    cudaStream_t s) {
  if (T <= 0) return;
  store_f16_kernel<<<blocks_for(T * n, 256), 256, 0, s>>>(src, src_stride, T, n, dst, p0);
  check_launch();
}

void idx_pool(const std::uint16_t* raw, i64 b0, i64 b1, int P, int I, const float* k_norm,
              float eps, const RopeParams& rope, std::uint16_t* pool, cudaStream_t s) {
  if (I > kMaxHead || rope.n_rot > I) throw std::invalid_argument("idx_pool: key size out of range");
  if (b1 <= b0) return;
  idx_pool_kernel<<<static_cast<unsigned>(b1 - b0), 128 * ((I + 127) / 128), 0, s>>>(
      raw, b0, P, I, k_norm, eps, rope, pool);
  check_launch();
}

void idx_select(const IdxSelect& p, cudaStream_t s) {
  if (p.T <= 0) return;
  if ((p.p0 + p.T) / p.P > p.max_blocks && (p.p0 + p.T) / p.P > p.n_top)
    throw std::invalid_argument("idx_select: score scratch too small");
  idx_select_kernel<<<static_cast<unsigned>(p.T), kSelThreads, 0, s>>>(p);
  check_launch();
}

void qsa_attention(const QsaAttn& p, cudaStream_t s) {
  if (p.D > kMaxHead || p.H % p.Hkv != 0) throw std::invalid_argument("qsa_attention: bad heads");
  if (p.T <= 0) return;
  const std::size_t smem = static_cast<std::size_t>(p.max_sel) * sizeof(float);
  if (smem > 48 * 1024) throw std::invalid_argument("qsa_attention: too many selected rows");
  qsa_attention_kernel<<<static_cast<unsigned>(p.T * p.H), kAttnThreads, smem, s>>>(p);
  check_launch();
}

void router_softmax_topk(const float* logits, i64 T, int n_expert, int k, int* sel, float* wsel,
                         cudaStream_t s) {
  if (k > kMaxRouterK || k > n_expert) throw std::invalid_argument("router_softmax_topk: bad k");
  if (T <= 0) return;
  router_softmax_topk_kernel<<<static_cast<unsigned>(T), kRouterThreads,
                               static_cast<std::size_t>(n_expert) * sizeof(float), s>>>(
      logits, n_expert, k, sel, wsel);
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

}  // namespace doli::cuda
