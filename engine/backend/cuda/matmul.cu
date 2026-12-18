// Quantized mat-vec (decode) and tiled mat-mul (prefill), dense and per-expert.
//
// All paths decode weights in-kernel (quant.cuh) and accumulate in f32. The
// mat-vec gives each warp one output row and walks the row in 8-value units.
// Quantized weights with enough tokens use the tensor-core GEMM: weight and
// activation tiles are rounded to FP16 in shared memory and multiplied with
// WMMA (FP32 accumulate), on sm_70 and sm_86 alike. F32/BF16/F16 weights
// (router, loop controls, small projections) keep the exact FP32 tiled GEMM.

#include <algorithm>
#include <stdexcept>
#include <string>

#include <mma.h>

#include "backend/cuda/cuda_check.h"
#include "backend/cuda/kernels.h"
#include "backend/cuda/quant.cuh"

namespace doli::cuda {

using gguf::GgmlType;
using q::WType;

namespace {

constexpr int kWarp = 32;
constexpr int kMvWarps = 4;  // rows per mat-vec block
constexpr int kMaxMvTokens = 8;
// Expert calls with at most this many (token, expert) rows use the grouped
// mat-vec; larger ones the tiled GEMM (measured crossover, test_cuda_kernels).
constexpr int kGroupedMaxRows = 256;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// ---------------------------------------------------------------------------
// Mat-vec: one warp per output row, NT tokens share each decoded weight.
// ---------------------------------------------------------------------------

template <WType WT, int NT>
__global__ void __launch_bounds__(kMvWarps* kWarp)
    matvec_kernel(const char* w, std::size_t row_stride, int n_in, int n_out, const float* x,
                  i64 x_stride, float* y, i64 y_stride) {
  const int lane = static_cast<int>(threadIdx.x) % kWarp;
  const int r = static_cast<int>(blockIdx.x) * kMvWarps + static_cast<int>(threadIdx.x) / kWarp;
  if (r >= n_out) return;
  const void* row = w + static_cast<std::size_t>(r) * row_stride;
  float acc[NT];
#pragma unroll
  for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
  const int n_units = n_in / q::kUnit<WT>;
#pragma unroll 2
  for (int u = lane; u < n_units; u += kWarp) q::Unit<WT, NT>::dot(row, u, x, x_stride, acc);
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    const float s = warp_sum(acc[t]);
    if (lane == 0) y[t * y_stride + r] = s;
  }
}

// Expert e's matrix: from the pointer table when there is one (null: the
// expert is not on this path, its output rows are zero), else stacked.
__device__ __forceinline__ const char* expert_base(const char* w, std::size_t expert_stride,
                                                   const void* const* eptr, int e) {
  return eptr ? static_cast<const char*>(eptr[e]) : w + static_cast<std::size_t>(e) * expert_stride;
}

template <WType WT>
__global__ void __launch_bounds__(kMvWarps* kWarp)
    matvec_experts_kernel(const char* w, std::size_t row_stride, std::size_t expert_stride,
                          const void* const* eptr, int n_in, int n_out, const float* x, i64 x_stride,
                          const int* sorted_expert, const int* x_rows, float* y, i64 y_stride) {
  const int lane = static_cast<int>(threadIdx.x) % kWarp;
  const int r = static_cast<int>(blockIdx.x) * kMvWarps + static_cast<int>(threadIdx.x) / kWarp;
  if (r >= n_out) return;
  const int i = static_cast<int>(blockIdx.y);
  const int e = sorted_expert[i];
  const float* xr = x + static_cast<i64>(x_rows ? x_rows[i] : i) * x_stride;
  const char* we = expert_base(w, expert_stride, eptr, e);
  if (!we) {
    if (lane == 0) y[i * y_stride + r] = 0.0f;
    return;
  }
  const void* row = we + static_cast<std::size_t>(r) * row_stride;
  float acc[1] = {0.0f};
  const int n_units = n_in / q::kUnit<WT>;
#pragma unroll 2
  for (int u = lane; u < n_units; u += kWarp) q::Unit<WT, 1>::dot(row, u, xr, 0, acc);
  const float s = warp_sum(acc[0]);
  if (lane == 0) y[i * y_stride + r] = s;
}

// Grouped expert mat-vec for small batches: block (column of kMvWarps output
// rows, one tile of moe_sort's list). The rows of one expert share each
// decoded weight, kGroupTokens at a time, so each active expert's weights are
// read once per call (for up to kGroupTokens rows). Per (row, token) the
// arithmetic is that of matvec_experts_kernel, so results are identical.
constexpr int kGroupTokens = 8;

// n rows of one expert against one weight row (n known at compile time).
template <WType WT, int N>
__device__ __forceinline__ void group_rows(const void* row, int n_units, int lane, const float* x,
                                           i64 x_stride, const int* x_rows, int first, float* y,
                                           i64 y_stride, int r) {
  const float* xp[N];
#pragma unroll
  for (int t = 0; t < N; ++t) {
    const int sorted = first + t;
    xp[t] = x + static_cast<i64>(x_rows ? x_rows[sorted] : sorted) * x_stride;
  }
  float acc[N];
#pragma unroll
  for (int t = 0; t < N; ++t) acc[t] = 0.0f;
#pragma unroll 2
  for (int u = lane; u < n_units; u += kWarp) q::Unit<WT, N>::dotp(row, u, xp, acc);
#pragma unroll
  for (int t = 0; t < N; ++t) {
    const float sum = warp_sum(acc[t]);
    if (lane == 0) y[static_cast<i64>(first + t) * y_stride + r] = sum;
  }
}

template <WType WT>
__global__ void __launch_bounds__(kMvWarps* kWarp)
    matvec_grouped_kernel(const char* w, std::size_t row_stride, std::size_t expert_stride,
                          const void* const* eptr, int n_in, int n_out, const float* x, i64 x_stride, const int* x_rows,
                          const int* offsets, const int* counts, const int* tile_expert,
                          const int* tile_row, const int* n_tiles, float* y, i64 y_stride) {
  const int tile = static_cast<int>(blockIdx.y);
  if (tile >= *n_tiles) return;
  const int lane = static_cast<int>(threadIdx.x) % kWarp;
  const int r = static_cast<int>(blockIdx.x) * kMvWarps + static_cast<int>(threadIdx.x) / kWarp;
  if (r >= n_out) return;
  const int e = tile_expert[tile];
  const int m0 = tile_row[tile];
  const int cnt = min(kMoeTileRows, counts[e] - m0);
  const int base = offsets[e] + m0;
  const char* we = expert_base(w, expert_stride, eptr, e);
  if (!we) {
    if (lane == 0)
      for (int g = 0; g < cnt; ++g) y[static_cast<i64>(base + g) * y_stride + r] = 0.0f;
    return;
  }
  const void* row = we + static_cast<std::size_t>(r) * row_stride;
  const int nu = n_in / q::kUnit<WT>;
  for (int g = 0; g < cnt; g += kGroupTokens) {
    const int first = base + g;
    switch (min(kGroupTokens, cnt - g)) {
      case 1:
        group_rows<WT, 1>(row, nu, lane, x, x_stride, x_rows, first, y, y_stride, r);
        break;
      case 2:
        group_rows<WT, 2>(row, nu, lane, x, x_stride, x_rows, first, y, y_stride, r);
        break;
      case 3:
        group_rows<WT, 3>(row, nu, lane, x, x_stride, x_rows, first, y, y_stride, r);
        break;
      case 4:
        group_rows<WT, 4>(row, nu, lane, x, x_stride, x_rows, first, y, y_stride, r);
        break;
      case 5:
        group_rows<WT, 5>(row, nu, lane, x, x_stride, x_rows, first, y, y_stride, r);
        break;
      case 6:
        group_rows<WT, 6>(row, nu, lane, x, x_stride, x_rows, first, y, y_stride, r);
        break;
      case 7:
        group_rows<WT, 7>(row, nu, lane, x, x_stride, x_rows, first, y, y_stride, r);
        break;
      default:
        group_rows<WT, 8>(row, nu, lane, x, x_stride, x_rows, first, y, y_stride, r);
        break;
    }
  }
}

// ---------------------------------------------------------------------------
// Tiled mat-mul: Y[m][n] = sum_k X[m][k] W[n][k]. 256 threads, 64x64 tile.
// ---------------------------------------------------------------------------

constexpr int kBN = 64, kBK = 32, kPad = 4;

// BM tokens x 64 rows per block; each of the 256 threads owns BM/16 tokens x
// 4 rows. Both call types use BM = 64: smaller tiles fit the ~T*k/n_expert
// tokens an expert sees per chunk better, but measured slower (the inner
// loop becomes shared-memory bound). Expert calls walk moe_sort's tile list.
template <WType WT, bool kExperts, int BM>
__global__ void __launch_bounds__(256)
    gemm_kernel(const char* w, std::size_t row_stride, std::size_t expert_stride,
                const void* const* eptr, int n_in,
                int n_out, const float* x, i64 x_stride, int n_tok, float* y, i64 y_stride,
                const int* x_rows, const int* offsets, const int* counts, const int* tile_expert,
                const int* tile_row, const int* n_tiles) {
  constexpr int TM = BM / 16;
  __shared__ __align__(16) float xs[kBK][BM + kPad];
  __shared__ __align__(16) float ws[kBK][kBN + kPad];

  const int tid = static_cast<int>(threadIdx.x);
  const int n0 = static_cast<int>(blockIdx.x) * kBN;
  int m0 = static_cast<int>(blockIdx.y) * BM;
  int count = n_tok, base = 0;
  const char* wb = w;
  if constexpr (kExperts) {
    const int tile = static_cast<int>(blockIdx.y);
    if (tile >= *n_tiles) return;
    const int e = tile_expert[tile];
    m0 = tile_row[tile];
    count = counts[e];
    base = offsets[e];
    wb = expert_base(w, expert_stride, eptr, e);
    if (!wb) {
      const int rows = min(BM, count - m0);
      for (int idx = static_cast<int>(threadIdx.x); idx < rows * kBN; idx += static_cast<int>(blockDim.x)) {
        const int m = idx / kBN, n = n0 + idx % kBN;
        if (n < n_out) y[static_cast<i64>(base + m0 + m) * y_stride + n] = 0.0f;
      }
      return;
    }
  }

  // Loader roles: 64 weight rows x 4 groups of 8 values; BM token rows x 4 groups.
  const int ld_row = tid / 4, ld_k = (tid % 4) * 8;
  const bool w_ok = n0 + ld_row < n_out;
  const void* w_row = wb + static_cast<std::size_t>(w_ok ? n0 + ld_row : 0) * row_stride;
  const bool x_loader = ld_row < BM;
  const bool x_ok = x_loader && m0 + ld_row < count;
  const float* x_row = nullptr;
  if (x_ok) {
    const int sorted = base + m0 + ld_row;
    const int src = (kExperts && x_rows) ? x_rows[sorted] : sorted;
    x_row = x + static_cast<i64>(src) * x_stride;
  }

  const int tx = tid % 16, ty = tid / 16;  // n = tx*4+j, m = ty*TM+i
  float acc[TM][4] = {};

  for (int k0 = 0; k0 < n_in; k0 += kBK) {
    float v[8];
    if (w_ok) {
      q::dq8<WT>(w_row, k0 + ld_k, v);
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = 0.0f;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) ws[ld_k + i][ld_row] = v[i];
    if (x_loader) {
      if (x_ok) {
        const float4 a = *reinterpret_cast<const float4*>(x_row + k0 + ld_k);
        const float4 b = *reinterpret_cast<const float4*>(x_row + k0 + ld_k + 4);
        xs[ld_k + 0][ld_row] = a.x;
        xs[ld_k + 1][ld_row] = a.y;
        xs[ld_k + 2][ld_row] = a.z;
        xs[ld_k + 3][ld_row] = a.w;
        xs[ld_k + 4][ld_row] = b.x;
        xs[ld_k + 5][ld_row] = b.y;
        xs[ld_k + 6][ld_row] = b.z;
        xs[ld_k + 7][ld_row] = b.w;
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) xs[ld_k + i][ld_row] = 0.0f;
      }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < kBK; ++k) {
      float av[TM];
#pragma unroll
      for (int i = 0; i < TM; ++i) av[i] = xs[k][ty * TM + i];
      const float4 b = *reinterpret_cast<const float4*>(&ws[k][tx * 4]);
      const float bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
      for (int i = 0; i < TM; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int m = m0 + ty * TM + i;
    if (m >= count) continue;
    float* yr = y + static_cast<i64>(base + m) * y_stride;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int n = n0 + tx * 4 + j;
      if (n < n_out) yr[n] = acc[i][j];
    }
  }
}

constexpr int kDenseBM = 64, kExpertBM = 64;

// ---------------------------------------------------------------------------
// Tensor-core GEMM: same tiling contract as gemm_kernel (BM tokens x 64 weight
// rows per block, expert calls walk moe_sort's tile list), K steps of 64.
// BM/16 warps; warp w owns tokens [16w, 16w+16) of the tile and all 64 rows,
// as four 16x16 FP32 accumulators. Warps whose tokens are all past the end
// of the tile (sparse expert tiles) skip the MMAs.
// ---------------------------------------------------------------------------

constexpr int kTcBK = 64, kTcLd = kTcBK + 8;  // +8 halves: conflict-free fragment loads
constexpr int kTcBM = 64;

__device__ __forceinline__ __half to_half_sat(float v) {
  return __float2half_rn(fminf(fmaxf(v, -65504.0f), 65504.0f));
}

// Weights that FP16 cannot hold exactly (Q8_0: an FP16 scale times an int8,
// up to 18 significant bits; Q4_K and Q5_K likewise) are split into a high and a low
// FP16 part, which together hold them exactly, and take two MMAs. NVFP4 values
// (a 3-bit E4M3 mantissa times a 2-bit E2M1 one) are exact in one FP16. The
// activations are rounded to FP16 once: splitting them as well measured no
// closer to the oracle (docs/reports/m1.5-performance.md). With kSplitX
// (Weight::split_x) they are split too and take one more MMA against the high
// weight part; the low-by-low product is below f32 rounding and skipped.
template <WType WT>
inline constexpr bool kSplitW = WT != WType::NVFP4;

template <WType WT, bool kExperts, int BM, bool kSplitX = false>
__global__ void __launch_bounds__(BM * 2)
    gemm_tc_kernel(const char* w, std::size_t row_stride, std::size_t expert_stride,
                   const void* const* eptr, int n_in,
                   int n_out, const float* x, i64 x_stride, int n_tok, float* y, i64 y_stride,
                   const int* x_rows, const int* offsets, const int* counts,
                   const int* tile_expert, const int* tile_row, const int* n_tiles) {
  using namespace nvcuda;
  constexpr bool kSplit = kSplitW<WT>;
  constexpr int NT = BM * 2;                 // threads
  constexpr int kWG = kBN * kTcBK / 8 / NT;  // weight groups of 8 per thread
  constexpr int kXG = BM * kTcBK / 8 / NT;   // activation groups of 8 per thread
  constexpr int kLoopBytes = ((kSplitX ? 2 : 1) * BM + (kSplit ? 2 : 1) * kBN) * kTcLd * 2;
  constexpr int kStageLd = kBN + 4;
  constexpr int kStageBytes = BM * kStageLd * 4;
  __shared__ __align__(32) unsigned char smem[kLoopBytes > kStageBytes ? kLoopBytes : kStageBytes];
  __half* xs = reinterpret_cast<__half*>(smem);  // [BM][kTcLd]
  __half* ws = xs + BM * kTcLd;                  // [kBN][kTcLd] weights (high part)
  __half* wl = ws + kBN * kTcLd;                 // [kBN][kTcLd] low part (kSplit)
  __half* xl = wl + (kSplit ? kBN : 0) * kTcLd;  // [BM][kTcLd] activations' low part (kSplitX)
  float* st = reinterpret_cast<float*>(smem);    // [BM][kStageLd], after the K loop

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid / kWarp;
  const int n0 = static_cast<int>(blockIdx.x) * kBN;
  int m0 = static_cast<int>(blockIdx.y) * BM;
  int count = n_tok, base = 0;
  const char* wb = w;
  if constexpr (kExperts) {
    const int tile = static_cast<int>(blockIdx.y);
    if (tile >= *n_tiles) return;
    const int e = tile_expert[tile];
    m0 = tile_row[tile];
    count = counts[e];
    base = offsets[e];
    wb = expert_base(w, expert_stride, eptr, e);
    if (!wb) {
      const int rows = min(BM, count - m0);
      for (int idx = static_cast<int>(threadIdx.x); idx < rows * kBN; idx += static_cast<int>(blockDim.x)) {
        const int m = idx / kBN, n = n0 + idx % kBN;
        if (n < n_out) y[static_cast<i64>(base + m0 + m) * y_stride + n] = 0.0f;
      }
      return;
    }
  }
  const int rows_here = min(BM, count - m0);

  // Loader roles: group g covers 8 values at (g / 8, (g % 8) * 8) of a tile.
  const void* w_row[kWG];
  int w_r[kWG], w_k[kWG];
#pragma unroll
  for (int i = 0; i < kWG; ++i) {
    const int g = tid + i * NT;
    w_r[i] = g / 8;
    w_k[i] = (g % 8) * 8;
    const bool ok = n0 + w_r[i] < n_out;
    w_row[i] = ok ? wb + static_cast<std::size_t>(n0 + w_r[i]) * row_stride : nullptr;
  }
  const float* x_row[kXG];
  int x_r[kXG], x_k[kXG];
#pragma unroll
  for (int i = 0; i < kXG; ++i) {
    const int g = tid + i * NT;
    x_r[i] = g / 8;
    x_k[i] = (g % 8) * 8;
    x_row[i] = nullptr;
    if (x_r[i] < rows_here) {
      const int sorted = base + m0 + x_r[i];
      const int src = (kExperts && x_rows) ? x_rows[sorted] : sorted;
      x_row[i] = x + static_cast<i64>(src) * x_stride;
    }
  }

  float wv[kWG][8], xv[kXG][8];
  auto load = [&](int k0) {
#pragma unroll
    for (int i = 0; i < kWG; ++i) {
      if (w_row[i]) {
        q::dq8<WT>(w_row[i], k0 + w_k[i], wv[i]);
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) wv[i][j] = 0.0f;
      }
    }
#pragma unroll
    for (int i = 0; i < kXG; ++i) {
      if (x_row[i]) {
        const float4 a = *reinterpret_cast<const float4*>(x_row[i] + k0 + x_k[i]);
        const float4 b = *reinterpret_cast<const float4*>(x_row[i] + k0 + x_k[i] + 4);
        xv[i][0] = a.x, xv[i][1] = a.y, xv[i][2] = a.z, xv[i][3] = a.w;
        xv[i][4] = b.x, xv[i][5] = b.y, xv[i][6] = b.z, xv[i][7] = b.w;
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) xv[i][j] = 0.0f;
      }
    }
  };
  auto store = [&]() {
#pragma unroll
    for (int i = 0; i < kWG; ++i) {
      __half2 h[4], l[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const __half a = __float2half_rn(wv[i][2 * j]), b = __float2half_rn(wv[i][2 * j + 1]);
        h[j] = __halves2half2(a, b);
        if constexpr (kSplit)
          l[j] = __halves2half2(__float2half_rn(wv[i][2 * j] - __half2float(a)),
                                __float2half_rn(wv[i][2 * j + 1] - __half2float(b)));
      }
      *reinterpret_cast<uint4*>(ws + w_r[i] * kTcLd + w_k[i]) = *reinterpret_cast<const uint4*>(h);
      if constexpr (kSplit)
        *reinterpret_cast<uint4*>(wl + w_r[i] * kTcLd + w_k[i]) = *reinterpret_cast<const uint4*>(l);
    }
#pragma unroll
    for (int i = 0; i < kXG; ++i) {
      __half2 h[4];
#pragma unroll
      for (int j = 0; j < 4; ++j)
        h[j] = __halves2half2(to_half_sat(xv[i][2 * j]), to_half_sat(xv[i][2 * j + 1]));
      *reinterpret_cast<uint4*>(xs + x_r[i] * kTcLd + x_k[i]) = *reinterpret_cast<const uint4*>(h);
      if constexpr (kSplitX) {
        __half2 l[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
          l[j] = __halves2half2(to_half_sat(xv[i][2 * j] - __low2float(h[j])),
                                to_half_sat(xv[i][2 * j + 1] - __high2float(h[j])));
        *reinterpret_cast<uint4*>(xl + x_r[i] * kTcLd + x_k[i]) = *reinterpret_cast<const uint4*>(l);
      }
    }
  };

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[kBN / 16];
#pragma unroll
  for (int j = 0; j < kBN / 16; ++j) wmma::fill_fragment(acc[j], 0.0f);
  const bool active = warp * 16 < rows_here;

  load(0);
  for (int k0 = 0; k0 < n_in; k0 += kTcBK) {
    store();
    __syncthreads();
    if (k0 + kTcBK < n_in) load(k0 + kTcBK);  // in flight during the MMAs
    if (active) {
      // kSplitX: each K block accumulates into a fresh fragment, added to the
      // running sum in IEEE f32. Inside an MMA the sum is truncated toward
      // zero with the products (coarser on sm_86 than on sm_70); a large
      // running sum there would bias every product it absorbs.
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> part[kSplitX ? kBN / 16 : 1];
      if constexpr (kSplitX) {
#pragma unroll
        for (int j = 0; j < kBN / 16; ++j) wmma::fill_fragment(part[j], 0.0f);
      }
      wmma::fragment<wmma::accumulator, 16, 16, 16, float>* sum = kSplitX ? part : acc;
#pragma unroll
      for (int kk = 0; kk < kTcBK; kk += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a, a_lo;
        wmma::load_matrix_sync(a, xs + warp * 16 * kTcLd + kk, kTcLd);
        if constexpr (kSplitX) wmma::load_matrix_sync(a_lo, xl + warp * 16 * kTcLd + kk, kTcLd);
#pragma unroll
        for (int j = 0; j < kBN / 16; ++j) {
          wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
          if constexpr (kSplit) {
            wmma::load_matrix_sync(b, wl + j * 16 * kTcLd + kk, kTcLd);
            wmma::mma_sync(sum[j], a, b, sum[j]);
          }
          wmma::load_matrix_sync(b, ws + j * 16 * kTcLd + kk, kTcLd);
          if constexpr (kSplitX) wmma::mma_sync(sum[j], a_lo, b, sum[j]);
          wmma::mma_sync(sum[j], a, b, sum[j]);
        }
      }
      if constexpr (kSplitX) {
#pragma unroll
        for (int j = 0; j < kBN / 16; ++j)
#pragma unroll
          for (int e = 0; e < acc[j].num_elements; ++e) acc[j].x[e] += part[j].x[e];
      }
    }
    __syncthreads();
  }

  if (active) {
#pragma unroll
    for (int j = 0; j < kBN / 16; ++j)
      wmma::store_matrix_sync(st + warp * 16 * kStageLd + j * 16, acc[j], kStageLd,
                              wmma::mem_row_major);
  }
  __syncthreads();
  for (int idx = tid; idx < rows_here * kBN; idx += NT) {
    const int m = idx / kBN, n = idx % kBN;
    if (n0 + n < n_out)
      y[static_cast<i64>(base + m0 + m) * y_stride + n0 + n] = st[m * kStageLd + n];
  }
}

// ---------------------------------------------------------------------------
// Narrow outputs (n_out <= 128, e.g. the loop controls' 4608 -> 64 and the
// router), many tokens: the 64x64 tiles give a handful of blocks, so this
// kernel splits K instead. Block: kNarrowTok tokens x 64 rows; thread (row
// n, quarter q) accumulates its quarter of K for each token; the quarters are
// added in a fixed order (deterministic). x is staged through shared memory.
// ---------------------------------------------------------------------------

constexpr int kNarrowTok = 8, kNarrowK = 512, kNarrowMaxOut = 128;

template <WType WT>
__global__ void __launch_bounds__(256)
    gemm_narrow_kernel(const char* w, std::size_t row_stride, int n_in, int n_out, const float* x,
                       i64 x_stride, int n_tok, float* y, i64 y_stride) {
  __shared__ __align__(16) float xs[kNarrowTok][kNarrowK];
  __shared__ float red[4][kNarrowTok][kBN];
  const int tid = static_cast<int>(threadIdx.x);
  const int nl = tid % kBN, qtr = tid / kBN;
  const int n = static_cast<int>(blockIdx.x) * kBN + nl;
  const int t0 = static_cast<int>(blockIdx.y) * kNarrowTok;
  const int nt = min(kNarrowTok, n_tok - t0);
  const void* row = w + static_cast<std::size_t>(n < n_out ? n : 0) * row_stride;
  float acc[kNarrowTok];
#pragma unroll
  for (int t = 0; t < kNarrowTok; ++t) acc[t] = 0.0f;
  for (int k0 = 0; k0 < n_in; k0 += kNarrowK) {
    const int kn = min(kNarrowK, n_in - k0);
    __syncthreads();
    for (int i = tid; i < kNarrowTok * (kn / 4); i += 256) {
      const int t = i / (kn / 4), c = (i % (kn / 4)) * 4;
      *reinterpret_cast<float4*>(&xs[t][c]) =
          t < nt ? *reinterpret_cast<const float4*>(x + static_cast<i64>(t0 + t) * x_stride + k0 + c)
                 : make_float4(0, 0, 0, 0);
    }
    __syncthreads();
    // Quarter q takes the 8-value groups g with g % 4 == q.
    for (int g = qtr * 8; g < kn; g += 32) {
      float v[8];
      q::dq8<WT>(row, k0 + g, v);
#pragma unroll
      for (int t = 0; t < kNarrowTok; ++t) {
        const float4 a = *reinterpret_cast<const float4*>(&xs[t][g]);
        const float4 b = *reinterpret_cast<const float4*>(&xs[t][g + 4]);
        float sum = acc[t];
        sum = fmaf(v[0], a.x, sum);
        sum = fmaf(v[1], a.y, sum);
        sum = fmaf(v[2], a.z, sum);
        sum = fmaf(v[3], a.w, sum);
        sum = fmaf(v[4], b.x, sum);
        sum = fmaf(v[5], b.y, sum);
        sum = fmaf(v[6], b.z, sum);
        sum = fmaf(v[7], b.w, sum);
        acc[t] = sum;
      }
    }
  }
#pragma unroll
  for (int t = 0; t < kNarrowTok; ++t) red[qtr][t][nl] = acc[t];
  __syncthreads();
  for (int i = tid; i < nt * kBN; i += 256) {
    const int t = i / kBN, c = i % kBN;
    const int o = static_cast<int>(blockIdx.x) * kBN + c;
    if (o < n_out)
      y[static_cast<i64>(t0 + t) * y_stride + o] = red[0][t][c] + red[1][t][c] + red[2][t][c] + red[3][t][c];
  }
}

// Quantized weights go to the tensor cores; exact-float weights do not.
template <WType WT>
constexpr bool kTensorCore =
    WT == WType::Q8_0 || WT == WType::Q4_K || WT == WType::Q5_K || WT == WType::NVFP4;

bool use_tc(int n_in) { return n_in % kTcBK == 0; }


// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

template <class F>
void with_wtype(GgmlType t, F&& f) {
  switch (t) {
    case GgmlType::F32:
      return f.template operator()<WType::F32>();
    case GgmlType::F16:
      return f.template operator()<WType::F16>();
    case GgmlType::BF16:
      return f.template operator()<WType::BF16>();
    case GgmlType::Q8_0:
      return f.template operator()<WType::Q8_0>();
    case GgmlType::Q4_K:
      return f.template operator()<WType::Q4_K>();
    case GgmlType::Q5_K:
      return f.template operator()<WType::Q5_K>();
    case GgmlType::NVFP4:
      return f.template operator()<WType::NVFP4>();
    default:
      throw std::invalid_argument("cuda mat_mul: unsupported weight type " +
                                  std::string(gguf::type_traits(t).name));
  }
}

void check_shapes(const Weight& w, const float* x, i64 x_stride) {
  if (w.n_in % kBK != 0) throw std::invalid_argument("cuda mat_mul: n_in must be a multiple of 32");
  if (x_stride % 4 != 0 || (reinterpret_cast<std::uintptr_t>(x) & 15) != 0)
    throw std::invalid_argument("cuda mat_mul: x must be 16-byte aligned with stride % 4 == 0");
}

template <WType WT, int NT>
void launch_matvec(const Weight& w, const float* x, i64 x_stride, float* y, i64 y_stride,
                   cudaStream_t s) {
  const dim3 grid(static_cast<unsigned>((w.n_out + kMvWarps - 1) / kMvWarps));
  matvec_kernel<WT, NT><<<grid, kMvWarps * kWarp, 0, s>>>(
      static_cast<const char*>(w.data), w.row_stride, static_cast<int>(w.n_in),
      static_cast<int>(w.n_out), x, x_stride, y, y_stride);
}

template <WType WT>
void matvec_n(const Weight& w, const float* x, i64 n_tok, i64 x_stride, float* y, i64 y_stride,
              cudaStream_t s) {
  switch (n_tok) {
    case 1:
      return launch_matvec<WT, 1>(w, x, x_stride, y, y_stride, s);
    case 2:
      return launch_matvec<WT, 2>(w, x, x_stride, y, y_stride, s);
    case 3:
      return launch_matvec<WT, 3>(w, x, x_stride, y, y_stride, s);
    case 4:
      return launch_matvec<WT, 4>(w, x, x_stride, y, y_stride, s);
    case 5:
      return launch_matvec<WT, 5>(w, x, x_stride, y, y_stride, s);
    case 6:
      return launch_matvec<WT, 6>(w, x, x_stride, y, y_stride, s);
    case 7:
      return launch_matvec<WT, 7>(w, x, x_stride, y, y_stride, s);
    case 8:
      return launch_matvec<WT, 8>(w, x, x_stride, y, y_stride, s);
    default:
      throw std::logic_error("matvec_n: bad token count");
  }
}

}  // namespace

bool supports(GgmlType type) noexcept {
  switch (type) {
    case GgmlType::F32:
    case GgmlType::F16:
    case GgmlType::BF16:
    case GgmlType::Q8_0:
    case GgmlType::Q4_K:
    case GgmlType::Q5_K:
    case GgmlType::NVFP4:
      return true;
    default:
      return false;
  }
}

void mat_mul(const Weight& w, const float* x, i64 n_tok, i64 x_stride, float* y, i64 y_stride,
             cudaStream_t s) {
  if (n_tok <= 0) return;
  check_shapes(w, x, x_stride);
  with_wtype(w.type, [&]<WType WT>() {
    if (n_tok <= kMaxMvTokens) {
      matvec_n<WT>(w, x, n_tok, x_stride, y, y_stride, s);
    } else {
      if constexpr (!kTensorCore<WT>) {
        if (w.n_out <= kNarrowMaxOut && w.n_in % 32 == 0) {
          const dim3 grid(static_cast<unsigned>((w.n_out + kBN - 1) / kBN),
                          static_cast<unsigned>((n_tok + kNarrowTok - 1) / kNarrowTok));
          gemm_narrow_kernel<WT><<<grid, 256, 0, s>>>(
              static_cast<const char*>(w.data), w.row_stride, static_cast<int>(w.n_in),
              static_cast<int>(w.n_out), x, x_stride, static_cast<int>(n_tok), y, y_stride);
          return;
        }
      }
      if constexpr (kTensorCore<WT>) {
        if (use_tc(static_cast<int>(w.n_in))) {
          const dim3 grid(static_cast<unsigned>((w.n_out + kBN - 1) / kBN),
                          static_cast<unsigned>((n_tok + kTcBM - 1) / kTcBM));
          auto* kern = w.split_x ? gemm_tc_kernel<WT, false, kTcBM, true> : gemm_tc_kernel<WT, false, kTcBM>;
          kern<<<grid, kTcBM * 2, 0, s>>>(
              static_cast<const char*>(w.data), w.row_stride, 0, nullptr, static_cast<int>(w.n_in),
              static_cast<int>(w.n_out), x, x_stride, static_cast<int>(n_tok), y, y_stride, nullptr,
              nullptr, nullptr, nullptr, nullptr, nullptr);
          return;
        }
      }
      const dim3 grid(static_cast<unsigned>((w.n_out + kBN - 1) / kBN),
                      static_cast<unsigned>((n_tok + kDenseBM - 1) / kDenseBM));
      gemm_kernel<WT, false, kDenseBM><<<grid, 256, 0, s>>>(
          static_cast<const char*>(w.data), w.row_stride, 0, nullptr, static_cast<int>(w.n_in),
          static_cast<int>(w.n_out), x, x_stride, static_cast<int>(n_tok), y, y_stride, nullptr,
          nullptr, nullptr, nullptr, nullptr, nullptr);
    }
  });
  DOLI_CUDA_CHECK(cudaGetLastError());
}

void mat_mul_experts(const Weight& w, const float* x, i64 x_stride, const MoeRows& rows, float* y,
                     i64 y_stride, cudaStream_t s) {
  if (rows.n_rows <= 0) return;
  check_shapes(w, x, x_stride);
  with_wtype(w.type, [&]<WType WT>() {
    if (rows.n_rows <= kMaxMvTokens) {  // one token: each expert has one row
      const dim3 grid(static_cast<unsigned>((w.n_out + kMvWarps - 1) / kMvWarps),
                      static_cast<unsigned>(rows.n_rows));
      matvec_experts_kernel<WT><<<grid, kMvWarps * kWarp, 0, s>>>(
          static_cast<const char*>(w.data), w.row_stride, w.expert_stride, w.expert_ptr, static_cast<int>(w.n_in),
          static_cast<int>(w.n_out), x, x_stride, rows.sorted_expert, rows.x_rows, y, y_stride);
    } else if (rows.n_rows <= kGroupedMaxRows) {
      // Every tile holds at least one row, so n_tiles <= n_rows.
      const int max_tiles = std::min(rows.n_rows, moe_max_tiles(rows.n_rows, rows.n_expert));
      const dim3 grid(static_cast<unsigned>((w.n_out + kMvWarps - 1) / kMvWarps),
                      static_cast<unsigned>(max_tiles));
      matvec_grouped_kernel<WT><<<grid, kMvWarps * kWarp, 0, s>>>(
          static_cast<const char*>(w.data), w.row_stride, w.expert_stride, w.expert_ptr, static_cast<int>(w.n_in),
          static_cast<int>(w.n_out), x, x_stride, rows.x_rows, rows.offsets, rows.counts,
          rows.tile_expert, rows.tile_row, rows.n_tiles, y, y_stride);
    } else {
      static_assert(kExpertBM == kMoeTileRows && kTcBM == kMoeTileRows);
      if constexpr (kTensorCore<WT>) {
        if (use_tc(static_cast<int>(w.n_in))) {
          const dim3 grid(static_cast<unsigned>((w.n_out + kBN - 1) / kBN),
                          static_cast<unsigned>(moe_max_tiles(rows.n_rows, rows.n_expert)));
          auto* kern = w.split_x ? gemm_tc_kernel<WT, true, kTcBM, true> : gemm_tc_kernel<WT, true, kTcBM>;
          kern<<<grid, kTcBM * 2, 0, s>>>(
              static_cast<const char*>(w.data), w.row_stride, w.expert_stride, w.expert_ptr,
              static_cast<int>(w.n_in), static_cast<int>(w.n_out), x, x_stride, 0, y, y_stride,
              rows.x_rows, rows.offsets, rows.counts, rows.tile_expert, rows.tile_row,
              rows.n_tiles);
          return;
        }
      }
      const dim3 grid(static_cast<unsigned>((w.n_out + kBN - 1) / kBN),
                      static_cast<unsigned>(moe_max_tiles(rows.n_rows, rows.n_expert)));
      gemm_kernel<WT, true, kExpertBM><<<grid, 256, 0, s>>>(
          static_cast<const char*>(w.data), w.row_stride, w.expert_stride, w.expert_ptr, static_cast<int>(w.n_in),
          static_cast<int>(w.n_out), x, x_stride, 0, y, y_stride, rows.x_rows, rows.offsets,
          rows.counts, rows.tile_expert, rows.tile_row, rows.n_tiles);
    }
  });
  DOLI_CUDA_CHECK(cudaGetLastError());
}

}  // namespace doli::cuda
