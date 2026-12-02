// Quantized mat-vec (decode) and tiled mat-mul (prefill), dense and per-expert.
//
// Both decode weights in-kernel (quant.cuh) and accumulate in f32. The
// mat-vec gives each warp one output row and walks the row in 8-value units;
// the tiled kernel decodes a 64x32 weight tile into shared memory per step
// and computes a 64x64 output tile with 4x4 register blocking.

#include <algorithm>
#include <stdexcept>
#include <string>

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

template <WType WT>
__global__ void __launch_bounds__(kMvWarps* kWarp)
    matvec_experts_kernel(const char* w, std::size_t row_stride, std::size_t expert_stride,
                          int n_in, int n_out, const float* x, i64 x_stride,
                          const int* sorted_expert, const int* x_rows, float* y, i64 y_stride) {
  const int lane = static_cast<int>(threadIdx.x) % kWarp;
  const int r = static_cast<int>(blockIdx.x) * kMvWarps + static_cast<int>(threadIdx.x) / kWarp;
  if (r >= n_out) return;
  const int i = static_cast<int>(blockIdx.y);
  const int e = sorted_expert[i];
  const float* xr = x + static_cast<i64>(x_rows ? x_rows[i] : i) * x_stride;
  const void* row =
      w + static_cast<std::size_t>(e) * expert_stride + static_cast<std::size_t>(r) * row_stride;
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
                          int n_in, int n_out, const float* x, i64 x_stride, const int* x_rows,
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
  const void* row =
      w + static_cast<std::size_t>(e) * expert_stride + static_cast<std::size_t>(r) * row_stride;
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
    gemm_kernel(const char* w, std::size_t row_stride, std::size_t expert_stride, int n_in,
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
    wb = w + static_cast<std::size_t>(e) * expert_stride;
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
      const dim3 grid(static_cast<unsigned>((w.n_out + kBN - 1) / kBN),
                      static_cast<unsigned>((n_tok + kDenseBM - 1) / kDenseBM));
      gemm_kernel<WT, false, kDenseBM><<<grid, 256, 0, s>>>(
          static_cast<const char*>(w.data), w.row_stride, 0, static_cast<int>(w.n_in),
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
          static_cast<const char*>(w.data), w.row_stride, w.expert_stride, static_cast<int>(w.n_in),
          static_cast<int>(w.n_out), x, x_stride, rows.sorted_expert, rows.x_rows, y, y_stride);
    } else if (rows.n_rows <= kGroupedMaxRows) {
      // Every tile holds at least one row, so n_tiles <= n_rows.
      const int max_tiles = std::min(rows.n_rows, moe_max_tiles(rows.n_rows, rows.n_expert));
      const dim3 grid(static_cast<unsigned>((w.n_out + kMvWarps - 1) / kMvWarps),
                      static_cast<unsigned>(max_tiles));
      matvec_grouped_kernel<WT><<<grid, kMvWarps * kWarp, 0, s>>>(
          static_cast<const char*>(w.data), w.row_stride, w.expert_stride, static_cast<int>(w.n_in),
          static_cast<int>(w.n_out), x, x_stride, rows.x_rows, rows.offsets, rows.counts,
          rows.tile_expert, rows.tile_row, rows.n_tiles, y, y_stride);
    } else {
      static_assert(kExpertBM == kMoeTileRows);
      const dim3 grid(static_cast<unsigned>((w.n_out + kBN - 1) / kBN),
                      static_cast<unsigned>(moe_max_tiles(rows.n_rows, rows.n_expert)));
      gemm_kernel<WT, true, kExpertBM><<<grid, 256, 0, s>>>(
          static_cast<const char*>(w.data), w.row_stride, w.expert_stride, static_cast<int>(w.n_in),
          static_cast<int>(w.n_out), x, x_stride, 0, y, y_stride, rows.x_rows, rows.offsets,
          rows.counts, rows.tile_expert, rows.tile_row, rows.n_tiles);
    }
  });
  DOLI_CUDA_CHECK(cudaGetLastError());
}

}  // namespace doli::cuda
