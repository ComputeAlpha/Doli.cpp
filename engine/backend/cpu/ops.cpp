#include "backend/cpu/ops.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include <immintrin.h>

#include "backend/cpu/quant.h"

namespace doli::cpu {

namespace {

constexpr int kRowBlock = 4;  // weight rows dequantized together

inline float hsum(__m512 v) { return _mm512_reduce_add_ps(v); }

// Four dot products of x against rows r0..r3 (each n floats).
inline void dot4(const float* r0, const float* r1, const float* r2, const float* r3, const float* x,
                 std::int64_t n, float* out) {
  __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
  __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
  std::int64_t k = 0;
  for (; k + 16 <= n; k += 16) {
    const __m512 xv = _mm512_loadu_ps(x + k);
    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r0 + k), xv, a0);
    a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r1 + k), xv, a1);
    a2 = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + k), xv, a2);
    a3 = _mm512_fmadd_ps(_mm512_loadu_ps(r3 + k), xv, a3);
  }
  if (k < n) {
    const __mmask16 m = static_cast<__mmask16>((1u << (n - k)) - 1u);
    const __m512 xv = _mm512_maskz_loadu_ps(m, x + k);
    a0 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(m, r0 + k), xv, a0);
    a1 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(m, r1 + k), xv, a1);
    a2 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(m, r2 + k), xv, a2);
    a3 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(m, r3 + k), xv, a3);
  }
  out[0] = hsum(a0);
  out[1] = hsum(a1);
  out[2] = hsum(a2);
  out[3] = hsum(a3);
}

// dot4 for four tokens at once, over [k0, k1) and continuing the 16
// accumulators in acc: each keeps dot4's lane arithmetic (the same FMAs in
// the same order; the masked tail only where k1 is the row's end), so the
// sums are identical. Loads are shared: 8 per 16 FMAs instead of 5 per 4.
inline void dot4x4(const float* const* r, const float* x, std::int64_t x_stride, std::int64_t k0, std::int64_t k1,
                   __m512* acc) {
  __m512 a[4][4];
#pragma GCC unroll 4
  for (int i = 0; i < 4; ++i)
#pragma GCC unroll 4
    for (int t = 0; t < 4; ++t) a[i][t] = acc[i * 4 + t];
  const float* x0 = x;
  const float* x1 = x + x_stride;
  const float* x2 = x + 2 * x_stride;
  const float* x3 = x + 3 * x_stride;
  auto step = [&](__m512 w0, __m512 w1, __m512 w2, __m512 w3, __m512 v0, __m512 v1, __m512 v2, __m512 v3) {
    a[0][0] = _mm512_fmadd_ps(w0, v0, a[0][0]);
    a[1][0] = _mm512_fmadd_ps(w1, v0, a[1][0]);
    a[2][0] = _mm512_fmadd_ps(w2, v0, a[2][0]);
    a[3][0] = _mm512_fmadd_ps(w3, v0, a[3][0]);
    a[0][1] = _mm512_fmadd_ps(w0, v1, a[0][1]);
    a[1][1] = _mm512_fmadd_ps(w1, v1, a[1][1]);
    a[2][1] = _mm512_fmadd_ps(w2, v1, a[2][1]);
    a[3][1] = _mm512_fmadd_ps(w3, v1, a[3][1]);
    a[0][2] = _mm512_fmadd_ps(w0, v2, a[0][2]);
    a[1][2] = _mm512_fmadd_ps(w1, v2, a[1][2]);
    a[2][2] = _mm512_fmadd_ps(w2, v2, a[2][2]);
    a[3][2] = _mm512_fmadd_ps(w3, v2, a[3][2]);
    a[0][3] = _mm512_fmadd_ps(w0, v3, a[0][3]);
    a[1][3] = _mm512_fmadd_ps(w1, v3, a[1][3]);
    a[2][3] = _mm512_fmadd_ps(w2, v3, a[2][3]);
    a[3][3] = _mm512_fmadd_ps(w3, v3, a[3][3]);
  };
  std::int64_t k = k0;
  for (; k + 16 <= k1; k += 16) {
    step(_mm512_loadu_ps(r[0] + k), _mm512_loadu_ps(r[1] + k), _mm512_loadu_ps(r[2] + k), _mm512_loadu_ps(r[3] + k),
         _mm512_loadu_ps(x0 + k), _mm512_loadu_ps(x1 + k), _mm512_loadu_ps(x2 + k), _mm512_loadu_ps(x3 + k));
  }
  if (k < k1) {
    const __mmask16 m = static_cast<__mmask16>((1u << (k1 - k)) - 1u);
    step(_mm512_maskz_loadu_ps(m, r[0] + k), _mm512_maskz_loadu_ps(m, r[1] + k), _mm512_maskz_loadu_ps(m, r[2] + k),
         _mm512_maskz_loadu_ps(m, r[3] + k), _mm512_maskz_loadu_ps(m, x0 + k), _mm512_maskz_loadu_ps(m, x1 + k),
         _mm512_maskz_loadu_ps(m, x2 + k), _mm512_maskz_loadu_ps(m, x3 + k));
  }
#pragma GCC unroll 4
  for (int i = 0; i < 4; ++i)
#pragma GCC unroll 4
    for (int t = 0; t < 4; ++t) acc[i * 4 + t] = a[i][t];
}

// Row groups of up to kGroupRows rows (blocks of four) against token
// blocks of kTokBlock tokens, k in chunks of kKChunk: the four tokens' chunk
// (16 KB) stays in L1 while the group's rows stream from L2 (64 x 1,024
// floats, 256 KB). The accumulators wait in acc between chunks, so each
// keeps dot4's lane arithmetic and the results are identical to the
// one-token path. Measured on Zen 5 (H1, one thread, 2,048 x 12,288 Q8_0,
// 512 tokens): 212 GFLOPS, against 146 with 16-row groups, 16-token blocks
// and 256-wide chunks.
constexpr int kGroupRows = 64;
constexpr int kTokBlock = 4;
constexpr std::int64_t kKChunk = 1024;
// Rows per group: the dequantized group (rows of n_in floats) within about
// 512 KB of L2, at least one block, so wide rows (8,192) use fewer.
inline std::int64_t group_rows_for(std::int64_t n_in) {
  const std::int64_t r = (std::int64_t{128} * 1024 / (n_in + 16)) / 4 * 4;
  return std::clamp<std::int64_t>(r, 4, kGroupRows);
}

// Rows 4 KB apart share L1 sets (a 2,048-float row is 8 KB), so the
// dequantized rows and the packed inputs are padded by one cache line.
inline std::int64_t padded(std::int64_t n) { return n + 16; }

// Rows [r_begin, r_end) of y = w x, using `scratch` (scratch_floats(n_in)).
void matmul_rows(const Weight& w, const float* x, std::int64_t n_tok, std::int64_t x_stride,
                 float* y, std::int64_t y_stride, std::int64_t r_begin, std::int64_t r_end,
                 float* scratch) {
  const std::int64_t n = w.n_in, ns = padded(n);
  const bool direct = w.type == gguf::GgmlType::F32;
  float* xp = scratch + group_rows_for(n) * ns;  // kTokBlock inputs, stride ns
  // Tokens through the tiled path: whole groups of four, and a last group
  // of three padded with a zero input (one dot4x4 costs less than three
  // dot4 passes; the padding's outputs are discarded).
  const std::int64_t n_tok4 = n_tok % 4 == 3 ? n_tok + 1 : n_tok / 4 * 4;
  // Packs inputs [t0, t0 + nt) into xp (once when they all fit); padding
  // past n_tok is zero.
  auto pack = [&](std::int64_t t0, std::int64_t nt) {
    for (std::int64_t t = 0; t < nt; ++t) {
      if (t0 + t < n_tok)
        std::memcpy(xp + t * ns, x + (t0 + t) * x_stride, static_cast<std::size_t>(n) * sizeof(float));
      else
        std::memset(xp + t * ns, 0, static_cast<std::size_t>(n) * sizeof(float));
    }
  };
  const bool pack_once = n_tok4 <= kTokBlock;
  if (pack_once && n_tok4 > 0) pack(0, n_tok4);
  alignas(64) static thread_local __m512 acc[kGroupRows / kRowBlock][kTokBlock / 4][16];
  // One token: blocks of four rows (dequantized rows stay in L1).
  const std::int64_t group_rows = n_tok4 > 0 ? group_rows_for(n) : kRowBlock;
  for (std::int64_t g0 = r_begin; g0 < r_end; g0 += group_rows) {
    const std::int64_t g1 = std::min(r_end, g0 + group_rows);
    const int n_blk = static_cast<int>((g1 - g0 + kRowBlock - 1) / kRowBlock);
    const float* rows[kGroupRows / kRowBlock][kRowBlock];
    for (int b = 0; b < n_blk; ++b) {
      const std::int64_t r = g0 + b * kRowBlock;
      const int nr = static_cast<int>(std::min<std::int64_t>(kRowBlock, g1 - r));
      for (int i = 0; i < kRowBlock; ++i) {
        const int ri = std::min(i, nr - 1);  // pad with the last row; results discarded
        if (direct) {
          rows[b][i] = reinterpret_cast<const float*>(w.row(r + ri));
        } else {
          rows[b][i] = scratch + static_cast<std::size_t>(b * kRowBlock + ri) * static_cast<std::size_t>(ns);
          if (i < nr) dequantize_row(w.type, w.row(r + i), scratch + (b * kRowBlock + i) * ns, n);
        }
      }
    }
    // Token blocks of whole groups of four through the tiled path.
    for (std::int64_t t0 = 0; t0 < n_tok4; t0 += kTokBlock) {
      const int n_tg = static_cast<int>(std::min<std::int64_t>(kTokBlock, n_tok4 - t0) / 4);
      if (!pack_once) pack(t0, 4 * n_tg);
      for (int b = 0; b < n_blk; ++b)
        for (int tg = 0; tg < n_tg; ++tg)
          for (int i = 0; i < 16; ++i) acc[b][tg][i] = _mm512_setzero_ps();
      for (std::int64_t k0 = 0; k0 < n; k0 += kKChunk) {
        const std::int64_t k1 = std::min(n, k0 + kKChunk);
        for (int b = 0; b < n_blk; ++b)
          for (int tg = 0; tg < n_tg; ++tg)
            dot4x4(rows[b], xp + 4 * tg * ns, ns, k0, k1, acc[b][tg]);
      }
      for (int b = 0; b < n_blk; ++b) {
        const std::int64_t r = g0 + b * kRowBlock;
        const int nr = static_cast<int>(std::min<std::int64_t>(kRowBlock, g1 - r));
        for (int tg = 0; tg < n_tg; ++tg)
          for (int t = 0; t < 4 && t0 + 4 * tg + t < n_tok; ++t)
            for (int i = 0; i < nr; ++i) y[(t0 + 4 * tg + t) * y_stride + r + i] = hsum(acc[b][tg][i * 4 + t]);
      }
    }
    // The remaining tokens one at a time.
    for (int b = 0; b < n_blk; ++b) {
      const std::int64_t r = g0 + b * kRowBlock;
      const int nr = static_cast<int>(std::min<std::int64_t>(kRowBlock, g1 - r));
      for (std::int64_t t = n_tok4; t < n_tok; ++t) {
        float out[kRowBlock];
        dot4(rows[b][0], rows[b][1], rows[b][2], rows[b][3], x + t * x_stride, n, out);
        float* yt = y + t * y_stride + r;
        for (int i = 0; i < nr; ++i) yt[i] = out[i];
      }
    }
  }
}

thread_local std::vector<float> tls_scratch;

float* scratch_for(std::int64_t n_in) {
  // 64-byte aligned: unaligned 512-bit loads split cache lines (half the
  // FMA rate measured on Zen 5).
  const auto need = static_cast<std::size_t>((kGroupRows + kTokBlock) * padded(n_in)) + 16;
  if (tls_scratch.size() < need) tls_scratch.resize(need);
  const auto at = reinterpret_cast<std::uintptr_t>(tls_scratch.data());
  return reinterpret_cast<float*>((at + 63) & ~std::uintptr_t{63});
}

}  // namespace

void matmul_serial(const Weight& w, const float* x, std::int64_t n_tok, std::int64_t x_stride,
                   float* y, std::int64_t y_stride) {
  if (n_tok <= 0) return;
  matmul_rows(w, x, n_tok, x_stride, y, y_stride, 0, w.n_out, scratch_for(w.n_in));
}

void matmul(ThreadPool& pool, const Weight& w, const float* x, std::int64_t n_tok,
            std::int64_t x_stride, float* y, std::int64_t y_stride) {
  if (n_tok <= 0) return;
  if (!can_dequantize(w.type)) {
    throw std::invalid_argument("matmul: unsupported weight type " +
                                std::string(gguf::type_traits(w.type).name));
  }
  // Long token runs in slices: every row group re-reads its tokens' inputs,
  // which stay in L3 only for a few hundred tokens (2,048 x 2,048 floats
  // are 16 MB). The split does not change any result.
  constexpr std::int64_t kTokSlice = 512;
  if (n_tok > kTokSlice + kTokSlice / 2) {
    for (std::int64_t t0 = 0; t0 < n_tok; t0 += kTokSlice) {
      const std::int64_t nt = std::min(kTokSlice, n_tok - t0);
      matmul(pool, w, x + t0 * x_stride, nt, x_stride, y + t0 * y_stride, y_stride);
    }
    return;
  }
  // Grain: whole row blocks, sized so each thread gets several chunks.
  const std::int64_t blocks = (w.n_out + kRowBlock - 1) / kRowBlock;
  // Few rows and many tokens (e.g. 260 x 8192 against a prefill chunk):
  // tasks of one row group and a token range, so every thread has work.
  // Results do not depend on the split (a token's outputs come from the
  // same lanes whichever path or block computes them).
  const std::int64_t gr = group_rows_for(w.n_in);
  const std::int64_t groups = (w.n_out + gr - 1) / gr;
  if (n_tok >= 2 * kTokBlock && groups < pool.size() * 4) {
    const std::int64_t want = (pool.size() * 8 + groups - 1) / groups;
    const std::int64_t n_tc = std::min<std::int64_t>(want, (n_tok + kTokBlock - 1) / kTokBlock);
    const std::int64_t tc = ((n_tok + n_tc - 1) / n_tc + kTokBlock - 1) / kTokBlock * kTokBlock;
    const std::int64_t n_chunks = (n_tok + tc - 1) / tc;
    pool.parallel_for(groups * n_chunks, 1, [&](std::int64_t b, std::int64_t e, int) {
      for (std::int64_t i = b; i < e; ++i) {
        const std::int64_t r0 = (i / n_chunks) * gr, r1 = std::min(w.n_out, r0 + gr);
        const std::int64_t t0 = (i % n_chunks) * tc, t1 = std::min(n_tok, t0 + tc);
        matmul_rows(w, x + t0 * x_stride, t1 - t0, x_stride, y + t0 * y_stride, y_stride, r0, r1,
                    scratch_for(w.n_in));
      }
    });
    return;
  }
  const std::int64_t grain = std::max<std::int64_t>(1, blocks / (pool.size() * 8));
  pool.parallel_for(blocks, grain, [&](std::int64_t b0, std::int64_t b1, int) {
    const std::int64_t r0 = b0 * kRowBlock;
    const std::int64_t r1 = std::min(w.n_out, b1 * kRowBlock);
    matmul_rows(w, x, n_tok, x_stride, y, y_stride, r0, r1, scratch_for(w.n_in));
  });
}

float dot(const float* a, const float* b, std::int64_t n) noexcept {
  __m512 acc = _mm512_setzero_ps();
  std::int64_t k = 0;
  for (; k + 16 <= n; k += 16) {
    acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + k), _mm512_loadu_ps(b + k), acc);
  }
  float s = hsum(acc);
  for (; k < n; ++k) s += a[k] * b[k];
  return s;
}

void rms_norm(const float* x, const float* w, float* y, std::int64_t n, float eps) noexcept {
  double sum = 0.0;
  for (std::int64_t i = 0; i < n; ++i) sum += static_cast<double>(x[i]) * x[i];
  const float scale = static_cast<float>(1.0 / std::sqrt(sum / static_cast<double>(n) + eps));
  if (w) {
    for (std::int64_t i = 0; i < n; ++i) y[i] = x[i] * scale * w[i];
  } else {
    for (std::int64_t i = 0; i < n; ++i) y[i] = x[i] * scale;
  }
}

void l2_clip(float* x, std::int64_t n, float t) noexcept {
  double sum = 0.0;
  for (std::int64_t i = 0; i < n; ++i) sum += static_cast<double>(x[i]) * x[i];
  const double norm = std::sqrt(sum);
  const float scale = static_cast<float>(t / std::max(norm, static_cast<double>(t)));
  for (std::int64_t i = 0; i < n; ++i) x[i] *= scale;
}

void softmax(float* x, std::int64_t n) noexcept {
  float mx = -std::numeric_limits<float>::infinity();
  for (std::int64_t i = 0; i < n; ++i) mx = std::max(mx, x[i]);
  double sum = 0.0;
  for (std::int64_t i = 0; i < n; ++i) {
    x[i] = std::exp(x[i] - mx);
    sum += x[i];
  }
  const float inv = static_cast<float>(1.0 / sum);
  for (std::int64_t i = 0; i < n; ++i) x[i] *= inv;
}

}  // namespace doli::cpu
