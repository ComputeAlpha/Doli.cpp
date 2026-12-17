#include "backend/cpu/q8_gemm.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>

#include <immintrin.h>

#include "backend/cpu/quant.h"

namespace doli::cpu {

namespace {

constexpr int kBlock = 32;
constexpr std::int64_t kTokChunk = 64;  // tokens per task

template <typename T>
T* aligned_array(std::size_t n) {
  void* p = std::aligned_alloc(64, std::max<std::size_t>(64, (n * sizeof(T) + 63) & ~std::size_t{63}));
  if (!p) throw std::bad_alloc();
  return static_cast<T*>(p);
}

float fp16_round(float x) {
  // Round to nearest FP16 and back (F16C).
  return _cvtsh_ss(_cvtss_sh(x, _MM_FROUND_TO_NEAREST_INT));
}

// TT tokens against one 16-row group, all blocks.
template <int TT>
void kernel(const PackedQ8& w, const QuantizedActs& x, std::int64_t g, std::int64_t t0, float* y,
            std::int64_t y_stride) {
  const std::int64_t blocks = w.n_in() / kBlock;
  __m512 facc[TT];
  for (int t = 0; t < TT; ++t) facc[t] = _mm512_setzero_ps();
  const std::int8_t* xq[TT];
  const float* xd[TT];
  const std::int32_t* xc[TT];
  for (int t = 0; t < TT; ++t) {
    xq[t] = x.q(t0 + t);
    xd[t] = x.d(t0 + t);
    xc[t] = x.corr(t0 + t);
  }
  for (std::int64_t b = 0; b < blocks; ++b) {
    const auto* wq = reinterpret_cast<const __m512i*>(w.q(g, b));
    __m512i wv[8];
    for (int j = 0; j < 8; ++j) wv[j] = _mm512_load_si512(wq + j);
    const __m512 wd = _mm512_load_ps(w.d(g, b));
    for (int t = 0; t < TT; ++t) {
      const auto* xb = reinterpret_cast<const std::int32_t*>(xq[t] + b * kBlock);
      __m512i acc = _mm512_set1_epi32(xc[t][b]);
      for (int j = 0; j < 8; ++j) {
        acc = _mm512_dpbusd_epi32(acc, wv[j], _mm512_set1_epi32(xb[j]));
      }
      facc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_mul_ps(wd, _mm512_set1_ps(xd[t][b])),
                                facc[t]);
    }
  }
  for (int t = 0; t < TT; ++t) {
    _mm512_storeu_ps(y + (t0 + t) * y_stride + g * kQ8Rows, facc[t]);
  }
}

void run_tokens(const PackedQ8& w, const QuantizedActs& x, std::int64_t g, std::int64_t t0,
                std::int64_t t1, float* y, std::int64_t y_stride) {
  std::int64_t t = t0;
  for (; t + 8 <= t1; t += 8) kernel<8>(w, x, g, t, y, y_stride);
  switch (t1 - t) {
    case 7: kernel<7>(w, x, g, t, y, y_stride); break;
    case 6: kernel<6>(w, x, g, t, y, y_stride); break;
    case 5: kernel<5>(w, x, g, t, y, y_stride); break;
    case 4: kernel<4>(w, x, g, t, y, y_stride); break;
    case 3: kernel<3>(w, x, g, t, y, y_stride); break;
    case 2: kernel<2>(w, x, g, t, y, y_stride); break;
    case 1: kernel<1>(w, x, g, t, y, y_stride); break;
    default: break;
  }
}

}  // namespace

void PackedQ8::Free::operator()(void* p) const noexcept { std::free(p); }

bool PackedQ8::packable(const Weight& w) noexcept {
  return w.type == gguf::GgmlType::Q8_0 && w.n_in % kBlock == 0 && w.n_out % kQ8Rows == 0 &&
         w.n_in > 0 && w.n_out > 0;
}

std::size_t PackedQ8::bytes() const noexcept {
  return static_cast<std::size_t>(n_out_ * n_in_) +
         static_cast<std::size_t>(n_out_ * blocks_) * sizeof(float);
}

PackedQ8 PackedQ8::pack(const Weight& w) {
  if (!packable(w)) throw std::invalid_argument("PackedQ8: weight is not a packable Q8_0 matrix");
  PackedQ8 p;
  p.n_in_ = w.n_in;
  p.n_out_ = w.n_out;
  p.blocks_ = w.n_in / kBlock;
  const std::int64_t groups = w.n_out / kQ8Rows;
  p.q_.reset(aligned_array<std::uint8_t>(static_cast<std::size_t>(w.n_out * w.n_in)));
  p.d_.reset(aligned_array<float>(static_cast<std::size_t>(w.n_out * p.blocks_)));
  for (std::int64_t g = 0; g < groups; ++g) {
    for (std::int64_t r = 0; r < kQ8Rows; ++r) {
      const auto* row = reinterpret_cast<const BlockQ8_0*>(w.row(g * kQ8Rows + r));
      for (std::int64_t b = 0; b < p.blocks_; ++b) {
        auto* dst = p.q_.get() + (static_cast<std::size_t>(g * p.blocks_ + b) << 9);
        for (int j = 0; j < 8; ++j) {
          for (int i = 0; i < 4; ++i) {
            dst[(j * kQ8Rows + r) * 4 + i] =
                static_cast<std::uint8_t>(static_cast<int>(row[b].qs[4 * j + i]) + 128);
          }
        }
        p.d_[static_cast<std::size_t>((g * p.blocks_ + b) * kQ8Rows + r)] = fp16_to_fp32(row[b].d);
      }
    }
  }
  return p;
}

void quantize_row_q8_0(const float* x, std::int8_t* q, float* d, std::int64_t n) {
  for (std::int64_t b = 0; b < n / kBlock; ++b) {
    const float* xb = x + b * kBlock;
    const __m512 v0 = _mm512_loadu_ps(xb);
    const __m512 v1 = _mm512_loadu_ps(xb + 16);
    const float amax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(v0), _mm512_abs_ps(v1)));
    d[b] = fp16_round(amax / 127.f);
    const float id = amax != 0.0f ? 127.f / amax : 0.0f;
    const __m512 m = _mm512_set1_ps(id);
    const __m512i q0 = _mm512_cvt_roundps_epi32(_mm512_mul_ps(v0, m),
                                                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512i q1 = _mm512_cvt_roundps_epi32(_mm512_mul_ps(v1, m),
                                                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(q + b * kBlock), _mm512_cvtsepi32_epi8(q0));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(q + b * kBlock + 16), _mm512_cvtsepi32_epi8(q1));
  }
}

void QuantizedActs::quantize(ThreadPool& pool, const float* x, std::int64_t n_tok,
                             std::int64_t x_stride, std::int64_t n_in) {
  quantize(&pool, x, n_tok, x_stride, n_in);
}

void QuantizedActs::quantize(ThreadPool* pool, const float* x, std::int64_t n_tok,
                             std::int64_t x_stride, std::int64_t n_in) {
  if (n_in % kBlock != 0) throw std::invalid_argument("QuantizedActs: n_in must be a multiple of 32");
  n_tok_ = n_tok;
  n_in_ = n_in;
  blocks_ = n_in / kBlock;
  const auto need = static_cast<std::size_t>(n_tok * n_in);
  const auto need_blocks = static_cast<std::size_t>(n_tok * blocks_);
  if (need > cap_) {
    q_.reset(new std::int8_t[need]);
    cap_ = need;
  }
  if (need_blocks > cap_blocks_) {
    d_.reset(new float[need_blocks]);
    corr_.reset(new std::int32_t[need_blocks]);
    cap_blocks_ = need_blocks;
  }
  auto rows = [&](std::int64_t t0, std::int64_t t1, int) {
    for (std::int64_t t = t0; t < t1; ++t) {
      std::int8_t* q = q_.get() + t * n_in;
      float* d = d_.get() + t * blocks_;
      quantize_row_q8_0(x + t * x_stride, q, d, n_in);
      std::int32_t* c = corr_.get() + t * blocks_;
      for (std::int64_t b = 0; b < blocks_; ++b) {
        std::int32_t s = 0;
        for (int i = 0; i < kBlock; ++i) s += q[b * kBlock + i];
        c[b] = -128 * s;
      }
    }
  };
  if (pool) {
    pool->parallel_for(n_tok, 4, rows);
  } else {
    rows(0, n_tok, 0);
  }
}

void gemm_q8(ThreadPool& pool, const PackedQ8& w, const QuantizedActs& x, float* y,
             std::int64_t y_stride) {
  if (x.n_in() != w.n_in()) throw std::invalid_argument("gemm_q8: input width mismatch");
  const std::int64_t n_tok = x.n_tok();
  if (n_tok <= 0) return;
  const std::int64_t groups = w.n_out() / kQ8Rows;
  const std::int64_t chunks = (n_tok + kTokChunk - 1) / kTokChunk;
  // Task i: token chunk i / groups, row group i % groups. Threads working at
  // the same time share one token chunk.
  pool.parallel_for(groups * chunks, 1, [&](std::int64_t i0, std::int64_t i1, int) {
    for (std::int64_t i = i0; i < i1; ++i) {
      const std::int64_t c = i / groups;
      const std::int64_t g = i % groups;
      run_tokens(w, x, g, c * kTokChunk, std::min(n_tok, (c + 1) * kTokChunk), y, y_stride);
    }
  });
}

}  // namespace doli::cpu
