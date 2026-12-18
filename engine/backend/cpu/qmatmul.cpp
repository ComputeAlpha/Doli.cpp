#include "backend/cpu/qmatmul.h"

#include <array>
#include <cstring>
#include <stdexcept>
#include <vector>

#include <immintrin.h>

#include "backend/cpu/quant.h"

namespace doli::cpu {

namespace {

using i64 = std::int64_t;
using gguf::GgmlType;

constexpr i64 kChunk = 64;  // weights per VNNI chunk (one zmm of bytes)

// One decoded 64-weight chunk of one row.
struct alignas(64) Chunk {
  __m512i wu;     // magnitudes, unsigned bytes
  __m512 ws;      // weight scale of each int32 lane (4 weights)
  __mmask64 neg;  // negative weights (signed formats)
  float mn[2];    // Q5_K: dmin * m of the two sub-blocks
};

inline float h2f(std::uint16_t h) { return _cvtsh_ss(h); }

// UE4M3 scale (halved, see quant.h) of every byte value.
const std::array<float, 256>& ue4m3_table() {
  static const std::array<float, 256> t = [] {
    std::array<float, 256> a{};
    for (int i = 0; i < 256; ++i) a[static_cast<std::size_t>(i)] = ue4m3_to_fp32_half(static_cast<std::uint8_t>(i));
    return a;
  }();
  return t;
}

void decode_q8_0(const std::byte* row, i64 c, Chunk& ch) {
  const auto* b = reinterpret_cast<const BlockQ8_0*>(row) + 2 * c;
  const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b[0].qs));
  const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b[1].qs));
  const __m512i w = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
  ch.neg = _mm512_movepi8_mask(w);
  ch.wu = _mm512_abs_epi8(w);  // |-128| reads as 128 unsigned
  ch.ws = _mm512_insertf32x8(_mm512_set1_ps(h2f(b[0].d)), _mm256_set1_ps(h2f(b[1].d)), 1);
  ch.mn[0] = ch.mn[1] = 0.0f;
}

void decode_nvfp4(const std::byte* row, i64 c, Chunk& ch, const float* ue4m3) {
  const auto* b = reinterpret_cast<const BlockNvfp4*>(row) + c;
  const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b->qs));
  const __m256i m4 = _mm256_set1_epi8(0x0F);
  const __m256i lo = _mm256_and_si256(raw, m4);
  const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4);
  // Sub-block s: qs[8s..8s+7], low nibbles elements 0-7, high nibbles 8-15.
  const __m512i z = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
  const __m512i codes = _mm512_permutexvar_epi64(_mm512_setr_epi64(0, 4, 1, 5, 2, 6, 3, 7), z);
  const __m512i abs_lut = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12));
  ch.wu = _mm512_shuffle_epi8(abs_lut, codes);
  ch.neg = _mm512_test_epi8_mask(codes, _mm512_set1_epi8(0x08));
  const __m128 s = _mm_setr_ps(ue4m3[b->d[0]], ue4m3[b->d[1]], ue4m3[b->d[2]], ue4m3[b->d[3]]);
  ch.ws = _mm512_permutexvar_ps(_mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3),
                                _mm512_castps128_ps512(s));
  ch.mn[0] = ch.mn[1] = 0.0f;
}

void scale_min_k4(int j, const std::uint8_t* q, int& d, int& m) {
  if (j < 4) {
    d = q[j] & 63;
    m = q[j + 4] & 63;
  } else {
    d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
  }
}

void decode_q5_k(const std::byte* row, i64 c, Chunk& ch) {
  const auto* b = reinterpret_cast<const BlockQ5_K*>(row) + c / 4;
  const int j = static_cast<int>(c % 4);
  const __m256i ql = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b->qs + 32 * j));
  const __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b->qh));
  const __m256i m4 = _mm256_set1_epi8(0x0F), one = _mm256_set1_epi8(1);
  const __m256i lo = _mm256_and_si256(ql, m4);
  const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(ql, 4), m4);
  // High bit of element l of sub-block 2j (2j+1): bit 2j (2j+1) of qh[l].
  const __m128i s_lo = _mm_cvtsi32_si128(2 * j), s_hi = _mm_cvtsi32_si128(2 * j + 1);
  const __m256i h_lo = _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(qh, s_lo), one), 4);
  const __m256i h_hi = _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(qh, s_hi), one), 4);
  ch.wu = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_or_si256(lo, h_lo)),
                             _mm256_or_si256(hi, h_hi), 1);
  ch.neg = 0;
  int sc0, m0, sc1, m1;
  scale_min_k4(2 * j, b->scales, sc0, m0);
  scale_min_k4(2 * j + 1, b->scales, sc1, m1);
  const float d = h2f(b->d), dmin = h2f(b->dmin);
  ch.ws = _mm512_insertf32x8(_mm512_set1_ps(d * static_cast<float>(sc0)),
                             _mm256_set1_ps(d * static_cast<float>(sc1)), 1);
  ch.mn[0] = dmin * static_cast<float>(m0);
  ch.mn[1] = dmin * static_cast<float>(m1);
}

// Q4_K: as Q5_K without the high bits.
void decode_q4_k(const std::byte* row, i64 c, Chunk& ch) {
  const auto* b = reinterpret_cast<const BlockQ4_K*>(row) + c / 4;
  const int j = static_cast<int>(c % 4);
  const __m256i ql = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b->qs + 32 * j));
  const __m256i m4 = _mm256_set1_epi8(0x0F);
  const __m256i lo = _mm256_and_si256(ql, m4);
  const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(ql, 4), m4);
  ch.wu = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
  ch.neg = 0;
  int sc0, m0, sc1, m1;
  scale_min_k4(2 * j, b->scales, sc0, m0);
  scale_min_k4(2 * j + 1, b->scales, sc1, m1);
  const float d = h2f(b->d), dmin = h2f(b->dmin);
  ch.ws = _mm512_insertf32x8(_mm512_set1_ps(d * static_cast<float>(sc0)),
                             _mm256_set1_ps(d * static_cast<float>(sc1)), 1);
  ch.mn[0] = dmin * static_cast<float>(m0);
  ch.mn[1] = dmin * static_cast<float>(m1);
}

void decode_rows(const Weight& w, i64 r0, int nr, Chunk* out) {
  const i64 nc = w.n_in / kChunk;
  const float* ue4m3 = ue4m3_table().data();
  for (int r = 0; r < nr; ++r) {
    const std::byte* row = w.row(r0 + r);
    Chunk* o = out + r * nc;
    switch (w.type) {
      case GgmlType::Q8_0:
        for (i64 c = 0; c < nc; ++c) decode_q8_0(row, c, o[c]);
        break;
      case GgmlType::NVFP4:
        for (i64 c = 0; c < nc; ++c) decode_nvfp4(row, c, o[c], ue4m3);
        break;
      case GgmlType::Q5_K:
        for (i64 c = 0; c < nc; ++c) decode_q5_k(row, c, o[c]);
        break;
      case GgmlType::Q4_K:
        for (i64 c = 0; c < nc; ++c) decode_q4_k(row, c, o[c]);
        break;
      default:
        throw std::logic_error("qmm: not a quantized type");
    }
  }
}

// NR decoded rows against NT tokens.
template <int NR, int NT, bool kMin>
void dot_tile(const Chunk* dec, i64 nc, const QuantizedActs& q, const std::int32_t* toks, i64 i0,
              float* y, i64 y_stride, i64 r0) {
  __m512 acc[NR][NT];
  float macc[NR][NT];
  const std::int8_t* xq[NT];
  const float* xd[NT];
  const std::int32_t* xc[NT];
  for (int t = 0; t < NT; ++t) {
    const i64 tok = toks ? toks[i0 + t] : i0 + t;
    xq[t] = q.q(tok);
    xd[t] = q.d(tok);
    xc[t] = q.corr(tok);
    for (int r = 0; r < NR; ++r) {
      acc[r][t] = _mm512_setzero_ps();
      macc[r][t] = 0.0f;
    }
  }
  const __m512i zero = _mm512_setzero_si512();
  for (i64 c = 0; c < nc; ++c) {
    __m512i xv[NT];
    __m512 xs[NT];
    for (int t = 0; t < NT; ++t) {
      xv[t] = _mm512_loadu_si512(xq[t] + c * kChunk);
      xs[t] = _mm512_insertf32x8(_mm512_set1_ps(xd[t][2 * c]), _mm256_set1_ps(xd[t][2 * c + 1]), 1);
    }
    for (int r = 0; r < NR; ++r) {
      const Chunk& ch = dec[r * nc + c];
      for (int t = 0; t < NT; ++t) {
        const __m512i xsg = _mm512_mask_sub_epi8(xv[t], ch.neg, zero, xv[t]);
        const __m512i i = _mm512_dpbusd_epi32(zero, ch.wu, xsg);
        acc[r][t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(i), _mm512_mul_ps(ch.ws, xs[t]), acc[r][t]);
      }
    }
    if constexpr (kMin) {
      // sum_k w x over a sub-block also carries -min * sum(x); sum(q) = -corr / 128.
      for (int t = 0; t < NT; ++t) {
        const float s0 = xd[t][2 * c] * static_cast<float>(xc[t][2 * c]) * (1.0f / 128.0f);
        const float s1 = xd[t][2 * c + 1] * static_cast<float>(xc[t][2 * c + 1]) * (1.0f / 128.0f);
        for (int r = 0; r < NR; ++r) {
          const Chunk& ch = dec[r * nc + c];
          macc[r][t] += ch.mn[0] * s0 + ch.mn[1] * s1;
        }
      }
    }
  }
  for (int t = 0; t < NT; ++t) {
    float* yr = y + (i0 + t) * y_stride + r0;
    for (int r = 0; r < NR; ++r) yr[r] = _mm512_reduce_add_ps(acc[r][t]) + macc[r][t];
  }
}

template <int NR, bool kMin>
void dot_rows(const Chunk* dec, i64 nc, const QuantizedActs& q, const std::int32_t* toks, i64 n,
              float* y, i64 y_stride, i64 r0) {
  i64 i = 0;
  for (; i + 4 <= n; i += 4) dot_tile<NR, 4, kMin>(dec, nc, q, toks, i, y, y_stride, r0);
  switch (n - i) {
    case 3: dot_tile<NR, 3, kMin>(dec, nc, q, toks, i, y, y_stride, r0); break;
    case 2: dot_tile<NR, 2, kMin>(dec, nc, q, toks, i, y, y_stride, r0); break;
    case 1: dot_tile<NR, 1, kMin>(dec, nc, q, toks, i, y, y_stride, r0); break;
    default: break;
  }
}

template <bool kMin>
void dot_any(int nr, const Chunk* dec, i64 nc, const QuantizedActs& q, const std::int32_t* toks,
             i64 n, float* y, i64 y_stride, i64 r0) {
  switch (nr) {
    case 4: dot_rows<4, kMin>(dec, nc, q, toks, n, y, y_stride, r0); break;
    case 3: dot_rows<3, kMin>(dec, nc, q, toks, n, y, y_stride, r0); break;
    case 2: dot_rows<2, kMin>(dec, nc, q, toks, n, y, y_stride, r0); break;
    case 1: dot_rows<1, kMin>(dec, nc, q, toks, n, y, y_stride, r0); break;
    default: throw std::logic_error("qmm: tile rows");
  }
}

}  // namespace

bool qmm_quantized(const Weight& w) noexcept {
  switch (w.type) {
    case GgmlType::Q8_0:
    case GgmlType::NVFP4:
    case GgmlType::Q5_K:
    case GgmlType::Q4_K:
      return w.n_in > 0 && w.n_in % kChunk == 0 && w.n_in % gguf::type_traits(w.type).block_size == 0;
    default:
      return false;
  }
}

void qmm_rows(const Weight& w, const QmmInput& x, const std::int32_t* toks, i64 n, i64 r0, i64 r1,
              float* y, i64 y_stride) {
  if (n <= 0 || r1 <= r0) return;
  if (r0 < 0 || r1 > w.n_out) throw std::out_of_range("qmm_rows: rows");
  if (!qmm_quantized(w)) {
    if (!x.f) throw std::invalid_argument("qmm_rows: f32 activations required");
    Weight sub = w;
    sub.data = w.row(r0);
    sub.n_out = r1 - r0;
    for (i64 i = 0; i < n; ++i) {
      const i64 tok = toks ? toks[i] : i;
      matmul_serial(sub, x.f + tok * x.f_stride, 1, x.f_stride, y + i * y_stride + r0, y_stride);
    }
    return;
  }
  if (!x.q || x.q->n_in() != w.n_in) throw std::invalid_argument("qmm_rows: quantized activations");
  const i64 nc = w.n_in / kChunk;
  thread_local std::vector<Chunk> dec;
  if (dec.size() < static_cast<std::size_t>(kQmmRowTile * nc)) dec.resize(static_cast<std::size_t>(kQmmRowTile * nc));
  const bool has_min = w.type == GgmlType::Q5_K || w.type == GgmlType::Q4_K;
  for (i64 r = r0; r < r1; r += kQmmRowTile) {
    const int nr = static_cast<int>(std::min<i64>(kQmmRowTile, r1 - r));
    decode_rows(w, r, nr, dec.data());
    if (has_min) {
      dot_any<true>(nr, dec.data(), nc, *x.q, toks, n, y, y_stride, r);
    } else {
      dot_any<false>(nr, dec.data(), nc, *x.q, toks, n, y, y_stride, r);
    }
  }
}

}  // namespace doli::cpu
