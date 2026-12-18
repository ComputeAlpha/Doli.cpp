#include "graph/qwen4/cpu_session.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>

#include <immintrin.h>

#include "backend/cpu/quant.h"

namespace doli::qwen4 {

namespace {

using i64 = std::int64_t;
using Buf = std::vector<float>;
using cpu::Weight;

inline std::size_t sz(i64 v) { return static_cast<std::size_t>(v); }

// Elementwise functions as ggml computes them (ggml-cpu vec.h, unary-ops).
inline float silu(float x) { return x / (1.0f + std::exp(-x)); }
inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float softplus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

// FP16 storage: round to nearest even, as the oracle's F16 cache rows.
inline std::uint16_t to_f16(float x) {
  return static_cast<std::uint16_t>(_cvtss_sh(x, _MM_FROUND_TO_NEAREST_INT));
}
inline float from_f16(std::uint16_t h) { return _cvtsh_ss(h); }

void store_f16(const float* x, std::uint16_t* y, i64 n) {
  i64 i = 0;
  for (; i + 16 <= n; i += 16) {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i),
                        _mm512_cvtps_ph(_mm512_loadu_ps(x + i), _MM_FROUND_TO_NEAREST_INT));
  }
  for (; i < n; ++i) y[i] = to_f16(x[i]);
}

// Dot product of f32 a with f16 b; n a multiple of 16.
inline float dot_f16(const float* a, const std::uint16_t* b, i64 n) {
  __m512 acc = _mm512_setzero_ps();
  for (i64 i = 0; i < n; i += 16) {
    const __m512 bv = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i)));
    acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), bv, acc);
  }
  return _mm512_reduce_add_ps(acc);
}

// y += a * x, x in f16; n a multiple of 16.
inline void axpy_f16(float* y, const std::uint16_t* x, float a, i64 n) {
  const __m512 av = _mm512_set1_ps(a);
  for (i64 i = 0; i < n; i += 16) {
    const __m512 xv = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i)));
    _mm512_storeu_ps(y + i, _mm512_fmadd_ps(av, xv, _mm512_loadu_ps(y + i)));
  }
}

// ggml_rms_norm: the mean of squares accumulated in double, the scale in float.
void rms_norm(const float* x, const float* w, float* y, i64 n, float eps) {
  double sum = 0.0;
  for (i64 i = 0; i < n; ++i) sum += static_cast<double>(x[i]) * x[i];
  const float mean = static_cast<float>(sum / static_cast<double>(n));
  const float scale = 1.0f / std::sqrt(mean + eps);
  if (w) {
    for (i64 i = 0; i < n; ++i) y[i] = x[i] * scale * w[i];
  } else {
    for (i64 i = 0; i < n; ++i) y[i] = x[i] * scale;
  }
}

// Rotary embedding of the first n_rot dimensions of a head (NEOX pairing:
// i with i + n_rot / 2), as ggml's interleaved M-RoPE computes it. The angle
// of pair i comes from one of the time, height and width positions (sector i
// modulo 3, within 3 * section); text tokens use the same position for all.
// Angles are built by repeated multiplication in float, as ggml does.
struct Rope {
  std::vector<float> cs;  // [n_rot / 2][cos, sin]

  Rope(const HParams& hp, const std::int64_t pos[4]) : cs(sz(hp.n_rot)) {
    const int n_dims = hp.n_rot;
    const float theta_scale = std::pow(hp.rope_base, -2.0f / static_cast<float>(n_dims));
    const auto& s = hp.rope_sections;
    const int sect_dims = s[0] + s[1] + s[2] + s[3];
    float th[4] = {static_cast<float>(pos[0]), static_cast<float>(pos[1]),
                   static_cast<float>(pos[2]), static_cast<float>(pos[3])};
    for (int i0 = 0; i0 < n_dims; i0 += 2) {
      const int sector = (i0 / 2) % sect_dims;
      float theta;
      if (sector % 3 == 1 && sector < 3 * s[1]) theta = th[1];
      else if (sector % 3 == 2 && sector < 3 * s[2]) theta = th[2];
      else if (sector % 3 == 0 && sector < 3 * s[0]) theta = th[0];
      else theta = th[3];
      cs[sz(i0)] = std::cos(theta);
      cs[sz(i0 + 1)] = std::sin(theta);
      for (float& t : th) t *= theta_scale;
    }
  }

  void apply(float* x, int n_rot) const {
    const int half = n_rot / 2;
    for (int i = 0; i < half; ++i) {
      const float c = cs[sz(2 * i)], s = cs[sz(2 * i + 1)];
      const float x0 = x[i], x1 = x[i + half];
      x[i] = x0 * c - x1 * s;
      x[i + half] = x0 * s + x1 * c;
    }
  }
};

Rope text_rope(const HParams& hp, i64 p) {
  const std::int64_t pos[4] = {p, p, p, 0};
  return Rope(hp, pos);
}

}  // namespace

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

struct CpuSession::Impl {
  struct Layer {
    // GDN: convolution history [ssm_conv - 1][channels] (oldest first) and
    // the recurrent state, per value head [dim][dim] stored transposed as
    // ggml does: s[j * dim + i] = S[i][j].
    Buf conv, state;
    // QSA: K and V rows [max_ctx][n_embd_kv], raw indexer keys
    // [max_ctx][idx_dim] and pooled block keys [max_ctx / kpool][idx_dim],
    // all FP16.
    std::vector<std::uint16_t> k, v, idx_raw, idx_pool;
  };
  std::vector<Layer> layers;
  Buf ple_hist;                    // [ple_hist][hc_width], oldest first
  std::vector<std::int32_t> toks;  // the sequence's tokens as the n-gram hash sees them
};

CpuSession::CpuSession(const Model& model, cpu::ThreadPool& pool, Options options)
    : model_(model), pool_(pool), opt_(options), impl_(std::make_unique<Impl>()) {
  const auto& hp = model_.hp;
  if (opt_.ubatch <= 0 || opt_.max_ctx <= 0) throw std::invalid_argument("bad session options");
  impl_->layers.resize(sz(hp.n_layer));
  for (int il = 0; il < hp.n_layer; ++il) {
    auto& L = impl_->layers[sz(il)];
    if (hp.is_recurrent[sz(il)]) {
      L.conv.assign(sz(i64{hp.ssm_conv - 1} * hp.ssm_channels()), 0.0f);
      L.state.assign(sz(i64{hp.ssm_v_heads} * hp.ssm_dim * hp.ssm_dim), 0.0f);
    } else {
      L.k.assign(sz(opt_.max_ctx * hp.n_embd_kv()), 0);
      L.v.assign(sz(opt_.max_ctx * hp.n_embd_kv()), 0);
      L.idx_raw.assign(sz(opt_.max_ctx * hp.idx_dim), 0);
      L.idx_pool.assign(sz((opt_.max_ctx / hp.kpool + 1) * hp.idx_dim), 0);
    }
  }
  impl_->ple_hist.assign(sz(i64{hp.ple_hist()} * hp.hc_width()), 0.0f);
}

CpuSession::~CpuSession() = default;

void CpuSession::reset() {
  n_past_ = 0;
  for (auto& L : impl_->layers) {
    std::fill(L.conv.begin(), L.conv.end(), 0.0f);
    std::fill(L.state.begin(), L.state.end(), 0.0f);
  }
  std::fill(impl_->ple_hist.begin(), impl_->ple_hist.end(), 0.0f);
  impl_->toks.clear();
}

std::vector<std::int32_t> CpuSession::ngram_rows(const HParams& hp,
                                                 std::span<const std::int32_t> history) {
  if (history.empty()) throw std::invalid_argument("ngram_rows: empty history");
  const int n = hp.ple_ngram;
  const i64 last = static_cast<i64>(history.size()) - 1;
  // ctx[s]: the token s positions back. An EOS among the predecessors, or
  // the start of the sequence, turns it and everything before it into EOS;
  // the token's own EOS does not cut its context.
  if (n < 2 || n > kMaxNgram) throw std::invalid_argument("ngram_rows: bad n-gram size");
  std::array<std::int64_t, kMaxNgram> ctx{};
  ctx[0] = history[sz(last)];
  bool cut = false;
  for (int s = 1; s < n; ++s) {
    const i64 i = last - s;
    const std::int32_t t = cut || i < 0 ? -1 : history[sz(i)];
    cut = cut || t < 0 || t == hp.ple_eos;
    ctx[sz(s)] = cut ? hp.ple_eos : t;
  }
  std::vector<std::int32_t> rows(sz(hp.n_ple_heads()));
  for (int g = 2; g <= n; ++g) {
    std::uint64_t mixed = static_cast<std::uint64_t>(ctx[0]) * hp.ple_multipliers[0];
    for (int j = 1; j < g; ++j) mixed ^= static_cast<std::uint64_t>(ctx[sz(j)]) * hp.ple_multipliers[sz(j)];
    const int base = (g - 2) * hp.ple_heads_per_ngram;
    for (int h = 0; h < hp.ple_heads_per_ngram; ++h) {
      const int hi = base + h;
      rows[sz(hi)] = static_cast<std::int32_t>(mixed % hp.ple_vocab[sz(hi)] + hp.ple_offsets[sz(hi)]);
    }
  }
  return rows;
}

std::vector<float> CpuSession::decode(std::span<const std::int32_t> tokens, bool all_logits) {
  if (tokens.empty()) return {};
  if (n_past_ + static_cast<i64>(tokens.size()) > opt_.max_ctx)
    throw std::length_error("qwen4 CpuSession: context full");
  std::vector<float> out;
  const i64 n = static_cast<i64>(tokens.size());
  for (i64 b = 0; b < n; b += opt_.ubatch) {
    const i64 e = std::min<i64>(n, b + opt_.ubatch);
    const bool last_chunk = e == n;
    const Rows rows = all_logits ? Rows::kAll : (last_chunk ? Rows::kLast : Rows::kNone);
    auto logits = forward(tokens.subspan(sz(b), sz(e - b)), b, rows);
    out.insert(out.end(), logits.begin(), logits.end());
  }
  return out;
}

// ---------------------------------------------------------------------------
// Forward pass of one chunk
// ---------------------------------------------------------------------------

namespace {

struct Ctx {
  const Model& m;
  const HParams& hp;
  cpu::ThreadPool& pool;
  i64 T;          // tokens in this chunk
  i64 p0;         // position of the first one
  bool round;     // Options::ggml_rounding
};

// Options::ggml_rounding: x (n rows of w.n_in, stride apart) rounded to what
// ggml's CPU matmul for w's type dots it as, packed into out. Q8_0 and
// IQ4_NL weights take Q8_0 (blocks of 32, d = amax / 127 in F16); K-quants
// take Q8_K (blocks of 256, d = -max / 127 in f32, the signed extreme);
// BF16 and F16 weights take their own type; F32 stays exact.
void round_like_ggml(gguf::GgmlType wt, const float* x, i64 n, i64 stride, i64 K, Buf& out) {
  using gguf::GgmlType;
  out.resize(sz(n * K));
  for (i64 t = 0; t < n; ++t) {
    const float* xr = x + t * stride;
    float* o = out.data() + t * K;
    switch (wt) {
      case GgmlType::Q8_0:
      case GgmlType::IQ4_NL:
        for (i64 b = 0; b < K; b += 32) {
          float amax = 0.0f;
          for (i64 j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(xr[b + j]));
          const float d = amax / 127.0f;
          const float id = d != 0.0f ? 1.0f / d : 0.0f;
          const float d16 = from_f16(to_f16(d));
          for (i64 j = 0; j < 32; ++j) o[b + j] = std::nearbyint(xr[b + j] * id) * d16;
        }
        break;
      case GgmlType::Q2_K:
      case GgmlType::Q3_K:
      case GgmlType::Q4_K:
      case GgmlType::Q5_K:
      case GgmlType::Q6_K:
      case GgmlType::IQ4_XS:
        for (i64 b = 0; b < K; b += 256) {
          float amax = 0.0f, mx = 0.0f;
          for (i64 j = 0; j < 256; ++j) {
            if (std::fabs(xr[b + j]) > amax) {
              amax = std::fabs(xr[b + j]);
              mx = xr[b + j];
            }
          }
          if (amax == 0.0f) {
            std::fill(o + b, o + b + 256, 0.0f);
            continue;
          }
          const float iscale = -127.0f / mx;
          for (i64 j = 0; j < 256; ++j)
            o[b + j] = std::min(127.0f, std::nearbyint(iscale * xr[b + j])) / iscale;
        }
        break;
      case GgmlType::BF16:
        for (i64 j = 0; j < K; ++j) {
          std::uint32_t u;
          std::memcpy(&u, xr + j, 4);
          u = (u + (0x7fffu + ((u >> 16) & 1u))) & 0xffff0000u;
          std::memcpy(o + j, &u, 4);
        }
        break;
      case GgmlType::F16:
        for (i64 j = 0; j < K; ++j) o[j] = from_f16(to_f16(xr[j]));
        break;
      default:
        std::memcpy(o, xr, sz(K) * sizeof(float));
    }
  }
}

void matmul_any(cpu::ThreadPool* pool, bool round, const Weight& w, const float* x, i64 n,
                i64 x_stride, float* y, i64 y_stride) {
  Buf tmp;
  if (round) {
    round_like_ggml(w.type, x, n, x_stride, w.n_in, tmp);
    x = tmp.data();
    x_stride = w.n_in;
  }
  if (pool) cpu::matmul(*pool, w, x, n, x_stride, y, y_stride);
  else cpu::matmul_serial(w, x, n, x_stride, y, y_stride);
}

void matmul(Ctx& c, const Weight& w, const float* x, i64 x_stride, float* y, i64 y_stride,
            i64 n = -1) {
  matmul_any(&c.pool, c.round, w, x, n < 0 ? c.T : n, x_stride, y, y_stride);
}

// Hyper-connection mixer (build_hc_mix): RMS-norm each stream with its own
// gamma, a low-rank sigmoid gate per value, the mean of the gated streams.
// down_inject holds the hc_rank bottleneck rows, then (with inject) one
// scatter weight per stream. cur: [T][n_embd]; inject: [T][hc] or null.
void hc_mix(Ctx& c, const float* res, const float* w_norm, const Weight& down, const Weight& up,
            float* cur, float* inject, i64 rows) {
  const i64 E = c.hp.n_embd, HC = c.hp.hc, HW = c.hp.hc_width(), R = c.hp.hc_rank;
  const i64 NL = down.n_out;  // R (+ HC)
  Buf xn(sz(rows * HW)), lo(sz(rows * NL)), gate(sz(rows * HW));
  c.pool.parallel_for(rows * HC, 16, [&](i64 b, i64 e, int) {
    for (i64 i = b; i < e; ++i)
      rms_norm(res + i * E, w_norm + (i % HC) * E, xn.data() + i * E, E, c.hp.rms_eps);
  });
  matmul_any(&c.pool, c.round, down, xn.data(), rows, HW, lo.data(), NL);
  const float inv = 1.0f / static_cast<float>(HC);
  for (i64 t = 0; t < rows; ++t) {
    float* l = lo.data() + t * NL;
    for (i64 j = 0; j < NL; ++j) l[j] *= inv;
    if (inject) {
      for (i64 s = 0; s < HC; ++s) inject[t * HC + s] = l[R + s];
    }
    for (i64 j = 0; j < R; ++j) l[j] = silu(l[j]);
  }
  matmul_any(&c.pool, c.round, up, lo.data(), rows, NL, gate.data(), HW);
  c.pool.parallel_for(rows, 1, [&](i64 b, i64 e, int) {
    for (i64 t = b; t < e; ++t) {
      float* o = cur + t * E;
      const float* x = xn.data() + t * HW;
      const float* g = gate.data() + t * HW;
      for (i64 d = 0; d < E; ++d) o[d] = x[d] * sigmoid(g[d]);
      for (i64 s = 1; s < HC; ++s) {
        for (i64 d = 0; d < E; ++d) o[d] += x[s * E + d] * sigmoid(g[s * E + d]);
      }
      for (i64 d = 0; d < E; ++d) o[d] *= inv;
    }
  });
}

// res[t][s] += 2 * sigmoid(inject[t][s]) * out[t] (build_hc_combine).
void hc_combine(Ctx& c, float* res, const float* out, const float* inject) {
  const i64 E = c.hp.n_embd, HC = c.hp.hc;
  c.pool.parallel_for(c.T, 1, [&](i64 b, i64 e, int) {
    for (i64 t = b; t < e; ++t) {
      for (i64 s = 0; s < HC; ++s) {
        const float w = 2.0f * sigmoid(inject[t * HC + s]);
        float* r = res + (t * HC + s) * E;
        const float* o = out + t * E;
        for (i64 d = 0; d < E; ++d) r[d] += o[d] * w;
      }
    }
  });
}

}  // namespace

std::vector<float> CpuSession::forward(std::span<const std::int32_t> tokens, std::int64_t first,
                                       Rows want) {
  const Model& m = model_;
  const HParams& hp = m.hp;
  Ctx c{m, hp, pool_, static_cast<i64>(tokens.size()), n_past_, opt_.ggml_rounding};
  const i64 T = c.T, E = hp.n_embd, HC = hp.hc, HW = hp.hc_width();
  Impl& st = *impl_;

  // Embeddings, copied into every stream. Rows given directly (images) stand
  // in for the lookup; the n-gram hash sees the image token there.
  Buf res(sz(T * HW));
  std::vector<std::int32_t> hash_tok(sz(T));
  {
    Buf emb(sz(E));
    for (i64 t = 0; t < T; ++t) {
      const float* row = input_row(first + t);
      if (row) {
        std::memcpy(emb.data(), row, sz(E) * sizeof(float));
        hash_tok[sz(t)] = hp.ple_image;
      } else {
        const std::int32_t tok = tokens[sz(t)];
        if (tok < 0 || tok >= hp.n_vocab) throw std::out_of_range("token id out of range");
        cpu::dequantize_row(m.tok_embd.type, m.tok_embd.row(tok), emb.data(), E);
        hash_tok[sz(t)] = tok;
      }
      for (i64 s = 0; s < HC; ++s) std::memcpy(res.data() + (t * HC + s) * E, emb.data(), sz(E) * sizeof(float));
    }
  }
  const std::size_t hist_before = st.toks.size();
  st.toks.insert(st.toks.end(), hash_tok.begin(), hash_tok.end());

  Buf cur(sz(T * E)), out(sz(T * E)), inject(sz(T * HC));

  for (int il = 0; il < hp.n_layer; ++il) {
    const LayerWeights& L = m.layers[sz(il)];
    auto& S = st.layers[sz(il)];

    // ---------------------------------------------------------------- PLE
    if (il == hp.ple_layer) {
      const i64 NH = hp.n_ple_heads(), PD = hp.ple_head_dim, PW = hp.ple_width();
      const i64 HIST = hp.ple_hist(), K = hp.ple_conv_kernel, DIL = hp.ple_ngram;
      Buf emb(sz(T * PW)), key(sz(T * HW)), value(sz(T * E));
      pool_.parallel_for(T, 1, [&](i64 b, i64 e, int) {
        for (i64 t = b; t < e; ++t) {
          const auto hist = std::span<const std::int32_t>(st.toks).subspan(0, hist_before + sz(t) + 1);
          const auto rows = ngram_rows(hp, hist);
          for (i64 h = 0; h < NH; ++h) {
            cpu::dequantize_row(m.ple_table.type, m.ple_table.row(rows[sz(h)]),
                                emb.data() + t * PW + h * PD, PD);
          }
        }
      });
      matmul(c, L.ple_key, emb.data(), PW, key.data(), HW);
      matmul(c, L.ple_value, emb.data(), PW, value.data(), E);
      // Gate per stream from the normed key and the normed residual; the
      // gated value, normed again, feeds a dilated causal convolution.
      Buf gated(sz(T * HW)), padded(sz((HIST + T) * HW));
      std::memcpy(padded.data(), st.ple_hist.data(), sz(HIST * HW) * sizeof(float));
      pool_.parallel_for(T, 1, [&](i64 b, i64 e, int) {
        Buf kn(sz(E)), qn(sz(E));
        for (i64 t = b; t < e; ++t) {
          for (i64 s = 0; s < HC; ++s) {
            rms_norm(key.data() + t * HW + s * E, L.ple_norm_key + s * E, kn.data(), E, hp.rms_eps);
            rms_norm(res.data() + (t * HC + s) * E, L.ple_norm_query + s * E, qn.data(), E, hp.rms_eps);
            float sum = 0.0f;
            for (i64 d = 0; d < E; ++d) sum += kn[sz(d)] * qn[sz(d)];
            const float sc = sum / std::sqrt(static_cast<float>(E));
            const float mag = std::sqrt(std::max(std::abs(sc), 1e-6f));
            const float sgn = sc > 0.0f ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
            const float g = sigmoid(sgn * mag);
            float* gv = gated.data() + t * HW + s * E;
            for (i64 d = 0; d < E; ++d) gv[d] = value[sz(t * E + d)] * g;
            rms_norm(gv, L.ple_norm_conv + s * E, padded.data() + (HIST + t) * HW + s * E, E, hp.rms_eps);
          }
        }
      });
      // out[t][ch] = sum_k w[ch][k] * padded[t + k * DIL][ch], then SiLU.
      pool_.parallel_for(HW, 256, [&](i64 b, i64 e, int) {
        for (i64 ch = b; ch < e; ++ch) {
          const float* w = L.ple_conv1d + ch * K;
          for (i64 t = 0; t < T; ++t) {
            float sum = 0.0f;
            for (i64 k = 0; k < K; ++k) sum += w[k] * padded[sz((t + k * DIL) * HW + ch)];
            const float y = silu(sum);
            const i64 s = ch / E, d = ch % E;
            res[sz((t * HC + s) * E + d)] += gated[sz(t * HW + ch)] + y;
          }
        }
      });
      std::memcpy(st.ple_hist.data(), padded.data() + T * HW, sz(HIST * HW) * sizeof(float));
    }

    // -------------------------------------------------------- token mixer
    hc_mix(c, res.data(), L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, cur.data(),
           inject.data(), T);
    if (trace_) trace_("hc_mixed_attn", il, cur.data(), T, E);

    if (L.recurrent) {
      // Gated DeltaNet (build_layer_attn_linear).
      const i64 C = hp.ssm_channels(), V = hp.ssm_v(), D = hp.ssm_dim;
      const i64 HK = hp.ssm_k_heads, HV = hp.ssm_v_heads, NC = hp.ssm_conv;
      Buf qkvz(sz(T * (C + V))), ba(sz(T * 2 * HV));
      matmul(c, L.qkv_gate, cur.data(), E, qkvz.data(), C + V);
      matmul(c, L.ssm_beta_alpha, cur.data(), E, ba.data(), 2 * HV);

      // Causal convolution over [history; new] per channel, then SiLU.
      Buf conv(sz(T * C));
      pool_.parallel_for(C, 256, [&](i64 b, i64 e, int) {
        std::vector<float> win(sz(NC - 1 + T));
        for (i64 ch = b; ch < e; ++ch) {
          for (i64 j = 0; j < NC - 1; ++j) win[sz(j)] = S.conv[sz(j * C + ch)];
          for (i64 t = 0; t < T; ++t) win[sz(NC - 1 + t)] = qkvz[sz(t * (C + V) + ch)];
          const float* w = L.ssm_conv1d + ch * NC;
          for (i64 t = 0; t < T; ++t) {
            float sum = 0.0f;
            for (i64 k = 0; k < NC; ++k) sum += win[sz(t + k)] * w[k];
            conv[sz(t * C + ch)] = silu(sum);
          }
          for (i64 j = 0; j < NC - 1; ++j) S.conv[sz(j * C + ch)] = win[sz(T + j)];
        }
      });
      if (trace_) trace_("conv_output_silu", il, conv.data(), T, C);

      // L2-normalise q and k per head (build_gdn_l2_norm: rms_norm with
      // eps / n, scaled by 1 / sqrt(n)).
      pool_.parallel_for(T, 1, [&](i64 b, i64 e, int) {
        const float inv = 1.0f / std::sqrt(static_cast<float>(D));
        for (i64 t = b; t < e; ++t) {
          for (i64 h = 0; h < 2 * HK; ++h) {
            float* x = conv.data() + t * C + h * D;
            rms_norm(x, nullptr, x, D, hp.rms_eps / static_cast<float>(D));
            for (i64 i = 0; i < D; ++i) x[i] *= inv;
          }
        }
      });

      // The delta rule per value head; value head h reads query/key head
      // h % HK (ggml_gated_delta_net). Output scaled by 1 / sqrt(D).
      Buf o(sz(T * V));
      pool_.parallel_for(HV, 1, [&](i64 b, i64 e, int) {
        std::vector<float> delta(sz(D));
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        for (i64 h = b; h < e; ++h) {
          float* s_ = S.state.data() + h * D * D;
          const i64 hk = h % HK;
          for (i64 t = 0; t < T; ++t) {
            const float* q = conv.data() + t * C + hk * D;
            const float* k = conv.data() + t * C + HK * D + hk * D;
            const float* v = conv.data() + t * C + 2 * HK * D + h * D;
            const float beta = sigmoid(ba[sz(t * 2 * HV + h)]);
            const float alpha = ba[sz(t * 2 * HV + HV + h)];
            const float g = softplus(alpha + L.ssm_dt_bias[h]) * L.ssm_a[h];
            const float decay = std::exp(g);
            for (i64 i = 0; i < D * D; ++i) s_[i] *= decay;
            for (i64 j = 0; j < D; ++j) delta[sz(j)] = (v[j] - cpu::dot(s_ + j * D, k, D)) * beta;
            for (i64 j = 0; j < D; ++j) {
              float* row = s_ + j * D;
              const float dj = delta[sz(j)];
              for (i64 i = 0; i < D; ++i) row[i] += k[i] * dj;
            }
            float* out_h = o.data() + t * V + h * D;
            for (i64 j = 0; j < D; ++j) out_h[j] = cpu::dot(s_ + j * D, q, D) * scale;
          }
        }
      });

      if (trace_) trace_("attn_output", il, o.data(), T, V);
      // RMS norm per head, times a sigmoid of z (Qwen3-Next uses SiLU).
      pool_.parallel_for(T, 1, [&](i64 b, i64 e, int) {
        for (i64 t = b; t < e; ++t) {
          for (i64 h = 0; h < HV; ++h) {
            float* x = o.data() + t * V + h * D;
            const float* z = qkvz.data() + t * (C + V) + C + h * D;
            rms_norm(x, L.ssm_norm, x, D, hp.rms_eps);
            for (i64 i = 0; i < D; ++i) x[i] *= sigmoid(z[i]);
          }
        }
      });
      if (trace_) trace_("final_output", il, o.data(), T, V);
      matmul(c, L.ssm_out, o.data(), V, out.data(), E);
      if (trace_) trace_("linear_attn_out", il, out.data(), T, E);
    } else {
      // QSA (build_layer_attn): the indexer picks blocks, attention runs
      // over the picked blocks' tokens plus the query's own partial block.
      const i64 H = hp.n_head, HKV = hp.n_head_kv, D = hp.head_dim, KV = hp.n_embd_kv();
      const i64 I = hp.idx_dim, IH = hp.idx_head, P = hp.kpool;
      const i64 n_top = hp.idx_top_k / P;
      Buf qf(sz(T * H * 2 * D)), kr(sz(T * KV)), vr(sz(T * KV)), iq(sz(T * IH * I)), ik(sz(T * I));
      matmul(c, L.wq, cur.data(), E, qf.data(), H * 2 * D);
      matmul(c, L.wk, cur.data(), E, kr.data(), KV);
      matmul(c, L.wv, cur.data(), E, vr.data(), KV);
      matmul(c, L.idx_q, cur.data(), E, iq.data(), IH * I);
      matmul(c, L.idx_k, cur.data(), E, ik.data(), I);

      // Queries (normed, rotated; the gate kept apart), keys (normed,
      // rotated) and values into the cache; raw indexer keys into theirs.
      Buf q(sz(T * H * D));
      pool_.parallel_for(T, 1, [&](i64 b, i64 e, int) {
        for (i64 t = b; t < e; ++t) {
          const i64 p = c.p0 + t;
          const Rope rope = text_rope(hp, p);
          for (i64 h = 0; h < H; ++h) {
            float* qh = q.data() + (t * H + h) * D;
            rms_norm(qf.data() + (t * H + h) * 2 * D, L.q_norm, qh, D, hp.rms_eps);
            rope.apply(qh, hp.n_rot);
          }
          for (i64 g = 0; g < HKV; ++g) {
            float* kh = kr.data() + t * KV + g * D;
            rms_norm(kh, L.k_norm, kh, D, hp.rms_eps);
            rope.apply(kh, hp.n_rot);
          }
          store_f16(kr.data() + t * KV, S.k.data() + p * KV, KV);
          store_f16(vr.data() + t * KV, S.v.data() + p * KV, KV);
          store_f16(ik.data() + t * I, S.idx_raw.data() + p * I, I);
          for (i64 h = 0; h < IH; ++h) {
            float* qh = iq.data() + (t * IH + h) * I;
            rms_norm(qh, L.idx_q_norm, qh, I, hp.rms_eps);
            rope.apply(qh, hp.n_rot);
          }
        }
      });

      // Pooled keys of the blocks this chunk completes: the mean of the
      // members' raw keys, RMS-normed, rotated to the block's first position.
      const i64 nb0 = c.p0 / P, nb1 = (c.p0 + T) / P;
      pool_.parallel_for(nb1 - nb0, 1, [&](i64 b, i64 e, int) {
        Buf acc(sz(I));
        for (i64 blk = nb0 + b; blk < nb0 + e; ++blk) {
          for (i64 d = 0; d < I; ++d) acc[sz(d)] = from_f16(S.idx_raw[sz((blk * P) * I + d)]);
          for (i64 j = 1; j < P; ++j) {
            for (i64 d = 0; d < I; ++d) acc[sz(d)] += from_f16(S.idx_raw[sz((blk * P + j) * I + d)]);
          }
          for (i64 d = 0; d < I; ++d) acc[sz(d)] *= 1.0f / static_cast<float>(P);
          rms_norm(acc.data(), L.idx_k_norm, acc.data(), I, hp.rms_eps);
          text_rope(hp, blk * P).apply(acc.data(), hp.n_rot);
          store_f16(acc.data(), S.idx_pool.data() + blk * I, I);
        }
      });

      // Selection per query: blocks complete at its position, scored
      // sum_h ReLU(q_h . k_block) / sqrt(I); the top n_top, then its own
      // incomplete block's tokens.
      const i64 max_sel = n_top * P + P - 1;
      std::vector<std::int32_t> sel(sz(T * max_sel));
      std::vector<i64> n_sel(sz(T));
      pool_.parallel_for(T, 1, [&](i64 b, i64 e, int) {
        std::vector<float> score;
        std::vector<std::int32_t> order;
        const float w = 1.0f / std::sqrt(static_cast<float>(I));
        for (i64 t = b; t < e; ++t) {
          const i64 p = c.p0 + t;
          const i64 n_vis = (p + 1) / P;
          std::int32_t* out_sel = sel.data() + t * max_sel;
          i64 n = 0;
          order.resize(sz(n_vis));
          std::iota(order.begin(), order.end(), 0);
          if (n_vis > n_top) {
            score.resize(sz(n_vis));
            for (i64 blk = 0; blk < n_vis; ++blk) {
              float s = 0.0f;
              for (i64 h = 0; h < IH; ++h) {
                const float d = dot_f16(iq.data() + (t * IH + h) * I, S.idx_pool.data() + blk * I, I);
                s += w * std::max(d, 0.0f);
              }
              score[sz(blk)] = s;
            }
            // Highest scores first; ties go to the earlier block.
            std::nth_element(order.begin(), order.begin() + n_top, order.end(),
                             [&](std::int32_t a, std::int32_t bb) {
                               return score[sz(a)] != score[sz(bb)] ? score[sz(a)] > score[sz(bb)] : a < bb;
                             });
            order.resize(sz(n_top));
            std::sort(order.begin(), order.end());
          }
          for (const std::int32_t blk : order) {
            for (i64 j = 0; j < P; ++j) out_sel[n++] = static_cast<std::int32_t>(blk * P + j);
          }
          for (i64 pp = n_vis * P; pp <= p; ++pp) out_sel[n++] = static_cast<std::int32_t>(pp);
          n_sel[sz(t)] = n;
        }
      });

      // Attention per (token, head) over the selected rows, gated.
      Buf attn(sz(T * H * D));
      const float kq_scale = 1.0f / std::sqrt(static_cast<float>(D));
      const i64 group = H / HKV;
      pool_.parallel_for(T * H, 1, [&](i64 b, i64 e, int) {
        std::vector<float> wts, qr;
        for (i64 i = b; i < e; ++i) {
          const i64 t = i / H, h = i % H, g = h / group;
          const std::int32_t* cells = sel.data() + t * max_sel;
          const i64 n = n_sel[sz(t)];
          const float* qh = q.data() + (t * H + h) * D;
          if (c.round) {  // ggml's CPU flash attention dots an F16 query
            qr.resize(sz(D));
            for (i64 d = 0; d < D; ++d) qr[sz(d)] = from_f16(to_f16(qh[d]));
            qh = qr.data();
          }
          wts.resize(sz(n));
          float mx = -std::numeric_limits<float>::infinity();
          for (i64 j = 0; j < n; ++j) {
            wts[sz(j)] = dot_f16(qh, S.k.data() + i64{cells[j]} * KV + g * D, D) * kq_scale;
            mx = std::max(mx, wts[sz(j)]);
          }
          double sum = 0.0;
          for (i64 j = 0; j < n; ++j) {
            wts[sz(j)] = std::exp(wts[sz(j)] - mx);
            sum += wts[sz(j)];
          }
          const float inv = static_cast<float>(1.0 / sum);
          float* oh = attn.data() + (t * H + h) * D;
          std::fill(oh, oh + D, 0.0f);
          for (i64 j = 0; j < n; ++j) axpy_f16(oh, S.v.data() + i64{cells[j]} * KV + g * D, wts[sz(j)] * inv, D);
          const float* gate = qf.data() + (t * H + h) * 2 * D + D;
          for (i64 d = 0; d < D; ++d) oh[d] *= sigmoid(gate[d]);
        }
      });
      matmul(c, L.wo, attn.data(), H * D, out.data(), E);
    }
    hc_combine(c, res.data(), out.data(), inject.data());

    // ---------------------------------------------------------------- MoE
    hc_mix(c, res.data(), L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, cur.data(), inject.data(), T);
    if (trace_) trace_("hc_mixed_ffn", il, cur.data(), T, E);
    {
      const i64 NE = hp.n_expert, KU = hp.n_expert_used, FF = hp.n_ff_exp, FS = hp.n_ff_shexp;
      // Router: softmax over all experts, the top KU, weights renormalised.
      Buf logits(sz(T * NE));
      matmul(c, L.gate_inp, cur.data(), E, logits.data(), NE);
      if (trace_) trace_("ffn_moe_logits", il, logits.data(), T, NE);
      std::vector<int> sel(sz(T * KU));
      Buf wsel(sz(T * KU));
      for (i64 t = 0; t < T; ++t) {
        float* p = logits.data() + t * NE;
        cpu::softmax(p, NE);
        std::vector<int> order(sz(NE));
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + KU, order.end(),
                          [&](int a, int bb) { return p[a] != p[bb] ? p[a] > p[bb] : a < bb; });
        float sum = 0.0f;
        for (i64 k = 0; k < KU; ++k) sum += p[order[sz(k)]];
        sum = std::max(sum, 6.103515625e-5f);
        for (i64 k = 0; k < KU; ++k) {
          sel[sz(t * KU + k)] = order[sz(k)];
          wsel[sz(t * KU + k)] = p[order[sz(k)]] / sum;
        }
      }
      // Experts, each evaluated once on all its tokens; results per routing
      // slot, summed in slot order.
      std::vector<std::vector<std::pair<i64, i64>>> by_expert(sz(NE));  // (token, slot)
      for (i64 t = 0; t < T; ++t)
        for (i64 k = 0; k < KU; ++k) by_expert[sz(sel[sz(t * KU + k)])].emplace_back(t, k);
      std::vector<int> active;
      for (i64 ex = 0; ex < NE; ++ex)
        if (!by_expert[sz(ex)].empty()) active.push_back(static_cast<int>(ex));
      Buf slot_out(sz(T * KU * E));
      pool_.parallel_for(static_cast<i64>(active.size()), 1, [&](i64 b, i64 e, int) {
        Buf xin, g, u, y;
        for (i64 a = b; a < e; ++a) {
          const int ex = active[sz(a)];
          const auto& list = by_expert[sz(ex)];
          const i64 nr = static_cast<i64>(list.size());
          xin.resize(sz(nr * E));
          g.resize(sz(nr * FF));
          u.resize(sz(nr * FF));
          y.resize(sz(nr * E));
          for (i64 r = 0; r < nr; ++r)
            std::memcpy(xin.data() + r * E, cur.data() + list[sz(r)].first * E, sz(E) * sizeof(float));
          matmul_any(nullptr, c.round, LayerWeights::expert(L.gate_exps, ex), xin.data(), nr, E,
                     g.data(), FF);
          matmul_any(nullptr, c.round, LayerWeights::expert(L.up_exps, ex), xin.data(), nr, E, u.data(),
                     FF);
          for (i64 i = 0; i < nr * FF; ++i) g[sz(i)] = silu(g[sz(i)]) * u[sz(i)];
          matmul_any(nullptr, c.round, LayerWeights::expert(L.down_exps, ex), g.data(), nr, FF,
                     y.data(), E);
          for (i64 r = 0; r < nr; ++r) {
            const auto [t, k] = list[sz(r)];
            std::memcpy(slot_out.data() + (t * KU + k) * E, y.data() + r * E, sz(E) * sizeof(float));
          }
        }
      });
      // Shared expert with its own sigmoid gate.
      Buf gs(sz(T * FS)), us(sz(T * FS)), ds(sz(T * E));
      matmul(c, L.gate_shexp, cur.data(), E, gs.data(), FS);
      matmul(c, L.up_shexp, cur.data(), E, us.data(), FS);
      for (i64 i = 0; i < T * FS; ++i) gs[sz(i)] = silu(gs[sz(i)]) * us[sz(i)];
      matmul(c, L.down_shexp, gs.data(), FS, ds.data(), E);
      pool_.parallel_for(T, 1, [&](i64 b, i64 e, int) {
        for (i64 t = b; t < e; ++t) {
          float* o = out.data() + t * E;
          std::fill(o, o + E, 0.0f);
          for (i64 k = 0; k < KU; ++k) {
            const float w = wsel[sz(t * KU + k)];
            const float* y = slot_out.data() + (t * KU + k) * E;
            for (i64 d = 0; d < E; ++d) o[d] += y[d] * w;
          }
          const float sg = sigmoid(cpu::dot(L.gate_inp_shexp, cur.data() + t * E, E));
          for (i64 d = 0; d < E; ++d) o[d] += ds[sz(t * E + d)] * sg;
        }
      });
    }
    if (trace_) trace_("ffn_out", il, out.data(), T, E);
    hc_combine(c, res.data(), out.data(), inject.data());
    if (trace_) trace_("l_out", il, res.data(), T, HW);
  }
  n_past_ += T;

  if (want == Rows::kNone) return {};
  // Final mixer (it replaces the output norm), then the LM head, for the
  // last token or all of them.
  const i64 rows = want == Rows::kAll ? T : 1;
  Buf head(sz(rows * E));
  hc_mix(c, res.data() + (T - rows) * HW, m.out_hc_norm, m.out_hc_down, m.out_hc_up, head.data(),
         nullptr, rows);
  if (trace_) trace_("result_norm", -1, head.data(), rows, E);
  std::vector<float> logits(sz(rows * hp.n_vocab));
  matmul_any(&pool_, c.round, m.output, head.data(), rows, E, logits.data(), hp.n_vocab);
  return logits;
}

}  // namespace doli::qwen4
