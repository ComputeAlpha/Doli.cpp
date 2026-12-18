#include "graph/qwen4/fast_cpu_session.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "backend/cpu/ops.h"
#include "backend/cpu/quant.h"
#include "graph/qwen4/cpu_experts.h"
#include "graph/qwen4/cpu_ops.h"

namespace doli::qwen4 {

namespace {

using namespace cpu_ops;
using Buf = std::vector<float>;
using cpu::Weight;

// Calls with at most this many tokens are "decode-sized": spread over blocks
// and dimensions rather than tokens.
constexpr i64 kSmallT = 4;

// FP16 cache storage from calloc: large blocks come as untouched zero pages,
// so only the positions written take RAM.
struct F16Cache {
  struct Free {
    void operator()(std::uint16_t* p) const noexcept { std::free(p); }
  };
  std::unique_ptr<std::uint16_t, Free> p;
  std::size_t n = 0;
  void allocate(std::size_t count) {
    p.reset(static_cast<std::uint16_t*>(std::calloc(count, sizeof(std::uint16_t))));
    if (!p) throw std::bad_alloc();
    n = count;
  }
  std::uint16_t* data() noexcept { return p.get(); }
  const std::uint16_t* data() const noexcept { return p.get(); }
  std::uint16_t& operator[](std::size_t i) noexcept { return p.get()[i]; }
  std::uint16_t operator[](std::size_t i) const noexcept { return p.get()[i]; }
};

}  // namespace

struct FastCpuSession::Impl {
  struct Layer {
    Buf conv, state;                       // GDN, as the reference
    F16Cache k, v, idx_raw, idx_pool;      // QSA, FP16 as the reference
    HostExperts experts;                   // every expert, from the model
  };
  std::vector<Layer> layers;
  Buf ple_hist;
  std::vector<std::int32_t> toks;
  CpuExperts cpu_experts;

  // Per-chunk scratch, sized for the ubatch.
  Buf res, cur, out, inject, xn, lo, gate;
  Buf qkvz, ba, conv, o;
  Buf qf, kr, vr, iq, ik, q, attn;
  std::vector<std::int32_t> sel;
  std::vector<i64> n_sel;
  Buf scores;       // decode: one query's block scores
  std::vector<std::int32_t> sel_cand;  // decode: per-chunk top blocks
  Buf scores_attn;  // decode: attention weights [kSmallT][n_head][max_sel]
  Buf logits_r, wsel, gs, us, ds;
  std::vector<int> sel_e;

  // Snapshot validity, as the CUDA session's: floors[e] is the position the
  // session went back to when epoch e ended.
  std::uint64_t epoch = 0;
  std::vector<i64> floors;
  void rewind_to(i64 p) {
    floors.push_back(p);
    ++epoch;
  }
};

class FastCpuSession::SessionSnapshot final : public graph::DecodeSession::Snapshot {
 public:
  std::int64_t position() const noexcept override { return pos; }
  std::size_t bytes() const noexcept override { return total; }

  const FastCpuSession* owner = nullptr;
  i64 pos = 0;
  std::uint64_t epoch = 0;
  bool caches = false;
  std::vector<std::int32_t> toks;
  Positions positions;
  std::vector<float> f32;                   // states, histories, in layer order
  std::vector<std::uint16_t> f16;           // with caches: rows below pos
  std::size_t total = 0;
};

FastCpuSession::FastCpuSession(const Model& model, cpu::ThreadPool& pool, Options options)
    : model_(model), pool_(pool), opt_(options), impl_(std::make_unique<Impl>()) {
  const auto& hp = model_.hp;
  if (opt_.ubatch <= 0 || opt_.max_ctx <= 0 || opt_.sel_chunk <= 0) throw std::invalid_argument("bad session options");
  Impl& im = *impl_;
  im.layers.resize(sz(hp.n_layer));
  for (int il = 0; il < hp.n_layer; ++il) {
    auto& L = im.layers[sz(il)];
    const LayerWeights& W = model_.layers[sz(il)];
    if (hp.is_recurrent[sz(il)]) {
      L.conv.assign(sz(i64{hp.ssm_conv - 1} * hp.ssm_channels()), 0.0f);
      L.state.assign(sz(i64{hp.ssm_v_heads} * hp.ssm_dim * hp.ssm_dim), 0.0f);
    } else {
      L.k.allocate(sz(opt_.max_ctx * hp.n_embd_kv()));
      L.v.allocate(sz(opt_.max_ctx * hp.n_embd_kv()));
      L.idx_raw.allocate(sz(opt_.max_ctx * hp.idx_dim));
      L.idx_pool.allocate(sz((opt_.max_ctx / hp.kpool + 1) * hp.idx_dim));
    }
    auto& X = L.experts;
    X.gate = W.gate_exps;
    X.up = W.up_exps;
    X.down = W.down_exps;
    X.gate_p.resize(sz(hp.n_expert));
    X.up_p.resize(sz(hp.n_expert));
    X.down_p.resize(sz(hp.n_expert));
    for (int e = 0; e < hp.n_expert; ++e) {
      X.gate_p[sz(e)] = LayerWeights::expert(W.gate_exps, e).data;
      X.up_p[sz(e)] = LayerWeights::expert(W.up_exps, e).data;
      X.down_p[sz(e)] = LayerWeights::expert(W.down_exps, e).data;
    }
  }
  im.ple_hist.assign(sz(i64{hp.ple_hist()} * hp.hc_width()), 0.0f);
  im.cpu_experts.precision = CpuExperts::Precision::kF32;

  const i64 U = opt_.ubatch, E = hp.n_embd, HC = hp.hc, HW = hp.hc_width();
  const i64 NL = std::max(model_.layers[0].hc_attn_down_inject.n_out, model_.out_hc_down.n_out);
  const i64 C = hp.ssm_channels(), V = hp.ssm_v(), HV = hp.ssm_v_heads;
  const i64 H = hp.n_head, D = hp.head_dim, KV = hp.n_embd_kv(), I = hp.idx_dim, IH = hp.idx_head;
  const i64 P = hp.kpool, n_top = hp.idx_top_k / P, max_sel = n_top * P + P - 1;
  const i64 NE = hp.n_expert, KU = hp.n_expert_used, FS = hp.n_ff_shexp;
  im.res.resize(sz(U * HW));
  im.cur.resize(sz(U * E));
  im.out.resize(sz(U * E));
  im.inject.resize(sz(U * HC));
  im.xn.resize(sz(U * HW));
  im.lo.resize(sz(U * NL));
  im.gate.resize(sz(U * HW));
  im.qkvz.resize(sz(U * (C + V)));
  im.ba.resize(sz(U * 2 * HV));
  im.conv.resize(sz(U * C));
  im.o.resize(sz(U * V));
  im.qf.resize(sz(U * H * 2 * D));
  im.kr.resize(sz(U * KV));
  im.vr.resize(sz(U * KV));
  im.iq.resize(sz(U * IH * I));
  im.ik.resize(sz(U * I));
  im.q.resize(sz(U * H * D));
  im.attn.resize(sz(U * H * D));
  im.sel.resize(sz(U * max_sel));
  im.n_sel.resize(sz(U));
  im.scores.resize(sz(opt_.max_ctx / P + 1));
  im.scores_attn.resize(sz(kSmallT * H * max_sel));
  im.logits_r.resize(sz(U * NE));
  im.wsel.resize(sz(U * KU));
  im.sel_e.resize(sz(U * KU));
  im.gs.resize(sz(U * FS));
  im.us.resize(sz(U * FS));
  im.ds.resize(sz(U * E));
}

FastCpuSession::~FastCpuSession() = default;

void FastCpuSession::reset() {
  n_past_ = 0;
  positions_.clear();
  for (auto& L : impl_->layers) {
    std::fill(L.conv.begin(), L.conv.end(), 0.0f);
    std::fill(L.state.begin(), L.state.end(), 0.0f);
  }
  std::fill(impl_->ple_hist.begin(), impl_->ple_hist.end(), 0.0f);
  impl_->toks.clear();
  impl_->rewind_to(0);
}

std::size_t FastCpuSession::cache_bytes(const HParams& hp, std::int64_t max_ctx) {
  int n_qsa = 0;
  for (int il = 0; il < hp.n_layer; ++il) n_qsa += hp.is_recurrent[sz(il)] ? 0 : 1;
  const i64 per_layer = max_ctx * (2 * hp.n_embd_kv() + hp.idx_dim) + (max_ctx / hp.kpool + 1) * hp.idx_dim;
  return sz(per_layer * n_qsa) * sizeof(std::uint16_t);
}

void FastCpuSession::set_position_for_timing(std::int64_t pos) {
  positions_.clear();
  if (pos < 0 || pos + 1 > opt_.max_ctx) throw std::length_error("qwen4 FastCpuSession: position beyond max_ctx");
  reset();
  const HParams& hp = model_.hp;
  const i64 KV = hp.n_embd_kv(), I = hp.idx_dim, nb = pos / hp.kpool;
  // Rows and keys from a fixed generator, in (-1, 1): the selection then
  // picks blocks spread over the whole context, as at a real fill.
  auto fill = [&](std::uint16_t* dst, i64 n, std::uint64_t seed) {
    pool_.parallel_for(n, 1 << 16, [&](i64 b, i64 e, int) {
      std::uint64_t x = seed ^ (static_cast<std::uint64_t>(b) * 0x9e3779b97f4a7c15ull) ^ 0x2545f4914f6cdd1dull;
      for (i64 i = b; i < e; ++i) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        dst[i] = to_f16(static_cast<float>(static_cast<std::int64_t>(x >> 40) - (1 << 23)) / float(1 << 23));
      }
    });
  };
  for (int il = 0; il < hp.n_layer; ++il) {
    auto& L = impl_->layers[sz(il)];
    if (hp.is_recurrent[sz(il)]) continue;
    const auto seed = static_cast<std::uint64_t>(il) << 32;
    fill(L.k.data(), pos * KV, seed + 1);
    fill(L.v.data(), pos * KV, seed + 2);
    fill(L.idx_raw.data(), pos * I, seed + 3);
    fill(L.idx_pool.data(), nb * I, seed + 4);
  }
  impl_->toks.assign(sz(pos), 0);
  n_past_ = pos;
}

graph::TopK FastCpuSession::step(std::int32_t token, int k) {
  if (k < 1 || k > graph::kMaxTopK) throw std::invalid_argument("qwen4 step: bad k");
  const auto logits = decode(std::span<const std::int32_t>(&token, 1));
  const i64 n = static_cast<i64>(logits.size());
  // Fixed partition: per-part top-k, max and sum, merged in part order.
  constexpr i64 kParts = 32;
  const i64 per = (n + kParts - 1) / kParts;
  struct Part {
    std::vector<std::int32_t> ids;
    float mx = -std::numeric_limits<float>::infinity();
    double sum = 0;
  };
  std::vector<Part> parts(sz(kParts));
  auto better = [&](std::int32_t a, std::int32_t b) {
    const float la = logits[sz(a)], lb = logits[sz(b)];
    return la > lb || (la == lb && a < b);
  };
  pool_.parallel_for(kParts, 1, [&](i64 b, i64 e, int) {
    for (i64 p = b; p < e; ++p) {
      auto& Pt = parts[sz(p)];
      const i64 lo = p * per, hi = std::min(n, lo + per);
      if (lo >= hi) continue;
      for (i64 i = lo; i < hi; ++i) Pt.mx = std::max(Pt.mx, logits[sz(i)]);
      for (i64 i = lo; i < hi; ++i) Pt.sum += std::exp(static_cast<double>(logits[sz(i)] - Pt.mx));
      Pt.ids.resize(sz(hi - lo));
      std::iota(Pt.ids.begin(), Pt.ids.end(), static_cast<std::int32_t>(lo));
      const auto kk = std::min<std::size_t>(sz(k), Pt.ids.size());
      std::partial_sort(Pt.ids.begin(), Pt.ids.begin() + static_cast<std::ptrdiff_t>(kk), Pt.ids.end(), better);
      Pt.ids.resize(kk);
    }
  });
  float M = -std::numeric_limits<float>::infinity();
  for (const auto& Pt : parts) M = std::max(M, Pt.mx);
  double total = 0;
  std::vector<std::int32_t> cand;
  for (const auto& Pt : parts) {
    if (Pt.ids.empty()) continue;
    total += Pt.sum * std::exp(static_cast<double>(Pt.mx - M));
    cand.insert(cand.end(), Pt.ids.begin(), Pt.ids.end());
  }
  const auto kk = std::min<std::size_t>(sz(k), cand.size());
  std::partial_sort(cand.begin(), cand.begin() + static_cast<std::ptrdiff_t>(kk), cand.end(), better);
  cand.resize(kk);
  const float lse = M + static_cast<float>(std::log(total));
  graph::TopK out;
  out.ids = cand;
  out.logprobs.reserve(kk);
  for (auto id : cand) out.logprobs.push_back(logits[sz(id)] - lse);
  return out;
}

namespace {

// The regions a snapshot holds, in a fixed order: f32 (recurrent state and
// convolution history per GDN layer, then the n-gram history) and, with
// caches, f16 (each QSA layer's K, V and raw indexer rows below pos, and
// its pooled keys of the blocks complete there).
template <class Im, class F32, class F16>
void for_regions(const HParams& hp, Im& im, bool caches, i64 pos, F32&& f32, F16&& f16) {
  for (auto& L : im.layers) {
    if (!L.conv.empty()) {
      f32(L.conv.data(), L.conv.size());
      f32(L.state.data(), L.state.size());
    } else if (caches) {
      f16(L.k.data(), sz(pos * hp.n_embd_kv()));
      f16(L.v.data(), sz(pos * hp.n_embd_kv()));
      f16(L.idx_raw.data(), sz(pos * hp.idx_dim));
      f16(L.idx_pool.data(), sz(pos / hp.kpool * hp.idx_dim));
    }
  }
  f32(im.ple_hist.data(), im.ple_hist.size());
}

}  // namespace

std::unique_ptr<FastCpuSession::SessionSnapshot> FastCpuSession::save(bool caches) {
  Impl& im = *impl_;
  auto snap = std::make_unique<SessionSnapshot>();
  snap->owner = this;
  snap->pos = n_past_;
  snap->epoch = im.epoch;
  snap->caches = caches;
  snap->toks = im.toks;
  snap->positions = positions_;
  std::size_t n32 = 0, n16 = 0;
  for_regions(model_.hp, im, caches, n_past_, [&](float*, std::size_t n) { n32 += n; },
              [&](std::uint16_t*, std::size_t n) { n16 += n; });
  snap->f32.resize(n32);
  snap->f16.resize(n16);
  n32 = n16 = 0;
  for_regions(
      model_.hp, im, caches, n_past_,
      [&](float* p, std::size_t n) {
        std::memcpy(snap->f32.data() + n32, p, n * sizeof(float));
        n32 += n;
      },
      [&](std::uint16_t* p, std::size_t n) {
        std::memcpy(snap->f16.data() + n16, p, n * sizeof(std::uint16_t));
        n16 += n;
      });
  snap->total = n32 * sizeof(float) + n16 * sizeof(std::uint16_t) + snap->toks.size() * sizeof(std::int32_t);
  return snap;
}

std::unique_ptr<graph::DecodeSession::Snapshot> FastCpuSession::snapshot() { return save(false); }
std::unique_ptr<graph::DecodeSession::Snapshot> FastCpuSession::park() { return save(true); }

bool FastCpuSession::can_restore(const Snapshot& base) const {
  const auto* snap = dynamic_cast<const SessionSnapshot*>(&base);
  if (!snap || snap->owner != this) return false;
  if (snap->caches) return true;
  const Impl& im = *impl_;
  for (std::uint64_t e = snap->epoch; e < im.epoch; ++e)
    if (snap->pos > im.floors[sz(static_cast<i64>(e))]) return false;
  return snap->pos <= n_past_;
}

void FastCpuSession::restore(const Snapshot& base) {
  if (!can_restore(base))
    throw std::logic_error("qwen4 FastCpuSession: the snapshot is not this session's or its positions were rewritten");
  const auto& snap = static_cast<const SessionSnapshot&>(base);
  Impl& im = *impl_;
  std::size_t n32 = 0, n16 = 0;
  for_regions(
      model_.hp, im, snap.caches, snap.pos,
      [&](float* p, std::size_t n) {
        std::memcpy(p, snap.f32.data() + n32, n * sizeof(float));
        n32 += n;
      },
      [&](std::uint16_t* p, std::size_t n) {
        std::memcpy(p, snap.f16.data() + n16, n * sizeof(std::uint16_t));
        n16 += n;
      });
  im.toks = snap.toks;
  positions_ = snap.positions;
  positions_.truncate(snap.pos);
  n_past_ = snap.pos;
  frames_.clear();
  im.rewind_to(snap.caches ? 0 : snap.pos);
}

std::vector<graph::TopK> FastCpuSession::verify(std::span<const std::int32_t>, int) {
  throw std::logic_error("qwen4 FastCpuSession: no verify (no CPU drafter)");
}

void FastCpuSession::commit(int) {
  throw std::logic_error("qwen4 FastCpuSession: no commit (no CPU drafter)");
}

std::vector<float> FastCpuSession::decode(std::span<const std::int32_t> tokens, bool all_logits) {
  if (tokens.empty()) return {};
  if (n_past_ + static_cast<i64>(tokens.size()) > opt_.max_ctx)
    throw std::length_error("qwen4 FastCpuSession: context full");
  for (const auto& r : input_rows())
    if (r.grid_w > 0) positions_.add_image(n_past_ + r.offset, r.count, r.grid_w);
  std::vector<float> out;
  const i64 n = static_cast<i64>(tokens.size());
  for (i64 b = 0; b < n; b += opt_.ubatch) {
    const i64 e = std::min<i64>(n, b + opt_.ubatch);
    const Rows rows = all_logits ? Rows::kAll : (e == n ? Rows::kLast : Rows::kNone);
    auto logits = forward(tokens.subspan(sz(b), sz(e - b)), b, rows);
    out.insert(out.end(), logits.begin(), logits.end());
  }
  return out;
}

namespace {

// ---------------------------------------------------------------------------
// QSA attention tiles. The G query heads of one token that share a KV head
// read each selected K and V row once; per head, every value is computed
// with the reference's arithmetic (dot_f16's lane order and reduction, then
// axpy_f16's fmadd chain in row order), so results are identical.
// ---------------------------------------------------------------------------

constexpr int kMaxGroup = 8;

// sc[h][j] = dot_f16(q[h], K row cells[j]) * scale for j in [j0, j1).
void qk_rows(int G, const float* const* q, const std::uint16_t* K, i64 KV, const std::int32_t* cells, i64 j0, i64 j1,
             i64 D, float scale, float* const* sc) {
  for (i64 j = j0; j < j1; ++j) {
    const std::uint16_t* k = K + i64{cells[j]} * KV;
    __m512 acc[kMaxGroup];
    for (int h = 0; h < G; ++h) acc[h] = _mm512_setzero_ps();
    for (i64 i = 0; i < D; i += 16) {
      const __m512 kv = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(k + i)));
      for (int h = 0; h < G; ++h) acc[h] = _mm512_fmadd_ps(_mm512_loadu_ps(q[h] + i), kv, acc[h]);
    }
    for (int h = 0; h < G; ++h) sc[h][j] = _mm512_reduce_add_ps(acc[h]) * scale;
  }
}

// Softmax weights in place (the reference's max, exp and double sum):
// w[j] becomes exp(w[j] - max) * (1 / sum), the axpy factor.
void softmax_weights(float* w, i64 n) {
  float mx = -std::numeric_limits<float>::infinity();
  for (i64 j = 0; j < n; ++j) mx = std::max(mx, w[j]);
  double sum = 0.0;
  for (i64 j = 0; j < n; ++j) {
    w[j] = std::exp(w[j] - mx);
    sum += w[j];
  }
  const float inv = static_cast<float>(1.0 / sum);
  for (i64 j = 0; j < n; ++j) w[j] = w[j] * inv;
}

// o[h][d0, d1) = sum_j p[h][j] * V row cells[j], j ascending from zero.
void pv_rows(int G, const float* const* p, const std::uint16_t* V, i64 KV, const std::int32_t* cells, i64 n, i64 d0,
             i64 d1, float* const* o) {
  for (i64 d = d0; d < d1; d += 32) {
    __m512 a0[kMaxGroup], a1[kMaxGroup];
    for (int h = 0; h < G; ++h) a0[h] = a1[h] = _mm512_setzero_ps();
    for (i64 j = 0; j < n; ++j) {
      const std::uint16_t* v = V + i64{cells[j]} * KV + d;
      const __m512 x0 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(v)));
      const __m512 x1 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(v + 16)));
      for (int h = 0; h < G; ++h) {
        const __m512 a = _mm512_set1_ps(p[h][j]);
        a0[h] = _mm512_fmadd_ps(a, x0, a0[h]);
        a1[h] = _mm512_fmadd_ps(a, x1, a1[h]);
      }
    }
    for (int h = 0; h < G; ++h) {
      _mm512_storeu_ps(o[h] + d, a0[h]);
      _mm512_storeu_ps(o[h] + d + 16, a1[h]);
    }
  }
}

// One token of the gated delta rule for one value head, a single pass over
// the state's rows (the reference makes four): row j is decayed, dotted
// with k (cpu::dot's lanes), updated by k * delta_j (fmadd) and dotted with
// q, the same operations per value as the reference's loops. Four rows at a
// time, each with its own accumulators, so their dependency chains overlap.
// D % 16 == 0.
void gdn_step(float* s, const float* q, const float* k, const float* v, float beta, float decay, float scale, i64 D,
              float* out) {
  constexpr int kRows = 4;
  const __m512 dv = _mm512_set1_ps(decay);
  for (i64 j = 0; j < D; j += kRows) {
    __m512 acc[kRows], accq[kRows];
    for (int r = 0; r < kRows; ++r) acc[r] = accq[r] = _mm512_setzero_ps();
    for (i64 i = 0; i < D; i += 16) {
      const __m512 kv = _mm512_loadu_ps(k + i);
      for (int r = 0; r < kRows; ++r) {
        float* row = s + (j + r) * D;
        const __m512 x = _mm512_mul_ps(_mm512_loadu_ps(row + i), dv);
        _mm512_storeu_ps(row + i, x);
        acc[r] = _mm512_fmadd_ps(x, kv, acc[r]);
      }
    }
    __m512 djv[kRows];
    for (int r = 0; r < kRows; ++r) djv[r] = _mm512_set1_ps((v[j + r] - _mm512_reduce_add_ps(acc[r])) * beta);
    for (i64 i = 0; i < D; i += 16) {
      const __m512 kv = _mm512_loadu_ps(k + i);
      const __m512 qv = _mm512_loadu_ps(q + i);
      for (int r = 0; r < kRows; ++r) {
        float* row = s + (j + r) * D;
        const __m512 x = _mm512_fmadd_ps(kv, djv[r], _mm512_loadu_ps(row + i));
        _mm512_storeu_ps(row + i, x);
        accq[r] = _mm512_fmadd_ps(x, qv, accq[r]);
      }
    }
    for (int r = 0; r < kRows; ++r) out[j + r] = _mm512_reduce_add_ps(accq[r]) * scale;
  }
}

struct Ctx {
  const Model& m;
  const HParams& hp;
  cpu::ThreadPool& pool;
  i64 T, p0;
};

void matmul(Ctx& c, const Weight& w, const float* x, i64 x_stride, float* y, i64 y_stride, i64 n = -1) {
  cpu::matmul(c.pool, w, x, n < 0 ? c.T : n, x_stride, y, y_stride);
}

// Ranges [b, e) of [0, n) in chunks of at least `grain`, over the pool.
template <class F>
void par(Ctx& c, i64 n, i64 grain, F&& f) {
  if (n <= grain) {
    f(i64{0}, n);
    return;
  }
  c.pool.parallel_for(n, grain, [&](i64 b, i64 e, int) { f(b, e); });
}

// rms_norm of n rows (x + i * x_stride, weights w_of(i), into y + i *
// y_stride), eight rows per task with their sums interleaved.
template <class W>
void norm_rows(Ctx& c, const float* x, i64 x_stride, i64 n, i64 len, W&& w_of, float* y, i64 y_stride, float eps) {
  c.pool.parallel_for((n + 7) / 8, 1, [&](i64 b, i64 e, int) {
    for (i64 g = b; g < e; ++g) {
      const float* xs[8];
      const float* ws[8];
      float* ys[8];
      const int nr = static_cast<int>(std::min<i64>(8, n - g * 8));
      for (int r = 0; r < nr; ++r) {
        const i64 i = g * 8 + r;
        xs[r] = x + i * x_stride;
        ws[r] = w_of(i);
        ys[r] = y + i * y_stride;
      }
      rms_norm_rows(xs, ws, ys, nr, len, eps);
    }
  });
}

// The reference's hc_mix, with the gate's per-value loop parallel over
// values when there are few rows. Same arithmetic.
void hc_mix(Ctx& c, const float* res, const float* w_norm, const Weight& down, const Weight& up, float* cur,
            float* inject, i64 rows, Buf& xn, Buf& lo, Buf& gate) {
  const i64 E = c.hp.n_embd, HC = c.hp.hc, HW = c.hp.hc_width(), R = c.hp.hc_rank;
  const i64 NL = down.n_out;
  norm_rows(c, res, E, rows * HC, E, [&](i64 i) { return w_norm + (i % HC) * E; }, xn.data(), E, c.hp.rms_eps);
  cpu::matmul(c.pool, down, xn.data(), rows, HW, lo.data(), NL);
  const float inv = 1.0f / static_cast<float>(HC);
  par(c, rows, 8, [&](i64 b, i64 e) {
    for (i64 t = b; t < e; ++t) {
      float* l = lo.data() + t * NL;
      for (i64 j = 0; j < NL; ++j) l[j] *= inv;
      if (inject) {
        for (i64 s = 0; s < HC; ++s) inject[t * HC + s] = l[R + s];
      }
      for (i64 j = 0; j < R; ++j) l[j] = silu(l[j]);
    }
  });
  cpu::matmul(c.pool, up, lo.data(), rows, NL, gate.data(), HW);
  auto body = [&](i64 t, i64 d0, i64 d1) {
    float* o = cur + t * E;
    const float* x = xn.data() + t * HW;
    const float* g = gate.data() + t * HW;
    for (i64 d = d0; d < d1; ++d) o[d] = x[d] * sigmoid(g[d]);
    for (i64 s = 1; s < HC; ++s) {
      for (i64 d = d0; d < d1; ++d) o[d] += x[s * E + d] * sigmoid(g[s * E + d]);
    }
    for (i64 d = d0; d < d1; ++d) o[d] *= inv;
  };
  if (rows <= kSmallT) {
    c.pool.parallel_for(E, 128, [&](i64 b, i64 e, int) {
      for (i64 t = 0; t < rows; ++t) body(t, b, e);
    });
  } else {
    c.pool.parallel_for(rows, 1, [&](i64 b, i64 e, int) {
      for (i64 t = b; t < e; ++t) body(t, 0, E);
    });
  }
}

void hc_combine(Ctx& c, float* res, const float* out, const float* inject) {
  const i64 E = c.hp.n_embd, HC = c.hp.hc;
  auto body = [&](i64 t, i64 s, i64 d0, i64 d1) {
    const float w = 2.0f * sigmoid(inject[t * HC + s]);
    float* r = res + (t * HC + s) * E;
    const float* o = out + t * E;
    for (i64 d = d0; d < d1; ++d) r[d] += o[d] * w;
  };
  if (c.T <= kSmallT) {
    c.pool.parallel_for(c.T * HC, 1, [&](i64 b, i64 e, int) {
      for (i64 i = b; i < e; ++i) body(i / HC, i % HC, 0, E);
    });
  } else {
    c.pool.parallel_for(c.T, 1, [&](i64 b, i64 e, int) {
      for (i64 t = b; t < e; ++t)
        for (i64 s = 0; s < HC; ++s) body(t, s, 0, E);
    });
  }
}

}  // namespace

std::vector<float> FastCpuSession::forward(std::span<const std::int32_t> tokens, std::int64_t first, Rows want) {
  const Model& m = model_;
  const HParams& hp = m.hp;
  Impl& st = *impl_;
  Ctx c{m, hp, pool_, static_cast<i64>(tokens.size()), n_past_};
  const i64 T = c.T, E = hp.n_embd, HC = hp.hc, HW = hp.hc_width();
  float* res = st.res.data();
  float* cur = st.cur.data();
  float* out = st.out.data();
  float* inject = st.inject.data();

  // Embeddings into every stream (as the reference).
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
      for (i64 s = 0; s < HC; ++s) std::memcpy(res + (t * HC + s) * E, emb.data(), sz(E) * sizeof(float));
    }
  }
  const std::size_t hist_before = st.toks.size();
  st.toks.insert(st.toks.end(), hash_tok.begin(), hash_tok.end());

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
          const auto rows = CpuSession::ngram_rows(hp, hist);
          for (i64 h = 0; h < NH; ++h)
            cpu::dequantize_row(m.ple_table.type, m.ple_table.row(rows[sz(h)]), emb.data() + t * PW + h * PD, PD);
        }
      });
      matmul(c, L.ple_key, emb.data(), PW, key.data(), HW);
      matmul(c, L.ple_value, emb.data(), PW, value.data(), E);
      Buf gated(sz(T * HW)), padded(sz((HIST + T) * HW));
      std::memcpy(padded.data(), st.ple_hist.data(), sz(HIST * HW) * sizeof(float));
      pool_.parallel_for(T * HC, 1, [&](i64 b, i64 e, int) {
        Buf kn(sz(E)), qn(sz(E));
        for (i64 i = b; i < e; ++i) {
          const i64 t = i / HC, s = i % HC;
          rms_norm(key.data() + t * HW + s * E, L.ple_norm_key + s * E, kn.data(), E, hp.rms_eps);
          rms_norm(res + (t * HC + s) * E, L.ple_norm_query + s * E, qn.data(), E, hp.rms_eps);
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
      });
      pool_.parallel_for(HW, 256, [&](i64 b, i64 e, int) {
        for (i64 ch = b; ch < e; ++ch) {
          const float* w = L.ple_conv1d + ch * K;
          for (i64 t = 0; t < T; ++t) {
            float sum = 0.0f;
            for (i64 k = 0; k < K; ++k) sum += w[k] * padded[sz((t + k * DIL) * HW + ch)];
            const float y = silu(sum);
            const i64 s = ch / E, d = ch % E;
            res[(t * HC + s) * E + d] += gated[sz(t * HW + ch)] + y;
          }
        }
      });
      std::memcpy(st.ple_hist.data(), padded.data() + T * HW, sz(HIST * HW) * sizeof(float));
    }

    // -------------------------------------------------------- token mixer
    hc_mix(c, res, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, cur, inject, T, st.xn, st.lo, st.gate);
    if (trace_) trace_("hc_mixed_attn", il, cur, T, E);

    if (L.recurrent) {
      const i64 C = hp.ssm_channels(), V = hp.ssm_v(), D = hp.ssm_dim;
      const i64 HK = hp.ssm_k_heads, HV = hp.ssm_v_heads, NC = hp.ssm_conv;
      if (D % 16 != 0) throw std::logic_error("qwen4 FastCpuSession: unsupported state size");
      float* qkvz = st.qkvz.data();
      float* ba = st.ba.data();
      float* conv = st.conv.data();
      float* o = st.o.data();
      matmul(c, L.qkv_gate, cur, E, qkvz, C + V);
      matmul(c, L.ssm_beta_alpha, cur, E, ba, 2 * HV);
      // Causal convolution over [history; new] per channel, then SiLU:
      // sixteen channels per vector, each the reference's sum (taps in
      // order, fmadd), so the results are identical.
      if (C % 16 != 0 || NC > 8) throw std::logic_error("qwen4 FastCpuSession: unsupported conv layout");
      pool_.parallel_for(C / 16, 4, [&](i64 b, i64 e, int) {
        alignas(64) float buf[16];
        for (i64 cb = b; cb < e; ++cb) {
          const i64 ch = cb * 16;
          __m512 wk[8];
          for (i64 k = 0; k < NC; ++k) {
            for (int l = 0; l < 16; ++l) buf[l] = L.ssm_conv1d[(ch + l) * NC + k];
            wk[k] = _mm512_load_ps(buf);
          }
          auto in = [&](i64 r) {  // row r of [history (NC - 1); new (T)]
            return r < NC - 1 ? S.conv.data() + r * C + ch : qkvz + (r - (NC - 1)) * (C + V) + ch;
          };
          for (i64 t = 0; t < T; ++t) {
            __m512 acc = _mm512_setzero_ps();
            for (i64 k = 0; k < NC; ++k) acc = _mm512_fmadd_ps(_mm512_loadu_ps(in(t + k)), wk[k], acc);
            _mm512_store_ps(buf, acc);
            float* dst = conv + t * C + ch;
            for (int l = 0; l < 16; ++l) dst[l] = silu(buf[l]);
          }
          // New history: the last NC - 1 rows of the window (in order; a
          // row may come from the old history when T < NC - 1).
          __m512 hist[8] = {};
          for (i64 j = 0; j < NC - 1; ++j) hist[j] = _mm512_loadu_ps(in(T + j));
          for (i64 j = 0; j < NC - 1; ++j) _mm512_storeu_ps(S.conv.data() + j * C + ch, hist[j]);
        }
      });
      if (trace_) trace_("conv_output_silu", il, conv, T, C);
      pool_.parallel_for(T * 2 * HK, 1, [&](i64 b, i64 e, int) {
        const float inv = 1.0f / std::sqrt(static_cast<float>(D));
        for (i64 i = b; i < e; ++i) {
          float* x = conv + (i / (2 * HK)) * C + (i % (2 * HK)) * D;
          rms_norm(x, nullptr, x, D, hp.rms_eps / static_cast<float>(D));
          for (i64 j = 0; j < D; ++j) x[j] *= inv;
        }
      });
      pool_.parallel_for(HV, 1, [&](i64 b, i64 e, int) {
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        for (i64 h = b; h < e; ++h) {
          float* s_ = S.state.data() + h * D * D;
          const i64 hk = h % HK;
          for (i64 t = 0; t < T; ++t) {
            const float* qv = conv + t * C + hk * D;
            const float* k = conv + t * C + HK * D + hk * D;
            const float* v = conv + t * C + 2 * HK * D + h * D;
            const float beta = sigmoid(ba[t * 2 * HV + h]);
            const float alpha = ba[t * 2 * HV + HV + h];
            const float g = softplus(alpha + L.ssm_dt_bias[h]) * L.ssm_a[h];
            gdn_step(s_, qv, k, v, beta, std::exp(g), scale, D, o + t * V + h * D);
          }
        }
      });
      if (trace_) trace_("attn_output", il, o, T, V);
      pool_.parallel_for(T * HV, 1, [&](i64 b, i64 e, int) {
        for (i64 i = b; i < e; ++i) {
          const i64 t = i / HV, h = i % HV;
          float* x = o + t * V + h * D;
          const float* z = qkvz + t * (C + V) + C + h * D;
          rms_norm(x, L.ssm_norm, x, D, hp.rms_eps);
          for (i64 j = 0; j < D; ++j) x[j] *= sigmoid(z[j]);
        }
      });
      if (trace_) trace_("final_output", il, o, T, V);
      matmul(c, L.ssm_out, o, V, out, E);
      if (trace_) trace_("linear_attn_out", il, out, T, E);
    } else {
      const i64 H = hp.n_head, HKV = hp.n_head_kv, D = hp.head_dim, KV = hp.n_embd_kv();
      const i64 I = hp.idx_dim, IH = hp.idx_head, P = hp.kpool;
      const i64 n_top = hp.idx_top_k / P;
      float* qf = st.qf.data();
      float* kr = st.kr.data();
      float* vr = st.vr.data();
      float* iq = st.iq.data();
      float* ik = st.ik.data();
      float* q = st.q.data();
      matmul(c, L.wq, cur, E, qf, H * 2 * D);
      matmul(c, L.wk, cur, E, kr, KV);
      matmul(c, L.wv, cur, E, vr, KV);
      matmul(c, L.idx_q, cur, E, iq, IH * I);
      matmul(c, L.idx_k, cur, E, ik, I);

      pool_.parallel_for(T, 1, [&](i64 b, i64 e, int) {
        for (i64 t = b; t < e; ++t) {
          const i64 p = c.p0 + t;
          const Rope rope = mrope(hp, positions_.at(p));
          for (i64 h = 0; h < H; ++h) {
            float* qh = q + (t * H + h) * D;
            rms_norm(qf + (t * H + h) * 2 * D, L.q_norm, qh, D, hp.rms_eps);
            rope.apply(qh, hp.n_rot);
          }
          for (i64 g = 0; g < HKV; ++g) {
            float* kh = kr + t * KV + g * D;
            rms_norm(kh, L.k_norm, kh, D, hp.rms_eps);
            rope.apply(kh, hp.n_rot);
          }
          store_f16(kr + t * KV, S.k.data() + p * KV, KV);
          store_f16(vr + t * KV, S.v.data() + p * KV, KV);
          store_f16(ik + t * I, S.idx_raw.data() + p * I, I);
          for (i64 h = 0; h < IH; ++h) {
            float* qh = iq + (t * IH + h) * I;
            rms_norm(qh, L.idx_q_norm, qh, I, hp.rms_eps);
            rope.apply(qh, hp.n_rot);
          }
        }
      });

      const i64 nb0 = c.p0 / P, nb1 = (c.p0 + T) / P;
      if (nb1 > nb0) {
        pool_.parallel_for(nb1 - nb0, 1, [&](i64 b, i64 e, int) {
          float acc[512];
          for (i64 blk = nb0 + b; blk < nb0 + e; ++blk) {
            for (i64 d = 0; d < I; ++d) acc[d] = from_f16(S.idx_raw[sz((blk * P) * I + d)]);
            for (i64 j = 1; j < P; ++j)
              for (i64 d = 0; d < I; ++d) acc[d] += from_f16(S.idx_raw[sz((blk * P + j) * I + d)]);
            for (i64 d = 0; d < I; ++d) acc[d] *= 1.0f / static_cast<float>(P);
            rms_norm(acc, L.idx_k_norm, acc, I, hp.rms_eps);
            mrope(hp, positions_.at(blk * P)).apply(acc, hp.n_rot);
            store_f16(acc, S.idx_pool.data() + blk * I, I);
          }
        });
      }

      // Selection (as the reference). Small calls score the blocks in
      // parallel, then select on one thread.
      const i64 max_sel = n_top * P + P - 1;
      std::int32_t* sel = st.sel.data();
      const float w = 1.0f / std::sqrt(static_cast<float>(I));
      auto select = [&](i64 t, const float* score, std::vector<std::int32_t>& order) {
        const i64 p = c.p0 + t;
        const i64 n_vis = (p + 1) / P;
        std::int32_t* out_sel = sel + t * max_sel;
        i64 n = 0;
        order.resize(sz(n_vis));
        std::iota(order.begin(), order.end(), 0);
        if (n_vis > n_top) {
          std::nth_element(order.begin(), order.begin() + n_top, order.end(), [&](std::int32_t a, std::int32_t bb) {
            return score[a] != score[bb] ? score[a] > score[bb] : a < bb;
          });
          order.resize(sz(n_top));
          std::sort(order.begin(), order.end());
        }
        for (const std::int32_t blk : order)
          for (i64 j = 0; j < P; ++j) out_sel[n++] = static_cast<std::int32_t>(blk * P + j);
        for (i64 pp = n_vis * P; pp <= p; ++pp) out_sel[n++] = static_cast<std::int32_t>(pp);
        st.n_sel[sz(t)] = n;
      };
      auto score_blocks = [&](i64 t, i64 b0, i64 b1, float* score) {
        for (i64 blk = b0; blk < b1; ++blk) {
          float s = 0.0f;
          for (i64 h = 0; h < IH; ++h) {
            const float d = dot_f16(iq + (t * IH + h) * I, S.idx_pool.data() + blk * I, I);
            s += w * std::max(d, 0.0f);
          }
          score[blk] = s;
        }
      };
      if (T <= kSmallT) {
        // Long contexts: each chunk of blocks keeps its own top n_top, then
        // the top n_top of their union (the same set: the order is strict,
        // ties to the earlier block).
        const i64 kSelChunk = opt_.sel_chunk;
        std::vector<std::int32_t> order;
        for (i64 t = 0; t < T; ++t) {
          const i64 n_vis = (c.p0 + t + 1) / P;
          float* score = st.scores.data();
          if (n_vis <= n_top) {
            select(t, score, order);
            continue;
          }
          if (n_vis <= 2 * kSelChunk) {
            pool_.parallel_for(n_vis, 512, [&](i64 b, i64 e, int) { score_blocks(t, b, e, score); });
            select(t, score, order);
            continue;
          }
          const i64 chunks = (n_vis + kSelChunk - 1) / kSelChunk;
          auto& cand = st.sel_cand;
          cand.resize(sz(chunks * n_top));
          std::vector<i64> n_cand(sz(chunks));
          auto better = [&](std::int32_t a, std::int32_t bb) {
            return score[a] != score[bb] ? score[a] > score[bb] : a < bb;
          };
          pool_.parallel_for(chunks, 1, [&](i64 b, i64 e, int) {
            std::vector<std::int32_t> ids;
            for (i64 ch = b; ch < e; ++ch) {
              const i64 b0 = ch * kSelChunk, b1 = std::min(n_vis, b0 + kSelChunk);
              score_blocks(t, b0, b1, score);
              ids.resize(sz(b1 - b0));
              std::iota(ids.begin(), ids.end(), static_cast<std::int32_t>(b0));
              const i64 keep = std::min(n_top, b1 - b0);
              std::nth_element(ids.begin(), ids.begin() + keep, ids.end(), better);
              std::copy(ids.begin(), ids.begin() + keep, cand.begin() + ch * n_top);
              n_cand[sz(ch)] = keep;
            }
          });
          order.clear();
          for (i64 ch = 0; ch < chunks; ++ch)
            order.insert(order.end(), cand.begin() + ch * n_top, cand.begin() + ch * n_top + n_cand[sz(ch)]);
          std::nth_element(order.begin(), order.begin() + n_top, order.end(), better);
          order.resize(sz(n_top));
          std::sort(order.begin(), order.end());
          std::int32_t* out_sel = sel + t * max_sel;
          i64 n = 0;
          for (const std::int32_t blk : order)
            for (i64 j = 0; j < P; ++j) out_sel[n++] = static_cast<std::int32_t>(blk * P + j);
          for (i64 pp = n_vis * P; pp <= c.p0 + t; ++pp) out_sel[n++] = static_cast<std::int32_t>(pp);
          st.n_sel[sz(t)] = n;
        }
      } else {
        pool_.parallel_for(T, 1, [&](i64 b, i64 e, int) {
          std::vector<float> score;
          std::vector<std::int32_t> order;
          for (i64 t = b; t < e; ++t) {
            const i64 n_vis = (c.p0 + t + 1) / P;
            if (n_vis > n_top) {
              score.resize(sz(n_vis));
              score_blocks(t, 0, n_vis, score.data());
            }
            select(t, score.data(), order);
          }
        });
      }

      // Attention over the selected rows, gated. Many (token, KV head)
      // pairs: one task each. Few (decode): scores over row chunks, softmax
      // per head, then dimension slices, each over all threads.
      float* attn = st.attn.data();
      const float kq_scale = 1.0f / std::sqrt(static_cast<float>(D));
      const int G = static_cast<int>(H / HKV);
      if (G > kMaxGroup || D % 32 != 0) throw std::logic_error("qwen4 FastCpuSession: unsupported head layout");
      auto gate_out = [&](i64 t, i64 h) {
        float* oh = attn + (t * H + h) * D;
        const float* gate = qf + (t * H + h) * 2 * D + D;
        for (i64 d = 0; d < D; ++d) oh[d] *= sigmoid(gate[d]);
      };
      auto ptrs = [&](i64 t, i64 g, float* base, i64 stride, auto* out_p) {
        for (int h = 0; h < G; ++h) out_p[h] = base + (t * H + g * G + h) * stride;
      };
      if (T > kSmallT) {
        pool_.parallel_for(T * HKV, 1, [&](i64 b, i64 e, int) {
          std::vector<float> wbuf(sz(G * max_sel));
          for (i64 i = b; i < e; ++i) {
            const i64 t = i / HKV, g = i % HKV;
            const std::int32_t* cells = sel + t * max_sel;
            const i64 n = st.n_sel[sz(t)];
            const float* qp[kMaxGroup];
            float* wp[kMaxGroup];
            float* op[kMaxGroup];
            ptrs(t, g, q, D, qp);
            ptrs(t, g, attn, D, op);
            for (int h = 0; h < G; ++h) wp[h] = wbuf.data() + h * max_sel;
            qk_rows(G, qp, S.k.data() + g * D, KV, cells, 0, n, D, kq_scale, wp);
            for (int h = 0; h < G; ++h) softmax_weights(wp[h], n);
            pv_rows(G, wp, S.v.data() + g * D, KV, cells, n, 0, D, op);
            for (int h = 0; h < G; ++h) gate_out(t, g * G + h);
          }
        });
      } else {
        float* wall = st.scores_attn.data();  // [T][H][max_sel]
        auto wrow = [&](i64 t, i64 h) { return wall + (t * H + h) * max_sel; };
        constexpr i64 kRowChunk = 128;
        i64 chunks = 0;
        for (i64 t = 0; t < T; ++t) chunks = std::max(chunks, (st.n_sel[sz(t)] + kRowChunk - 1) / kRowChunk);
        pool_.parallel_for(T * HKV * chunks, 1, [&](i64 b, i64 e, int) {
          for (i64 i = b; i < e; ++i) {
            const i64 ch = i % chunks, tg = i / chunks, t = tg / HKV, g = tg % HKV;
            const i64 n = st.n_sel[sz(t)], j0 = ch * kRowChunk, j1 = std::min(n, j0 + kRowChunk);
            if (j0 >= j1) continue;
            const float* qp[kMaxGroup];
            float* wp[kMaxGroup];
            ptrs(t, g, q, D, qp);
            for (int h = 0; h < G; ++h) wp[h] = wrow(t, g * G + h);
            qk_rows(G, qp, S.k.data() + g * D, KV, sel + t * max_sel, j0, j1, D, kq_scale, wp);
          }
        });
        pool_.parallel_for(T * H, 1, [&](i64 b, i64 e, int) {
          for (i64 i = b; i < e; ++i) softmax_weights(wrow(i / H, i % H), st.n_sel[sz(i / H)]);
        });
        const i64 slices = D / 32;
        pool_.parallel_for(T * HKV * slices, 1, [&](i64 b, i64 e, int) {
          for (i64 i = b; i < e; ++i) {
            const i64 sl = i % slices, tg = i / slices, t = tg / HKV, g = tg % HKV;
            const float* wp[kMaxGroup];
            float* op[kMaxGroup];
            for (int h = 0; h < G; ++h) wp[h] = wrow(t, g * G + h);
            ptrs(t, g, attn, D, op);
            pv_rows(G, wp, S.v.data() + g * D, KV, sel + t * max_sel, st.n_sel[sz(t)], sl * 32, sl * 32 + 32, op);
          }
        });
        pool_.parallel_for(T * H, 1, [&](i64 b, i64 e, int) {
          for (i64 i = b; i < e; ++i) gate_out(i / H, i % H);
        });
      }
      matmul(c, L.wo, attn, H * D, out, E);
    }
    hc_combine(c, res, out, inject);

    // ---------------------------------------------------------------- MoE
    hc_mix(c, res, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, cur, inject, T, st.xn, st.lo, st.gate);
    if (trace_) trace_("hc_mixed_ffn", il, cur, T, E);
    {
      const i64 NE = hp.n_expert, KU = hp.n_expert_used, FS = hp.n_ff_shexp;
      float* logits = st.logits_r.data();
      matmul(c, L.gate_inp, cur, E, logits, NE);
      if (trace_) trace_("ffn_moe_logits", il, logits, T, NE);
      int* sel = st.sel_e.data();
      float* wsel = st.wsel.data();
      par(c, T, 16, [&](i64 b, i64 e) {
        std::vector<int> order(sz(NE));
        for (i64 t = b; t < e; ++t) {
          float* p = logits + t * NE;
          cpu::softmax(p, NE);
          std::iota(order.begin(), order.end(), 0);
          std::partial_sort(order.begin(), order.begin() + KU, order.end(),
                            [&](int a, int bb) { return p[a] != p[bb] ? p[a] > p[bb] : a < bb; });
          float sum = 0.0f;
          for (i64 k = 0; k < KU; ++k) sum += p[order[sz(k)]];
          sum = std::max(sum, 6.103515625e-5f);
          for (i64 k = 0; k < KU; ++k) {
            sel[t * KU + k] = order[sz(k)];
            wsel[t * KU + k] = p[order[sz(k)]] / sum;
          }
        }
      });
      // Routed experts (CpuExperts: f32, the reference's arithmetic; the
      // per-token sum in slot order), then the shared expert added after,
      // as the reference does.
      expert_evals_ += static_cast<unsigned long long>(
          st.cpu_experts.apply(pool_, hp, S.experts, cur, T, sel, wsel, out));
      float* gs = st.gs.data();
      float* us = st.us.data();
      float* ds = st.ds.data();
      matmul(c, L.gate_shexp, cur, E, gs, FS);
      matmul(c, L.up_shexp, cur, E, us, FS);
      par(c, T * FS, 4096, [&](i64 b, i64 e) {
        for (i64 i = b; i < e; ++i) gs[i] = silu(gs[i]) * us[i];
      });
      matmul(c, L.down_shexp, gs, FS, ds, E);
      pool_.parallel_for(T, 1, [&](i64 b, i64 e, int) {
        for (i64 t = b; t < e; ++t) {
          float* o = out + t * E;
          const float sg = sigmoid(cpu::dot(L.gate_inp_shexp, cur + t * E, E));
          for (i64 d = 0; d < E; ++d) o[d] += ds[t * E + d] * sg;
        }
      });
    }
    if (trace_) trace_("ffn_out", il, out, T, E);
    hc_combine(c, res, out, inject);
    if (trace_) trace_("l_out", il, res, T, HW);
  }
  n_past_ += T;

  if (want == Rows::kNone) return {};
  const i64 rows = want == Rows::kAll ? T : 1;
  Buf head(sz(rows * E));
  hc_mix(c, res + (T - rows) * HW, m.out_hc_norm, m.out_hc_down, m.out_hc_up, head.data(), nullptr, rows, st.xn,
         st.lo, st.gate);
  if (trace_) trace_("result_norm", -1, head.data(), rows, E);
  std::vector<float> logits(sz(rows * hp.n_vocab));
  cpu::matmul(pool_, m.output, head.data(), rows, E, logits.data(), hp.n_vocab);
  return logits;
}

}  // namespace doli::qwen4
