#include "graph/inkling2_loop/fast_cpu_session.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

#include <immintrin.h>

#include "backend/cpu/ops.h"
#include "backend/cpu/q8_gemm.h"
#include "backend/cpu/qmatmul.h"
#include "backend/cpu/quant.h"
#include "backend/cpu/simd.h"
#include "graph/inkling2_loop/cpu_moe.h"

namespace doli::inkling {

namespace {

using i64 = std::int64_t;
using Buf = std::vector<float>;
using Block = const Buf*;

constexpr float kMixEps = 1e-6f;  // as CpuSession (llama.cpp's mix/control epsilon)
constexpr i64 kKeySplit = 1024;   // keys per decode attention task
constexpr i64 kSplitTokens = 8;   // chunks up to this size split attention over keys

inline std::size_t sz(i64 v) { return static_cast<std::size_t>(v); }

void to_f16(const float* x, std::uint16_t* y, i64 n) {
  i64 i = 0;
  for (; i + 16 <= n; i += 16) {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i),
                        _mm512_cvtps_ph(_mm512_loadu_ps(x + i), _MM_FROUND_TO_NEAREST_INT));
  }
  for (; i < n; ++i) y[i] = static_cast<std::uint16_t>(_cvtss_sh(x[i], _MM_FROUND_TO_NEAREST_INT));
}

inline __m512 ld16(const std::uint16_t* p) {
  return _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)));
}

i64 rows_per_task(i64 total_rows, int threads) {
  const i64 want = std::max<i64>(1, total_rows / (i64{threads} * 16));
  const i64 rt = (want + cpu::kQmmRowTile - 1) / cpu::kQmmRowTile * cpu::kQmmRowTile;
  return std::clamp<i64>(rt, cpu::kQmmRowTile, 256);
}

}  // namespace

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

struct FastCpuSession::Impl {
  struct Slot {
    int layer = 0;
    bool swa = false;
    i64 cap = 0;                     // cached positions (ring for SWA)
    std::vector<std::uint16_t> k, v;  // FP16 [cap][n_embd_kv]
    Buf conv;                         // [channels][n_conv - 1], oldest first
  };
  std::vector<Slot> slots;
  CpuMoe moe;
  std::vector<cpu::QuantizedActs> qa = std::vector<cpu::QuantizedActs>(10);
};

namespace {

i64 slot_cap(const HParams& hp, bool swa, const FastCpuSession::Options& o) {
  return swa ? std::min<i64>(o.max_ctx, hp.n_swa + o.ubatch) : o.max_ctx;
}

}  // namespace

std::size_t FastCpuSession::kv_bytes_for(const HParams& hp, const Options& o) {
  std::size_t total = 0;
  for (int s = 0; s < hp.n_slots(); ++s) {
    // slot_layer needs a Model; the layer of slot s is s for physical slots
    // and loop_start + (s - n_layer) % loop_len for repeated passes.
    const int layer = s < hp.n_layer ? s : hp.loop_start + (s - hp.n_layer) % hp.loop_len();
    const i64 cap = slot_cap(hp, hp.is_swa[sz(layer)], o);
    total += sz(cap * hp.n_embd_kv()) * 2 * sizeof(std::uint16_t);
    total += sz(i64{hp.n_conv_channels()} * (hp.n_conv - 1)) * sizeof(float);
  }
  return total;
}

FastCpuSession::FastCpuSession(const Model& model, cpu::ThreadPool& pool, Options options)
    : model_(model), pool_(pool), opt_(options), impl_(std::make_unique<Impl>()) {
  const auto& hp = model_.hp;
  if (opt_.ubatch <= 0 || opt_.max_ctx <= 0) throw std::invalid_argument("bad session options");
  if (hp.n_rel != 16 || hp.head_dim % 16 != 0) {
    throw std::invalid_argument("FastCpuSession: needs n_rel == 16 and head_dim % 16 == 0");
  }
  impl_->slots.resize(sz(hp.n_slots()));
  for (int s = 0; s < hp.n_slots(); ++s) {
    auto& sl = impl_->slots[sz(s)];
    sl.layer = model_.slot_layer(s);
    sl.swa = hp.is_swa[sz(sl.layer)];
    sl.cap = slot_cap(hp, sl.swa, opt_);
    sl.k.assign(sz(sl.cap * hp.n_embd_kv()), 0);
    sl.v.assign(sz(sl.cap * hp.n_embd_kv()), 0);
    sl.conv.assign(sz(i64{hp.n_conv_channels()} * (hp.n_conv - 1)), 0.0f);
  }
  if (opt_.telemetry) {
    int n_global = 0;
    for (int s = 0; s < hp.n_slots(); ++s) n_global += !hp.is_swa[sz(model_.slot_layer(s))];
    if (hp.n_slots() != telemetry::kVisits || hp.n_expert_used != telemetry::kExpertsUsed ||
        hp.loop_len() != telemetry::kCoreLayers || hp.loop_passes != telemetry::kLoopDeltas + 1 ||
        hp.n_head != telemetry::kHeads || n_global != telemetry::kGlobalVisits ||
        hp.n_expert > 256) {
      throw std::invalid_argument("FastCpuSession: telemetry frames do not fit this model's shape");
    }
    tel_active_ = true;
  }
}

FastCpuSession::~FastCpuSession() = default;

void FastCpuSession::set_telemetry(bool on) {
  if (on && !opt_.telemetry) throw std::logic_error("telemetry was not enabled (Options)");
  tel_active_ = on;
  if (!on) frames_.clear();
}

std::size_t FastCpuSession::kv_bytes() const noexcept {
  std::size_t total = 0;
  for (const auto& sl : impl_->slots) {
    total += (sl.k.size() + sl.v.size()) * sizeof(std::uint16_t) + sl.conv.size() * sizeof(float);
  }
  return total;
}

void FastCpuSession::reset() {
  n_past_ = 0;
  for (auto& sl : impl_->slots) std::fill(sl.conv.begin(), sl.conv.end(), 0.0f);
}

// ---------------------------------------------------------------------------
// Forward-pass pieces
// ---------------------------------------------------------------------------

namespace {

struct Ctx {
  const Model& m;
  const HParams& hp;
  cpu::ThreadPool& pool;
  std::vector<cpu::QuantizedActs>& qa;
  i64 T;   // tokens in this chunk
  i64 p0;  // position of the first one
  i64 E;
  std::deque<Buf> store;  // normalised blocks of this chunk (stable addresses)
};

// One mat-mul of a dispatch: y rows (T of them) = w x.
struct Lin {
  const cpu::Weight* w;
  const float* x;
  i64 x_stride;
  float* y;
  i64 y_stride;
};

// Runs mat-muls over the same T tokens as one parallel loop. Inputs shared
// by several quantized weights are quantized once.
void linear(Ctx& c, std::initializer_list<Lin> jobs) {
  const i64 T = c.T;
  struct In {
    const float* x;
    i64 stride, n_in;
    const cpu::QuantizedActs* q;
  };
  std::vector<In> ins;
  std::vector<cpu::QmmInput> in_of;
  in_of.reserve(jobs.size());
  std::size_t next_q = 0;
  for (const auto& j : jobs) {
    if (!cpu::qmm_quantized(*j.w)) {
      in_of.push_back({j.x, j.x_stride, nullptr});
      continue;
    }
    const auto it = std::find_if(ins.begin(), ins.end(), [&](const In& in) {
      return in.x == j.x && in.stride == j.x_stride && in.n_in == j.w->n_in;
    });
    if (it != ins.end()) {
      in_of.push_back({j.x, j.x_stride, it->q});
      continue;
    }
    if (next_q >= c.qa.size()) c.qa.resize(next_q + 1);
    auto& q = c.qa[next_q++];
    q.quantize(T > 8 ? &c.pool : nullptr, j.x, T, j.x_stride, j.w->n_in);
    ins.push_back({j.x, j.x_stride, j.w->n_in, &q});
    in_of.push_back({j.x, j.x_stride, &q});
  }
  struct Task {
    std::size_t job;
    i64 r0, r1;
  };
  std::vector<Task> tasks;
  i64 total = 0;
  for (const auto& j : jobs) total += j.w->n_out;
  const i64 rt = rows_per_task(total, c.pool.size());
  std::size_t ji = 0;
  for (const auto& j : jobs) {
    for (i64 r = 0; r < j.w->n_out; r += rt) tasks.push_back({ji, r, std::min(j.w->n_out, r + rt)});
    ++ji;
  }
  const Lin* jv = jobs.begin();
  c.pool.parallel_for(static_cast<i64>(tasks.size()), 1, [&](i64 b, i64 e, int) {
    for (i64 i = b; i < e; ++i) {
      const auto& t = tasks[sz(i)];
      const Lin& j = jv[t.job];
      cpu::qmm_rows(*j.w, in_of[t.job], nullptr, T, t.r0, t.r1, j.y, j.y_stride);
    }
  });
}

Block normalize(Ctx& c, const float* x) {
  Buf& out = c.store.emplace_back(sz(c.T * c.E));
  for (i64 t = 0; t < c.T; ++t)
    cpu::rms_norm(x + t * c.E, nullptr, out.data() + t * c.E, c.E, kMixEps);
  return &out;
}

// Attention over depth (as CpuSession::mix). Output [T][n_q][E].
Buf mix(Ctx& c, const std::vector<Block>& blocks, const Block& cur, const float* query, int n_q) {
  std::vector<const Buf*> states;
  for (auto it = blocks.rbegin(); it != blocks.rend(); ++it) states.push_back(*it);
  states.push_back(cur);
  const i64 S = static_cast<i64>(states.size());
  const float scale = 1.0f / std::sqrt(static_cast<float>(c.E));
  Buf out(sz(c.T * n_q * c.E));
  auto body = [&](i64 b, i64 e, int) {
    float p[64];
    for (i64 i = b; i < e; ++i) {
      const i64 t = i / n_q, q = i % n_q;
      const float* qv = query + q * c.E;
      for (i64 s = 0; s < S; ++s) p[s] = cpu::dot(states[sz(s)]->data() + t * c.E, qv, c.E) * scale;
      cpu::softmax(p, S);
      float* o = out.data() + (t * n_q + q) * c.E;
      std::fill(o, o + c.E, 0.0f);
      for (i64 s = 0; s < S; ++s) {
        const float* st = states[sz(s)]->data() + t * c.E;
        const float w = p[s];
        for (i64 d = 0; d < c.E; ++d) o[d] += w * st[d];
      }
    }
  };
  if (S > 64) throw std::logic_error("mix: too many depth states");
  if (c.T * n_q > 4) {
    c.pool.parallel_for(c.T * n_q, 1, body);
  } else {
    body(0, c.T * n_q, 0);
  }
  return out;
}

struct Rows {
  float* data;
  i64 stride;
  float* row(i64 t) const { return data + t * stride; }
};

// cur <- (1 - forget) * cur + gain * msg (as CpuSession::control).
void control(Ctx& c, Rows cur, Rows msg, const LoopWeights& lw, int ctrl) {
  const i64 E = c.E, R = c.hp.gate_rank;
  Buf g(sz(c.T * 2 * E)), d(sz(c.T * R)), gain(sz(c.T * E)), forget(sz(c.T * E));
  for (i64 t = 0; t < c.T; ++t) {
    cpu::rms_norm(cur.row(t), nullptr, g.data() + t * 2 * E, E, kMixEps);
    cpu::rms_norm(msg.row(t), nullptr, g.data() + t * 2 * E + E, E, kMixEps);
  }
  linear(c, {{&lw.ctrl_down[sz(ctrl)], g.data(), 2 * E, d.data(), R}});
  linear(c, {{&lw.ctrl_gain[sz(ctrl)], d.data(), R, gain.data(), E},
             {&lw.ctrl_forget[sz(ctrl)], d.data(), R, forget.data(), E}});
  for (i64 t = 0; t < c.T; ++t) {
    float* x = cur.row(t);
    const float* mv = msg.row(t);
    const float* fg = forget.data() + t * E;
    const float* gg = gain.data() + t * E;
    for (i64 i = 0; i < E; i += 16) {
      const __mmask16 m = cpu::lane_mask(E - i);
      const __m512 f = cpu::v_tanh(_mm512_maskz_loadu_ps(m, fg + i));
      const __m512 gn = cpu::v_tanh(_mm512_maskz_loadu_ps(m, gg + i));
      const __m512 xv = _mm512_maskz_loadu_ps(m, x + i);
      const __m512 y = _mm512_fmadd_ps(gn, _mm512_maskz_loadu_ps(m, mv + i), _mm512_fnmadd_ps(f, xv, xv));
      _mm512_mask_storeu_ps(x + i, m, y);
    }
  }
}

// Causal short convolution with residual (as CpuSession::convolve).
void convolve(Ctx& c, float* x, i64 C, const float* w, const float* dyn, i64 n_heads, float* state) {
  const i64 K = c.hp.n_conv, H = K - 1, T = c.T;
  const float scale = 1.0f / std::sqrt(static_cast<float>((dyn ? 2 : 1) * K + 1));
  const i64 per_head = dyn ? C / n_heads : 1;
  auto body = [&](i64 ch0, i64 ch1, int) {
    std::vector<float> ext(sz(H + T));
    for (i64 ch = ch0; ch < ch1; ++ch) {
      for (i64 h = 0; h < H; ++h) ext[sz(h)] = state[ch * H + h];
      for (i64 t = 0; t < T; ++t) ext[sz(H + t)] = x[t * C + ch];
      for (i64 h = 0; h < H; ++h) state[ch * H + h] = ext[sz(T + h)];
      const float* wc = w + ch * K;
      for (i64 t = 0; t < T; ++t) {
        float acc = 0.0f;
        for (i64 k = 0; k < K; ++k) acc += ext[sz(t + k)] * wc[k];
        if (dyn) {
          const float* tap = dyn + (t * n_heads + ch / per_head) * K;
          for (i64 lag = 0; lag < K; ++lag) acc += ext[sz(t + H - lag)] * tap[lag];
        }
        float& xv = x[t * C + ch];
        xv = (xv + acc) * scale;
      }
    }
  };
  if (T >= 16) {
    c.pool.parallel_for(C, 64, body);
  } else {
    body(0, C, 0);
  }
}

void clip_heads(float* x, i64 n_heads, i64 dim, const float* scale, float threshold) {
  for (i64 h = 0; h < n_heads; ++h) {
    float* v = x + h * dim;
    if (scale) {
      for (i64 d = 0; d < dim; ++d) v[d] *= scale[h * dim + d];
    }
    cpu::l2_clip(v, dim, threshold);
  }
}

inline float hsum(__m512 v) { return _mm512_reduce_add_ps(v); }

// Attention of the chunk's queries over one cache (CpuSession semantics:
// relative-position bias table, a zero-valued sink with logit 0).
//
// Work items are (token, KV head, key range); the query heads of a KV head
// are done together so each key and value row is read once. Chunks of up to
// kSplitTokens tokens split keys into ranges of kKeySplit; partial results
// are combined in range order. att: [T][n_head * head_dim].
//
// entropy (Tier B, may be null): per token and query head, the entropy of
// the attention distribution, sink included (as the CUDA kernels:
// H = log L + M - sum(e * s) / L with the sink's score 0). [T][n_head].
void attend(Ctx& c, const LayerWeights& L, const FastCpuSession* /*tag*/, i64 cap,
            const std::uint16_t* kc, const std::uint16_t* vc, const Buf& Q, const Buf& Rr,
            const Buf& sinks, Buf& att, float* entropy = nullptr) {
  const auto& hp = c.hp;
  const i64 D = hp.head_dim, Hq = i64{hp.n_head} * D, Hkv = hp.n_embd_kv();
  const i64 n_rel = hp.n_rel, group = hp.n_head / hp.n_head_kv, T = c.T;
  const i64 extent = L.is_swa ? hp.n_swa : hp.rel_extent;
  const float kq_scale = 1.0f / std::sqrt(static_cast<float>(D));
  const i64 nd = D / 16;
  if (group > 4 || nd > 8) throw std::logic_error("attend: head shape");

  struct Item {
    i64 t, kvh, ja, jb;
  };
  std::vector<Item> items;
  for (i64 t = 0; t < T; ++t) {
    const i64 pos = c.p0 + t;
    const i64 j0 = L.is_swa ? std::max<i64>(0, pos - hp.n_swa + 1) : 0;
    const i64 split = T <= kSplitTokens ? kKeySplit : pos - j0 + 1;
    for (i64 kvh = 0; kvh < hp.n_head_kv; ++kvh) {
      for (i64 ja = j0; ja <= pos; ja += split) items.push_back({t, kvh, ja, std::min(pos + 1, ja + split)});
    }
  }
  // Partial results per item and query head: max, sum, D accumulators, and
  // sum(e * score) for the entropy.
  const i64 stride = D + 3;
  Buf part(sz(static_cast<i64>(items.size()) * group * stride));

  c.pool.parallel_for(static_cast<i64>(items.size()), 1, [&](i64 b, i64 e, int) {
    thread_local Buf scores;
    for (i64 ii = b; ii < e; ++ii) {
      const auto& it = items[sz(ii)];
      const i64 pos = c.p0 + it.t, nk = it.jb - it.ja;
      if (static_cast<i64>(scores.size()) < group * nk) scores.resize(sz(group * nk));
      const float* q[4];
      const float* r[4];
      float sink[4];
      for (i64 g = 0; g < group; ++g) {
        const i64 h = it.kvh * group + g;
        q[g] = Q.data() + it.t * Hq + h * D;
        r[g] = Rr.data() + it.t * n_rel * hp.n_head + h * n_rel;
        sink[g] = sinks[sz(it.t * hp.n_head + h)];
      }
      // Scores.
      float mx[4];
      for (i64 g = 0; g < group; ++g) mx[g] = -std::numeric_limits<float>::infinity();
      for (i64 j = it.ja; j < it.jb; ++j) {
        const std::uint16_t* k = kc + (j % cap) * Hkv + it.kvh * D;
        __m512 s[4];
        for (i64 g = 0; g < group; ++g) s[g] = _mm512_setzero_ps();
        for (i64 d = 0; d < nd; ++d) {
          const __m512 kz = ld16(k + d * 16);
          for (i64 g = 0; g < group; ++g) s[g] = _mm512_fmadd_ps(_mm512_loadu_ps(q[g] + d * 16), kz, s[g]);
        }
        const i64 dist = pos - j;
        for (i64 g = 0; g < group; ++g) {
          float bias = -sink[g];
          if (dist < extent) {
            bias += hsum(_mm512_mul_ps(_mm512_loadu_ps(L.rel_bias + dist * n_rel), _mm512_loadu_ps(r[g])));
          }
          const float v = hsum(s[g]) * kq_scale + bias;
          scores[sz(g * nk + (j - it.ja))] = v;
          mx[g] = std::max(mx[g], v);
        }
      }
      // exp and sums.
      float* pp = part.data() + ii * group * stride;
      for (i64 g = 0; g < group; ++g) {
        float* sc = scores.data() + g * nk;
        const __m512 m = _mm512_set1_ps(mx[g]);
        __m512 acc = _mm512_setzero_ps(), accs = _mm512_setzero_ps();
        i64 j = 0;
        for (; j + 16 <= nk; j += 16) {
          const __m512 x = _mm512_loadu_ps(sc + j);
          const __m512 p = cpu::v_expf(_mm512_sub_ps(x, m));
          _mm512_storeu_ps(sc + j, p);
          acc = _mm512_add_ps(acc, p);
          if (entropy) accs = _mm512_fmadd_ps(p, x, accs);
        }
        const __mmask16 tail = cpu::lane_mask(nk - j);
        if (tail) {
          const __m512 x = _mm512_maskz_loadu_ps(tail, sc + j);
          const __m512 p = _mm512_maskz_mov_ps(tail, cpu::v_expf(_mm512_sub_ps(x, m)));
          _mm512_mask_storeu_ps(sc + j, tail, p);
          acc = _mm512_add_ps(acc, p);
          if (entropy) accs = _mm512_fmadd_ps(p, x, accs);
        }
        pp[g * stride] = mx[g];
        pp[g * stride + 1] = hsum(acc);
        pp[g * stride + 2 + D] = hsum(accs);
      }
      // Values.
      __m512 o[4][8];
      for (i64 g = 0; g < group; ++g) {
        for (i64 d = 0; d < nd; ++d) o[g][d] = _mm512_setzero_ps();
      }
      for (i64 j = it.ja; j < it.jb; ++j) {
        const std::uint16_t* v = vc + (j % cap) * Hkv + it.kvh * D;
        __m512 w[4];
        for (i64 g = 0; g < group; ++g) w[g] = _mm512_set1_ps(scores[sz(g * nk + (j - it.ja))]);
        for (i64 d = 0; d < nd; ++d) {
          const __m512 vz = ld16(v + d * 16);
          for (i64 g = 0; g < group; ++g) o[g][d] = _mm512_fmadd_ps(w[g], vz, o[g][d]);
        }
      }
      for (i64 g = 0; g < group; ++g) {
        for (i64 d = 0; d < nd; ++d) _mm512_storeu_ps(pp + g * stride + 2 + d * 16, o[g][d]);
      }
    }
  });

  // Combine key ranges in order; the sink is a key with logit 0 and value 0.
  std::vector<i64> first(sz(T * hp.n_head_kv + 1), 0);
  for (const auto& it : items) ++first[sz(it.t * hp.n_head_kv + it.kvh + 1)];
  for (std::size_t i = 1; i < first.size(); ++i) first[i] += first[i - 1];
  auto combine = [&](i64 b, i64 e, int) {
    for (i64 tk = b; tk < e; ++tk) {
      const i64 t = tk / hp.n_head_kv, kvh = tk % hp.n_head_kv;
      for (i64 g = 0; g < group; ++g) {
        float M = 0.0f;
        for (i64 ii = first[sz(tk)]; ii < first[sz(tk + 1)]; ++ii)
          M = std::max(M, part[sz((ii * group + g) * stride)]);
        double denom = std::exp(0.0 - static_cast<double>(M)), sx = 0.0;
        float* o = att.data() + t * Hq + (kvh * group + g) * D;
        std::fill(o, o + D, 0.0f);
        for (i64 ii = first[sz(tk)]; ii < first[sz(tk + 1)]; ++ii) {
          const float* pp = part.data() + (ii * group + g) * stride;
          const float f = std::exp(pp[0] - M);
          denom += static_cast<double>(pp[1]) * f;
          sx += static_cast<double>(pp[2 + D]) * f;
          for (i64 d = 0; d < D; ++d) o[d] += pp[2 + d] * f;
        }
        const float inv = static_cast<float>(1.0 / denom);
        for (i64 d = 0; d < D; ++d) o[d] *= inv;
        if (entropy) {
          entropy[t * hp.n_head + kvh * group + g] =
              static_cast<float>(std::log(denom) + M - sx / denom);
        }
      }
    }
  };
  if (T * hp.n_head_kv > 8) {
    c.pool.parallel_for(T * hp.n_head_kv, 1, combine);
  } else {
    combine(0, T * hp.n_head_kv, 0);
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// Forward pass
// ---------------------------------------------------------------------------

std::vector<float> FastCpuSession::decode(std::span<const std::int32_t> tokens, bool all_logits) {
  const auto& hp = model_.hp;
  const i64 E = hp.n_embd;
  std::vector<float> logits;
  if (tokens.empty()) return logits;
  if (n_past_ + static_cast<i64>(tokens.size()) > opt_.max_ctx) {
    throw std::length_error("context full: " + std::to_string(n_past_ + static_cast<i64>(tokens.size())) +
                            " > " + std::to_string(opt_.max_ctx));
  }
  for (auto t : tokens) {
    if (t < 0 || t >= hp.n_vocab) throw std::out_of_range("token id out of range: " + std::to_string(t));
  }
  if (all_logits && static_cast<i64>(tokens.size()) > opt_.ubatch) {
    throw std::invalid_argument("all_logits needs the tokens in one ubatch");
  }

  // Telemetry: single-token steps only (the generated rows), as CudaSession.
  namespace tel = telemetry;
  using Clock = std::chrono::steady_clock;
  const bool tel_on = tel_active_ && tokens.size() == 1;
  const bool tier_b = tel_on && opt_.tier_b_every > 0 && since_tier_b_ + 1 >= opt_.tier_b_every;
  if (tel_on) since_tier_b_ = tier_b ? 0 : since_tier_b_ + 1;
  tel::TokenFrame fr{};
  const auto chunk_t0 = Clock::now();
  auto ms_since = [](Clock::time_point a, Clock::time_point b) {
    return static_cast<float>(std::chrono::duration<double, std::milli>(b - a).count());
  };
  auto f16 = [](float v) { return static_cast<std::uint16_t>(_cvtss_sh(v, 0)); };
  std::vector<Buf> prev_pass;  // Tier B loop deltas: x after each core layer, previous pass
  if (tier_b) prev_pass.resize(sz(hp.loop_len()));
  int visit = 0, global_visit = 0;

  for (std::size_t off = 0; off < tokens.size(); off += sz(opt_.ubatch)) {
    const std::size_t n = std::min(tokens.size() - off, sz(opt_.ubatch));
    Ctx c{model_, hp, pool_, impl_->qa, static_cast<i64>(n), n_past_, E, {}};
    const bool last_chunk = off + n == tokens.size();

    // --- Embedding -------------------------------------------------------
    Buf cur(sz(c.T * E));
    for (i64 t = 0; t < c.T; ++t) {
      if (const float* row = input_row(static_cast<i64>(off) + t)) {
        std::memcpy(cur.data() + t * E, row, sz(E) * sizeof(float));  // raw: no norm
        continue;
      }
      const auto id = tokens[off + sz(t)];
      cpu::dequantize_row(model_.token_embd.type, model_.token_embd.row(id), cur.data() + t * E, E);
      cpu::rms_norm(cur.data() + t * E, model_.token_embd_norm, cur.data() + t * E, E, hp.rms_eps);
    }

    std::vector<float> tau(sz(c.T));
    for (i64 t = 0; t < c.T; ++t) {
      const float pos1 = static_cast<float>(c.p0 + t) + 1.0f;
      tau[sz(t)] = hp.log_scale_alpha * std::log(std::max(1.0f, pos1 / hp.log_scale_floor)) + 1.0f;
    }

    // --- One layer evaluation ----------------------------------------------
    auto layer = [&](int slot, int ip, Buf& x, std::vector<Block>& blocks, const Buf* messages,
                     const LoopWeights* lw) {
      const int il = model_.slot_layer(slot);
      const auto& L = model_.layers[sz(il)];
      auto& S = impl_->slots[sz(slot)];
      const i64 Hq = i64{hp.n_head} * hp.head_dim, Hkv = hp.n_embd_kv(), D = hp.head_dim;
      const i64 n_rel = hp.n_rel, T = c.T;
      const Buf inpSA = x;

      Buf in[3];
      if (L.attn_res_query) {
        const Buf mixed = mix(c, blocks, normalize(c, x.data()), L.attn_res_query, L.attn_res_n_q);
        for (int j = 0; j < 3; ++j) {
          const int q = L.is_swa ? 0 : j;
          in[j].resize(sz(T * E));
          for (i64 t = 0; t < T; ++t)
            std::copy_n(mixed.data() + (t * L.attn_res_n_q + q) * E, E, in[j].data() + t * E);
        }
      } else {
        in[0] = in[1] = in[2] = x;
      }
      if (messages) {
        for (int j = 0; j < 3; ++j) {
          control(c, Rows{in[j].data(), E}, Rows{const_cast<float*>(messages->data()) + j * E, 4 * E},
                  *lw, j);
        }
      }
      const float* norms[3] = {L.attn_norm, L.attn_norm, L.attn_norm};
      if (!L.is_swa) {
        norms[0] = L.q_inp_norm;
        norms[1] = L.k_inp_norm;
        norms[2] = L.v_inp_norm;
      }
      for (int j = 0; j < 3; ++j) {
        if (L.is_swa && !messages && j > 0) {
          in[j] = in[0];
          continue;
        }
        for (i64 t = 0; t < T; ++t)
          cpu::rms_norm(in[j].data() + t * E, norms[j], in[j].data() + t * E, E, hp.rms_eps);
      }

      // Projections, one dispatch.
      Buf Q(sz(T * Hq)), K(sz(T * Hkv)), V(sz(T * Hkv)), Rr(sz(T * n_rel * hp.n_head)),
          sinks(sz(T * hp.n_head)), gate(sz(T * Hq));
      const i64 ndyn = i64{hp.n_conv} * hp.n_head_kv;
      Buf kdyn(L.is_swa ? 0 : sz(T * ndyn)), vdyn(L.is_swa ? 0 : sz(T * ndyn));
      if (L.is_swa) {
        linear(c, {{&L.wq, in[0].data(), E, Q.data(), Hq},
                   {&L.wk, in[1].data(), E, K.data(), Hkv},
                   {&L.wv, in[2].data(), E, V.data(), Hkv},
                   {&L.w_rel, in[0].data(), E, Rr.data(), n_rel * hp.n_head},
                   {&L.w_sink, in[0].data(), E, sinks.data(), hp.n_head},
                   {&L.w_gate, in[0].data(), E, gate.data(), Hq}});
      } else {
        linear(c, {{&L.wq, in[0].data(), E, Q.data(), Hq},
                   {&L.wk, in[1].data(), E, K.data(), Hkv},
                   {&L.wv, in[2].data(), E, V.data(), Hkv},
                   {&L.w_rel, in[0].data(), E, Rr.data(), n_rel * hp.n_head},
                   {&L.w_sink, in[0].data(), E, sinks.data(), hp.n_head},
                   {&L.w_gate, in[0].data(), E, gate.data(), Hq},
                   {&L.w_k_conv_proj, in[1].data(), E, kdyn.data(), ndyn},
                   {&L.w_v_conv_proj, in[2].data(), E, vdyn.data(), ndyn}});
      }
      float* conv_state = S.conv.data();
      const i64 Hc = hp.n_conv - 1;
      convolve(c, K.data(), Hkv, L.k_conv, L.is_swa ? nullptr : kdyn.data(), hp.n_head_kv, conv_state);
      convolve(c, V.data(), Hkv, L.v_conv, L.is_swa ? nullptr : vdyn.data(), hp.n_head_kv,
               conv_state + Hkv * Hc);

      for (i64 t = 0; t < T; ++t) {
        clip_heads(Q.data() + t * Hq, hp.n_head, D, L.q_clip, hp.qk_clip);
        clip_heads(K.data() + t * Hkv, hp.n_head_kv, D, nullptr, hp.qk_clip);
        for (i64 h = 0; h < hp.n_head_kv; ++h) {
          float* v = V.data() + t * Hkv + h * D;
          cpu::rms_norm(v, nullptr, v, D, hp.rms_eps);
        }
        clip_heads(Rr.data() + t * n_rel * hp.n_head, hp.n_head, n_rel, L.rel_clip, hp.rel_clip);
        if (!L.is_swa) {
          const float f = tau[sz(t)];
          for (i64 i = 0; i < Hq; ++i) Q[sz(t * Hq + i)] *= f;
          for (i64 i = 0; i < n_rel * hp.n_head; ++i) Rr[sz(t * n_rel * hp.n_head + i)] *= f;
        }
      }

      for (i64 t = 0; t < T; ++t) {
        const i64 idx = (c.p0 + t) % S.cap;
        to_f16(K.data() + t * Hkv, S.k.data() + idx * Hkv, Hkv);
        to_f16(V.data() + t * Hkv, S.v.data() + idx * Hkv, Hkv);
      }

      Buf att(sz(T * Hq));
      const bool want_ent = tier_b && !L.is_swa;
      Buf ent(want_ent ? sz(T * hp.n_head) : 0);
      attend(c, L, this, S.cap, S.k.data(), S.v.data(), Q, Rr, sinks, att, want_ent ? ent.data() : nullptr);
      if (want_ent) {
        for (int h = 0; h < tel::kHeads; ++h) fr.attn_entropy[global_visit][h] = f16(ent[sz(h)]);
      }
      if (tel_on && !L.is_swa) ++global_visit;

      for (i64 i = 0; i < T * Hq; ++i) att[sz(i)] *= cpu::sigmoid(gate[sz(i)]);
      Buf attn_out(sz(T * E));
      linear(c, {{&L.wo, att.data(), Hq, attn_out.data(), E}});
      convolve(c, attn_out.data(), E, L.attn_post_conv, nullptr, 0, conv_state + 2 * Hkv * Hc);

      if (ip % hp.res_block == 0) {
        blocks.push_back(normalize(c, inpSA.data()));
        x = std::move(attn_out);
      } else {
        for (i64 i = 0; i < T * E; ++i) x[sz(i)] = inpSA[sz(i)] + attn_out[sz(i)];
      }
      const Buf ffn_inp = x;

      Buf h = mix(c, blocks, normalize(c, x.data()), L.ffn_res_query, 1);
      if (messages)
        control(c, Rows{h.data(), E}, Rows{const_cast<float*>(messages->data()) + 3 * E, 4 * E}, *lw, 3);
      for (i64 t = 0; t < T; ++t)
        cpu::rms_norm(h.data() + t * E, L.ffn_norm, h.data() + t * E, E, hp.rms_eps);

      // Routing (as CpuSession).
      const i64 NE = hp.n_expert, KU = hp.n_expert_used;
      Buf router(sz(T * NE));
      linear(c, {{&L.router, h.data(), E, router.data(), NE}});
      std::vector<int> sel(sz(T * KU));
      Buf wsel(sz(T * KU));
      std::vector<float> prob(sz(NE)), key(sz(NE));
      std::vector<int> order(sz(NE));
      for (i64 t = 0; t < T; ++t) {
        for (i64 e2 = 0; e2 < NE; ++e2) {
          prob[sz(e2)] = cpu::sigmoid(router[sz(t * NE + e2)]);
          key[sz(e2)] = prob[sz(e2)] + (L.expert_bias ? L.expert_bias[e2] : 0.0f);
        }
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + KU, order.end(), [&](int a, int b) {
          return key[sz(a)] > key[sz(b)] || (key[sz(a)] == key[sz(b)] && a < b);
        });
        float sum = 0.0f;
        for (i64 k = 0; k < KU; ++k) sum += prob[sz(order[sz(k)])];
        for (i64 k = 0; k < KU; ++k) {
          sel[sz(t * KU + k)] = order[sz(k)];
          wsel[sz(t * KU + k)] = prob[sz(order[sz(k)])] / (sum + 1e-20f) * hp.expert_weights_scale;
        }
        if (tel_on) {
          // Ids and gates of the pick; entropy of prob / sum(prob) over all experts.
          for (i64 k = 0; k < KU; ++k) {
            fr.expert[visit][k] = static_cast<std::uint8_t>(sel[sz(k)]);
            fr.gate[visit][k] = f16(wsel[sz(k)]);
          }
          double total = 0.0, h_ent = 0.0;
          for (i64 e2 = 0; e2 < NE; ++e2) total += prob[sz(e2)];
          for (i64 e2 = 0; e2 < NE; ++e2) {
            const double q = prob[sz(e2)] / total;
            if (q > 0.0) h_ent -= q * std::log(q);
          }
          fr.router_entropy[visit] = f16(static_cast<float>(h_ent));
        }
      }

      Buf moe(sz(T * E), 0.0f);
      impl_->moe.apply(pool_, hp, L, h.data(), T, sel.data(), wsel.data(), moe.data());
      convolve(c, moe.data(), E, L.ffn_post_conv, nullptr, 0, conv_state + 2 * Hkv * Hc + E * Hc);
      for (i64 i = 0; i < T * E; ++i) x[sz(i)] = ffn_inp[sz(i)] + moe[sz(i)];
      if (tier_b) {
        double ss = 0.0;
        for (i64 i = 0; i < E; ++i) ss += static_cast<double>(x[sz(i)]) * x[sz(i)];
        fr.resid_norm[visit] = static_cast<float>(std::sqrt(ss));
        const int core0 = hp.loop_start, core_n = hp.loop_passes * hp.loop_len();
        if (visit >= core0 && visit < core0 + core_n) {
          const int pass = (visit - core0) / hp.loop_len(), l = (visit - core0) % hp.loop_len();
          Buf& prev = prev_pass[sz(l)];
          if (pass > 0) {
            double dd = 0.0;
            for (i64 i = 0; i < E; ++i) {
              const double d = static_cast<double>(x[sz(i)]) - prev[sz(i)];
              dd += d * d;
            }
            fr.loop_delta[pass - 1][l] = static_cast<float>(std::sqrt(dd));
          }
          prev.assign(x.begin(), x.begin() + E);
        }
      }
      ++visit;
    };

    // --- Schedule: prelude, looped core, suffix ------------------------------
    std::vector<Block> blocks;
    Clock::time_point stamp[tel::kNumStages + 1];
    stamp[0] = Clock::now();
    for (int il = 0; il < hp.loop_start; ++il) layer(il, il, cur, blocks, nullptr, nullptr);
    stamp[1] = Clock::now();
    const Buf prelude = cur;
    const std::vector<Block> prelude_blocks = blocks;
    for (int pass = 0; pass < hp.loop_passes; ++pass) {
      std::vector<Block> bank;
      Block bank_out = nullptr;
      if (pass > 0) {
        bank.assign(blocks.begin() + static_cast<std::ptrdiff_t>(prelude_blocks.size()) + 1, blocks.end());
        bank_out = normalize(c, cur.data());
        cur.assign(prelude.begin(), prelude.end());
        blocks.assign(prelude_blocks.begin(), prelude_blocks.end());
      }
      for (int ip = hp.loop_start; ip < hp.loop_end; ++ip) {
        if (pass == 0) {
          layer(ip, ip, cur, blocks, nullptr, nullptr);
          continue;
        }
        const int slot = hp.n_layer + (pass - 1) * hp.loop_len() + (ip - hp.loop_start);
        const auto& lw = model_.loop[sz(ip - hp.loop_start)];
        const Buf messages = mix(c, bank, bank_out, lw.msg_query, 4);
        layer(slot, ip, cur, blocks, &messages, &lw);
      }
      if (pass < 3) stamp[2 + pass] = Clock::now();
    }
    for (int il = hp.loop_end; il < hp.n_layer; ++il) layer(il, il, cur, blocks, nullptr, nullptr);
    stamp[5] = Clock::now();

    // --- Output ---------------------------------------------------------------
    n_past_ += c.T;
    if (!last_chunk) continue;
    const i64 first = all_logits ? 0 : c.T - 1;
    const i64 n_out = c.T - first;
    Buf out_mix = mix(c, blocks, normalize(c, cur.data()), model_.output_res_query, 1);
    for (i64 t = 0; t < c.T; ++t)
      cpu::rms_norm(out_mix.data() + t * E, model_.output_norm, out_mix.data() + t * E, E, hp.rms_eps);
    logits.resize(sz(n_out * hp.n_vocab));
    Ctx ch{model_, hp, pool_, impl_->qa, n_out, n_past_, E, {}};
    linear(ch, {{&model_.output, out_mix.data() + first * E, E, logits.data(), hp.n_vocab}});
    if (hp.logit_softcap > 0.0f) {
      const float cap = hp.logit_softcap;
      pool_.parallel_for(static_cast<i64>(logits.size()), 8192, [&](i64 b, i64 e, int) {
        for (i64 i = b; i < e; ++i) logits[sz(i)] = cap * std::tanh(logits[sz(i)] / cap);
      });
    }
    if (tel_on) {
      const auto end = Clock::now();
      fr.stage_ms[tel::kPrefix] = ms_since(stamp[0], stamp[1]);
      fr.stage_ms[tel::kPass1] = ms_since(stamp[1], stamp[2]);
      fr.stage_ms[tel::kPass2] = ms_since(stamp[2], stamp[3]);
      fr.stage_ms[tel::kPass3] = ms_since(stamp[3], stamp[4]);
      fr.stage_ms[tel::kSuffix] = ms_since(stamp[4], stamp[5]);
      fr.stage_ms[tel::kHead] = ms_since(stamp[5], end);
    }
  }
  if (tel_on) {
    fr.magic = tel::kFrameMagic;
    fr.version = tel::kFrameVersion;
    fr.flags = tier_b ? tel::kTierB : 0;
    fr.pos = n_past_ - 1;
    fr.token = tokens[0];
    fr.next = -1;
    fr.round_ms = ms_since(chunk_t0, Clock::now());
    fr.kv_rows = n_past_;
    frames_.assign(1, fr);
  }
  return logits;
}

// ---------------------------------------------------------------------------
// Generation interface
// ---------------------------------------------------------------------------

FastCpuSession::TopK FastCpuSession::step(std::int32_t token, int k) {
  if (k < 1 || k > graph::kMaxTopK) throw std::invalid_argument("step: k out of range");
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
      auto& P = parts[sz(p)];
      const i64 lo = p * per, hi = std::min(n, lo + per);
      if (lo >= hi) continue;
      for (i64 i = lo; i < hi; ++i) P.mx = std::max(P.mx, logits[sz(i)]);
      for (i64 i = lo; i < hi; ++i) P.sum += std::exp(static_cast<double>(logits[sz(i)] - P.mx));
      P.ids.resize(sz(hi - lo));
      std::iota(P.ids.begin(), P.ids.end(), static_cast<std::int32_t>(lo));
      const auto kk = std::min<std::size_t>(sz(k), P.ids.size());
      std::partial_sort(P.ids.begin(), P.ids.begin() + static_cast<std::ptrdiff_t>(kk), P.ids.end(), better);
      P.ids.resize(kk);
    }
  });
  float M = -std::numeric_limits<float>::infinity();
  for (const auto& P : parts) M = std::max(M, P.mx);
  double total = 0;
  std::vector<std::int32_t> cand;
  for (const auto& P : parts) {
    if (P.ids.empty()) continue;
    total += P.sum * std::exp(static_cast<double>(P.mx - M));
    cand.insert(cand.end(), P.ids.begin(), P.ids.end());
  }
  const auto kk = std::min<std::size_t>(sz(k), cand.size());
  std::partial_sort(cand.begin(), cand.begin() + static_cast<std::ptrdiff_t>(kk), cand.end(), better);
  cand.resize(kk);
  const float lse = M + static_cast<float>(std::log(total));
  TopK out;
  out.ids = cand;
  out.logprobs.reserve(kk);
  for (auto id : cand) out.logprobs.push_back(logits[sz(id)] - lse);
  return out;
}

std::vector<FastCpuSession::TopK> FastCpuSession::verify(std::span<const std::int32_t>, int) {
  throw std::logic_error("FastCpuSession: verify() needs the drafter, which the CPU runtime does not run");
}

void FastCpuSession::commit(int) {
  throw std::logic_error("FastCpuSession: commit() without verify()");
}

}  // namespace doli::inkling
