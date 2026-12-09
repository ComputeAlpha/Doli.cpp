#include "graph/inkling2_loop/cpu_session.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "backend/cpu/quant.h"

namespace doli::inkling {

namespace {

using i64 = std::int64_t;
using Buf = std::vector<float>;
// A residual block as the depth mixer sees it: RMS-normalised rows [T][E],
// owned by the chunk's block store.
using Block = const Buf*;

constexpr float kMixEps = 1e-6f;  // rms_norm epsilon hard-coded in llama.cpp's mix/control

inline std::size_t sz(i64 v) { return static_cast<std::size_t>(v); }

}  // namespace

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

struct CpuSession::Impl {
  struct Slot {
    int layer = 0;
    bool swa = false;
    i64 cap = 0;  // cached positions (ring for SWA)
    Buf k, v;     // [cap][n_embd_kv]
    Buf conv;     // [channels][n_conv - 1], oldest first
  };
  std::vector<Slot> slots;
};

CpuSession::CpuSession(const Model& model, cpu::ThreadPool& pool, Options options)
    : model_(model), pool_(pool), opt_(options), impl_(std::make_unique<Impl>()) {
  const auto& hp = model_.hp;
  if (opt_.ubatch <= 0 || opt_.max_ctx <= 0) throw std::invalid_argument("bad session options");
  impl_->slots.resize(sz(hp.n_slots()));
  for (int s = 0; s < hp.n_slots(); ++s) {
    auto& sl = impl_->slots[sz(s)];
    sl.layer = model_.slot_layer(s);
    sl.swa = hp.is_swa[sz(sl.layer)];
    sl.cap = sl.swa ? std::min<i64>(opt_.max_ctx, hp.n_swa + opt_.ubatch) : opt_.max_ctx;
    sl.k.assign(sz(sl.cap * hp.n_embd_kv()), 0.0f);
    sl.v.assign(sz(sl.cap * hp.n_embd_kv()), 0.0f);
    sl.conv.assign(sz(i64{hp.n_conv_channels()} * (hp.n_conv - 1)), 0.0f);
  }
}

CpuSession::~CpuSession() = default;

void CpuSession::reset() {
  n_past_ = 0;
  for (auto& sl : impl_->slots) std::fill(sl.conv.begin(), sl.conv.end(), 0.0f);
}

// ---------------------------------------------------------------------------
// Forward pass
// ---------------------------------------------------------------------------

namespace {

struct Ctx {
  const Model& m;
  const HParams& hp;
  cpu::ThreadPool& pool;
  i64 T;   // tokens in this chunk
  i64 p0;  // position of the first one
  i64 E;
  std::deque<Buf> store;  // normalised blocks of this chunk (stable addresses)
};

void matmul(Ctx& c, const cpu::Weight& w, const float* x, i64 x_stride, float* y, i64 y_stride,
            i64 n = -1) {
  cpu::matmul(c.pool, w, x, n < 0 ? c.T : n, x_stride, y, y_stride);
}

Block normalize(Ctx& c, const float* x) {
  Buf& out = c.store.emplace_back(sz(c.T * c.E));
  for (i64 t = 0; t < c.T; ++t)
    cpu::rms_norm(x + t * c.E, nullptr, out.data() + t * c.E, c.E, kMixEps);
  return &out;
}

// Attention over depth: for each token, softmax(states . query / sqrt(E))
// weighted sum of the normalised states [blocks..., cur]. Output [T][n_q][E].
Buf mix(Ctx& c, const std::vector<Block>& blocks, const Block& cur, const float* query, int n_q) {
  // llama.cpp's state order: newest block first, then the current stream.
  std::vector<const Buf*> states;
  for (auto it = blocks.rbegin(); it != blocks.rend(); ++it) states.push_back(*it);
  states.push_back(cur);
  const i64 S = static_cast<i64>(states.size());
  const float scale = 1.0f / std::sqrt(static_cast<float>(c.E));
  Buf out(sz(c.T * n_q * c.E));
  c.pool.parallel_for(c.T * n_q, 1, [&](i64 b, i64 e, int) {
    std::vector<float> p(sz(S));
    for (i64 i = b; i < e; ++i) {
      const i64 t = i / n_q, q = i % n_q;
      const float* qv = query + q * c.E;
      for (i64 s = 0; s < S; ++s)
        p[sz(s)] = cpu::dot(states[sz(s)]->data() + t * c.E, qv, c.E) * scale;
      cpu::softmax(p.data(), S);
      float* o = out.data() + (t * n_q + q) * c.E;
      std::fill(o, o + c.E, 0.0f);
      for (i64 s = 0; s < S; ++s) {
        const float* st = states[sz(s)]->data() + t * c.E;
        const float w = p[sz(s)];
        for (i64 d = 0; d < c.E; ++d) o[d] += w * st[d];
      }
    }
  });
  return out;
}

// Row j of a [T][n][E] tensor as a strided [T][E] view.
struct Rows {
  float* data;
  i64 stride;
  float* row(i64 t) const { return data + t * stride; }
};

// cur <- (1 - forget) * cur + gain * msg, with gates from [norm(cur); norm(msg)].
void control(Ctx& c, Rows cur, Rows msg, const LoopWeights& lw, int ctrl) {
  const i64 E = c.E, R = c.hp.gate_rank;
  Buf g(sz(c.T * 2 * E)), d(sz(c.T * R)), gain(sz(c.T * E)), forget(sz(c.T * E));
  for (i64 t = 0; t < c.T; ++t) {
    cpu::rms_norm(cur.row(t), nullptr, g.data() + t * 2 * E, E, kMixEps);
    cpu::rms_norm(msg.row(t), nullptr, g.data() + t * 2 * E + E, E, kMixEps);
  }
  matmul(c, lw.ctrl_down[sz(ctrl)], g.data(), 2 * E, d.data(), R);
  matmul(c, lw.ctrl_gain[sz(ctrl)], d.data(), R, gain.data(), E);
  matmul(c, lw.ctrl_forget[sz(ctrl)], d.data(), R, forget.data(), E);
  for (i64 t = 0; t < c.T; ++t) {
    float* x = cur.row(t);
    const float* mv = msg.row(t);
    for (i64 i = 0; i < E; ++i) {
      const float f = std::tanh(forget[sz(t * E + i)]);
      const float gn = std::tanh(gain[sz(t * E + i)]);
      x[i] = (x[i] - f * x[i]) + gn * mv[i];
    }
  }
}

// Causal short convolution with residual, in place on x [T][C]. `state` holds
// the previous n_conv - 1 inputs per channel ([C][n_conv - 1]) and is updated.
// `dyn` (optional, [T][n_heads][n_conv]) adds input-dependent taps per head.
void convolve(Ctx& c, float* x, i64 C, const float* w, const float* dyn, i64 n_heads,
              float* state) {
  const i64 K = c.hp.n_conv, H = K - 1, T = c.T;
  const float scale = 1.0f / std::sqrt(static_cast<float>((dyn ? 2 : 1) * K + 1));
  Buf ext(sz((H + T) * C));  // [time][C]: history then this chunk
  for (i64 ch = 0; ch < C; ++ch) {
    for (i64 h = 0; h < H; ++h) ext[sz(h * C + ch)] = state[ch * H + h];
  }
  std::copy(x, x + T * C, ext.begin() + H * C);
  for (i64 ch = 0; ch < C; ++ch) {
    for (i64 h = 0; h < H; ++h) state[ch * H + h] = ext[sz((T + h) * C + ch)];
  }
  const i64 per_head = dyn ? C / n_heads : 1;
  for (i64 t = 0; t < T; ++t) {
    for (i64 ch = 0; ch < C; ++ch) {
      float acc = 0.0f;
      for (i64 k = 0; k < K; ++k) acc += ext[sz((t + k) * C + ch)] * w[ch * K + k];
      if (dyn) {
        const float* tap = dyn + (t * n_heads + ch / per_head) * K;
        for (i64 lag = 0; lag < K; ++lag) acc += ext[sz((t + H - lag) * C + ch)] * tap[lag];
      }
      float& xv = x[t * C + ch];
      xv = (xv + acc) * scale;
    }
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

}  // namespace

std::vector<float> CpuSession::decode(std::span<const std::int32_t> tokens, bool all_logits) {
  const auto& hp = model_.hp;
  const i64 E = hp.n_embd;
  std::vector<float> logits;
  if (tokens.empty()) return logits;
  if (n_past_ + static_cast<i64>(tokens.size()) > opt_.max_ctx) {
    throw std::length_error(
        "context full: " + std::to_string(n_past_ + static_cast<i64>(tokens.size())) + " > " +
        std::to_string(opt_.max_ctx));
  }
  for (auto t : tokens) {
    if (t < 0 || t >= hp.n_vocab)
      throw std::out_of_range("token id out of range: " + std::to_string(t));
  }

  for (std::size_t off = 0; off < tokens.size(); off += sz(opt_.ubatch)) {
    const std::size_t n = std::min(tokens.size() - off, sz(opt_.ubatch));
    Ctx c{model_, hp, pool_, static_cast<i64>(n), n_past_, E, {}};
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

    // Log-scaled position factor for the global layers.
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

      // Attention inputs: one stream for SWA layers, Q/K/V streams for global ones.
      Buf in[3];
      if (L.attn_res_query) {
        const Buf mixed = mix(c, blocks, normalize(c, x.data()), L.attn_res_query, L.attn_res_n_q);
        for (int j = 0; j < 3; ++j) {
          const int q = L.is_swa ? 0 : j;
          in[j].resize(sz(T * E));
          for (i64 t = 0; t < T; ++t) {
            std::copy_n(mixed.data() + (t * L.attn_res_n_q + q) * E, E, in[j].data() + t * E);
          }
        }
      } else {
        in[0] = in[1] = in[2] = x;
      }
      if (messages) {
        for (int j = 0; j < 3; ++j) {
          control(c, Rows{in[j].data(), E},
                  Rows{const_cast<float*>(messages->data()) + j * E, 4 * E}, *lw, j);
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
          in[j] = in[0];  // identical stream, already normalised
          continue;
        }
        for (i64 t = 0; t < T; ++t)
          cpu::rms_norm(in[j].data() + t * E, norms[j], in[j].data() + t * E, E, hp.rms_eps);
      }

      // Projections.
      Buf Q(sz(T * Hq)), K(sz(T * Hkv)), V(sz(T * Hkv)), Rr(sz(T * n_rel * hp.n_head)),
          sinks(sz(T * hp.n_head)), gate(sz(T * Hq));
      matmul(c, L.wq, in[0].data(), E, Q.data(), Hq);
      matmul(c, L.wk, in[1].data(), E, K.data(), Hkv);
      matmul(c, L.wv, in[2].data(), E, V.data(), Hkv);
      matmul(c, L.w_rel, in[0].data(), E, Rr.data(), n_rel * hp.n_head);
      matmul(c, L.w_sink, in[0].data(), E, sinks.data(), hp.n_head);
      matmul(c, L.w_gate, in[0].data(), E, gate.data(), Hq);
      Buf kdyn, vdyn;
      if (!L.is_swa) {
        const i64 nd = i64{hp.n_conv} * hp.n_head_kv;
        kdyn.resize(sz(T * nd));
        vdyn.resize(sz(T * nd));
        matmul(c, L.w_k_conv_proj, in[1].data(), E, kdyn.data(), nd);
        matmul(c, L.w_v_conv_proj, in[2].data(), E, vdyn.data(), nd);
      }
      float* conv_state = S.conv.data();
      const i64 Hc = hp.n_conv - 1;
      convolve(c, K.data(), Hkv, L.k_conv, L.is_swa ? nullptr : kdyn.data(), hp.n_head_kv,
               conv_state);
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

      // Store K and V.
      for (i64 t = 0; t < T; ++t) {
        const i64 idx = (c.p0 + t) % S.cap;
        std::copy_n(K.data() + t * Hkv, Hkv, S.k.data() + idx * Hkv);
        std::copy_n(V.data() + t * Hkv, Hkv, S.v.data() + idx * Hkv);
      }

      // Attention with the relative-position bias table and a zero sink.
      const i64 extent = L.is_swa ? hp.n_swa : hp.rel_extent;
      const i64 group = hp.n_head / hp.n_head_kv;
      const float kq_scale = 1.0f / std::sqrt(static_cast<float>(D));
      Buf att(sz(T * Hq));
      pool_.parallel_for(T * hp.n_head, 1, [&](i64 b, i64 e, int) {
        std::vector<float> table(sz(extent + 1));
        std::vector<float> scores;
        for (i64 i = b; i < e; ++i) {
          const i64 t = i / hp.n_head, h = i % hp.n_head, kvh = h / group;
          const i64 pos = c.p0 + t;
          const float* r = Rr.data() + t * n_rel * hp.n_head + h * n_rel;
          const float sink = sinks[sz(t * hp.n_head + h)];
          for (i64 d = 0; d < extent; ++d)
            table[sz(d)] = cpu::dot(L.rel_bias + d * n_rel, r, n_rel) - sink;
          table[sz(extent)] = -sink;
          const i64 j0 = L.is_swa ? std::max<i64>(0, pos - hp.n_swa + 1) : 0;
          const i64 nk = pos - j0 + 1;
          scores.resize(sz(nk));
          const float* q = Q.data() + t * Hq + h * D;
          float mx = 0.0f;  // the sink logit
          for (i64 j = j0; j <= pos; ++j) {
            const float* k = S.k.data() + (j % S.cap) * Hkv + kvh * D;
            const i64 dist = pos - j;
            const float s = cpu::dot(q, k, D) * kq_scale + table[sz(dist < extent ? dist : extent)];
            scores[sz(j - j0)] = s;
            mx = std::max(mx, s);
          }
          double denom = std::exp(0.0 - mx);
          for (auto& s : scores) {
            s = std::exp(s - mx);
            denom += s;
          }
          float* o = att.data() + t * Hq + h * D;
          std::fill(o, o + D, 0.0f);
          const float inv = static_cast<float>(1.0 / denom);
          for (i64 j = j0; j <= pos; ++j) {
            const float w = scores[sz(j - j0)] * inv;
            const float* v = S.v.data() + (j % S.cap) * Hkv + kvh * D;
            for (i64 d = 0; d < D; ++d) o[d] += w * v[d];
          }
        }
      });

      for (i64 i = 0; i < T * Hq; ++i) att[sz(i)] *= cpu::sigmoid(gate[sz(i)]);
      Buf attn_out(sz(T * E));
      matmul(c, L.wo, att.data(), Hq, attn_out.data(), E);
      convolve(c, attn_out.data(), E, L.attn_post_conv, nullptr, 0, conv_state + 2 * Hkv * Hc);

      // Residual, or start a new block.
      if (ip % hp.res_block == 0) {
        blocks.push_back(normalize(c, inpSA.data()));
        x = std::move(attn_out);
      } else {
        for (i64 i = 0; i < T * E; ++i) x[sz(i)] = inpSA[sz(i)] + attn_out[sz(i)];
      }
      const Buf ffn_inp = x;

      // MoE input.
      Buf h = mix(c, blocks, normalize(c, x.data()), L.ffn_res_query, 1);
      if (messages)
        control(c, Rows{h.data(), E}, Rows{const_cast<float*>(messages->data()) + 3 * E, 4 * E},
                *lw, 3);
      for (i64 t = 0; t < T; ++t)
        cpu::rms_norm(h.data() + t * E, L.ffn_norm, h.data() + t * E, E, hp.rms_eps);

      // Routing: sigmoid scores, top-k on score + bias, weights from the scores.
      const i64 NE = hp.n_expert, KU = hp.n_expert_used, FF = hp.n_ff_exp;
      Buf router(sz(T * NE));
      matmul(c, L.router, h.data(), E, router.data(), NE);
      std::vector<int> sel(sz(T * KU));
      Buf wsel(sz(T * KU));
      for (i64 t = 0; t < T; ++t) {
        std::vector<float> prob(sz(NE)), key(sz(NE));
        for (i64 e2 = 0; e2 < NE; ++e2) {
          prob[sz(e2)] = cpu::sigmoid(router[sz(t * NE + e2)]);
          key[sz(e2)] = prob[sz(e2)] + (L.expert_bias ? L.expert_bias[e2] : 0.0f);
        }
        std::vector<int> order(sz(NE));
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
      }

      // Experts, grouped so each expert's weights are read once per chunk.
      Buf yk(sz(T * KU * E), 0.0f);
      for (int ex = 0; ex < NE; ++ex) {
        std::vector<i64> rows;  // (t * KU + k) entries routed to ex
        for (i64 r = 0; r < T * KU; ++r) {
          if (sel[sz(r)] == ex) rows.push_back(r);
        }
        if (rows.empty()) continue;
        const i64 nr = static_cast<i64>(rows.size());
        Buf xin(sz(nr * E)), gu(sz(nr * 2 * FF)), act(sz(nr * FF)), y(sz(nr * E));
        for (i64 i = 0; i < nr; ++i)
          std::copy_n(h.data() + (rows[sz(i)] / KU) * E, E, xin.data() + i * E);
        matmul(c, LayerWeights::expert(L.gate_up_exps, ex), xin.data(), E, gu.data(), 2 * FF, nr);
        const float s_gu = L.gate_up_scale ? L.gate_up_scale[ex] : 1.0f;
        const float beta = hp.situ_beta, lb = hp.situ_linear_beta;
        for (i64 i = 0; i < nr; ++i) {
          for (i64 f = 0; f < FF; ++f) {
            const float g = gu[sz(i * 2 * FF + f)] * s_gu;
            float u = gu[sz(i * 2 * FF + FF + f)] * s_gu;
            if (lb > 0.0f) u = lb * std::tanh(u / lb);
            act[sz(i * FF + f)] = beta * std::tanh(g / beta) * cpu::sigmoid(g) * u;
          }
        }
        matmul(c, LayerWeights::expert(L.down_exps, ex), act.data(), FF, y.data(), E, nr);
        const float s_dn = L.down_scale ? L.down_scale[ex] : 1.0f;
        for (i64 i = 0; i < nr; ++i) {
          const i64 r = rows[sz(i)];
          const float w = wsel[sz(r)] * s_dn;
          for (i64 d = 0; d < E; ++d) yk[sz(r * E + d)] = y[sz(i * E + d)] * w;
        }
      }
      Buf moe(sz(T * E), 0.0f);
      for (i64 t = 0; t < T; ++t) {
        for (i64 k = 0; k < KU; ++k) {
          const float* yv = yk.data() + (t * KU + k) * E;
          for (i64 d = 0; d < E; ++d) moe[sz(t * E + d)] += yv[d];
        }
      }
      convolve(c, moe.data(), E, L.ffn_post_conv, nullptr, 0, conv_state + 2 * Hkv * Hc + E * Hc);
      for (i64 i = 0; i < T * E; ++i) x[sz(i)] = ffn_inp[sz(i)] + moe[sz(i)];
    };

    // --- Schedule: prelude, looped core, suffix ------------------------------
    std::vector<Block> blocks;
    int visit = 0;
    auto traced = [&](int slot, int ip, const Buf* msgs, const LoopWeights* lw) {
      layer(slot, ip, cur, blocks, msgs, lw);
      if (trace_) trace_("l_out", visit, cur.data(), c.T);
      ++visit;
    };
    for (int il = 0; il < hp.loop_start; ++il) traced(il, il, nullptr, nullptr);

    const Buf prelude = cur;
    const std::vector<Block> prelude_blocks = blocks;
    for (int pass = 0; pass < hp.loop_passes; ++pass) {
      std::vector<Block> bank;
      Block bank_out = nullptr;
      if (pass > 0) {
        bank.assign(blocks.begin() + static_cast<std::ptrdiff_t>(prelude_blocks.size()) + 1,
                    blocks.end());
        bank_out = normalize(c, cur.data());
        cur = prelude;
        blocks = prelude_blocks;
      }
      for (int ip = hp.loop_start; ip < hp.loop_end; ++ip) {
        if (pass == 0) {
          traced(ip, ip, nullptr, nullptr);
          continue;
        }
        const int slot = hp.n_layer + (pass - 1) * hp.loop_len() + (ip - hp.loop_start);
        const auto& lw = model_.loop[sz(ip - hp.loop_start)];
        const Buf messages = mix(c, bank, bank_out, lw.msg_query, 4);
        traced(slot, ip, &messages, &lw);
      }
    }
    for (int il = hp.loop_end; il < hp.n_layer; ++il) traced(il, il, nullptr, nullptr);

    // --- Output ---------------------------------------------------------------
    n_past_ += c.T;
    if (!last_chunk) {
      // The final norm of every chunk for the trace (drafter features).
      if (trace_) {
        Buf nm = mix(c, blocks, normalize(c, cur.data()), model_.output_res_query, 1);
        for (i64 t = 0; t < c.T; ++t)
          cpu::rms_norm(nm.data() + t * E, model_.output_norm, nm.data() + t * E, E, hp.rms_eps);
        trace_("result_norm", visit, nm.data(), c.T);
      }
      continue;
    }
    const i64 first = all_logits ? 0 : c.T - 1;
    const i64 n_out = c.T - first;
    // all_logits over several chunks would need every chunk's outputs.
    if (all_logits && off != 0)
      throw std::invalid_argument("all_logits needs the tokens in one ubatch");
    Buf out_mix = mix(c, blocks, normalize(c, cur.data()), model_.output_res_query, 1);
    for (i64 t = 0; t < c.T; ++t) {
      cpu::rms_norm(out_mix.data() + t * E, model_.output_norm, out_mix.data() + t * E, E,
                    hp.rms_eps);
    }
    if (trace_) trace_("result_norm", visit, out_mix.data(), c.T);
    logits.resize(sz(n_out * hp.n_vocab));
    cpu::matmul(pool_, model_.output, out_mix.data() + first * E, n_out, E, logits.data(),
                hp.n_vocab);
    if (hp.logit_softcap > 0.0f) {
      const float cap = hp.logit_softcap;
      for (auto& v : logits) v = cap * std::tanh(v / cap);
    }
  }
  return logits;
}

}  // namespace doli::inkling
