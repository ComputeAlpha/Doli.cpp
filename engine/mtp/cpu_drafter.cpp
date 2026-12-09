#include "mtp/cpu_drafter.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "backend/cpu/quant.h"

namespace doli::mtp {

namespace {

using i64 = std::int64_t;
inline std::size_t sz(i64 v) { return static_cast<std::size_t>(v); }

// NeoX RoPE on one head: pairs (i, i + D/2).
void rope_neox(float* x, int D, i64 pos, float base) {
  const int half = D / 2;
  for (int i = 0; i < half; ++i) {
    const double theta = static_cast<double>(pos) *
                         std::pow(static_cast<double>(base), -2.0 * i / static_cast<double>(D));
    const float c = static_cast<float>(std::cos(theta)), s = static_cast<float>(std::sin(theta));
    const float a = x[i], b = x[i + half];
    x[i] = a * c - b * s;
    x[i + half] = a * s + b * c;
  }
}

void head_norm(float* x, int n_heads, int D, const float* w, float eps) {
  for (int h = 0; h < n_heads; ++h) cpu::rms_norm(x + h * D, w, x + h * D, D, eps);
}

}  // namespace

struct CpuDrafter::Impl {
  const DraftModel& dm;
  const inkling::Model& tm;
  cpu::ThreadPool& pool;
  i64 max_ctx;
  i64 cap;
  std::vector<std::vector<float>> k, v;  // per layer [cap][Hkv*D]
  std::vector<float> f_rnn;              // [cap][E]
  std::vector<bool> have_rnn;

  Impl(const DraftModel& d, const inkling::Model& t, cpu::ThreadPool& p, i64 mc)
      : dm(d), tm(t), pool(p), max_ctx(mc), cap(mc + d.hp.block_size) {
    const i64 kv = d.hp.n_embd_kv();
    k.assign(sz(d.hp.n_layer), std::vector<float>(sz(cap * kv)));
    v.assign(sz(d.hp.n_layer), std::vector<float>(sz(cap * kv)));
    f_rnn.assign(sz(cap * d.hp.n_embd), 0.0f);
    have_rnn.assign(sz(cap), false);
  }

  // out[t] = rms_norm(sum_k mix[k] f_k[t]) * norm.
  void mix(const float* feats, i64 n, const float* w_mix, const float* w_norm, float* out) const {
    const int E = dm.hp.n_embd, NF = dm.hp.n_features();
    for (i64 t = 0; t < n; ++t) {
      float* o = out + t * E;
      const float* f = feats + t * NF * E;
      for (int e = 0; e < E; ++e) {
        float acc = 0.0f;
        for (int kf = 0; kf < NF; ++kf) acc += w_mix[kf] * f[kf * E + e];
        o[e] = acc;
      }
      cpu::rms_norm(o, w_norm, o, E, dm.hp.rms_eps);
    }
  }
};

CpuDrafter::CpuDrafter(const DraftModel& draft, const inkling::Model& target, cpu::ThreadPool& pool,
                       std::int64_t max_ctx)
    : impl_(std::make_unique<Impl>(draft, target, pool, max_ctx)) {}

CpuDrafter::~CpuDrafter() = default;

void CpuDrafter::reset() { std::fill(impl_->have_rnn.begin(), impl_->have_rnn.end(), false); }

void CpuDrafter::inject(std::int64_t p0, std::int64_t n, const float* features) {
  auto& I = *impl_;
  const auto& hp = I.dm.hp;
  if (p0 < 0 || p0 + n > I.max_ctx) throw std::out_of_range("inject: position out of range");
  const i64 E = hp.n_embd, Hkv = hp.n_embd_kv();
  std::vector<float> c(sz(n * E)), kk(sz(n * Hkv)), vv(sz(n * Hkv));
  for (int il = 0; il < hp.n_layer; ++il) {
    const auto& L = I.dm.layers[sz(il)];
    I.mix(features, n, L.ctx_mix, L.ctx_norm, c.data());
    cpu::matmul(I.pool, L.wk_ctx, c.data(), n, E, kk.data(), Hkv);
    cpu::matmul(I.pool, L.wv_ctx, c.data(), n, E, vv.data(), Hkv);
    for (i64 t = 0; t < n; ++t) {
      float* kr = kk.data() + t * Hkv;
      head_norm(kr, hp.n_head_kv, hp.head_dim, L.k_ctx_norm, hp.rms_eps);
      for (int h = 0; h < hp.n_head_kv; ++h)
        rope_neox(kr + h * hp.head_dim, hp.head_dim, p0 + t, hp.rope_base);
      std::copy(kr, kr + Hkv, I.k[sz(il)].begin() + (p0 + t) * Hkv);
      std::copy(vv.begin() + t * Hkv, vv.begin() + (t + 1) * Hkv,
                I.v[sz(il)].begin() + (p0 + t) * Hkv);
    }
  }
  I.mix(features, n, I.dm.markov_ctx_mix, I.dm.markov_ctx_norm, c.data());
  for (i64 t = 0; t < n; ++t) {
    std::copy(c.begin() + t * E, c.begin() + (t + 1) * E, I.f_rnn.begin() + (p0 + t) * E);
    I.have_rnn[sz(p0 + t)] = true;
  }
}

CpuDrafter::Draft CpuDrafter::draft(std::int32_t anchor, std::int64_t pos0, int n_draft) {
  auto& I = *impl_;
  const auto& hp = I.dm.hp;
  const auto& tm = I.tm;
  if (n_draft < 1 || n_draft > hp.max_draft()) throw std::invalid_argument("draft: bad n_draft");
  const i64 B = n_draft + 1;
  if (pos0 < 1 || pos0 + B > I.cap) throw std::out_of_range("draft: position out of range");
  if (!I.have_rnn[sz(pos0 - 1)]) throw std::logic_error("draft: context state missing");
  const i64 E = hp.n_embd, D = hp.head_dim, Hq = i64{hp.n_head} * D, Hkv = hp.n_embd_kv();
  const i64 V = tm.hp.n_vocab, R = hp.rank;
  const int G = hp.n_head / hp.n_head_kv;

  // Block input.
  std::vector<float> x(sz(B * E));
  cpu::dequantize_row(tm.token_embd.type, tm.token_embd.row(anchor), x.data(), E);
  cpu::rms_norm(x.data(), I.dm.token_embd_norm, x.data(), E, hp.rms_eps);
  for (i64 i = 1; i < B; ++i)
    std::copy(I.dm.mask_embd + (i - 1) * E, I.dm.mask_embd + i * E, x.begin() + i * E);

  std::vector<float> h(sz(B * E)), q(sz(B * Hq)), kk(sz(B * Hkv)), vv(sz(B * Hkv)), att(sz(B * Hq)),
      o(sz(B * E)), gt(sz(B * hp.n_ff)), up(sz(B * hp.n_ff));
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  for (int il = 0; il < hp.n_layer; ++il) {
    const auto& L = I.dm.layers[sz(il)];
    for (i64 i = 0; i < B; ++i)
      cpu::rms_norm(x.data() + i * E, L.attn_norm, h.data() + i * E, E, hp.rms_eps);
    cpu::matmul(I.pool, L.wq, h.data(), B, E, q.data(), Hq);
    cpu::matmul(I.pool, L.wk, h.data(), B, E, kk.data(), Hkv);
    cpu::matmul(I.pool, L.wv, h.data(), B, E, vv.data(), Hkv);
    for (i64 i = 0; i < B; ++i) {
      head_norm(q.data() + i * Hq, hp.n_head, static_cast<int>(D), L.q_norm, hp.rms_eps);
      head_norm(kk.data() + i * Hkv, hp.n_head_kv, static_cast<int>(D), L.k_norm, hp.rms_eps);
      for (int hh = 0; hh < hp.n_head; ++hh)
        rope_neox(q.data() + i * Hq + hh * D, static_cast<int>(D), pos0 + i, hp.rope_base);
      for (int hh = 0; hh < hp.n_head_kv; ++hh)
        rope_neox(kk.data() + i * Hkv + hh * D, static_cast<int>(D), pos0 + i, hp.rope_base);
      std::copy(kk.begin() + i * Hkv, kk.begin() + (i + 1) * Hkv,
                I.k[sz(il)].begin() + (pos0 + i) * Hkv);
      std::copy(vv.begin() + i * Hkv, vv.begin() + (i + 1) * Hkv,
                I.v[sz(il)].begin() + (pos0 + i) * Hkv);
    }
    // Non-causal attention; every row uses the anchor's window.
    const i64 j0 = L.is_swa ? std::max<i64>(0, pos0 - hp.n_swa + 1) : 0;
    const i64 j1 = pos0 + B;  // exclusive
    const float* K = I.k[sz(il)].data();
    const float* Vc = I.v[sz(il)].data();
    I.pool.parallel_for(B * hp.n_head, 1, [&](i64 lo, i64 hi, int) {
      std::vector<double> s(sz(j1 - j0));
      for (i64 w = lo; w < hi; ++w) {
        const i64 i = w / hp.n_head, hh = w % hp.n_head, kvh = hh / G;
        const float* qr = q.data() + i * Hq + hh * D;
        double m = -INFINITY;
        for (i64 j = j0; j < j1; ++j) {
          const float* kr = K + j * Hkv + kvh * D;
          double d = 0;
          for (i64 e = 0; e < D; ++e) d += static_cast<double>(qr[e]) * kr[e];
          s[sz(j - j0)] = d * scale;
          m = std::max(m, s[sz(j - j0)]);
        }
        double l = 0;
        for (auto& e : s) {
          e = std::exp(e - m);
          l += e;
        }
        float* out = att.data() + i * Hq + hh * D;
        for (i64 e = 0; e < D; ++e) {
          double a = 0;
          for (i64 j = j0; j < j1; ++j) a += s[sz(j - j0)] * Vc[j * Hkv + kvh * D + e];
          out[e] = static_cast<float>(a / l);
        }
      }
    });
    cpu::matmul(I.pool, L.wo, att.data(), B, Hq, o.data(), E);
    for (i64 e = 0; e < B * E; ++e) x[sz(e)] += o[sz(e)];
    for (i64 i = 0; i < B; ++i)
      cpu::rms_norm(x.data() + i * E, L.ffn_norm, h.data() + i * E, E, hp.rms_eps);
    cpu::matmul(I.pool, L.gate, h.data(), B, E, gt.data(), hp.n_ff);
    cpu::matmul(I.pool, L.up, h.data(), B, E, up.data(), hp.n_ff);
    for (std::size_t e = 0; e < gt.size(); ++e) {
      const float g = gt[e];
      gt[e] = g / (1.0f + std::exp(-g)) * up[e];
    }
    cpu::matmul(I.pool, L.down, gt.data(), B, hp.n_ff, o.data(), E);
    for (i64 e = 0; e < B * E; ++e) x[sz(e)] += o[sz(e)];
  }
  for (i64 i = 0; i < B; ++i)
    cpu::rms_norm(x.data() + i * E, I.dm.output_norm, h.data() + i * E, E, hp.rms_eps);

  // Base logits of the draft rows from the target's LM head.
  Draft out;
  out.logits.resize(sz(n_draft * V));
  cpu::matmul(I.pool, tm.output, h.data() + E, n_draft, E, out.logits.data(), V);

  // Markov head, row by row.
  const float* frnn = I.f_rnn.data() + (pos0 - 1) * E;
  std::vector<float> state(sz(R), 0.0f), joint(sz(2 * E + 2 * R)), j(sz(3 * R)), markov(sz(R)),
      bias(sz(V));
  std::int32_t prev = anchor;
  for (i64 i = 1; i < B; ++i) {
    std::copy(state.begin(), state.end(), joint.begin());
    cpu::dequantize_row(I.dm.markov_w1.type, I.dm.markov_w1.row(prev), joint.data() + R, R);
    std::copy(h.begin() + i * E, h.begin() + (i + 1) * E, joint.begin() + 2 * R);
    std::copy(frnn, frnn + E, joint.begin() + 2 * R + E);
    cpu::matmul(I.pool, I.dm.joint_proj, joint.data(), 1, 2 * E + 2 * R, j.data(), 3 * R);
    for (i64 r = 0; r < 3 * R; ++r) j[sz(r)] += I.dm.joint_proj_b[r];
    for (i64 r = 0; r < R; ++r) {
      const float gate = cpu::sigmoid(j[sz(r)]);
      const float cand = std::tanh(j[sz(R + r)]);
      state[sz(r)] = cand + gate * (state[sz(r)] - cand);
      markov[sz(r)] = std::tanh(j[sz(2 * R + r)]);
    }
    cpu::matmul(I.pool, I.dm.markov_w2, markov.data(), 1, R, bias.data(), V);
    float* row = out.logits.data() + (i - 1) * V;
    std::int32_t best = 0;
    for (i64 t = 0; t < V; ++t) {
      float val = row[t] + bias[sz(t)] + (I.dm.markov_w2_b ? I.dm.markov_w2_b[t] : 0.0f);
      if (hp.logit_softcap > 0.0f) val = hp.logit_softcap * std::tanh(val / hp.logit_softcap);
      row[t] = val;
      if (val > row[best]) best = static_cast<std::int32_t>(t);
    }
    prev = best;
    out.tokens.push_back(best);
  }
  return out;
}

}  // namespace doli::mtp
