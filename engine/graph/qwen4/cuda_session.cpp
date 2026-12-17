#include "graph/qwen4/cuda_session.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <set>
#include <stdexcept>
#include <string>

#include "backend/cpu/quant.h"
#include "backend/cuda/cuda_check.h"
#include "backend/cuda/hybrid.h"

namespace doli::qwen4 {

namespace {

using i64 = std::int64_t;
using cuda::Arena;

std::size_t sz(i64 n) { return static_cast<std::size_t>(n); }

// ---------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------

// Two passes over the same binding code: the first measures, the second
// allocates from the arenas and copies.
class Uploader {
 public:
  bool commit = false;
  bool split_x = false;
  std::size_t dev_size = 0, host_size = 0;
  Arena dev, host;

  const void* place(const void* src, std::size_t bytes, bool on_host) {
    if (!src) return nullptr;
    if (!commit) {
      (on_host ? host_size : dev_size) += Arena::round_up(bytes);
      return nullptr;
    }
    void* dst = on_host ? host.alloc(bytes) : dev.alloc(bytes);
    if (on_host) {
      std::memcpy(dst, src, bytes);
    } else {
      DOLI_CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
    }
    return dst;
  }

  cuda::Weight weight(const cpu::Weight& w, i64 n_stack = 1, bool on_host = false) {
    cuda::Weight d;
    if (!w.data) return d;
    if (!cuda::supports(w.type)) {
      throw ModelError("CUDA backend cannot read weight type " +
                       std::string(gguf::type_traits(w.type).name));
    }
    d.type = w.type;
    d.n_in = w.n_in;
    d.n_out = w.n_out;
    d.row_stride = w.row_stride;
    d.expert_stride = sz(w.n_out) * w.row_stride;
    d.split_x = split_x;
    d.data = place(w.data, sz(n_stack) * d.expert_stride, on_host);
    return d;
  }

  // A vector of n floats as a one-row F32 matrix (y = w . x).
  cuda::Weight row(const float* p, i64 n) {
    cpu::Weight w;
    w.type = gguf::GgmlType::F32;
    w.n_in = n;
    w.n_out = 1;
    w.row_stride = sz(n) * sizeof(float);
    w.data = reinterpret_cast<const std::byte*>(p);
    return weight(w);
  }

  const float* f32(const float* p, i64 n) {
    return static_cast<const float*>(place(p, sz(n) * sizeof(float), false));
  }
};

struct Bound {
  std::vector<CudaLayer> layers;
  const float* out_hc_norm = nullptr;
  cuda::Weight out_hc_down, out_hc_up, output;
};

void bind_weights(const Model& m, const std::set<int>& host_layers, Uploader& u, Bound& out) {
  const auto& hp = m.hp;
  const i64 E = hp.n_embd, HW = hp.hc_width(), NE = hp.n_expert;
  out.out_hc_norm = u.f32(m.out_hc_norm, HW);
  out.out_hc_down = u.weight(m.out_hc_down);
  out.out_hc_up = u.weight(m.out_hc_up);
  out.output = u.weight(m.output);
  out.layers.assign(m.layers.size(), {});
  for (std::size_t il = 0; il < m.layers.size(); ++il) {
    const LayerWeights& L = m.layers[il];
    CudaLayer& C = out.layers[il];
    const bool on_host = host_layers.count(static_cast<int>(il)) > 0;
    C.recurrent = L.recurrent;
    C.experts_on_host = on_host;
    C.hc_attn_norm = u.f32(L.hc_attn_norm, HW);
    C.hc_ffn_norm = u.f32(L.hc_ffn_norm, HW);
    C.hc_attn_down_inject = u.weight(L.hc_attn_down_inject);
    C.hc_attn_up = u.weight(L.hc_attn_up);
    C.hc_ffn_down_inject = u.weight(L.hc_ffn_down_inject);
    C.hc_ffn_up = u.weight(L.hc_ffn_up);
    if (L.recurrent) {
      C.qkv_gate = u.weight(L.qkv_gate);
      C.ssm_beta_alpha = u.weight(L.ssm_beta_alpha);
      C.ssm_out = u.weight(L.ssm_out);
      C.ssm_conv1d = u.f32(L.ssm_conv1d, i64{hp.ssm_channels()} * hp.ssm_conv);
      C.ssm_dt_bias = u.f32(L.ssm_dt_bias, hp.ssm_v_heads);
      C.ssm_a = u.f32(L.ssm_a, hp.ssm_v_heads);
      C.ssm_norm = u.f32(L.ssm_norm, hp.ssm_dim);
    } else {
      C.wq = u.weight(L.wq);
      C.wk = u.weight(L.wk);
      C.wv = u.weight(L.wv);
      C.wo = u.weight(L.wo);
      C.idx_q = u.weight(L.idx_q);
      C.idx_k = u.weight(L.idx_k);
      C.q_norm = u.f32(L.q_norm, hp.head_dim);
      C.k_norm = u.f32(L.k_norm, hp.head_dim);
      C.idx_q_norm = u.f32(L.idx_q_norm, hp.idx_dim);
      C.idx_k_norm = u.f32(L.idx_k_norm, hp.idx_dim);
    }
    if (static_cast<int>(il) == hp.ple_layer) {
      C.ple_key = u.weight(L.ple_key);
      C.ple_value = u.weight(L.ple_value);
      C.ple_norm_key = u.f32(L.ple_norm_key, HW);
      C.ple_norm_query = u.f32(L.ple_norm_query, HW);
      C.ple_norm_conv = u.f32(L.ple_norm_conv, HW);
      C.ple_conv1d = u.f32(L.ple_conv1d, HW * hp.ple_conv_kernel);
    }
    C.gate_inp = u.weight(L.gate_inp);
    C.gate_exps = u.weight(L.gate_exps, NE, on_host);
    C.up_exps = u.weight(L.up_exps, NE, on_host);
    C.down_exps = u.weight(L.down_exps, NE, on_host);
    C.gate_inp_shexp = u.row(L.gate_inp_shexp, E);
    C.gate_shexp = u.weight(L.gate_shexp);
    C.up_shexp = u.weight(L.up_shexp);
    C.down_shexp = u.weight(L.down_shexp);
  }
}

std::size_t stacked_bytes(const cpu::Weight& w, i64 n) { return sz(n) * sz(w.n_out) * w.row_stride; }

}  // namespace

std::size_t CudaModel::expert_bytes(const Model& m, int layer) {
  const auto& L = m.layers[sz(layer)];
  const i64 NE = m.hp.n_expert;
  return Arena::round_up(stacked_bytes(L.gate_exps, NE)) + Arena::round_up(stacked_bytes(L.up_exps, NE)) +
         Arena::round_up(stacked_bytes(L.down_exps, NE));
}

std::size_t CudaModel::fixed_bytes(const Model& m) {
  std::set<int> all;
  for (int il = 0; il < m.hp.n_layer; ++il) all.insert(il);
  Uploader u;
  Bound b;
  bind_weights(m, all, u, b);
  return u.dev_size;
}

std::vector<int> CudaModel::choose_host_experts(const Model& m, std::size_t budget) {
  std::size_t used = fixed_bytes(m);
  if (used > budget) throw std::runtime_error("qwen4: the non-expert weights alone exceed the device budget");
  std::vector<int> host;
  for (int il = 0; il < m.hp.n_layer; ++il) {
    const std::size_t e = expert_bytes(m, il);
    if (used + e <= budget && host.empty()) {
      used += e;
    } else {
      host.push_back(il);  // this layer and every later one
    }
  }
  return host;
}

CudaModel::CudaModel(const Model& h, Options o)
    : host(h), device(o.device), split_activations(o.split_activations) {
  const std::set<int> host_layers(o.host_expert_layers.begin(), o.host_expert_layers.end());
  host_expert_layers.assign(host_layers.begin(), host_layers.end());
  cuda::DeviceGuard guard(device);
  Uploader u;
  u.split_x = split_activations;
  Bound b;
  bind_weights(host, host_layers, u, b);
  device_bytes = u.dev_size;
  host_bytes = u.host_size;
  dev_ = cuda::DeviceBuffer(device, std::max<std::size_t>(device_bytes, 256));
  if (host_bytes) pinned_ = cuda::PinnedBuffer(host_bytes);
  u.dev = Arena(dev_.data(), dev_.size());
  u.host = Arena(pinned_.data(), pinned_.size());
  u.commit = true;
  bind_weights(host, host_layers, u, b);
  layers = std::move(b.layers);
  out_hc_norm = b.out_hc_norm;
  out_hc_down = b.out_hc_down;
  out_hc_up = b.out_hc_up;
  output = b.output;
}

// ---------------------------------------------------------------------------
// Session state and scratch
// ---------------------------------------------------------------------------

namespace {

constexpr i64 kHeadRows = 32;  // LM-head rows per pass when every position wants logits

}  // namespace

struct CudaSession::Impl {
  cuda::Stream stream;
  cuda::DeviceBuffer mem;  // everything below, carved from one allocation
  Arena arena;
  cuda::PinnedBuffer staging;  // host rows to upload: embeddings, then n-gram rows

  struct Layer {
    float* conv = nullptr;   // GDN: [ssm_conv - 1][channels]
    float* state = nullptr;  // GDN: [v_heads][dim][dim]
    std::uint16_t *k = nullptr, *v = nullptr, *idx_raw = nullptr, *idx_pool = nullptr;  // QSA
  };
  std::vector<Layer> layers;
  float* ple_hist = nullptr;  // [ple_hist][hc_width]

  // Scratch, sized for ubatch tokens.
  float *emb, *res, *xn, *lo, *gate, *cur, *out, *inject;
  float *ple_emb, *key, *value, *gated, *padded;
  float *qkvz, *ba, *convo, *o;
  float *qf, *kr, *vr, *iq, *ik, *q, *attn, *scores;
  int *sel_rows, *n_sel;
  float *logits_r, *wsel, *eg, *eu, *ey, *gs, *us, *ds, *sg;
  int* sel;
  cuda::MoeSortOut sort;
  float *head_x, *head_logits;
  i64 max_sel = 0, max_blocks = 0, n_top = 0;

  std::vector<std::int32_t> toks;  // the sequence as the n-gram hash sees it
  std::vector<float> host_logits;

  // Lays out (or, with a null base, measures) every buffer.
  std::size_t layout(const HParams& hp, const Options& opt, std::byte* base) {
    std::size_t at = 0;
    auto take = [&](std::size_t bytes) -> void* {
      void* p = base ? base + at : nullptr;
      at += Arena::round_up(std::max<std::size_t>(bytes, 4));
      return p;
    };
    auto f = [&](i64 n) { return static_cast<float*>(take(sz(n) * sizeof(float))); };
    auto h = [&](i64 n) { return static_cast<std::uint16_t*>(take(sz(n) * 2)); };
    auto in = [&](i64 n) { return static_cast<int*>(take(sz(n) * sizeof(int))); };
    const i64 U = opt.ubatch, E = hp.n_embd, HC = hp.hc, HW = hp.hc_width(), R = hp.hc_rank;
    const i64 C = hp.ssm_channels(), V = hp.ssm_v(), HV = hp.ssm_v_heads, D = hp.ssm_dim;
    const i64 H = hp.n_head, AD = hp.head_dim, KV = hp.n_embd_kv(), I = hp.idx_dim, IH = hp.idx_head;
    const i64 P = hp.kpool, NE = hp.n_expert, KU = hp.n_expert_used, FF = hp.n_ff_exp, FS = hp.n_ff_shexp;
    n_top = hp.idx_top_k / P;
    max_sel = n_top * P + P - 1;
    max_blocks = opt.max_ctx / P + 1;
    layers.assign(sz(hp.n_layer), {});
    for (int il = 0; il < hp.n_layer; ++il) {
      auto& L = layers[sz(il)];
      if (hp.is_recurrent[sz(il)]) {
        L.conv = f(i64{hp.ssm_conv - 1} * C);
        L.state = f(HV * D * D);
      } else {
        L.k = h(opt.max_ctx * KV);
        L.v = h(opt.max_ctx * KV);
        L.idx_raw = h(opt.max_ctx * I);
        L.idx_pool = h(max_blocks * I);
      }
    }
    ple_hist = f(i64{hp.ple_hist()} * HW);
    emb = f(U * E);
    res = f(U * HW);
    xn = f(U * HW);
    lo = f(U * (R + HC));
    gate = f(U * HW);
    cur = f(U * E);
    out = f(U * E);
    inject = f(U * HC);
    ple_emb = f(U * hp.ple_width());
    key = f(U * HW);
    value = f(U * E);
    gated = f(U * HW);
    padded = f((hp.ple_hist() + U) * HW);
    qkvz = f(U * (C + V));
    ba = f(U * 2 * HV);
    convo = f(U * C);
    o = f(U * V);
    qf = f(U * H * 2 * AD);
    kr = f(U * KV);
    vr = f(U * KV);
    iq = f(U * IH * I);
    ik = f(U * I);
    q = f(U * H * AD);
    attn = f(U * H * AD);
    scores = f(U * max_blocks);
    sel_rows = in(U * max_sel);
    n_sel = in(U);
    logits_r = f(U * NE);
    sel = in(U * KU);
    wsel = f(U * KU);
    eg = f(U * KU * FF);
    eu = f(U * KU * FF);
    ey = f(U * KU * E);
    gs = f(U * FS);
    us = f(U * FS);
    ds = f(U * E);
    sg = f(U);
    const int tiles = cuda::moe_max_tiles(static_cast<int>(U * KU), static_cast<int>(NE));
    sort.sorted_expert = in(U * KU);
    sort.x_rows = in(U * KU);
    sort.pos_of_pair = in(U * KU);
    sort.offsets = in(NE);
    sort.counts = in(NE);
    sort.tile_expert = in(tiles);
    sort.tile_row = in(tiles);
    sort.n_tiles = in(1);
    head_x = f(kHeadRows * E);
    head_logits = f(kHeadRows * hp.n_vocab);
    return at;
  }
};

std::size_t CudaSession::device_reserve(const HParams& hp, const Options& options) {
  Impl tmp;
  return tmp.layout(hp, options, nullptr) + (std::size_t{256} << 20);  // + kernel/runtime headroom
}

CudaSession::CudaSession(const CudaModel& model, Options options)
    : model_(model), opt_(options), impl_(std::make_unique<Impl>()) {
  const auto& hp = model_.host.hp;
  if (opt_.ubatch <= 0 || opt_.max_ctx <= 0) throw std::invalid_argument("bad session options");
  cuda::DeviceGuard guard(model_.device);
  Impl& st = *impl_;
  st.stream = cuda::Stream(model_.device);
  const std::size_t bytes = st.layout(hp, opt_, nullptr);
  st.mem = cuda::DeviceBuffer(model_.device, bytes);
  st.layout(hp, opt_, static_cast<std::byte*>(st.mem.data()));
  st.staging = cuda::PinnedBuffer(sz(opt_.ubatch) *
                                  sz(std::max<i64>(hp.n_embd, hp.ple_width())) * sizeof(float));
  reset();
}

CudaSession::~CudaSession() = default;

void CudaSession::reset() {
  const auto& hp = model_.host.hp;
  Impl& st = *impl_;
  cuda::DeviceGuard guard(model_.device);
  cudaStream_t s = st.stream.get();
  n_past_ = 0;
  for (int il = 0; il < hp.n_layer; ++il) {
    const auto& L = st.layers[sz(il)];
    if (L.conv) {
      DOLI_CUDA_CHECK(cudaMemsetAsync(L.conv, 0, sz(i64{hp.ssm_conv - 1} * hp.ssm_channels()) * 4, s));
      DOLI_CUDA_CHECK(cudaMemsetAsync(
          L.state, 0, sz(i64{hp.ssm_v_heads} * hp.ssm_dim * hp.ssm_dim) * 4, s));
    }
  }
  DOLI_CUDA_CHECK(cudaMemsetAsync(st.ple_hist, 0, sz(i64{hp.ple_hist()} * hp.hc_width()) * 4, s));
  DOLI_CUDA_CHECK(cudaStreamSynchronize(s));
  st.toks.clear();
}

std::vector<float> CudaSession::decode(std::span<const std::int32_t> tokens, bool all_logits) {
  if (tokens.empty()) return {};
  if (n_past_ + static_cast<i64>(tokens.size()) > opt_.max_ctx)
    throw std::length_error("qwen4 CudaSession: context full");
  cuda::DeviceGuard guard(model_.device);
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

// ---------------------------------------------------------------------------
// Forward pass of one chunk
// ---------------------------------------------------------------------------

std::vector<float> CudaSession::forward(std::span<const std::int32_t> tokens, std::int64_t first,
                                        Rows want) {
  const Model& m = model_.host;
  const HParams& hp = m.hp;
  Impl& st = *impl_;
  cudaStream_t s = st.stream.get();
  const i64 T = static_cast<i64>(tokens.size()), p0 = n_past_;
  const i64 E = hp.n_embd, HC = hp.hc, HW = hp.hc_width(), R = hp.hc_rank;
  const float eps = hp.rms_eps;
  const cuda::RopeParams rope{hp.n_rot, std::pow(hp.rope_base, -2.0f / static_cast<float>(hp.n_rot))};

  // Debug hook: the stage's rows on the host; "l_out" may be replaced.
  std::vector<float> tbuf;
  auto trace = [&](const char* stage, int layer, float* d, i64 rows, i64 width) {
    if (!trace_) return;
    tbuf.resize(sz(rows * width));
    DOLI_CUDA_CHECK(cudaMemcpyAsync(tbuf.data(), d, tbuf.size() * 4, cudaMemcpyDeviceToHost, s));
    DOLI_CUDA_CHECK(cudaStreamSynchronize(s));
    trace_(stage, layer, tbuf.data(), rows, width);
    if (std::strcmp(stage, "l_out") == 0)
      DOLI_CUDA_CHECK(cudaMemcpyAsync(d, tbuf.data(), tbuf.size() * 4, cudaMemcpyHostToDevice, s));
  };

  // The previous chunk may still read the staging rows.
  DOLI_CUDA_CHECK(cudaStreamSynchronize(s));

  // Embeddings (gathered on the host), copied into every stream.
  float* stage = st.staging.as<float>();
  std::vector<std::int32_t> hash_tok(sz(T));
  for (i64 t = 0; t < T; ++t) {
    const float* row = input_row(first + t);
    if (row) {
      std::memcpy(stage + t * E, row, sz(E) * sizeof(float));
      hash_tok[sz(t)] = hp.ple_image;
    } else {
      const std::int32_t tok = tokens[sz(t)];
      if (tok < 0 || tok >= hp.n_vocab) throw std::out_of_range("token id out of range");
      cpu::dequantize_row(m.tok_embd.type, m.tok_embd.row(tok), stage + t * E, E);
      hash_tok[sz(t)] = tok;
    }
  }
  DOLI_CUDA_CHECK(cudaMemcpyAsync(st.emb, stage, sz(T * E) * 4, cudaMemcpyHostToDevice, s));
  cuda::hc_broadcast(st.emb, T, static_cast<int>(HC), E, st.res, s);
  const std::size_t hist_before = st.toks.size();
  st.toks.insert(st.toks.end(), hash_tok.begin(), hash_tok.end());

  // Hyper-connection mixer: cur = mix(res) of `rows` tokens; inject may be null.
  auto hc_mix = [&](const float* res, const float* norm, const cuda::Weight& down, const cuda::Weight& up,
                    float* cur, float* inject, i64 rows) {
    const i64 NL = down.n_out;
    cuda::hc_norm(res, norm, rows, static_cast<int>(HC), E, eps, st.xn, s);
    cuda::mat_mul(down, st.xn, rows, HW, st.lo, NL, s);
    cuda::hc_lowrank(st.lo, rows, NL, static_cast<int>(R), static_cast<int>(HC), inject, s);
    cuda::mat_mul(up, st.lo, rows, NL, st.gate, HW, s);
    cuda::hc_mix_out(st.xn, st.gate, rows, static_cast<int>(HC), E, cur, s);
  };

  for (int il = 0; il < hp.n_layer; ++il) {
    const CudaLayer& L = model_.layers[sz(il)];
    auto& S = st.layers[sz(il)];

    // ---------------------------------------------------------------- PLE
    if (il == hp.ple_layer) {
      const i64 NH = hp.n_ple_heads(), PD = hp.ple_head_dim, PW = hp.ple_width(), HIST = hp.ple_hist();
      // The staging rows of the embeddings were read by the copy above.
      DOLI_CUDA_CHECK(cudaStreamSynchronize(s));
      for (i64 t = 0; t < T; ++t) {
        const auto hist = std::span<const std::int32_t>(st.toks).subspan(0, hist_before + sz(t) + 1);
        const auto rows = CpuSession::ngram_rows(hp, hist);
        for (i64 h = 0; h < NH; ++h)
          cpu::dequantize_row(m.ple_table.type, m.ple_table.row(rows[sz(h)]), stage + t * PW + h * PD, PD);
      }
      DOLI_CUDA_CHECK(cudaMemcpyAsync(st.ple_emb, stage, sz(T * PW) * 4, cudaMemcpyHostToDevice, s));
      cuda::mat_mul(L.ple_key, st.ple_emb, T, PW, st.key, HW, s);
      cuda::mat_mul(L.ple_value, st.ple_emb, T, PW, st.value, E, s);
      DOLI_CUDA_CHECK(cudaMemcpyAsync(st.padded, st.ple_hist, sz(HIST * HW) * 4, cudaMemcpyDeviceToDevice, s));
      cuda::ple_gate(st.key, st.res, st.value, L.ple_norm_key, L.ple_norm_query, L.ple_norm_conv, T,
                     static_cast<int>(HC), E, eps, st.gated, st.padded + HIST * HW, s);
      cuda::ple_conv(st.padded, L.ple_conv1d, hp.ple_conv_kernel, hp.ple_ngram, T, HW, st.gated, st.res, s);
      DOLI_CUDA_CHECK(cudaMemcpyAsync(st.ple_hist, st.padded + T * HW, sz(HIST * HW) * 4,
                                      cudaMemcpyDeviceToDevice, s));
    }

    // -------------------------------------------------------- token mixer
    hc_mix(st.res, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, st.cur, st.inject, T);
    trace("hc_mixed_attn", il, st.cur, T, E);

    if (L.recurrent) {
      const i64 C = hp.ssm_channels(), V = hp.ssm_v(), D = hp.ssm_dim;
      const int HK = hp.ssm_k_heads, HV = hp.ssm_v_heads;
      cuda::mat_mul(L.qkv_gate, st.cur, T, E, st.qkvz, C + V, s);
      cuda::mat_mul(L.ssm_beta_alpha, st.cur, T, E, st.ba, 2 * HV, s);
      cuda::gdn_conv(st.qkvz, C + V, T, C, L.ssm_conv1d, hp.ssm_conv, S.conv, st.convo, s);
      trace("conv_output_silu", il, st.convo, T, C);
      cuda::l2_norm_heads(st.convo, C, T, 2 * HK, static_cast<int>(D), eps, s);
      cuda::gdn_recurrence(st.convo, C, st.ba, T, HK, HV, static_cast<int>(D), L.ssm_dt_bias, L.ssm_a,
                           S.state, st.o, s);
      trace("attn_output", il, st.o, T, V);
      cuda::gdn_gate_norm(st.o, st.qkvz + C, C + V, T, HV, static_cast<int>(D), L.ssm_norm, eps, s);
      trace("final_output", il, st.o, T, V);
      cuda::mat_mul(L.ssm_out, st.o, T, V, st.out, E, s);
      trace("linear_attn_out", il, st.out, T, E);
    } else {
      const int H = hp.n_head, HKV = hp.n_head_kv, D = hp.head_dim, I = hp.idx_dim, IH = hp.idx_head;
      const int P = hp.kpool;
      const i64 KV = hp.n_embd_kv();
      cuda::mat_mul(L.wq, st.cur, T, E, st.qf, i64{H} * 2 * D, s);
      cuda::mat_mul(L.wk, st.cur, T, E, st.kr, KV, s);
      cuda::mat_mul(L.wv, st.cur, T, E, st.vr, KV, s);
      cuda::mat_mul(L.idx_q, st.cur, T, E, st.iq, i64{IH} * I, s);
      cuda::mat_mul(L.idx_k, st.cur, T, E, st.ik, I, s);

      cuda::QsaPrep pr;
      pr.qf = st.qf;
      pr.q = st.q;
      pr.k = st.kr;
      pr.iq = st.iq;
      pr.q_norm = L.q_norm;
      pr.k_norm = L.k_norm;
      pr.iq_norm = L.idx_q_norm;
      pr.T = T;
      pr.p0 = p0;
      pr.H = H, pr.Hkv = HKV, pr.D = D, pr.IH = IH, pr.I = I;
      pr.eps = eps;
      pr.rope = rope;
      cuda::qsa_prep(pr, s);
      cuda::store_f16_rows(st.kr, KV, T, KV, S.k, p0, s);
      cuda::store_f16_rows(st.vr, KV, T, KV, S.v, p0, s);
      cuda::store_f16_rows(st.ik, I, T, I, S.idx_raw, p0, s);
      cuda::idx_pool(S.idx_raw, p0 / P, (p0 + T) / P, P, I, L.idx_k_norm, eps, rope, S.idx_pool, s);

      cuda::IdxSelect is;
      is.iq = st.iq;
      is.pool = S.idx_pool;
      is.T = T;
      is.p0 = p0;
      is.IH = IH, is.I = I, is.P = P, is.n_top = static_cast<int>(st.n_top);
      is.sel = st.sel_rows;
      is.n_sel = st.n_sel;
      is.max_sel = st.max_sel;
      is.scores = st.scores;
      is.max_blocks = st.max_blocks;
      cuda::idx_select(is, s);

      cuda::QsaAttn at;
      at.q = st.q;
      at.qf = st.qf;
      at.k = S.k;
      at.v = S.v;
      at.sel = st.sel_rows;
      at.n_sel = st.n_sel;
      at.T = T;
      at.max_sel = st.max_sel;
      at.H = H, at.Hkv = HKV, at.D = D;
      at.out = st.attn;
      cuda::qsa_attention(at, s);
      cuda::mat_mul(L.wo, st.attn, T, i64{H} * D, st.out, E, s);
    }
    cuda::hc_combine(st.res, st.out, st.inject, T, static_cast<int>(HC), E, s);

    // ---------------------------------------------------------------- MoE
    hc_mix(st.res, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, st.cur, st.inject, T);
    trace("hc_mixed_ffn", il, st.cur, T, E);
    {
      const int NE = hp.n_expert, KU = hp.n_expert_used;
      const i64 FF = hp.n_ff_exp, FS = hp.n_ff_shexp;
      cuda::mat_mul(L.gate_inp, st.cur, T, E, st.logits_r, NE, s);
      trace("ffn_moe_logits", il, st.logits_r, T, NE);
      cuda::router_softmax_topk(st.logits_r, T, NE, KU, st.sel, st.wsel, s);
      cuda::moe_sort(st.sel, T, KU, NE, st.sort, s);
      cuda::MoeRows rows = cuda::moe_rows(st.sort, T, KU, NE);
      cuda::mat_mul_experts(L.gate_exps, st.cur, E, rows, st.eg, FF, s);
      cuda::mat_mul_experts(L.up_exps, st.cur, E, rows, st.eu, FF, s);
      cuda::silu_mul(st.eg, st.eu, T * KU * FF, s);
      rows.x_rows = nullptr;
      cuda::mat_mul_experts(L.down_exps, st.eg, FF, rows, st.ey, E, s);
      cuda::moe_combine(st.ey, st.sort.pos_of_pair, st.sel, st.wsel, nullptr, T, KU, E, st.out, s);
      // Shared expert with its own sigmoid gate.
      cuda::mat_mul(L.gate_shexp, st.cur, T, E, st.gs, FS, s);
      cuda::mat_mul(L.up_shexp, st.cur, T, E, st.us, FS, s);
      cuda::silu_mul(st.gs, st.us, T * FS, s);
      cuda::mat_mul(L.down_shexp, st.gs, T, FS, st.ds, E, s);
      cuda::mat_mul(L.gate_inp_shexp, st.cur, T, E, st.sg, 1, s);
      cuda::add_sigmoid_gated(st.out, st.ds, st.sg, 1, T, E, s);
    }
    trace("ffn_out", il, st.out, T, E);
    cuda::hc_combine(st.res, st.out, st.inject, T, static_cast<int>(HC), E, s);
    trace("l_out", il, st.res, T, HW);
  }
  n_past_ += T;

  if (want == Rows::kNone) return {};
  // Final mixer, then the LM head, kHeadRows positions at a time.
  const i64 first_row = want == Rows::kAll ? 0 : T - 1;
  std::vector<float> logits(sz((T - first_row) * hp.n_vocab));
  for (i64 r0 = first_row; r0 < T; r0 += kHeadRows) {
    const i64 rows = std::min(kHeadRows, T - r0);
    hc_mix(st.res + r0 * HW, model_.out_hc_norm, model_.out_hc_down, model_.out_hc_up, st.head_x, nullptr,
           rows);
    trace("result_norm", -1, st.head_x, rows, E);
    cuda::mat_mul(model_.output, st.head_x, rows, E, st.head_logits, hp.n_vocab, s);
    DOLI_CUDA_CHECK(cudaMemcpyAsync(logits.data() + (r0 - first_row) * hp.n_vocab, st.head_logits,
                                    sz(rows * hp.n_vocab) * 4, cudaMemcpyDeviceToHost, s));
  }
  DOLI_CUDA_CHECK(cudaStreamSynchronize(s));
  return logits;
}

}  // namespace doli::qwen4
