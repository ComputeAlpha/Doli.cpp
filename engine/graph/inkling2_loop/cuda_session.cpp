#include "graph/inkling2_loop/cuda_session.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

#include "backend/cpu/ops.h"
#include "backend/cpu/quant.h"
#include "backend/cuda/buffer.h"
#include "backend/cuda/cuda_check.h"
#include "backend/cuda/kernels.h"

namespace doli::inkling {

namespace {

using i64 = std::int64_t;
using cuda::Arena;

constexpr float kMixEps = 1e-6f;  // as in the CPU reference (llama.cpp's mix/control)
constexpr int kBlockPool = 12;    // normalised blocks alive within one chunk (10 needed)
constexpr i64 kLogitRows = 16;    // LM-head rows computed per batch

inline std::size_t sz(i64 v) { return static_cast<std::size_t>(v); }

cuda::KvType kv_type(kv::Storage s) {
  return s == kv::Storage::F16 ? cuda::KvType::F16 : cuda::KvType::Q8_0;
}

// Scratch buffers for one chunk of up to Tm tokens.
struct Bufs {
  float *x = nullptr, *attn_out = nullptr, *inpSA = nullptr, *ffn_inp = nullptr, *prelude = nullptr,
        *nrm = nullptr, *mixed = nullptr;
  float* in[3] = {};
  float *Q = nullptr, *K = nullptr, *V = nullptr, *R = nullptr, *sinks = nullptr, *gate = nullptr,
        *kdyn = nullptr, *vdyn = nullptr, *att = nullptr;
  float *messages = nullptr, *g = nullptr, *dctl = nullptr, *gain = nullptr, *forget = nullptr;
  float *h = nullptr, *router = nullptr, *wsel = nullptr, *gu = nullptr, *act = nullptr,
        *ysorted = nullptr, *moe = nullptr;
  int* sel = nullptr;
  cuda::MoeSortOut sort;
  float* blocks[kBlockPool] = {};
  float* partial = nullptr;
  std::size_t partial_floats = 0;
  float* logits = nullptr;
};

// Counts (arena == nullptr) or carves the scratch layout.
std::size_t carve(const HParams& hp, i64 Tm, i64 max_ctx, Arena* arena, Bufs& b) {
  std::size_t total = 0;
  auto f = [&](i64 n) -> float* {
    const std::size_t bytes = sz(n) * sizeof(float);
    total += Arena::round_up(bytes);
    return arena ? static_cast<float*>(arena->alloc(bytes)) : nullptr;
  };
  auto ints = [&](i64 n) -> int* {
    const std::size_t bytes = sz(n) * sizeof(int);
    total += Arena::round_up(bytes);
    return arena ? static_cast<int*>(arena->alloc(bytes)) : nullptr;
  };
  const i64 E = hp.n_embd, Hq = i64{hp.n_head} * hp.head_dim, Hkv = hp.n_embd_kv();
  const i64 KU = hp.n_expert_used, FF = hp.n_ff_exp, NE = hp.n_expert;
  b.x = f(Tm * E);
  b.attn_out = f(Tm * E);
  b.inpSA = f(Tm * E);
  b.ffn_inp = f(Tm * E);
  b.prelude = f(Tm * E);
  b.nrm = f(Tm * E);
  b.mixed = f(Tm * 3 * E);
  for (auto& p : b.in) p = f(Tm * E);
  b.Q = f(Tm * Hq);
  b.K = f(Tm * Hkv);
  b.V = f(Tm * Hkv);
  b.R = f(Tm * hp.n_head * hp.n_rel);
  b.sinks = f(Tm * hp.n_head);
  b.gate = f(Tm * Hq);
  b.kdyn = f(Tm * hp.n_conv * hp.n_head_kv);
  b.vdyn = f(Tm * hp.n_conv * hp.n_head_kv);
  b.att = f(Tm * Hq);
  b.messages = f(Tm * 4 * E);
  b.g = f(Tm * 2 * E);
  b.dctl = f(Tm * hp.gate_rank);
  b.gain = f(Tm * E);
  b.forget = f(Tm * E);
  b.h = f(Tm * E);
  b.router = f(Tm * NE);
  b.wsel = f(Tm * KU);
  b.gu = f(Tm * KU * 2 * FF);
  b.act = f(Tm * KU * FF);
  b.ysorted = f(Tm * KU * E);
  b.moe = f(Tm * E);
  b.sel = ints(Tm * KU);
  b.sort.sorted_expert = ints(Tm * KU);
  b.sort.x_rows = ints(Tm * KU);
  b.sort.pos_of_pair = ints(Tm * KU);
  b.sort.offsets = ints(NE);
  b.sort.counts = ints(NE);
  const i64 max_tiles = cuda::moe_max_tiles(static_cast<int>(Tm * KU), static_cast<int>(NE));
  b.sort.tile_expert = ints(max_tiles);
  b.sort.tile_row = ints(max_tiles);
  b.sort.n_tiles = ints(1);
  for (auto& p : b.blocks) p = f(Tm * E);
  // Attention partials: the largest chunk/decode shape this session sees.
  std::size_t pf = 0;
  for (i64 T = 1; T <= Tm; ++T) {  // the split count, and so the size, is not monotone in T
    pf = std::max(pf, cuda::attention_scratch_floats(T, hp.n_head, hp.head_dim, max_ctx));
  }
  b.partial_floats = pf;
  b.partial = f(static_cast<i64>(pf));
  b.logits = f(kLogitRows * hp.n_vocab);
  return total;
}

}  // namespace

struct CudaSession::Impl {
  int device = 0;
  cuda::Stream stream;
  kv::Layout layout;
  cuda::DeviceBuffer kv_buf;
  std::vector<void*> k_cache, v_cache;
  cuda::DeviceBuffer conv_buf;
  float* conv = nullptr;
  std::size_t conv_floats_per_slot = 0;
  cuda::DeviceBuffer scratch_buf;
  std::size_t scratch_bytes = 0;
  Bufs b;
  cuda::DeviceBuffer expert_stage;  // one host-resident layer's experts during prefill
  cuda::PinnedBuffer staging;       // embeddings of one chunk
  cuda::Event staging_free;
  std::vector<cuda::Event> visit_events;
  std::vector<float> visit_ms;
  // Single-token step: position in device memory, logits row in pinned memory.
  cuda::DeviceBuffer pos_dev;
  cuda::PinnedBuffer pos_host;
  cuda::PinnedBuffer logits_host;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t graph_exec = nullptr;

  ~Impl() {
    if (graph_exec) (void)cudaGraphExecDestroy(graph_exec);
    if (graph) (void)cudaGraphDestroy(graph);
  }
};

std::size_t CudaSession::scratch_bytes_for(const HParams& hp, const Options& o) {
  Bufs b;
  return carve(hp, o.ubatch, o.max_ctx, nullptr, b);
}

namespace {

kv::LayoutParams layout_params(const Model& m, const CudaSession::Options& o) {
  kv::LayoutParams lp;
  for (int s = 0; s < m.hp.n_slots(); ++s) lp.slot_layer.push_back(m.slot_layer(s));
  lp.layer_is_swa = m.hp.is_swa;
  lp.n_values = m.hp.n_embd_kv();
  lp.max_ctx = o.max_ctx;
  lp.n_swa = m.hp.n_swa;
  lp.ubatch = o.ubatch;
  lp.global = o.global_kv;
  lp.local = o.local_kv;
  return lp;
}

constexpr std::size_t kReserveMargin = std::size_t{400} << 20;

// Device buffer for one layer's stacked expert tensors (two arena slices).
std::size_t staging_bytes(const Model& m) {
  std::size_t mx = 0;
  for (auto b : CudaModel::expert_bytes(m)) mx = std::max(mx, b);
  return mx + 2 * 256;
}

}  // namespace

std::size_t CudaSession::device_reserve(const Model& m, const Options& o, bool host_experts) {
  const auto& hp = m.hp;
  const std::size_t conv = sz(i64{hp.n_conv_channels()} * (hp.n_conv - 1)) * sz(hp.n_slots()) * 4;
  return kv::make_layout(layout_params(m, o)).total_bytes() + conv + scratch_bytes_for(hp, o) +
         (host_experts ? staging_bytes(m) : 0) + kReserveMargin;
}

void CudaSession::set_position_for_timing(std::int64_t n) {
  if (n < 0 || n >= opt_.max_ctx) throw std::out_of_range("set_position_for_timing");
  n_past_ = n;
}

CudaSession::CudaSession(const CudaModel& model, Options options)
    : model_(model), opt_(options), impl_(std::make_unique<Impl>()) {
  const auto& hp = model_.host.hp;
  if (opt_.ubatch <= 0 || opt_.max_ctx <= 0) throw std::invalid_argument("bad session options");
  auto& I = *impl_;
  I.device = model_.device;
  cuda::DeviceGuard guard(I.device);
  I.stream = cuda::Stream(I.device);

  // KV caches.
  I.layout = kv::make_layout(layout_params(model_.host, opt_));
  std::size_t kv_total = 0;
  for (const auto& c : I.layout.caches) kv_total += 2 * Arena::round_up(c.k_bytes());
  I.kv_buf = cuda::DeviceBuffer(I.device, kv_total);
  Arena kva(I.kv_buf.data(), I.kv_buf.size());
  for (const auto& c : I.layout.caches) {
    I.k_cache.push_back(kva.alloc(c.k_bytes()));
    I.v_cache.push_back(kva.alloc(c.k_bytes()));
  }

  // Convolution state.
  I.conv_floats_per_slot = sz(i64{hp.n_conv_channels()} * (hp.n_conv - 1));
  I.conv_buf = cuda::DeviceBuffer(I.device, I.conv_floats_per_slot * sz(hp.n_slots()) * 4);
  I.conv = I.conv_buf.as<float>();
  DOLI_CUDA_CHECK(cudaMemset(I.conv, 0, I.conv_buf.size()));

  // Scratch.
  I.scratch_bytes = carve(hp, opt_.ubatch, opt_.max_ctx, nullptr, I.b);
  I.scratch_buf = cuda::DeviceBuffer(I.device, I.scratch_bytes);
  Arena sa(I.scratch_buf.data(), I.scratch_buf.size());
  carve(hp, opt_.ubatch, opt_.max_ctx, &sa, I.b);

  bool any_host = false;
  for (const auto& L : model_.layers) any_host |= L.experts_on_host;
  if (any_host) I.expert_stage = cuda::DeviceBuffer(I.device, staging_bytes(model_.host));
  I.staging = cuda::PinnedBuffer(sz(i64{opt_.ubatch} * hp.n_embd) * sizeof(float));
  I.staging_free = cuda::Event(I.device);
  I.staging_free.record(I.stream.get());
  set_profile_layers(opt_.profile_layers);
  I.pos_dev = cuda::DeviceBuffer(I.device, sizeof(i64));
  I.pos_host = cuda::PinnedBuffer(sizeof(i64));
  I.logits_host = cuda::PinnedBuffer(sz(hp.n_vocab) * sizeof(float));
}

CudaSession::~CudaSession() = default;

std::size_t CudaSession::kv_bytes() const noexcept { return impl_->kv_buf.size(); }
std::size_t CudaSession::scratch_bytes() const noexcept { return impl_->scratch_bytes; }
const kv::Layout& CudaSession::kv_layout() const noexcept { return impl_->layout; }
const std::vector<float>& CudaSession::last_visit_ms() const noexcept { return impl_->visit_ms; }

void CudaSession::set_profile_layers(bool on) {
  opt_.profile_layers = on;
  auto& I = *impl_;
  if (on && I.visit_events.empty()) {
    for (int i = 0; i < model_.host.hp.n_slots() + 2; ++i) I.visit_events.emplace_back(I.device);
  }
}

void CudaSession::reset() {
  cuda::DeviceGuard guard(impl_->device);
  n_past_ = 0;
  DOLI_CUDA_CHECK(cudaMemsetAsync(impl_->conv, 0, impl_->conv_buf.size(), impl_->stream.get()));
  impl_->stream.synchronize();
}

std::vector<float> CudaSession::decode(std::span<const std::int32_t> tokens, bool all_logits) {
  const Model& hm = model_.host;
  const auto& hp = hm.hp;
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

  auto& I = *impl_;
  cuda::DeviceGuard guard(I.device);
  const cudaStream_t s = I.stream.get();
  Bufs& b = I.b;
  const i64 Hq = i64{hp.n_head} * hp.head_dim, Hkv = hp.n_embd_kv(), D = hp.head_dim;
  const i64 NE = hp.n_expert, KU = hp.n_expert_used, FF = hp.n_ff_exp;
  const int K = hp.n_conv;
  const i64 Hc = K - 1;

  for (std::size_t off = 0; off < tokens.size(); off += sz(opt_.ubatch)) {
    const i64 T = static_cast<i64>(std::min(tokens.size() - off, sz(opt_.ubatch)));
    const i64 p0 = n_past_;
    const bool last_chunk = off + sz(T) == tokens.size();

    // --- Embedding (host table) -----------------------------------------------
    DOLI_CUDA_CHECK(cudaEventSynchronize(I.staging_free.get()));
    float* st = I.staging.as<float>();
    for (i64 t = 0; t < T; ++t) {
      const auto id = tokens[off + sz(t)];
      cpu::dequantize_row(hm.token_embd.type, hm.token_embd.row(id), st + t * E, E);
      cpu::rms_norm(st + t * E, hm.token_embd_norm, st + t * E, E, hp.rms_eps);
    }
    *I.pos_host.as<i64>() = p0;
    // A single-token step reads its position from device memory and splits
    // attention for max_ctx keys, so its launches do not depend on the
    // position and the whole step can be replayed as one graph.
    const bool step = T == 1;
    const i64* pos_dev = step ? I.pos_dev.as<i64>() : nullptr;
    const bool prof = opt_.profile_layers;
    int visit = 0;

    auto enqueue = [&](bool capturing) {
      auto mark = [&](int v) {
        if (prof && !capturing) I.visit_events[sz(v)].record(s);
      };
      DOLI_CUDA_CHECK(cudaMemcpyAsync(I.pos_dev.data(), I.pos_host.data(), sizeof(i64),
                                      cudaMemcpyHostToDevice, s));
      float* x = b.x;
      float* attn_out = b.attn_out;
      DOLI_CUDA_CHECK(cudaMemcpyAsync(x, st, sz(T * E) * 4, cudaMemcpyHostToDevice, s));

      int pool_next = 0;
      auto normalize_into = [&](const float* src, float* dst) {
        cuda::rms_norm(src, E, nullptr, dst, E, T, E, kMixEps, s);
      };
      auto new_block = [&](const float* src) -> const float* {
        if (pool_next >= kBlockPool) throw std::logic_error("block pool exhausted");
        float* dst = b.blocks[pool_next++];
        normalize_into(src, dst);
        return dst;
      };
      auto mix = [&](const std::vector<const float*>& blocks, const float* cur, const float* query,
                     int n_q, float* out) {
        cuda::MixStates ms;
        if (blocks.size() + 1 > static_cast<std::size_t>(cuda::kMaxMixStates))
          throw std::logic_error("too many mix states");
        for (auto it = blocks.rbegin(); it != blocks.rend(); ++it) ms.p[ms.n++] = *it;
        ms.p[ms.n++] = cur;
        cuda::depth_mix(ms, T, E, query, n_q, out, s);
      };
      auto control = [&](float* cur, i64 cur_stride, const float* msg, const CudaLoop& lw, int c) {
        const auto ci = sz(c);
        cuda::rms_norm(cur, cur_stride, nullptr, b.g, 2 * E, T, E, kMixEps, s);
        cuda::rms_norm(msg, 4 * E, nullptr, b.g + E, 2 * E, T, E, kMixEps, s);
        cuda::mat_mul(lw.ctrl_down[ci], b.g, T, 2 * E, b.dctl, hp.gate_rank, s);
        cuda::mat_mul(lw.ctrl_gain[ci], b.dctl, T, hp.gate_rank, b.gain, E, s);
        cuda::mat_mul(lw.ctrl_forget[ci], b.dctl, T, hp.gate_rank, b.forget, E, s);
        cuda::control_update(cur, cur_stride, msg, 4 * E, b.gain, b.forget, T, E, s);
      };
      auto copy = [&](float* dst, const float* src, i64 n) {
        DOLI_CUDA_CHECK(cudaMemcpyAsync(dst, src, sz(n) * 4, cudaMemcpyDeviceToDevice, s));
      };

      // --- One layer evaluation ---------------------------------------------------
      auto layer = [&](int slot, int ip, std::vector<const float*>& blocks, const float* msgs,
                       const CudaLoop* lw) {
        const int il = hm.slot_layer(slot);
        const auto& L = model_.layers[sz(il)];
        float* conv_state = I.conv + sz(slot) * I.conv_floats_per_slot;
        copy(b.inpSA, x, T * E);

        // Attention inputs.
        float* in[3] = {b.in[0], b.in[1], b.in[2]};
        const bool shared_stream = L.is_swa && !msgs;
        if (L.attn_res_query) {
          normalize_into(x, b.nrm);
          mix(blocks, b.nrm, L.attn_res_query, L.attn_res_n_q, b.mixed);
          for (int j = 0; j < 3; ++j) {
            if (shared_stream && j > 0) break;
            const int q = L.is_swa ? 0 : j;
            DOLI_CUDA_CHECK(cudaMemcpy2DAsync(in[j], sz(E) * 4, b.mixed + q * E,
                                              sz(L.attn_res_n_q * E) * 4, sz(E) * 4, sz(T),
                                              cudaMemcpyDeviceToDevice, s));
          }
        } else {
          for (int j = 0; j < 3; ++j) {
            if (shared_stream && j > 0) break;
            copy(in[j], x, T * E);
          }
        }
        if (msgs) {
          for (int j = 0; j < 3; ++j) control(in[j], E, msgs + j * E, *lw, j);
        }
        if (shared_stream) {
          cuda::rms_norm(in[0], E, L.attn_norm, in[0], E, T, E, hp.rms_eps, s);
          in[1] = in[2] = in[0];
        } else {
          const float* norms[3] = {L.attn_norm, L.attn_norm, L.attn_norm};
          if (!L.is_swa) {
            norms[0] = L.q_inp_norm;
            norms[1] = L.k_inp_norm;
            norms[2] = L.v_inp_norm;
          }
          for (int j = 0; j < 3; ++j)
            cuda::rms_norm(in[j], E, norms[j], in[j], E, T, E, hp.rms_eps, s);
        }

        // Projections and convolutions.
        const i64 n_rel_all = i64{hp.n_rel} * hp.n_head;
        cuda::mat_mul(L.wq, in[0], T, E, b.Q, Hq, s);
        cuda::mat_mul(L.wk, in[1], T, E, b.K, Hkv, s);
        cuda::mat_mul(L.wv, in[2], T, E, b.V, Hkv, s);
        cuda::mat_mul(L.w_rel, in[0], T, E, b.R, n_rel_all, s);
        cuda::mat_mul(L.w_sink, in[0], T, E, b.sinks, hp.n_head, s);
        cuda::mat_mul(L.w_gate, in[0], T, E, b.gate, Hq, s);
        const i64 nd = i64{K} * hp.n_head_kv;
        if (!L.is_swa) {
          cuda::mat_mul(L.w_k_conv_proj, in[1], T, E, b.kdyn, nd, s);
          cuda::mat_mul(L.w_v_conv_proj, in[2], T, E, b.vdyn, nd, s);
        }
        cuda::short_conv(b.K, Hkv, T, L.k_conv, K, L.is_swa ? nullptr : b.kdyn, hp.n_head_kv,
                         conv_state, s);
        cuda::short_conv(b.V, Hkv, T, L.v_conv, K, L.is_swa ? nullptr : b.vdyn, hp.n_head_kv,
                         conv_state + Hkv * Hc, s);

        cuda::PrepParams pp;
        pp.q = b.Q;
        pp.k = b.K;
        pp.v = b.V;
        pp.r = b.R;
        pp.q_clip = L.q_clip;
        pp.rel_clip = L.rel_clip;
        pp.T = T;
        pp.p0 = p0;
        pp.p0_dev = pos_dev;
        pp.H = hp.n_head;
        pp.Hkv = hp.n_head_kv;
        pp.D = hp.head_dim;
        pp.n_rel = hp.n_rel;
        pp.qk_clip = hp.qk_clip;
        pp.rel_clip_t = hp.rel_clip;
        pp.rms_eps = hp.rms_eps;
        pp.global = !L.is_swa;
        pp.log_scale_alpha = hp.log_scale_alpha;
        pp.log_scale_floor = hp.log_scale_floor;
        cuda::attn_prep(pp, s);

        const auto& cs = I.layout.caches[sz(slot)];
        const auto kvt = kv_type(cs.storage);
        cuda::kv_store(b.K, b.V, T, Hkv, I.k_cache[sz(slot)], I.v_cache[sz(slot)], kvt, cs.cap, p0,
                       s, pos_dev);

        cuda::AttnParams ap;
        ap.q = b.Q;
        ap.r = b.R;
        ap.sinks = b.sinks;
        ap.k_cache = I.k_cache[sz(slot)];
        ap.v_cache = I.v_cache[sz(slot)];
        ap.kv_type = kvt;
        ap.cap = cs.cap;
        ap.swa = L.is_swa;
        ap.n_swa = hp.n_swa;
        ap.extent = L.is_swa ? hp.n_swa : hp.rel_extent;
        ap.rel_bias = L.rel_bias;
        ap.T = T;
        ap.p0 = p0;
        ap.p0_dev = pos_dev;
        ap.max_keys = opt_.max_ctx;
        ap.H = hp.n_head;
        ap.Hkv = hp.n_head_kv;
        ap.D = static_cast<int>(D);
        ap.n_rel = hp.n_rel;
        ap.out = b.att;
        ap.partial = b.partial;
        ap.partial_floats = b.partial_floats;
        cuda::attention(ap, s);

        cuda::sigmoid_gate(b.att, b.gate, T * Hq, s);
        cuda::mat_mul(L.wo, b.att, T, Hq, attn_out, E, s);
        cuda::short_conv(attn_out, E, T, L.attn_post_conv, K, nullptr, 0, conv_state + 2 * Hkv * Hc,
                         s);

        // Residual, or start a new block.
        if (ip % hp.res_block == 0) {
          blocks.push_back(new_block(b.inpSA));
          std::swap(x, attn_out);
        } else {
          cuda::add(b.inpSA, attn_out, x, T * E, s);
        }
        copy(b.ffn_inp, x, T * E);

        // MoE.
        normalize_into(x, b.nrm);
        mix(blocks, b.nrm, L.ffn_res_query, 1, b.h);
        if (msgs) control(b.h, E, msgs + 3 * E, *lw, 3);
        cuda::rms_norm(b.h, E, L.ffn_norm, b.h, E, T, E, hp.rms_eps, s);
        cuda::mat_mul(L.router, b.h, T, E, b.router, NE, s);
        cuda::router_topk(b.router, L.expert_bias, T, static_cast<int>(NE), static_cast<int>(KU),
                          hp.expert_weights_scale, b.sel, b.wsel, s);
        cuda::moe_sort(b.sel, T, static_cast<int>(KU), static_cast<int>(NE), b.sort, s);
        auto rows = cuda::moe_rows(b.sort, T, static_cast<int>(KU), static_cast<int>(NE));
        cuda::Weight gate_up = L.gate_up_exps, down = L.down_exps;
        if (L.experts_on_host && T >= opt_.stage_min_tokens) {
          Arena stage(I.expert_stage.data(), I.expert_stage.size());
          for (cuda::Weight* w : {&gate_up, &down}) {
            const std::size_t bytes = w->expert_stride * sz(NE);
            void* dst = stage.alloc(bytes);
            DOLI_CUDA_CHECK(cudaMemcpyAsync(dst, w->data, bytes, cudaMemcpyHostToDevice, s));
            w->data = dst;
          }
        }
        cuda::mat_mul_experts(gate_up, b.h, E, rows, b.gu, 2 * FF, s);
        cuda::situ(b.gu, T * KU, FF, b.sort.sorted_expert, L.gate_up_scale, hp.situ_beta,
                   hp.situ_linear_beta, b.act, s);
        rows.x_rows = nullptr;
        cuda::mat_mul_experts(down, b.act, FF, rows, b.ysorted, E, s);
        cuda::moe_combine(b.ysorted, b.sort.pos_of_pair, b.sel, b.wsel, L.down_scale, T,
                          static_cast<int>(KU), E, b.moe, s);
        cuda::short_conv(b.moe, E, T, L.ffn_post_conv, K, nullptr, 0,
                         conv_state + 2 * Hkv * Hc + E * Hc, s);
        cuda::add(b.ffn_inp, b.moe, x, T * E, s);
      };

      // --- Schedule -------------------------------------------------------------
      std::vector<const float*> blocks;
      visit = 0;
      auto run = [&](int slot, int ip, const float* msgs, const CudaLoop* lw) {
        mark(visit);
        layer(slot, ip, blocks, msgs, lw);
        ++visit;
      };
      for (int il = 0; il < hp.loop_start; ++il) run(il, il, nullptr, nullptr);
      copy(b.prelude, x, T * E);
      const std::vector<const float*> prelude_blocks = blocks;
      for (int pass = 0; pass < hp.loop_passes; ++pass) {
        std::vector<const float*> bank;
        const float* bank_out = nullptr;
        if (pass > 0) {
          bank.assign(blocks.begin() + static_cast<std::ptrdiff_t>(prelude_blocks.size()) + 1,
                      blocks.end());
          bank_out = new_block(x);
          copy(x, b.prelude, T * E);
          blocks.resize(prelude_blocks.size());  // drops this pass's blocks
          for (std::size_t i = 0; i < blocks.size(); ++i) blocks[i] = prelude_blocks[i];
        }
        for (int ip = hp.loop_start; ip < hp.loop_end; ++ip) {
          if (pass == 0) {
            run(ip, ip, nullptr, nullptr);
            continue;
          }
          const int slot = hp.n_layer + (pass - 1) * hp.loop_len() + (ip - hp.loop_start);
          const auto& lw = model_.loop[sz(ip - hp.loop_start)];
          mix(bank, bank_out, lw.msg_query, 4, b.messages);
          run(slot, ip, b.messages, &lw);
        }
      }
      for (int il = hp.loop_end; il < hp.n_layer; ++il) run(il, il, nullptr, nullptr);
      mark(visit);

      // --- Output ---------------------------------------------------------------
      if (step) {  // always computed, so the captured step is the same every time
        normalize_into(x, b.nrm);
        mix(blocks, b.nrm, model_.output_res_query, 1, b.h);
        cuda::rms_norm(b.h, E, model_.output_norm, b.h, E, T, E, hp.rms_eps, s);
        cuda::mat_mul(model_.output, b.h, 1, E, b.logits, hp.n_vocab, s);
        if (hp.logit_softcap > 0.0f) cuda::softcap(b.logits, hp.n_vocab, hp.logit_softcap, s);
        DOLI_CUDA_CHECK(cudaMemcpyAsync(I.logits_host.data(), b.logits, sz(hp.n_vocab) * 4,
                                        cudaMemcpyDeviceToHost, s));
      } else if (last_chunk || all_logits) {
        normalize_into(x, b.nrm);
        mix(blocks, b.nrm, model_.output_res_query, 1, b.h);
        cuda::rms_norm(b.h, E, model_.output_norm, b.h, E, T, E, hp.rms_eps, s);
        const i64 first = all_logits ? 0 : T - 1;
        const i64 V = hp.n_vocab;
        const std::size_t base = logits.size();
        logits.resize(base + sz((T - first) * V));
        for (i64 r = first; r < T; r += kLogitRows) {
          const i64 n = std::min(kLogitRows, T - r);
          cuda::mat_mul(model_.output, b.h + r * E, n, E, b.logits, V, s);
          if (hp.logit_softcap > 0.0f) cuda::softcap(b.logits, n * V, hp.logit_softcap, s);
          DOLI_CUDA_CHECK(cudaMemcpyAsync(logits.data() + base + sz((r - first) * V), b.logits,
                                          sz(n * V) * 4, cudaMemcpyDeviceToHost, s));
        }
      }
      mark(visit + 1);
    };  // enqueue

    if (step && opt_.cuda_graphs && !prof) {
      if (!I.graph_exec) {
        DOLI_CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        try {
          enqueue(true);
        } catch (...) {
          cudaGraph_t broken = nullptr;
          (void)cudaStreamEndCapture(s, &broken);
          if (broken) (void)cudaGraphDestroy(broken);
          throw;
        }
        DOLI_CUDA_CHECK(cudaStreamEndCapture(s, &I.graph));
        DOLI_CUDA_CHECK(cudaGraphInstantiate(&I.graph_exec, I.graph, 0));
      }
      DOLI_CUDA_CHECK(cudaGraphLaunch(I.graph_exec, s));
    } else {
      enqueue(false);
    }
    I.staging_free.record(s);
    n_past_ += T;
    if (step && (last_chunk || all_logits)) {
      I.stream.synchronize();
      const float* row = I.logits_host.as<float>();
      logits.insert(logits.end(), row, row + hp.n_vocab);
    }
    if (prof) {
      I.stream.synchronize();
      I.visit_ms.assign(sz(visit + 1), 0.0f);
      for (int v = 0; v <= visit; ++v) {
        I.visit_ms[sz(v)] =
            cuda::Event::elapsed_ms(I.visit_events[sz(v)], I.visit_events[sz(v + 1)]);
      }
    }
  }
  I.stream.synchronize();
  return logits;
}

}  // namespace doli::inkling
