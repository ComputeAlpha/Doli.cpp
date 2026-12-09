#include "mtp/cuda_drafter.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

#include "backend/cpu/ops.h"
#include "backend/cpu/quant.h"
#include "backend/cuda/buffer.h"
#include "backend/cuda/cuda_check.h"
#include "backend/cuda/kernels.h"

namespace doli::mtp {

namespace {

using i64 = std::int64_t;
using cuda::Arena;
inline std::size_t sz(i64 v) { return static_cast<std::size_t>(v); }

constexpr int kRnnRing = 16;  // context-state rows kept (positions modulo)

// Two passes: count, then copy into one device buffer.
struct Uploader {
  bool commit = false;
  std::size_t size = 0;
  Arena arena;

  const void* place(const void* src, std::size_t bytes) {
    if (!src) return nullptr;
    if (!commit) {
      size += Arena::round_up(bytes);
      return nullptr;
    }
    void* dst = arena.alloc(bytes);
    DOLI_CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
    return dst;
  }
  cuda::Weight weight(const cpu::Weight& w) {
    cuda::Weight d;
    d.type = w.type;
    d.n_in = w.n_in;
    d.n_out = w.n_out;
    d.row_stride = w.row_stride;
    d.expert_stride = sz(w.n_out) * w.row_stride;
    d.data = place(w.data, d.expert_stride);
    if (!cuda::supports(w.type)) throw std::runtime_error("drafter: unsupported weight type");
    return d;
  }
  const float* f32(const float* p, i64 n) {
    return static_cast<const float*>(place(p, sz(n) * sizeof(float)));
  }
};

struct DLayer {
  const float *attn_norm, *q_norm, *k_norm, *ffn_norm, *ctx_mix, *ctx_norm, *k_ctx_norm;
  cuda::Weight wq, wk, wv, wo, gate, up, down, wk_ctx, wv_ctx;
};

struct DWeights {
  std::vector<DLayer> layers;
  const float *mask_embd, *output_norm, *w2_b, *joint_b, *markov_ctx_mix, *markov_ctx_norm;
  cuda::Weight w1, w2, joint;
};

void bind(Uploader& u, const DraftModel& m, DWeights& w) {
  const auto& hp = m.hp;
  const i64 E = hp.n_embd, D = hp.head_dim, NF = hp.n_features(), R = hp.rank;
  w.layers.clear();
  for (const auto& L : m.layers) {
    DLayer d{};
    d.attn_norm = u.f32(L.attn_norm, E);
    d.q_norm = u.f32(L.q_norm, D);
    d.k_norm = u.f32(L.k_norm, D);
    d.ffn_norm = u.f32(L.ffn_norm, E);
    d.ctx_mix = u.f32(L.ctx_mix, NF);
    d.ctx_norm = u.f32(L.ctx_norm, E);
    d.k_ctx_norm = u.f32(L.k_ctx_norm, D);
    d.wq = u.weight(L.wq);
    d.wk = u.weight(L.wk);
    d.wv = u.weight(L.wv);
    d.wo = u.weight(L.wo);
    d.gate = u.weight(L.gate);
    d.up = u.weight(L.up);
    d.down = u.weight(L.down);
    d.wk_ctx = u.weight(L.wk_ctx);
    d.wv_ctx = u.weight(L.wv_ctx);
    w.layers.push_back(d);
  }
  w.mask_embd = u.f32(m.mask_embd, (hp.block_size - 1) * E);
  w.output_norm = u.f32(m.output_norm, E);
  w.w2_b = m.markov_w2_b ? u.f32(m.markov_w2_b, m.markov_w2.n_out) : nullptr;
  w.joint_b = u.f32(m.joint_proj_b, 3 * R);
  w.markov_ctx_mix = u.f32(m.markov_ctx_mix, NF);
  w.markov_ctx_norm = u.f32(m.markov_ctx_norm, E);
  w.w1 = u.weight(m.markov_w1);
  w.w2 = u.weight(m.markov_w2);
  w.joint = u.weight(m.joint_proj);
}

struct Scratch {
  float *x, *h, *q, *k, *v, *att, *o, *g, *u, *logits, *joint, *j, *markov, *bias, *c, *ck, *cv,
      *rnn, *partial;
  int *prev, *tokens;
  std::size_t partial_floats;
};

i64 cache_cap(const DraftHParams& hp, bool swa, i64 max_ctx) {
  // A window plus two blocks: the block being drafted may sit past positions
  // still needed by the window.
  return swa ? std::min<i64>(hp.n_swa + 2 * hp.block_size, max_ctx + hp.block_size)
             : max_ctx + hp.block_size;
}

std::size_t carve(const DraftModel& m, const inkling::HParams& th, const CudaDrafter::Options& o,
                  Arena* a, Scratch& s) {
  std::size_t total = 0;
  auto f = [&](i64 n) -> float* {
    total += Arena::round_up(sz(n) * 4);
    return a ? static_cast<float*>(a->alloc(sz(n) * 4)) : nullptr;
  };
  auto ints = [&](i64 n) -> int* {
    total += Arena::round_up(sz(n) * 4);
    return a ? static_cast<int*>(a->alloc(sz(n) * 4)) : nullptr;
  };
  const auto& hp = m.hp;
  const i64 B = hp.block_size, E = hp.n_embd, Hq = i64{hp.n_head} * hp.head_dim,
            Hkv = hp.n_embd_kv(), V = th.n_vocab, R = hp.rank, U = o.ubatch;
  s.x = f(B * E);
  s.h = f(B * E);
  s.q = f(B * Hq);
  s.k = f(B * Hkv);
  s.v = f(B * Hkv);
  s.att = f(B * Hq);
  s.o = f(B * E);
  s.g = f(B * hp.n_ff);
  s.u = f(B * hp.n_ff);
  s.logits = f((B - 1) * V);
  s.joint = f(2 * E + 2 * R);
  s.j = f(3 * R);
  s.markov = f(R);
  s.bias = f(V);
  s.c = f(U * E);
  s.ck = f(U * Hkv);
  s.cv = f(U * Hkv);
  s.rnn = f(kRnnRing * E);
  std::size_t pf = 0;
  for (i64 T = 1; T <= B; ++T)
    pf = std::max(pf, cuda::attention_scratch_floats(T, hp.n_head, hp.head_dim,
                                                     cache_cap(hp, false, o.max_ctx)));
  s.partial_floats = pf;
  s.partial = f(static_cast<i64>(pf));
  s.prev = ints(1);
  s.tokens = ints(B);
  return total;
}

}  // namespace

struct CudaDrafter::Impl {
  const DraftModel& dm;
  const inkling::CudaModel& head;
  Options opt;
  int device;
  cuda::DeviceBuffer weights_buf, kv_buf, table_buf, scratch_buf;
  DWeights w;
  Scratch s{};
  std::vector<cuda::KvBlocks> caches;
  cuda::PinnedBuffer anchor_host;  // [E] normed anchor embedding, then [1] prev id
  cuda::PinnedBuffer tokens_host;
  std::vector<bool> have_rnn;  // by ring slot: holds position (have_pos)
  std::vector<i64> rnn_pos;
  i64 last_n_draft = 0;

  Impl(const DraftModel& d, const inkling::CudaModel& hm, Options o)
      : dm(d), head(hm), opt(o), device(hm.device) {}
};

std::size_t CudaDrafter::device_bytes(const DraftModel& draft, const inkling::HParams& target,
                                      const Options& options) {
  Uploader u;
  DWeights w;
  bind(u, draft, w);
  Scratch s{};
  std::size_t kv = 0;
  for (const auto& L : draft.layers) {
    kv += 2 * Arena::round_up(sz(cache_cap(draft.hp, L.is_swa, options.max_ctx)) *
                              kv::row_bytes(options.kv, draft.hp.n_embd_kv()));
  }
  return u.size + kv + carve(draft, target, options, nullptr, s);
}

CudaDrafter::CudaDrafter(const DraftModel& draft, const inkling::CudaModel& head, Options options)
    : impl_(std::make_unique<Impl>(draft, head, options)) {
  auto& I = *impl_;
  const auto& hp = draft.hp;
  if (!head.has_head()) throw std::invalid_argument("drafter: device lacks the LM head");
  if (options.ubatch <= 0 || options.max_ctx <= 0) throw std::invalid_argument("drafter options");
  cuda::DeviceGuard guard(I.device);

  Uploader u;
  bind(u, draft, I.w);
  I.weights_buf = cuda::DeviceBuffer(I.device, u.size);
  u.commit = true;
  u.arena = Arena(I.weights_buf.data(), I.weights_buf.size());
  bind(u, draft, I.w);

  // KV caches: one block per cache.
  const std::size_t rb = kv::row_bytes(options.kv, hp.n_embd_kv());
  std::size_t kv_total = 0;
  for (const auto& L : draft.layers)
    kv_total += 2 * Arena::round_up(sz(cache_cap(hp, L.is_swa, options.max_ctx)) * rb);
  I.kv_buf = cuda::DeviceBuffer(I.device, kv_total);
  I.table_buf = cuda::DeviceBuffer(I.device, 2 * draft.layers.size() * sizeof(void*));
  Arena ka(I.kv_buf.data(), I.kv_buf.size());
  std::vector<void*> tables;
  for (const auto& L : draft.layers) {
    const i64 cap = cache_cap(hp, L.is_swa, options.max_ctx);
    tables.push_back(ka.alloc(sz(cap) * rb));
    tables.push_back(ka.alloc(sz(cap) * rb));
  }
  DOLI_CUDA_CHECK(cudaMemcpy(I.table_buf.data(), tables.data(), tables.size() * sizeof(void*),
                             cudaMemcpyHostToDevice));
  for (std::size_t l = 0; l < draft.layers.size(); ++l) {
    cuda::KvBlocks kb;
    kb.k = I.table_buf.as<void*>() + 2 * l;
    kb.v = I.table_buf.as<void*>() + 2 * l + 1;
    kb.cap = cache_cap(hp, draft.layers[l].is_swa, options.max_ctx);
    kb.block_rows = static_cast<int>(kb.cap);
    kb.type = options.kv == kv::Storage::F16 ? cuda::KvType::F16 : cuda::KvType::Q8_0;
    I.caches.push_back(kb);
  }

  Scratch tmp{};
  const std::size_t sb = carve(draft, head.host.hp, options, nullptr, tmp);
  I.scratch_buf = cuda::DeviceBuffer(I.device, sb);
  Arena sa(I.scratch_buf.data(), I.scratch_buf.size());
  carve(draft, head.host.hp, options, &sa, I.s);

  I.anchor_host = cuda::PinnedBuffer(sz(hp.n_embd + 1) * sizeof(float));
  I.tokens_host = cuda::PinnedBuffer(sz(hp.block_size) * sizeof(int));
  I.rnn_pos.assign(kRnnRing, -1);
}

CudaDrafter::~CudaDrafter() = default;

int CudaDrafter::device() const noexcept { return impl_->device; }

void CudaDrafter::reset() { std::fill(impl_->rnn_pos.begin(), impl_->rnn_pos.end(), -1); }

void CudaDrafter::inject(std::int64_t p0, std::int64_t n, const float* features, cudaStream_t st) {
  auto& I = *impl_;
  const auto& hp = I.dm.hp;
  if (n <= 0) return;
  if (p0 < 0 || p0 + n > I.opt.max_ctx) throw std::out_of_range("inject: position");
  const i64 E = hp.n_embd, Hkv = hp.n_embd_kv();
  const int NF = hp.n_features();
  // The target's prefill chunk can exceed the drafter's scratch (ubatch):
  // inject in pieces, in order (features are [n][NF][E]).
  if (n > I.opt.ubatch) {
    for (i64 o = 0; o < n; o += I.opt.ubatch) {
      inject(p0 + o, std::min<i64>(I.opt.ubatch, n - o), features + o * NF * E, st);
    }
    return;
  }
  cuda::DeviceGuard guard(I.device);
  for (std::size_t l = 0; l < I.w.layers.size(); ++l) {
    const auto& L = I.w.layers[l];
    cuda::feature_mix(features, n, NF, E, L.ctx_mix, L.ctx_norm, hp.rms_eps, I.s.c, st);
    cuda::mat_mul(L.wk_ctx, I.s.c, n, E, I.s.ck, Hkv, st);
    cuda::mat_mul(L.wv_ctx, I.s.c, n, E, I.s.cv, Hkv, st);
    cuda::head_norm_rope(I.s.ck, n, hp.n_head_kv, hp.head_dim, L.k_ctx_norm, hp.rms_eps, p0,
                         hp.rope_base, st);
    cuda::kv_store(I.s.ck, I.s.cv, n, Hkv, I.caches[l], p0, st);
  }
  // Context state of the last rows.
  cuda::feature_mix(features, n, NF, E, I.w.markov_ctx_mix, I.w.markov_ctx_norm, hp.rms_eps, I.s.c,
                    st);
  for (i64 t = std::max<i64>(0, n - kRnnRing); t < n; ++t) {
    const i64 pos = p0 + t;
    const auto slot = sz(pos % kRnnRing);
    DOLI_CUDA_CHECK(cudaMemcpyAsync(I.s.rnn + slot * sz(E), I.s.c + t * E, sz(E) * 4,
                                    cudaMemcpyDeviceToDevice, st));
    I.rnn_pos[slot] = pos;
  }
}

std::vector<std::int32_t> CudaDrafter::draft(std::int32_t anchor, std::int64_t pos0, int n_draft,
                                             cudaStream_t st) {
  auto& I = *impl_;
  const auto& hp = I.dm.hp;
  const auto& th = I.head.host.hp;
  if (n_draft < 1 || n_draft > hp.max_draft()) throw std::invalid_argument("draft: n_draft");
  const i64 B = n_draft + 1;
  if (pos0 < 1 || pos0 + B > I.opt.max_ctx + hp.block_size)
    throw std::out_of_range("draft: position");
  if (I.rnn_pos[sz((pos0 - 1) % kRnnRing)] != pos0 - 1)
    throw std::logic_error("draft: context state of the previous position is missing");
  if (anchor < 0 || anchor >= th.n_vocab) throw std::out_of_range("draft: anchor id");
  cuda::DeviceGuard guard(I.device);
  const i64 E = hp.n_embd, D = hp.head_dim, Hq = i64{hp.n_head} * D, Hkv = hp.n_embd_kv(),
            V = th.n_vocab, R = hp.rank;
  auto& s = I.s;

  // Anchor embedding (host table) and its norm; the previous-token id.
  // The pinned buffer is reused: wait for the last draft's copies.
  DOLI_CUDA_CHECK(cudaStreamSynchronize(st));
  float* a = I.anchor_host.as<float>();
  const auto& te = I.head.host.token_embd;
  cpu::dequantize_row(te.type, te.row(anchor), a, E);
  cpu::rms_norm(a, I.dm.token_embd_norm, a, E, hp.rms_eps);
  std::memcpy(a + E, &anchor, sizeof(int));
  DOLI_CUDA_CHECK(cudaMemcpyAsync(s.x, a, sz(E) * 4, cudaMemcpyHostToDevice, st));
  DOLI_CUDA_CHECK(cudaMemcpyAsync(s.prev, a + E, sizeof(int), cudaMemcpyHostToDevice, st));
  DOLI_CUDA_CHECK(
      cudaMemcpyAsync(s.x + E, I.w.mask_embd, sz((B - 1) * E) * 4, cudaMemcpyDeviceToDevice, st));

  for (std::size_t l = 0; l < I.w.layers.size(); ++l) {
    const auto& L = I.w.layers[l];
    cuda::rms_norm(s.x, E, L.attn_norm, s.h, E, B, E, hp.rms_eps, st);
    cuda::mat_mul(L.wq, s.h, B, E, s.q, Hq, st);
    cuda::mat_mul(L.wk, s.h, B, E, s.k, Hkv, st);
    cuda::mat_mul(L.wv, s.h, B, E, s.v, Hkv, st);
    cuda::head_norm_rope(s.q, B, hp.n_head, static_cast<int>(D), L.q_norm, hp.rms_eps, pos0,
                         hp.rope_base, st);
    cuda::head_norm_rope(s.k, B, hp.n_head_kv, static_cast<int>(D), L.k_norm, hp.rms_eps, pos0,
                         hp.rope_base, st);
    cuda::kv_store(s.k, s.v, B, Hkv, I.caches[l], pos0, st);

    cuda::AttnParams ap;
    ap.q = s.q;
    ap.kv = I.caches[l];
    ap.swa = I.dm.layers[l].is_swa;
    ap.n_swa = hp.n_swa;
    ap.extent = 0;
    ap.T = B;
    ap.p0 = pos0;
    ap.H = hp.n_head;
    ap.Hkv = hp.n_head_kv;
    ap.D = static_cast<int>(D);
    ap.out = s.att;
    ap.partial = s.partial;
    ap.partial_floats = s.partial_floats;
    ap.block = true;
    ap.zero_sink = false;
    cuda::attention(ap, st);

    cuda::mat_mul(L.wo, s.att, B, Hq, s.o, E, st);
    cuda::add(s.x, s.o, s.x, B * E, st);
    cuda::rms_norm(s.x, E, L.ffn_norm, s.h, E, B, E, hp.rms_eps, st);
    cuda::mat_mul(L.gate, s.h, B, E, s.g, hp.n_ff, st);
    cuda::mat_mul(L.up, s.h, B, E, s.u, hp.n_ff, st);
    cuda::silu_mul(s.g, s.u, B * hp.n_ff, st);
    cuda::mat_mul(L.down, s.g, B, hp.n_ff, s.o, E, st);
    cuda::add(s.x, s.o, s.x, B * E, st);
  }
  // Draft rows 1..B-1: final norm and the target's LM head.
  cuda::rms_norm(s.x + E, E, I.w.output_norm, s.h + E, E, B - 1, E, hp.rms_eps, st);
  cuda::mat_mul(I.head.output, s.h + E, B - 1, E, s.logits, V, st);

  // Markov head: joint = [state, w1[prev], hidden_i, f_rnn(pos0-1)].
  DOLI_CUDA_CHECK(cudaMemsetAsync(s.joint, 0, sz(R) * 4, st));
  DOLI_CUDA_CHECK(cudaMemcpyAsync(s.joint + 2 * R + E, s.rnn + sz((pos0 - 1) % kRnnRing) * sz(E),
                                  sz(E) * 4, cudaMemcpyDeviceToDevice, st));
  for (i64 i = 1; i < B; ++i) {
    cuda::gather_row(I.w.w1, s.prev, s.joint + R, st);
    DOLI_CUDA_CHECK(
        cudaMemcpyAsync(s.joint + 2 * R, s.h + i * E, sz(E) * 4, cudaMemcpyDeviceToDevice, st));
    cuda::mat_mul(I.w.joint, s.joint, 1, 2 * E + 2 * R, s.j, 3 * R, st);
    cuda::markov_update(s.j, I.w.joint_b, s.joint, s.markov, static_cast<int>(R), st);
    cuda::mat_mul(I.w.w2, s.markov, 1, R, s.bias, V, st);
    float* row = s.logits + (i - 1) * V;
    cuda::markov_logits(row, s.bias, I.w.w2_b, V, hp.logit_softcap, s.prev, st);
    DOLI_CUDA_CHECK(cudaMemcpyAsync(row, s.bias, sz(V) * 4, cudaMemcpyDeviceToDevice, st));
    DOLI_CUDA_CHECK(
        cudaMemcpyAsync(s.tokens + (i - 1), s.prev, sizeof(int), cudaMemcpyDeviceToDevice, st));
  }
  DOLI_CUDA_CHECK(cudaMemcpyAsync(I.tokens_host.data(), s.tokens, sz(n_draft) * sizeof(int),
                                  cudaMemcpyDeviceToHost, st));
  DOLI_CUDA_CHECK(cudaStreamSynchronize(st));
  I.last_n_draft = n_draft;
  const int* t = I.tokens_host.as<int>();
  return std::vector<std::int32_t>(t, t + n_draft);
}

std::vector<float> CudaDrafter::last_logits(cudaStream_t st) const {
  const auto& I = *impl_;
  cuda::DeviceGuard guard(I.device);
  const i64 V = I.head.host.hp.n_vocab;
  std::vector<float> out(sz(I.last_n_draft * V));
  DOLI_CUDA_CHECK(
      cudaMemcpyAsync(out.data(), I.s.logits, out.size() * 4, cudaMemcpyDeviceToHost, st));
  DOLI_CUDA_CHECK(cudaStreamSynchronize(st));
  return out;
}

}  // namespace doli::mtp
