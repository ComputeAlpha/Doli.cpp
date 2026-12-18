#include "graph/qwen4/cuda_session.h"

#include <algorithm>
#include <atomic>
#include <exception>
#include <thread>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <set>
#include <stdexcept>
#if defined(__x86_64__)
#include <immintrin.h>
#endif
#include <string>

#include "backend/cpu/quant.h"
#include "backend/cpu/thread_pool.h"
#include "backend/cuda/cuda_check.h"

namespace doli::qwen4 {

namespace {

using i64 = std::int64_t;
using cuda::Arena;

std::size_t sz(i64 n) { return static_cast<std::size_t>(n); }

constexpr int kKvBlockShift = 8;  // K/V rows per block: 256 positions (64 indexer blocks)
constexpr i64 kKvBlockRows = i64{1} << kKvBlockShift;
constexpr i64 kHeadRows = 32;                  // LM-head rows per pass when every position wants logits
constexpr i64 kMaxScoreFloats = i64{8} << 20;  // indexer score scratch (32 MiB)
// Decode and verification groups up to this size use the indexer's
// histogram selection (FP8 keys).
constexpr i64 kIdxHistQueries = 8;
// Staged host selections (`1m` prefill): distinct host rows gathered into
// VRAM per layer and chunk; those beyond the stage are read in place. At
// 1.04M about half the distinct host rows fit; a stage four times larger
// (39 MiB, 16-24 fewer resident experts) measured within noise (Q4).
constexpr i64 kStageRows = 16384;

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

  cuda::Weight shape(const cpu::Weight& w) const {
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
    return d;
  }

  cuda::Weight weight(const cpu::Weight& w) {
    cuda::Weight d = shape(w);
    if (w.data) d.data = place(w.data, d.expert_stride, false);
    return d;
  }

  // A stacked expert tensor, expert by expert: resident ones to the device,
  // the others to pinned host memory (host_p[e]); a device pointer table
  // addresses them (cold experts null for T3, mapped for T2).
  cuda::Weight experts(const cpu::Weight& w, int n_expert, const std::vector<std::uint8_t>& resident,
                       ColdPath cold, std::vector<const std::byte*>& host_p) {
    cuda::Weight d = shape(w);
    std::vector<const void*> table(sz(n_expert), nullptr);
    host_p.assign(sz(n_expert), nullptr);
    for (int e = 0; e < n_expert; ++e) {
      const std::byte* src = w.data + sz(e) * d.expert_stride;
      if (resident[sz(e)]) {
        table[sz(e)] = place(src, d.expert_stride, false);
      } else {
        const void* h = place(src, d.expert_stride, true);
        host_p[sz(e)] = static_cast<const std::byte*>(h);
        table[sz(e)] = cold == ColdPath::kT2 ? h : nullptr;
      }
    }
    d.expert_ptr =
        static_cast<const void* const*>(place(table.data(), table.size() * sizeof(void*), false));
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

void bind_weights(const Model& m, int l0, int l1, bool head,
                  const std::vector<std::vector<std::uint8_t>>& resident, ColdPath cold, Uploader& u,
                  Bound& out) {
  const auto& hp = m.hp;
  const i64 E = hp.n_embd, HW = hp.hc_width();
  const int NE = hp.n_expert;
  if (head) {
    out.out_hc_norm = u.f32(m.out_hc_norm, HW);
    out.out_hc_down = u.weight(m.out_hc_down);
    out.out_hc_up = u.weight(m.out_hc_up);
    out.output = u.weight(m.output);
  }
  out.layers.assign(m.layers.size(), {});
  const std::vector<std::uint8_t> all(sz(NE), 1);
  for (int il = l0; il < l1; ++il) {
    const LayerWeights& L = m.layers[sz(il)];
    CudaLayer& C = out.layers[sz(il)];
    C.recurrent = L.recurrent;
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
    if (il == hp.ple_layer) {
      C.ple_key = u.weight(L.ple_key);
      C.ple_value = u.weight(L.ple_value);
      C.ple_norm_key = u.f32(L.ple_norm_key, HW);
      C.ple_norm_query = u.f32(L.ple_norm_query, HW);
      C.ple_norm_conv = u.f32(L.ple_norm_conv, HW);
      C.ple_conv1d = u.f32(L.ple_conv1d, HW * hp.ple_conv_kernel);
    }
    C.gate_inp = u.weight(L.gate_inp);
    const auto& res = resident.empty() ? all : resident[sz(il)];
    C.gate_exps = u.experts(L.gate_exps, NE, res, cold, C.host.gate_p);
    C.up_exps = u.experts(L.up_exps, NE, res, cold, C.host.up_p);
    C.down_exps = u.experts(L.down_exps, NE, res, cold, C.host.down_p);
    if (cold == ColdPath::kT3) {
      // Mapped addresses of the cold experts, for prefill's T2 share.
      std::vector<const void*> ct(sz(3 * NE), nullptr);
      for (int e = 0; e < NE; ++e) {
        ct[sz(e)] = C.host.gate_p[sz(e)];
        ct[sz(NE + e)] = C.host.up_p[sz(e)];
        ct[sz(2 * NE + e)] = C.host.down_p[sz(e)];
      }
      C.cold_ptr = static_cast<const void* const*>(u.place(ct.data(), ct.size() * sizeof(void*), false));
    }
    C.host.gate = L.gate_exps;
    C.host.up = L.up_exps;
    C.host.down = L.down_exps;
    C.cold_experts = NE - static_cast<int>(std::count(res.begin(), res.end(), std::uint8_t{1}));
    C.gate_inp_shexp = u.row(L.gate_inp_shexp, E);
    C.gate_shexp = u.weight(L.gate_shexp);
    C.up_shexp = u.weight(L.up_shexp);
    C.down_shexp = u.weight(L.down_shexp);
  }
}

}  // namespace

ModeSpec ModeSpec::named(const std::string& name) {
  ModeSpec m;
  m.name = name;
  if (name == "64k") {
    m.max_ctx = 65536;
  } else if (name == "256k") {
    m.max_ctx = 262144;
    m.kv = cuda::KvFormat::Q8;  // decision 2026-12-18 (Q3 A/B): the noise floor at 2-3% decode
    m.idx = cuda::IdxFormat::FP8;
  } else if (name == "1m") {
    m.max_ctx = 1048576;
    m.kv = cuda::KvFormat::NVFP4;  // decision 2026-12-18: smaller host rows and Titan V reads
    m.idx = cuda::IdxFormat::FP8;
    m.vram_rows = 262144;  // the 256k mode's row budget (6.4)
  } else {
    throw std::invalid_argument("unknown qwen4 context mode " + name + " (64k, 256k, 1m)");
  }
  return m;
}

std::size_t CudaModel::expert_bytes(const Model& m) {
  const auto& L = m.layers[0];
  auto one = [](const cpu::Weight& w) { return Arena::round_up(sz(w.n_out) * w.row_stride); };
  return one(L.gate_exps) + one(L.up_exps) + one(L.down_exps);
}

std::size_t CudaModel::fixed_bytes(const Model& m, int l0, int l1, bool head) {
  Uploader u;
  Bound b;
  std::vector<std::vector<std::uint8_t>> none(m.layers.size(),
                                              std::vector<std::uint8_t>(sz(m.hp.n_expert), 0));
  bind_weights(m, l0, l1, head, none, ColdPath::kT3, u, b);
  return u.dev_size;
}

CudaModel::CudaModel(const Model& h, Options o)
    : host(h), device(o.device), l0(o.l0), l1(o.l1 < 0 ? h.hp.n_layer : o.l1), head(o.head),
      cold(o.cold), split_activations(o.split_activations) {
  if (l0 < 0 || l1 > host.hp.n_layer || l0 >= l1) throw std::invalid_argument("CudaModel: bad layer range");
  cuda::DeviceGuard guard(device);
  Uploader u;
  u.split_x = split_activations;
  Bound b;
  bind_weights(host, l0, l1, head, o.resident, cold, u, b);
  device_bytes = u.dev_size;
  host_bytes = u.host_size;
  dev_ = cuda::DeviceBuffer(device, std::max<std::size_t>(device_bytes, 256));
  if (host_bytes) pinned_ = cuda::PinnedBuffer(host_bytes);
  u.dev = Arena(dev_.data(), dev_.size());
  u.host = Arena(pinned_.data(), pinned_.size());
  u.commit = true;
  bind_weights(host, l0, l1, head, o.resident, cold, u, b);
  layers = std::move(b.layers);
  for (const auto& L : layers) cold_experts += L.cold_experts;
  out_hc_norm = b.out_hc_norm;
  out_hc_down = b.out_hc_down;
  out_hc_up = b.out_hc_up;
  output = b.output;
}

CudaModel::~CudaModel() = default;

// ---------------------------------------------------------------------------
// Session state
// ---------------------------------------------------------------------------

namespace {

// Where each K/V row block of one QSA layer lives (6.4): blocks are
// allocated in VRAM as positions are written; when VRAM is full, the least
// recently selected block (not one being written) moves to host memory.
// Host-side bookkeeping; the device sees the block table.
struct KvBlocks {
  i64 n_blocks = 0, vram_slots = 0, host_slots = 0;
  std::size_t block_bytes = 0;
  std::byte* vram = nullptr;  // vram_slots blocks
  std::byte* host = nullptr;  // host_slots blocks (pinned, mapped)
  void** d_table = nullptr;   // device [n_blocks]
  int* d_counts = nullptr;    // device [n_blocks] selections since the last refresh
  std::vector<void*> table;   // host mirror
  std::vector<int> loc;       // per block: -1 none, slot (VRAM) or vram_slots + slot (host)
  std::vector<std::uint64_t> last_sel;
  // Decayed selection count (score = score * kScoreDecay + this pass's
  // selections): roll-out takes the lowest VRAM score, promotion the highest
  // host scores.
  std::vector<float> score;
  std::vector<int> free_vram, free_host;
  std::vector<int> counts;
  i64 allocated = 0;  // blocks [0, allocated) have a slot
  bool dirty = false;

  void reset() {
    table.assign(sz(n_blocks), nullptr);
    loc.assign(sz(n_blocks), -1);
    last_sel.assign(sz(n_blocks), 0);
    score.assign(sz(n_blocks), 0.0f);
    free_vram.clear();
    for (i64 s = vram_slots - 1; s >= 0; --s) free_vram.push_back(static_cast<int>(s));
    free_host.clear();
    for (i64 s = host_slots - 1; s >= 0; --s) free_host.push_back(static_cast<int>(s));
    allocated = 0;
    dirty = true;
  }
  void* slot_ptr(int l) const {
    return l < vram_slots ? static_cast<void*>(vram + sz(l) * block_bytes)
                          : static_cast<void*>(host + sz(l - vram_slots) * block_bytes);
  }
  bool in_host(i64 b) const { return loc[sz(b)] >= vram_slots; }
  i64 host_in_use() const { return host_slots - static_cast<i64>(free_host.size()); }
};

struct T3Call;

// T3 fast lane (decode-sized calls, cuda::t3_post / t3_wait_add): a host
// thread polls the stage's mailbox in mapped memory, so a call costs a
// kernel and a flag each way instead of three copies, a host callback and a
// copy back (about 40 us and a long tail per layer in Q3).
struct T3Lane {
  cuda::PinnedBuffer buf;
  cuda::T3Mailbox mb;
  unsigned seq = 0;  // last request enqueued (host side)
  std::thread th;
  std::atomic<bool> stop{false};
  std::atomic<bool> failed{false};
  std::exception_ptr error;
};

// Calls of at most this many tokens take the fast lane.
constexpr i64 kT3LaneMaxT = 8;
// The lane's thread spins this long after a request before napping: it
// covers the other stage's share of a decode step.
constexpr auto kT3LaneSpin = std::chrono::milliseconds(20);

}  // namespace

struct CudaSession::Impl {
  struct Layer {
    float* conv = nullptr;   // GDN: [ssm_conv - 1][channels]
    float* state = nullptr;  // GDN: [v_heads][dim][dim]
    // QSA
    KvBlocks kv;
    cuda::KvRows rows;
    void* pool = nullptr;    // [max_blocks][key bytes]
    float* carry = nullptr;  // [P][I] raw indexer keys of the incomplete block
  };

  struct Stage {
    const CudaModel* model = nullptr;
    int device = 0, l0 = 0, l1 = 0;
    bool head = false;
    bool has_ple = false;
    cuda::Stream stream, aux;
    cuda::Event done;  // end of the last chunk on this stage
    cuda::DeviceBuffer mem, kv_mem;
    cuda::PinnedBuffer kv_host;
    std::vector<Layer> layers;           // indexed by layer
    float* ple_hist = nullptr;           // [ple_hist][hc_width]
    unsigned long long* dist = nullptr;  // [4]
    std::byte* swap = nullptr;           // one K/V block (promotion)
    int* routing = nullptr;              // [2][n_layer][n_expert]: decode, prefill

    // Scratch, sized for ubatch tokens.
    float *emb = nullptr, *res = nullptr, *xn = nullptr, *lo = nullptr, *gate = nullptr, *cur = nullptr,
          *out = nullptr, *inject = nullptr;
    float *ple_emb = nullptr, *key = nullptr, *value = nullptr, *gated = nullptr, *padded = nullptr;
    float *qkvz = nullptr, *ba = nullptr, *convo = nullptr, *o = nullptr;
    float *qf = nullptr, *kr = nullptr, *vr = nullptr, *iq = nullptr, *raw = nullptr, *q = nullptr,
          *attn = nullptr, *scores = nullptr, *part = nullptr;
    int *sel_rows = nullptr, *n_sel = nullptr;
    cuda::KvStage kv_stage;        // `1m` prefill: staged host selections (buf null otherwise)
    unsigned* idx_hist = nullptr;  // kIdxHistQueries x cuda::idx_hist_bytes(max_blocks)
    std::size_t idx_hist_bytes = 0;
    float *logits_r = nullptr, *wsel = nullptr, *eg = nullptr, *eu = nullptr, *ey = nullptr, *gs = nullptr,
          *us = nullptr, *ds = nullptr, *sg = nullptr, *t3 = nullptr;
    int* sel = nullptr;
    cuda::MoeSortOut sort;
    const void** t2_tab = nullptr;  // [3][n_expert] this chunk's expert tables (T2 share)
    float *head_x = nullptr, *head_logits = nullptr, *top_lp = nullptr;
    int* top_ids = nullptr;
    i64 score_cap = 0, part_cap = 0;

    // T3: the MoE input and routing on the host, the CPU's sum back.
    bool t3_on = false;
    cuda::PinnedBuffer t3_host;
    float *h_cur = nullptr, *h_wsel = nullptr, *h_out = nullptr;
    int* h_sel = nullptr;
    std::vector<cuda::Event> ev_route, ev_t3;    // per layer
    std::vector<std::unique_ptr<T3Call>> calls;  // per layer
    CpuExperts cpu;
    std::unique_ptr<T3Lane> lane;
    bool started = false;  // a chunk has been enqueued since reset
  };

  std::vector<Stage> stages;
  // Inputs gathered on the host; hand-offs between stages (double-buffered).
  cuda::PinnedBuffer staging;
  float *in_emb = nullptr, *in_ple = nullptr;
  std::vector<cuda::PinnedBuffer> hand;  // [2] per boundary
  i64 chunk_index = 0;
  i64 max_sel = 0, max_blocks = 0, n_top = 0;
  std::vector<std::int32_t> toks;  // the sequence as the n-gram hash sees it
  std::uint64_t step_no = 0;       // forward passes, for least-recent selection
  std::mutex t3_mu;
  cpu::ThreadPool* pool = nullptr;
  Stats stats;
  bool count_blocks = false;

  Stage& last() { return stages.back(); }
};

namespace {

struct T3Call {
  CudaSession::Impl* impl = nullptr;
  CudaSession::Impl::Stage* st = nullptr;
  const CudaLayer* layer = nullptr;
  const HParams* hp = nullptr;
  i64 T = 0;
  int skip_min_tokens = 0;  // experts the GPU takes (T2 share)
};

void CUDART_CB run_t3(void* p) {
  auto* c = static_cast<T3Call*>(p);
  auto& impl = *c->impl;
  std::lock_guard<std::mutex> lock(impl.t3_mu);
  impl.pool->pin_caller();
  const auto t0 = std::chrono::steady_clock::now();
  const int n = c->st->cpu.apply(*impl.pool, *c->hp, c->layer->host, c->st->h_cur, c->T, c->st->h_sel,
                                 c->st->h_wsel, c->st->h_out, c->skip_min_tokens);
  impl.stats.cpu_expert_seconds +=
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  impl.stats.cpu_expert_evals += static_cast<unsigned long long>(n);
  impl.stats.cpu_visits += n > 0 ? 1 : 0;
}

void t3_lane_loop(CudaSession::Impl* impl, CudaSession::Impl::Stage* st, const HParams* hp) {
  T3Lane& L = *st->lane;
  impl->pool->pin_caller();
  unsigned last = 0;
  auto idle_from = std::chrono::steady_clock::now();
  unsigned polls = 0;
  while (!L.stop.load(std::memory_order_relaxed)) {
    const unsigned r = std::atomic_ref<unsigned>(L.mb.req[0]).load(std::memory_order_acquire);
    if (r != last) {
      last = r;
      const int layer = static_cast<int>(std::atomic_ref<unsigned>(L.mb.req[1]).load(std::memory_order_relaxed));
      const i64 T = static_cast<i64>(std::atomic_ref<unsigned>(L.mb.req[2]).load(std::memory_order_relaxed));
      if (!L.failed.load(std::memory_order_relaxed)) {
        try {
          std::lock_guard<std::mutex> lock(impl->t3_mu);
          const auto t0 = std::chrono::steady_clock::now();
          const int n = st->cpu.apply(*impl->pool, *hp, st->calls[sz(layer)]->layer->host, L.mb.h_cur, T,
                                      L.mb.h_sel, L.mb.h_wsel, L.mb.h_out);
          impl->stats.cpu_expert_seconds +=
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
          impl->stats.cpu_expert_evals += static_cast<unsigned long long>(n);
          impl->stats.cpu_visits += n > 0 ? 1 : 0;
        } catch (...) {
          L.error = std::current_exception();
          L.failed.store(true, std::memory_order_release);
        }
      }
      // Always answer, so the GPU never waits on a failed call; the error
      // surfaces at the session's next call.
      std::atomic_ref<unsigned>(*L.mb.done).store(r, std::memory_order_release);
      idle_from = std::chrono::steady_clock::now();
      continue;
    }
    if ((++polls & 255u) == 0 && std::chrono::steady_clock::now() - idle_from > kT3LaneSpin) {
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    } else {
#if defined(__x86_64__)
      _mm_pause();
#endif
    }
  }
}

struct Geometry {
  i64 max_ctx, ubatch, max_blocks, max_sel, n_top, score_cap, n_kv_blocks, vram_slots, host_slots, stage_blocks;
  std::size_t key_bytes, row_bytes, block_bytes;
};

Geometry geometry(const HParams& hp, const CudaSession::Options& opt) {
  Geometry g{};
  g.max_ctx = opt.max_ctx > 0 ? opt.max_ctx : opt.mode.max_ctx;
  g.ubatch = opt.ubatch;
  const i64 P = hp.kpool;
  g.n_top = hp.idx_top_k / P;
  g.max_sel = g.n_top * P + P - 1;
  g.max_blocks = g.max_ctx / P + 1;
  g.score_cap = std::max(g.max_blocks, std::min(g.ubatch * g.max_blocks, kMaxScoreFloats));
  g.n_kv_blocks = (g.max_ctx + kKvBlockRows - 1) / kKvBlockRows;
  g.vram_slots = g.n_kv_blocks;
  if (opt.mode.vram_rows > 0) {
    // At least the blocks one chunk writes, plus one.
    const i64 floor_blocks = (g.ubatch + kKvBlockRows - 1) / kKvBlockRows + 2;
    g.vram_slots = std::min(g.n_kv_blocks, std::max(floor_blocks, (opt.mode.vram_rows + kKvBlockRows - 1) / kKvBlockRows));
  }
  g.host_slots = g.n_kv_blocks - g.vram_slots;
  // Staged host selections: room for kStageRows rows when blocks can be in
  // host memory.
  g.stage_blocks = g.host_slots > 0 ? kStageRows / kKvBlockRows : 0;
  g.key_bytes = cuda::idx_key_bytes(opt.mode.idx, hp.idx_dim);
  g.row_bytes = 2 * cuda::kv_head_bytes(opt.mode.kv, hp.head_dim) * sz(hp.n_head_kv);
  g.block_bytes = g.row_bytes * sz(kKvBlockRows);
  return g;
}

// Lays out (or, with a null base, measures) a stage's state and scratch.
// K/V row blocks come from a separate allocation: *kv_bytes, with each
// layer's kv.vram set to its offset in it.
std::size_t layout(const HParams& hp, const CudaSession::Options& opt, int l0, int l1, bool head,
                   CudaSession::Impl::Stage* st, std::byte* base, std::size_t* kv_bytes) {
  const Geometry g = geometry(hp, opt);
  std::size_t at = 0;
  auto take = [&](std::size_t bytes) -> void* {
    void* p = base ? base + at : nullptr;
    at += Arena::round_up(std::max<std::size_t>(bytes, 4));
    return p;
  };
  auto f = [&](i64 n) { return static_cast<float*>(take(sz(n) * sizeof(float))); };
  auto in = [&](i64 n) { return static_cast<int*>(take(sz(n) * sizeof(int))); };
  CudaSession::Impl::Stage dummy;
  auto& S = st ? *st : dummy;
  const i64 U = g.ubatch, E = hp.n_embd, HC = hp.hc, HW = hp.hc_width(), R = hp.hc_rank;
  const i64 C = hp.ssm_channels(), V = hp.ssm_v(), HV = hp.ssm_v_heads, D = hp.ssm_dim;
  const i64 H = hp.n_head, AD = hp.head_dim, KV = hp.n_embd_kv(), I = hp.idx_dim, IH = hp.idx_head;
  const i64 P = hp.kpool, NE = hp.n_expert, KU = hp.n_expert_used, FF = hp.n_ff_exp, FS = hp.n_ff_shexp;
  bool any_gdn = false, any_qsa = false;
  S.layers.assign(sz(hp.n_layer), {});
  std::size_t kv_at = 0;
  for (int il = l0; il < l1; ++il) {
    auto& L = S.layers[sz(il)];
    if (hp.is_recurrent[sz(il)]) {
      any_gdn = true;
      L.conv = f(i64{hp.ssm_conv - 1} * C);
      L.state = f(HV * D * D);
    } else {
      any_qsa = true;
      L.pool = take(sz(g.max_blocks) * g.key_bytes);
      L.carry = f(P * I);
      L.kv.n_blocks = g.n_kv_blocks;
      L.kv.vram_slots = g.vram_slots;
      L.kv.host_slots = g.host_slots;
      L.kv.block_bytes = g.block_bytes;
      // Past the real blocks: the stage's blocks (staged host selections).
      L.kv.d_table = static_cast<void**>(take(sz(g.n_kv_blocks + g.stage_blocks) * sizeof(void*)));
      L.kv.d_counts = in(g.n_kv_blocks);
      L.kv.vram = reinterpret_cast<std::byte*>(kv_at);  // offset; based in the constructor
      kv_at += sz(g.vram_slots) * g.block_bytes;
    }
  }
  if (kv_bytes) *kv_bytes = kv_at;
  S.has_ple = hp.ple_layer >= l0 && hp.ple_layer < l1;
  if (S.has_ple) S.ple_hist = f(i64{hp.ple_hist()} * HW);
  S.dist = static_cast<unsigned long long*>(take(4 * sizeof(unsigned long long)));
  if (opt.count_routing) S.routing = in(2 * i64{hp.n_layer} * NE);
  S.swap = static_cast<std::byte*>(take(g.block_bytes));
  S.emb = f(U * E);
  S.res = f(U * HW);
  S.xn = f(U * HW);
  S.lo = f(U * (R + HC));
  S.gate = f(U * HW);
  S.cur = f(U * E);
  S.out = f(U * E);
  S.inject = f(U * HC);
  if (S.has_ple) {
    S.ple_emb = f(U * hp.ple_width());
    S.key = f(U * HW);
    S.value = f(U * E);
    S.gated = f(U * HW);
    S.padded = f((hp.ple_hist() + U) * HW);
  }
  if (any_gdn) {
    S.qkvz = f(U * (C + V));
    S.ba = f(U * 2 * HV);
    S.convo = f(U * C);
    S.o = f(U * V);
  }
  if (any_qsa) {
    S.qf = f(U * H * 2 * AD);
    S.kr = f(U * KV);
    S.vr = f(U * KV);
    S.iq = f(U * IH * I);
    S.raw = f((P - 1 + U) * I);
    S.q = f(U * H * AD);
    S.attn = f(U * H * AD);
    S.scores = f(g.score_cap);
    S.score_cap = g.score_cap;
    S.idx_hist = static_cast<unsigned*>(take(sz(kIdxHistQueries) * cuda::idx_hist_bytes(g.max_blocks)));
    S.idx_hist_bytes = sz(kIdxHistQueries) * cuda::idx_hist_bytes(g.max_blocks);
    // Attention splits for up to 32 queries at a time.
    S.part_cap = std::min<i64>(g.ubatch, 32) * cuda::qsa_part_floats(g.max_sel, hp.n_head, hp.head_dim);
    S.part = f(S.part_cap);
    S.sel_rows = in(U * g.max_sel);
    S.n_sel = in(U);
    if (g.stage_blocks > 0) {
      S.kv_stage.slot = in(g.max_blocks);
      S.kv_stage.list = in(std::min(U * g.n_top, g.max_blocks));
      S.kv_stage.count = in(1);
      S.kv_stage.total = static_cast<unsigned long long*>(take(2 * sizeof(unsigned long long)));
      S.kv_stage.buf = static_cast<unsigned char*>(take(sz(g.stage_blocks) * g.block_bytes));
      S.kv_stage.cap_groups = static_cast<int>(g.stage_blocks * kKvBlockRows / P);
      S.kv_stage.virt_row = g.n_kv_blocks << kKvBlockShift;
    }
  }
  S.logits_r = f(U * NE);
  S.sel = in(U * KU);
  S.wsel = f(U * KU);
  S.eg = f(U * KU * FF);
  S.eu = f(U * KU * FF);
  S.ey = f(U * KU * E);
  S.gs = f(U * FS);
  S.us = f(U * FS);
  S.ds = f(U * E);
  S.sg = f(U);
  S.t3 = f(U * E);
  const int tiles = cuda::moe_max_tiles(static_cast<int>(U * KU), static_cast<int>(NE));
  S.t2_tab = static_cast<const void**>(take(sz(3 * NE) * sizeof(void*)));
  S.sort.sorted_expert = in(U * KU);
  S.sort.x_rows = in(U * KU);
  S.sort.pos_of_pair = in(U * KU);
  S.sort.offsets = in(NE);
  S.sort.counts = in(NE);
  S.sort.tile_expert = in(tiles);
  S.sort.tile_row = in(tiles);
  S.sort.n_tiles = in(1);
  if (head) {
    S.head_x = f(kHeadRows * E);
    S.head_logits = f(kHeadRows * hp.n_vocab);
    S.top_ids = in(cuda::kMaxTopK);
    S.top_lp = f(cuda::kMaxTopK);
  }
  return at;
}

}  // namespace

std::size_t CudaSession::device_reserve(const HParams& hp, const Options& options, int l0, int l1,
                                        bool head) {
  std::size_t kv = 0;
  const std::size_t rest = layout(hp, options, l0, l1, head, nullptr, nullptr, &kv);
  return rest + kv + (std::size_t{256} << 20);  // + kernel/runtime headroom
}

std::size_t CudaSession::host_kv_reserve(const HParams& hp, const Options& options, int l0, int l1) {
  const Geometry g = geometry(hp, options);
  std::size_t n = 0;
  for (int il = l0; il < l1; ++il)
    if (!hp.is_recurrent[sz(il)]) n += sz(g.host_slots) * g.block_bytes;
  return n;
}

CudaSession::CudaSession(const CudaModel& model, Options options)
    : CudaSession(std::vector<const CudaModel*>{&model}, std::move(options)) {}

CudaSession::CudaSession(std::vector<const CudaModel*> stages, Options options)
    : stages_(std::move(stages)), opt_(std::move(options)), impl_(std::make_unique<Impl>()) {
  if (stages_.empty()) throw std::invalid_argument("qwen4 CudaSession: no stages");
  const auto& hp = stages_.front()->host.hp;
  const Geometry g = geometry(hp, opt_);
  max_ctx_ = g.max_ctx;
  n_embd_ = hp.n_embd;
  if (opt_.ubatch <= 0 || max_ctx_ <= 0) throw std::invalid_argument("bad session options");
  int expect = 0;
  for (std::size_t i = 0; i < stages_.size(); ++i) {
    const auto* m = stages_[i];
    if (&m->host != &stages_.front()->host)
      throw std::invalid_argument("qwen4 CudaSession: stages of different models");
    if (m->l0 != expect) throw std::invalid_argument("qwen4 CudaSession: layer ranges must be contiguous from 0");
    if (m->head != (i + 1 == stages_.size()))
      throw std::invalid_argument("qwen4 CudaSession: the last stage, and only it, runs the head");
    expect = m->l1;
  }
  if (expect != hp.n_layer) throw std::invalid_argument("qwen4 CudaSession: stages must cover every layer");
  Impl& im = *impl_;
  im.pool = opt_.t3_pool;
  im.n_top = g.n_top;
  im.max_sel = g.max_sel;
  im.max_blocks = g.max_blocks;
  im.count_blocks = g.host_slots > 0;
  im.stages.resize(stages_.size());
  for (std::size_t si = 0; si < stages_.size(); ++si) {
    const CudaModel& m = *stages_[si];
    auto& S = im.stages[si];
    cuda::DeviceGuard guard(m.device);
    S.model = &m;
    S.device = m.device;
    S.l0 = m.l0;
    S.l1 = m.l1;
    S.head = m.head;
    S.stream = cuda::Stream(m.device);
    S.aux = cuda::Stream(m.device);
    S.done = cuda::Event(m.device);
    std::size_t kv_bytes = 0;
    const std::size_t bytes = layout(hp, opt_, S.l0, S.l1, S.head, &S, nullptr, &kv_bytes);
    S.mem = cuda::DeviceBuffer(m.device, bytes);
    layout(hp, opt_, S.l0, S.l1, S.head, &S, static_cast<std::byte*>(S.mem.data()), &kv_bytes);
    if (kv_bytes) S.kv_mem = cuda::DeviceBuffer(m.device, kv_bytes);
    const std::size_t host_kv = host_kv_reserve(hp, opt_, S.l0, S.l1);
    if (host_kv) S.kv_host = cuda::PinnedBuffer(host_kv);
    std::size_t host_at = 0;
    for (int il = S.l0; il < S.l1; ++il) {
      auto& L = S.layers[sz(il)];
      if (!L.kv.d_table) continue;
      L.kv.vram = static_cast<std::byte*>(S.kv_mem.data()) + reinterpret_cast<std::uintptr_t>(L.kv.vram);
      if (L.kv.host_slots) {
        L.kv.host = static_cast<std::byte*>(S.kv_host.data()) + host_at;
        host_at += sz(L.kv.host_slots) * L.kv.block_bytes;
      }
      L.rows = cuda::kv_rows(L.kv.d_table, kKvBlockShift, opt_.mode.kv, hp.n_head_kv, hp.head_dim);
      if (S.kv_stage.buf) {
        std::vector<void*> extra(sz(g.stage_blocks));
        for (i64 k = 0; k < g.stage_blocks; ++k) extra[sz(k)] = S.kv_stage.buf + sz(k) * g.block_bytes;
        DOLI_CUDA_CHECK(cudaMemcpy(L.kv.d_table + g.n_kv_blocks, extra.data(), extra.size() * sizeof(void*),
                                   cudaMemcpyHostToDevice));
      }
    }
    if (S.kv_stage.buf) {
      DOLI_CUDA_CHECK(cudaMemset(S.kv_stage.slot, 0xFF, sz(g.max_blocks) * sizeof(int)));
      DOLI_CUDA_CHECK(cudaMemset(S.kv_stage.count, 0, sizeof(int)));
      DOLI_CUDA_CHECK(cudaMemset(S.kv_stage.total, 0, 2 * sizeof(unsigned long long)));
    }
    if (m.cold_experts > 0 && m.cold == ColdPath::kT3) {
      if (!opt_.t3_pool) throw std::invalid_argument("qwen4 CudaSession: cold experts need a T3 thread pool");
      S.t3_on = true;
      S.cpu.precision = opt_.t3_precision;
      const i64 U = opt_.ubatch, E = hp.n_embd, KU = hp.n_expert_used;
      S.t3_host = cuda::PinnedBuffer(sz(2 * U * E + 2 * U * KU) * 4);
      S.h_cur = S.t3_host.as<float>();
      S.h_out = S.h_cur + U * E;
      S.h_wsel = S.h_out + U * E;
      S.h_sel = reinterpret_cast<int*>(S.h_wsel + U * KU);
      S.ev_route.resize(sz(hp.n_layer));
      S.ev_t3.resize(sz(hp.n_layer));
      S.calls.resize(sz(hp.n_layer));
      for (int il = S.l0; il < S.l1; ++il) {
        if (m.layers[sz(il)].cold_experts == 0) continue;
        S.ev_route[sz(il)] = cuda::Event(m.device);
        S.ev_t3[sz(il)] = cuda::Event(m.device);
        auto c = std::make_unique<T3Call>();
        c->impl = &im;
        c->st = &S;
        c->layer = &m.layers[sz(il)];
        c->hp = &hp;
        S.calls[sz(il)] = std::move(c);
      }
      if (opt_.t3_lane) {
        // Mailbox: request words, done word (own cache lines), then the
        // inputs and the result of one call.
        const i64 T = kT3LaneMaxT;
        auto lane = std::make_unique<T3Lane>();
        lane->buf = cuda::PinnedBuffer(256 + sz(2 * T * E + 2 * T * KU) * 4);
        auto* base = static_cast<std::byte*>(lane->buf.data());
        std::memset(base, 0, 256);
        lane->mb.req = reinterpret_cast<unsigned*>(base);
        lane->mb.done = reinterpret_cast<unsigned*>(base + 128);
        lane->mb.h_cur = reinterpret_cast<float*>(base + 256);
        lane->mb.h_out = lane->mb.h_cur + T * E;
        lane->mb.h_wsel = lane->mb.h_out + T * E;
        lane->mb.h_sel = reinterpret_cast<int*>(lane->mb.h_wsel + T * KU);
        S.lane = std::move(lane);
        S.lane->th = std::thread(t3_lane_loop, &im, &S, &hp);
      }
    }
  }
  im.staging = cuda::PinnedBuffer(sz(opt_.ubatch) * sz(hp.n_embd + hp.ple_width()) * sizeof(float));
  im.in_emb = im.staging.as<float>();
  im.in_ple = im.in_emb + opt_.ubatch * hp.n_embd;
  for (std::size_t i = 0; i + 1 < stages_.size(); ++i)
    for (int k = 0; k < 2; ++k) im.hand.emplace_back(sz(opt_.ubatch) * sz(hp.hc_width()) * sizeof(float));
  reset();
}

CudaSession::~CudaSession() {
  if (!impl_) return;
  for (auto& S : impl_->stages) {
    cuda::DeviceGuard guard(S.device);
    (void)cudaStreamSynchronize(S.stream.get());
    (void)cudaStreamSynchronize(S.aux.get());
  }
  for (auto& S : impl_->stages) {
    if (!S.lane) continue;
    S.lane->stop.store(true);
    if (S.lane->th.joinable()) S.lane->th.join();
  }
}

namespace {
void check_lanes(CudaSession::Impl& im) {
  for (auto& S : im.stages) {
    if (S.lane && S.lane->failed.load(std::memory_order_acquire)) {
      S.lane->failed.store(false);
      auto e = S.lane->error;
      S.lane->error = nullptr;
      std::rethrow_exception(e);
    }
  }
}
}  // namespace

int CudaSession::head_device() const noexcept { return impl_->stages.back().device; }
void* CudaSession::head_stream_handle() const noexcept { return impl_->stages.back().stream.get(); }

void CudaSession::reset() {
  const auto& hp = stages_.front()->host.hp;
  Impl& im = *impl_;
  for (auto& S : im.stages) {
    cuda::DeviceGuard guard(S.device);
    cudaStream_t s = S.stream.get();
    DOLI_CUDA_CHECK(cudaStreamSynchronize(s));
    DOLI_CUDA_CHECK(cudaStreamSynchronize(S.aux.get()));
    for (int il = S.l0; il < S.l1; ++il) {
      auto& L = S.layers[sz(il)];
      if (L.conv) {
        DOLI_CUDA_CHECK(cudaMemsetAsync(L.conv, 0, sz(i64{hp.ssm_conv - 1} * hp.ssm_channels()) * 4, s));
        DOLI_CUDA_CHECK(
            cudaMemsetAsync(L.state, 0, sz(i64{hp.ssm_v_heads} * hp.ssm_dim * hp.ssm_dim) * 4, s));
      }
      if (L.kv.d_table) {
        L.kv.reset();
        DOLI_CUDA_CHECK(cudaMemsetAsync(L.kv.d_counts, 0, sz(L.kv.n_blocks) * 4, s));
      }
    }
    if (S.ple_hist)
      DOLI_CUDA_CHECK(cudaMemsetAsync(S.ple_hist, 0, sz(i64{hp.ple_hist()} * hp.hc_width()) * 4, s));
    DOLI_CUDA_CHECK(cudaMemsetAsync(S.dist, 0, 4 * sizeof(unsigned long long), s));
    if (S.idx_hist)
      DOLI_CUDA_CHECK(cudaMemsetAsync(S.idx_hist, 0, S.idx_hist_bytes, s));
    if (S.routing)
      DOLI_CUDA_CHECK(cudaMemsetAsync(S.routing, 0, sz(2 * i64{hp.n_layer} * hp.n_expert) * 4, s));
    DOLI_CUDA_CHECK(cudaStreamSynchronize(s));
    S.started = false;
  }
  n_past_ = 0;
  im.toks.clear();
  im.step_no = 0;
  im.stats = {};
}

CudaSession::Stats CudaSession::take_stats() {
  Impl& im = *impl_;
  Stats out = im.stats;
  for (auto& S : im.stages) {
    cuda::DeviceGuard guard(S.device);
    unsigned long long d[4];
    DOLI_CUDA_CHECK(cudaStreamSynchronize(S.stream.get()));
    DOLI_CUDA_CHECK(cudaMemcpy(d, S.dist, sizeof(d), cudaMemcpyDeviceToHost));
    DOLI_CUDA_CHECK(cudaMemset(S.dist, 0, sizeof(d)));
    for (int i = 0; i < 4; ++i) out.selected_by_distance[i] += d[i];
    if (S.kv_stage.total) {
      unsigned long long t[2];
      DOLI_CUDA_CHECK(cudaMemcpy(t, S.kv_stage.total, sizeof(t), cudaMemcpyDeviceToHost));
      DOLI_CUDA_CHECK(cudaMemset(S.kv_stage.total, 0, sizeof(t)));
      out.staged_rows += t[0] * static_cast<unsigned long long>(stages_.front()->host.hp.kpool);
      out.unstaged_rows += t[1] * static_cast<unsigned long long>(stages_.front()->host.hp.kpool);
    }
  }
  im.stats = {};
  return out;
}

void CudaSession::take_routing(std::vector<std::int64_t>& decode, std::vector<std::int64_t>& prefill) {
  const auto& hp = stages_.front()->host.hp;
  const std::size_t n = sz(i64{hp.n_layer} * hp.n_expert);
  decode.assign(n, 0);
  prefill.assign(n, 0);
  std::vector<int> buf(2 * n);
  for (auto& S : impl_->stages) {
    if (!S.routing) throw std::logic_error("qwen4 CudaSession: built without count_routing");
    cuda::DeviceGuard guard(S.device);
    DOLI_CUDA_CHECK(cudaStreamSynchronize(S.stream.get()));
    DOLI_CUDA_CHECK(cudaMemcpy(buf.data(), S.routing, buf.size() * 4, cudaMemcpyDeviceToHost));
    DOLI_CUDA_CHECK(cudaMemset(S.routing, 0, buf.size() * 4));
    for (std::size_t i = 0; i < n; ++i) {
      decode[i] += buf[i];
      prefill[i] += buf[n + i];
    }
  }
}

std::int64_t CudaSession::vram_blocks() const noexcept {
  for (const auto& S : impl_->stages)
    for (int il = S.l0; il < S.l1; ++il)
      if (S.layers[sz(il)].kv.d_table) return S.layers[sz(il)].kv.vram_slots;
  return 0;
}

std::int64_t CudaSession::host_blocks_in_use() const noexcept {
  i64 n = 0;
  for (const auto& S : impl_->stages)
    for (int il = S.l0; il < S.l1; ++il)
      if (S.layers[sz(il)].kv.d_table) n += S.layers[sz(il)].kv.host_in_use();
  return n;
}

std::vector<float> CudaSession::decode(std::span<const std::int32_t> tokens, bool all_logits) {
  if (tokens.empty()) return {};
  if (n_past_ + static_cast<i64>(tokens.size()) > max_ctx_)
    throw std::length_error("qwen4 CudaSession: context full");
  std::vector<float> out;
  const i64 n = static_cast<i64>(tokens.size());
  for (i64 b = 0; b < n; b += opt_.ubatch) {
    const i64 e = std::min<i64>(n, b + opt_.ubatch);
    const Rows rows = all_logits ? Rows::kAll : (e == n ? Rows::kLast : Rows::kNone);
    auto logits = forward(tokens.subspan(sz(b), sz(e - b)), b, rows);
    out.insert(out.end(), logits.begin(), logits.end());
  }
  auto& L = impl_->last();
  cuda::DeviceGuard guard(L.device);
  DOLI_CUDA_CHECK(cudaStreamSynchronize(L.stream.get()));
  check_lanes(*impl_);
  return out;
}

graph::TopK CudaSession::step(std::int32_t token, int k) {
  if (k <= 0 || k > graph::kMaxTopK) throw std::invalid_argument("qwen4 step: bad k");
  if (n_past_ + 1 > max_ctx_) throw std::length_error("qwen4 CudaSession: context full");
  graph::TopK top;
  const std::int32_t t[1] = {token};
  forward(std::span<const std::int32_t>(t, 1), 0, Rows::kTopK, k, &top);
  check_lanes(*impl_);
  return top;
}

std::vector<graph::TopK> CudaSession::verify(std::span<const std::int32_t>, int) {
  throw std::logic_error("qwen4 CudaSession: verify comes with the MTP drafter (Q5)");
}

void CudaSession::commit(int) {
  throw std::logic_error("qwen4 CudaSession: commit comes with the MTP drafter (Q5)");
}

// ---------------------------------------------------------------------------
// K/V block management (between forward passes)
// ---------------------------------------------------------------------------

namespace {

constexpr float kScoreDecay = 0.875f;

// Enqueues the copy of the last pass's selection counts (and clears them);
// apply_counts reads them once the stream has passed this point.
void fetch_counts(KvBlocks& kv, cudaStream_t s) {
  if (kv.allocated == 0) return;
  kv.counts.resize(sz(kv.allocated));
  DOLI_CUDA_CHECK(cudaMemcpyAsync(kv.counts.data(), kv.d_counts, sz(kv.allocated) * 4, cudaMemcpyDeviceToHost, s));
  DOLI_CUDA_CHECK(cudaMemsetAsync(kv.d_counts, 0, sz(kv.allocated) * 4, s));
}

// Folds the fetched counts into the scores; host-read statistics.
void apply_counts(KvBlocks& kv, std::uint64_t step, unsigned long long& host_rows, int P) {
  const i64 n = std::min<i64>(kv.allocated, static_cast<i64>(kv.counts.size()));
  for (i64 b = 0; b < n; ++b) {
    const int c = kv.counts[sz(b)];
    kv.score[sz(b)] = kv.score[sz(b)] * kScoreDecay + static_cast<float>(c);
    if (c == 0) continue;
    kv.last_sel[sz(b)] = step;
    if (kv.in_host(b)) host_rows += static_cast<unsigned long long>(c) * static_cast<unsigned long long>(P);
  }
}

// The VRAM block with the lowest score (ties: selected least recently, then
// the oldest), outside [keep0, keep1).
i64 lrs_victim(const KvBlocks& kv, i64 keep0, i64 keep1) {
  i64 best = -1;
  for (i64 b = 0; b < kv.allocated; ++b) {
    if (b >= keep0 && b < keep1) continue;
    if (kv.loc[sz(b)] < 0 || kv.in_host(b)) continue;
    if (best < 0 || kv.score[sz(b)] < kv.score[sz(best)] ||
        (kv.score[sz(b)] == kv.score[sz(best)] && kv.last_sel[sz(b)] < kv.last_sel[sz(best)]))
      best = b;
  }
  return best;
}

void set_loc(KvBlocks& kv, i64 b, int l) {
  kv.loc[sz(b)] = l;
  kv.table[sz(b)] = l < 0 ? nullptr : kv.slot_ptr(l);
  kv.dirty = true;
}

// Moves VRAM block b to a free host slot (copy ordered on s).
void roll_out(KvBlocks& kv, i64 b, cudaStream_t s) {
  if (kv.free_host.empty()) throw std::logic_error("qwen4 KV: host blocks exhausted");
  const int vs = kv.loc[sz(b)];
  const int hs = kv.free_host.back();
  kv.free_host.pop_back();
  DOLI_CUDA_CHECK(cudaMemcpyAsync(kv.host + sz(hs) * kv.block_bytes, kv.vram + sz(vs) * kv.block_bytes,
                                  kv.block_bytes, cudaMemcpyDeviceToHost, s));
  kv.free_vram.push_back(vs);
  set_loc(kv, b, static_cast<int>(kv.vram_slots) + hs);
}

// Gives every block of [p0, p1) a VRAM slot, rolling out the least recently
// selected blocks when VRAM is full. Returns blocks rolled out.
int ensure_blocks(KvBlocks& kv, i64 p0, i64 p1, cudaStream_t s) {
  int rolled = 0;
  const i64 b0 = p0 >> kKvBlockShift, b1 = (p1 + kKvBlockRows - 1) >> kKvBlockShift;
  for (i64 b = kv.allocated; b < b1; ++b) {
    if (kv.free_vram.empty()) {
      const i64 v = lrs_victim(kv, b0, b1);
      if (v < 0) throw std::logic_error("qwen4 KV: no VRAM block to roll out");
      roll_out(kv, v, s);
      ++rolled;
    }
    const int vs = kv.free_vram.back();
    kv.free_vram.pop_back();
    set_loc(kv, b, vs);
    kv.allocated = b + 1;
  }
  return rolled;
}

// Promotion (Q4 policy): the host blocks with the highest scores swap with
// the VRAM blocks with the lowest, while a candidate's score is at least
// kPromoteMin and above twice its victim's plus kPromoteMin / 4; at most
// `limit` per pass, through a device swap block. A swap moves a 256-row
// block each way (about 300 KB over PCIe for NVFP4 rows) while one host
// selection reads 4 rows (2.4 KB): it pays off after about 125 further
// selections of the block, so only blocks selected heavily and repeatedly
// move (a score of 96 is about 12 selections per pass, sustained).
// Measured at 1.04M with scattered selection: Q3's rule (any host block
// selected in the last pass, 8 per pass) 54.9 tok/s, no promotion 64.5.
// One scan finds the candidates and the victims. Returns the number
// promoted.
constexpr float kPromoteMin = 96.0f;
constexpr int kMaxPromote = 2;

int promote(KvBlocks& kv, std::uint64_t, i64 keep0, i64 keep1, std::byte* swap, cudaStream_t s, int limit) {
  limit = std::min(limit, kMaxPromote);
  if (limit <= 0) return 0;
  // Up to `limit` best host blocks (descending) and worst VRAM blocks (ascending).
  i64 cand[kMaxPromote], vict[kMaxPromote];
  int nc = 0, nv = 0;
  auto better = [&](i64 a, i64 b) { return kv.score[sz(a)] > kv.score[sz(b)]; };
  auto worse = [&](i64 a, i64 b) {
    return kv.score[sz(a)] < kv.score[sz(b)] ||
           (kv.score[sz(a)] == kv.score[sz(b)] && kv.last_sel[sz(a)] < kv.last_sel[sz(b)]);
  };
  auto insert = [&](i64* arr, int& cnt, i64 b, const auto& before) {
    if (cnt == limit && !before(b, arr[cnt - 1])) return;
    int i = cnt < limit ? cnt++ : cnt - 1;
    while (i > 0 && before(b, arr[i - 1])) {
      arr[i] = arr[i - 1];
      --i;
    }
    arr[i] = b;
  };
  for (i64 b = 0; b < kv.allocated; ++b) {
    if (kv.loc[sz(b)] < 0) continue;
    if (kv.in_host(b)) {
      if (kv.score[sz(b)] >= kPromoteMin) insert(cand, nc, b, better);
    } else if (b < keep0 || b >= keep1) {
      insert(vict, nv, b, worse);
    }
  }
  int n = 0;
  for (; n < nc && n < nv; ++n) {
    const i64 b = cand[n], v = vict[n];
    if (kv.score[sz(b)] <= 2.0f * kv.score[sz(v)] + kPromoteMin / 4.0f) break;
    const int vs = kv.loc[sz(v)];
    const int hl = kv.loc[sz(b)];
    std::byte* vp = kv.vram + sz(vs) * kv.block_bytes;
    std::byte* hp = kv.host + sz(hl - kv.vram_slots) * kv.block_bytes;
    DOLI_CUDA_CHECK(cudaMemcpyAsync(swap, vp, kv.block_bytes, cudaMemcpyDeviceToDevice, s));
    DOLI_CUDA_CHECK(cudaMemcpyAsync(vp, hp, kv.block_bytes, cudaMemcpyHostToDevice, s));
    DOLI_CUDA_CHECK(cudaMemcpyAsync(hp, swap, kv.block_bytes, cudaMemcpyDeviceToHost, s));
    set_loc(kv, b, vs);
    set_loc(kv, v, hl);
  }
  return n;
}

}  // namespace

void CudaSession::set_position_for_timing(std::int64_t pos) {
  if (pos < 0 || pos + 1 > max_ctx_) throw std::length_error("qwen4 CudaSession: position beyond max_ctx");
  reset();
  const auto& hp = stages_.front()->host.hp;
  Impl& im = *impl_;
  const i64 P = hp.kpool, I = hp.idx_dim;
  const i64 nb = pos / P;
  const std::size_t kb = cuda::idx_key_bytes(opt_.mode.idx, static_cast<int>(I));
  std::vector<std::uint8_t> keys(sz(nb) * kb);
  std::uint64_t x = 0x9e3779b97f4a7c15ull;
  auto rnd = [&x] {
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return x;
  };
  for (i64 b = 0; b < nb; ++b) {
    std::uint8_t* k = keys.data() + sz(b) * kb;
    if (opt_.mode.idx == cuda::IdxFormat::FP8) {
      for (i64 d = 0; d < I; ++d) {
        auto v = static_cast<std::uint8_t>(rnd());
        if ((v & 0x7F) == 0x7F) v ^= 1;  // not NaN
        k[d] = v;
      }
      const float scale = 1.0f / 256.0f;
      std::memcpy(k + I, &scale, 4);
    } else {
      for (i64 d = 0; d < I; ++d) {
        const auto r = rnd();
        // Sign, exponent 12..14 (0.125 to 1), random mantissa.
        const auto h = static_cast<std::uint16_t>(((r >> 20) & 1) << 15 | (12 + (r >> 24) % 3) << 10 | (r & 0x3FF));
        std::memcpy(k + 2 * d, &h, 2);
      }
    }
  }
  for (auto& S : im.stages) {
    cuda::DeviceGuard guard(S.device);
    cudaStream_t s = S.stream.get();
    for (int il = S.l0; il < S.l1; ++il) {
      auto& L = S.layers[sz(il)];
      if (!L.kv.d_table) continue;
      // A block at a time, so `1m` mode rolls the oldest out.
      for (i64 p = 0; p < pos; p += kKvBlockRows)
        im.stats.rolled_out +=
            static_cast<unsigned long long>(ensure_blocks(L.kv, p, std::min(pos, p + kKvBlockRows), s));
      DOLI_CUDA_CHECK(cudaMemcpyAsync(L.kv.d_table, L.kv.table.data(), L.kv.table.size() * sizeof(void*),
                                      cudaMemcpyHostToDevice, s));
      L.kv.dirty = false;
      if (nb > 0) DOLI_CUDA_CHECK(cudaMemcpyAsync(L.pool, keys.data(), keys.size(), cudaMemcpyHostToDevice, s));
      DOLI_CUDA_CHECK(cudaStreamSynchronize(s));
    }
  }
  im.toks.assign(sz(pos), 0);
  for (auto& t : im.toks) t = static_cast<std::int32_t>(rnd() % static_cast<std::uint64_t>(hp.n_vocab));
  n_past_ = pos;
}

// ---------------------------------------------------------------------------
// Forward pass of one chunk
// ---------------------------------------------------------------------------

std::vector<float> CudaSession::forward(std::span<const std::int32_t> tokens, std::int64_t first, Rows want,
                                        int top_k, graph::TopK* top) {
  const Model& m = stages_.front()->host;
  const HParams& hp = m.hp;
  Impl& im = *impl_;
  const i64 T = static_cast<i64>(tokens.size()), p0 = n_past_;
  const i64 E = hp.n_embd, HC = hp.hc, HW = hp.hc_width(), R = hp.hc_rank, P = hp.kpool;
  const float eps = hp.rms_eps;
  const cuda::RopeParams rope{hp.n_rot, std::pow(hp.rope_base, -2.0f / static_cast<float>(hp.n_rot))};
  check_lanes(im);
  const int hand_slot = static_cast<int>(im.chunk_index & 1);
  ++im.chunk_index;
  ++im.step_no;

  // --- Host-side inputs ------------------------------------------------------
  // The first stage's previous chunk has read the staging rows once it is done.
  {
    auto& S0 = im.stages.front();
    cuda::DeviceGuard guard(S0.device);
    if (S0.started) DOLI_CUDA_CHECK(cudaEventSynchronize(S0.done.get()));
  }
  std::vector<std::int32_t> hash_tok(sz(T));
  for (i64 t = 0; t < T; ++t) {
    const float* row = input_row(first + t);
    if (row) {
      std::memcpy(im.in_emb + t * E, row, sz(E) * sizeof(float));
      hash_tok[sz(t)] = hp.ple_image;
    } else {
      const std::int32_t tok = tokens[sz(t)];
      if (tok < 0 || tok >= hp.n_vocab) throw std::out_of_range("token id out of range");
      cpu::dequantize_row(m.tok_embd.type, m.tok_embd.row(tok), im.in_emb + t * E, E);
      hash_tok[sz(t)] = tok;
    }
  }
  const std::size_t hist_before = im.toks.size();
  im.toks.insert(im.toks.end(), hash_tok.begin(), hash_tok.end());
  {
    const i64 NH = hp.n_ple_heads(), PD = hp.ple_head_dim, PW = hp.ple_width();
    for (i64 t = 0; t < T; ++t) {
      const auto hist = std::span<const std::int32_t>(im.toks).subspan(0, hist_before + sz(t) + 1);
      const auto rows = CpuSession::ngram_rows(hp, hist);
      for (i64 h = 0; h < NH; ++h)
        cpu::dequantize_row(m.ple_table.type, m.ple_table.row(rows[sz(h)]), im.in_ple + t * PW + h * PD, PD);
    }
  }

  std::vector<float> logits;
  for (std::size_t si = 0; si < im.stages.size(); ++si) {
    auto& S = im.stages[si];
    const CudaModel& M = *S.model;
    cuda::DeviceGuard guard(S.device);
    cudaStream_t s = S.stream.get();
    // This stage's previous chunk: its host buffers, cache tables and
    // selection counts are free once it is done.
    if (S.started && si > 0) DOLI_CUDA_CHECK(cudaEventSynchronize(S.done.get()));
    S.started = true;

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

    // K/V blocks for this chunk's positions; `1m` roll-out and promotion.
    // Selection history from three quarters full on (one host sync per
    // stage and pass); below that `1m` runs as `256k`.
    {
      bool fetched = false;
      for (int il = S.l0; il < S.l1; ++il) {
        auto& kv = S.layers[sz(il)].kv;
        if (!kv.d_table || !im.count_blocks || static_cast<i64>(kv.free_vram.size()) * 4 >= kv.vram_slots) continue;
        fetch_counts(kv, s);
        fetched = true;
      }
      if (fetched) DOLI_CUDA_CHECK(cudaStreamSynchronize(s));
    }
    for (int il = S.l0; il < S.l1; ++il) {
      auto& kv = S.layers[sz(il)].kv;
      if (!kv.d_table) continue;
      if (im.count_blocks && static_cast<i64>(kv.free_vram.size()) * 4 < kv.vram_slots) {
        apply_counts(kv, im.step_no - 1, im.stats.host_rows_read, static_cast<int>(P));
        im.stats.promoted += static_cast<unsigned long long>(
            promote(kv, im.step_no - 1, p0 >> kKvBlockShift, (p0 + T + kKvBlockRows - 1) >> kKvBlockShift,
                    S.swap, s, kMaxPromote));
      }
      im.stats.rolled_out += static_cast<unsigned long long>(ensure_blocks(kv, p0, p0 + T, s));
      if (kv.dirty) {
        // Pageable source: the copy has read it when the call returns.
        DOLI_CUDA_CHECK(cudaMemcpyAsync(kv.d_table, kv.table.data(), kv.table.size() * sizeof(void*),
                                        cudaMemcpyHostToDevice, s));
        kv.dirty = false;
      }
    }

    // Stage input: embeddings (first stage) or the previous stage's streams.
    if (si == 0) {
      DOLI_CUDA_CHECK(cudaMemcpyAsync(S.emb, im.in_emb, sz(T * E) * 4, cudaMemcpyHostToDevice, s));
      cuda::hc_broadcast(S.emb, T, static_cast<int>(HC), E, S.res, s);
    } else {
      const auto& h = im.hand[(si - 1) * 2 + sz(hand_slot)];
      DOLI_CUDA_CHECK(cudaStreamWaitEvent(s, im.stages[si - 1].done.get(), 0));
      DOLI_CUDA_CHECK(cudaMemcpyAsync(S.res, h.data(), sz(T * HW) * 4, cudaMemcpyHostToDevice, s));
    }
    if (S.has_ple)
      DOLI_CUDA_CHECK(
          cudaMemcpyAsync(S.ple_emb, im.in_ple, sz(T * hp.ple_width()) * 4, cudaMemcpyHostToDevice, s));

    // Hyper-connection mixer: cur = mix(res) of `rows` tokens; inject may be null.
    auto hc_mix = [&](const float* res, const float* norm, const cuda::Weight& down, const cuda::Weight& up,
                      float* cur, float* inject, i64 rows) {
      const i64 NL = down.n_out;
      cuda::hc_norm(res, norm, rows, static_cast<int>(HC), E, eps, S.xn, s);
      cuda::mat_mul(down, S.xn, rows, HW, S.lo, NL, s);
      cuda::hc_lowrank(S.lo, rows, NL, static_cast<int>(R), static_cast<int>(HC), inject, s);
      cuda::mat_mul(up, S.lo, rows, NL, S.gate, HW, s);
      cuda::hc_mix_out(S.xn, S.gate, rows, static_cast<int>(HC), E, cur, s);
    };

    for (int il = S.l0; il < S.l1; ++il) {
      const CudaLayer& L = M.layers[sz(il)];
      auto& SL = S.layers[sz(il)];

      // ---------------------------------------------------------------- PLE
      if (il == hp.ple_layer) {
        const i64 PW = hp.ple_width(), HIST = hp.ple_hist();
        cuda::mat_mul(L.ple_key, S.ple_emb, T, PW, S.key, HW, s);
        cuda::mat_mul(L.ple_value, S.ple_emb, T, PW, S.value, E, s);
        DOLI_CUDA_CHECK(cudaMemcpyAsync(S.padded, S.ple_hist, sz(HIST * HW) * 4, cudaMemcpyDeviceToDevice, s));
        cuda::ple_gate(S.key, S.res, S.value, L.ple_norm_key, L.ple_norm_query, L.ple_norm_conv, T,
                       static_cast<int>(HC), E, eps, S.gated, S.padded + HIST * HW, s);
        cuda::ple_conv(S.padded, L.ple_conv1d, hp.ple_conv_kernel, hp.ple_ngram, T, HW, S.gated, S.res, s);
        DOLI_CUDA_CHECK(cudaMemcpyAsync(S.ple_hist, S.padded + T * HW, sz(HIST * HW) * 4,
                                        cudaMemcpyDeviceToDevice, s));
      }

      // -------------------------------------------------------- token mixer
      hc_mix(S.res, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, S.cur, S.inject, T);
      trace("hc_mixed_attn", il, S.cur, T, E);

      if (L.recurrent) {
        const i64 C = hp.ssm_channels(), V = hp.ssm_v(), D = hp.ssm_dim;
        const int HK = hp.ssm_k_heads, HV = hp.ssm_v_heads;
        cuda::mat_mul(L.qkv_gate, S.cur, T, E, S.qkvz, C + V, s);
        cuda::mat_mul(L.ssm_beta_alpha, S.cur, T, E, S.ba, 2 * HV, s);
        cuda::gdn_conv(S.qkvz, C + V, T, C, L.ssm_conv1d, hp.ssm_conv, SL.conv, S.convo, s);
        trace("conv_output_silu", il, S.convo, T, C);
        cuda::l2_norm_heads(S.convo, C, T, 2 * HK, static_cast<int>(D), eps, s);
        cuda::gdn_recurrence(S.convo, C, S.ba, T, HK, HV, static_cast<int>(D), L.ssm_dt_bias, L.ssm_a,
                             SL.state, S.o, s);
        trace("attn_output", il, S.o, T, V);
        cuda::gdn_gate_norm(S.o, S.qkvz + C, C + V, T, HV, static_cast<int>(D), L.ssm_norm, eps, s);
        trace("final_output", il, S.o, T, V);
        cuda::mat_mul(L.ssm_out, S.o, T, V, S.out, E, s);
        trace("linear_attn_out", il, S.out, T, E);
      } else {
        const int H = hp.n_head, HKV = hp.n_head_kv, D = hp.head_dim, I = hp.idx_dim, IH = hp.idx_head;
        const i64 KV = hp.n_embd_kv();
        // Raw indexer keys from the start of the incomplete block: the
        // carried rows, then this chunk's.
        const i64 n_carry = p0 % P;
        float* ik = S.raw + n_carry * I;
        if (n_carry)
          DOLI_CUDA_CHECK(cudaMemcpyAsync(S.raw, SL.carry, sz(n_carry * I) * 4, cudaMemcpyDeviceToDevice, s));
        cuda::mat_mul(L.wq, S.cur, T, E, S.qf, i64{H} * 2 * D, s);
        cuda::mat_mul(L.wk, S.cur, T, E, S.kr, KV, s);
        cuda::mat_mul(L.wv, S.cur, T, E, S.vr, KV, s);
        cuda::mat_mul(L.idx_q, S.cur, T, E, S.iq, i64{IH} * I, s);
        cuda::mat_mul(L.idx_k, S.cur, T, E, ik, I, s);

        cuda::QsaPrep pr;
        pr.qf = S.qf;
        pr.q = S.q;
        pr.k = S.kr;
        pr.iq = S.iq;
        pr.q_norm = L.q_norm;
        pr.k_norm = L.k_norm;
        pr.iq_norm = L.idx_q_norm;
        pr.T = T;
        pr.p0 = p0;
        pr.H = H, pr.Hkv = HKV, pr.D = D, pr.IH = IH, pr.I = I;
        pr.eps = eps;
        pr.rope = rope;
        cuda::qsa_prep(pr, s);
        cuda::kv_store(S.kr, S.vr, KV, T, p0, SL.rows, s);
        cuda::idx_pool(S.raw, p0 - n_carry, p0 / P, (p0 + T) / P, static_cast<int>(P), I, L.idx_k_norm, eps,
                       rope, opt_.mode.idx, SL.pool, s);
        const i64 n_left = (p0 + T) % P;
        if (n_left)
          DOLI_CUDA_CHECK(cudaMemcpyAsync(SL.carry, S.raw + (T + n_carry - n_left) * I, sz(n_left * I) * 4,
                                          cudaMemcpyDeviceToDevice, s));

        cuda::IdxSelect is;
        is.iq = S.iq;
        is.pool = SL.pool;
        is.fmt = opt_.mode.idx;
        is.T = T;
        is.p0 = p0;
        is.IH = IH, is.I = I, is.P = static_cast<int>(P), is.n_top = static_cast<int>(im.n_top);
        is.sel = S.sel_rows;
        is.n_sel = S.n_sel;
        is.max_sel = im.max_sel;
        is.scores = S.scores;
        is.score_cap = S.score_cap;
        if (im.count_blocks) {
          is.counts = SL.kv.d_counts;
          is.count_shift = kKvBlockShift;
        }
        if (opt_.selection_stats) is.dist = S.dist;
        is.hist = S.idx_hist;
        is.hist_queries = kIdxHistQueries;
        is.hist_max_blocks = im.max_blocks;
        cuda::idx_select(is, s);
        if (S.kv_stage.buf && T > kT3LaneMaxT && SL.kv.host_in_use() > 0) {
          cuda::KvStage st = S.kv_stage;
          st.host_lo = reinterpret_cast<const unsigned char*>(SL.kv.host);
          st.host_hi = st.host_lo + sz(SL.kv.host_slots) * SL.kv.block_bytes;
          cuda::kv_stage(st, SL.rows, S.sel_rows, S.n_sel, T, im.max_sel, static_cast<int>(P), s);
        }

        cuda::QsaAttn at;
        at.q = S.q;
        at.qf = S.qf;
        at.kv = SL.rows;
        at.sel = S.sel_rows;
        at.n_sel = S.n_sel;
        at.T = T;
        at.max_sel = im.max_sel;
        at.H = H;
        at.out = S.attn;
        at.part = S.part;
        at.part_cap = S.part_cap;
        cuda::qsa_attention(at, s);
        cuda::mat_mul(L.wo, S.attn, T, i64{H} * D, S.out, E, s);
      }
      cuda::hc_combine(S.res, S.out, S.inject, T, static_cast<int>(HC), E, s);

      // ---------------------------------------------------------------- MoE
      hc_mix(S.res, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, S.cur, S.inject, T);
      trace("hc_mixed_ffn", il, S.cur, T, E);
      {
        const int NE = hp.n_expert, KU = hp.n_expert_used;
        const i64 FF = hp.n_ff_exp, FS = hp.n_ff_shexp;
        cuda::mat_mul(L.gate_inp, S.cur, T, E, S.logits_r, NE, s);
        trace("ffn_moe_logits", il, S.logits_r, T, NE);
        cuda::router_softmax_topk(S.logits_r, T, NE, KU, S.sel, S.wsel, s);
        if (S.routing)
          cuda::count_ids(S.sel, T * KU, S.routing + (want == Rows::kTopK ? 0 : hp.n_layer * NE) + i64{il} * NE, s);
        // Cold experts on the CPU (T3), forked to the aux stream so the GPU
        // runs the resident ones meanwhile.
        const bool t3 = S.t3_on && L.cold_experts > 0;
        const bool lane = t3 && S.lane && T <= kT3LaneMaxT;
        // Prefill: the cold experts with many of the chunk's tokens on the
        // GPU from mapped memory, the rest on the CPU.
        const bool t2_share = t3 && !lane && opt_.t2_min_tokens > 0 && L.cold_ptr;
        unsigned lane_seq = 0;
        if (lane) {
          lane_seq = ++S.lane->seq;
          cuda::t3_post(S.lane->mb, S.cur, S.sel, S.wsel, T, E, KU, il, lane_seq, s);
        } else if (t3) {
          cudaStream_t a = S.aux.get();
          auto& call = *S.calls[sz(il)];
          call.T = T;
          call.skip_min_tokens = t2_share ? opt_.t2_min_tokens : 0;
          S.ev_route[sz(il)].record(s);
          DOLI_CUDA_CHECK(cudaStreamWaitEvent(a, S.ev_route[sz(il)].get(), 0));
          DOLI_CUDA_CHECK(cudaMemcpyAsync(S.h_cur, S.cur, sz(T * E) * 4, cudaMemcpyDeviceToHost, a));
          DOLI_CUDA_CHECK(cudaMemcpyAsync(S.h_sel, S.sel, sz(T * KU) * 4, cudaMemcpyDeviceToHost, a));
          DOLI_CUDA_CHECK(cudaMemcpyAsync(S.h_wsel, S.wsel, sz(T * KU) * 4, cudaMemcpyDeviceToHost, a));
          DOLI_CUDA_CHECK(cudaLaunchHostFunc(a, run_t3, &call));
          DOLI_CUDA_CHECK(cudaMemcpyAsync(S.t3, S.h_out, sz(T * E) * 4, cudaMemcpyHostToDevice, a));
          S.ev_t3[sz(il)].record(a);
        }
        cuda::moe_sort(S.sel, T, KU, NE, S.sort, s);
        cuda::MoeRows rows = cuda::moe_rows(S.sort, T, KU, NE);
        cuda::Weight w_gate = L.gate_exps, w_up = L.up_exps, w_down = L.down_exps;
        if (t2_share) {
          cuda::expert_tables_t2(L.gate_exps.expert_ptr, L.up_exps.expert_ptr, L.down_exps.expert_ptr, L.cold_ptr,
                                 S.sort.counts, NE, opt_.t2_min_tokens, S.t2_tab, s);
          w_gate.expert_ptr = S.t2_tab;
          w_up.expert_ptr = S.t2_tab + NE;
          w_down.expert_ptr = S.t2_tab + 2 * NE;
        }
        cuda::mat_mul_experts(w_gate, S.cur, E, rows, S.eg, FF, s);
        cuda::mat_mul_experts(w_up, S.cur, E, rows, S.eu, FF, s);
        cuda::silu_mul(S.eg, S.eu, T * KU * FF, s);
        rows.x_rows = nullptr;
        cuda::mat_mul_experts(w_down, S.eg, FF, rows, S.ey, E, s);
        cuda::moe_combine(S.ey, S.sort.pos_of_pair, S.sel, S.wsel, nullptr, T, KU, E, S.out, s);
        // Shared expert with its own sigmoid gate.
        cuda::mat_mul(L.gate_shexp, S.cur, T, E, S.gs, FS, s);
        cuda::mat_mul(L.up_shexp, S.cur, T, E, S.us, FS, s);
        cuda::silu_mul(S.gs, S.us, T * FS, s);
        cuda::mat_mul(L.down_shexp, S.gs, T, FS, S.ds, E, s);
        cuda::mat_mul(L.gate_inp_shexp, S.cur, T, E, S.sg, 1, s);
        cuda::add_sigmoid_gated(S.out, S.ds, S.sg, 1, T, E, s);
        if (lane) {
          cuda::t3_wait_add(S.lane->mb, S.out, T * E, lane_seq, s);
        } else if (t3) {
          DOLI_CUDA_CHECK(cudaStreamWaitEvent(s, S.ev_t3[sz(il)].get(), 0));
          cuda::add(S.out, S.t3, S.out, T * E, s);
        }
      }
      trace("ffn_out", il, S.out, T, E);
      cuda::hc_combine(S.res, S.out, S.inject, T, static_cast<int>(HC), E, s);
      trace("l_out", il, S.res, T, HW);
    }

    if (!S.head) {
      // Hand-off to the next stage.
      auto& h = im.hand[si * 2 + sz(hand_slot)];
      DOLI_CUDA_CHECK(cudaMemcpyAsync(h.data(), S.res, sz(T * HW) * 4, cudaMemcpyDeviceToHost, s));
      S.done.record(s);
      continue;
    }

    // Final mixer, then the LM head.
    if (want == Rows::kTopK) {
      hc_mix(S.res + (T - 1) * HW, M.out_hc_norm, M.out_hc_down, M.out_hc_up, S.head_x, nullptr, 1);
      cuda::mat_mul(M.output, S.head_x, 1, E, S.head_logits, hp.n_vocab, s);
      cuda::top_k_logprobs(S.head_logits, hp.n_vocab, top_k, S.top_ids, S.top_lp, s);
      top->ids.resize(sz(top_k));
      top->logprobs.resize(sz(top_k));
      DOLI_CUDA_CHECK(cudaMemcpyAsync(top->ids.data(), S.top_ids, sz(top_k) * 4, cudaMemcpyDeviceToHost, s));
      DOLI_CUDA_CHECK(
          cudaMemcpyAsync(top->logprobs.data(), S.top_lp, sz(top_k) * 4, cudaMemcpyDeviceToHost, s));
      S.done.record(s);
      DOLI_CUDA_CHECK(cudaStreamSynchronize(s));
    } else if (want != Rows::kNone) {
      const i64 first_row = want == Rows::kAll ? 0 : T - 1;
      logits.resize(sz((T - first_row) * hp.n_vocab));
      for (i64 r0 = first_row; r0 < T; r0 += kHeadRows) {
        const i64 rows = std::min(kHeadRows, T - r0);
        hc_mix(S.res + r0 * HW, M.out_hc_norm, M.out_hc_down, M.out_hc_up, S.head_x, nullptr, rows);
        trace("result_norm", -1, S.head_x, rows, E);
        cuda::mat_mul(M.output, S.head_x, rows, E, S.head_logits, hp.n_vocab, s);
        DOLI_CUDA_CHECK(cudaMemcpyAsync(logits.data() + (r0 - first_row) * hp.n_vocab, S.head_logits,
                                        sz(rows * hp.n_vocab) * 4, cudaMemcpyDeviceToHost, s));
      }
      S.done.record(s);
      DOLI_CUDA_CHECK(cudaStreamSynchronize(s));
    } else {
      S.done.record(s);
    }
  }
  n_past_ += T;
  return logits;
}

}  // namespace doli::qwen4
