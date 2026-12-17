#include "graph/inkling2_loop/cuda_session.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <coroutine>
#include <cstring>
#include <exception>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

#include "backend/cpu/ops.h"
#include "backend/cpu/quant.h"
#include "backend/cpu/thread_pool.h"
#include "backend/cuda/buffer.h"
#include "backend/cuda/cuda_check.h"
#include "backend/cuda/kernels.h"
#include "graph/inkling2_loop/cpu_moe.h"

namespace doli::inkling {

namespace {

using i64 = std::int64_t;
using cuda::Arena;

constexpr float kMixEps = 1e-6f;  // as in the CPU reference (llama.cpp's mix/control)
constexpr int kBlockPool = 12;    // normalised blocks alive per stage within one chunk
// Blocks carried by one hand-off: at most 3 in the sequential schedule; the
// pipelined prefill also hands back the blocks the receiving device held
// before (it does not keep them between its two groups).
constexpr int kMaxHopBlocks = kBlockPool;
constexpr i64 kLogitRows = 16;    // LM-head rows computed per batch
constexpr int kMaxStages = 2;
constexpr std::size_t kReserveMargin = std::size_t{400} << 20;

inline std::size_t sz(i64 v) { return static_cast<std::size_t>(v); }

// One prefill chunk as a coroutine that suspends after enqueueing each device
// group, so the pipelined prefill can interleave the groups of two chunks.
class ChunkTask {
 public:
  struct promise_type {
    std::exception_ptr error;
    ChunkTask get_return_object() {
      return ChunkTask(std::coroutine_handle<promise_type>::from_promise(*this));
    }
    std::suspend_always initial_suspend() noexcept { return {}; }
    std::suspend_always final_suspend() noexcept { return {}; }
    std::suspend_always yield_value(int) noexcept { return {}; }
    void return_void() noexcept {}
    void unhandled_exception() noexcept { error = std::current_exception(); }
  };
  ChunkTask() = default;
  explicit ChunkTask(std::coroutine_handle<promise_type> h) : h_(h) {}
  ChunkTask(ChunkTask&& o) noexcept : h_(std::exchange(o.h_, {})) {}
  ChunkTask& operator=(ChunkTask&& o) noexcept {
    if (this != &o) {
      if (h_) h_.destroy();
      h_ = std::exchange(o.h_, {});
    }
    return *this;
  }
  ChunkTask(const ChunkTask&) = delete;
  ChunkTask& operator=(const ChunkTask&) = delete;
  ~ChunkTask() {
    if (h_) h_.destroy();
  }
  // Runs to the next group boundary (or the end); false once finished.
  bool step() {
    if (!h_ || h_.done()) return false;
    h_.resume();
    if (h_.promise().error) std::rethrow_exception(h_.promise().error);
    return !h_.done();
  }
  void finish() {
    while (step()) {
    }
  }

 private:
  std::coroutine_handle<promise_type> h_;
};

cuda::KvType kv_type(kv::Storage s) {
  return s == kv::Storage::F16 ? cuda::KvType::F16 : cuda::KvType::Q8_0;
}

// Scratch buffers for one chunk of up to Tm tokens on one device.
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
  // Attention partials: the largest shape this session sees. The split
  // count, and so the size, is not monotone in T.
  std::size_t pf = 0;
  for (i64 T = 1; T <= Tm; ++T) {
    pf = std::max(pf, cuda::attention_scratch_floats(T, hp.n_head, hp.head_dim, max_ctx));
  }
  b.partial_floats = pf;
  b.partial = f(static_cast<i64>(pf));
  b.logits = f(kLogitRows * hp.n_vocab);
  return total;
}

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

// Telemetry buffer of one stage (rows of a fixed-shape chunk, plus the
// stage-boundary stamps), mirrored to pinned host memory after each group.
namespace tel = telemetry;
struct TelLayout {
  int rows = 0;
  std::size_t ids = 0, gate = 0, rent = 0, resid = 0, delta = 0, aent = 0, stamps = 0, total = 0;
};
constexpr int kStamps = 10;  // prefix 0-1, core 2 + one per pass 3-5, suffix 6-7, head 8-9

TelLayout tel_layout(int rows) {
  TelLayout L;
  L.rows = rows;
  std::size_t o = 0;
  auto take = [&](std::size_t n) {
    const std::size_t at = o;
    o += Arena::round_up(n);
    return at;
  };
  const auto R = sz(rows);
  L.ids = take(R * tel::kVisits * tel::kExpertsUsed);
  L.gate = take(R * tel::kVisits * tel::kExpertsUsed * 2);
  L.rent = take(R * tel::kVisits * 2);
  L.resid = take(R * tel::kVisits * 4);
  L.delta = take(R * tel::kLoopDeltas * tel::kCoreLayers * 4);
  L.aent = take(R * tel::kGlobalVisits * tel::kHeads * 2);
  L.stamps = take(kStamps * 8);
  L.total = o;
  return L;
}

// Segments of the forward pass, in order.
enum Seg { kPrefix = 0, kCore = 1, kSuffix = 2, kHead = 3, kNumSegs = 4 };

// A depth-mixing block: its copy on each stage (nullptr if not there).
struct LBlock {
  std::array<const float*, kMaxStages> on{};
};

// One device's share of the forward pass.
struct Stage {
  int idx = 0;
  int device = 0;
  const CudaModel* model = nullptr;
  cuda::Stream stream;
  Bufs b;
  cuda::DeviceBuffer scratch_buf;
  std::size_t scratch_bytes = 0;

  // KV caches and convolution state of the slots this stage runs.
  std::vector<int> local;              // global slot -> local index, -1 if not here
  std::vector<cuda::KvBlocks> caches;  // by local index
  std::vector<float*> conv;            // by local index
  cuda::DeviceBuffer kv_dev, kv_tables, conv_buf;
  cuda::PinnedBuffer kv_host;
  std::size_t kv_dev_bytes = 0, kv_host_bytes = 0;

  cuda::DeviceBuffer expert_stage;  // one host-resident layer's experts during prefill

  // T3: experts of host-resident layers executed on the CPU (Options::t3_pool).
  struct T3Call {
    const HParams* hp = nullptr;
    const LayerWeights* L = nullptr;
    cpu::ThreadPool* pool = nullptr;
    CpuMoe* moe = nullptr;
    std::exception_ptr* error = nullptr;
    i64 T = 0;
    float* h = nullptr;  // pinned: [T][E] MoE input
    int* sel = nullptr;  // pinned: [T][KU]
    float* wsel = nullptr;
    float* out = nullptr;  // pinned: [T][E] weighted expert sum
  };
  cuda::PinnedBuffer t3_buf;
  std::vector<LayerWeights> t3_layers;  // host layers, experts read from the pinned copies
  std::unique_ptr<CpuMoe> t3_moe;
  // Per chunk length, per visit. A captured graph holds pointers to its
  // calls, so a call is only ever used for one T (a shared one would replay
  // with the T of whichever chunk ran last). Vectors never resize once made.
  T3Call t3_proto;
  std::map<i64, std::vector<T3Call>> t3_calls;
  T3Call& t3_call(i64 T, int visit, int n_visits) {
    auto& v = t3_calls[T];
    if (v.empty()) v.assign(static_cast<std::size_t>(n_visits), t3_proto);
    return v[static_cast<std::size_t>(visit)];
  }
  std::exception_ptr t3_error;
  cuda::PinnedBuffer embed;         // embeddings of one chunk (prefix stage)
  cuda::Event embed_free;
  cuda::DeviceBuffer pos_dev;
  cuda::PinnedBuffer pos_host;
  cuda::PinnedBuffer logits_host;  // single-token logits row (head stage)
  cuda::DeviceBuffer top_dev;      // top-k ids and log-probs (head stage)
  cuda::PinnedBuffer top_host;
  cuda::DeviceBuffer tel;  // telemetry of the chunk (TelLayout)
  cuda::PinnedBuffer tel_host;
  cuda::DeviceBuffer prev_pass;      // Tier B: core-layer outputs of the previous pass
  std::int64_t clock_offset_ns = 0;  // global timer minus host steady clock
  cuda::DeviceBuffer feat;           // drafter features of the chunk [T][n_feat][E]
  cuda::DeviceBuffer conv_hist;      // convolution input windows (verify chunks)
  cuda::PinnedBuffer hop_out;        // outgoing hand-off staging
  cuda::Event hop_ready;             // recorded after the outgoing hand-off is in hop_out
  cuda::Event in_done;               // pipelined prefill: incoming hand-off read from the sender
  cuda::Event done;                  // recorded after this stage's last group of a chunk

  std::vector<cuda::Event> ev_start, ev_end;  // per visit, for profiling

  int pool_next = 0;
  // Captured graphs, one per group, by shape: full-logits steps, top-k steps
  // and verify chunks of each length (see graph_key). k is baked into the
  // top-k shapes.
  struct Graphs {
    int top_k = 0;
    std::vector<cudaGraph_t> graph;
    std::vector<cudaGraphExec_t> exec;
  };
  std::map<int, Graphs> graphs;

  void drop_graphs() {
    for (auto& [key, gs] : graphs) {
      for (auto& e : gs.exec) {
        if (e) (void)cudaGraphExecDestroy(e);
      }
      for (auto& g : gs.graph) {
        if (g) (void)cudaGraphDestroy(g);
      }
    }
    graphs.clear();
  }

  ~Stage() { drop_graphs(); }
};

// Graph shape key: 0 full-logits step, 1 top-k step, 1 + T verify chunk;
// times four, plus telemetry (2) and Tier B (1).
// Host node of a T3 layer visit: runs on a CUDA driver thread once the MoE
// input and routing are in pinned memory; the stream waits for it.
void CUDART_CB run_t3(void* p) {
  auto& c = *static_cast<Stage::T3Call*>(p);
  thread_local const cpu::ThreadPool* pinned_for = nullptr;
  if (pinned_for != c.pool) {
    c.pool->pin_caller();
    pinned_for = c.pool;
  }
  try {
    std::fill(c.out, c.out + c.T * c.hp->n_embd, 0.0f);
    c.moe->apply(*c.pool, *c.hp, *c.L, c.h, c.T, c.sel, c.wsel, c.out);
  } catch (...) {
    if (!*c.error) *c.error = std::current_exception();
  }
}

int graph_key(i64 T, bool verifying, int top_k, bool tel_on, bool tier_b) {
  const int base = verifying ? 1 + static_cast<int>(T) : (top_k > 0 ? 1 : 0);
  return 4 * base + (tel_on ? 2 : 0) + (tier_b ? 1 : 0);
}

}  // namespace

struct CudaSession::Impl {
  kv::Layout layout;
  std::vector<std::unique_ptr<Stage>> stages;
  std::array<int, kNumSegs> seg_stage{};  // which stage runs each segment
  // Groups: maximal runs of consecutive segments on one stage.
  std::vector<std::pair<int, int>> groups;  // [first segment, end segment)
  std::vector<float> visit_ms;
  std::array<std::size_t, 2> hop_bytes{};  // per token, last chunk
  int hist_len = 0;                        // convolution history per channel
  TelLayout tl;
  std::vector<int> global_of_visit;  // visit -> global-attention visit index, or -1
  int t2_layers = 0;                 // layers whose experts are in host memory
  int kv_host_blocks = 0;
};

std::size_t CudaSession::reserve_margin() noexcept { return kReserveMargin; }

std::size_t CudaSession::staging_bytes(const Model& m) {
  std::size_t mx = 0;
  for (auto b : CudaModel::expert_bytes(m)) mx = std::max(mx, b);
  return mx + 2 * 256;
}

std::vector<int> CudaSession::prefix_slots(const HParams& hp) {
  std::vector<int> s;
  for (int i = 0; i < hp.loop_start; ++i) s.push_back(i);
  return s;
}

std::vector<int> CudaSession::core_slots(const HParams& hp) {
  std::vector<int> s;
  for (int i = hp.loop_start; i < hp.loop_end; ++i) s.push_back(i);
  for (int i = hp.n_layer; i < hp.n_slots(); ++i) s.push_back(i);
  return s;
}

std::vector<int> CudaSession::suffix_slots(const HParams& hp) {
  std::vector<int> s;
  for (int i = hp.loop_end; i < hp.n_layer; ++i) s.push_back(i);
  return s;
}

std::size_t CudaSession::scratch_bytes_for(const HParams& hp, const Options& o) {
  Bufs b;
  std::size_t n = carve(hp, o.ubatch, o.max_ctx, nullptr, b);
  // Drafter features, and convolution history for verify chunks (upper
  // bound: every slot on this device).
  n += sz(i64{o.ubatch} * hp.n_embd) * o.feature_visits.size() * 4;
  if (o.verify_max > 0)
    n += sz(hp.n_conv_channels()) * sz(hp.n_slots()) * sz(hp.n_conv - 1 + o.verify_max) * 4;
  if (o.telemetry) {
    const int rows = std::max(1, o.verify_max);
    n += tel_layout(rows).total + sz(hp.loop_len()) * sz(rows) * sz(hp.n_embd) * 4;
  }
  return n;
}

std::size_t CudaSession::device_reserve(const Model& m, const Options& o, bool host_experts) {
  const auto& hp = m.hp;
  const std::size_t conv = sz(i64{hp.n_conv_channels()} * (hp.n_conv - 1)) * sz(hp.n_slots()) * 4;
  return kv::make_layout(layout_params(m, o)).total_bytes() + conv + scratch_bytes_for(hp, o) +
         (host_experts && !o.t3_only() ? staging_bytes(m) : 0) + kReserveMargin;
}

CudaSession::CudaSession(const CudaModel& model, Options options)
    : host_(model.host), opt_(std::move(options)), impl_(std::make_unique<Impl>()) {
  init({&model, &model, &model, &model});
}

CudaSession::CudaSession(const CudaModel& edge, const CudaModel& core, Options options,
                         bool head_on_core)
    : host_(edge.host), opt_(std::move(options)), impl_(std::make_unique<Impl>()) {
  if (&edge.host != &core.host) throw std::invalid_argument("models of different files");
  init({&edge, &core, &edge, head_on_core ? &core : &edge});
}

void CudaSession::init(std::vector<const CudaModel*> seg_models) {
  const auto& hp = host_.hp;
  if (opt_.ubatch <= 0 || opt_.max_ctx <= 0 || opt_.kv_block_rows <= 0)
    throw std::invalid_argument("bad session options");
  if (opt_.verify_max < 0 || opt_.verify_max > std::min<i64>(kLogitRows, opt_.ubatch))
    throw std::invalid_argument("verify_max out of range");
  for (int v : opt_.feature_visits) {
    if (v < 0 || v > hp.n_slots()) throw std::invalid_argument("feature visit out of range");
  }
  auto& I = *impl_;

  // Stages: one per distinct model, in order of first use.
  for (int sgm = 0; sgm < kNumSegs; ++sgm) {
    const CudaModel* m = seg_models[sz(sgm)];
    int found = -1;
    for (const auto& st : I.stages) {
      if (st->model == m) found = st->idx;
    }
    if (found < 0) {
      if (static_cast<int>(I.stages.size()) == kMaxStages)
        throw std::logic_error("too many stages");
      auto st = std::make_unique<Stage>();
      st->idx = static_cast<int>(I.stages.size());
      st->model = m;
      st->device = m->device;
      found = st->idx;
      I.stages.push_back(std::move(st));
    }
    I.seg_stage[sz(sgm)] = found;
  }
  for (int sgm = 0; sgm < kNumSegs;) {
    int e = sgm + 1;
    while (e < kNumSegs && I.seg_stage[sz(e)] == I.seg_stage[sz(sgm)]) ++e;
    I.groups.emplace_back(sgm, e);
    sgm = e;
  }

  // Every stage must hold the layers of its segments.
  auto check = [&](int sgm, int l0, int l1) {
    const auto& st = *I.stages[sz(I.seg_stage[sz(sgm)])];
    for (int l = l0; l < l1; ++l) {
      if (!st.model->serves(l)) {
        throw std::invalid_argument("device " + std::to_string(st.device) + " lacks layer " +
                                    std::to_string(l));
      }
    }
  };
  check(kPrefix, 0, hp.loop_start);
  check(kCore, hp.loop_start, hp.loop_end);
  check(kSuffix, hp.loop_end, hp.n_layer);
  if (!I.stages[sz(I.seg_stage[kHead])]->model->has_head())
    throw std::invalid_argument("head stage lacks the output head");

  I.layout = kv::make_layout(layout_params(host_, opt_));
  if (opt_.telemetry) {
    if (hp.n_slots() != tel::kVisits || hp.n_expert_used != tel::kExpertsUsed ||
        hp.loop_len() != tel::kCoreLayers || hp.loop_passes - 1 != tel::kLoopDeltas ||
        hp.n_head != tel::kHeads || hp.n_expert > 256)
      throw std::invalid_argument("telemetry frame does not fit this model");
    I.tl = tel_layout(std::max(1, opt_.verify_max));
    // Visit order: prefix, three passes over the core, suffix.
    std::vector<int> layer_of_visit;
    for (int l = 0; l < hp.loop_start; ++l) layer_of_visit.push_back(l);
    for (int p = 0; p < hp.loop_passes; ++p)
      for (int l = hp.loop_start; l < hp.loop_end; ++l) layer_of_visit.push_back(l);
    for (int l = hp.loop_end; l < hp.n_layer; ++l) layer_of_visit.push_back(l);
    int g = 0;
    for (int l : layer_of_visit) I.global_of_visit.push_back(hp.is_swa[sz(l)] ? -1 : g++);
    if (g != tel::kGlobalVisits) throw std::invalid_argument("telemetry: global visits");
    for (int n : opt_.kv_host_blocks) I.kv_host_blocks += n;
  }
  if (!opt_.kv_host_blocks.empty() && opt_.kv_host_blocks.size() != I.layout.caches.size())
    throw std::invalid_argument("kv_host_blocks: one entry per cache slot");

  std::vector<int> slot_seg(sz(hp.n_slots()));
  for (int s : prefix_slots(hp)) slot_seg[sz(s)] = kPrefix;
  for (int s : core_slots(hp)) slot_seg[sz(s)] = kCore;
  for (int s : suffix_slots(hp)) slot_seg[sz(s)] = kSuffix;

  const std::size_t conv_floats = sz(i64{hp.n_conv_channels()} * (hp.n_conv - 1));
  for (auto& stp : I.stages) {
    Stage& st = *stp;
    cuda::DeviceGuard guard(st.device);
    st.stream = cuda::Stream(st.device);

    // KV caches: global caches in blocks of kv_block_rows, local rings as one block.
    st.local.assign(sz(hp.n_slots()), -1);
    struct Need {
      int slot;
      int block_rows, n_blocks, n_host;
      std::size_t block_bytes;
    };
    std::vector<Need> needs;
    std::size_t dev_bytes = 0, host_bytes = 0, n_tables = 0;
    for (const auto& c : I.layout.caches) {
      if (I.seg_stage[sz(slot_seg[sz(c.slot)])] != st.idx) continue;
      Need n;
      n.slot = c.slot;
      n.block_rows = c.swa ? static_cast<int>(c.cap)
                           : static_cast<int>(std::min<i64>(c.cap, opt_.kv_block_rows));
      n.n_blocks = static_cast<int>((c.cap + n.block_rows - 1) / n.block_rows);
      n.n_host = opt_.kv_host_blocks.empty() || c.swa
                     ? 0
                     : std::min(opt_.kv_host_blocks[sz(c.slot)], n.n_blocks);
      n.block_bytes = Arena::round_up(sz(n.block_rows) * kv::row_bytes(c.storage, c.n_values));
      dev_bytes += 2 * n.block_bytes * sz(n.n_blocks - n.n_host);
      host_bytes += 2 * n.block_bytes * sz(n.n_host);
      n_tables += 2 * sz(n.n_blocks);
      st.local[sz(c.slot)] = static_cast<int>(needs.size());
      needs.push_back(n);
    }
    st.kv_dev = cuda::DeviceBuffer(st.device, dev_bytes);
    if (host_bytes) st.kv_host = cuda::PinnedBuffer(host_bytes);
    st.kv_tables =
        cuda::DeviceBuffer(st.device, std::max<std::size_t>(1, n_tables) * sizeof(void*));
    st.kv_dev_bytes = dev_bytes;
    st.kv_host_bytes = host_bytes;
    Arena dev(st.kv_dev.data(), st.kv_dev.size()), hst(st.kv_host.data(), st.kv_host.size());
    std::vector<void*> tables;
    for (const auto& n : needs) {
      const auto& c = I.layout.caches[sz(n.slot)];
      cuda::KvBlocks kb;
      kb.block_rows = n.block_rows;
      kb.cap = c.cap;
      kb.type = kv_type(c.storage);
      const std::size_t k_at = tables.size();
      for (int bi = 0; bi < n.n_blocks; ++bi)
        tables.push_back(bi < n.n_host ? hst.alloc(n.block_bytes) : dev.alloc(n.block_bytes));
      const std::size_t v_at = tables.size();
      for (int bi = 0; bi < n.n_blocks; ++bi)
        tables.push_back(bi < n.n_host ? hst.alloc(n.block_bytes) : dev.alloc(n.block_bytes));
      kb.k = st.kv_tables.as<void*>() + k_at;
      kb.v = st.kv_tables.as<void*>() + v_at;
      st.caches.push_back(kb);
    }
    if (!tables.empty()) {
      DOLI_CUDA_CHECK(cudaMemcpy(st.kv_tables.data(), tables.data(), tables.size() * sizeof(void*),
                                 cudaMemcpyHostToDevice));
    }

    // Convolution state.
    st.conv_buf = cuda::DeviceBuffer(
        st.device, std::max<std::size_t>(1, conv_floats * needs.size()) * sizeof(float));
    DOLI_CUDA_CHECK(cudaMemset(st.conv_buf.data(), 0, st.conv_buf.size()));
    for (std::size_t i = 0; i < needs.size(); ++i)
      st.conv.push_back(st.conv_buf.as<float>() + i * conv_floats);

    // Scratch.
    st.scratch_bytes = carve(hp, opt_.ubatch, opt_.max_ctx, nullptr, st.b);
    st.scratch_buf = cuda::DeviceBuffer(st.device, st.scratch_bytes);
    Arena sa(st.scratch_buf.data(), st.scratch_buf.size());
    carve(hp, opt_.ubatch, opt_.max_ctx, &sa, st.b);

    bool any_host = false;
    for (const auto& L : st.model->layers) any_host |= L.present && L.experts_on_host;
    if (any_host && !opt_.t3_only()) {
      st.expert_stage = cuda::DeviceBuffer(st.device, staging_bytes(host_));
    }
    const i64 t3_rows = std::min<i64>(opt_.ubatch, opt_.stage_min_tokens - 1);
    if (any_host && opt_.t3_pool && t3_rows > 0) {
      const i64 E = hp.n_embd, KU = hp.n_expert_used;
      const std::size_t rows = sz(t3_rows);
      st.t3_buf = cuda::PinnedBuffer(rows * sz(2 * E) * sizeof(float) +
                                     rows * sz(KU) * (sizeof(int) + sizeof(float)));
      float* h = st.t3_buf.as<float>();
      float* out = h + rows * sz(E);
      int* sel = reinterpret_cast<int*>(out + rows * sz(E));
      float* wsel = reinterpret_cast<float*>(sel + rows * sz(KU));
      st.t3_layers = host_.layers;
      for (std::size_t il = 0; il < st.t3_layers.size(); ++il) {
        const auto& D = st.model->layers[il];
        if (!D.present || !D.experts_on_host) continue;
        // Mapped pinned memory: the device pointer is the host pointer (UVA).
        st.t3_layers[il].gate_up_exps.data = static_cast<const std::byte*>(D.gate_up_exps.data);
        st.t3_layers[il].down_exps.data = static_cast<const std::byte*>(D.down_exps.data);
      }
      st.t3_moe = std::make_unique<CpuMoe>();
      auto& c = st.t3_proto;
      c.hp = &host_.hp;
      c.pool = opt_.t3_pool;
      c.moe = st.t3_moe.get();
      c.error = &st.t3_error;
      c.h = h;
      c.sel = sel;
      c.wsel = wsel;
      c.out = out;
    }
    if (I.seg_stage[kPrefix] == st.idx) {
      st.embed = cuda::PinnedBuffer(sz(i64{opt_.ubatch} * hp.n_embd) * sizeof(float));
      st.embed_free = cuda::Event(st.device);
      st.embed_free.record(st.stream.get());
    }
    if (I.seg_stage[kHead] == st.idx) {
      st.logits_host = cuda::PinnedBuffer(sz(hp.n_vocab) * sizeof(float));
      st.top_dev =
          cuda::DeviceBuffer(st.device, sz(kLogitRows) * 2 * cuda::kMaxTopK * sizeof(float));
      st.top_host = cuda::PinnedBuffer(sz(kLogitRows) * 2 * cuda::kMaxTopK * sizeof(float));
    }
    st.pos_dev = cuda::DeviceBuffer(st.device, sizeof(i64));
    st.pos_host = cuda::PinnedBuffer(sizeof(i64));
    st.done = cuda::Event(st.device);
    st.done.record(st.stream.get());
    if (opt_.telemetry) {
      st.tel = cuda::DeviceBuffer(st.device, I.tl.total);
      DOLI_CUDA_CHECK(cudaMemset(st.tel.data(), 0, I.tl.total));
      st.tel_host = cuda::PinnedBuffer(I.tl.total);
      if (I.seg_stage[kCore] == st.idx) {
        st.prev_pass = cuda::DeviceBuffer(
            st.device, sz(hp.loop_len()) * sz(I.tl.rows) * sz(hp.n_embd) * sizeof(float));
      }
      // Global timer vs host clock: the sample with the narrowest window.
      cuda::DeviceBuffer probe(st.device, 8);
      std::int64_t best = -1;
      for (int i = 0; i < 16; ++i) {
        const auto h0 = std::chrono::steady_clock::now();
        cuda::stamp(probe.as<std::uint64_t>(), st.stream.get());
        st.stream.synchronize();
        const auto h1 = std::chrono::steady_clock::now();
        std::uint64_t g = 0;
        DOLI_CUDA_CHECK(cudaMemcpy(&g, probe.data(), 8, cudaMemcpyDeviceToHost));
        const std::int64_t w =
            std::chrono::duration_cast<std::chrono::nanoseconds>(h1 - h0).count();
        if (best < 0 || w < best) {
          best = w;
          const auto mid = std::chrono::duration_cast<std::chrono::nanoseconds>(
                               (h0 + (h1 - h0) / 2).time_since_epoch())
                               .count();
          st.clock_offset_ns = static_cast<std::int64_t>(g) - mid;
        }
      }
      for (const auto& L : st.model->layers) I.t2_layers += L.present && L.experts_on_host ? 1 : 0;
    }
    const std::size_t n_feat = opt_.feature_visits.size();
    if (n_feat)
      st.feat = cuda::DeviceBuffer(st.device, sz(i64{opt_.ubatch} * hp.n_embd) * n_feat * 4);
    if (opt_.verify_max > 0) {
      I.hist_len = hp.n_conv - 1 + opt_.verify_max;
      st.conv_hist = cuda::DeviceBuffer(
          st.device, std::max<std::size_t>(1, sz(hp.n_conv_channels()) * needs.size()) *
                         sz(I.hist_len) * sizeof(float));
    }
    if (I.stages.size() > 1) {
      st.hop_out = cuda::PinnedBuffer(sz(i64{opt_.ubatch} * hp.n_embd) *
                                      (1 + kMaxHopBlocks + n_feat) * sizeof(float));
      st.hop_ready = cuda::Event(st.device);
      st.in_done = cuda::Event(st.device);
    }
  }
  set_profile_layers(opt_.profile_layers);
  tel_active_ = opt_.telemetry;
}

void CudaSession::set_telemetry(bool on) {
  if (on && !opt_.telemetry) throw std::logic_error("telemetry was not allocated (Options)");
  tel_active_ = on;
  if (!on) frames_.clear();
}

CudaSession::~CudaSession() = default;

std::size_t CudaSession::kv_bytes() const noexcept {
  std::size_t s = 0;
  for (const auto& st : impl_->stages) s += st->kv_dev_bytes;
  return s;
}
std::size_t CudaSession::kv_host_bytes() const noexcept {
  std::size_t s = 0;
  for (const auto& st : impl_->stages) s += st->kv_host_bytes;
  return s;
}
std::size_t CudaSession::scratch_bytes() const noexcept {
  std::size_t s = 0;
  for (const auto& st : impl_->stages) s += st->scratch_bytes;
  return s;
}
const kv::Layout& CudaSession::kv_layout() const noexcept { return impl_->layout; }
const std::vector<float>& CudaSession::last_visit_ms() const noexcept { return impl_->visit_ms; }
std::size_t CudaSession::hop_bytes_per_token(int direction) const noexcept {
  return impl_->hop_bytes[sz(direction & 1)];
}

void CudaSession::set_profile_layers(bool on) {
  opt_.profile_layers = on;
  if (!on) return;
  for (auto& st : impl_->stages) {
    if (!st->ev_start.empty()) continue;
    for (int i = 0; i < host_.hp.n_slots() + 1; ++i) {
      st->ev_start.emplace_back(st->device);
      st->ev_end.emplace_back(st->device);
    }
  }
}

void CudaSession::set_position_for_timing(std::int64_t n) {
  if (n < 0 || n >= opt_.max_ctx) throw std::out_of_range("set_position_for_timing");
  n_past_ = n;
}

CudaSession::TopK CudaSession::step(std::int32_t token, int k) {
  if (k < 1 || k > cuda::kMaxTopK) throw std::invalid_argument("step: k out of range");
  top_k_ = k;
  try {
    decode(std::span<const std::int32_t>(&token, 1));
  } catch (...) {
    top_k_ = 0;
    throw;
  }
  top_k_ = 0;
  return last_top_;
}

std::vector<CudaSession::TopK> CudaSession::verify(std::span<const std::int32_t> tokens, int k) {
  if (k < 1 || k > cuda::kMaxTopK) throw std::invalid_argument("verify: k out of range");
  if (tokens.empty() || static_cast<int>(tokens.size()) > opt_.verify_max)
    throw std::invalid_argument("verify: 1..verify_max tokens");
  top_k_ = k;
  verifying_ = true;
  const i64 p0 = n_past_;
  try {
    decode(tokens);
  } catch (...) {
    top_k_ = 0;
    verifying_ = false;
    throw;
  }
  top_k_ = 0;
  verifying_ = false;
  verify_p0_ = p0;
  verify_T_ = static_cast<int>(tokens.size());
  return last_rows_;
}

void CudaSession::commit(int n_keep) {
  if (verify_p0_ < 0) throw std::logic_error("commit: no verify() to commit");
  if (n_keep < 1 || n_keep > verify_T_) throw std::invalid_argument("commit: n_keep");
  if (n_keep < verify_T_) {
    for (auto& st : impl_->stages) {
      cuda::DeviceGuard guard(st->device);
      cuda::conv_rollback(
          st->conv_buf.as<float>(), st->conv_hist.as<float>(),
          static_cast<i64>(host_.hp.n_conv_channels()) * static_cast<i64>(st->conv.size()),
          host_.hp.n_conv, impl_->hist_len, n_keep, st->stream.get());
    }
  }
  n_past_ = verify_p0_ + n_keep;
  verify_p0_ = -1;
  if (frames_.size() > static_cast<std::size_t>(n_keep))
    frames_.resize(static_cast<std::size_t>(n_keep));
}

const float* CudaSession::features() const noexcept {
  const auto& st = *impl_->stages[sz(impl_->seg_stage[kHead])];
  return st.feat.as<float>();
}
cudaStream_t CudaSession::head_stream() const noexcept {
  return impl_->stages[sz(impl_->seg_stage[kHead])]->stream.get();
}
int CudaSession::head_device() const noexcept {
  return impl_->stages[sz(impl_->seg_stage[kHead])]->device;
}

void CudaSession::reset() {
  verify_p0_ = -1;
  n_past_ = 0;
  for (auto& st : impl_->stages) {
    cuda::DeviceGuard guard(st->device);
    DOLI_CUDA_CHECK(cudaMemsetAsync(st->conv_buf.data(), 0, st->conv_buf.size(), st->stream.get()));
    st->stream.synchronize();
  }
}

// ---------------------------------------------------------------------------
// Forward pass
// ---------------------------------------------------------------------------

std::vector<float> CudaSession::decode(std::span<const std::int32_t> tokens, bool all_logits) {
  const Model& hm = host_;
  const auto& hp = hm.hp;
  const i64 E = hp.n_embd;
  std::vector<float> logits;
  if (tokens.empty()) return logits;
  if (!verifying_) verify_p0_ = -1;  // a later forward pass ends the commit window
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
  const i64 Hq = i64{hp.n_head} * hp.head_dim, Hkv = hp.n_embd_kv(), D = hp.head_dim;
  const i64 NE = hp.n_expert, KU = hp.n_expert_used, FF = hp.n_ff_exp;
  const int K = hp.n_conv;
  const i64 Hc = K - 1;
  const bool prof = opt_.profile_layers;

  // Telemetry of the (single) fixed-shape chunk, turned into frames once the
  // pass is done.
  bool tel_chunk = false, tel_b = false;
  i64 tel_p0 = 0;
  double tel_ms = 0;
  auto build_frames = [&](i64 p0, bool tier_b, double ms) {
    const i64 T = static_cast<i64>(tokens.size());
    auto host = [&](int seg) -> const char* {
      return I.stages[sz(I.seg_stage[sz(seg)])]->tel_host.as<char>();
    };
    const int core0 = hp.loop_start, core_end = hp.loop_start + hp.loop_passes * hp.loop_len();
    auto seg_of_visit = [&](int v) { return v < core0 ? kPrefix : v < core_end ? kCore : kSuffix; };
    auto stamp = [&](int seg, int i) {
      const auto* st = I.stages[sz(I.seg_stage[sz(seg)])].get();
      const auto g =
          reinterpret_cast<const std::uint64_t*>(st->tel_host.as<char>() + I.tl.stamps)[i];
      return static_cast<double>(static_cast<std::int64_t>(g) - st->clock_offset_ns);
    };
    const double ms_per_ns = 1e-6;
    float stage_ms[tel::kNumStages] = {};
    stage_ms[tel::kPrefix] =
        static_cast<float>((stamp(kPrefix, 1) - stamp(kPrefix, 0)) * ms_per_ns);
    stage_ms[tel::kPass1] = static_cast<float>((stamp(kCore, 3) - stamp(kCore, 2)) * ms_per_ns);
    stage_ms[tel::kPass2] = static_cast<float>((stamp(kCore, 4) - stamp(kCore, 3)) * ms_per_ns);
    stage_ms[tel::kPass3] = static_cast<float>((stamp(kCore, 5) - stamp(kCore, 4)) * ms_per_ns);
    stage_ms[tel::kSuffix] =
        static_cast<float>((stamp(kSuffix, 7) - stamp(kSuffix, 6)) * ms_per_ns);
    stage_ms[tel::kHead] = static_cast<float>((stamp(kHead, 9) - stamp(kHead, 8)) * ms_per_ns);
    float hop[2] = {};
    if (I.seg_stage[kPrefix] != I.seg_stage[kCore])
      hop[0] = static_cast<float>((stamp(kCore, 2) - stamp(kPrefix, 1)) * ms_per_ns);
    if (I.seg_stage[kCore] != I.seg_stage[kSuffix])
      hop[1] = static_cast<float>((stamp(kSuffix, 6) - stamp(kCore, 5)) * ms_per_ns);

    frames_.assign(sz(T), tel::TokenFrame{});
    for (i64 r = 0; r < T; ++r) {
      auto& f = frames_[sz(r)];
      f.magic = tel::kFrameMagic;
      f.version = tel::kFrameVersion;
      f.flags = tier_b ? tel::kTierB : 0;
      f.pos = p0 + r;
      f.token = tokens[sz(r)];
      f.next = -1;
      f.t2_layers = static_cast<std::uint8_t>(I.t2_layers);
      f.kv_host_blocks = static_cast<std::uint16_t>(I.kv_host_blocks);
      std::copy(stage_ms, stage_ms + tel::kNumStages, f.stage_ms);
      f.hop_ms[0] = hop[0];
      f.hop_ms[1] = hop[1];
      f.round_ms = static_cast<float>(ms);
      f.kv_rows = p0 + r + 1;
      for (int v = 0; v < tel::kVisits; ++v) {
        const char* h = host(seg_of_visit(v));
        const std::size_t vk = (sz(r) * tel::kVisits + sz(v)) * tel::kExpertsUsed;
        std::memcpy(f.expert[v], h + I.tl.ids + vk, tel::kExpertsUsed);
        std::memcpy(f.gate[v], h + I.tl.gate + vk * 2, tel::kExpertsUsed * 2);
        std::memcpy(&f.router_entropy[v], h + I.tl.rent + (sz(r) * tel::kVisits + sz(v)) * 2, 2);
        if (tier_b) {
          std::memcpy(&f.resid_norm[v], h + I.tl.resid + (sz(r) * tel::kVisits + sz(v)) * 4, 4);
          const int gv = I.global_of_visit[sz(v)];
          if (gv >= 0) {
            std::memcpy(f.attn_entropy[gv],
                        h + I.tl.aent + ((sz(r) * tel::kGlobalVisits + sz(gv)) * tel::kHeads) * 2,
                        tel::kHeads * 2);
          }
        }
      }
      if (tier_b) {
        std::memcpy(f.loop_delta,
                    host(kCore) + I.tl.delta + sz(r) * tel::kLoopDeltas * tel::kCoreLayers * 4,
                    sizeof f.loop_delta);
      }
    }
  };

  // Pipelined prefill (two devices, prefix/suffix on one, core on the other):
  // the edge device runs chunk k+1's prefix before chunk k's suffix, so the
  // core device goes from one chunk to the next without waiting for the
  // suffix and the next prefix. Each group starts from an empty block pool
  // on its device (blocks and drafter features it held before come back
  // with the hand-off), and a sender's hand-off buffer is rewritten only
  // after the receiver read it.
  // Results are identical to the sequential schedule.
  const std::size_t n_chunks = (tokens.size() + sz(opt_.ubatch) - 1) / sz(opt_.ubatch);
  const bool pipe = n_chunks > 1 && !verifying_ && !prof && !visit_hook_ && I.groups.size() == 3 &&
                    I.seg_stage[kPrefix] == I.seg_stage[kSuffix] &&
                    I.seg_stage[kPrefix] != I.seg_stage[kCore] &&
                    I.seg_stage[kHead] == I.seg_stage[kSuffix];
  const i64 past0 = n_past_;

  auto chunk = [&](std::size_t off) -> ChunkTask {
    const i64 T = static_cast<i64>(std::min(tokens.size() - off, sz(opt_.ubatch)));
    const i64 p0 = past0 + static_cast<i64>(off);
    const bool last_chunk = off + sz(T) == tokens.size();
    // A single-token step reads its position from device memory and splits
    // attention for max_ctx keys, so its launches do not depend on the
    // position and each group can be replayed as a graph.
    const bool step = T == 1 && !verifying_ && !pipe;
    // Fixed-shape chunks (single steps, verify chunks) read their position
    // from device memory and split attention for max_ctx keys, so their
    // launches do not depend on the position and can be replayed as graphs.
    const bool fixed_shape = step || verifying_;
    const bool use_graphs = fixed_shape && opt_.cuda_graphs && !prof && !visit_hook_;
    // Telemetry: generated rows only (single steps and verify chunks).
    const bool tel_on = tel_active_ && fixed_shape && T <= I.tl.rows;
    const bool tier_b = tel_on && opt_.tier_b_every > 0 && since_tier_b_ + T >= opt_.tier_b_every;
    if (tel_on) since_tier_b_ = tier_b ? 0 : since_tier_b_ + static_cast<int>(T);
    const auto chunk_t0 = std::chrono::steady_clock::now();
    tel_chunk = tel_on;
    tel_b = tier_b;
    tel_p0 = p0;

    // --- Host-side inputs ------------------------------------------------------
    Stage& first = *I.stages[sz(I.seg_stage[kPrefix])];
    {
      cuda::DeviceGuard guard(first.device);
      DOLI_CUDA_CHECK(cudaEventSynchronize(first.embed_free.get()));
    }
    float* emb = first.embed.as<float>();
    for (i64 t = 0; t < T; ++t) {
      if (const float* row = input_row(static_cast<i64>(off) + t)) {
        std::memcpy(emb + t * E, row, sz(E) * sizeof(float));  // raw: no norm
        continue;
      }
      const auto id = tokens[off + sz(t)];
      cpu::dequantize_row(hm.token_embd.type, hm.token_embd.row(id), emb + t * E, E);
      cpu::rms_norm(emb + t * E, hm.token_embd_norm, emb + t * E, E, hp.rms_eps);
    }
    // Each stage's previous chunk must have read its pos_host before it
    // changes. Prefill chunks do not read it (pipelined: not written).
    if (!pipe) {
      for (auto& st : I.stages) {
        cuda::DeviceGuard guard(st->device);
        DOLI_CUDA_CHECK(cudaEventSynchronize(st->done.get()));
        *st->pos_host.as<i64>() = p0;
      }
    }

    // --- Flow state across groups (host-side bookkeeping) -----------------------
    int cur = -1;                  // stage holding x
    float* x = nullptr;            // on stage cur
    float* attn_out = nullptr;     // scratch on stage cur
    std::vector<LBlock> blocks;    // depth-mixing blocks of this chunk
    std::vector<std::size_t> ids;  // current block list (indices into `blocks`)
    struct Hop {
      int from = -1;
      std::vector<std::size_t> blocks;  // logical blocks after x in hop_out
      std::vector<int> feats;           // drafter features after the blocks
    } hop;
    int visit = 0;
    if (!pipe) {
      for (auto& st : I.stages) st->pool_next = 0;
    }
    const int n_feat = static_cast<int>(opt_.feature_visits.size());
    std::vector<int> feat_stage(sz(n_feat), -1);  // stage holding each feature this chunk
    auto feature_of = [&](int v) {
      for (int f = 0; f < n_feat; ++f) {
        if (opt_.feature_visits[sz(f)] == v) return f;
      }
      return -1;
    };
    // Copies rows [T][E] (stride src_stride) into feature column f on the current stage.
    auto capture = [&](int f, const float* src) {
      Stage& st = *I.stages[sz(cur)];
      DOLI_CUDA_CHECK(cudaMemcpy2DAsync(st.feat.as<float>() + sz(f) * sz(E), sz(n_feat) * sz(E) * 4,
                                        src, sz(E) * 4, sz(E) * 4, sz(T), cudaMemcpyDeviceToDevice,
                                        st.stream.get()));
      feat_stage[sz(f)] = cur;
    };
    const int head_idx = I.seg_stage[kHead];
    cuda::AttnParams last_attn;  // of the latest visit (visit hook)
    // Telemetry pointers on the current stage.
    auto tel_at = [&](std::size_t at) {
      return static_cast<char*>(I.stages[sz(cur)]->tel.data()) + at;
    };
    auto stamp_at = [&](int i) {
      if (!tel_on) return;
      cuda::stamp(reinterpret_cast<std::uint64_t*>(tel_at(I.tl.stamps)) + i,
                  I.stages[sz(cur)]->stream.get());
    };

    auto S = [&]() -> Stage& { return *I.stages[sz(cur)]; };
    auto mark = [&](std::vector<cuda::Event>& evs, int v) {
      if (prof) evs[sz(v)].record(S().stream.get());
    };
    auto normalize_into = [&](const float* src, float* dst) {
      cuda::rms_norm(src, E, nullptr, dst, E, T, E, kMixEps, S().stream.get());
    };
    auto pool_alloc = [&]() -> float* {
      Stage& st = S();
      if (st.pool_next >= kBlockPool) throw std::logic_error("block pool exhausted");
      return st.b.blocks[st.pool_next++];
    };
    auto new_block = [&](const float* src) -> std::size_t {
      float* dst = pool_alloc();
      normalize_into(src, dst);
      LBlock lb;
      lb.on[sz(cur)] = dst;
      blocks.push_back(lb);
      return blocks.size() - 1;
    };
    auto mix = [&](const std::vector<std::size_t>& list, const float* cur_state, const float* query,
                   int n_q, float* out) {
      cuda::MixStates ms;
      if (list.size() + 1 > static_cast<std::size_t>(cuda::kMaxMixStates))
        throw std::logic_error("too many mix states");
      for (auto it = list.rbegin(); it != list.rend(); ++it) {
        const float* p = blocks[*it].on[sz(cur)];
        if (!p) throw std::logic_error("block not on this device");
        ms.p[ms.n++] = p;
      }
      ms.p[ms.n++] = cur_state;
      cuda::depth_mix(ms, T, E, query, n_q, out, S().stream.get());
    };
    auto copy = [&](float* dst, const float* src, i64 n) {
      DOLI_CUDA_CHECK(
          cudaMemcpyAsync(dst, src, sz(n) * 4, cudaMemcpyDeviceToDevice, S().stream.get()));
    };
    auto control = [&](float* cur_x, i64 cur_stride, const float* msg, const CudaLoop& lw, int c) {
      Bufs& b = S().b;
      const cudaStream_t s = S().stream.get();
      const auto ci = sz(c);
      if (cuda::loop_control_fusable(lw.ctrl_down[ci], lw.ctrl_gain[ci], lw.ctrl_forget[ci], T, E,
                                     cur_x, cur_stride, msg, 4 * E)) {
        cuda::loop_control(cur_x, cur_stride, msg, 4 * E, lw.ctrl_down[ci], lw.ctrl_gain[ci],
                           lw.ctrl_forget[ci], T, E, kMixEps, b.dctl, s);
        return;
      }
      cuda::rms_norm(cur_x, cur_stride, nullptr, b.g, 2 * E, T, E, kMixEps, s);
      cuda::rms_norm(msg, 4 * E, nullptr, b.g + E, 2 * E, T, E, kMixEps, s);
      cuda::mat_mul(lw.ctrl_down[ci], b.g, T, 2 * E, b.dctl, hp.gate_rank, s);
      cuda::mat_mul(lw.ctrl_gain[ci], b.dctl, T, hp.gate_rank, b.gain, E, s);
      cuda::mat_mul(lw.ctrl_forget[ci], b.dctl, T, hp.gate_rank, b.forget, E, s);
      cuda::control_update(cur_x, cur_stride, msg, 4 * E, b.gain, b.forget, T, E, s);
    };

    // --- One layer evaluation on the current stage ------------------------------
    auto layer = [&](int slot, int ip, const float* msgs, const CudaLoop* lw) {
      Stage& st = S();
      Bufs& b = st.b;
      const cudaStream_t s = st.stream.get();
      const i64* pos_dev = fixed_shape ? st.pos_dev.as<i64>() : nullptr;
      const int il = hm.slot_layer(slot);
      const auto& L = st.model->layers[sz(il)];
      const int li = st.local[sz(slot)];
      if (li < 0) throw std::logic_error("cache slot not on this device");
      const cuda::KvBlocks& cache = st.caches[sz(li)];
      float* conv_state = st.conv[sz(li)];
      float* hist =
          verifying_ ? st.conv_hist.as<float>() + sz(li) * sz(hp.n_conv_channels()) * sz(I.hist_len)
                     : nullptr;
      const int hl = I.hist_len;
      auto hist_at = [&](i64 ch0) { return hist ? hist + sz(ch0) * sz(hl) : nullptr; };
      copy(b.inpSA, x, T * E);

      // Attention inputs.
      float* in[3] = {b.in[0], b.in[1], b.in[2]};
      const bool shared_stream = L.is_swa && !msgs;
      if (L.attn_res_query) {
        normalize_into(x, b.nrm);
        mix(ids, b.nrm, L.attn_res_query, L.attn_res_n_q, b.mixed);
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
                       conv_state, s, hist_at(0), hl);
      cuda::short_conv(b.V, Hkv, T, L.v_conv, K, L.is_swa ? nullptr : b.vdyn, hp.n_head_kv,
                       conv_state + Hkv * Hc, s, hist_at(Hkv), hl);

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

      cuda::kv_store(b.K, b.V, T, Hkv, cache, p0, s, pos_dev);

      cuda::AttnParams ap;
      ap.q = b.Q;
      ap.r = b.R;
      ap.sinks = b.sinks;
      ap.kv = cache;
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
      last_attn = ap;
      if (tier_b && !L.is_swa) {
        ap.entropy = reinterpret_cast<std::uint16_t*>(tel_at(I.tl.aent)) +
                     I.global_of_visit[sz(visit)] * tel::kHeads;
        ap.entropy_stride = tel::kGlobalVisits * tel::kHeads;
      }
      cuda::attention(ap, s);

      cuda::sigmoid_gate(b.att, b.gate, T * Hq, s);
      cuda::mat_mul(L.wo, b.att, T, Hq, attn_out, E, s);
      cuda::short_conv(attn_out, E, T, L.attn_post_conv, K, nullptr, 0, conv_state + 2 * Hkv * Hc,
                       s, hist_at(2 * Hkv), hl);

      // Residual, or start a new block.
      if (ip % hp.res_block == 0) {
        ids.push_back(new_block(b.inpSA));
        std::swap(x, attn_out);
      } else {
        cuda::add(b.inpSA, attn_out, x, T * E, s);
      }
      copy(b.ffn_inp, x, T * E);

      // MoE.
      normalize_into(x, b.nrm);
      mix(ids, b.nrm, L.ffn_res_query, 1, b.h);
      if (msgs) control(b.h, E, msgs + 3 * E, *lw, 3);
      cuda::rms_norm(b.h, E, L.ffn_norm, b.h, E, T, E, hp.rms_eps, s);
      cuda::mat_mul(L.router, b.h, T, E, b.router, NE, s);
      cuda::RouterTap tap;
      if (tel_on) {
        const std::size_t vk = sz(visit) * tel::kExpertsUsed;
        tap.ids = reinterpret_cast<std::uint8_t*>(tel_at(I.tl.ids)) + vk;
        tap.gate = reinterpret_cast<std::uint16_t*>(tel_at(I.tl.gate)) + vk;
        tap.entropy = reinterpret_cast<std::uint16_t*>(tel_at(I.tl.rent)) + visit;
        tap.row_stride = tel::kVisits * tel::kExpertsUsed;
        tap.entropy_stride = tel::kVisits;
      }
      cuda::router_topk(b.router, L.expert_bias, T, static_cast<int>(NE), static_cast<int>(KU),
                        hp.expert_weights_scale, b.sel, b.wsel, s, tel_on ? &tap : nullptr);
      const bool t3 = L.experts_on_host && T < opt_.stage_min_tokens && st.t3_moe &&
                      !visit_hook_;
      if (t3) {
        // Tier T3: the CPU runs this visit's experts (one round trip).
        auto& call = st.t3_call(T, visit, hp.n_slots());
        call.L = &st.t3_layers[sz(il)];
        call.T = T;
        DOLI_CUDA_CHECK(cudaMemcpyAsync(call.h, b.h, sz(T * E) * sizeof(float),
                                        cudaMemcpyDeviceToHost, s));
        DOLI_CUDA_CHECK(cudaMemcpyAsync(call.sel, b.sel, sz(T * KU) * sizeof(int),
                                        cudaMemcpyDeviceToHost, s));
        DOLI_CUDA_CHECK(cudaMemcpyAsync(call.wsel, b.wsel, sz(T * KU) * sizeof(float),
                                        cudaMemcpyDeviceToHost, s));
        DOLI_CUDA_CHECK(cudaLaunchHostFunc(s, run_t3, &call));
        DOLI_CUDA_CHECK(cudaMemcpyAsync(b.moe, call.out, sz(T * E) * sizeof(float),
                                        cudaMemcpyHostToDevice, s));
      } else {
        cuda::moe_sort(b.sel, T, static_cast<int>(KU), static_cast<int>(NE), b.sort, s);
        auto rows = cuda::moe_rows(b.sort, T, static_cast<int>(KU), static_cast<int>(NE));
        cuda::Weight gate_up = L.gate_up_exps, down = L.down_exps;
        if (L.experts_on_host && T >= opt_.stage_min_tokens) {
          Arena stage(st.expert_stage.data(), st.expert_stage.size());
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
      }
      cuda::short_conv(b.moe, E, T, L.ffn_post_conv, K, nullptr, 0,
                       conv_state + 2 * Hkv * Hc + E * Hc, s, hist_at(2 * Hkv + E), hl);
      cuda::add(b.ffn_inp, b.moe, x, T * E, s);
    };

    auto run = [&](int slot, int ip, const float* msgs, const CudaLoop* lw) {
      if (const int f = feature_of(visit); f >= 0) capture(f, x);
      mark(S().ev_start, visit);
      layer(slot, ip, msgs, lw);
      mark(S().ev_end, visit);
      if (visit_hook_) {
        VisitTap tap;
        tap.visit = visit;
        tap.layer = ip;
        tap.device = S().device;
        tap.stream = S().stream.get();
        tap.p0 = p0;
        tap.T = T;
        tap.x = x;
        tap.expert_out = S().b.ysorted;
        tap.pos_of_pair = S().b.sort.pos_of_pair;
        tap.sel = S().b.sel;
        tap.gate = S().b.wsel;
        tap.attn = last_attn;
        visit_hook_(tap);
      }
      if (tier_b) {
        const cudaStream_t s = S().stream.get();
        cuda::row_norms(x, T, E, reinterpret_cast<float*>(tel_at(I.tl.resid)) + visit, tel::kVisits,
                        s);
        const int core0 = hp.loop_start, core_n = hp.loop_passes * hp.loop_len();
        if (visit >= core0 && visit < core0 + core_n) {
          const int pass = (visit - core0) / hp.loop_len(), l = (visit - core0) % hp.loop_len();
          float* prev = S().prev_pass.as<float>() + sz(l) * sz(I.tl.rows) * sz(E);
          if (pass > 0) {
            cuda::diff_norms(
                x, prev, T, E,
                reinterpret_cast<float*>(tel_at(I.tl.delta)) + (pass - 1) * tel::kCoreLayers + l,
                tel::kLoopDeltas * tel::kCoreLayers, s);
          }
          copy(prev, x, T * E);
        }
      }
      ++visit;
    };

    // --- Segments ------------------------------------------------------------------
    auto segment = [&](int sgm) {
      Stage& st = S();
      const cudaStream_t s = st.stream.get();
      switch (sgm) {
        case kPrefix:
          stamp_at(0);
          DOLI_CUDA_CHECK(cudaMemcpyAsync(x, emb, sz(T * E) * 4, cudaMemcpyHostToDevice, s));
          for (int il = 0; il < hp.loop_start; ++il) run(il, il, nullptr, nullptr);
          stamp_at(1);
          break;
        case kCore: {
          stamp_at(2);
          copy(st.b.prelude, x, T * E);
          const std::vector<std::size_t> prelude_ids = ids;
          const std::size_t prelude_n = prelude_ids.size();
          for (int pass = 0; pass < hp.loop_passes; ++pass) {
            std::vector<std::size_t> bank;
            const float* bank_out = nullptr;
            if (pass > 0) {
              bank.assign(ids.begin() + static_cast<std::ptrdiff_t>(prelude_n) + 1, ids.end());
              bank_out = blocks[new_block(x)].on[sz(cur)];
              copy(x, st.b.prelude, T * E);
              ids.resize(prelude_n);  // drops this pass's blocks
              for (std::size_t i = 0; i < prelude_n; ++i) ids[i] = prelude_ids[i];
            }
            for (int ip = hp.loop_start; ip < hp.loop_end; ++ip) {
              if (pass == 0) {
                run(ip, ip, nullptr, nullptr);
                continue;
              }
              const int slot = hp.n_layer + (pass - 1) * hp.loop_len() + (ip - hp.loop_start);
              const auto& lw = st.model->loop[sz(ip - hp.loop_start)];
              mix(bank, bank_out, lw.msg_query, 4, st.b.messages);
              run(slot, ip, st.b.messages, &lw);
            }
            stamp_at(3 + pass);
          }
          break;
        }
        case kSuffix:
          stamp_at(6);
          for (int il = hp.loop_end; il < hp.n_layer; ++il) run(il, il, nullptr, nullptr);
          stamp_at(7);
          break;
        case kHead: {
          stamp_at(8);
          mark(st.ev_start, visit);
          const CudaModel& m = *st.model;
          normalize_into(x, st.b.nrm);
          mix(ids, st.b.nrm, m.output_res_query, 1, st.b.h);
          cuda::rms_norm(st.b.h, E, m.output_norm, st.b.h, E, T, E, hp.rms_eps, s);
          if (const int f = feature_of(hp.n_slots()); f >= 0) capture(f, st.b.h);
          const i64 V = hp.n_vocab;
          if (verifying_) {  // T <= kLogitRows: every row's top-k
            cuda::mat_mul(m.output, st.b.h, T, E, st.b.logits, V, s);
            if (hp.logit_softcap > 0.0f) cuda::softcap(st.b.logits, T * V, hp.logit_softcap, s);
            int* top_ids = st.top_dev.as<int>();
            float* top_lp = st.top_dev.as<float>() + kLogitRows * cuda::kMaxTopK;
            cuda::top_k_logprobs_rows(st.b.logits, T, V, V, top_k_, top_ids, top_lp, cuda::kMaxTopK,
                                      s);
            DOLI_CUDA_CHECK(cudaMemcpyAsync(st.top_host.data(), st.top_dev.data(),
                                            st.top_dev.size(), cudaMemcpyDeviceToHost, s));
          } else if (step) {  // always computed, so the captured step is the same every time
            cuda::mat_mul(m.output, st.b.h, 1, E, st.b.logits, V, s);
            if (hp.logit_softcap > 0.0f) cuda::softcap(st.b.logits, V, hp.logit_softcap, s);
            if (top_k_ > 0) {
              int* top_ids = st.top_dev.as<int>();
              float* top_lp = st.top_dev.as<float>() + cuda::kMaxTopK;
              cuda::top_k_logprobs(st.b.logits, V, top_k_, top_ids, top_lp, s);
              DOLI_CUDA_CHECK(cudaMemcpyAsync(st.top_host.data(), st.top_dev.data(),
                                              st.top_dev.size(), cudaMemcpyDeviceToHost, s));
            } else {
              DOLI_CUDA_CHECK(cudaMemcpyAsync(st.logits_host.data(), st.b.logits, sz(V) * 4,
                                              cudaMemcpyDeviceToHost, s));
            }
          } else if (last_chunk || all_logits) {
            const i64 first_row = all_logits ? 0 : T - 1;
            const std::size_t base = logits.size();
            logits.resize(base + sz((T - first_row) * V));
            for (i64 r = first_row; r < T; r += kLogitRows) {
              const i64 n = std::min(kLogitRows, T - r);
              cuda::mat_mul(m.output, st.b.h + r * E, n, E, st.b.logits, V, s);
              if (hp.logit_softcap > 0.0f) cuda::softcap(st.b.logits, n * V, hp.logit_softcap, s);
              DOLI_CUDA_CHECK(cudaMemcpyAsync(logits.data() + base + sz((r - first_row) * V),
                                              st.b.logits, sz(n * V) * 4, cudaMemcpyDeviceToHost,
                                              s));
            }
          }
          stamp_at(9);
          mark(st.ev_end, visit);
          break;
        }
        default:
          throw std::logic_error("bad segment");
      }
    };

    // Receives the pending hand-off on the current stage: x and the blocks it lacks.
    auto hop_in = [&]() {
      Stage& src = *I.stages[sz(hop.from)];
      Stage& st = S();
      const cudaStream_t s = st.stream.get();
      const float* h = src.hop_out.as<float>();
      x = st.b.x;
      attn_out = st.b.attn_out;
      DOLI_CUDA_CHECK(cudaMemcpyAsync(x, h, sz(T * E) * 4, cudaMemcpyHostToDevice, s));
      for (std::size_t k = 0; k < hop.blocks.size(); ++k) {
        float* dst = pool_alloc();
        DOLI_CUDA_CHECK(cudaMemcpyAsync(dst, h + sz(T * E) * (1 + k), sz(T * E) * 4,
                                        cudaMemcpyHostToDevice, s));
        blocks[hop.blocks[k]].on[sz(cur)] = dst;
      }
      for (std::size_t k = 0; k < hop.feats.size(); ++k) {
        const int f = hop.feats[k];
        DOLI_CUDA_CHECK(cudaMemcpy2DAsync(st.feat.as<float>() + sz(f) * sz(E),
                                          sz(n_feat) * sz(E) * 4,
                                          h + sz(T * E) * (1 + hop.blocks.size() + k), sz(E) * 4,
                                          sz(E) * 4, sz(T), cudaMemcpyHostToDevice, s));
        feat_stage[sz(f)] = cur;
      }
      if (pipe) st.in_done.record(s);
    };
    // Puts x and the live blocks stage `to` lacks into this stage's hop_out.
    auto hop_out = [&](int to) {
      Stage& st = S();
      const cudaStream_t s = st.stream.get();
      float* h = st.hop_out.as<float>();
      hop = {};
      hop.from = cur;
      // Pipelined: the receiver must have read this buffer's previous contents.
      if (pipe) DOLI_CUDA_CHECK(cudaStreamWaitEvent(s, I.stages[sz(to)]->in_done.get(), 0));
      DOLI_CUDA_CHECK(cudaMemcpyAsync(h, x, sz(T * E) * 4, cudaMemcpyDeviceToHost, s));
      for (const std::size_t i : ids) {  // blocks still in use downstream
        if (blocks[i].on[sz(to)]) continue;
        if (hop.blocks.size() == static_cast<std::size_t>(kMaxHopBlocks))
          throw std::logic_error("hand-off carries too many blocks");
        DOLI_CUDA_CHECK(cudaMemcpyAsync(h + sz(T * E) * (1 + hop.blocks.size()),
                                        blocks[i].on[sz(cur)], sz(T * E) * 4,
                                        cudaMemcpyDeviceToHost, s));
        hop.blocks.push_back(i);
      }
      // Drafter features travel towards the head device. Pipelined, they
      // also leave it: the next chunk's prefix reuses its feature buffer
      // before this chunk's suffix, so they come back with the core's hand-off.
      if (cur != head_idx || pipe) {
        for (int f = 0; f < n_feat; ++f) {
          if (feat_stage[sz(f)] != cur) continue;
          const std::size_t at = sz(T * E) * (1 + hop.blocks.size() + hop.feats.size());
          DOLI_CUDA_CHECK(cudaMemcpy2DAsync(h + at, sz(E) * 4, st.feat.as<float>() + sz(f) * sz(E),
                                            sz(n_feat) * sz(E) * 4, sz(E) * 4, sz(T),
                                            cudaMemcpyDeviceToHost, s));
          hop.feats.push_back(f);
        }
      }
      const std::size_t bytes = sz(E) * 4 * (1 + hop.blocks.size() + hop.feats.size());
      I.hop_bytes[to == I.seg_stage[kCore] ? 0 : 1] = bytes;
    };

    // Enqueues one group: hand-off in, its segments, hand-off out.
    auto enqueue_group = [&](std::size_t g) {
      const auto [s0, s1] = I.groups[g];
      cur = I.seg_stage[sz(s0)];
      Stage& st = S();
      if (pipe) {
        st.pool_next = 0;
      } else {
        DOLI_CUDA_CHECK(cudaMemcpyAsync(st.pos_dev.data(), st.pos_host.data(), sizeof(i64),
                                        cudaMemcpyHostToDevice, st.stream.get()));
      }
      if (g == 0) {
        x = st.b.x;
        attn_out = st.b.attn_out;
      } else {
        hop_in();
      }
      for (int sgm = s0; sgm < s1; ++sgm) segment(sgm);
      if (g + 1 < I.groups.size()) hop_out(I.seg_stage[sz(I.groups[g + 1].first)]);
      // Pipelined: this device's pool is reused by its next group (of either
      // chunk); blocks still needed travel with the hand-offs.
      if (pipe) {
        for (auto& lb : blocks) lb.on[sz(cur)] = nullptr;
      }
      if (tel_on) {
        DOLI_CUDA_CHECK(cudaMemcpyAsync(st.tel_host.data(), st.tel.data(), I.tl.total,
                                        cudaMemcpyDeviceToHost, st.stream.get()));
      }
    };

    // --- Run the groups in order, each on its device ----------------------------------
    for (std::size_t g = 0; g < I.groups.size(); ++g) {
     {
      Stage& st = *I.stages[sz(I.seg_stage[sz(I.groups[g].first)])];
      cuda::DeviceGuard guard(st.device);
      const cudaStream_t s = st.stream.get();
      if (g > 0) {  // the previous group's hand-off must be in its hop_out
        Stage& prev = *I.stages[sz(I.seg_stage[sz(I.groups[g - 1].first)])];
        DOLI_CUDA_CHECK(cudaStreamWaitEvent(s, prev.hop_ready.get(), 0));
      }
      if (use_graphs) {
        auto& gs = st.graphs[graph_key(T, verifying_, top_k_, tel_on, tier_b)];
        if (gs.exec.empty() || gs.top_k != top_k_) {
          for (auto& e : gs.exec) {
            if (e) (void)cudaGraphExecDestroy(e);
          }
          for (auto& gr : gs.graph) {
            if (gr) (void)cudaGraphDestroy(gr);
          }
          gs.top_k = top_k_;
          gs.graph.assign(I.groups.size(), nullptr);
          gs.exec.assign(I.groups.size(), nullptr);
        }
        auto& exec = gs.exec;
        auto& graph = gs.graph;
        if (!exec[g]) {
          DOLI_CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
          try {
            enqueue_group(g);
          } catch (...) {
            cudaGraph_t broken = nullptr;
            (void)cudaStreamEndCapture(s, &broken);
            if (broken) (void)cudaGraphDestroy(broken);
            throw;
          }
          DOLI_CUDA_CHECK(cudaStreamEndCapture(s, &graph[g]));
          DOLI_CUDA_CHECK(cudaGraphInstantiate(&exec[g], graph[g], 0));
        } else {
          // Replay: keep the host-side bookkeeping of the hand-off in step.
          cur = st.idx;
        }
        DOLI_CUDA_CHECK(cudaGraphLaunch(exec[g], s));
      } else {
        enqueue_group(g);
      }
      if (g == 0) st.embed_free.record(s);
      if (g + 1 < I.groups.size()) st.hop_ready.record(s);
      st.done.record(s);
     }
      co_yield static_cast<int>(g);
    }
    n_past_ += T;
    tel_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - chunk_t0)
                 .count();
    if (n_feat && sink_ && !verifying_) {
      Stage& hs = *I.stages[sz(head_idx)];
      cuda::DeviceGuard guard(hs.device);
      sink_(p0, T, hs.feat.as<float>(), hs.stream.get());
    }

    // --- Results ---------------------------------------------------------------------
    Stage& head = *I.stages[sz(I.seg_stage[kHead])];
    if (verifying_) {
      cuda::DeviceGuard guard(head.device);
      DOLI_CUDA_CHECK(cudaEventSynchronize(head.done.get()));
      const int* top_ids = head.top_host.as<int>();
      const float* top_lp = head.top_host.as<float>() + kLogitRows * cuda::kMaxTopK;
      last_rows_.assign(sz(T), {});
      for (i64 r = 0; r < T; ++r) {
        const int* ri = top_ids + r * cuda::kMaxTopK;
        const float* rl = top_lp + r * cuda::kMaxTopK;
        last_rows_[sz(r)].ids.assign(ri, ri + top_k_);
        last_rows_[sz(r)].logprobs.assign(rl, rl + top_k_);
      }
    } else if (step && (last_chunk || all_logits)) {
      cuda::DeviceGuard guard(head.device);
      DOLI_CUDA_CHECK(cudaEventSynchronize(head.done.get()));
      if (top_k_ > 0) {
        const int* top_ids = head.top_host.as<int>();
        const float* top_lp = head.top_host.as<float>() + cuda::kMaxTopK;
        last_top_.ids.assign(top_ids, top_ids + top_k_);
        last_top_.logprobs.assign(top_lp, top_lp + top_k_);
      } else {
        const float* row = head.logits_host.as<float>();
        logits.insert(logits.end(), row, row + hp.n_vocab);
      }
    }
    if (prof) {
      I.visit_ms.assign(sz(hp.n_slots() + 1), 0.0f);
      for (int v = 0; v <= hp.n_slots(); ++v) {
        int sgm = kHead;
        if (v < hp.loop_start) {
          sgm = kPrefix;
        } else if (v < hp.loop_start + hp.loop_passes * hp.loop_len()) {
          sgm = kCore;
        } else if (v < hp.n_slots()) {
          sgm = kSuffix;
        }
        Stage& st = *I.stages[sz(I.seg_stage[sz(sgm)])];
        I.visit_ms[sz(v)] = cuda::Event::elapsed_ms(st.ev_start[sz(v)], st.ev_end[sz(v)]);
      }
    }
  };

  if (!pipe) {
    for (std::size_t off = 0; off < tokens.size(); off += sz(opt_.ubatch)) chunk(off).finish();
  } else {
    // Group order: P0 C0 | P1 S0 C1 | P2 S1 C2 | ... | S(n-1).
    ChunkTask now = chunk(0);
    now.step();  // prefix 0
    now.step();  // core 0
    for (std::size_t k = 0; k < n_chunks; ++k) {
      ChunkTask next;
      if (k + 1 < n_chunks) {
        next = chunk((k + 1) * sz(opt_.ubatch));
        next.step();  // prefix k+1
      }
      now.finish();  // suffix and head k, then its results
      if (k + 1 < n_chunks) next.step();  // core k+1
      now = std::move(next);
    }
  }
  // The forward pass is done when every stage's last group is; work queued
  // behind it (drafter injection) continues asynchronously.
  for (auto& st : I.stages) {
    cuda::DeviceGuard guard(st->device);
    DOLI_CUDA_CHECK(cudaEventSynchronize(st->done.get()));
  }
  for (auto& st : I.stages) {
    if (st->t3_error) {
      auto e = std::exchange(st->t3_error, nullptr);
      std::rethrow_exception(e);
    }
  }
  if (tel_chunk) build_frames(tel_p0, tel_b, tel_ms);
  return logits;
}

}  // namespace doli::inkling
