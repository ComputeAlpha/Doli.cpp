#include "graph/inkling2_loop/engine.h"

#include <chrono>
#include <stdexcept>

#include "backend/cuda/buffer.h"

namespace doli::inkling {

namespace {

cuda::DeviceInfo pick(const std::vector<cuda::DeviceInfo>& devs, int index, int sm,
                      const char* role) {
  for (const auto& d : devs) {
    if (index >= 0 ? d.index == index : d.sm() == sm) return d;
  }
  throw ModelError(std::string("no ") + role + " device (want " +
                   (index >= 0 ? "index " + std::to_string(index) : "sm_" + std::to_string(sm)) +
                   ")");
}

}  // namespace

ModeSpec Engine::mode_spec(const std::string& name) {
  using kv::Storage;
  if (name == "32k") return {name, 32768, Storage::F16, Storage::F16, true};
  if (name == "64k") return {name, 65536, Storage::F16, Storage::Q8_0, false};
  if (name == "128k") return {name, 131072, Storage::Q8_0, Storage::Q8_0, false};
  throw std::invalid_argument("unknown context mode '" + name + "' (32k, 64k, 128k)");
}

Engine::Engine(const Model& model, Options options) : model_(model), opt_(std::move(options)) {
  cuda::pin_device_order();
  const auto devs = cuda::enumerate_devices();
  core_dev_ = pick(devs, opt_.core_device, 86, "core");
  edge_dev_ = pick(devs, opt_.edge_device, 70, "edge");
  if (core_dev_.index == edge_dev_.index) throw ModelError("core and edge are the same device");

  // Per-layer device bytes, with and without experts.
  for (int l = 0; l < model_.hp.n_layer; ++l) {
    WeightSelection w;
    w.layers = {l};
    w.head = false;
    const std::size_t with = CudaModel::device_bytes_for(model_, w);
    w.host_expert_layers = {l};
    const std::size_t base = CudaModel::device_bytes_for(model_, w);
    layer_sizes_.push_back({base, with - base});
  }
  WeightSelection h;
  h.layers = {0};
  h.head = true;
  head_bytes_ =
      CudaModel::device_bytes_for(model_, h) - layer_sizes_[0].base - layer_sizes_[0].experts;
  build(mode_spec(opt_.mode));
}

Engine::~Engine() = default;

placement::Plan Engine::make_plan(const ModeSpec& m, int ubatch) {
  const auto& hp = model_.hp;
  CudaSession::Options so;
  so.max_ctx = m.max_ctx;
  so.ubatch = ubatch;
  so.global_kv = m.global_kv;
  so.feature_visits = opt_.feature_visits;
  so.verify_max = opt_.verify_max;
  so.telemetry = opt_.telemetry;
  so.tier_b_every = opt_.tier_b_every;

  placement::Request r;
  r.layers = layer_sizes_;
  r.loop_start = hp.loop_start;
  r.loop_end = hp.loop_end;
  r.head_bytes = head_bytes_;
  r.scratch_bytes = CudaSession::scratch_bytes_for(hp, so);
  r.staging_bytes = CudaSession::staging_bytes(model_);
  r.expert_fraction = static_cast<double>(hp.n_expert_used) / hp.n_expert;
  r.core_passes = hp.loop_passes;
  r.mode = m.name;

  // KV caches, as CudaSession lays them out.
  kv::LayoutParams lp;
  for (int s = 0; s < hp.n_slots(); ++s) lp.slot_layer.push_back(model_.slot_layer(s));
  lp.layer_is_swa = hp.is_swa;
  lp.n_values = hp.n_embd_kv();
  lp.max_ctx = m.max_ctx;
  lp.n_swa = hp.n_swa;
  lp.ubatch = ubatch;
  lp.global = m.global_kv;
  lp.local = so.local_kv;
  const auto layout = kv::make_layout(lp);
  const std::size_t conv =
      static_cast<std::size_t>(hp.n_conv_channels()) * static_cast<std::size_t>(hp.n_conv - 1) * 4;
  std::vector<int> seg(static_cast<std::size_t>(hp.n_slots()));
  for (int s : CudaSession::core_slots(hp)) seg[static_cast<std::size_t>(s)] = 1;
  for (int s : CudaSession::suffix_slots(hp)) seg[static_cast<std::size_t>(s)] = 2;
  for (const auto& c : layout.caches) {
    placement::KvSlot k;
    k.slot = c.slot;
    k.segment = seg[static_cast<std::size_t>(c.slot)];
    k.global = !c.swa;
    k.fixed_bytes = conv;
    const std::size_t rb = kv::row_bytes(c.storage, c.n_values);
    if (c.swa) {
      k.fixed_bytes += 2 * cuda::Arena::round_up(static_cast<std::size_t>(c.cap) * rb);
    } else {
      const std::int64_t br = std::min<std::int64_t>(c.cap, opt_.kv_block_rows);
      k.n_blocks = static_cast<int>((c.cap + br - 1) / br);
      k.block_bytes = 2 * cuda::Arena::round_up(static_cast<std::size_t>(br) * rb);
    }
    r.kv.push_back(k);
  }

  // Free memory now, plus what this engine already holds on each device.
  cuda::pin_device_order();
  const auto devs = cuda::enumerate_devices();
  auto device = [&](const cuda::DeviceInfo& d, const CudaModel* held, std::size_t reserved,
                    std::size_t cap) {
    placement::Device out;
    out.index = d.index;
    out.name = d.name;
    out.sm = d.sm();
    for (const auto& now : devs) {
      if (now.index == d.index) out.free_bytes = now.free_bytes;
    }
    if (held) out.free_bytes += held->device_bytes;
    if (cap) out.free_bytes = std::min(out.free_bytes, cap);
    out.reserved_bytes = reserved + CudaSession::reserve_margin();
    return out;
  };
  r.core = device(core_dev_, core_.get(), opt_.core_reserved, opt_.core_budget);
  r.edge = device(edge_dev_, edge_.get(), opt_.edge_reserved, opt_.edge_budget);
  return placement::make_plan(r);
}

void Engine::build(const ModeSpec& spec) {
  ModeSpec m = spec;
  if (opt_.drafter) m.global_kv = m.global_kv_drafter;
  if (opt_.global_kv) m.global_kv = *opt_.global_kv;
  session_.reset();
  // Largest prefill chunk that places without spill; the smallest candidate
  // is taken as it comes (it may spill, as before automatic sizing).
  std::vector<int> sizes(std::begin(kAutoUbatch), std::end(kAutoUbatch));
  if (opt_.ubatch > 0) sizes = {opt_.ubatch};
  placement::Plan plan;
  int ubatch = sizes.back();
  for (int u : sizes) {
    plan = make_plan(m, u);
    ubatch = u;
    if (plan.feasible && !plan.spills()) break;
  }
  if (!plan.feasible) throw ModelError("placement for " + m.name + ": " + plan.reason);

  const bool reload = !edge_ || plan.head_on_core != plan_.head_on_core ||
                      plan.host_experts_edge != plan_.host_experts_edge ||
                      plan.host_experts_core != plan_.host_experts_core;
  load_s_ = 0;
  if (reload) {
    edge_.reset();
    core_.reset();
    const auto t0 = std::chrono::steady_clock::now();
    CudaModel::Options eo, co;
    eo.device = edge_dev_.index;
    eo.layers = plan.edge_layers;
    eo.head = !plan.head_on_core;
    eo.host_expert_layers = plan.host_experts_edge;
    co.device = core_dev_.index;
    co.layers = plan.core_layers;
    co.head = plan.head_on_core;
    co.host_expert_layers = plan.host_experts_core;
    edge_ = std::make_unique<CudaModel>(model_, eo);
    core_ = std::make_unique<CudaModel>(model_, co);
    load_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }

  CudaSession::Options so;
  so.max_ctx = m.max_ctx;
  so.ubatch = ubatch;
  so.global_kv = m.global_kv;
  so.cuda_graphs = opt_.cuda_graphs;
  so.kv_block_rows = opt_.kv_block_rows;
  so.kv_host_blocks = plan.kv_host_blocks;
  so.feature_visits = opt_.feature_visits;
  so.verify_max = opt_.verify_max;
  so.telemetry = opt_.telemetry;
  so.tier_b_every = opt_.tier_b_every;
  session_ = std::make_unique<CudaSession>(*edge_, *core_, so, plan.head_on_core);
  plan_ = std::move(plan);
  mode_ = m;
  ubatch_ = ubatch;
}

void Engine::set_mode(const std::string& mode) { build(mode_spec(mode)); }

}  // namespace doli::inkling
