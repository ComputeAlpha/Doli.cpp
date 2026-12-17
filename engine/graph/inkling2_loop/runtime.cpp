#include "graph/inkling2_loop/runtime.h"

#include <algorithm>
#include <chrono>
#include <sstream>
#include <stdexcept>

#include "backend/cpu/cpu_features.h"
#include "common/json.h"
#include "graph/inkling2_loop/fast_cpu_session.h"

#ifdef DOLI_WITH_CUDA
#include "backend/cuda/device.h"
#include "graph/inkling2_loop/cuda_model.h"
#include "graph/inkling2_loop/cuda_session.h"
#include "graph/inkling2_loop/engine.h"
#endif

namespace doli::inkling {

namespace {

using Clock = std::chrono::steady_clock;

constexpr int kCpuUbatch = 256;
constexpr int kGpuUbatch = 256;

std::vector<int> parse_ids(const std::string& s) {
  std::vector<int> out;
  if (!s.empty() && s.back() == ',') {
    throw std::invalid_argument("--devices: expected auto, cpu, N or N,M (got '" + s + "')");
  }
  std::stringstream ss(s);
  std::string part;
  while (std::getline(ss, part, ',')) {
    if (part.empty() || part.find_first_not_of("0123456789") != std::string::npos) {
      throw std::invalid_argument("--devices: expected auto, cpu, N or N,M (got '" + s + "')");
    }
    out.push_back(std::stoi(part));
  }
  if (out.empty() || out.size() > 2 || (out.size() == 2 && out[0] == out[1])) {
    throw std::invalid_argument("--devices: expected auto, cpu, N or N,M (got '" + s + "')");
  }
  return out;
}

#ifdef DOLI_WITH_CUDA
std::vector<cuda::DeviceInfo> devices_now() {
  try {
    cuda::pin_device_order();
    return cuda::enumerate_devices();
  } catch (const std::exception&) {
    return {};  // no driver or no device: the CPU configuration
  }
}
#endif

// Share of routed-expert evaluations whose weights are in host RAM (run by
// the CPU, or streamed): every layer visit evaluates the same number of
// experts, and a layer's experts are all on one side.
[[maybe_unused]] double host_expert_share(const Model& m, const std::vector<int>& host_layers) {
  int host = 0;
  for (int s = 0; s < m.hp.n_slots(); ++s) {
    const int l = m.slot_layer(s);
    host += std::find(host_layers.begin(), host_layers.end(), l) != host_layers.end();
  }
  return static_cast<double>(host) / m.hp.n_slots();
}

}  // namespace

struct Runtime::Impl {
#ifdef DOLI_WITH_CUDA
  std::unique_ptr<Engine> engine;  // dual
  std::unique_ptr<CudaModel> model;  // one card
  std::unique_ptr<CudaSession> cuda;
  std::vector<int> host_layers;
  std::string device_name;
#endif
  std::unique_ptr<FastCpuSession> fast;  // cpu
};

std::string Runtime::resolve(const std::string& devices) {
  if (devices == "cpu") return "cpu";
#ifdef DOLI_WITH_CUDA
  const auto devs = devices_now();
  if (devices == "auto") {
    if (devs.size() >= 2) return "dual";
    if (devs.size() == 1) return "gpu" + std::to_string(devs[0].index);
    return "cpu";
  }
  const auto ids = parse_ids(devices);
  for (int id : ids) {
    bool found = false;
    for (const auto& d : devs) found |= d.index == id;
    if (!found) throw std::invalid_argument("--devices: no CUDA device " + std::to_string(id));
  }
  return ids.size() == 2 ? "dual" : "gpu" + std::to_string(ids[0]);
#else
  if (devices == "auto") return "cpu";
  parse_ids(devices);
  throw std::invalid_argument("--devices " + devices + ": this build has no CUDA backend");
#endif
}

std::string Runtime::default_mode(const std::string& configuration) {
  // Both cards: 64k as before. One card or the CPU: 32k, since every byte
  // of cache on one card displaces experts, and the CPU pays global
  // attention in full.
  return configuration == "dual" ? "64k" : "32k";
}

RuntimeMode Runtime::mode_spec(const std::string& name, const std::string& configuration) {
  using kv::Storage;
  RuntimeMode m;
  m.name = name;
  if (name == "32k") {
    m.max_ctx = 32768;
  } else if (name == "64k") {
    m.max_ctx = 65536;
  } else if (name == "128k") {
    m.max_ctx = 131072;
  } else {
    throw std::invalid_argument("unknown context mode '" + name + "' (32k, 64k, 128k)");
  }
  // The CPU session keeps FP16 caches; the GPU configurations use 8-bit
  // global KV at 128k.
  m.global_kv = configuration != "cpu" && name == "128k" ? Storage::Q8_0 : Storage::F16;
  return m;
}

Runtime::Runtime(const Model& model, Options options)
    : model_(model), opt_(std::move(options)), impl_(std::make_unique<Impl>()) {
  config_ = resolve(opt_.devices);
  if (config_ != "dual" && !cpu_baseline_ok()) {
    throw std::runtime_error("this CPU lacks AVX-512 features the CPU runtime needs: " +
                             cpu::detect_features().missing());
  }
  if (config_ == "cpu") {
    pool_ = std::make_unique<cpu::ThreadPool>(opt_.threads, cpu::ThreadPool::Options{cpu::core_cpus(), 200});
  } else if (config_ != "dual") {
    // T3 experts: leave the first core to the threads that drive CUDA, and
    // spin only briefly (the GPU runs between expert calls).
    auto cpus = cpu::core_cpus();
    if (cpus.size() > 2) cpus.erase(cpus.begin());
    const int n = opt_.threads > 0 ? opt_.threads : static_cast<int>(cpus.size());
    pool_ = std::make_unique<cpu::ThreadPool>(n, cpu::ThreadPool::Options{cpus, 50});
  }
  build(opt_.mode.empty() ? default_mode(config_) : opt_.mode);
}

Runtime::~Runtime() = default;

bool Runtime::cpu_baseline_ok() const noexcept { return cpu::detect_features().meets_engine_baseline(); }

graph::DecodeSession& Runtime::session() {
  if (impl_->fast) return *impl_->fast;
#ifdef DOLI_WITH_CUDA
  if (impl_->cuda) return *impl_->cuda;
  if (impl_->engine) return impl_->engine->session();
#endif
  throw std::logic_error("Runtime: no session");
}

const CudaModel* Runtime::head_model() const noexcept {
#ifdef DOLI_WITH_CUDA
  if (impl_->engine) return &impl_->engine->head_model();
  if (impl_->model) return impl_->model.get();
#endif
  return nullptr;
}

void Runtime::set_mode(const std::string& mode) { build(mode); }

void Runtime::build(const std::string& name) {
  RuntimeMode m = mode_spec(name, config_);
  if (opt_.global_kv && config_ != "cpu") m.global_kv = *opt_.global_kv;
  load_s_ = 0;
  if (config_ == "cpu") {
    impl_->fast.reset();
    FastCpuSession::Options so;
    so.max_ctx = m.max_ctx;
    so.ubatch = kCpuUbatch;
    so.telemetry = opt_.telemetry;
    so.tier_b_every = opt_.tier_b_every;
    impl_->fast = std::make_unique<FastCpuSession>(model_, *pool_, so);
    devices_.clear();
    mode_ = m;
    ubatch_ = kCpuUbatch;
    return;
  }
#ifdef DOLI_WITH_CUDA
  if (config_ == "dual") {
    Engine::Options eo;
    eo.mode = name;
    eo.global_kv = opt_.global_kv;
    eo.drafter = opt_.drafter;
    eo.feature_visits = opt_.feature_visits;
    eo.verify_max = opt_.verify_max;
    eo.edge_reserved = opt_.drafter_bytes;
    eo.telemetry = opt_.telemetry;
    eo.tier_b_every = opt_.tier_b_every;
    if (opt_.devices != "auto") {
      const auto ids = parse_ids(opt_.devices);
      // The planner's roles go by architecture; an explicit pair names the cards.
      const auto devs = devices_now();
      for (int id : ids) {
        for (const auto& d : devs) {
          if (d.index != id) continue;
          (d.sm() >= 80 ? eo.core_device : eo.edge_device) = id;
        }
      }
    }
    impl_->engine.reset();
    impl_->engine = std::make_unique<Engine>(model_, eo);
    load_s_ = impl_->engine->last_load_seconds();
    const auto& em = impl_->engine->mode();
    mode_ = {em.name, em.max_ctx, impl_->engine->mode().global_kv};
    ubatch_ = impl_->engine->ubatch();
    devices_ = {impl_->engine->plan().edge.index, impl_->engine->plan().core.index};
    return;
  }
  // One card.
  const int device = std::stoi(config_.substr(3));
  CudaSession::Options so;
  so.max_ctx = m.max_ctx;
  so.ubatch = kGpuUbatch;
  so.global_kv = m.global_kv;
  so.telemetry = opt_.telemetry;
  so.tier_b_every = opt_.tier_b_every;
  so.t3_pool = pool_.get();
  // Host-resident experts run on the CPU for every chunk unless capped.
  so.stage_min_tokens = (opt_.t3_max_tokens > 0 ? opt_.t3_max_tokens : kGpuUbatch) + 1;
  impl_->cuda.reset();
  std::size_t held = impl_->model ? impl_->model->device_bytes : 0;
  std::size_t free_bytes = 0;
  for (const auto& d : devices_now()) {
    if (d.index == device) {
      free_bytes = d.free_bytes;
      impl_->device_name = d.name;
    }
  }
  free_bytes += held;
  const std::size_t reserve = CudaSession::device_reserve(model_, so, true);
  if (free_bytes <= reserve) {
    throw ModelError("device " + std::to_string(device) + ": " + std::to_string(free_bytes >> 20) +
                     " MiB free, the " + name + " session alone needs " + std::to_string(reserve >> 20));
  }
  const std::size_t budget = free_bytes - reserve;
  auto host_layers = CudaModel::choose_host_experts(model_, budget);
  if (CudaModel::device_bytes_for(model_, host_layers) > budget) {
    throw ModelError("device " + std::to_string(device) + ": the model does not fit in " +
                     std::to_string(budget >> 20) + " MiB even with every expert in host RAM");
  }
  if (!impl_->model || host_layers != impl_->host_layers) {
    impl_->model.reset();
    const auto t0 = Clock::now();
    CudaModel::Options mo;
    mo.device = device;
    mo.host_expert_layers = host_layers;
    impl_->model = std::make_unique<CudaModel>(model_, mo);
    impl_->host_layers = host_layers;
    load_s_ = std::chrono::duration<double>(Clock::now() - t0).count();
  }
  impl_->cuda = std::make_unique<CudaSession>(*impl_->model, so);
  devices_ = {device};
  mode_ = m;
  ubatch_ = kGpuUbatch;
#else
  throw std::logic_error("Runtime: GPU configuration in a build without CUDA");
#endif
}

std::string Runtime::plan_json() const {
#ifdef DOLI_WITH_CUDA
  if (impl_->engine) {
    auto v = json::parse(impl_->engine->plan().to_json());
    v.set("configuration", config_);
    auto host = impl_->engine->plan().host_experts_edge;
    const auto& hc = impl_->engine->plan().host_experts_core;
    host.insert(host.end(), hc.begin(), hc.end());
    v.set("expert_share_host", host_expert_share(model_, host));
    v.set("decode_experts", "gpu");  // host-resident ones are streamed (T2)
    return json::dump(v);
  }
#endif
  json::Value v = json::Object{};
  v.set("configuration", config_);
  v.set("mode", mode_.name);
  if (pool_) v.set("cpu_threads", pool_->size());
  if (impl_->fast) {
    v.set("kv_host_bytes", static_cast<std::int64_t>(impl_->fast->kv_bytes()));
    v.set("expert_share_host", 1.0);
    v.set("decode_experts", "cpu");
  }
#ifdef DOLI_WITH_CUDA
  if (impl_->model) {
    v.set("device", devices_.empty() ? -1 : devices_[0]);
    v.set("device_name", impl_->device_name);
    v.set("device_bytes", static_cast<std::int64_t>(impl_->model->device_bytes));
    v.set("host_expert_bytes", static_cast<std::int64_t>(impl_->model->host_bytes));
    json::Value layers = json::Array{};
    for (int l : impl_->host_layers) layers.push_back(static_cast<std::int64_t>(l));
    v.set("host_expert_layers", layers);
    v.set("expert_share_host", host_expert_share(model_, impl_->host_layers));
    v.set("decode_experts", "cpu");  // T3, prefill included (t3_max_tokens)
    v.set("kv_bytes", static_cast<std::int64_t>(impl_->cuda->kv_bytes()));
  }
#endif
  return json::dump(v);
}

}  // namespace doli::inkling
