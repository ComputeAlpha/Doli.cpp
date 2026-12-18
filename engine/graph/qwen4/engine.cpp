#include "graph/qwen4/engine.h"

#include <chrono>
#include <stdexcept>

#include "backend/cuda/buffer.h"
#include "backend/cuda/cuda_check.h"
#include "backend/cuda/device.h"

namespace doli::qwen4 {

Engine::Engine(const Model& model, Options options) : model_(model), opt_(std::move(options)) {
  const auto& hp = model_.hp;
  mode_ = ModeSpec::named(opt_.mode);
  if (opt_.vram_rows >= 0 && mode_.vram_rows > 0) mode_.vram_rows = opt_.vram_rows;
  if (!opt_.kv.empty()) {
    if (opt_.kv == "f16") {
      mode_.kv = cuda::KvFormat::F16;
    } else if (opt_.kv == "q8" || opt_.kv == "q8_0") {
      mode_.kv = cuda::KvFormat::Q8;
    } else if (opt_.kv == "nvfp4") {
      mode_.kv = cuda::KvFormat::NVFP4;
    } else {
      throw std::invalid_argument("qwen4: unknown K/V format " + opt_.kv + " (f16, q8, nvfp4)");
    }
  }
  if (!opt_.idx.empty()) {
    if (opt_.idx != "f16" && opt_.idx != "fp8")
      throw std::invalid_argument("qwen4: unknown indexer key format " + opt_.idx + " (f16, fp8)");
    mode_.idx = opt_.idx == "fp8" ? cuda::IdxFormat::FP8 : cuda::IdxFormat::F16;
  }

  // Devices, in pipeline order.
  cuda::pin_device_order();
  const auto devs = cuda::enumerate_devices();
  std::vector<int> order = opt_.devices;
  if (order.empty()) {
    int edge = -1, core = -1;
    for (const auto& d : devs) {
      if (d.sm() == 70 && edge < 0) edge = d.index;
      if (d.sm() >= 80 && core < 0) core = d.index;
    }
    if (edge >= 0 && core >= 0) {
      order = {edge, core};
    } else if (!devs.empty()) {
      order = {devs.front().index};
    } else {
      throw std::runtime_error("qwen4 engine: no CUDA device");
    }
  }
  std::vector<StageDevice> stage_devs;
  for (std::size_t i = 0; i < order.size(); ++i) {
    const int idx = order[i];
    const cuda::DeviceInfo* info = nullptr;
    for (const auto& d : devs)
      if (d.index == idx) info = &d;
    if (!info) throw std::runtime_error("qwen4 engine: no CUDA device " + std::to_string(idx));
    std::size_t free_b = 0, total_b = 0;
    {
      cuda::DeviceGuard g(idx);
      DOLI_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    }
    StageDevice sd;
    sd.index = idx;
    sd.name = info->name;
    sd.budget = free_b > opt_.reserve ? free_b - opt_.reserve : 0;
    if (i < opt_.budgets.size() && opt_.budgets[i] > 0) sd.budget = std::min(sd.budget, opt_.budgets[i]);
    stage_devs.push_back(sd);
  }

  // Plan.
  if (!opt_.usage.empty()) usage_ = UsageTable::load(opt_.usage);
  CudaSession::Options so;
  so.mode = mode_;
  so.max_ctx = opt_.max_ctx;
  so.ubatch = opt_.ubatch;
  so.selection_stats = opt_.selection_stats;
  so.t3_precision = opt_.t3_precision;
  so.t2_min_tokens = opt_.t2_min_tokens;
  so.count_routing = opt_.count_routing;
  PlanRequest req;
  req.n_layer = hp.n_layer;
  req.n_expert = hp.n_expert;
  req.expert_bytes = CudaModel::expert_bytes(model_);
  req.stage_bytes = [&](int l0, int l1, bool head) {
    return CudaModel::fixed_bytes(model_, l0, l1, head) + CudaSession::device_reserve(hp, so, l0, l1, head);
  };
  req.devices = stage_devs;
  req.split = opt_.split;
  req.usage = usage_.empty() ? nullptr : &usage_;
  plan_ = make_plan(req);

  // Load.
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<const CudaModel*> stages;
  for (const auto& st : plan_.stages) {
    CudaModel::Options mo;
    mo.device = st.device.index;
    mo.l0 = st.l0;
    mo.l1 = st.l1;
    mo.head = st.head;
    mo.resident = plan_.resident;
    mo.cold = opt_.cold;
    mo.split_activations = opt_.split_activations;
    models_.push_back(std::make_unique<CudaModel>(model_, mo));
    stages.push_back(models_.back().get());
  }
  load_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (plan_.host_experts > 0 && opt_.cold == ColdPath::kT3) {
    pool_ = std::make_unique<cpu::ThreadPool>(opt_.t3_threads,
                                              cpu::ThreadPool::Options{cpu::core_cpus(), opt_.t3_spin_us});
    so.t3_pool = pool_.get();
  }
  session_opt_ = so;
  session_ = std::make_unique<CudaSession>(stages, so);
}

std::vector<const CudaModel*> Engine::stages() const {
  std::vector<const CudaModel*> v;
  for (const auto& m : models_) v.push_back(m.get());
  return v;
}

Engine::~Engine() = default;

}  // namespace doli::qwen4
