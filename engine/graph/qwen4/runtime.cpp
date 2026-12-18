#include "graph/qwen4/runtime.h"

#include <chrono>
#include <sstream>
#include <stdexcept>

#include "backend/cpu/cpu_features.h"
#include "common/json.h"
#include "graph/qwen4/fast_cpu_session.h"

#ifdef DOLI_WITH_CUDA
#include "backend/cuda/device.h"
#endif

namespace doli::qwen4 {

namespace {

using Clock = std::chrono::steady_clock;

std::vector<int> parse_ids(const std::string& s) {
  const std::string usage = "--devices: expected auto, cpu, N or N,M (got '" + s + "')";
  std::vector<int> out;
  if (!s.empty() && s.back() == ',') throw std::invalid_argument(usage);
  std::stringstream ss(s);
  std::string part;
  while (std::getline(ss, part, ',')) {
    if (part.empty() || part.find_first_not_of("0123456789") != std::string::npos) throw std::invalid_argument(usage);
    out.push_back(std::stoi(part));
  }
  if (out.empty() || out.size() > 2 || (out.size() == 2 && out[0] == out[1])) throw std::invalid_argument(usage);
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

}  // namespace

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
  // Cards: 256k (section 17.4; the interface may ask for another, chat
  // 256k and agents 1m on both cards). The CPU: 64k, since a cold 256K
  // prompt takes about half an hour there.
  return configuration == "cpu" ? "64k" : "256k";
}

std::int64_t Runtime::mode_ctx(const std::string& mode) {
  if (mode == "64k") return 65536;
  if (mode == "256k") return 262144;
  if (mode == "1m") return 1048576;
  throw std::invalid_argument("unknown context mode '" + mode + "' (64k, 256k, 1m)");
}

Runtime::Runtime(const Model& model, Options options) : model_(model), opt_(std::move(options)) {
  config_ = resolve(opt_.devices);
  mode_ = opt_.mode.empty() ? default_mode(config_) : opt_.mode;
  mode_ctx(mode_);  // validates the name
  // Decision 2026-12-18 (H1 report, 3): no `1m` on the CPU. Its FP16 caches
  // take 23 GiB beside the 31 GiB file; an agent profile asks for `256k`.
  if (config_ == "cpu" && mode_ == "1m")
    throw std::invalid_argument("qwen4: mode 1m is not offered on the CPU (64k or 256k)");
  if (!cpu::detect_features().meets_engine_baseline()) {
    throw std::runtime_error("this CPU lacks AVX-512 features the engine needs: " +
                             cpu::detect_features().missing());
  }
  const auto t0 = Clock::now();
  if (config_ == "cpu") {
    pool_ = std::make_unique<cpu::ThreadPool>(opt_.threads, cpu::ThreadPool::Options{cpu::core_cpus(), 200});
    FastCpuSession::Options so;
    so.max_ctx = opt_.max_ctx > 0 ? opt_.max_ctx : mode_ctx(mode_);
    so.ubatch = opt_.cpu_ubatch;
    cpu_ = std::make_unique<FastCpuSession>(model_, *pool_, so);
  } else {
#ifdef DOLI_WITH_CUDA
    Engine::Options eo = opt_.engine;
    eo.mode = mode_;
    eo.max_ctx = opt_.max_ctx;
    if (config_ == "dual") {
      // Pipeline order: the caller's Engine::Options::devices when given,
      // else the engine's (sm_70 first). "--devices N,M" names the cards,
      // not their order.
      if (eo.devices.size() != 2) eo.devices.clear();
      if (eo.devices.empty()) {
        for (const auto& d : devices_now()) devices_.push_back(d.index);
      } else {
        devices_ = eo.devices;
      }
    } else {
      eo.devices = {std::stoi(config_.substr(3))};
      devices_ = eo.devices;
    }
    engine_ = std::make_unique<Engine>(model_, eo);
#endif
  }
  load_s_ = std::chrono::duration<double>(Clock::now() - t0).count();
}

Runtime::~Runtime() = default;

graph::DecodeSession& Runtime::session() {
  if (cpu_) return *cpu_;
#ifdef DOLI_WITH_CUDA
  if (engine_) return engine_->session();
#endif
  throw std::logic_error("qwen4 Runtime: no session");
}

FastCpuSession* Runtime::cpu_session() noexcept { return cpu_.get(); }

std::int64_t Runtime::max_ctx() const noexcept {
  if (cpu_) return cpu_->max_ctx();
#ifdef DOLI_WITH_CUDA
  if (engine_) return engine_->session().max_ctx();
#endif
  return 0;
}

std::string Runtime::plan_json() const {
#ifdef DOLI_WITH_CUDA
  if (engine_) return engine_->plan().to_json();
#endif
  json::Value v{json::Object{}};
  v.set("configuration", config_);
  v.set("mode", mode_);
  v.set("threads", static_cast<std::int64_t>(pool_ ? pool_->size() : 0));
  v.set("cache_bytes_full", static_cast<std::int64_t>(FastCpuSession::cache_bytes(model_.hp, max_ctx())));
  v.set("resident_decode_share", 0.0);  // every expert on the CPU
  return json::dump(v);
}

}  // namespace doli::qwen4
