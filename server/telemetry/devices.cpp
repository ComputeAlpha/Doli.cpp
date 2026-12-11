#include "telemetry/devices.h"

#include <dlfcn.h>

#include <cmath>

namespace doli::server {

namespace {
// The few NVML declarations used here (nvml.h, stable ABI).
using nvmlReturn_t = int;
using nvmlDevice_t = struct nvmlDevice_st*;
struct nvmlMemory_t {
  unsigned long long total, free, used;
};
struct nvmlUtilization_t {
  unsigned int gpu, memory;
};
struct nvmlPciInfo_t {
  char busIdLegacy[16];
  unsigned int domain, bus, device, pciDeviceId, pciSubSystemId;
  char busId[32];
};
constexpr int kNvmlTemperatureGpu = 0;
}  // namespace

struct DeviceMonitor::Api {
  nvmlReturn_t (*init)() = nullptr;
  nvmlReturn_t (*shutdown)() = nullptr;
  nvmlReturn_t (*count)(unsigned int*) = nullptr;
  nvmlReturn_t (*handle)(unsigned int, nvmlDevice_t*) = nullptr;
  nvmlReturn_t (*name)(nvmlDevice_t, char*, unsigned int) = nullptr;
  nvmlReturn_t (*memory)(nvmlDevice_t, nvmlMemory_t*) = nullptr;
  nvmlReturn_t (*temperature)(nvmlDevice_t, int, unsigned int*) = nullptr;
  nvmlReturn_t (*utilization)(nvmlDevice_t, nvmlUtilization_t*) = nullptr;
  nvmlReturn_t (*power)(nvmlDevice_t, unsigned int*) = nullptr;
  nvmlReturn_t (*pci)(nvmlDevice_t, nvmlPciInfo_t*) = nullptr;
};

json::Value DeviceReading::to_json() const {
  json::Value v = json::Object{};
  v.set("index", index);
  v.set("name", name);
  v.set("pci_bus_id", pci_bus_id);
  v.set("memory_used_mib", memory_used_mib);
  v.set("memory_total_mib", memory_total_mib);
  v.set("temperature_c", temperature_c);
  v.set("utilization_gpu", utilization_gpu);
  v.set("power_w", power_w);
  return v;
}

DeviceMonitor::DeviceMonitor() {
  lib_ = ::dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
  if (!lib_) {
    error_ = "libnvidia-ml.so.1 not found";
    return;
  }
  api_ = new Api;
  auto sym = [&](auto& fn, const char* name) {
    fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(::dlsym(lib_, name));
    return fn != nullptr;
  };
  const bool ok = sym(api_->init, "nvmlInit_v2") && sym(api_->shutdown, "nvmlShutdown") &&
                  sym(api_->count, "nvmlDeviceGetCount_v2") &&
                  sym(api_->handle, "nvmlDeviceGetHandleByIndex_v2") &&
                  sym(api_->name, "nvmlDeviceGetName") && sym(api_->memory, "nvmlDeviceGetMemoryInfo") &&
                  sym(api_->temperature, "nvmlDeviceGetTemperature") &&
                  sym(api_->utilization, "nvmlDeviceGetUtilizationRates") &&
                  sym(api_->power, "nvmlDeviceGetPowerUsage") &&
                  sym(api_->pci, "nvmlDeviceGetPciInfo_v3");
  if (!ok || api_->init() != 0) {
    error_ = ok ? "nvmlInit failed" : "NVML symbols missing";
    delete api_;
    api_ = nullptr;
    ::dlclose(lib_);
    lib_ = nullptr;
  }
}

DeviceMonitor::~DeviceMonitor() {
  if (api_) api_->shutdown();
  delete api_;
  if (lib_) ::dlclose(lib_);
}

std::vector<DeviceReading> DeviceMonitor::read() {
  std::vector<DeviceReading> out;
  if (!api_) return out;
  std::lock_guard lock(mu_);
  unsigned int n = 0;
  if (api_->count(&n) != 0) return out;
  for (unsigned int i = 0; i < n; ++i) {
    nvmlDevice_t d = nullptr;
    if (api_->handle(i, &d) != 0) continue;
    DeviceReading r;
    r.index = static_cast<int>(i);
    char name[96] = {};
    if (api_->name(d, name, sizeof name) == 0) r.name = name;
    nvmlPciInfo_t pci{};
    if (api_->pci(d, &pci) == 0) r.pci_bus_id = pci.busId;
    nvmlMemory_t mem{};
    if (api_->memory(d, &mem) == 0) {
      r.memory_used_mib = std::round(static_cast<double>(mem.used) / (1024.0 * 1024.0));
      r.memory_total_mib = std::round(static_cast<double>(mem.total) / (1024.0 * 1024.0));
    }
    unsigned int t = 0;
    if (api_->temperature(d, kNvmlTemperatureGpu, &t) == 0) r.temperature_c = static_cast<int>(t);
    nvmlUtilization_t u{};
    if (api_->utilization(d, &u) == 0) r.utilization_gpu = static_cast<int>(u.gpu);
    unsigned int mw = 0;
    if (api_->power(d, &mw) == 0) r.power_w = static_cast<double>(mw) / 1000.0;
    out.push_back(r);
  }
  return out;
}

json::Value DeviceMonitor::read_json() {
  json::Value a = json::Array{};
  for (const auto& r : read()) a.push_back(r.to_json());
  return a;
}

}  // namespace doli::server
