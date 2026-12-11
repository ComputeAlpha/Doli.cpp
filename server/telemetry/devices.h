#pragma once
// GPU readings for /api/live and /api/system: memory, temperature,
// utilisation and power per device, from NVML. libnvidia-ml is loaded at run
// time, so the server runs (with no device readings) where it is missing.

#include <mutex>
#include <string>
#include <vector>

#include "common/json.h"

namespace doli::server {

struct DeviceReading {
  int index = 0;  // NVML index (PCI bus order; CUDA's default order may differ)
  std::string name, pci_bus_id;
  double memory_used_mib = 0, memory_total_mib = 0;
  int temperature_c = -1;
  int utilization_gpu = -1;  // percent
  double power_w = -1;
  json::Value to_json() const;
};

class DeviceMonitor {
 public:
  DeviceMonitor();
  ~DeviceMonitor();
  DeviceMonitor(const DeviceMonitor&) = delete;
  DeviceMonitor& operator=(const DeviceMonitor&) = delete;

  bool available() const noexcept { return lib_ != nullptr; }
  const std::string& error() const noexcept { return error_; }
  // Empty when NVML is not available.
  std::vector<DeviceReading> read();
  json::Value read_json();

 private:
  void* lib_ = nullptr;
  std::string error_;
  std::mutex mu_;
  struct Api;
  Api* api_ = nullptr;
};

}  // namespace doli::server
