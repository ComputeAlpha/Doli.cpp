#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace doli::cuda {

struct DeviceInfo {
  int index = -1;  // CUDA runtime ordinal (PCI bus order, see below)
  std::string name;
  std::string pci_bus_id;  // e.g. "0000:01:00.0"
  int sm_major = 0;
  int sm_minor = 0;
  int multiprocessors = 0;
  std::size_t total_bytes = 0;
  std::size_t free_bytes = 0;  // at enumeration time

  int sm() const noexcept { return sm_major * 10 + sm_minor; }
};

// Pins CUDA_DEVICE_ORDER=PCI_BUS_ID unless the caller already set it, so
// device ordinals match nvidia-smi. Must run before the first CUDA call;
// returns false if the CUDA runtime was already initialised with another
// order.
bool pin_device_order() noexcept;

// Enumerates devices and queries their properties and free memory.
//
// Initialisation only: device-property and memory queries cost up to
// ~2 ms each on the 3080 Ti and are forbidden on the per-token path
// (spec 5.3, rule 1). Callers cache the result.
std::vector<DeviceInfo> enumerate_devices();

// True if this binary contains SASS for the device's architecture.
bool binary_supports(const DeviceInfo& device) noexcept;

}  // namespace doli::cuda
