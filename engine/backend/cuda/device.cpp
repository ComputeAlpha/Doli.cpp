#include "backend/cuda/device.h"

#include <array>
#include <cstdlib>
#include <cstring>

#include <cuda_runtime.h>

#include "backend/cuda/cuda_check.h"

namespace doli::cuda {

bool pin_device_order() noexcept {
  const char* current = std::getenv("CUDA_DEVICE_ORDER");
  if (current != nullptr) {
    return std::strcmp(current, "PCI_BUS_ID") == 0;
  }
  return ::setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID", 0) == 0;
}

std::vector<DeviceInfo> enumerate_devices() {
  int count = 0;
  const cudaError_t status = cudaGetDeviceCount(&count);
  if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver) {
    (void)cudaGetLastError();
    return {};
  }
  DOLI_CUDA_CHECK(status);

  int previous = 0;
  DOLI_CUDA_CHECK(cudaGetDevice(&previous));

  std::vector<DeviceInfo> devices;
  devices.reserve(static_cast<std::size_t>(count));
  for (int i = 0; i < count; ++i) {
    cudaDeviceProp prop{};
    DOLI_CUDA_CHECK(cudaGetDeviceProperties(&prop, i));

    DeviceInfo info;
    info.index = i;
    info.name = prop.name;
    info.sm_major = prop.major;
    info.sm_minor = prop.minor;
    info.multiprocessors = prop.multiProcessorCount;
    info.total_bytes = prop.totalGlobalMem;

    std::array<char, 32> bus{};
    DOLI_CUDA_CHECK(cudaDeviceGetPCIBusId(bus.data(), static_cast<int>(bus.size()), i));
    info.pci_bus_id = bus.data();

    DOLI_CUDA_CHECK(cudaSetDevice(i));
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    DOLI_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    info.free_bytes = free_bytes;

    devices.push_back(std::move(info));
  }

  DOLI_CUDA_CHECK(cudaSetDevice(previous));
  return devices;
}

bool binary_supports(const DeviceInfo& device) noexcept {
  // Must stay in sync with CMAKE_CUDA_ARCHITECTURES (cmake/DoliToolchain.cmake).
  return device.sm() == 70 || device.sm() == 86;
}

}  // namespace doli::cuda
