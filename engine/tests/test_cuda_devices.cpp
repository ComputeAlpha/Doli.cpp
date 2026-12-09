#include <gtest/gtest.h>

#include "backend/cuda/device.h"
#include "backend/cuda/smoke.h"

namespace {

std::vector<doli::cuda::DeviceInfo> devices() {
  doli::cuda::pin_device_order();
  return doli::cuda::enumerate_devices();
}

}  // namespace

TEST(CudaDevices, EnumerationReportsSaneValues) {
  const auto devs = devices();
  if (devs.empty()) GTEST_SKIP() << "no CUDA devices";
  for (const auto& d : devs) {
    EXPECT_FALSE(d.name.empty());
    EXPECT_FALSE(d.pci_bus_id.empty());
    EXPECT_GT(d.total_bytes, 0u);
    EXPECT_LE(d.free_bytes, d.total_bytes);
    EXPECT_GT(d.multiprocessors, 0);
  }
}

// Each device must run the SASS built for its own architecture: sm_70 code
// on the Titan V, sm_86 code on the 3080 Ti.
TEST(CudaDevices, SmokeKernelRunsMatchingArchitecture) {
  const auto devs = devices();
  if (devs.empty()) GTEST_SKIP() << "no CUDA devices";
  for (const auto& d : devs) {
    if (!doli::cuda::binary_supports(d)) {
      ADD_FAILURE() << d.name << " (sm_" << d.sm() << ") is not covered by this build";
      continue;
    }
    const auto r = doli::cuda::run_smoke_kernel(d.index);
    EXPECT_EQ(r.compiled_arch, d.sm() * 10) << d.name;
    EXPECT_TRUE(r.fp16_ok) << d.name;
  }
}

// The target machine has exactly one card of each architecture.
TEST(CudaDevices, TargetMachineHasBothArchitectures) {
  const auto devs = devices();
  if (devs.empty()) GTEST_SKIP() << "no CUDA devices";
  int sm70 = 0;
  int sm86 = 0;
  for (const auto& d : devs) {
    sm70 += d.sm() == 70;
    sm86 += d.sm() == 86;
  }
  EXPECT_EQ(sm70, 1);
  EXPECT_EQ(sm86, 1);
}
