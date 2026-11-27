// doli-info: prints build metadata, CPU features and CUDA devices, and runs a
// smoke kernel on each GPU to confirm the right code object loads.
//
// Exit status: 0 if the machine meets the engine baseline, 1 otherwise.

#include <cstdio>
#include <exception>

#include "backend/cpu/cpu_features.h"
#include "common/build_info.h"

#ifdef DOLI_WITH_CUDA
#include "backend/cuda/device.h"
#include "backend/cuda/smoke.h"
#endif

namespace {

constexpr double kMiB = 1024.0 * 1024.0;

bool report_cuda() {
#ifdef DOLI_WITH_CUDA
  if (!doli::cuda::pin_device_order()) {
    std::printf(
        "  warning: CUDA_DEVICE_ORDER is not PCI_BUS_ID; ordinals may not match nvidia-smi\n");
  }
  const auto devices = doli::cuda::enumerate_devices();
  if (devices.empty()) {
    std::printf("  no CUDA devices\n");
    return false;
  }
  bool ok = true;
  for (const auto& d : devices) {
    std::printf("  [%d] %-26s sm_%d  %3d SMs  %s  %8.0f / %8.0f MiB free\n", d.index,
                d.name.c_str(), d.sm(), d.multiprocessors, d.pci_bus_id.c_str(),
                static_cast<double>(d.free_bytes) / kMiB,
                static_cast<double>(d.total_bytes) / kMiB);
    if (!doli::cuda::binary_supports(d)) {
      std::printf("      not supported by this build\n");
      ok = false;
      continue;
    }
    const auto smoke = doli::cuda::run_smoke_kernel(d.index);
    const bool arch_ok = smoke.compiled_arch == d.sm() * 10;
    std::printf("      smoke kernel: ran sm_%d code, fp16 %s  -> %s\n", smoke.compiled_arch / 10,
                smoke.fp16_ok ? "ok" : "MISMATCH", arch_ok && smoke.fp16_ok ? "ok" : "FAIL");
    ok = ok && arch_ok && smoke.fp16_ok;
  }
  return ok;
#else
  std::printf("  built without CUDA\n");
  return true;
#endif
}

}  // namespace

int main() {
  try {
    const auto& b = doli::build_info();
    std::printf("Doli %.*s (%.*s, %.*s)\n", static_cast<int>(b.version.size()), b.version.data(),
                static_cast<int>(b.git_revision.size()), b.git_revision.data(),
                static_cast<int>(b.build_type.size()), b.build_type.data());
    std::printf("  compiler   : %.*s, -march=%.*s\n", static_cast<int>(b.cxx_compiler.size()),
                b.cxx_compiler.data(), static_cast<int>(b.cpu_arch.size()), b.cpu_arch.data());
    if (!b.cuda_version.empty()) {
      std::printf("  cuda       : %.*s, archs %.*s\n", static_cast<int>(b.cuda_version.size()),
                  b.cuda_version.data(), static_cast<int>(b.cuda_archs.size()),
                  b.cuda_archs.data());
    }

    const auto& cpu = doli::cpu::detect_features();
    std::printf("\nCPU\n  features   : %s\n  baseline   : %s\n", cpu.to_string().c_str(),
                cpu.meets_engine_baseline() ? "ok" : "MISSING required AVX-512 features");

    std::printf("\nGPU\n");
    const bool gpu_ok = report_cuda();

    return cpu.meets_engine_baseline() && gpu_ok ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "doli-info: %s\n", e.what());
    return 1;
  }
}
