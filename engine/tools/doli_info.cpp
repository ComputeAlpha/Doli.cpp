// doli-info: prints build metadata, CPU features and CUDA devices, and runs a
// smoke kernel on each GPU to confirm the right code object loads.
//
//   doli-info [--model inkling.gguf]
//
// With --model it also prints the memory the CPU configuration needs (qwen4
// spec 17.1): the weights, read from the mapped file, and the caches of each
// context mode, against the RAM installed.
//
// Exit status: 0 if the machine meets the engine baseline, 1 otherwise.

#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <string>

#include "backend/cpu/cpu_features.h"
#include "common/build_info.h"
#include "gguf/gguf.h"
#include "graph/inkling2_loop/fast_cpu_session.h"
#include "graph/inkling2_loop/model.h"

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

// MemTotal and MemAvailable from /proc/meminfo, in bytes.
std::pair<double, double> meminfo() {
  std::ifstream in("/proc/meminfo");
  std::string key;
  double kb = 0, total = 0, avail = 0;
  std::string unit;
  while (in >> key >> kb >> unit) {
    if (key == "MemTotal:") total = kb * 1024;
    if (key == "MemAvailable:") avail = kb * 1024;
  }
  return {total, avail};
}

void report_memory(const char* model_path) {
  namespace ink = doli::inkling;
  const auto [total, avail] = meminfo();
  std::printf("\nMemory\n  RAM        : %.1f GiB installed, %.1f GiB available\n",
              total / (kMiB * 1024), avail / (kMiB * 1024));
  const auto file = doli::gguf::GgufFile::open(model_path);
  const auto model = ink::Model::load(file);
  const double weights = static_cast<double>(std::filesystem::file_size(model_path));
  std::printf("  model      : %s, %.1f GiB (mapped; resident while running on the CPU)\n",
              std::filesystem::path(model_path).filename().c_str(), weights / (kMiB * 1024));
  std::printf("  CPU configuration (--devices cpu):\n");
  for (const auto& [name, ctx] : {std::pair{"32k", 32768}, {"64k", 65536}, {"128k", 131072}}) {
    ink::FastCpuSession::Options o;
    o.max_ctx = ctx;
    const double kv = static_cast<double>(ink::FastCpuSession::kv_bytes_for(model.hp, o));
    const double need = weights + kv + 1.0 * kMiB * 1024;  // 1 GiB working set and runtime
    std::printf("    %-5s  caches %5.1f GiB, about %5.1f GiB in all  %s\n", name,
                kv / (kMiB * 1024), need / (kMiB * 1024),
                need <= total ? (need <= avail ? "fits" : "fits once memory is freed")
                              : "DOES NOT FIT");
  }
  std::printf("  one card (--devices N): experts that do not fit the card stay in pinned RAM\n"
              "    (at most %.1f GiB), plus the mapped file while loading\n",
              weights / (kMiB * 1024));
}

}  // namespace

int main(int argc, char** argv) {
  const char* model_path = nullptr;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
      model_path = argv[++i];
    } else {
      std::fprintf(stderr, "usage: doli-info [--model inkling.gguf]\n");
      return 2;
    }
  }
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
                cpu.meets_engine_baseline()
                    ? "ok"
                    : ("MISSING " + cpu.missing() + " (the CPU and one-card configurations need them)").c_str());

    std::printf("\nGPU\n");
    const bool gpu_ok = report_cuda();
    if (model_path) report_memory(model_path);

    return cpu.meets_engine_baseline() && gpu_ok ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "doli-info: %s\n", e.what());
    return 1;
  }
}
