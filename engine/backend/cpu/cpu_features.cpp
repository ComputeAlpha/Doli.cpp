#include "backend/cpu/cpu_features.h"

namespace doli::cpu {

const CpuFeatures& detect_features() noexcept {
  static const CpuFeatures features = [] {
    __builtin_cpu_init();
    CpuFeatures f;
    f.avx2 = __builtin_cpu_supports("avx2");
    f.fma = __builtin_cpu_supports("fma");
    f.f16c = __builtin_cpu_supports("f16c");
    f.avx512f = __builtin_cpu_supports("avx512f");
    f.avx512bw = __builtin_cpu_supports("avx512bw");
    f.avx512dq = __builtin_cpu_supports("avx512dq");
    f.avx512vl = __builtin_cpu_supports("avx512vl");
    f.avx512vnni = __builtin_cpu_supports("avx512vnni");
    f.avx512bf16 = __builtin_cpu_supports("avx512bf16");
    f.avx512vbmi = __builtin_cpu_supports("avx512vbmi");
    return f;
  }();
  return features;
}

std::string CpuFeatures::to_string() const {
  std::string out;
  const auto add = [&out](bool present, const char* name) {
    if (present) {
      if (!out.empty()) out += ' ';
      out += name;
    }
  };
  add(avx2, "avx2");
  add(fma, "fma");
  add(f16c, "f16c");
  add(avx512f, "avx512f");
  add(avx512bw, "avx512bw");
  add(avx512dq, "avx512dq");
  add(avx512vl, "avx512vl");
  add(avx512vnni, "avx512vnni");
  add(avx512bf16, "avx512bf16");
  add(avx512vbmi, "avx512vbmi");
  return out;
}

std::string CpuFeatures::missing() const {
  std::string out;
  const auto need = [&out](bool present, const char* name) {
    if (!present) {
      if (!out.empty()) out += ' ';
      out += name;
    }
  };
  need(avx2, "avx2");
  need(fma, "fma");
  need(f16c, "f16c");
  need(avx512f, "avx512f");
  need(avx512bw, "avx512bw");
  need(avx512dq, "avx512dq");
  need(avx512vl, "avx512vl");
  need(avx512vnni, "avx512vnni");
  need(avx512bf16, "avx512bf16");
  need(avx512vbmi, "avx512vbmi");
  return out;
}

}  // namespace doli::cpu
