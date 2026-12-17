#pragma once

#include <string>

namespace doli::cpu {

// Instruction-set features the CPU backend cares about, detected at runtime.
struct CpuFeatures {
  bool avx2 = false;
  bool fma = false;
  bool f16c = false;
  bool avx512f = false;
  bool avx512bw = false;
  bool avx512dq = false;
  bool avx512vl = false;
  bool avx512vnni = false;
  bool avx512bf16 = false;
  bool avx512vbmi = false;

  // The engine's CPU baseline (qwen4 spec 17.8, decision 2026-12-17): the
  // AVX-512 subsets Zen 4 and Zen 5 share. There is no AVX2 path.
  bool meets_engine_baseline() const noexcept { return missing().empty(); }
  // Names of the baseline features this CPU lacks, space-separated.
  std::string missing() const;

  std::string to_string() const;
};

const CpuFeatures& detect_features() noexcept;

}  // namespace doli::cpu
