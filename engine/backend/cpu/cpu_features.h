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

  // The engine requires the AVX-512 subset used by the quantized kernels.
  bool meets_engine_baseline() const noexcept {
    return avx2 && fma && f16c && avx512f && avx512bw && avx512dq && avx512vl && avx512vnni;
  }

  std::string to_string() const;
};

const CpuFeatures& detect_features() noexcept;

}  // namespace doli::cpu
