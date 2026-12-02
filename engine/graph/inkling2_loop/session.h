#pragma once

// A single-sequence forward-pass session, implemented by the CPU reference
// (CpuSession) and the CUDA engine (CudaSession).

#include <cstdint>
#include <span>
#include <vector>

namespace doli::inkling {

class Session {
 public:
  virtual ~Session() = default;

  // Appends tokens and returns soft-capped logits ([n_vocab] floats per
  // returned position): for the last token, or every token when all_logits.
  virtual std::vector<float> decode(std::span<const std::int32_t> tokens,
                                    bool all_logits = false) = 0;
  virtual void reset() = 0;
  virtual std::int64_t n_past() const noexcept = 0;
};

}  // namespace doli::inkling
