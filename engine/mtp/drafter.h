#pragma once

// What the speculative loop needs from a drafter, independent of its
// backend. A drafter lives next to the target's head (same device, same
// stream); `stream` is the target's head_stream_handle() (null on the CPU).

#include <cstdint>
#include <vector>

namespace doli::mtp {

class Drafter {
 public:
  virtual ~Drafter() = default;

  // Device the drafter runs on (-1: the CPU).
  virtual int device() const noexcept = 0;
  // Injects positions p0 .. p0+n-1 from the target's features.
  virtual void inject(std::int64_t p0, std::int64_t n, const float* features, void* stream) = 0;
  // Drafts n_draft tokens after `anchor` at pos0 (positions < pos0 injected).
  virtual std::vector<std::int32_t> draft(std::int32_t anchor, std::int64_t pos0, int n_draft,
                                          void* stream) = 0;
  virtual void reset() = 0;
};

}  // namespace doli::mtp
