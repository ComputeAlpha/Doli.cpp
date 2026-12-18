#pragma once

// The MTP block as a drafter for mtp::Speculator (spec qwen4 8.4). The
// session runs the block itself: its cache follows every committed token,
// so there is nothing to inject, and drafting reads the session's state.

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "graph/qwen4/cuda_session.h"
#include "mtp/drafter.h"

namespace doli::qwen4 {

class MtpDrafter final : public mtp::Drafter {
 public:
  explicit MtpDrafter(CudaSession& session) : s_(session) {
    if (!s_.has_mtp()) throw std::invalid_argument("qwen4 MtpDrafter: the session runs no MTP block");
  }
  int device() const noexcept override { return s_.head_device(); }
  void inject(std::int64_t, std::int64_t, const float*, void*) override {}
  std::vector<std::int32_t> draft(std::int32_t anchor, std::int64_t pos0, int n_draft, void*) override {
    if (pos0 != s_.n_past()) throw std::logic_error("qwen4 MtpDrafter: drafts start at the session's position");
    return s_.mtp_draft(anchor, n_draft);
  }
  void reset() override {}

 private:
  CudaSession& s_;
};

}  // namespace doli::qwen4
