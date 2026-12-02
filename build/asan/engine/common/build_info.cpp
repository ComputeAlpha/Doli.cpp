#include "common/build_info.h"

namespace doli {

const BuildInfo& build_info() noexcept {
  static constexpr BuildInfo info{
      .version = "0.1.0",
      .git_revision = "58efc334e8-dirty",
      .build_type = "Debug",
      .cxx_compiler = "GNU 13.3.0",
      .cpu_arch = "znver4",
      .cuda_version = "",
      .cuda_archs = "",
  };
  return info;
}

}  // namespace doli
