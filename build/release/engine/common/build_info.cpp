#include "common/build_info.h"

namespace doli {

const BuildInfo& build_info() noexcept {
  static constexpr BuildInfo info{
      .version = "0.1.0",
      .git_revision = "d840ef3f7c-dirty",
      .build_type = "Release",
      .cxx_compiler = "GNU 13.3.0",
      .cpu_arch = "znver4",
      .cuda_version = "12.8.61",
      .cuda_archs = "70-real,86-real",
  };
  return info;
}

}  // namespace doli
