#pragma once

#include <string_view>

namespace doli {

// Values fixed at configure time. The git revision is captured when CMake
// runs, so re-run configure after committing if it must be exact.
struct BuildInfo {
  std::string_view version;
  std::string_view git_revision;
  std::string_view build_type;
  std::string_view cxx_compiler;
  std::string_view cpu_arch;      // -march for host code
  std::string_view cuda_version;  // empty when built without CUDA
  std::string_view cuda_archs;    // e.g. "70-real,86-real"
};

const BuildInfo& build_info() noexcept;

}  // namespace doli
