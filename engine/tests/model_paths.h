#pragma once

#include <cstdlib>
#include <filesystem>
#include <string>

namespace doli::test {

// Model files live outside the repo. DOLI_MODEL_DIR overrides the default
// ~/models. Tests that need a model call GTEST_SKIP when it is missing.
inline std::filesystem::path model_dir() {
  if (const char* dir = std::getenv("DOLI_MODEL_DIR")) return dir;
  const char* home = std::getenv("HOME");
  return std::filesystem::path(home != nullptr ? home : "/") / "models";
}

inline std::filesystem::path inkling_q4_path() {
  return model_dir() / "inkling-2-mini" / "Inkling-2-Mini-UD-Q4_K_M.gguf";
}

}  // namespace doli::test
