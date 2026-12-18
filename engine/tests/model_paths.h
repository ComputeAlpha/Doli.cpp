#pragma once

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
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

inline std::filesystem::path qwen4_q4_path() { return model_dir() / "qwen4" / "Qwen4-35B-A3B-Q4_K_M.gguf"; }

inline std::filesystem::path qwen3_embed_path() {
  return model_dir() / "qwen3" / "Qwen3-Embedding-0.6B-Q8_0.gguf";
}

inline std::filesystem::path mmproj_path() {
  return model_dir() / "inkling-2-mini" / "mmproj-F16.gguf";
}
inline std::filesystem::path qwen4_mmproj_path() {
  return model_dir() / "qwen4" / "mmproj-F16.gguf";
}
inline std::filesystem::path qwen3_rerank_path() {
  return model_dir() / "qwen3" / "qwen3-reranker-0.6b-q8_0.gguf";
}

// Checked-in fixtures (eval/oracle, eval/engine_prompts).
inline std::filesystem::path source_dir() { return DOLI_SOURCE_DIR; }
inline std::filesystem::path oracle_dir() {
  return source_dir() / "eval" / "oracle" / "llamacpp-b12779";
}

inline std::string read_file(const std::filesystem::path& p) {
  std::ifstream in(p, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open " + p.string());
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

}  // namespace doli::test
