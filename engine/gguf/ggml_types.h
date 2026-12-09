#pragma once

#include <cstdint>
#include <optional>
#include <string_view>

namespace doli::gguf {

// Tensor storage types. Values match ggml's enum ggml_type (llama.cpp build
// 12779, ggml/include/ggml.h); they are stored on disk and must not change.
enum class GgmlType : std::uint32_t {
  F32 = 0,
  F16 = 1,
  Q4_0 = 2,
  Q4_1 = 3,
  Q5_0 = 6,
  Q5_1 = 7,
  Q8_0 = 8,
  Q8_1 = 9,
  Q2_K = 10,
  Q3_K = 11,
  Q4_K = 12,
  Q5_K = 13,
  Q6_K = 14,
  Q8_K = 15,
  IQ2_XXS = 16,
  IQ2_XS = 17,
  IQ3_XXS = 18,
  IQ1_S = 19,
  IQ4_NL = 20,
  IQ3_S = 21,
  IQ2_S = 22,
  IQ4_XS = 23,
  I8 = 24,
  I16 = 25,
  I32 = 26,
  I64 = 27,
  F64 = 28,
  IQ1_M = 29,
  BF16 = 30,
  TQ1_0 = 34,
  TQ2_0 = 35,
  MXFP4 = 39,
  NVFP4 = 40,
  Q1_0 = 41,
  Q2_0 = 42,
  F8_E4M3 = 43,
};

struct TypeTraits {
  GgmlType type;
  std::string_view name;
  std::uint32_t block_size;  // elements per block
  std::uint32_t type_size;   // bytes per block
};

// Traits for a raw type id, or nullopt if the id is unknown or retired.
std::optional<TypeTraits> type_traits(std::uint32_t raw_type) noexcept;
const TypeTraits& type_traits(GgmlType type) noexcept;

std::string_view type_name(GgmlType type) noexcept;

}  // namespace doli::gguf
