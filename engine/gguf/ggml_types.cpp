#include "gguf/ggml_types.h"

#include <array>

namespace doli::gguf {
namespace {

// Block sizes and bytes per block, from llama.cpp build 12779
// (gguf-py GGML_QUANT_SIZES / ggml type_traits).
constexpr std::array kTraits = {
    TypeTraits{GgmlType::F32, "F32", 1, 4},
    TypeTraits{GgmlType::F16, "F16", 1, 2},
    TypeTraits{GgmlType::Q4_0, "Q4_0", 32, 18},
    TypeTraits{GgmlType::Q4_1, "Q4_1", 32, 20},
    TypeTraits{GgmlType::Q5_0, "Q5_0", 32, 22},
    TypeTraits{GgmlType::Q5_1, "Q5_1", 32, 24},
    TypeTraits{GgmlType::Q8_0, "Q8_0", 32, 34},
    TypeTraits{GgmlType::Q8_1, "Q8_1", 32, 36},
    TypeTraits{GgmlType::Q2_K, "Q2_K", 256, 84},
    TypeTraits{GgmlType::Q3_K, "Q3_K", 256, 110},
    TypeTraits{GgmlType::Q4_K, "Q4_K", 256, 144},
    TypeTraits{GgmlType::Q5_K, "Q5_K", 256, 176},
    TypeTraits{GgmlType::Q6_K, "Q6_K", 256, 210},
    TypeTraits{GgmlType::Q8_K, "Q8_K", 256, 292},
    TypeTraits{GgmlType::IQ2_XXS, "IQ2_XXS", 256, 66},
    TypeTraits{GgmlType::IQ2_XS, "IQ2_XS", 256, 74},
    TypeTraits{GgmlType::IQ3_XXS, "IQ3_XXS", 256, 98},
    TypeTraits{GgmlType::IQ1_S, "IQ1_S", 256, 50},
    TypeTraits{GgmlType::IQ4_NL, "IQ4_NL", 32, 18},
    TypeTraits{GgmlType::IQ3_S, "IQ3_S", 256, 110},
    TypeTraits{GgmlType::IQ2_S, "IQ2_S", 256, 82},
    TypeTraits{GgmlType::IQ4_XS, "IQ4_XS", 256, 136},
    TypeTraits{GgmlType::I8, "I8", 1, 1},
    TypeTraits{GgmlType::I16, "I16", 1, 2},
    TypeTraits{GgmlType::I32, "I32", 1, 4},
    TypeTraits{GgmlType::I64, "I64", 1, 8},
    TypeTraits{GgmlType::F64, "F64", 1, 8},
    TypeTraits{GgmlType::IQ1_M, "IQ1_M", 256, 56},
    TypeTraits{GgmlType::BF16, "BF16", 1, 2},
    TypeTraits{GgmlType::TQ1_0, "TQ1_0", 256, 54},
    TypeTraits{GgmlType::TQ2_0, "TQ2_0", 256, 66},
    TypeTraits{GgmlType::MXFP4, "MXFP4", 32, 17},
    TypeTraits{GgmlType::NVFP4, "NVFP4", 64, 36},
    TypeTraits{GgmlType::Q1_0, "Q1_0", 128, 18},
    TypeTraits{GgmlType::Q2_0, "Q2_0", 64, 18},
    TypeTraits{GgmlType::F8_E4M3, "F8_E4M3", 1, 1},
};

constexpr std::size_t kMaxTypeId = 64;

constexpr auto kIndex = [] {
  std::array<int, kMaxTypeId> index{};
  index.fill(-1);
  for (std::size_t i = 0; i < kTraits.size(); ++i) {
    index[static_cast<std::size_t>(kTraits[i].type)] = static_cast<int>(i);
  }
  return index;
}();

}  // namespace

std::optional<TypeTraits> type_traits(std::uint32_t raw_type) noexcept {
  if (raw_type >= kMaxTypeId || kIndex[raw_type] < 0) {
    return std::nullopt;
  }
  return kTraits[static_cast<std::size_t>(kIndex[raw_type])];
}

const TypeTraits& type_traits(GgmlType type) noexcept {
  // Every enumerator is in kTraits (checked by tests).
  return kTraits[static_cast<std::size_t>(kIndex[static_cast<std::size_t>(type)])];
}

std::string_view type_name(GgmlType type) noexcept { return type_traits(type).name; }

}  // namespace doli::gguf
