#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

#include "gguf/ggml_types.h"
#include "gguf/mapped_file.h"

namespace doli::gguf {

class GgufError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// Metadata value types. Values match gguf's enum gguf_type.
enum class ValueType : std::uint32_t {
  U8 = 0,
  I8 = 1,
  U16 = 2,
  I16 = 3,
  U32 = 4,
  I32 = 5,
  F32 = 6,
  BOOL = 7,
  STRING = 8,
  ARRAY = 9,
  U64 = 10,
  I64 = 11,
  F64 = 12,
};

std::string_view value_type_name(ValueType type) noexcept;

// A metadata array. Scalar elements stay in the file bytes (little endian,
// possibly unaligned); string elements are views into the file. Nested
// arrays are rejected, as in llama.cpp.
struct Array {
  ValueType element_type = ValueType::U8;
  std::uint64_t count = 0;
  std::span<const std::byte> raw;         // scalar elements
  std::vector<std::string_view> strings;  // when element_type == STRING

  // Integer elements of any width as int64; float elements as double; bools.
  std::optional<std::vector<std::int64_t>> as_ints() const;
  std::optional<std::vector<double>> as_floats() const;
  std::optional<std::vector<bool>> as_bools() const;
};

// Variant alternatives are ordered so that index() == ValueType.
using Value = std::variant<std::uint8_t, std::int8_t, std::uint16_t, std::int16_t, std::uint32_t,
                           std::int32_t, float, bool, std::string_view, Array, std::uint64_t,
                           std::int64_t, double>;

inline ValueType value_type(const Value& v) noexcept { return static_cast<ValueType>(v.index()); }

struct TensorInfo {
  std::string_view name;
  GgmlType type = GgmlType::F32;
  std::uint32_t n_dims = 0;
  std::array<std::int64_t, 4> ne{1, 1, 1, 1};  // ggml order: ne[0] is the contiguous dimension
  std::uint64_t offset = 0;                    // relative to the data section
  std::uint64_t n_bytes = 0;
  const std::byte* data = nullptr;

  std::int64_t n_elements() const noexcept { return ne[0] * ne[1] * ne[2] * ne[3]; }
};

class GgufFile {
 public:
  static constexpr std::uint32_t kVersion = 3;
  static constexpr std::uint64_t kDefaultAlignment = 32;

  // Memory-maps and parses a file. Throws GgufError on malformed input.
  static GgufFile open(const std::filesystem::path& path);
  // Parses an in-memory image (used by tests). Takes ownership.
  static GgufFile from_bytes(std::vector<std::byte> image);

  std::uint32_t version() const noexcept { return version_; }
  std::uint64_t alignment() const noexcept { return alignment_; }
  std::uint64_t data_offset() const noexcept { return data_offset_; }
  std::size_t file_size() const noexcept { return bytes().size(); }

  // Metadata in file order.
  const std::vector<std::pair<std::string_view, Value>>& metadata() const noexcept {
    return metadata_;
  }
  const Value* find(std::string_view key) const noexcept;

  // Typed lookups. get_* return nullopt when the key is missing or has an
  // incompatible type; require_* throw GgufError naming the key.
  std::optional<std::int64_t> get_int(std::string_view key) const;  // any integer type
  std::optional<double> get_float(std::string_view key) const;      // F32 or F64
  std::optional<bool> get_bool(std::string_view key) const;
  std::optional<std::string_view> get_string(std::string_view key) const;
  const Array* get_array(std::string_view key) const;

  std::int64_t require_int(std::string_view key) const;
  double require_float(std::string_view key) const;
  bool require_bool(std::string_view key) const;
  std::string_view require_string(std::string_view key) const;
  const Array& require_array(std::string_view key) const;

  // Tensors in file order.
  const std::vector<TensorInfo>& tensors() const noexcept { return tensors_; }
  const TensorInfo* find_tensor(std::string_view name) const noexcept;

 private:
  GgufFile() = default;
  std::span<const std::byte> bytes() const noexcept;
  void parse();

  std::variant<MappedFile, std::vector<std::byte>> storage_;
  std::uint32_t version_ = 0;
  std::uint64_t alignment_ = kDefaultAlignment;
  std::uint64_t data_offset_ = 0;
  std::vector<std::pair<std::string_view, Value>> metadata_;
  std::unordered_map<std::string_view, std::size_t> metadata_index_;
  std::vector<TensorInfo> tensors_;
  std::unordered_map<std::string_view, std::size_t> tensor_index_;
};

}  // namespace doli::gguf
