#include "gguf/gguf.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>
#include <numeric>
#include <type_traits>

namespace doli::gguf {

static_assert(std::endian::native == std::endian::little, "GGUF parsing assumes little endian");

namespace {

constexpr std::uint64_t kMaxTensors = 1u << 20;
constexpr std::uint64_t kMaxKeys = 1u << 20;
constexpr std::uint32_t kMaxDims = 4;

std::size_t scalar_size(ValueType t) {
  switch (t) {
    case ValueType::U8:
    case ValueType::I8:
    case ValueType::BOOL:
      return 1;
    case ValueType::U16:
    case ValueType::I16:
      return 2;
    case ValueType::U32:
    case ValueType::I32:
    case ValueType::F32:
      return 4;
    case ValueType::U64:
    case ValueType::I64:
    case ValueType::F64:
      return 8;
    case ValueType::STRING:
    case ValueType::ARRAY:
      return 0;
  }
  return 0;
}

bool is_valid_value_type(std::uint32_t raw) {
  return raw <= static_cast<std::uint32_t>(ValueType::F64);
}

// Bounds-checked little-endian reader over the file image.
class Cursor {
 public:
  explicit Cursor(std::span<const std::byte> bytes) : bytes_(bytes) {}

  std::size_t pos() const noexcept { return pos_; }
  std::size_t remaining() const noexcept { return bytes_.size() - pos_; }

  template <typename T>
  T read(const char* what) {
    static_assert(std::is_trivially_copyable_v<T>);
    need(sizeof(T), what);
    T value;
    std::memcpy(&value, bytes_.data() + pos_, sizeof(T));
    pos_ += sizeof(T);
    return value;
  }

  std::span<const std::byte> take(std::uint64_t n, const char* what) {
    need(n, what);
    auto out = bytes_.subspan(pos_, static_cast<std::size_t>(n));
    pos_ += static_cast<std::size_t>(n);
    return out;
  }

  std::string_view read_string(const char* what) {
    const auto len = read<std::uint64_t>(what);
    const auto span = take(len, what);
    return {reinterpret_cast<const char*>(span.data()), span.size()};
  }

  [[noreturn]] void fail(const std::string& msg) const {
    throw GgufError("GGUF: " + msg + " (at byte " + std::to_string(pos_) + ")");
  }

 private:
  void need(std::uint64_t n, const char* what) const {
    if (n > remaining()) {
      fail(std::string("truncated while reading ") + what);
    }
  }

  std::span<const std::byte> bytes_;
  std::size_t pos_ = 0;
};

Value read_scalar(Cursor& c, ValueType t) {
  switch (t) {
    case ValueType::U8:
      return c.read<std::uint8_t>("u8");
    case ValueType::I8:
      return c.read<std::int8_t>("i8");
    case ValueType::U16:
      return c.read<std::uint16_t>("u16");
    case ValueType::I16:
      return c.read<std::int16_t>("i16");
    case ValueType::U32:
      return c.read<std::uint32_t>("u32");
    case ValueType::I32:
      return c.read<std::int32_t>("i32");
    case ValueType::F32:
      return c.read<float>("f32");
    case ValueType::BOOL: {
      const auto b = c.read<std::uint8_t>("bool");
      if (b > 1) c.fail("bool value is not 0 or 1");
      return b == 1;
    }
    case ValueType::STRING:
      return c.read_string("string");
    case ValueType::U64:
      return c.read<std::uint64_t>("u64");
    case ValueType::I64:
      return c.read<std::int64_t>("i64");
    case ValueType::F64:
      return c.read<double>("f64");
    case ValueType::ARRAY:
      break;
  }
  c.fail("unexpected value type");
}

Value read_value(Cursor& c, ValueType t) {
  if (t != ValueType::ARRAY) {
    return read_scalar(c, t);
  }
  const auto raw_elem = c.read<std::uint32_t>("array element type");
  if (!is_valid_value_type(raw_elem))
    c.fail("invalid array element type " + std::to_string(raw_elem));
  const auto elem = static_cast<ValueType>(raw_elem);
  if (elem == ValueType::ARRAY) c.fail("nested arrays are not supported");

  Array a;
  a.element_type = elem;
  a.count = c.read<std::uint64_t>("array length");
  if (elem == ValueType::STRING) {
    // Each string needs at least its 8-byte length prefix.
    if (a.count > c.remaining() / 8) c.fail("string array length exceeds file size");
    a.strings.reserve(static_cast<std::size_t>(a.count));
    for (std::uint64_t i = 0; i < a.count; ++i) {
      a.strings.push_back(c.read_string("array string"));
    }
  } else {
    const std::size_t size = scalar_size(elem);
    if (a.count > c.remaining() / size) c.fail("array length exceeds file size");
    a.raw = c.take(a.count * size, "array data");
    if (elem == ValueType::BOOL) {
      for (std::byte b : a.raw) {
        if (std::to_integer<unsigned>(b) > 1) c.fail("bool array value is not 0 or 1");
      }
    }
  }
  return a;
}

template <typename T>
T load(const std::byte* p) {
  T v;
  std::memcpy(&v, p, sizeof(T));
  return v;
}

// a * b with overflow detection on non-negative values.
bool mul_overflows(std::uint64_t a, std::uint64_t b, std::uint64_t& out) {
  return __builtin_mul_overflow(a, b, &out);
}

}  // namespace

std::string_view value_type_name(ValueType type) noexcept {
  switch (type) {
    case ValueType::U8:
      return "u8";
    case ValueType::I8:
      return "i8";
    case ValueType::U16:
      return "u16";
    case ValueType::I16:
      return "i16";
    case ValueType::U32:
      return "u32";
    case ValueType::I32:
      return "i32";
    case ValueType::F32:
      return "f32";
    case ValueType::BOOL:
      return "bool";
    case ValueType::STRING:
      return "string";
    case ValueType::ARRAY:
      return "array";
    case ValueType::U64:
      return "u64";
    case ValueType::I64:
      return "i64";
    case ValueType::F64:
      return "f64";
  }
  return "unknown";
}

// ---------------------------------------------------------------------------
// Array
// ---------------------------------------------------------------------------

std::optional<std::vector<std::int64_t>> Array::as_ints() const {
  const std::size_t size = scalar_size(element_type);
  std::vector<std::int64_t> out;
  out.reserve(static_cast<std::size_t>(count));
  for (std::size_t i = 0; i < count; ++i) {
    const std::byte* p = raw.data() + i * size;
    switch (element_type) {
      case ValueType::U8:
        out.push_back(load<std::uint8_t>(p));
        break;
      case ValueType::I8:
        out.push_back(load<std::int8_t>(p));
        break;
      case ValueType::U16:
        out.push_back(load<std::uint16_t>(p));
        break;
      case ValueType::I16:
        out.push_back(load<std::int16_t>(p));
        break;
      case ValueType::U32:
        out.push_back(load<std::uint32_t>(p));
        break;
      case ValueType::I32:
        out.push_back(load<std::int32_t>(p));
        break;
      case ValueType::I64:
        out.push_back(load<std::int64_t>(p));
        break;
      case ValueType::U64: {
        const auto v = load<std::uint64_t>(p);
        if (v > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
          return std::nullopt;
        }
        out.push_back(static_cast<std::int64_t>(v));
        break;
      }
      default:
        return std::nullopt;
    }
  }
  return out;
}

std::optional<std::vector<double>> Array::as_floats() const {
  std::vector<double> out;
  out.reserve(static_cast<std::size_t>(count));
  for (std::size_t i = 0; i < count; ++i) {
    if (element_type == ValueType::F32) {
      out.push_back(load<float>(raw.data() + i * 4));
    } else if (element_type == ValueType::F64) {
      out.push_back(load<double>(raw.data() + i * 8));
    } else {
      return std::nullopt;
    }
  }
  return out;
}

std::optional<std::vector<bool>> Array::as_bools() const {
  if (element_type != ValueType::BOOL) return std::nullopt;
  std::vector<bool> out;
  out.reserve(static_cast<std::size_t>(count));
  for (std::byte b : raw) out.push_back(std::to_integer<unsigned>(b) != 0);
  return out;
}

// ---------------------------------------------------------------------------
// GgufFile
// ---------------------------------------------------------------------------

GgufFile GgufFile::open(const std::filesystem::path& path) {
  GgufFile f;
  try {
    f.storage_ = MappedFile(path);
    f.parse();
  } catch (const GgufError& e) {
    throw GgufError(path.string() + ": " + e.what());
  } catch (const std::runtime_error& e) {
    throw GgufError(e.what());
  }
  return f;
}

GgufFile GgufFile::from_bytes(std::vector<std::byte> image) {
  GgufFile f;
  f.storage_ = std::move(image);
  f.parse();
  return f;
}

std::span<const std::byte> GgufFile::bytes() const noexcept {
  if (const auto* m = std::get_if<MappedFile>(&storage_)) return m->bytes();
  const auto& v = std::get<std::vector<std::byte>>(storage_);
  return {v.data(), v.size()};
}

void GgufFile::parse() {
  const auto image = bytes();
  Cursor c(image);

  const auto magic = c.take(4, "magic");
  if (std::memcmp(magic.data(), "GGUF", 4) != 0) c.fail("not a GGUF file (bad magic)");

  version_ = c.read<std::uint32_t>("version");
  if (version_ != kVersion) c.fail("unsupported GGUF version " + std::to_string(version_));

  const auto n_tensors = c.read<std::uint64_t>("tensor count");
  const auto n_kv = c.read<std::uint64_t>("metadata count");
  if (n_tensors > kMaxTensors) c.fail("tensor count too large: " + std::to_string(n_tensors));
  if (n_kv > kMaxKeys) c.fail("metadata count too large: " + std::to_string(n_kv));

  // Metadata
  metadata_.reserve(static_cast<std::size_t>(n_kv));
  for (std::uint64_t i = 0; i < n_kv; ++i) {
    const auto key = c.read_string("metadata key");
    if (key.empty()) c.fail("empty metadata key");
    const auto raw_type = c.read<std::uint32_t>("metadata type");
    if (!is_valid_value_type(raw_type)) {
      c.fail("invalid type " + std::to_string(raw_type) + " for key '" + std::string(key) + "'");
    }
    Value value = read_value(c, static_cast<ValueType>(raw_type));
    if (!metadata_index_.emplace(key, metadata_.size()).second) {
      c.fail("duplicate metadata key '" + std::string(key) + "'");
    }
    metadata_.emplace_back(key, std::move(value));
  }

  if (const Value* a = find("general.alignment")) {
    const auto* v = std::get_if<std::uint32_t>(a);
    if (v == nullptr || *v == 0 || !std::has_single_bit(*v)) {
      c.fail("general.alignment must be a u32 power of two");
    }
    alignment_ = *v;
  }

  // Tensor directory
  tensors_.reserve(static_cast<std::size_t>(n_tensors));
  for (std::uint64_t i = 0; i < n_tensors; ++i) {
    TensorInfo t;
    t.name = c.read_string("tensor name");
    if (t.name.empty()) c.fail("empty tensor name");
    const std::string name(t.name);

    t.n_dims = c.read<std::uint32_t>("tensor n_dims");
    if (t.n_dims == 0 || t.n_dims > kMaxDims) c.fail("tensor '" + name + "' has invalid n_dims");
    for (std::uint32_t d = 0; d < t.n_dims; ++d) {
      const auto ne = c.read<std::int64_t>("tensor dim");
      if (ne < 0) c.fail("tensor '" + name + "' has a negative dimension");
      t.ne[d] = ne;
    }

    const auto raw_type = c.read<std::uint32_t>("tensor type");
    const auto traits = type_traits(raw_type);
    if (!traits) c.fail("tensor '" + name + "' has unknown type " + std::to_string(raw_type));
    t.type = traits->type;
    t.offset = c.read<std::uint64_t>("tensor offset");

    if (t.ne[0] % traits->block_size != 0) {
      c.fail("tensor '" + name + "' row length is not a multiple of the " +
             std::string(traits->name) + " block size");
    }
    std::uint64_t bytes = static_cast<std::uint64_t>(t.ne[0]) / traits->block_size;
    if (mul_overflows(bytes, traits->type_size, bytes) ||
        mul_overflows(bytes, static_cast<std::uint64_t>(t.ne[1]), bytes) ||
        mul_overflows(bytes, static_cast<std::uint64_t>(t.ne[2]), bytes) ||
        mul_overflows(bytes, static_cast<std::uint64_t>(t.ne[3]), bytes)) {
      c.fail("tensor '" + name + "' size overflows");
    }
    t.n_bytes = bytes;

    if (!tensor_index_.emplace(t.name, tensors_.size()).second) {
      c.fail("duplicate tensor name '" + name + "'");
    }
    tensors_.push_back(t);
  }

  // Data section starts at the next alignment boundary.
  const std::uint64_t header_end = c.pos();
  data_offset_ = (header_end + alignment_ - 1) / alignment_ * alignment_;
  if (!tensors_.empty() && data_offset_ > image.size())
    c.fail("data section starts past end of file");
  const std::uint64_t data_size = image.size() > data_offset_ ? image.size() - data_offset_ : 0;

  for (auto& t : tensors_) {
    if (t.offset % alignment_ != 0) {
      throw GgufError("GGUF: tensor '" + std::string(t.name) + "' offset is not aligned");
    }
    if (t.offset > data_size || t.n_bytes > data_size - t.offset) {
      throw GgufError("GGUF: tensor '" + std::string(t.name) + "' extends past end of file");
    }
    t.data = image.data() + data_offset_ + t.offset;
  }

  // No two tensors may share bytes.
  std::vector<const TensorInfo*> by_offset;
  by_offset.reserve(tensors_.size());
  for (const auto& t : tensors_) by_offset.push_back(&t);
  std::sort(by_offset.begin(), by_offset.end(),
            [](const TensorInfo* a, const TensorInfo* b) { return a->offset < b->offset; });
  for (std::size_t i = 1; i < by_offset.size(); ++i) {
    const auto* prev = by_offset[i - 1];
    if (prev->offset + prev->n_bytes > by_offset[i]->offset) {
      throw GgufError("GGUF: tensors '" + std::string(prev->name) + "' and '" +
                      std::string(by_offset[i]->name) + "' overlap");
    }
  }
}

const Value* GgufFile::find(std::string_view key) const noexcept {
  const auto it = metadata_index_.find(key);
  return it == metadata_index_.end() ? nullptr : &metadata_[it->second].second;
}

std::optional<std::int64_t> GgufFile::get_int(std::string_view key) const {
  const Value* v = find(key);
  if (v == nullptr) return std::nullopt;
  return std::visit(
      [](const auto& x) -> std::optional<std::int64_t> {
        using T = std::decay_t<decltype(x)>;
        if constexpr (std::is_same_v<T, std::uint64_t>) {
          if (x > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
            return std::nullopt;
          }
          return static_cast<std::int64_t>(x);
        } else if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
          return static_cast<std::int64_t>(x);
        } else {
          return std::nullopt;
        }
      },
      *v);
}

std::optional<double> GgufFile::get_float(std::string_view key) const {
  const Value* v = find(key);
  if (v == nullptr) return std::nullopt;
  if (const auto* f = std::get_if<float>(v)) return *f;
  if (const auto* d = std::get_if<double>(v)) return *d;
  return std::nullopt;
}

std::optional<bool> GgufFile::get_bool(std::string_view key) const {
  const Value* v = find(key);
  if (v == nullptr) return std::nullopt;
  if (const auto* b = std::get_if<bool>(v)) return *b;
  return std::nullopt;
}

std::optional<std::string_view> GgufFile::get_string(std::string_view key) const {
  const Value* v = find(key);
  if (v == nullptr) return std::nullopt;
  if (const auto* s = std::get_if<std::string_view>(v)) return *s;
  return std::nullopt;
}

const Array* GgufFile::get_array(std::string_view key) const {
  const Value* v = find(key);
  return v == nullptr ? nullptr : std::get_if<Array>(v);
}

namespace {
[[noreturn]] void missing(std::string_view key, const char* expected) {
  throw GgufError("GGUF: metadata key '" + std::string(key) + "' is missing or not " + expected);
}
}  // namespace

std::int64_t GgufFile::require_int(std::string_view key) const {
  if (auto v = get_int(key)) return *v;
  missing(key, "an integer");
}

double GgufFile::require_float(std::string_view key) const {
  if (auto v = get_float(key)) return *v;
  missing(key, "a float");
}

bool GgufFile::require_bool(std::string_view key) const {
  if (auto v = get_bool(key)) return *v;
  missing(key, "a bool");
}

std::string_view GgufFile::require_string(std::string_view key) const {
  if (auto v = get_string(key)) return *v;
  missing(key, "a string");
}

const Array& GgufFile::require_array(std::string_view key) const {
  if (const Array* a = get_array(key)) return *a;
  missing(key, "an array");
}

const TensorInfo* GgufFile::find_tensor(std::string_view name) const noexcept {
  const auto it = tensor_index_.find(name);
  return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
}

}  // namespace doli::gguf
