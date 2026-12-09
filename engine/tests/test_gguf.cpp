// GGUF parser tests on synthetic images. No model files needed.

#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "gguf/gguf.h"

namespace {

using doli::gguf::GgmlType;
using doli::gguf::GgufError;
using doli::gguf::GgufFile;
using doli::gguf::ValueType;

// Builds GGUF v3 images byte by byte.
class Builder {
 public:
  explicit Builder(std::uint32_t version = 3) {
    raw("GGUF", 4);
    put<std::uint32_t>(version);
    counts_pos_ = header_.size();
    put<std::uint64_t>(0);  // tensor count, patched in build()
    put<std::uint64_t>(0);  // kv count, patched in build()
  }

  template <typename T>
  Builder& kv(const std::string& key, ValueType type, T value) {
    key_header(key, type);
    put<T>(value);
    return *this;
  }
  Builder& kv_string(const std::string& key, const std::string& value) {
    key_header(key, ValueType::STRING);
    str(value);
    return *this;
  }
  template <typename T>
  Builder& kv_array(const std::string& key, ValueType elem, const std::vector<T>& values) {
    key_header(key, ValueType::ARRAY);
    put<std::uint32_t>(static_cast<std::uint32_t>(elem));
    put<std::uint64_t>(values.size());
    for (const auto& v : values) put<T>(v);
    return *this;
  }
  Builder& kv_string_array(const std::string& key, const std::vector<std::string>& values) {
    key_header(key, ValueType::ARRAY);
    put<std::uint32_t>(static_cast<std::uint32_t>(ValueType::STRING));
    put<std::uint64_t>(values.size());
    for (const auto& v : values) str(v);
    return *this;
  }
  // Raw access for malformed cases.
  Builder& key_header(const std::string& key, ValueType type) {
    ++n_kv_;
    str(key);
    put<std::uint32_t>(static_cast<std::uint32_t>(type));
    return *this;
  }

  // Adds a tensor whose data is `data` (padded to alignment in the data section).
  Builder& tensor(const std::string& name, std::uint32_t raw_type, std::vector<std::int64_t> ne,
                  std::vector<std::byte> data, std::int64_t offset_override = -1) {
    Tensor t{name, raw_type, std::move(ne), std::move(data), offset_override};
    tensors_.push_back(std::move(t));
    return *this;
  }

  std::vector<std::byte> build(std::uint64_t alignment = 32) {
    std::vector<std::byte> out = header_;
    patch<std::uint64_t>(out, counts_pos_, tensors_.size());
    patch<std::uint64_t>(out, counts_pos_ + 8, n_kv_);

    std::vector<std::byte> data;
    for (const auto& t : tensors_) {
      while (data.size() % alignment != 0) data.push_back(std::byte{0});
      const std::uint64_t offset =
          t.offset_override >= 0 ? static_cast<std::uint64_t>(t.offset_override) : data.size();
      data.insert(data.end(), t.data.begin(), t.data.end());

      append_str(out, t.name);
      append<std::uint32_t>(out, static_cast<std::uint32_t>(t.ne.size()));
      for (auto n : t.ne) append<std::int64_t>(out, n);
      append<std::uint32_t>(out, t.raw_type);
      append<std::uint64_t>(out, offset);
    }
    while (out.size() % alignment != 0) out.push_back(std::byte{0});
    out.insert(out.end(), data.begin(), data.end());
    return out;
  }

 private:
  struct Tensor {
    std::string name;
    std::uint32_t raw_type;
    std::vector<std::int64_t> ne;
    std::vector<std::byte> data;
    std::int64_t offset_override;
  };

  template <typename T>
  static void append(std::vector<std::byte>& out, T v) {
    const auto* p = reinterpret_cast<const std::byte*>(&v);
    out.insert(out.end(), p, p + sizeof(T));
  }
  static void append_str(std::vector<std::byte>& out, const std::string& s) {
    append<std::uint64_t>(out, s.size());
    const auto* p = reinterpret_cast<const std::byte*>(s.data());
    out.insert(out.end(), p, p + s.size());
  }
  template <typename T>
  static void patch(std::vector<std::byte>& out, std::size_t pos, T v) {
    std::memcpy(out.data() + pos, &v, sizeof(T));
  }
  template <typename T>
  void put(T v) {
    append<T>(header_, v);
  }
  void str(const std::string& s) { append_str(header_, s); }
  void raw(const char* p, std::size_t n) {
    const auto* b = reinterpret_cast<const std::byte*>(p);
    header_.insert(header_.end(), b, b + n);
  }

  std::vector<std::byte> header_;
  std::size_t counts_pos_ = 0;
  std::uint64_t n_kv_ = 0;
  std::vector<Tensor> tensors_;
};

std::vector<std::byte> f32_bytes(const std::vector<float>& v) {
  std::vector<std::byte> out(v.size() * 4);
  std::memcpy(out.data(), v.data(), out.size());
  return out;
}

constexpr std::uint32_t kF32 = 0;
constexpr std::uint32_t kQ8_0 = 8;
constexpr std::uint32_t kNVFP4 = 40;

Builder valid_builder() {
  Builder b;
  b.kv_string("general.architecture", "test_arch")
      .kv<std::uint32_t>("test.block_count", ValueType::U32, 24)
      .kv<std::int8_t>("test.i8", ValueType::I8, -5)
      .kv<std::uint64_t>("test.u64", ValueType::U64, 1ULL << 40)
      .kv<float>("test.eps", ValueType::F32, 1e-6f)
      .kv<double>("test.f64", ValueType::F64, 2.5)
      .kv<std::uint8_t>("test.flag", ValueType::BOOL, 1)
      .kv_array<std::int32_t>("test.heads", ValueType::I32, {24, 24, 8})
      .kv_array<std::uint8_t>("test.pattern", ValueType::BOOL, {1, 0, 1})
      .kv_array<float>("test.scales", ValueType::F32, {0.5f, 2.0f})
      .kv_string_array("tokenizer.tokens", {"a", "", "héllo"});
  b.tensor("norm.weight", kF32, {4}, f32_bytes({1, 2, 3, 4}));
  // One Q8_0 block: 32 values in 34 bytes.
  b.tensor("w.weight", kQ8_0, {32, 2}, std::vector<std::byte>(68, std::byte{7}));
  return b;
}

void expect_rejected(std::vector<std::byte> image, const std::string& fragment) {
  try {
    (void)GgufFile::from_bytes(std::move(image));
    FAIL() << "expected GgufError containing '" << fragment << "'";
  } catch (const GgufError& e) {
    EXPECT_NE(std::string(e.what()).find(fragment), std::string::npos) << e.what();
  }
}

}  // namespace

// ---------------------------------------------------------------------------

TEST(GgmlTypes, BlockSizesMatchLlamaCpp) {
  EXPECT_EQ(doli::gguf::type_traits(GgmlType::Q8_0).block_size, 32u);
  EXPECT_EQ(doli::gguf::type_traits(GgmlType::Q8_0).type_size, 34u);
  EXPECT_EQ(doli::gguf::type_traits(GgmlType::Q5_K).type_size, 176u);
  EXPECT_EQ(doli::gguf::type_traits(GgmlType::NVFP4).block_size, 64u);
  EXPECT_EQ(doli::gguf::type_traits(GgmlType::NVFP4).type_size, 36u);
  EXPECT_EQ(doli::gguf::type_traits(GgmlType::BF16).type_size, 2u);
  EXPECT_EQ(doli::gguf::type_name(GgmlType::NVFP4), "NVFP4");
}

TEST(GgmlTypes, EveryKnownIdRoundTrips) {
  int known = 0;
  for (std::uint32_t id = 0; id < 64; ++id) {
    if (auto t = doli::gguf::type_traits(id)) {
      ++known;
      EXPECT_EQ(static_cast<std::uint32_t>(t->type), id);
      EXPECT_GT(t->block_size, 0u);
      EXPECT_GT(t->type_size, 0u);
    }
  }
  EXPECT_EQ(known, 36);
  for (std::uint32_t retired : {4u, 5u, 31u, 32u, 33u, 36u, 37u, 38u, 44u}) {
    EXPECT_FALSE(doli::gguf::type_traits(retired).has_value()) << retired;
  }
}

TEST(Gguf, ParsesValidImage) {
  const auto f = GgufFile::from_bytes(valid_builder().build());
  EXPECT_EQ(f.version(), 3u);
  EXPECT_EQ(f.alignment(), 32u);
  EXPECT_EQ(f.data_offset() % 32, 0u);
  ASSERT_EQ(f.metadata().size(), 11u);
  EXPECT_EQ(f.metadata().front().first, "general.architecture");  // file order kept

  EXPECT_EQ(f.require_string("general.architecture"), "test_arch");
  EXPECT_EQ(f.require_int("test.block_count"), 24);
  EXPECT_EQ(f.require_int("test.i8"), -5);
  EXPECT_EQ(f.require_int("test.u64"), 1LL << 40);
  EXPECT_FLOAT_EQ(static_cast<float>(f.require_float("test.eps")), 1e-6f);
  EXPECT_DOUBLE_EQ(f.require_float("test.f64"), 2.5);
  EXPECT_TRUE(f.require_bool("test.flag"));

  EXPECT_EQ(f.require_array("test.heads").as_ints(), (std::vector<std::int64_t>{24, 24, 8}));
  EXPECT_EQ(f.require_array("test.pattern").as_bools(), (std::vector<bool>{true, false, true}));
  EXPECT_EQ(f.require_array("test.scales").as_floats(), (std::vector<double>{0.5, 2.0}));
  EXPECT_FALSE(f.require_array("test.heads").as_floats().has_value());
  const auto& toks = f.require_array("tokenizer.tokens");
  ASSERT_EQ(toks.strings.size(), 3u);
  EXPECT_EQ(toks.strings[1], "");
  EXPECT_EQ(toks.strings[2], "héllo");

  ASSERT_EQ(f.tensors().size(), 2u);
  const auto* norm = f.find_tensor("norm.weight");
  ASSERT_NE(norm, nullptr);
  EXPECT_EQ(norm->type, GgmlType::F32);
  EXPECT_EQ(norm->n_dims, 1u);
  EXPECT_EQ(norm->n_elements(), 4);
  EXPECT_EQ(norm->n_bytes, 16u);
  float values[4];
  std::memcpy(values, norm->data, sizeof(values));
  EXPECT_EQ(values[3], 4.0f);

  const auto* w = f.find_tensor("w.weight");
  ASSERT_NE(w, nullptr);
  EXPECT_EQ(w->type, GgmlType::Q8_0);
  EXPECT_EQ(w->n_bytes, 68u);
  EXPECT_EQ(w->offset % 32, 0u);
  EXPECT_EQ(std::to_integer<int>(w->data[67]), 7);
  EXPECT_EQ(f.find_tensor("missing"), nullptr);
}

TEST(Gguf, TypedLookupsRejectWrongTypes) {
  const auto f = GgufFile::from_bytes(valid_builder().build());
  EXPECT_FALSE(f.get_int("test.eps").has_value());
  EXPECT_FALSE(f.get_int("test.flag").has_value());  // bool is not an integer
  EXPECT_FALSE(f.get_string("test.block_count").has_value());
  EXPECT_EQ(f.get_array("test.block_count"), nullptr);
  EXPECT_FALSE(f.get_int("absent").has_value());
  EXPECT_THROW((void)f.require_int("absent"), GgufError);
  EXPECT_THROW((void)f.require_string("test.eps"), GgufError);
}

TEST(Gguf, HonoursCustomAlignment) {
  Builder b;
  b.kv<std::uint32_t>("general.alignment", ValueType::U32, 64);
  b.tensor("a", kF32, {3}, f32_bytes({1, 2, 3}));
  b.tensor("b", kF32, {2}, f32_bytes({5, 6}));
  const auto f = GgufFile::from_bytes(b.build(64));
  EXPECT_EQ(f.alignment(), 64u);
  EXPECT_EQ(f.data_offset() % 64, 0u);
  EXPECT_EQ(f.find_tensor("b")->offset, 64u);
}

TEST(Gguf, NoTensorsIsValid) {
  Builder b;
  b.kv_string("general.architecture", "x");
  const auto f = GgufFile::from_bytes(b.build());
  EXPECT_TRUE(f.tensors().empty());
}

// Every strict prefix of a valid file must be rejected cleanly.
TEST(Gguf, EveryTruncationIsRejected) {
  const auto image = valid_builder().build();
  for (std::size_t n = 0; n < image.size(); ++n) {
    std::vector<std::byte> cut(image.begin(), image.begin() + static_cast<std::ptrdiff_t>(n));
    EXPECT_THROW((void)GgufFile::from_bytes(std::move(cut)), GgufError) << "prefix " << n;
  }
}

TEST(Gguf, RejectsBadMagicAndVersion) {
  auto image = valid_builder().build();
  image[0] = std::byte{'X'};
  expect_rejected(image, "bad magic");
  expect_rejected(Builder(2).build(), "unsupported GGUF version 2");
}

TEST(Gguf, RejectsMalformedMetadata) {
  {
    Builder b;
    b.kv<std::uint32_t>("k", ValueType::U32, 1).kv<std::uint32_t>("k", ValueType::U32, 2);
    expect_rejected(b.build(), "duplicate metadata key 'k'");
  }
  {
    Builder b;
    b.kv<std::uint8_t>("flag", ValueType::BOOL, 2);
    expect_rejected(b.build(), "bool value is not 0 or 1");
  }
  {
    Builder b;
    b.key_header("bad", static_cast<ValueType>(99));
    expect_rejected(b.build(), "invalid type 99");
  }
  {
    Builder b;
    b.kv_array<std::uint32_t>("nested", ValueType::ARRAY, {});
    expect_rejected(b.build(), "nested arrays");
  }
  {
    Builder b;
    b.kv<std::uint32_t>("general.alignment", ValueType::U32, 48);
    expect_rejected(b.build(), "power of two");
  }
  {
    // Array claims 2^40 elements. Alignment 1 so nothing pads the header.
    Builder b;
    b.key_header("huge", ValueType::ARRAY);
    auto image = b.build(1);
    const std::uint32_t elem = static_cast<std::uint32_t>(ValueType::U32);
    const std::uint64_t count = 1ULL << 40;
    const auto* p1 = reinterpret_cast<const std::byte*>(&elem);
    const auto* p2 = reinterpret_cast<const std::byte*>(&count);
    image.insert(image.end(), p1, p1 + 4);
    image.insert(image.end(), p2, p2 + 8);
    expect_rejected(image, "array length exceeds file size");
  }
}

TEST(Gguf, RejectsMalformedTensors) {
  {
    Builder b;
    b.tensor("t", kF32, {4}, f32_bytes({1, 2, 3, 4})).tensor("t", kF32, {1}, f32_bytes({1}));
    expect_rejected(b.build(), "duplicate tensor name 't'");
  }
  {
    Builder b;
    b.tensor("t", 4, {4}, f32_bytes({1, 2, 3, 4}));  // retired Q4_2
    expect_rejected(b.build(), "unknown type 4");
  }
  {
    Builder b;
    b.tensor("t", kNVFP4, {32}, std::vector<std::byte>(18));  // NVFP4 needs rows of 64
    expect_rejected(b.build(), "not a multiple of the NVFP4 block size");
  }
  {
    Builder b;
    b.tensor("t", kF32, {1, 2, 3, 4, 5}, {});
    expect_rejected(b.build(), "invalid n_dims");
  }
  {
    Builder b;
    b.tensor("t", kF32, {-1}, {});
    expect_rejected(b.build(), "negative dimension");
  }
  {
    Builder b;
    b.tensor("t", kF32, {4}, f32_bytes({1, 2, 3, 4}), /*offset_override=*/8);
    expect_rejected(b.build(), "offset is not aligned");
  }
  {
    Builder b;
    b.tensor("a", kF32, {16}, std::vector<std::byte>(64))
        .tensor("b", kF32, {16}, std::vector<std::byte>(64), /*offset_override=*/32);
    expect_rejected(b.build(), "overlap");
  }
  {
    Builder b;
    b.tensor("t", kF32, {1024}, f32_bytes({1}));  // claims 4 KiB, has 4 bytes
    expect_rejected(b.build(), "extends past end of file");
  }
  {
    Builder b;
    b.tensor("t", kF32, {1LL << 40, 1LL << 40}, {});
    expect_rejected(b.build(), "size overflows");
  }
}
