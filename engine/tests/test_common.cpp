#include <gtest/gtest.h>

#include "common/build_info.h"
#include "common/log.h"

TEST(BuildInfo, IsPopulated) {
  const auto& b = doli::build_info();
  EXPECT_FALSE(b.version.empty());
  EXPECT_FALSE(b.git_revision.empty());
  EXPECT_FALSE(b.cxx_compiler.empty());
  EXPECT_FALSE(b.cpu_arch.empty());
#ifdef DOLI_WITH_CUDA
  EXPECT_FALSE(b.cuda_version.empty());
  EXPECT_NE(b.cuda_archs.find("70"), std::string_view::npos);
  EXPECT_NE(b.cuda_archs.find("86"), std::string_view::npos);
#endif
}

TEST(Log, SetLevel) {
  EXPECT_TRUE(doli::log::set_level("debug"));
  EXPECT_EQ(doli::log::get()->level(), spdlog::level::debug);
  EXPECT_FALSE(doli::log::set_level("not-a-level"));
  EXPECT_EQ(doli::log::get()->level(), spdlog::level::debug);
  EXPECT_TRUE(doli::log::set_level("off"));
  EXPECT_EQ(doli::log::get()->level(), spdlog::level::off);
  EXPECT_TRUE(doli::log::set_level("info"));
}

#include <cmath>
#include <limits>

#include "common/json_writer.h"

TEST(JsonWriter, Escaping) {
  EXPECT_EQ(doli::JsonWriter::escape("a\"b\\c\n\t\x01"), "\"a\\\"b\\\\c\\n\\t\\u0001\"");
  EXPECT_EQ(doli::JsonWriter::escape("héllo"), "\"héllo\"");
}

TEST(JsonWriter, CompactStructure) {
  doli::JsonWriter j(0);
  j.begin_object();
  j.field("s", "x").field("n", -3).field("u", std::uint64_t{18446744073709551615ULL});
  j.field("f", 0.1).field("nan", std::numeric_limits<double>::quiet_NaN()).field("b", true);
  j.key("arr")
      .begin_array()
      .value(1)
      .begin_object()
      .end_object()
      .begin_array()
      .end_array()
      .end_array();
  j.key("empty").begin_object().end_object();
  j.end_object();
  EXPECT_EQ(j.str(), R"({"s":"x","n":-3,"u":18446744073709551615,"f":0.1,"nan":null,"b":true,)"
                     R"("arr":[1,{},[]],"empty":{}})");
}

TEST(JsonWriter, Indented) {
  doli::JsonWriter j(2);
  j.begin_object().field("a", 1).key("b").begin_array().value(2).end_array().end_object();
  EXPECT_EQ(j.str(), "{\n  \"a\": 1,\n  \"b\": [\n    2\n  ]\n}");
}
