#include <gtest/gtest.h>

#include "common/json.h"

namespace json = doli::json;

TEST(Json, ParsesScalarsAndContainers) {
  const auto v = json::parse(R"({"a": 1, "b": [true, false, null, 2.5, "x"], "c": {"d": -7}})");
  ASSERT_TRUE(v.is_object());
  EXPECT_EQ(v.at("a").as_int(), 1);
  EXPECT_TRUE(v.at("a").is_int());
  const auto& b = v.at("b");
  ASSERT_EQ(b.size(), 5u);
  EXPECT_TRUE(b.at(0).as_bool());
  EXPECT_FALSE(b.at(1).as_bool());
  EXPECT_TRUE(b.at(2).is_null());
  EXPECT_DOUBLE_EQ(b.at(3).as_double(), 2.5);
  EXPECT_EQ(b.at(4).as_string(), "x");
  EXPECT_EQ(v.at("c").at("d").as_int(), -7);
  EXPECT_EQ(v.find("missing"), nullptr);
}

TEST(Json, KeepsInsertionOrderAndSortsOnRequest) {
  const auto v = json::parse(R"({"b":1,"a":{"z":2,"y":3}})");
  EXPECT_EQ(json::dump(v), R"({"b":1,"a":{"z":2,"y":3}})");
  json::DumpOptions o;
  o.sort_keys = true;
  EXPECT_EQ(json::dump(v, o), R"({"a":{"y":3,"z":2},"b":1})");
  o.compact = false;
  EXPECT_EQ(json::dump(v, o), R"({"a": {"y": 3, "z": 2}, "b": 1})");
}

TEST(Json, StringEscapes) {
  const auto v = json::parse(R"("q\" b\\ n\n t\t u\u00e9 \ud83d\ude00 c\u0001")");
  EXPECT_EQ(v.as_string(), "q\" b\\ n\n t\t u\xc3\xa9 \xf0\x9f\x98\x80 c\x01");
  // Like llama.cpp's Jinja tojson: only control characters are escaped.
  EXPECT_EQ(json::dump(v), R"("q\" b\\ n\n t\t u)"
                           "\xc3\xa9 \xf0\x9f\x98\x80"
                           R"( c\u0001")");
  json::DumpOptions ascii;
  ascii.ensure_ascii = true;
  EXPECT_EQ(json::dump(v, ascii), R"("q\" b\\ n\n t\t u\u00e9 \ud83d\ude00 c\u0001")");
}

TEST(Json, RejectsMalformedInput) {
  for (const char* bad : {"", "{", "[1,]", "{\"a\" 1}", "tru", "\"abc", "01", "1.", "[1] x",
                          "\"\\ud800\"", "{\"a\":1,}"}) {
    EXPECT_THROW(json::parse(bad), json::ParseError) << bad;
  }
}

TEST(Json, FormatsDoublesLikePythonRepr) {
  EXPECT_EQ(json::format_double(0.9), "0.9");
  EXPECT_EQ(json::format_double(0.5), "0.5");
  EXPECT_EQ(json::format_double(0.99), "0.99");
  EXPECT_EQ(json::format_double(3.0), "3.0");
  EXPECT_EQ(json::format_double(-2.25), "-2.25");
  EXPECT_EQ(json::format_double(0.0001), "0.0001");
  EXPECT_EQ(json::format_double(0.00001), "1e-05");
  EXPECT_EQ(json::format_double(1e16), "1e+16");
  EXPECT_EQ(json::format_double(123456789.125), "123456789.125");
  EXPECT_EQ(json::format_double(0.1 + 0.2), "0.30000000000000004");
}

TEST(Json, Truthiness) {
  EXPECT_FALSE(json::Value().truthy());
  EXPECT_FALSE(json::Value("").truthy());
  EXPECT_FALSE(json::Value(0).truthy());
  EXPECT_FALSE(json::Value(json::Array{}).truthy());
  EXPECT_FALSE(json::Value(json::Object{}).truthy());
  EXPECT_TRUE(json::Value("x").truthy());
  EXPECT_TRUE(json::parse("[0]").truthy());
}
