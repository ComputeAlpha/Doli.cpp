// Vision tower (engine/vision) against llama.cpp b12779's CPU encoder on the
// fixed image set (eval/vision/images, bench/oracle/mtmd_dump.cpp).

#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "backend/cpu/quant.h"
#include "common/json.h"
#include "model_paths.h"
#include "vision/vision.h"

namespace json = doli::json;
namespace vis = doli::vision;

namespace {

std::filesystem::path oracle_vision_dir() {
  return doli::test::source_dir() / "eval" / "oracle" / "llamacpp-b12779-cpu" / "vision";
}

struct Case {
  std::string name;
  int n_tokens = 0;
};

std::vector<Case> cases() {
  std::vector<Case> out;
  std::ifstream f(oracle_vision_dir() / "vision.jsonl");
  std::string line;
  while (std::getline(f, line)) {
    const auto v = json::parse(line);
    out.push_back({v.at("name").as_string(), static_cast<int>(v.at("n_tokens").as_int())});
  }
  return out;
}

struct Agreement {
  double min_cos = 1, mean_cos = 0;
};

Agreement compare(const vis::Encoded& e, const std::string& name) {
  std::ifstream f(oracle_vision_dir() / (name + ".f16"), std::ios::binary);
  std::vector<std::uint16_t> ref(e.embd.size());
  f.read(reinterpret_cast<char*>(ref.data()), static_cast<std::streamsize>(ref.size() * 2));
  EXPECT_EQ(static_cast<std::size_t>(f.gcount()), ref.size() * 2) << name;
  Agreement a;
  for (std::int64_t t = 0; t < e.n_tokens(); ++t) {
    double ab = 0, aa = 0, bb = 0;
    for (int i = 0; i < e.n_out; ++i) {
      const double x = e.row(t)[i];
      const double y = doli::cpu::fp16_to_fp32(ref[static_cast<std::size_t>(t * e.n_out + i)]);
      ab += x * y;
      aa += x * x;
      bb += y * y;
    }
    const double c = ab / std::sqrt(aa * bb);
    a.min_cos = std::min(a.min_cos, c);
    a.mean_cos += c;
  }
  a.mean_cos /= static_cast<double>(e.n_tokens());
  return a;
}

class Vision : public ::testing::Test {
 protected:
  void SetUp() override {
    if (!std::filesystem::exists(doli::test::mmproj_path())) GTEST_SKIP() << "mmproj not found";
  }
  static vis::Image image(const std::string& name) {
    return vis::read_ppm(doli::test::source_dir() / "eval" / "vision" / "images" / (name + ".ppm"));
  }
};

}  // namespace

// FP32 path: per-token cosine against the reference. llama.cpp's own CPU and
// GPU encoders differ by up to 1 - 0.9984 on this set (worst token).
TEST_F(Vision, MatchesReferenceEncoder) {
  auto enc = vis::Encoder::load(doli::test::mmproj_path());
  const auto cs = cases();
  ASSERT_EQ(cs.size(), 5u);
  for (const auto& c : cs) {
    const auto e = enc->encode(image(c.name));
    ASSERT_EQ(e.n_tokens(), c.n_tokens) << c.name;
    ASSERT_EQ(e.n_out, 2304);
    const auto a = compare(e, c.name);
    EXPECT_GT(a.min_cos, 0.9995) << c.name;
    EXPECT_GT(a.mean_cos, 0.99995) << c.name;
  }
}

// Q8 path (opt-in): close on average; single tokens may drift further.
TEST_F(Vision, Q8PathStaysClose) {
  vis::Encoder::Options o;
  o.precision = vis::Precision::kQ8;
  auto enc = vis::Encoder::load(doli::test::mmproj_path(), o);
  for (const char* name : {"rainbow", "photo_small"}) {
    const auto e = enc->encode(image(name));
    const auto a = compare(e, name);
    EXPECT_GT(a.mean_cos, 0.998) << name;
  }
}

TEST_F(Vision, GridPaddingAndLimits) {
  auto enc = vis::Encoder::load(doli::test::mmproj_path());
  EXPECT_EQ(enc->grid(40, 40), (std::array<int, 2>{1, 1}));
  EXPECT_EQ(enc->grid(41, 39), (std::array<int, 2>{2, 1}));
  EXPECT_EQ(enc->grid(640, 488), (std::array<int, 2>{16, 13}));
  EXPECT_EQ(enc->grid(2560, 2560), (std::array<int, 2>{64, 64}));  // 4096 tokens: the cap
  EXPECT_THROW(enc->grid(2600, 2560), vis::VisionError);
  EXPECT_THROW(enc->grid(0, 10), vis::VisionError);
  // Encoding is deterministic, and a 1x1 image works (all padding but one pixel).
  vis::Image tiny{1, 1, {200, 10, 30}};
  const auto a = enc->encode(tiny);
  const auto b = enc->encode(tiny);
  EXPECT_EQ(a.n_tokens(), 1);
  EXPECT_EQ(a.embd, b.embd);
}
