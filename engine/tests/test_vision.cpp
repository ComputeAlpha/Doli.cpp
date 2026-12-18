// Vision tower (engine/vision) against llama.cpp's CPU encoder on the fixed
// image set (eval/vision/images, bench/oracle/mtmd_dump.cpp): Inkling 2
// against b12779, Qwen4 against b13415.

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include <iostream>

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
  int n = 0, n_below = 0;  // tokens compared, tokens below cosine 0.9999
};

// Per-token cosine against a reference file of FP16 rows: tokens 0, stride,
// 2 * stride, ... (stride 1: every token).
Agreement compare_file(const vis::Encoded& e, const std::filesystem::path& path, int stride = 1) {
  const std::int64_t n_ref = (e.n_tokens() + stride - 1) / stride;
  std::ifstream f(path, std::ios::binary);
  std::vector<std::uint16_t> ref(static_cast<std::size_t>(n_ref * e.n_out));
  f.read(reinterpret_cast<char*>(ref.data()), static_cast<std::streamsize>(ref.size() * 2));
  EXPECT_EQ(static_cast<std::size_t>(f.gcount()), ref.size() * 2) << path;
  Agreement a;
  for (std::int64_t r = 0; r < n_ref; ++r) {
    const std::int64_t t = r * stride;
    double ab = 0, aa = 0, bb = 0;
    for (int i = 0; i < e.n_out; ++i) {
      const double x = e.row(t)[i];
      const double y = doli::cpu::fp16_to_fp32(ref[static_cast<std::size_t>(r * e.n_out + i)]);
      ab += x * y;
      aa += x * x;
      bb += y * y;
    }
    const double c = ab / std::sqrt(aa * bb);
    a.min_cos = std::min(a.min_cos, c);
    a.mean_cos += c;
    a.n_below += c < 0.9999;
  }
  a.n = static_cast<int>(n_ref);
  a.mean_cos /= static_cast<double>(n_ref);
  return a;
}

Agreement compare(const vis::Encoded& e, const std::string& name) {
  return compare_file(e, oracle_vision_dir() / (name + ".f16"));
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

// ---- Qwen4 (qwen3vl_merger) against llama.cpp b13415's CPU encoder ----

namespace {

std::filesystem::path qwen_oracle_dir() {
  return doli::test::source_dir() / "eval" / "oracle" / "llamacpp-b13415-qwen4-vision";
}

struct QwenCase {
  std::string name;
  int width = 0, height = 0, grid_w = 0, grid_h = 0, n_tokens = 0, stride = 1;
};

std::vector<QwenCase> qwen_cases() {
  std::vector<QwenCase> out;
  std::ifstream f(qwen_oracle_dir() / "vision.jsonl");
  std::string line;
  while (std::getline(f, line)) {
    const auto v = json::parse(line);
    QwenCase c;
    c.name = v.at("name").as_string();
    c.width = static_cast<int>(v.at("width").as_int());
    c.height = static_cast<int>(v.at("height").as_int());
    c.grid_w = static_cast<int>(v.at("grid_w").as_int());
    c.grid_h = static_cast<int>(v.at("grid_h").as_int());
    c.n_tokens = static_cast<int>(v.at("n_tokens").as_int());
    if (const auto* s = v.find("sample_stride")) c.stride = static_cast<int>(s->as_int());
    out.push_back(c);
  }
  return out;
}

// Synthetic screenshot, integer arithmetic only: the same pixels as
// bench/oracle/make_vision_images.py --screens (screen_px), from which the
// sampled oracle rows were captured.
std::uint32_t h32(std::uint32_t a, std::uint32_t b, std::uint32_t c, std::uint32_t d) {
  std::uint32_t v = (a * 73856093u) ^ (b * 19349663u) ^ (c * 83492791u) ^ (d * 2654435761u);
  v ^= v >> 13;
  v *= 0x5BD1E995u;
  return v ^ (v >> 15);
}

vis::Image screen(int w, int h) {
  vis::Image im{w, h, std::vector<std::uint8_t>(static_cast<std::size_t>(w) * h * 3)};
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      int r, g, b;
      const int line = (y - 36) / 22, within = (y - 36) % 22, cx = x - 260;
      const int length = 200 + (line * 97) % std::max(1, (w - 900) / 2);
      if (y < 36) {
        const bool button = x >= w - 120 && x < w - 20 && y >= 10 && y < 26 && (x / 20) % 2 == 0;
        r = button ? 220 : 32, g = button ? 80 : 36, b = button ? 70 : 44;
      } else if (x < 260) {
        const int row = (y - 36) / 28, in = (y - 36) % 28;
        if (in >= 9 && in < 19 && x >= 20 && x < 80 + (row * 37) % 140 && (x / 6) % 5 != 4) {
          r = 200, g = 200, b = 210;
        } else {
          r = 45 + (row % 2) * 6, g = 49 + (row % 2) * 6, b = 58 + (row % 2) * 6;
        }
      } else if (x >= w - 520 && x < w - 40 && y >= 80 && y < 380) {
        r = (x - (w - 520)) * 255 / 479, g = (y - 80) * 255 / 299, b = ((x + y) * 3) % 256;
      } else {
        bool glyph = false;
        if (within >= 5 && within < 16 && cx >= 40 && cx < 40 + length) {
          const int gi = (cx - 40) / 9, gx = (cx - 40) % 9;
          glyph = (gi * 7 + line * 3) % 13 != 0 && gx < 7 &&
                  (h32(static_cast<std::uint32_t>(gi), static_cast<std::uint32_t>(line),
                       static_cast<std::uint32_t>(within), static_cast<std::uint32_t>(gx)) & 3u) != 0;
        }
        if (glyph) {
          r = line % 7 ? 24 : 30, g = line % 7 ? 26 : 90, b = line % 7 ? 30 : 200;
        } else {
          r = line % 2 ? 250 : 244, g = line % 2 ? 250 : 245, b = line % 2 ? 252 : 248;
        }
      }
      std::uint8_t* p = im.rgb.data() + (static_cast<std::size_t>(y) * w + x) * 3;
      p[0] = static_cast<std::uint8_t>(r), p[1] = static_cast<std::uint8_t>(g), p[2] = static_cast<std::uint8_t>(b);
    }
  }
  return im;
}

vis::Image qwen_image(const QwenCase& c) {
  if (c.name.rfind("screen_", 0) == 0) return screen(c.width, c.height);
  return vis::read_ppm(doli::test::source_dir() / "eval" / "vision" / "images" / (c.name + ".ppm"));
}

class QwenVision : public ::testing::Test {
 protected:
  void SetUp() override {
    if (!std::filesystem::exists(doli::test::qwen4_mmproj_path())) GTEST_SKIP() << "Qwen4 mmproj not found";
  }
};

// llama.cpp b13415's merged-token grid {w, h, grid_w, grid_h} for still
// images of these sizes: the default cap (2116 tokens) and
// --image-max-tokens 4096 (bench: mtmd_tokenize on a gray bitmap, nx/ny of
// the image chunk). grid_w = 0 marks sizes llama.cpp refuses (a resized side
// above 65536 px).
struct GridRow {
  int w, h, gw, gh, gw4096, gh4096;
};
constexpr GridRow kGridTable[] = {
    {1, 1, 3, 3, 3, 3},           {10, 10, 3, 3, 3, 3},          {31, 33, 3, 3, 3, 3},
    {48, 48, 3, 3, 3, 3},         {64, 64, 3, 3, 3, 3},          {100, 30, 6, 2, 6, 2},
    {200, 120, 6, 4, 6, 4},       {215, 403, 7, 13, 7, 13},      {320, 244, 10, 8, 10, 8},
    {448, 448, 14, 14, 14, 14},   {600, 360, 19, 11, 19, 11},    {640, 488, 20, 15, 20, 15},
    {1000, 1, 31, 1, 31, 1},      {1, 1000, 1, 31, 1, 31},       {3000, 8, 94, 1, 94, 1},
    {8, 3000, 1, 94, 1, 94},      {1023, 767, 32, 24, 32, 24},   {1280, 720, 40, 22, 40, 22},
    {1366, 768, 43, 24, 43, 24},  {1471, 1471, 46, 46, 46, 46},  {1472, 1472, 46, 46, 46, 46},
    {1500, 1500, 46, 46, 47, 47}, {1920, 1080, 60, 34, 60, 34},  {1080, 1920, 34, 60, 34, 60},
    {2048, 2048, 46, 46, 64, 64}, {2560, 1440, 61, 34, 80, 45},  {2880, 1620, 61, 34, 85, 48},
    {3840, 2160, 61, 34, 85, 48}, {4000, 3000, 53, 39, 73, 55},  {4032, 3024, 53, 39, 73, 55},
    {7680, 4320, 61, 34, 85, 48}, {10000, 100, 312, 3, 312, 3},  {100, 10000, 3, 312, 3, 312},
    {20000, 20, 625, 1, 625, 1},  {65000, 32, 2031, 1, 2031, 1}, {70000, 10, 0, 0, 0, 0},
    {48, 4800, 2, 150, 2, 150},   {16, 16, 3, 3, 3, 3},          {17, 47, 2, 5, 2, 5},
    {80, 80, 3, 3, 3, 3},         {90, 91, 3, 3, 3, 3},          {112, 112, 4, 4, 4, 4},
    {1600, 1600, 46, 46, 50, 50}, {2100, 1000, 66, 31, 66, 31},  {5000, 5000, 46, 46, 64, 64},
    {12345, 678, 196, 10, 273, 14},
};

}  // namespace

// The size policy alone (no model): llama.cpp's table, in pixels.
TEST(QwenTargetSize, MatchesLlamaCppTable) {
  constexpr std::int64_t kArea = 32 * 32;
  for (const auto& r : kGridTable) {
    for (int cap : {2116, 4096}) {
      const auto s = vis::qwen_target_size(r.w, r.h, 32, 8 * kArea, cap * kArea);
      const int gw = cap == 2116 ? r.gw : r.gw4096, gh = cap == 2116 ? r.gh : r.gh4096;
      if (gw == 0) {
        EXPECT_GT(std::max(s[0], s[1]), 65536) << r.w << "x" << r.h;
        continue;
      }
      EXPECT_EQ(s[0], gw * 32) << r.w << "x" << r.h << " cap " << cap;
      EXPECT_EQ(s[1], gh * 32) << r.w << "x" << r.h << " cap " << cap;
    }
  }
}

TEST_F(QwenVision, GridFollowsResizePolicy) {
  auto enc = vis::Encoder::load(doli::test::qwen4_mmproj_path());
  EXPECT_EQ(enc->config().projector, vis::Projector::kQwen3vl);
  EXPECT_EQ(enc->config().n_out, 2048);
  EXPECT_EQ(enc->config().max_tokens, 2116);
  EXPECT_EQ(enc->config().min_tokens, 8);
  vis::Encoder::Options o;
  o.image_max_tokens = 4096;
  auto enc4096 = vis::Encoder::load(doli::test::qwen4_mmproj_path(), o);
  EXPECT_EQ(enc4096->config().max_tokens, 4096);
  for (const auto& r : kGridTable) {
    if (r.gw == 0) {
      EXPECT_THROW(enc->grid(r.w, r.h), vis::VisionError) << r.w << "x" << r.h;
      continue;
    }
    EXPECT_EQ(enc->grid(r.w, r.h), (std::array<int, 2>{r.gw, r.gh})) << r.w << "x" << r.h;
    EXPECT_EQ(enc4096->grid(r.w, r.h), (std::array<int, 2>{r.gw4096, r.gh4096})) << r.w << "x" << r.h;
  }
  EXPECT_THROW(enc->grid(0, 10), vis::VisionError);
  EXPECT_THROW(enc->grid(10, -1), vis::VisionError);
  // A 1x1 image is resized up to 3x3 tokens; encoding is deterministic.
  vis::Image tiny{1, 1, {200, 10, 30}};
  const auto a = enc->encode(tiny);
  const auto b = enc->encode(tiny);
  EXPECT_EQ(a.grid_w, 3);
  EXPECT_EQ(a.grid_h, 3);
  EXPECT_EQ(a.embd, b.embd);
}

// Agreement bar for Qwen4. Most tokens agree to 1e-6, but a few tokens of
// the photo sit next to massive activations (channel 514 grows past 1e4 from
// block 9 on; post-LN and the projector then leave a small difference of
// large terms), and there any rounding difference grows: llama.cpp's own
// flash-attention-off encoder differs from its default (flash attention on)
// at 9 of 300 photo tokens (min cosine 0.9975) and 17 of 2040 screenshot
// tokens (0.9995). Doli follows the flash-attention path (FP16 K/V, tiled
// online softmax) and lands at 13 of 300 photo tokens below 0.9999, one at
// 0.90; the other images: min >= 0.99977.
void expect_qwen_agreement(const Agreement& a, const std::string& name) {
  EXPECT_GE(a.mean_cos, 0.9995) << name;
  EXPECT_LE(a.n_below, a.n / 20) << name;  // >= 95% of tokens at 0.9999
  EXPECT_GE(a.min_cos, 0.85) << name;
}

// FP32 path: same grid and per-token cosine on the fixed images (all
// resized: up, down, and both).
TEST_F(QwenVision, MatchesReferenceEncoder) {
  auto enc = vis::Encoder::load(doli::test::qwen4_mmproj_path());
  int n = 0;
  for (const auto& c : qwen_cases()) {
    if (c.stride != 1) continue;
    const auto e = enc->encode(qwen_image(c));
    ASSERT_EQ(e.grid_w, c.grid_w) << c.name;
    ASSERT_EQ(e.grid_h, c.grid_h) << c.name;
    ASSERT_EQ(e.n_tokens(), c.n_tokens) << c.name;
    ASSERT_EQ(e.n_out, 2048);
    const auto a = compare_file(e, qwen_oracle_dir() / (c.name + ".f16"));
    std::cout << c.name << " " << c.width << "x" << c.height << " grid " << e.grid_w << "x" << e.grid_h
              << " cosine min " << a.min_cos << " mean " << a.mean_cos << ", " << a.n_below << " of " << a.n
              << " tokens below 0.9999\n";
    expect_qwen_agreement(a, c.name);
    ++n;
  }
  EXPECT_EQ(n, 5);
}

// Large screenshots: 1920x1080 (2040 tokens) and 2880x1620, which is above
// the default cap and resized down to 1952x1088 (every 16th token checked).
TEST_F(QwenVision, LargeScreensMatchReference) {
  auto enc = vis::Encoder::load(doli::test::qwen4_mmproj_path());
  int n = 0;
  for (const auto& c : qwen_cases()) {
    if (c.stride == 1) continue;
    const auto e = enc->encode(qwen_image(c));
    ASSERT_EQ(e.grid_w, c.grid_w) << c.name;
    ASSERT_EQ(e.grid_h, c.grid_h) << c.name;
    const auto a = compare_file(e, qwen_oracle_dir() / (c.name + ".sample.f16"), c.stride);
    std::cout << c.name << " grid " << e.grid_w << "x" << e.grid_h << " cosine min " << a.min_cos << " mean "
              << a.mean_cos << ", " << a.n_below << " of " << a.n << " sampled tokens below 0.9999\n";
    expect_qwen_agreement(a, c.name);
    ++n;
  }
  EXPECT_EQ(n, 2);
}

// Q8 path (opt-in): requantized matrices (those with rows of a multiple of
// 32: all but ffn_down) through the int8 GEMM. Lossier than for Inkling
// (mean cosine 0.997 on tall, one token at 0.83).
TEST_F(QwenVision, Q8PathStaysClose) {
  vis::Encoder::Options o;
  o.precision = vis::Precision::kQ8;
  auto enc = vis::Encoder::load(doli::test::qwen4_mmproj_path(), o);
  for (const auto& c : qwen_cases()) {
    if (c.name != "rainbow" && c.name != "tall") continue;
    const auto a = compare_file(enc->encode(qwen_image(c)), qwen_oracle_dir() / (c.name + ".f16"));
    std::cout << c.name << " Q8 cosine min " << a.min_cos << " mean " << a.mean_cos << "\n";
    EXPECT_GT(a.mean_cos, 0.995) << c.name;
  }
}

// Encode wall time (not a check): run with --gtest_also_run_disabled_tests;
// DOLI_VISION_THREADS sets the thread count (default: Options' default).
TEST_F(QwenVision, DISABLED_EncodeTiming) {
  vis::Encoder::Options o;
  if (const char* t = std::getenv("DOLI_VISION_THREADS")) o.n_threads = std::atoi(t);
  auto enc = vis::Encoder::load(doli::test::qwen4_mmproj_path(), o);
  std::vector<std::pair<std::string, vis::Image>> imgs;
  for (const char* name : {"photo", "checker", "tall"}) {
    imgs.emplace_back(name, vis::read_ppm(doli::test::source_dir() / "eval" / "vision" / "images" /
                                          (std::string(name) + ".ppm")));
  }
  imgs.emplace_back("screen_1920x1080", screen(1920, 1080));
  enc->encode(imgs[0].second);  // warm-up
  for (const auto& [name, im] : imgs) {
    double best = 1e30;
    for (int rep = 0; rep < 3; ++rep) {
      const auto t0 = std::chrono::steady_clock::now();
      const auto e = enc->encode(im);
      best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
      if (rep == 0) std::cout << name << " " << im.width << "x" << im.height << " -> " << e.n_tokens() << " tokens";
    }
    std::cout << ": " << best * 1e3 << " ms (" << o.n_threads << " threads, best of 3)\n";
  }
}
