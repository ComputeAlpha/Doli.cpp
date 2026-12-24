#pragma once

// Qwen4 vision fixtures shared by test_vision and test_qwen4_vision_cuda:
// the oracle cases (eval/oracle/llamacpp-b13415-qwen4-vision/vision.jsonl),
// their images, and the synthetic screenshots.

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "common/json.h"
#include "model_paths.h"
#include "vision/vision.h"

namespace doli::test {

inline std::filesystem::path qwen_oracle_dir() {
  return doli::test::source_dir() / "eval" / "oracle" / "llamacpp-b13415-qwen4-vision";
}

struct QwenCase {
  std::string name;
  int width = 0, height = 0, grid_w = 0, grid_h = 0, n_tokens = 0, stride = 1;
};

inline std::vector<QwenCase> qwen_cases() {
  std::vector<QwenCase> out;
  std::ifstream f(qwen_oracle_dir() / "vision.jsonl");
  std::string line;
  while (std::getline(f, line)) {
    const auto v = doli::json::parse(line);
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
inline std::uint32_t h32(std::uint32_t a, std::uint32_t b, std::uint32_t c, std::uint32_t d) {
  std::uint32_t v = (a * 73856093u) ^ (b * 19349663u) ^ (c * 83492791u) ^ (d * 2654435761u);
  v ^= v >> 13;
  v *= 0x5BD1E995u;
  return v ^ (v >> 15);
}

inline vision::Image screen(int w, int h) {
  vision::Image im{w, h, std::vector<std::uint8_t>(static_cast<std::size_t>(w) * h * 3)};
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

inline vision::Image qwen_image(const QwenCase& c) {
  if (c.name.rfind("screen_", 0) == 0) return screen(c.width, c.height);
  return vision::read_ppm(doli::test::source_dir() / "eval" / "vision" / "images" / (c.name + ".ppm"));
}

}  // namespace doli::test
