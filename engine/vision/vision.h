#pragma once

// Inkling 2 vision tower: ViT encoder and MLP projector (spec 5.1, plan M1.6).
//
// Mirrors llama.cpp's mtmd "inkling2v" projector (b12779):
//   preprocess  pad bottom/right to a multiple of patch*merge (40 px) with
//               pixel value -1, then (x - 127.5) / 127.5; images above the
//               token cap are rejected (the reference resizes them)
//   patches     20x20 conv (no bias) + learned 32x32 position grid,
//               bilinearly resized to the patch grid when it differs
//   CLS         class_embd + class_position_embd, prepended (position 0)
//   encoder     pre-LN, 23 pre-norm blocks: LN, MHA (16x64, biases, 2D RoPE
//               theta 1e4: dims 0-31 rotate by x+1, 32-63 by y+1, pairs
//               adjacent), layer scale; LN, GELU(erf) MLP 1024-4096-1024,
//               layer scale. No post-LN
//   merge       CLS dropped, 2x2 neighbours concatenated (dx fastest, then dy)
//   projector   4096 -> 4096, GELU(erf), -> 2304 (no biases)
//
// The output rows go into the LM as raw input embeddings (no token-embedding
// norm) after <|content_image|>, one row per merged token, row-major over the
// merged grid.
//
// Runs on the CPU. Precision::kF32 (default) multiplies the F16 weights in
// FP32 and matches llama.cpp's CPU encoder to cosine 0.9999 per token.
// Precision::kQ8 requantizes the matrices to Q8_0 at load and uses the int8
// GEMM: about 3.5x faster, mean cosine 0.998, but single tokens can drift
// (0.84 on one token of the photo fixture), so it is opt-in.

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace doli::vision {

class VisionError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

struct Config {
  int n_layer = 0;
  int n_embd = 0;     // ViT width
  int n_head = 0;
  int head_dim = 0;
  int n_ff = 0;
  int patch = 0;      // pixels per patch side
  int merge = 0;      // patches per merged token side
  int pos_side = 0;   // learned position grid side
  int n_mm = 0;       // projector hidden width (n_embd * merge^2)
  int n_out = 0;      // LM embedding width
  float eps = 1e-5f;
  float rope_theta = 1e4f;
  std::array<float, 3> mean{}, std{};
  int max_tokens = 4096;  // merged tokens per image (reference limit)
};

// 8-bit RGB, rows top to bottom, no padding between rows.
struct Image {
  int width = 0, height = 0;
  std::vector<std::uint8_t> rgb;
};

// Binary PPM (P6, maxval 255).
Image read_ppm(const std::filesystem::path& path);

struct Encoded {
  int grid_w = 0, grid_h = 0;  // merged tokens per row / column
  int n_out = 0;
  std::vector<float> embd;      // [grid_h * grid_w][n_out]
  std::int64_t n_tokens() const noexcept { return static_cast<std::int64_t>(grid_w) * grid_h; }
  const float* row(std::int64_t t) const noexcept { return embd.data() + t * n_out; }
};

enum class Precision { kF32, kQ8 };

class Encoder {
 public:
  struct Options {
    int n_threads = 6;
    Precision precision = Precision::kF32;
  };
  static std::unique_ptr<Encoder> load(const std::filesystem::path& mmproj, const Options& opt);
  static std::unique_ptr<Encoder> load(const std::filesystem::path& mmproj) {
    return load(mmproj, Options{});
  }
  ~Encoder();
  Encoder(const Encoder&) = delete;
  Encoder& operator=(const Encoder&) = delete;

  const Config& config() const noexcept;
  // Merged token grid for an image size; throws when above the cap.
  std::array<int, 2> grid(int width, int height) const;
  Encoded encode(const Image& image);

 private:
  Encoder();
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace doli::vision
