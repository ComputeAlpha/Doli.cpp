#pragma once

// Vision towers: ViT encoder and MLP projector, for two mmproj kinds (the
// GGUF's projector type picks one at load):
//
// Inkling 2 (spec 5.1, plan M1.6), projector "inkling2v".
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
//
// Qwen4 (Q6), projector "qwen3vl_merger". Mirrors llama.cpp b13415's mtmd
// qwen3vl path for still images, on the CPU:
//   preprocess  target size by smart_resize (qwen_target_size: each side
//               rounded half-to-even to a multiple of 32, then scaled into
//               [min, max] pixels; llama.cpp's default cap is 2116 merged
//               tokens), Pillow-style bicubic resize (a = -0.5, 22-bit
//               fixed point), (x / 255 - 0.5) / 0.5, rounded to FP16 (the
//               conv runs on FP16 im2col)
//   patches     16x16 conv, the two temporal kernels summed (a still image
//               is both frames) + bias + learned 48x48 position grid,
//               bilinearly resized (align corners) to the patch grid
//   order       patches are kept in merge order: each 2x2 group contiguous
//               (dx fastest, then dy), groups row-major over the merged grid
//   encoder     27 pre-norm blocks: LN, MHA (16x72, fused QKV with bias,
//               vision RoPE theta 1e4 on pairs (i, i + 36): i < 18 rotate by
//               the patch row, 18..35 by the patch column; attention as
//               llama.cpp's CPU flash attention: K and V rounded to FP16,
//               64 x 64 tiles, online softmax), LN, MLP 1152-4304-1152 with
//               GELU (tanh form through ggml's FP16 table). Post-LN
//   projector   4 patches concatenated -> 4608 -> GELU -> 2048 (biases)
//
// Output row t is merged token (row t / grid_w, column t % grid_w), i.e.
// row-major over the merged grid; the LM gives it M-RoPE position
// (t, h, w) = (p0, p0 + row, p0 + column). FP32 math on the F16 weights;
// per-token cosine against llama.cpp's CPU encoder is >= 0.9999 except on
// tokens next to massive activations, where llama.cpp's own flash-attention
// on/off results differ as much (engine/tests/test_vision.cpp).
//
// Qwen4 on CUDA: with Options::gpu_device set (and a CUDA build), the
// encoder blocks and the merger run on that card (backend/cuda/
// vision_cuda.h: weights streamed from pinned host memory, nothing resident
// between images); resize and patch extraction stay on the CPU. Same math
// to about 2^-22 per activation (FP16 high + low parts on the tensor
// cores). When the card cannot take the tower (no memory at load or for an
// image, or an activation beyond FP16) the image is encoded on the CPU.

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

enum class Projector { kInkling2v, kQwen3vl };

struct Config {
  Projector projector = Projector::kInkling2v;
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
  // Merged tokens per image. Inkling: images above it are rejected. Qwen4:
  // images above it are resized down (llama.cpp's default is 2116, the model
  // supports 4096; Options::image_max_tokens changes it) and small images
  // are resized up to min_tokens.
  int max_tokens = 4096;
  int min_tokens = 0;
};

// llama.cpp b13415's target size for a qwen3vl image (img_tool::
// calc_size_preserved_ratio with round-half-even, then limit_long_edge), in
// the same float arithmetic: {width, height}, multiples of align.
std::array<int, 2> qwen_target_size(int width, int height, int align, std::int64_t min_pixels,
                                    std::int64_t max_pixels);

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
    int n_threads = 16;
    Precision precision = Precision::kF32;
    // Qwen4 only: llama.cpp's image_max_tokens (--image-max-tokens); 0 keeps
    // its default (2116 merged tokens).
    int image_max_tokens = 0;
    // Qwen4 only: CUDA device for the encoder (-1: the CPU). Ignored for
    // kQ8 and in builds without CUDA.
    int gpu_device = -1;
  };
  static std::unique_ptr<Encoder> load(const std::filesystem::path& mmproj, const Options& opt);
  static std::unique_ptr<Encoder> load(const std::filesystem::path& mmproj) {
    return load(mmproj, Options{});
  }
  ~Encoder();
  Encoder(const Encoder&) = delete;
  Encoder& operator=(const Encoder&) = delete;

  const Config& config() const noexcept;
  // Merged token grid {columns, rows} for an image size. Inkling: throws
  // when above the cap. Qwen4: the grid after the resize policy; throws when
  // the image cannot be encoded (empty, or a side above 65536 px after it).
  std::array<int, 2> grid(int width, int height) const;
  Encoded encode(const Image& image);
  // CUDA device the Qwen4 tower runs on (-1: the CPU), and where the last
  // encode() ran (false: the CPU, e.g. after a GPU allocation failure).
  int gpu_device() const noexcept;
  bool last_on_gpu() const noexcept;
  // Device memory the CUDA tower allocates while encoding an image of this
  // size (0 on the CPU).
  std::size_t gpu_workspace_bytes(int width, int height) const;

 private:
  Encoder();
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace doli::vision
