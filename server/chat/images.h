#pragma once
// Image input for user messages (spec 7.6, ipc.md "Images"): decoding of
// JPEG and PNG uploads to 8-bit RGB, resizing to a token budget, and the
// token count the engine will use.
//
// The engine pads each image to a multiple of 40 px and spends one prompt
// token per 40x40 tile, at most 4096 per image. The server shrinks larger
// images (area averaging) so each costs at most `max_tokens`; it never
// enlarges them.

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "common/json.h"

namespace doli::server {

class ImageError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

inline constexpr int kImagePatch = 40;            // px per token side
inline constexpr int kEngineMaxImageTokens = 4096;  // engine limit per image
inline constexpr std::int64_t kMaxImagePixels = 64LL * 1024 * 1024;  // decoded size cap

// How the served model turns an image into tokens (hello.image).
struct ImageGeometry {
  int pixels_per_token = kImagePatch;
  int max_tokens = kEngineMaxImageTokens;
  bool nearest = false;  // sides round to the nearest multiple (Qwen4); else pad up (Inkling)
  // From the engine's hello.image; Inkling's geometry when absent.
  static ImageGeometry from_hello(const json::Value& image);
  int tokens(int width, int height) const noexcept;
};

struct RgbImage {
  int width = 0;
  int height = 0;
  std::vector<std::uint8_t> rgb;  // rows top to bottom, 3 bytes per pixel
};

// "image/jpeg", "image/png", or empty when the bytes are neither.
std::string sniff_image_type(std::string_view bytes);

// Decodes JPEG or PNG (alpha is composited on white; 16-bit and palette
// images are converted). Throws ImageError.
RgbImage decode_image(std::string_view bytes);

// Tokens the engine spends on a width x height image.
int image_tokens(int width, int height) noexcept;  // Inkling's geometry

// The largest size with the same aspect ratio whose token count is at most
// max_tokens (the input size when it already fits). Never smaller than 1 px.
void fit_image_size(int width, int height, int max_tokens, int& out_w, int& out_h,
                    const ImageGeometry& g = {}) noexcept;

// Area-averaging resize (downscale) or nearest (no-op sizes).
RgbImage resize_image(const RgbImage& in, int width, int height);

// decode + fit + resize.
RgbImage prepare_image(std::string_view bytes, int max_tokens, const ImageGeometry& g = {});

// The ipc.md image object: {"width", "height", "rgb": base64}.
json::Value engine_image_json(const RgbImage& img);

std::string base64_encode(std::string_view bytes);
// Throws ImageError on malformed input. Whitespace is ignored; a
// "data:...;base64," prefix is accepted.
std::string base64_decode(std::string_view text);

}  // namespace doli::server
