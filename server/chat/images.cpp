#include "chat/images.h"

#include <jpeglib.h>
#include <png.h>

#include <algorithm>
#include <cmath>
#include <csetjmp>
#include <cstring>

namespace doli::server {

std::string sniff_image_type(std::string_view b) {
  if (b.size() >= 3 && static_cast<unsigned char>(b[0]) == 0xFF &&
      static_cast<unsigned char>(b[1]) == 0xD8 && static_cast<unsigned char>(b[2]) == 0xFF) {
    return "image/jpeg";
  }
  static constexpr unsigned char kPng[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
  if (b.size() >= 8 && std::memcmp(b.data(), kPng, 8) == 0) return "image/png";
  return {};
}

namespace {

void check_size(std::int64_t w, std::int64_t h) {
  if (w <= 0 || h <= 0) throw ImageError("image has no pixels");
  if (w * h > kMaxImagePixels) {
    throw ImageError("image is too large (" + std::to_string(w) + "x" + std::to_string(h) + ")");
  }
}

// --- JPEG -------------------------------------------------------------------

struct JpegErr {
  jpeg_error_mgr mgr;
  std::jmp_buf jump;
  char message[JMSG_LENGTH_MAX];
};

[[noreturn]] void jpeg_fail(j_common_ptr cinfo) {
  auto* e = reinterpret_cast<JpegErr*>(cinfo->err);
  (*cinfo->err->format_message)(cinfo, e->message);
  std::longjmp(e->jump, 1);
}

void jpeg_quiet(j_common_ptr, int) {}

// The setjmp target holds no objects with destructors: the caller owns the
// output buffer, and jpeg_destroy_decompress frees libjpeg's state.
bool jpeg_decode_into(std::string_view bytes, RgbImage& out, std::string& error) {
  jpeg_decompress_struct cinfo;
  JpegErr err;
  cinfo.err = jpeg_std_error(&err.mgr);
  err.mgr.error_exit = jpeg_fail;
  err.mgr.emit_message = jpeg_quiet;
  if (setjmp(err.jump)) {
    error = err.message;
    jpeg_destroy_decompress(&cinfo);
    return false;
  }
  jpeg_create_decompress(&cinfo);
  jpeg_mem_src(&cinfo, reinterpret_cast<const unsigned char*>(bytes.data()),
               static_cast<unsigned long>(bytes.size()));
  jpeg_read_header(&cinfo, TRUE);
  cinfo.out_color_space = JCS_RGB;  // also converts grayscale and YCbCr; CMYK fails below
  jpeg_start_decompress(&cinfo);
  if (cinfo.output_components != 3) {
    std::strcpy(err.message, "unsupported JPEG colour space");
    std::longjmp(err.jump, 1);
  }
  const auto w = static_cast<std::int64_t>(cinfo.output_width);
  const auto h = static_cast<std::int64_t>(cinfo.output_height);
  if (w * h > kMaxImagePixels || w <= 0 || h <= 0) {
    std::strcpy(err.message, "JPEG is too large");
    std::longjmp(err.jump, 1);
  }
  out.width = static_cast<int>(w);
  out.height = static_cast<int>(h);
  out.rgb.resize(static_cast<std::size_t>(w * h * 3));
  while (cinfo.output_scanline < cinfo.output_height) {
    JSAMPROW row = out.rgb.data() + static_cast<std::size_t>(cinfo.output_scanline) * static_cast<std::size_t>(w) * 3;
    jpeg_read_scanlines(&cinfo, &row, 1);
  }
  jpeg_finish_decompress(&cinfo);
  jpeg_destroy_decompress(&cinfo);
  return true;
}

RgbImage decode_jpeg(std::string_view bytes) {
  RgbImage img;
  std::string error;
  if (!jpeg_decode_into(bytes, img, error)) throw ImageError("bad JPEG: " + error);
  return img;
}

// --- PNG --------------------------------------------------------------------

RgbImage decode_png(std::string_view bytes) {
  png_image png;
  std::memset(&png, 0, sizeof png);
  png.version = PNG_IMAGE_VERSION;
  if (!png_image_begin_read_from_memory(&png, bytes.data(), bytes.size())) {
    throw ImageError(std::string("bad PNG: ") + png.message);
  }
  check_size(png.width, png.height);
  png.format = PNG_FORMAT_RGB;  // alpha is composited on the background below
  RgbImage img;
  img.width = static_cast<int>(png.width);
  img.height = static_cast<int>(png.height);
  img.rgb.resize(static_cast<std::size_t>(img.width) * static_cast<std::size_t>(img.height) * 3);
  png_color white{255, 255, 255};
  if (!png_image_finish_read(&png, &white, img.rgb.data(), 0, nullptr)) {
    const std::string msg = png.message;
    png_image_free(&png);
    throw ImageError("bad PNG: " + msg);
  }
  return img;
}

// --- base64 -----------------------------------------------------------------

constexpr char kB64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

int b64_value(char c) {
  if (c >= 'A' && c <= 'Z') return c - 'A';
  if (c >= 'a' && c <= 'z') return c - 'a' + 26;
  if (c >= '0' && c <= '9') return c - '0' + 52;
  if (c == '+' || c == '-') return 62;
  if (c == '/' || c == '_') return 63;
  return -1;
}

}  // namespace

RgbImage decode_image(std::string_view bytes) {
  const std::string type = sniff_image_type(bytes);
  if (type == "image/jpeg") return decode_jpeg(bytes);
  if (type == "image/png") return decode_png(bytes);
  throw ImageError("unsupported image format (JPEG and PNG are accepted)");
}

ImageGeometry ImageGeometry::from_hello(const json::Value& image) {
  ImageGeometry g;
  if (!image.is_object()) return g;
  if (const auto* p = image.find("pixels_per_token"); p && p->is_int() && p->as_int() > 0)
    g.pixels_per_token = static_cast<int>(p->as_int());
  if (const auto* m = image.find("max_tokens"); m && m->is_int() && m->as_int() > 0)
    g.max_tokens = static_cast<int>(m->as_int());
  if (const auto* r = image.find("resize"); r && r->is_string()) g.nearest = r->as_string() == "nearest";
  return g;
}

int ImageGeometry::tokens(int width, int height) const noexcept {
  const int p = pixels_per_token;
  if (nearest) {
    const auto side = [p](int x) { return std::max(1, static_cast<int>(std::nearbyint(static_cast<double>(x) / p))); };
    return side(width) * side(height);
  }
  return ((width + p - 1) / p) * ((height + p - 1) / p);
}

int image_tokens(int width, int height) noexcept { return ImageGeometry{}.tokens(width, height); }

void fit_image_size(int width, int height, int max_tokens, int& out_w, int& out_h, const ImageGeometry& g) noexcept {
  out_w = width;
  out_h = height;
  if (max_tokens < 1) max_tokens = 1;
  if (g.tokens(width, height) <= max_tokens) return;
  // Start from the area estimate, then step down until the tile count fits.
  const double p = g.pixels_per_token;
  double s = std::sqrt(static_cast<double>(max_tokens) * p * p / (static_cast<double>(width) * height));
  for (;;) {
    out_w = std::max(1, static_cast<int>(std::floor(width * s)));
    out_h = std::max(1, static_cast<int>(std::floor(height * s)));
    if (g.tokens(out_w, out_h) <= max_tokens || (out_w == 1 && out_h == 1)) return;
    s *= 0.98;
  }
}

RgbImage resize_image(const RgbImage& in, int width, int height) {
  if (width == in.width && height == in.height) return in;
  RgbImage out;
  out.width = width;
  out.height = height;
  out.rgb.assign(static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3, 0);
  const double sx = static_cast<double>(in.width) / width;
  const double sy = static_cast<double>(in.height) / height;
  for (int y = 0; y < height; ++y) {
    const double y0 = y * sy, y1 = std::min<double>(in.height, (y + 1) * sy);
    for (int x = 0; x < width; ++x) {
      const double x0 = x * sx, x1 = std::min<double>(in.width, (x + 1) * sx);
      double acc[3] = {0, 0, 0}, total = 0;
      // Box filter over the source rectangle [x0, x1) x [y0, y1), with
      // fractional coverage at the edges.
      for (int iy = static_cast<int>(y0); iy < static_cast<int>(std::ceil(y1)); ++iy) {
        const double wy = std::min<double>(iy + 1, y1) - std::max<double>(iy, y0);
        if (wy <= 0) continue;
        const std::uint8_t* row = in.rgb.data() + static_cast<std::size_t>(iy) * static_cast<std::size_t>(in.width) * 3;
        for (int ix = static_cast<int>(x0); ix < static_cast<int>(std::ceil(x1)); ++ix) {
          const double wx = std::min<double>(ix + 1, x1) - std::max<double>(ix, x0);
          if (wx <= 0) continue;
          const double w = wx * wy;
          const std::uint8_t* p = row + static_cast<std::size_t>(ix) * 3;
          acc[0] += w * p[0];
          acc[1] += w * p[1];
          acc[2] += w * p[2];
          total += w;
        }
      }
      std::uint8_t* o = out.rgb.data() + (static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + static_cast<std::size_t>(x)) * 3;
      for (int c = 0; c < 3; ++c) {
        const double v = total > 0 ? acc[c] / total : 0;
        o[c] = static_cast<std::uint8_t>(std::clamp(std::lround(v), 0L, 255L));
      }
    }
  }
  return out;
}

RgbImage prepare_image(std::string_view bytes, int max_tokens, const ImageGeometry& g) {
  RgbImage img = decode_image(bytes);
  int w = 0, h = 0;
  fit_image_size(img.width, img.height, std::min(max_tokens, g.max_tokens), w, h, g);
  return resize_image(img, w, h);
}

json::Value engine_image_json(const RgbImage& img) {
  json::Value v = json::Object{};
  v.set("width", img.width);
  v.set("height", img.height);
  v.set("rgb", base64_encode(std::string_view(reinterpret_cast<const char*>(img.rgb.data()), img.rgb.size())));
  return v;
}

std::string base64_encode(std::string_view in) {
  std::string out;
  out.reserve((in.size() + 2) / 3 * 4);
  std::size_t i = 0;
  for (; i + 2 < in.size(); i += 3) {
    const auto n = (static_cast<std::uint32_t>(static_cast<unsigned char>(in[i])) << 16) |
                   (static_cast<std::uint32_t>(static_cast<unsigned char>(in[i + 1])) << 8) |
                   static_cast<std::uint32_t>(static_cast<unsigned char>(in[i + 2]));
    out += kB64[(n >> 18) & 63];
    out += kB64[(n >> 12) & 63];
    out += kB64[(n >> 6) & 63];
    out += kB64[n & 63];
  }
  if (i < in.size()) {
    std::uint32_t n = static_cast<std::uint32_t>(static_cast<unsigned char>(in[i])) << 16;
    if (i + 1 < in.size()) n |= static_cast<std::uint32_t>(static_cast<unsigned char>(in[i + 1])) << 8;
    out += kB64[(n >> 18) & 63];
    out += kB64[(n >> 12) & 63];
    out += i + 1 < in.size() ? kB64[(n >> 6) & 63] : '=';
    out += '=';
  }
  return out;
}

std::string base64_decode(std::string_view text) {
  if (text.rfind("data:", 0) == 0) {
    const auto comma = text.find(',');
    if (comma == std::string_view::npos || text.substr(0, comma).find(";base64") == std::string_view::npos) {
      throw ImageError("data URL is not base64");
    }
    text.remove_prefix(comma + 1);
  }
  std::string out;
  out.reserve(text.size() / 4 * 3);
  std::uint32_t acc = 0;
  int bits = 0;
  for (const char c : text) {
    if (c == '=' ) break;
    if (c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
    const int v = b64_value(c);
    if (v < 0) throw ImageError("invalid base64");
    acc = (acc << 6) | static_cast<std::uint32_t>(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out += static_cast<char>((acc >> bits) & 0xFF);
    }
  }
  return out;
}

}  // namespace doli::server
