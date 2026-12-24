#include "vision/vision.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>

#include <immintrin.h>

#include "backend/cpu/ops.h"
#include "backend/cpu/q8_gemm.h"
#include "backend/cpu/quant.h"
#include "backend/cpu/simd.h"
#include "backend/cpu/thread_pool.h"
#include "gguf/gguf.h"

#ifdef DOLI_WITH_CUDA
#include "backend/cuda/vision_cuda.h"
#endif

namespace doli::vision {

using cpu::PackedQ8;
using cpu::QuantizedActs;
using cpu::Weight;
using gguf::GgmlType;
using i64 = std::int64_t;

namespace {

inline std::size_t sz(i64 v) { return static_cast<std::size_t>(v); }

const gguf::TensorInfo& tensor(const gguf::GgufFile& f, const std::string& name) {
  const auto* t = f.find_tensor(name);
  if (!t) throw VisionError("mmproj: missing tensor " + name);
  return *t;
}

const float* f32(const gguf::GgufFile& f, const std::string& name, i64 n) {
  const auto& t = tensor(f, name);
  if (t.type != GgmlType::F32 || t.n_elements() != n) {
    throw VisionError("mmproj: " + name + ": expected F32[" + std::to_string(n) + "]");
  }
  return reinterpret_cast<const float*>(t.data);
}

Weight weight(const gguf::GgufFile& f, const std::string& name, i64 n_in, i64 n_out) {
  const auto& t = tensor(f, name);
  if (t.ne[0] * (t.n_dims > 2 ? t.ne[1] * t.ne[2] : 1) != n_in || t.ne[t.n_dims > 2 ? 3 : 1] != n_out) {
    throw VisionError("mmproj: " + name + ": unexpected shape");
  }
  if (!cpu::can_dequantize(t.type)) throw VisionError("mmproj: " + name + ": unsupported type");
  Weight w;
  w.type = t.type;
  w.n_in = n_in;
  w.n_out = n_out;
  w.row_stride = cpu::row_bytes(t.type, n_in);
  w.data = t.data;
  return w;
}

std::string blk(int il, const char* name) { return "v.blk." + std::to_string(il) + "." + name; }

// A projection: the source weight, optionally repacked as Q8_0, and a bias.
struct Linear {
  Weight w;
  PackedQ8 q8;
  bool packed = false;
  const float* bias = nullptr;
};

Linear linear(const gguf::GgufFile& f, const std::string& name, i64 n_in, i64 n_out, bool bias,
              Precision prec) {
  Linear L;
  L.w = weight(f, name + ".weight", n_in, n_out);
  if (bias) L.bias = f32(f, name + ".bias", n_out);
  if (prec == Precision::kQ8 && n_in % 32 == 0 && n_out % cpu::kQ8Rows == 0) {
    // Requantize to Q8_0 (ggml's quantize_row_q8_0), then repack.
    std::vector<cpu::BlockQ8_0> blocks(sz(n_out * (n_in / 32)));
    std::vector<float> row(sz(n_in));
    std::vector<std::int8_t> q(sz(n_in));
    std::vector<float> d(sz(n_in / 32));
    for (i64 r = 0; r < n_out; ++r) {
      cpu::dequantize_row(L.w.type, L.w.row(r), row.data(), n_in);
      cpu::quantize_row_q8_0(row.data(), q.data(), d.data(), n_in);
      for (i64 b = 0; b < n_in / 32; ++b) {
        auto& blkq = blocks[sz(r * (n_in / 32) + b)];
        blkq.d = _cvtss_sh(d[sz(b)], _MM_FROUND_TO_NEAREST_INT);
        std::memcpy(blkq.qs, q.data() + b * 32, 32);
      }
    }
    Weight qw;
    qw.type = GgmlType::Q8_0;
    qw.n_in = n_in;
    qw.n_out = n_out;
    qw.row_stride = cpu::row_bytes(GgmlType::Q8_0, n_in);
    qw.data = reinterpret_cast<const std::byte*>(blocks.data());
    L.q8 = PackedQ8::pack(qw);
    L.packed = true;
  }
  return L;
}

struct Layer {
  const float *ln1_w, *ln1_b, *ln2_w, *ln2_b, *ls1, *ls2;
  Linear q, k, v, o, up, down;
};

// Qwen4 block: fused QKV, no layer scale.
struct QwenLayer {
  const float *ln1_w, *ln1_b, *ln2_w, *ln2_b;
  Linear qkv, o, up, down;
};

// ggml_norm (double sums) followed by * w + b.
void layer_norm(const float* x, const float* w, const float* b, float* y, i64 n, float eps) {
  double s = 0;
  for (i64 i = 0; i < n; ++i) s += x[i];
  const float mean = static_cast<float>(s / static_cast<double>(n));
  double v = 0;
  for (i64 i = 0; i < n; ++i) {
    const float d = x[i] - mean;
    v += static_cast<double>(d * d);
  }
  const float scale = 1.0f / std::sqrt(static_cast<float>(v / static_cast<double>(n)) + eps);
  for (i64 i = 0; i < n; ++i) y[i] = (x[i] - mean) * scale * w[i] + b[i];
}

// erf by Abramowitz & Stegun 7.1.26 (|error| < 1.5e-7), sign-symmetric.
inline __m512 v_erf(__m512 x) {
  const __m512 ax = _mm512_abs_ps(x);
  const __m512 t = _mm512_div_ps(_mm512_set1_ps(1.0f),
                                 _mm512_fmadd_ps(_mm512_set1_ps(0.3275911f), ax, _mm512_set1_ps(1.0f)));
  __m512 p = _mm512_set1_ps(1.061405429f);
  p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(-1.453152027f));
  p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(1.421413741f));
  p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(-0.284496736f));
  p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(0.254829592f));
  p = _mm512_mul_ps(p, t);
  const __m512 e = cpu::v_expf(_mm512_mul_ps(_mm512_sub_ps(_mm512_setzero_ps(), ax), ax));
  const __m512 r = _mm512_fnmadd_ps(p, e, _mm512_set1_ps(1.0f));
  // copy the sign of x
  return _mm512_castsi512_ps(_mm512_or_si512(
      _mm512_castps_si512(r),
      _mm512_and_si512(_mm512_castps_si512(x), _mm512_set1_epi32(static_cast<int>(0x80000000u)))));
}

// In place: 0.5 x (1 + erf(x / sqrt 2)).
void gelu_erf(float* x, i64 n) {
  const __m512 h = _mm512_set1_ps(0.5f);
  const __m512 s = _mm512_set1_ps(0.70710678118654752f);
  i64 i = 0;
  for (; i + 16 <= n; i += 16) {
    const __m512 v = _mm512_loadu_ps(x + i);
    const __m512 g = _mm512_mul_ps(_mm512_mul_ps(h, v),
                                   _mm512_add_ps(_mm512_set1_ps(1.0f), v_erf(_mm512_mul_ps(v, s))));
    _mm512_storeu_ps(x + i, g);
  }
  for (; i < n; ++i) x[i] = 0.5f * x[i] * (1.0f + std::erf(x[i] * 0.70710678118654752f));
}

inline float f16_round(float v) {
  return _cvtsh_ss(_cvtss_sh(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
}

// In place: rounds to the nearest FP16 value (ggml's FP32 -> FP16 casts).
void round_f16(float* x, i64 n) {
  i64 i = 0;
  for (; i + 16 <= n; i += 16) {
    const __m256i h = _mm512_cvtps_ph(_mm512_loadu_ps(x + i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    _mm512_storeu_ps(x + i, _mm512_cvtph_ps(h));
  }
  for (; i < n; ++i) x[i] = f16_round(x[i]);
}

// ggml's CPU GELU (GGML_GELU_FP16): x <= -10 -> 0, x >= 10 -> x, otherwise
// a table over FP16 inputs of the tanh form, stored as FP16.
const float* gelu_f16_table() {
  static const std::vector<float> table = [] {
    std::vector<float> t(65536);
    for (int i = 0; i < 65536; ++i) {
      const float f = _cvtsh_ss(static_cast<unsigned short>(i));
      const float g = 0.5f * f * (1.0f + std::tanh(0.79788456080286535587989211986876f * f * (1.0f + 0.044715f * f * f)));
      t[static_cast<std::size_t>(i)] = f16_round(g);
    }
    return t;
  }();
  return table.data();
}

void gelu_table(float* x, i64 n, const float* tab) {
  const __m512 lo = _mm512_set1_ps(-10.0f), hi = _mm512_set1_ps(10.0f);
  i64 i = 0;
  for (; i + 16 <= n; i += 16) {
    const __m512 v = _mm512_loadu_ps(x + i);
    const __m256i h = _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 g = _mm512_i32gather_ps(_mm512_cvtepu16_epi32(h), tab, 4);
    g = _mm512_mask_mov_ps(g, _mm512_cmp_ps_mask(v, hi, _CMP_GE_OQ), v);
    g = _mm512_mask_mov_ps(g, _mm512_cmp_ps_mask(v, lo, _CMP_LE_OQ), _mm512_setzero_ps());
    _mm512_storeu_ps(x + i, g);
  }
  for (; i < n; ++i) {
    const float v = x[i];
    x[i] = v <= -10.0f ? 0.0f : v >= 10.0f ? v : tab[_cvtss_sh(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)];
  }
}

// Pillow-compatible separable bicubic resize (a = -0.5, weights in 22-bit
// fixed point, horizontal pass first): llama.cpp's img_tool::resize_pillow.
Image resize_bicubic(const Image& img, int tw, int th) {
  constexpr int kBits = 32 - 8 - 2;
  auto filter = [](double x) {
    if (x < 0.0) x = -x;
    constexpr double a = -0.5;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
    if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
    return 0.0;
  };
  auto clip8 = [](int v) -> std::uint8_t { return static_cast<std::uint8_t>(v < 0 ? 0 : v > 255 ? 255 : v); };
  auto weights = [&](int in, int out, std::vector<int>& bounds, std::vector<std::int32_t>& w) {
    double scale = static_cast<double>(in) / out;
    const double fscale = scale < 1.0 ? 1.0 : scale;
    const double support = 2.0 * fscale;
    const int ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
    std::vector<double> pre(sz(i64{out} * ksize));
    bounds.resize(sz(i64{out} * 2));
    for (int xx = 0; xx < out; ++xx) {
      const double center = (xx + 0.5) * scale;
      double ww = 0.0;
      const double ss = 1.0 / fscale;
      int xmin = static_cast<int>(center - support + 0.5);
      if (xmin < 0) xmin = 0;
      int xmax = static_cast<int>(center + support + 0.5);
      if (xmax > in) xmax = in;
      xmax -= xmin;
      int x = 0;
      for (; x < xmax; ++x) {
        const double v = filter((x + xmin - center + 0.5) * ss);
        pre[sz(i64{xx} * ksize + x)] = v;
        ww += v;
      }
      for (x = 0; x < xmax; ++x) {
        if (ww != 0.0) pre[sz(i64{xx} * ksize + x)] /= ww;
      }
      for (; x < ksize; ++x) pre[sz(i64{xx} * ksize + x)] = 0;
      bounds[sz(xx * 2)] = xmin;
      bounds[sz(xx * 2 + 1)] = xmax;
    }
    w.resize(pre.size());
    const double fxp = std::ldexp(1.0, kBits);
    for (std::size_t i = 0; i < pre.size(); ++i) {
      w[i] = static_cast<std::int32_t>(pre[i] * fxp + (pre[i] < 0 ? -0.5 : 0.5));
    }
    return ksize;
  };
  const int sw = img.width, sh = img.height;
  std::vector<std::uint8_t> cur = img.rgb;
  int cw = sw;
  if (tw != sw) {
    std::vector<int> b;
    std::vector<std::int32_t> k;
    const int ks = weights(sw, tw, b, k);
    std::vector<std::uint8_t> out(sz(i64{tw} * sh * 3));
    for (int yy = 0; yy < sh; ++yy) {
      const std::uint8_t* row = cur.data() + i64{yy} * sw * 3;
      std::uint8_t* dst = out.data() + i64{yy} * tw * 3;
      for (int xx = 0; xx < tw; ++xx) {
        const int xmin = b[sz(xx * 2)], xcnt = b[sz(xx * 2 + 1)];
        const std::int32_t* kk = k.data() + i64{xx} * ks;
        const std::uint8_t* p = row + i64{xmin} * 3;
        std::int32_t s0 = 1 << (kBits - 1), s1 = s0, s2 = s0;
        for (int x = 0; x < xcnt; ++x, p += 3) {
          s0 += p[0] * kk[x];
          s1 += p[1] * kk[x];
          s2 += p[2] * kk[x];
        }
        dst[xx * 3 + 0] = clip8(s0 >> kBits);
        dst[xx * 3 + 1] = clip8(s1 >> kBits);
        dst[xx * 3 + 2] = clip8(s2 >> kBits);
      }
    }
    cur.swap(out);
    cw = tw;
  }
  if (th != sh) {
    std::vector<int> b;
    std::vector<std::int32_t> k;
    const int ks = weights(sh, th, b, k);
    const std::size_t re = sz(i64{cw} * 3);
    std::vector<std::uint8_t> out(re * sz(th));
    std::vector<std::int32_t> acc(re);
    for (int yy = 0; yy < th; ++yy) {
      const int ymin = b[sz(yy * 2)], ycnt = b[sz(yy * 2 + 1)];
      const std::int32_t* kk = k.data() + i64{yy} * ks;
      std::fill(acc.begin(), acc.end(), 1 << (kBits - 1));
      for (int y = 0; y < ycnt; ++y) {
        const std::uint8_t* row = cur.data() + sz(ymin + y) * re;
        const std::int32_t wv = kk[y];
        for (std::size_t i = 0; i < re; ++i) acc[i] += row[i] * wv;
      }
      std::uint8_t* dst = out.data() + sz(yy) * re;
      for (std::size_t i = 0; i < re; ++i) dst[i] = clip8(acc[i] >> kBits);
    }
    cur.swap(out);
  }
  Image r;
  r.width = tw;
  r.height = th;
  r.rgb = std::move(cur);
  return r;
}

}  // namespace

std::array<int, 2> qwen_target_size(int width, int height, int align, std::int64_t min_pixels,
                                    std::int64_t max_pixels) {
  if (width <= 0 || height <= 0 || align <= 0) return {0, 0};
  const float f = static_cast<float>(align);
  auto round_by = [f, align](float x) { return static_cast<int>(std::nearbyint(x / f)) * align; };
  auto ceil_by = [f, align](float x) { return static_cast<int>(std::ceil(x / f)) * align; };
  auto floor_by = [f, align](float x) { return static_cast<int>(std::floor(x / f)) * align; };
  int w = std::max(align, round_by(static_cast<float>(width)));
  int h = std::max(align, round_by(static_cast<float>(height)));
  if (max_pixels > 0 && i64{h} * w > max_pixels) {
    const float beta = std::sqrt(static_cast<float>(height) * static_cast<float>(width) /
                                 static_cast<float>(max_pixels));
    h = std::max(align, floor_by(static_cast<float>(height) / beta));
    w = std::max(align, floor_by(static_cast<float>(width) / beta));
  } else if (min_pixels > 0 && i64{h} * w < min_pixels) {
    const float beta = std::sqrt(static_cast<float>(min_pixels) /
                                 (static_cast<float>(height) * static_cast<float>(width)));
    h = ceil_by(static_cast<float>(height) * beta);
    w = ceil_by(static_cast<float>(width) * beta);
  }
  // limit_long_edge: a thin image's short side was raised to align.
  if (max_pixels > 0 && i64{w} * h > max_pixels) {
    int& long_edge = w > h ? w : h;
    const int short_edge = w > h ? h : w;
    long_edge = std::max<int>(align, static_cast<int>(max_pixels / short_edge / align * align));
  }
  return {w, h};
}

Image read_ppm(const std::filesystem::path& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw VisionError(path.string() + ": cannot open");
  std::string magic;
  Image im;
  int maxv = 0;
  f >> magic >> im.width >> im.height >> maxv;
  if (magic != "P6" || maxv != 255 || im.width <= 0 || im.height <= 0) {
    throw VisionError(path.string() + ": not a binary 8-bit PPM");
  }
  f.get();
  im.rgb.resize(sz(i64{im.width} * im.height * 3));
  f.read(reinterpret_cast<char*>(im.rgb.data()), static_cast<std::streamsize>(im.rgb.size()));
  if (static_cast<std::size_t>(f.gcount()) != im.rgb.size()) throw VisionError(path.string() + ": truncated");
  return im;
}

struct Encoder::Impl {
  std::unique_ptr<gguf::GgufFile> file;
  Config c;
  Options opt;
  std::unique_ptr<cpu::ThreadPool> pool;
  Weight patch;  // [n_embd][3 * patch * patch]: F16 (Inkling), patch_sum (Qwen4)
  const float* pos = nullptr;  // [pos_side^2][n_embd]
  const float* cls = nullptr;
  const float* cls_pos = nullptr;
  const float *pre_w = nullptr, *pre_b = nullptr;
  std::vector<Layer> layers;
  Linear mm1, mm2;

  // Qwen4
  std::vector<float> patch_sum;  // [n_embd][3 * patch * patch], both temporal kernels
  const float* patch_bias = nullptr;
  const float *post_w = nullptr, *post_b = nullptr;
  std::vector<QwenLayer> qlayers;
  const float* gelu_tab = nullptr;
#ifdef DOLI_WITH_CUDA
  std::unique_ptr<cuda::QwenVisionTower> gpu;
#endif
  bool last_gpu = false;

  std::vector<float> h, x, q, k, v, kt, vt, att, f, merged;
  QuantizedActs qa;

  void apply(const Linear& L, const float* in, i64 T, float* out, bool quantized = false) {
    if (L.packed) {
      if (!quantized) qa.quantize(*pool, in, T, L.w.n_in, L.w.n_in);
      cpu::gemm_q8(*pool, L.q8, qa, out, L.w.n_out);
    } else {
      cpu::matmul(*pool, L.w, in, T, L.w.n_in, out, L.w.n_out);
    }
    if (L.bias) {
      const i64 n = L.w.n_out;
      pool->parallel_for(T, 64, [&](i64 a, i64 b, int) {
        for (i64 t = a; t < b; ++t) {
          float* o = out + t * n;
          for (i64 i = 0; i < n; ++i) o[i] += L.bias[i];
        }
      });
    }
  }

  void rope(float* buf, i64 T, const std::vector<int>& pw, const std::vector<int>& ph,
            const std::vector<float>& cs, const std::vector<float>& sn);
  void attention(i64 T);
  void flash_attention(i64 T);
  template <int NC>
  void flash_attention_nc(i64 T);
  Encoded encode(const Image& im);
  Encoded encode_qwen(const Image& im);
  std::array<int, 2> qwen_size(int width, int height) const;
  static void load_qwen(Impl& I, const gguf::GgufFile& f, const Options& opt);
  void init_gpu(const Options& o);
};

Encoder::Encoder() : impl_(std::make_unique<Impl>()) {}
Encoder::~Encoder() = default;
const Config& Encoder::config() const noexcept { return impl_->c; }
bool Encoder::last_on_gpu() const noexcept { return impl_->last_gpu; }
std::size_t Encoder::gpu_workspace_bytes(int width, int height) const {
#ifdef DOLI_WITH_CUDA
  if (impl_->gpu) {
    const auto g = grid(width, height);
    return impl_->gpu->device_bytes(i64{4} * g[0] * g[1]);
  }
#endif
  (void)width;
  (void)height;
  return 0;
}
int Encoder::gpu_device() const noexcept {
#ifdef DOLI_WITH_CUDA
  if (impl_->gpu) return impl_->gpu->device();
#endif
  return -1;
}

std::unique_ptr<Encoder> Encoder::load(const std::filesystem::path& path, const Options& opt) {
  auto file = std::make_unique<gguf::GgufFile>(gguf::GgufFile::open(path));
  const auto& f = *file;
  std::string proj;
  if (f.require_string("general.architecture") == "clip") {
    proj = std::string(f.get_string("clip.vision.projector_type").value_or(""));
    if (proj.empty()) proj = std::string(f.get_string("clip.projector_type").value_or(""));
  }
  if (proj != "inkling2v" && proj != "qwen3vl_merger") {
    throw VisionError(path.string() + ": not an inkling2v or qwen3vl_merger mmproj");
  }
  std::unique_ptr<Encoder> enc(new Encoder());
  auto& I = *enc->impl_;
  Config& c = I.c;
  if (proj == "qwen3vl_merger") {
    Impl::load_qwen(I, f, opt);
    I.opt = opt;
    I.pool = std::make_unique<cpu::ThreadPool>(opt.n_threads);
    I.file = std::move(file);
    I.init_gpu(opt);
    return enc;
  }
  c.n_layer = static_cast<int>(f.require_int("clip.vision.block_count"));
  c.n_embd = static_cast<int>(f.require_int("clip.vision.embedding_length"));
  c.n_head = static_cast<int>(f.require_int("clip.vision.attention.head_count"));
  c.head_dim = c.n_embd / c.n_head;
  c.n_ff = static_cast<int>(f.require_int("clip.vision.feed_forward_length"));
  c.patch = static_cast<int>(f.require_int("clip.vision.patch_size"));
  c.merge = static_cast<int>(f.require_int("clip.vision.spatial_merge_size"));
  c.n_out = static_cast<int>(f.require_int("clip.vision.projection_dim"));
  c.eps = static_cast<float>(f.require_float("clip.vision.attention.layer_norm_epsilon"));
  c.n_mm = c.n_embd * c.merge * c.merge;
  const auto mean = f.require_array("clip.vision.image_mean").as_floats();
  const auto stdv = f.require_array("clip.vision.image_std").as_floats();
  if (!mean || !stdv || mean->size() != 3 || stdv->size() != 3) throw VisionError("mmproj: bad image_mean/std");
  for (int i = 0; i < 3; ++i) {
    c.mean[sz(i)] = static_cast<float>((*mean)[sz(i)]);
    c.std[sz(i)] = static_cast<float>((*stdv)[sz(i)]);
  }
  if (c.head_dim != 64 || c.n_embd % 16 != 0) throw VisionError("mmproj: unsupported head shape");

  const i64 E = c.n_embd;
  const std::string pe_name = "v.position_embd.weight";
  const gguf::TensorInfo& pe = tensor(f, pe_name);
  c.pos_side = static_cast<int>(std::lround(std::sqrt(static_cast<double>(pe.ne[1]))));
  if (i64{c.pos_side} * c.pos_side != pe.ne[1]) throw VisionError("mmproj: position grid is not square");
  I.pos = f32(f, "v.position_embd.weight", E * pe.ne[1]);
  I.cls = f32(f, "v.class_embd", E);
  I.cls_pos = f32(f, "v.class_position_embd.weight", E);
  I.pre_w = f32(f, "v.pre_ln.weight", E);
  I.pre_b = f32(f, "v.pre_ln.bias", E);
  I.patch = weight(f, "v.patch_embd.weight", i64{3} * c.patch * c.patch, E);
  for (int il = 0; il < c.n_layer; ++il) {
    Layer L;
    L.ln1_w = f32(f, blk(il, "ln1.weight"), E);
    L.ln1_b = f32(f, blk(il, "ln1.bias"), E);
    L.ln2_w = f32(f, blk(il, "ln2.weight"), E);
    L.ln2_b = f32(f, blk(il, "ln2.bias"), E);
    L.ls1 = f32(f, blk(il, "ls1.weight"), E);
    L.ls2 = f32(f, blk(il, "ls2.weight"), E);
    L.q = linear(f, blk(il, "attn_q"), E, E, true, opt.precision);
    L.k = linear(f, blk(il, "attn_k"), E, E, true, opt.precision);
    L.v = linear(f, blk(il, "attn_v"), E, E, true, opt.precision);
    L.o = linear(f, blk(il, "attn_out"), E, E, true, opt.precision);
    L.up = linear(f, blk(il, "ffn_up"), E, c.n_ff, true, opt.precision);
    L.down = linear(f, blk(il, "ffn_down"), c.n_ff, E, true, opt.precision);
    I.layers.push_back(std::move(L));
  }
  if (f.find_tensor("mm.1.bias") || f.find_tensor("mm.2.bias")) throw VisionError("mmproj: projector biases not supported");
  I.mm1 = linear(f, "mm.1", c.n_mm, c.n_mm, false, opt.precision);
  I.mm2 = linear(f, "mm.2", c.n_mm, c.n_out, false, opt.precision);
  I.opt = opt;
  I.pool = std::make_unique<cpu::ThreadPool>(opt.n_threads);
  I.file = std::move(file);
  return enc;
}

void Encoder::Impl::load_qwen(Impl& I, const gguf::GgufFile& f, const Options& opt) {
  Config& c = I.c;
  c.projector = Projector::kQwen3vl;
  c.n_layer = static_cast<int>(f.require_int("clip.vision.block_count"));
  c.n_embd = static_cast<int>(f.require_int("clip.vision.embedding_length"));
  c.n_head = static_cast<int>(f.require_int("clip.vision.attention.head_count"));
  c.head_dim = c.n_embd / c.n_head;
  c.n_ff = static_cast<int>(f.require_int("clip.vision.feed_forward_length"));
  c.patch = static_cast<int>(f.require_int("clip.vision.patch_size"));
  c.merge = static_cast<int>(f.get_int("clip.vision.spatial_merge_size").value_or(2));
  c.n_out = static_cast<int>(f.require_int("clip.vision.projection_dim"));
  c.eps = static_cast<float>(f.require_float("clip.vision.attention.layer_norm_epsilon"));
  c.n_mm = c.n_embd * c.merge * c.merge;
  c.rope_theta = 1e4f;
  const auto mean = f.require_array("clip.vision.image_mean").as_floats();
  const auto stdv = f.require_array("clip.vision.image_std").as_floats();
  if (!mean || !stdv || mean->size() != 3 || stdv->size() != 3) throw VisionError("mmproj: bad image_mean/std");
  for (int i = 0; i < 3; ++i) {
    c.mean[sz(i)] = static_cast<float>((*mean)[sz(i)]);
    c.std[sz(i)] = static_cast<float>((*stdv)[sz(i)]);
  }
  if (c.merge != 2) throw VisionError("mmproj: spatial_merge_size must be 2");
  if (c.n_head * c.head_dim != c.n_embd || c.head_dim % 4 != 0 || c.head_dim > 128 || c.n_embd % 16 != 0) {
    throw VisionError("mmproj: unsupported head shape");
  }
  if (const auto* ds = f.get_array("clip.vision.is_deepstack_layers")) {
    const auto flags = ds->as_bools();
    if (flags) {
      for (bool b : *flags) {
        if (b) throw VisionError("mmproj: deepstack layers are not supported");
      }
    }
  }
  if (f.find_tensor("v.pre_ln.weight")) throw VisionError("mmproj: pre-LN is not supported");
  // llama.cpp b13415: set_limit_image_tokens(8, 4096), image_min/max_pixels
  // from the GGUF when present, then set_default_max_tokens(46 * 46) unless
  // image_max_tokens is given.
  const i64 area = i64{c.patch} * c.patch * c.merge * c.merge;
  i64 min_px = 8 * area;
  i64 max_px = (opt.image_max_tokens > 0 ? opt.image_max_tokens : 4096) * area;
  if (const auto v = f.get_int("clip.vision.image_min_pixels")) min_px = *v;
  if (opt.image_max_tokens <= 0) {
    if (const auto v = f.get_int("clip.vision.image_max_pixels")) max_px = *v;
    max_px = std::min<i64>(max_px, i64{46 * 46} * area);
  }
  min_px = std::min(min_px, max_px);
  c.max_tokens = static_cast<int>(max_px / area);
  c.min_tokens = static_cast<int>(min_px / area);

  const i64 E = c.n_embd;
  const i64 K = i64{3} * c.patch * c.patch;
  const std::string pe_name = "v.position_embd.weight";
  const gguf::TensorInfo& pe = tensor(f, pe_name);
  c.pos_side = static_cast<int>(std::lround(std::sqrt(static_cast<double>(pe.ne[1]))));
  if (i64{c.pos_side} * c.pos_side != pe.ne[1]) throw VisionError("mmproj: position grid is not square");
  I.pos = f32(f, pe_name, E * pe.ne[1]);
  I.patch_bias = f32(f, "v.patch_embd.bias", E);
  {
    const Weight w0 = weight(f, "v.patch_embd.weight", K, E);
    const Weight w1 = weight(f, "v.patch_embd.weight.1", K, E);
    I.patch_sum.resize(sz(E * K));
    std::vector<float> r1(sz(K));
    for (i64 o = 0; o < E; ++o) {
      float* dst = I.patch_sum.data() + o * K;
      cpu::dequantize_row(w0.type, w0.row(o), dst, K);
      cpu::dequantize_row(w1.type, w1.row(o), r1.data(), K);
      for (i64 i = 0; i < K; ++i) dst[i] += r1[sz(i)];
    }
    I.patch.type = GgmlType::F32;
    I.patch.n_in = K;
    I.patch.n_out = E;
    I.patch.row_stride = sz(K) * sizeof(float);
    I.patch.data = reinterpret_cast<const std::byte*>(I.patch_sum.data());
  }
  for (int il = 0; il < c.n_layer; ++il) {
    QwenLayer L;
    L.ln1_w = f32(f, blk(il, "ln1.weight"), E);
    L.ln1_b = f32(f, blk(il, "ln1.bias"), E);
    L.ln2_w = f32(f, blk(il, "ln2.weight"), E);
    L.ln2_b = f32(f, blk(il, "ln2.bias"), E);
    L.qkv = linear(f, blk(il, "attn_qkv"), E, 3 * E, true, opt.precision);
    L.o = linear(f, blk(il, "attn_out"), E, E, true, opt.precision);
    L.up = linear(f, blk(il, "ffn_up"), E, c.n_ff, true, opt.precision);
    L.down = linear(f, blk(il, "ffn_down"), c.n_ff, E, true, opt.precision);
    if (f.find_tensor(blk(il, "ffn_gate.weight"))) throw VisionError("mmproj: gated FFN is not supported");
    I.qlayers.push_back(std::move(L));
  }
  I.post_w = f32(f, "v.post_ln.weight", E);
  I.post_b = f32(f, "v.post_ln.bias", E);
  I.mm1 = linear(f, "mm.0", c.n_mm, c.n_mm, true, opt.precision);
  I.mm2 = linear(f, "mm.2", c.n_mm, c.n_out, true, opt.precision);
  I.gelu_tab = gelu_f16_table();
}

// The CUDA tower over the same mapped tensors; on any failure the encoder
// stays on the CPU.
void Encoder::Impl::init_gpu(const Options& o) {
  if (o.gpu_device < 0) return;
#ifdef DOLI_WITH_CUDA
  if (o.precision != Precision::kF32) return;
  try {
    auto f16 = [](const Linear& L) {
      if (L.w.type != GgmlType::F16) throw VisionError("the CUDA path needs F16 matrices");
      return reinterpret_cast<const std::uint16_t*>(L.w.data);
    };
    const auto& gf = *file;
    const i64 K = i64{3} * c.patch * c.patch;
    const Weight w0 = weight(gf, "v.patch_embd.weight", K, c.n_embd);
    const Weight w1 = weight(gf, "v.patch_embd.weight.1", K, c.n_embd);
    if (w0.type != GgmlType::F16 || w1.type != GgmlType::F16) throw VisionError("the CUDA path needs F16 matrices");
    cuda::QwenVisionWeights w;
    w.n_layer = c.n_layer;
    w.n_embd = c.n_embd;
    w.n_head = c.n_head;
    w.head_dim = c.head_dim;
    w.n_ff = c.n_ff;
    w.patch = c.patch;
    w.pos_side = c.pos_side;
    w.n_mm = c.n_mm;
    w.n_out = c.n_out;
    w.eps = c.eps;
    w.rope_theta = c.rope_theta;
    w.patch_w0 = reinterpret_cast<const std::uint16_t*>(w0.data);
    w.patch_w1 = reinterpret_cast<const std::uint16_t*>(w1.data);
    w.patch_b = patch_bias;
    w.pos = pos;
    for (const QwenLayer& L : qlayers) {
      cuda::QwenVisionWeights::Layer g;
      g.ln1_w = L.ln1_w;
      g.ln1_b = L.ln1_b;
      g.ln2_w = L.ln2_w;
      g.ln2_b = L.ln2_b;
      g.qkv_w = f16(L.qkv);
      g.o_w = f16(L.o);
      g.up_w = f16(L.up);
      g.down_w = f16(L.down);
      g.qkv_b = L.qkv.bias;
      g.o_b = L.o.bias;
      g.up_b = L.up.bias;
      g.down_b = L.down.bias;
      w.layers.push_back(g);
    }
    w.post_w = post_w;
    w.post_b = post_b;
    w.mm0_w = f16(mm1);
    w.mm2_w = f16(mm2);
    w.mm0_b = mm1.bias;
    w.mm2_b = mm2.bias;
    w.gelu_table = gelu_tab;
    gpu = std::make_unique<cuda::QwenVisionTower>(o.gpu_device, w);
  } catch (const std::exception& e) {
    std::cerr << "vision: no CUDA encoder on device " << o.gpu_device << " (" << e.what()
              << "); encoding on the CPU\n";
    gpu.reset();
  }
#else
  std::cerr << "vision: this build has no CUDA; encoding on the CPU\n";
#endif
}

std::array<int, 2> Encoder::Impl::qwen_size(int width, int height) const {
  if (width <= 0 || height <= 0) throw VisionError("empty image");
  const int align = c.patch * c.merge;
  const i64 area = i64{align} * align;
  const auto s = qwen_target_size(width, height, align, i64{c.min_tokens} * area, i64{c.max_tokens} * area);
  if (s[0] <= 0 || s[1] <= 0 || s[0] > 65536 || s[1] > 65536) {
    throw VisionError("image of " + std::to_string(width) + "x" + std::to_string(height) +
                      " px resizes to " + std::to_string(s[0]) + "x" + std::to_string(s[1]) +
                      " (limit 65536 per side)");
  }
  return s;
}

std::array<int, 2> Encoder::grid(int width, int height) const {
  const Config& c = impl_->c;
  if (c.projector == Projector::kQwen3vl) {
    const auto s = impl_->qwen_size(width, height);
    const int align = c.patch * c.merge;
    return {s[0] / align, s[1] / align};
  }
  if (width <= 0 || height <= 0) throw VisionError("empty image");
  const int align = c.patch * c.merge;
  const int gw = (width + align - 1) / align;
  const int gh = (height + align - 1) / align;
  if (i64{gw} * gh > c.max_tokens) {
    throw VisionError("image of " + std::to_string(width) + "x" + std::to_string(height) +
                      " px needs " + std::to_string(i64{gw} * gh) + " tokens (limit " +
                      std::to_string(c.max_tokens) + ")");
  }
  return {gw, gh};
}

Encoded Encoder::encode(const Image& im) {
  return impl_->c.projector == Projector::kQwen3vl ? impl_->encode_qwen(im) : impl_->encode(im);
}

// 2D RoPE on [T][n_head][64] rows (stride E): pairs (2i, 2i+1); the first
// half rotates by pw[t], the second by ph[t]. cs/sn: [position][16].
void Encoder::Impl::rope(float* buf, i64 T, const std::vector<int>& pw, const std::vector<int>& ph,
                         const std::vector<float>& cs, const std::vector<float>& sn) {
  const i64 E = c.n_embd;
  const int H = c.n_head;
  const int half = c.head_dim / 2;   // 32 dims per axis
  const int pairs = half / 2;        // 16 frequencies
  pool->parallel_for(T, 32, [&](i64 a, i64 b, int) {
    for (i64 t = a; t < b; ++t) {
      for (int hd = 0; hd < H; ++hd) {
        float* r = buf + t * E + i64{hd} * c.head_dim;
        for (int axis = 0; axis < 2; ++axis) {
          const int p = axis == 0 ? pw[sz(t)] : ph[sz(t)];
          const float* cp = cs.data() + i64{p} * pairs;
          const float* sp = sn.data() + i64{p} * pairs;
          float* xr = r + axis * half;
          for (int i = 0; i < pairs; ++i) {
            const float x0 = xr[2 * i], x1 = xr[2 * i + 1];
            xr[2 * i] = x0 * cp[i] - x1 * sp[i];
            xr[2 * i + 1] = x0 * sp[i] + x1 * cp[i];
          }
        }
      }
    }
  });
}

// Full (non-causal) attention over T tokens; q, k, v, att are [T][E].
void Encoder::Impl::attention(i64 T) {
  const int H = c.n_head;
  constexpr int D = 64;
  const i64 E = c.n_embd;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  constexpr i64 kRows = 4;
  constexpr i64 kTask = 32;
  constexpr i64 kKeys = 32;

  kt.resize(sz(E * T));
  pool->parallel_for(T, 64, [&](i64 a, i64 b, int) {
    for (i64 t = a; t < b; ++t) {
      const float* kr = k.data() + t * E;
      for (i64 ch = 0; ch < E; ++ch) kt[sz(ch * T + t)] = kr[ch];
    }
  });
  const i64 n_blocks = (T + kTask - 1) / kTask;
  const i64 width = (T + kKeys - 1) / kKeys * kKeys;
  pool->parallel_for(n_blocks * H, 1, [&](i64 i0, i64 i1, int) {
    thread_local std::vector<float> sc;
    sc.resize(sz(kRows * width));
    for (i64 ti = i0; ti < i1; ++ti) {
      const int hd = static_cast<int>(ti % H);
      const i64 r0 = (ti / H) * kTask;
      const i64 r1 = std::min(T, r0 + kTask);
      const float* ktb = kt.data() + i64{hd} * D * T;
      const float* vb = v.data() + i64{hd} * D;
      for (i64 r = r0; r < r1; r += kRows) {
        const i64 nr = std::min(kRows, r1 - r);
        const float* qr[kRows];
        for (i64 i = 0; i < kRows; ++i) qr[i] = q.data() + (r + std::min(i, nr - 1)) * E + i64{hd} * D;
        for (i64 j = 0; j < T; j += kKeys) {
          const i64 left = T - j;
          const __mmask16 m0 = cpu::lane_mask(left);
          const __mmask16 m1 = cpu::lane_mask(left - 16);
          __m512 acc[kRows][2];
          for (auto& a : acc) a[0] = a[1] = _mm512_setzero_ps();
          const float* kp = ktb + j;
          for (int d = 0; d < D; ++d) {
            const __m512 k0 = _mm512_maskz_loadu_ps(m0, kp + i64{d} * T);
            const __m512 k1 = _mm512_maskz_loadu_ps(m1, kp + i64{d} * T + 16);
            for (i64 i = 0; i < kRows; ++i) {
              const __m512 qv = _mm512_set1_ps(qr[i][d]);
              acc[i][0] = _mm512_fmadd_ps(qv, k0, acc[i][0]);
              acc[i][1] = _mm512_fmadd_ps(qv, k1, acc[i][1]);
            }
          }
          const __m512 vs = _mm512_set1_ps(scale);
          for (i64 i = 0; i < kRows; ++i) {
            _mm512_storeu_ps(sc.data() + i * width + j, _mm512_mul_ps(acc[i][0], vs));
            _mm512_storeu_ps(sc.data() + i * width + j + 16, _mm512_mul_ps(acc[i][1], vs));
          }
        }
        for (i64 i = 0; i < nr; ++i) {
          float* row = sc.data() + i * width;
          __m512 mx = _mm512_set1_ps(-INFINITY);
          i64 j = 0;
          for (; j + 16 <= T; j += 16) mx = _mm512_max_ps(mx, _mm512_loadu_ps(row + j));
          if (j < T) {
            const auto m = cpu::lane_mask(T - j);
            mx = _mm512_mask_max_ps(mx, m, mx, _mm512_maskz_loadu_ps(m, row + j));
          }
          const __m512 vmax = _mm512_set1_ps(_mm512_reduce_max_ps(mx));
          __m512 sum = _mm512_setzero_ps();
          for (j = 0; j < width; j += 16) {
            const i64 l = T - j;
            const __mmask16 m = cpu::lane_mask(l);
            const __m512 e = _mm512_maskz_mov_ps(m, cpu::v_expf(_mm512_sub_ps(_mm512_loadu_ps(row + j), vmax)));
            _mm512_storeu_ps(row + j, e);
            sum = _mm512_add_ps(sum, e);
          }
          const __m512 inv = _mm512_set1_ps(1.0f / _mm512_reduce_add_ps(sum));
          for (j = 0; j < width; j += 16) _mm512_storeu_ps(row + j, _mm512_mul_ps(_mm512_loadu_ps(row + j), inv));
        }
        __m512 acc[kRows][4];
        for (auto& a : acc) a[0] = a[1] = a[2] = a[3] = _mm512_setzero_ps();
        for (i64 j = 0; j < T; ++j) {
          const float* vj = vb + j * E;
          __m512 vv[4];
          for (int cc = 0; cc < 4; ++cc) vv[cc] = _mm512_loadu_ps(vj + 16 * cc);
          for (i64 i = 0; i < kRows; ++i) {
            const __m512 p = _mm512_set1_ps(sc[sz(i * width + j)]);
            for (int cc = 0; cc < 4; ++cc) acc[i][cc] = _mm512_fmadd_ps(p, vv[cc], acc[i][cc]);
          }
        }
        for (i64 i = 0; i < nr; ++i) {
          float* o = att.data() + (r + i) * E + i64{hd} * D;
          for (int cc = 0; cc < 4; ++cc) _mm512_storeu_ps(o + 16 * cc, acc[i][cc]);
        }
      }
    }
  });
}

// Qwen4 attention: llama.cpp's CPU flash attention (the tiled path for 64+
// queries) step for step. Query tiles of 64 rows, key tiles of 64; scores
// accumulate over d in order and are then scaled; online softmax per row
// (expf rescale when the max grows, ggml_v_expf for the tile, the tile sum
// in double); P V accumulates over keys in order; finally O / S. K and V
// already hold FP16-rounded values.
void Encoder::Impl::flash_attention(i64 T) {
  switch ((c.head_dim + 15) / 16) {
    case 4: flash_attention_nc<4>(T); break;
    case 5: flash_attention_nc<5>(T); break;
    case 8: flash_attention_nc<8>(T); break;
    default: throw VisionError("unsupported head size");
  }
}

// NC: 16-lane chunks per head row (V and O are padded to NC * 16).
template <int NC>
void Encoder::Impl::flash_attention_nc(i64 T) {
  const int H = c.n_head;
  const int D = c.head_dim;
  const i64 E = c.n_embd;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  constexpr int kQ = 64, kKV = 64, kRows = 4;
  const __mmask16 mlast = cpu::lane_mask(D - 16 * (NC - 1));
  // K and V packed per head and key tile, zero past T: kt holds tile-major
  // [hd][tile][d][64] (K transposed), vt [hd][t][NC * 16].
  const i64 n_kt = (T + kKV - 1) / kKV;
  const i64 Tp = n_kt * kKV;
  const int DV = NC * 16;
  kt.assign(sz(i64{H} * D * Tp), 0.0f);
  vt.assign(sz(i64{H} * Tp * DV), 0.0f);
  pool->parallel_for(T, 64, [&](i64 a, i64 b, int) {
    for (i64 t = a; t < b; ++t) {
      const i64 tile = t / kKV, j = t % kKV;
      for (int hd = 0; hd < H; ++hd) {
        const float* kr = k.data() + t * E + i64{hd} * D;
        float* kd = kt.data() + ((i64{hd} * n_kt + tile) * D) * kKV + j;
        for (int d = 0; d < D; ++d) kd[i64{d} * kKV] = kr[d];
        std::memcpy(vt.data() + (i64{hd} * Tp + t) * DV, v.data() + t * E + i64{hd} * D, sz(D) * sizeof(float));
      }
    }
  });
  const i64 n_qt = (T + kQ - 1) / kQ;
  pool->parallel_for(n_qt * H, 1, [&](i64 i0, i64 i1, int) {
    alignas(64) float sc[kQ][kKV];
    alignas(64) float ob[kQ][NC * 16];
    float M[kQ], S[kQ];
    for (i64 task = i0; task < i1; ++task) {
      const int hd = static_cast<int>(task % H);
      const i64 r0 = (task / H) * kQ;
      const int nq = static_cast<int>(std::min<i64>(kQ, T - r0));
      const float* ktb = kt.data() + i64{hd} * n_kt * D * kKV;
      const float* vb = vt.data() + i64{hd} * Tp * DV;
      for (int i = 0; i < nq; ++i) {
        M[i] = -INFINITY;
        S[i] = 0.0f;
        for (int cc = 0; cc < NC; ++cc) _mm512_store_ps(ob[i] + 16 * cc, _mm512_setzero_ps());
      }
      for (i64 ic = 0; ic < T; ic += kKV) {
        const int nkv = static_cast<int>(std::min<i64>(kKV, T - ic));
        // Scores for 4 rows x 64 keys at a time.
        for (int r = 0; r < nq; r += kRows) {
          const float* qr[kRows];
          for (int i = 0; i < kRows; ++i) qr[i] = q.data() + (r0 + r + std::min(i, nq - r - 1)) * E + i64{hd} * D;
          __m512 acc[kRows][4];
          for (auto& a : acc)
            for (auto& z : a) z = _mm512_setzero_ps();
          const float* kp = ktb + (ic / kKV) * D * kKV;
          for (int d = 0; d < D; ++d) {
            __m512 kv[4];
            for (int j = 0; j < 4; ++j) kv[j] = _mm512_loadu_ps(kp + i64{d} * kKV + 16 * j);
            for (int i = 0; i < kRows; ++i) {
              const __m512 qv = _mm512_set1_ps(qr[i][d]);
              for (int j = 0; j < 4; ++j) acc[i][j] = _mm512_fmadd_ps(qv, kv[j], acc[i][j]);
            }
          }
          const __m512 vs = _mm512_set1_ps(scale);
          for (int i = 0; i < kRows && r + i < nq; ++i) {
            for (int j = 0; j < 4; ++j) {
              __m512 sv = _mm512_mul_ps(acc[i][j], vs);
              const int left = nkv - 16 * j;
              if (left < 16) sv = _mm512_mask_mov_ps(_mm512_set1_ps(-INFINITY), cpu::lane_mask(left), sv);
              _mm512_store_ps(sc[r + i] + 16 * j, sv);
            }
          }
        }
        // Online softmax.
        for (int i = 0; i < nq; ++i) {
          float* row = sc[i];
          __m512 vmax = _mm512_load_ps(row);
          for (int j = 16; j < kKV; j += 16) vmax = _mm512_max_ps(vmax, _mm512_load_ps(row + j));
          const float tmax = _mm512_reduce_max_ps(vmax);
          const float mold = M[i];
          const float mnew = std::max(mold, tmax);
          if (mnew > mold) {
            const float ms = std::exp(mold - mnew);
            const __m512 m = _mm512_set1_ps(ms);
            for (int cc = 0; cc < NC; ++cc) _mm512_store_ps(ob[i] + 16 * cc, _mm512_mul_ps(_mm512_load_ps(ob[i] + 16 * cc), m));
            S[i] *= ms;
          }
          M[i] = mnew;
          double sum = 0;
          const __m512 mx = _mm512_set1_ps(mnew);
          for (int j = 0; j < kKV; j += 16) {
            const __m512 e = cpu::v_expf(_mm512_sub_ps(_mm512_load_ps(row + j), mx));
            _mm512_store_ps(row + j, e);
            sum += static_cast<double>(_mm512_reduce_add_ps(e));
          }
          S[i] = static_cast<float>(static_cast<double>(S[i]) + sum);
        }
        // O += P V, 4 rows at a time, keys in order.
        for (int r = 0; r < nq; r += kRows) {
          const int nr = std::min(kRows, nq - r);
          __m512 acc[kRows][NC];
          for (int i = 0; i < kRows; ++i)
            for (int cc = 0; cc < NC; ++cc) acc[i][cc] = _mm512_load_ps(ob[r + std::min(i, nr - 1)] + 16 * cc);
          for (int j = 0; j < nkv; ++j) {
            const float* vj = vb + (ic + j) * DV;
            __m512 vv[NC];
            for (int cc = 0; cc < NC; ++cc) vv[cc] = _mm512_loadu_ps(vj + 16 * cc);
            for (int i = 0; i < kRows; ++i) {
              const __m512 p = _mm512_set1_ps(sc[r + std::min(i, nr - 1)][j]);
              for (int cc = 0; cc < NC; ++cc) acc[i][cc] = _mm512_fmadd_ps(p, vv[cc], acc[i][cc]);
            }
          }
          for (int i = 0; i < nr; ++i)
            for (int cc = 0; cc < NC; ++cc) _mm512_store_ps(ob[r + i] + 16 * cc, acc[i][cc]);
        }
      }
      for (int i = 0; i < nq; ++i) {
        const float inv = S[i] == 0.0f ? 0.0f : 1.0f / S[i];
        const __m512 m = _mm512_set1_ps(inv);
        float* o = att.data() + (r0 + i) * E + i64{hd} * D;
        for (int cc = 0; cc < NC - 1; ++cc) _mm512_storeu_ps(o + 16 * cc, _mm512_mul_ps(_mm512_load_ps(ob[i] + 16 * cc), m));
        _mm512_mask_storeu_ps(o + 16 * (NC - 1), mlast, _mm512_mul_ps(_mm512_load_ps(ob[i] + 16 * (NC - 1)), m));
      }
    }
  });
}

Encoded Encoder::Impl::encode(const Image& im) {
  if (im.rgb.size() != sz(i64{im.width} * im.height * 3)) throw VisionError("image buffer size mismatch");
  Encoded out;
  {
    const int align = c.patch * c.merge;
    out.grid_w = (im.width + align - 1) / align;
    out.grid_h = (im.height + align - 1) / align;
    if (i64{out.grid_w} * out.grid_h > c.max_tokens) throw VisionError("image above the token limit");
  }
  out.n_out = c.n_out;
  const int P = c.patch;
  const int pw = out.grid_w * c.merge;  // patches per row
  const int ph = out.grid_h * c.merge;
  const i64 Np = i64{pw} * ph;
  const i64 T = Np + 1;
  const i64 E = c.n_embd;
  const i64 K = i64{3} * P * P;

  // Patches, normalized; padding is pixel value -1 before normalization.
  std::vector<float> patches(sz(Np * K));
  float mean[3], inv_std[3];
  for (int ch = 0; ch < 3; ++ch) {
    mean[ch] = c.mean[sz(ch)] * 255.0f;
    inv_std[ch] = c.std[sz(ch)] * 255.0f;
  }
  pool->parallel_for(Np, 16, [&](i64 a, i64 b, int) {
    for (i64 p = a; p < b; ++p) {
      const int py = static_cast<int>(p / pw), px = static_cast<int>(p % pw);
      float* dst = patches.data() + p * K;
      for (int ch = 0; ch < 3; ++ch) {
        for (int ky = 0; ky < P; ++ky) {
          const int y = py * P + ky;
          for (int kx = 0; kx < P; ++kx) {
            const int xx = px * P + kx;
            const float raw = (y < im.height && xx < im.width)
                                  ? static_cast<float>(im.rgb[sz((i64{y} * im.width + xx) * 3 + ch)])
                                  : -1.0f;
            dst[ch * P * P + ky * P + kx] = (raw - mean[ch]) / inv_std[ch];
          }
        }
      }
    }
  });

  h.resize(sz(T * E));
  x.resize(sz(T * E));
  q.resize(sz(T * E));
  k.resize(sz(T * E));
  v.resize(sz(T * E));
  att.resize(sz(T * E));
  f.resize(sz(T * c.n_ff));
  cpu::matmul(*pool, patch, patches.data(), Np, K, h.data() + E, E);
  patches.clear();
  patches.shrink_to_fit();

  // Position embeddings: bilinear resize of the learned grid (ggml_interpolate,
  // half-pixel centres, edge clamp) when the patch grid differs.
  {
    const int S = c.pos_side;
    const bool same = pw == S && ph == S;
    const float sfx = static_cast<float>(pw) / static_cast<float>(S);
    const float sfy = static_cast<float>(ph) / static_cast<float>(S);
    pool->parallel_for(Np, 16, [&](i64 a, i64 b, int) {
      for (i64 p = a; p < b; ++p) {
        const int py = static_cast<int>(p / pw), px = static_cast<int>(p % pw);
        float* dst = h.data() + (p + 1) * E;
        if (same) {
          const float* s = pos + p * E;
          for (i64 i = 0; i < E; ++i) dst[i] += s[i];
          continue;
        }
        const float fy = (static_cast<float>(py) + 0.5f) / sfy - 0.5f;
        const float fx = (static_cast<float>(px) + 0.5f) / sfx - 0.5f;
        i64 y0 = static_cast<i64>(std::floor(fy)), x0 = static_cast<i64>(std::floor(fx));
        i64 y1 = y0 + 1, x1 = x0 + 1;
        y0 = std::clamp<i64>(y0, 0, S - 1);
        y1 = std::clamp<i64>(y1, 0, S - 1);
        x0 = std::clamp<i64>(x0, 0, S - 1);
        x1 = std::clamp<i64>(x1, 0, S - 1);
        const float dy = std::clamp(fy - static_cast<float>(y0), 0.0f, 1.0f);
        const float dx = std::clamp(fx - static_cast<float>(x0), 0.0f, 1.0f);
        const float* pa = pos + (y0 * S + x0) * E;
        const float* pb = pos + (y0 * S + x1) * E;
        const float* pc = pos + (y1 * S + x0) * E;
        const float* pd = pos + (y1 * S + x1) * E;
        for (i64 i = 0; i < E; ++i) {
          dst[i] += pa[i] * (1 - dx) * (1 - dy) + pb[i] * dx * (1 - dy) + pc[i] * (1 - dx) * dy +
                    pd[i] * dx * dy;
        }
      }
    });
  }
  for (i64 i = 0; i < E; ++i) h[sz(i)] = cls[i] + cls_pos[i];

  // Pre-LN (in place).
  pool->parallel_for(T, 32, [&](i64 a, i64 b, int) {
    for (i64 t = a; t < b; ++t) layer_norm(h.data() + t * E, pre_w, pre_b, h.data() + t * E, E, c.eps);
  });

  // RoPE tables: positions 0 .. max(pw, ph); CLS at (0, 0), patches 1-based.
  std::vector<int> pos_w(sz(T)), pos_h(sz(T));
  for (i64 p = 0; p < Np; ++p) {
    pos_w[sz(p + 1)] = static_cast<int>(p % pw) + 1;
    pos_h[sz(p + 1)] = static_cast<int>(p / pw) + 1;
  }
  const int pairs = c.head_dim / 4;
  const int n_p = std::max(pw, ph) + 1;
  std::vector<float> cs(sz(i64{n_p} * pairs)), sn(sz(i64{n_p} * pairs));
  {
    const float theta_scale = std::pow(c.rope_theta, -2.0f / static_cast<float>(c.head_dim / 2));
    for (int p = 0; p < n_p; ++p) {
      float theta = static_cast<float>(p);
      for (int i = 0; i < pairs; ++i) {
        cs[sz(i64{p} * pairs + i)] = std::cos(theta);
        sn[sz(i64{p} * pairs + i)] = std::sin(theta);
        theta *= theta_scale;
      }
    }
  }

  for (const Layer& L : layers) {
    pool->parallel_for(T, 32, [&](i64 a, i64 b, int) {
      for (i64 t = a; t < b; ++t) layer_norm(h.data() + t * E, L.ln1_w, L.ln1_b, x.data() + t * E, E, c.eps);
    });
    apply(L.q, x.data(), T, q.data());
    apply(L.k, x.data(), T, k.data(), L.q.packed && L.k.packed);
    apply(L.v, x.data(), T, v.data(), L.q.packed && L.v.packed);
    rope(q.data(), T, pos_w, pos_h, cs, sn);
    rope(k.data(), T, pos_w, pos_h, cs, sn);
    attention(T);
    apply(L.o, att.data(), T, x.data());
    pool->parallel_for(T, 32, [&](i64 a, i64 b, int) {
      for (i64 t = a; t < b; ++t) {
        float* hr = h.data() + t * E;
        const float* o = x.data() + t * E;
        for (i64 i = 0; i < E; ++i) hr[i] += o[i] * L.ls1[i];
        layer_norm(hr, L.ln2_w, L.ln2_b, x.data() + t * E, E, c.eps);
      }
    });
    apply(L.up, x.data(), T, f.data());
    pool->parallel_for(T, 16, [&](i64 a, i64 b, int) {
      gelu_erf(f.data() + a * c.n_ff, (b - a) * c.n_ff);
    });
    apply(L.down, f.data(), T, x.data());
    pool->parallel_for(T, 32, [&](i64 a, i64 b, int) {
      for (i64 t = a; t < b; ++t) {
        float* hr = h.data() + t * E;
        const float* o = x.data() + t * E;
        for (i64 i = 0; i < E; ++i) hr[i] += o[i] * L.ls2[i];
      }
    });
  }

  // Drop CLS; merge 2x2 neighbours: token (gy, gx) = concat over (dy, dx) of
  // patch (2gy + dy, 2gx + dx), dx fastest.
  const i64 Nt = out.n_tokens();
  const int M = c.merge;
  merged.resize(sz(Nt * c.n_mm));
  pool->parallel_for(Nt, 16, [&](i64 a, i64 b, int) {
    for (i64 t = a; t < b; ++t) {
      const int gy = static_cast<int>(t / out.grid_w), gx = static_cast<int>(t % out.grid_w);
      float* dst = merged.data() + t * c.n_mm;
      for (int dy = 0; dy < M; ++dy) {
        for (int dx = 0; dx < M; ++dx) {
          const i64 p = i64{gy * M + dy} * pw + (gx * M + dx);
          std::memcpy(dst + (dy * M + dx) * E, h.data() + (p + 1) * E, sz(E) * sizeof(float));
        }
      }
    }
  });
  std::vector<float> m2(sz(Nt * c.n_mm));
  apply(mm1, merged.data(), Nt, m2.data());
  pool->parallel_for(Nt, 4, [&](i64 a, i64 b, int) { gelu_erf(m2.data() + a * c.n_mm, (b - a) * c.n_mm); });
  out.embd.resize(sz(Nt * c.n_out));
  apply(mm2, m2.data(), Nt, out.embd.data());
  return out;
}

// Qwen4 (qwen3vl_merger). Patches and tokens stay in merge order (see the
// header): patch i belongs to merged token i / 4, so the merge is a reshape.
Encoded Encoder::Impl::encode_qwen(const Image& src) {
  if (src.rgb.size() != sz(i64{src.width} * src.height * 3)) throw VisionError("image buffer size mismatch");
  const auto size = qwen_size(src.width, src.height);
  const int M = c.merge;
  const int P = c.patch;
  Image resized;
  const Image* im = &src;
  if (size[0] != src.width || size[1] != src.height) {
    resized = resize_bicubic(src, size[0], size[1]);
    im = &resized;
  }
  Encoded out;
  out.grid_w = size[0] / (P * M);
  out.grid_h = size[1] / (P * M);
  out.n_out = c.n_out;
  const int pw = out.grid_w * M;  // patches per row
  const int ph = out.grid_h * M;
  const i64 T = i64{pw} * ph;
  const i64 E = c.n_embd;
  const i64 K = i64{3} * P * P;
  const int D = c.head_dim;
  // Patch row / column of the patch at merge-order index p.
  auto patch_yx = [&](i64 p, int& py, int& px) {
    const i64 g = p / (M * M);
    const int r = static_cast<int>(p % (M * M));
    py = static_cast<int>(g / out.grid_w) * M + r / M;
    px = static_cast<int>(g % out.grid_w) * M + r % M;
  };

  // Patches: x / 255, normalized, rounded to FP16 (ggml's im2col for an F16
  // kernel).
  std::vector<float> patches(sz(T * K));
  pool->parallel_for(T, 16, [&](i64 a, i64 b, int) {
    for (i64 p = a; p < b; ++p) {
      int py, px;
      patch_yx(p, py, px);
      float* dst = patches.data() + p * K;
      for (int ch = 0; ch < 3; ++ch) {
        for (int ky = 0; ky < P; ++ky) {
          const std::uint8_t* row = im->rgb.data() + (i64{py * P + ky} * im->width + px * P) * 3 + ch;
          for (int kx = 0; kx < P; ++kx) {
            const float u = static_cast<float>(row[kx * 3]) / 255.0f;
            dst[ch * P * P + ky * P + kx] = f16_round((u - c.mean[sz(ch)]) / c.std[sz(ch)]);
          }
        }
      }
    }
  });
  last_gpu = false;
#ifdef DOLI_WITH_CUDA
  if (gpu) {
    std::vector<std::uint16_t> half(patches.size());
    pool->parallel_for(T, 64, [&](i64 a, i64 b, int) {
      for (i64 i = a * K; i < b * K; ++i) half[sz(i)] = _cvtss_sh(patches[sz(i)], _MM_FROUND_TO_NEAREST_INT);
    });
    out.embd.resize(sz(out.n_tokens() * c.n_out));
    try {
      gpu->encode(half.data(), out.grid_w, out.grid_h, out.embd.data());
      last_gpu = true;
      return out;
    } catch (const std::exception& e) {
      std::cerr << "vision: CUDA encode failed (" << e.what() << "); encoding this image on the CPU\n";
    }
  }
#endif
  h.resize(sz(T * E));
  x.resize(sz(T * E));
  q.resize(sz(T * E));
  k.resize(sz(T * E));
  v.resize(sz(T * E));
  att.resize(sz(T * E));
  f.resize(sz(T * std::max<i64>(c.n_ff, 3 * E)));
  cpu::matmul(*pool, patch, patches.data(), T, K, h.data(), E);
  patches.clear();
  patches.shrink_to_fit();

  // + bias, + position embeddings (ggml_interpolate bilinear, align corners).
  {
    const int S = c.pos_side;
    const bool same = pw == S && ph == S;
    const float sfx = pw > 1 && S > 1 ? static_cast<float>(pw - 1) / static_cast<float>(S - 1)
                                      : static_cast<float>(pw) / static_cast<float>(S);
    const float sfy = ph > 1 && S > 1 ? static_cast<float>(ph - 1) / static_cast<float>(S - 1)
                                      : static_cast<float>(ph) / static_cast<float>(S);
    pool->parallel_for(T, 16, [&](i64 a, i64 b, int) {
      std::vector<float> pe(sz(E));
      for (i64 p = a; p < b; ++p) {
        int py, px;
        patch_yx(p, py, px);
        float* dst = h.data() + p * E;
        if (same) {
          const float* s = pos + (i64{py} * S + px) * E;
          for (i64 i = 0; i < E; ++i) dst[i] = (dst[i] + patch_bias[i]) + s[i];
          continue;
        }
        const float fy = static_cast<float>(py) / sfy;
        const float fx = static_cast<float>(px) / sfx;
        i64 y0 = static_cast<i64>(std::floor(fy)), x0 = static_cast<i64>(std::floor(fx));
        i64 y1 = y0 + 1, x1 = x0 + 1;
        y0 = std::clamp<i64>(y0, 0, S - 1);
        y1 = std::clamp<i64>(y1, 0, S - 1);
        x0 = std::clamp<i64>(x0, 0, S - 1);
        x1 = std::clamp<i64>(x1, 0, S - 1);
        const float dy = std::clamp(fy - static_cast<float>(y0), 0.0f, 1.0f);
        const float dx = std::clamp(fx - static_cast<float>(x0), 0.0f, 1.0f);
        const float* pa = pos + (y0 * S + x0) * E;
        const float* pb = pos + (y0 * S + x1) * E;
        const float* pc = pos + (y1 * S + x0) * E;
        const float* pd = pos + (y1 * S + x1) * E;
        for (i64 i = 0; i < E; ++i) {
          const float pv = pa[i] * (1 - dx) * (1 - dy) + pb[i] * dx * (1 - dy) + pc[i] * (1 - dx) * dy +
                           pd[i] * dx * dy;
          dst[i] = (dst[i] + patch_bias[i]) + pv;
        }
      }
    });
  }

  // Vision RoPE tables (ggml_rope_multi, GGML_ROPE_TYPE_VISION, n_dims =
  // D / 2, sections D / 4 each): pair i < D / 4 rotates by row * s^i, pair
  // D / 4 + j by column * s^j, with s = theta^(-2 / (D / 2)) and the angle
  // built by repeated multiplication as ggml does.
  const int quarter = D / 4;
  const int n_p = std::max(pw, ph);
  std::vector<float> cs(sz(i64{n_p} * quarter)), sn(sz(i64{n_p} * quarter));
  {
    const float theta_scale = std::pow(c.rope_theta, -2.0f / static_cast<float>(D / 2));
    for (int p = 0; p < n_p; ++p) {
      float theta = static_cast<float>(p);
      for (int i = 0; i < quarter; ++i) {
        cs[sz(i64{p} * quarter + i)] = std::cos(theta);
        sn[sz(i64{p} * quarter + i)] = std::sin(theta);
        theta *= theta_scale;
      }
    }
  }
  auto rope = [&](float* buf) {
    const int H = c.n_head;
    const int half = D / 2;
    pool->parallel_for(T, 32, [&](i64 a, i64 b, int) {
      for (i64 t = a; t < b; ++t) {
        int py, px;
        patch_yx(t, py, px);
        const float* cy = cs.data() + i64{py} * quarter;
        const float* sy = sn.data() + i64{py} * quarter;
        const float* cx = cs.data() + i64{px} * quarter;
        const float* sx = sn.data() + i64{px} * quarter;
        for (int hd = 0; hd < H; ++hd) {
          float* r = buf + t * E + i64{hd} * D;
          for (int i = 0; i < half; ++i) {
            const float co = i < quarter ? cy[i] : cx[i - quarter];
            const float si = i < quarter ? sy[i] : sx[i - quarter];
            const float x0 = r[i], x1 = r[i + half];
            r[i] = x0 * co - x1 * si;
            r[i + half] = x0 * si + x1 * co;
          }
        }
      }
    });
  };

  auto norm_rows = [&](const float* in, const float* w, const float* b, float* o) {
    pool->parallel_for(T, 32, [&](i64 a, i64 e, int) {
      for (i64 t = a; t < e; ++t) layer_norm(in + t * E, w, b, o + t * E, E, c.eps);
    });
  };
  auto add_rows = [&](float* acc, const float* add) {
    pool->parallel_for(T, 32, [&](i64 a, i64 b, int) {
      for (i64 t = a; t < b; ++t) {
        float* hr = acc + t * E;
        const float* o = add + t * E;
        for (i64 i = 0; i < E; ++i) hr[i] += o[i];
      }
    });
  };

  for (const QwenLayer& L : qlayers) {
    norm_rows(h.data(), L.ln1_w, L.ln1_b, x.data());
    apply(L.qkv, x.data(), T, f.data());
    // Split QKV; K and V go through FP16 as in llama.cpp's flash attention.
    pool->parallel_for(T, 32, [&](i64 a, i64 b, int) {
      for (i64 t = a; t < b; ++t) {
        const float* r = f.data() + t * 3 * E;
        std::memcpy(q.data() + t * E, r, sz(E) * sizeof(float));
        std::memcpy(k.data() + t * E, r + E, sz(E) * sizeof(float));
        std::memcpy(v.data() + t * E, r + 2 * E, sz(E) * sizeof(float));
        round_f16(v.data() + t * E, E);
      }
    });
    rope(q.data());
    rope(k.data());
    pool->parallel_for(T, 64, [&](i64 a, i64 b, int) { round_f16(k.data() + a * E, (b - a) * E); });
    flash_attention(T);
    apply(L.o, att.data(), T, x.data());
    add_rows(h.data(), x.data());
    norm_rows(h.data(), L.ln2_w, L.ln2_b, x.data());
    apply(L.up, x.data(), T, f.data());
    pool->parallel_for(T, 16, [&](i64 a, i64 b, int) {
      gelu_table(f.data() + a * c.n_ff, (b - a) * c.n_ff, gelu_tab);
    });
    apply(L.down, f.data(), T, x.data());
    add_rows(h.data(), x.data());
  }
  norm_rows(h.data(), post_w, post_b, h.data());

  // Merge: four consecutive patches form one token's 4E input.
  const i64 Nt = out.n_tokens();
  std::vector<float> m2(sz(Nt * c.n_mm));
  apply(mm1, h.data(), Nt, m2.data());
  pool->parallel_for(Nt, 4, [&](i64 a, i64 b, int) { gelu_table(m2.data() + a * c.n_mm, (b - a) * c.n_mm, gelu_tab); });
  out.embd.resize(sz(Nt * c.n_out));
  apply(mm2, m2.data(), Nt, out.embd.data());
  return out;
}

}  // namespace doli::vision
