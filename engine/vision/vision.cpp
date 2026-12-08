#include "vision/vision.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

#include <immintrin.h>

#include "backend/cpu/ops.h"
#include "backend/cpu/q8_gemm.h"
#include "backend/cpu/quant.h"
#include "backend/cpu/simd.h"
#include "backend/cpu/thread_pool.h"
#include "gguf/gguf.h"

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

}  // namespace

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
  Weight patch;  // [n_embd][3 * patch * patch], F16
  const float* pos = nullptr;  // [pos_side^2][n_embd]
  const float* cls = nullptr;
  const float* cls_pos = nullptr;
  const float *pre_w = nullptr, *pre_b = nullptr;
  std::vector<Layer> layers;
  Linear mm1, mm2;

  std::vector<float> h, x, q, k, v, kt, att, f, merged;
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
  Encoded encode(const Image& im);
};

Encoder::Encoder() : impl_(std::make_unique<Impl>()) {}
Encoder::~Encoder() = default;
const Config& Encoder::config() const noexcept { return impl_->c; }

std::unique_ptr<Encoder> Encoder::load(const std::filesystem::path& path, const Options& opt) {
  auto file = std::make_unique<gguf::GgufFile>(gguf::GgufFile::open(path));
  const auto& f = *file;
  if (f.require_string("general.architecture") != "clip" ||
      f.get_string("clip.vision.projector_type").value_or("") != "inkling2v") {
    throw VisionError(path.string() + ": not an inkling2v mmproj");
  }
  std::unique_ptr<Encoder> enc(new Encoder());
  auto& I = *enc->impl_;
  Config& c = I.c;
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

std::array<int, 2> Encoder::grid(int width, int height) const {
  const Config& c = impl_->c;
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

Encoded Encoder::encode(const Image& im) { return impl_->encode(im); }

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

}  // namespace doli::vision
