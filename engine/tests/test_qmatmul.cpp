// Fast quantized mat-mul (backend/cpu/qmatmul) against an exact reference:
// the weights dequantized bit-exactly (cpu::dequantize_row) times the
// activations as quantized (q * d), summed in double.

#include <cmath>
#include <cstring>
#include <random>
#include <vector>

#include <gtest/gtest.h>
#include <immintrin.h>

#include "backend/cpu/qmatmul.h"
#include "backend/cpu/quant.h"

namespace cpu = doli::cpu;
using doli::gguf::GgmlType;
using i64 = std::int64_t;

namespace {

std::uint16_t to_fp16(float x) { return static_cast<std::uint16_t>(_cvtss_sh(x, 0)); }

// Random rows of the given type, as raw bytes.
std::vector<std::byte> random_weight(GgmlType type, i64 n_out, i64 n_in, std::mt19937& rng,
                                     std::size_t& row_stride) {
  row_stride = cpu::row_bytes(type, n_in);
  std::vector<std::byte> w(row_stride * static_cast<std::size_t>(n_out));
  std::uniform_int_distribution<int> byte(0, 255);
  for (auto& b : w) b = static_cast<std::byte>(byte(rng));
  std::uniform_real_distribution<float> scale(0.002f, 0.05f);
  // Valid scales (random bytes could be NaN/inf as FP16).
  const i64 nb = n_in / doli::gguf::type_traits(type).block_size;
  for (i64 r = 0; r < n_out; ++r) {
    std::byte* row = w.data() + static_cast<std::size_t>(r) * row_stride;
    for (i64 b = 0; b < nb; ++b) {
      switch (type) {
        case GgmlType::Q8_0: {
          auto* blk = reinterpret_cast<cpu::BlockQ8_0*>(row) + b;
          blk->d = to_fp16(scale(rng));
          break;
        }
        case GgmlType::Q5_K: {
          auto* blk = reinterpret_cast<cpu::BlockQ5_K*>(row) + b;
          blk->d = to_fp16(scale(rng));
          blk->dmin = to_fp16(scale(rng));
          break;
        }
        case GgmlType::Q4_K: {
          auto* blk = reinterpret_cast<cpu::BlockQ4_K*>(row) + b;
          blk->d = to_fp16(scale(rng));
          blk->dmin = to_fp16(scale(rng));
          break;
        }
        case GgmlType::NVFP4: {
          auto* blk = reinterpret_cast<cpu::BlockNvfp4*>(row) + b;
          for (auto& d : blk->d) d = static_cast<std::uint8_t>(byte(rng) & 0x7E);  // finite
          break;
        }
        default:
          break;
      }
    }
  }
  return w;
}

struct Case {
  GgmlType type;
  i64 n_out, n_in, n_tok;
};

void check(const Case& c, bool gather) {
  std::mt19937 rng(static_cast<unsigned>(c.n_out * 131 + c.n_in * 7 + c.n_tok + static_cast<int>(c.type)));
  std::size_t stride = 0;
  const auto bytes = random_weight(c.type, c.n_out, c.n_in, rng, stride);
  cpu::Weight w;
  w.type = c.type;
  w.n_in = c.n_in;
  w.n_out = c.n_out;
  w.row_stride = stride;
  w.data = bytes.data();
  ASSERT_TRUE(cpu::qmm_quantized(w));

  // A pool of 3 tokens' activations more than used, so gather can pick.
  const i64 n_act = c.n_tok + 3;
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> x(static_cast<std::size_t>(n_act * c.n_in));
  for (auto& v : x) v = nd(rng);
  std::fill(x.begin(), x.begin() + 32, 0.0f);  // an all-zero block
  x[40] = 1e4f;                                 // a large one
  cpu::QuantizedActs qa;
  qa.quantize(nullptr, x.data(), n_act, c.n_in, c.n_in);

  std::vector<std::int32_t> toks(static_cast<std::size_t>(c.n_tok));
  for (i64 i = 0; i < c.n_tok; ++i) toks[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(gather ? (n_act - 1 - i) : i);

  // Run in two row ranges to cover tile edges.
  std::vector<float> y(static_cast<std::size_t>(c.n_tok * c.n_out), -7.0f);
  const cpu::QmmInput in{x.data(), c.n_in, &qa};
  const i64 split = (c.n_out / 3) | 1;  // odd: tiles straddle the split
  cpu::qmm_rows(w, in, gather ? toks.data() : nullptr, c.n_tok, 0, split, y.data(), c.n_out);
  cpu::qmm_rows(w, in, gather ? toks.data() : nullptr, c.n_tok, split, c.n_out, y.data(), c.n_out);

  std::vector<float> wrow(static_cast<std::size_t>(c.n_in));
  for (i64 r = 0; r < c.n_out; ++r) {
    cpu::dequantize_row(c.type, w.row(r), wrow.data(), c.n_in);
    for (i64 i = 0; i < c.n_tok; ++i) {
      const i64 t = toks[static_cast<std::size_t>(i)];
      double ref = 0, mag = 0;
      for (i64 k = 0; k < c.n_in; ++k) {
        const double xv = static_cast<double>(qa.q(t)[k]) * qa.d(t)[k / 32];
        ref += static_cast<double>(wrow[static_cast<std::size_t>(k)]) * xv;
        mag += std::abs(static_cast<double>(wrow[static_cast<std::size_t>(k)]) * xv);
      }
      const double got = y[static_cast<std::size_t>(i * c.n_out + r)];
      ASSERT_NEAR(got, ref, 2e-6 * mag + 1e-6)
          << doli::gguf::type_traits(c.type).name << " row " << r << " token " << i;
    }
  }
}

}  // namespace

TEST(Qmm, MatchesExactReference) {
  for (const auto type : {GgmlType::Q8_0, GgmlType::NVFP4, GgmlType::Q5_K, GgmlType::Q4_K}) {
    for (const i64 n_tok : {1, 2, 3, 4, 5, 9}) {
      check({type, 37, 512, n_tok}, false);
      check({type, 37, 512, n_tok}, true);
    }
    check({type, 64, 2304, 1}, false);
  }
}

TEST(Qmm, FloatTypesUseTheFloatPath) {
  const i64 n_out = 5, n_in = 48;
  std::vector<float> wf(static_cast<std::size_t>(n_out * n_in));
  std::mt19937 rng(1);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  for (auto& v : wf) v = nd(rng);
  cpu::Weight w;
  w.type = GgmlType::F32;
  w.n_in = n_in;
  w.n_out = n_out;
  w.row_stride = static_cast<std::size_t>(n_in) * 4;
  w.data = reinterpret_cast<const std::byte*>(wf.data());
  EXPECT_FALSE(cpu::qmm_quantized(w));
  std::vector<float> x(static_cast<std::size_t>(2 * n_in));
  for (auto& v : x) v = nd(rng);
  std::vector<float> y(static_cast<std::size_t>(2 * n_out));
  const std::int32_t toks[2] = {1, 0};
  cpu::qmm_rows(w, {x.data(), n_in, nullptr}, toks, 2, 0, n_out, y.data(), n_out);
  for (i64 i = 0; i < 2; ++i) {
    for (i64 r = 0; r < n_out; ++r) {
      const float ref = cpu::dot(wf.data() + r * n_in, x.data() + toks[i] * n_in, n_in);
      EXPECT_NEAR(y[static_cast<std::size_t>(i * n_out + r)], ref, 1e-4f);
    }
  }
}
