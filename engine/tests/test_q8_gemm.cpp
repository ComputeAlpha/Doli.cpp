// Int8 VNNI GEMM against an exact reference of ggml's Q8_0 x Q8_0 product.

#include <cmath>
#include <cstring>
#include <random>
#include <vector>

#include <gtest/gtest.h>
#include <immintrin.h>

#include "backend/cpu/q8_gemm.h"
#include "backend/cpu/quant.h"

namespace cpu = doli::cpu;

namespace {

std::uint16_t to_fp16(float x) {
  return static_cast<std::uint16_t>(_cvtss_sh(x, 0));
}

// Random Q8_0 matrix [n_out x n_in].
std::vector<cpu::BlockQ8_0> random_q8(std::int64_t n_out, std::int64_t n_in, std::mt19937& rng) {
  std::uniform_int_distribution<int> q(-127, 127);
  std::uniform_real_distribution<float> d(0.001f, 0.05f);
  std::vector<cpu::BlockQ8_0> w(static_cast<std::size_t>(n_out * n_in / 32));
  for (auto& b : w) {
    b.d = to_fp16(d(rng));
    for (auto& v : b.qs) v = static_cast<std::int8_t>(q(rng));
  }
  return w;
}

void check(std::int64_t n_out, std::int64_t n_in, std::int64_t n_tok, int threads) {
  std::mt19937 rng(static_cast<unsigned>(n_out * 31 + n_in * 7 + n_tok));
  auto blocks = random_q8(n_out, n_in, rng);
  cpu::Weight w;
  w.type = doli::gguf::GgmlType::Q8_0;
  w.n_in = n_in;
  w.n_out = n_out;
  w.row_stride = static_cast<std::size_t>(n_in / 32) * sizeof(cpu::BlockQ8_0);
  w.data = reinterpret_cast<const std::byte*>(blocks.data());

  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> x(static_cast<std::size_t>(n_tok * n_in));
  for (auto& v : x) v = nd(rng);
  x[0] = 0.0f;  // includes an all-zero-ish block edge case below
  if (n_in >= 64) std::fill(x.begin() + 32, x.begin() + 64, 0.0f);

  cpu::ThreadPool pool(threads);
  const auto packed = cpu::PackedQ8::pack(w);
  cpu::QuantizedActs qa;
  qa.quantize(pool, x.data(), n_tok, n_in, n_in);
  std::vector<float> y(static_cast<std::size_t>(n_tok * n_out), -1.0f);
  cpu::gemm_q8(pool, packed, qa, y.data(), n_out);

  // Reference: the same quantization, then exact integer block sums.
  const std::int64_t nb = n_in / 32;
  std::vector<std::int8_t> xq(static_cast<std::size_t>(n_in));
  std::vector<float> xd(static_cast<std::size_t>(nb));
  double max_err = 0.0;
  for (std::int64_t t = 0; t < n_tok; ++t) {
    cpu::quantize_row_q8_0(x.data() + t * n_in, xq.data(), xd.data(), n_in);
    for (std::int64_t r = 0; r < n_out; ++r) {
      const auto* row = reinterpret_cast<const cpu::BlockQ8_0*>(w.row(r));
      double ref = 0.0, mag = 0.0;
      for (std::int64_t b = 0; b < nb; ++b) {
        std::int64_t s = 0;
        for (int i = 0; i < 32; ++i) s += row[b].qs[i] * xq[static_cast<std::size_t>(b * 32 + i)];
        const double scale = static_cast<double>(cpu::fp16_to_fp32(row[b].d)) * xd[static_cast<std::size_t>(b)];
        ref += static_cast<double>(s) * scale;
        mag += std::abs(static_cast<double>(s) * scale);
      }
      const double got = y[static_cast<std::size_t>(t * n_out + r)];
      max_err = std::max(max_err, std::abs(got - ref) / (mag + 1e-6));
    }
  }
  EXPECT_LT(max_err, 1e-5) << n_out << "x" << n_in << " tokens " << n_tok;

  // And against the float product (quantization error only).
  std::vector<float> yf(static_cast<std::size_t>(n_tok * n_out));
  cpu::matmul(pool, w, x.data(), n_tok, n_in, yf.data(), n_out);
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < yf.size(); ++i) {
    num += (y[i] - yf[i]) * static_cast<double>(y[i] - yf[i]);
    den += static_cast<double>(yf[i]) * yf[i];
  }
  EXPECT_LT(std::sqrt(num / den), 0.02);
}

}  // namespace

TEST(Q8Gemm, QuantizeRowMatchesGgml) {
  std::vector<float> x(64);
  for (int i = 0; i < 64; ++i) x[static_cast<std::size_t>(i)] = std::sin(0.37f * static_cast<float>(i)) * 3.0f;
  std::vector<std::int8_t> q(64);
  std::vector<float> d(2);
  cpu::quantize_row_q8_0(x.data(), q.data(), d.data(), 64);
  for (int b = 0; b < 2; ++b) {
    float amax = 0;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::abs(x[static_cast<std::size_t>(b * 32 + i)]));
    EXPECT_EQ(d[static_cast<std::size_t>(b)], cpu::fp16_to_fp32(to_fp16(amax / 127.f)));
    for (int i = 0; i < 32; ++i) {
      const float v = x[static_cast<std::size_t>(b * 32 + i)] * (127.f / amax);
      EXPECT_EQ(q[static_cast<std::size_t>(b * 32 + i)], static_cast<std::int8_t>(std::nearbyint(v)));
    }
  }
}

TEST(Q8Gemm, MatchesExactReference) {
  check(16, 32, 1, 1);
  check(32, 64, 7, 2);
  check(64, 1024, 9, 4);
  check(1024, 1024, 67, 6);
  check(48, 3072, 130, 3);
}
