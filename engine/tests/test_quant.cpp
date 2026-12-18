#include <cmath>
#include <cstring>
#include <random>
#include <vector>

#include <gtest/gtest.h>
#include <immintrin.h>

#include "backend/cpu/ops.h"
#include "backend/cpu/quant.h"
#include "backend/cpu/thread_pool.h"

using doli::gguf::GgmlType;
namespace cpu = doli::cpu;

namespace {

std::uint16_t f32_to_f16_bits(float f) {
  // Exact for the values used below (representable in fp16).
  return static_cast<std::uint16_t>(_cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT));
}

}  // namespace

TEST(Quant, Fp16AndBf16Conversions) {
  for (float f : {0.0f, -0.0f, 1.0f, -2.5f, 65504.0f, 6.103515625e-05f, 5.9604645e-08f}) {
    EXPECT_EQ(cpu::fp16_to_fp32(f32_to_f16_bits(f)), f) << f;
  }
  EXPECT_TRUE(std::isinf(cpu::fp16_to_fp32(0x7C00)));
  EXPECT_TRUE(std::isnan(cpu::fp16_to_fp32(0x7E00)));
  EXPECT_EQ(cpu::bf16_to_fp32(0x3F80), 1.0f);
  EXPECT_EQ(cpu::bf16_to_fp32(0xC020), -2.5f);
}

TEST(Quant, Ue4m3Scales) {
  EXPECT_EQ(cpu::ue4m3_to_fp32_half(0x00), 0.0f);
  EXPECT_EQ(cpu::ue4m3_to_fp32_half(0x7F), 0.0f);                   // NaN encoding decodes as 0
  EXPECT_EQ(cpu::ue4m3_to_fp32_half(0x38), 0.5f);                   // exp 7, man 0: 1.0 * 0.5
  EXPECT_EQ(cpu::ue4m3_to_fp32_half(0x3C), 0.75f);                  // 1.5 * 0.5
  EXPECT_EQ(cpu::ue4m3_to_fp32_half(0x01), std::ldexp(1.0f, -10));  // subnormal 2^-9 * 0.5
  EXPECT_EQ(cpu::ue4m3_to_fp32_half(0x7E), 224.0f);                 // max: 1.75 * 2^8 * 0.5
}

TEST(Quant, Q8_0Row) {
  std::vector<cpu::BlockQ8_0> blocks(2);
  for (int b = 0; b < 2; ++b) {
    blocks[static_cast<std::size_t>(b)].d = f32_to_f16_bits(b == 0 ? 0.5f : -0.25f);
    for (int i = 0; i < 32; ++i) {
      blocks[static_cast<std::size_t>(b)].qs[i] = static_cast<std::int8_t>(i * 7 - 100 + b);
    }
  }
  std::vector<float> out(64);
  cpu::dequantize_row(GgmlType::Q8_0, blocks.data(), out.data(), 64);
  for (int b = 0; b < 2; ++b) {
    for (int i = 0; i < 32; ++i) {
      const float d = b == 0 ? 0.5f : -0.25f;
      EXPECT_EQ(out[static_cast<std::size_t>(b * 32 + i)], static_cast<float>(i * 7 - 100 + b) * d);
    }
  }
}

// IQ4_NL (the Qwen4 n-gram table): 4-bit indices into ggml's non-linear
// table, low nibbles the first 16 values of a block, high nibbles the last 16.
TEST(Quant, Iq4NlRow) {
  static constexpr float kValues[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                        1,    13,   25,  38,  53,  69,  89,  113};
  std::vector<cpu::BlockIq4Nl> blocks(2);
  const float scale[2] = {0.5f, -0.125f};
  for (int b = 0; b < 2; ++b) {
    auto& blk = blocks[static_cast<std::size_t>(b)];
    blk.d = f32_to_f16_bits(scale[b]);
    for (int i = 0; i < 16; ++i) blk.qs[i] = static_cast<std::uint8_t>(((i + b) & 0xF) | ((15 - i) << 4));
  }
  std::vector<float> out(64);
  cpu::dequantize_row(GgmlType::IQ4_NL, blocks.data(), out.data(), 64);
  for (int b = 0; b < 2; ++b) {
    for (int i = 0; i < 16; ++i) {
      EXPECT_EQ(out[static_cast<std::size_t>(b * 32 + i)], scale[b] * kValues[(i + b) & 0xF]) << b << " " << i;
      EXPECT_EQ(out[static_cast<std::size_t>(b * 32 + 16 + i)], scale[b] * kValues[15 - i]) << b << " " << i;
    }
  }
  EXPECT_TRUE(cpu::can_dequantize(GgmlType::IQ4_NL));
}

TEST(Quant, Nvfp4Row) {
  constexpr float kFp4x2[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
  cpu::BlockNvfp4 blk{};
  const std::uint8_t scales[4] = {0x38, 0x40, 0x30, 0x01};
  std::memcpy(blk.d, scales, 4);
  for (int j = 0; j < 32; ++j) blk.qs[j] = static_cast<std::uint8_t>((j * 5 + 3) & 0xFF);
  float out[64];
  cpu::dequantize_row(GgmlType::NVFP4, &blk, out, 64);
  for (int s = 0; s < 4; ++s) {
    const float d = cpu::ue4m3_to_fp32_half(scales[s]);
    for (int j = 0; j < 8; ++j) {
      const std::uint8_t byte = blk.qs[s * 8 + j];
      EXPECT_EQ(out[s * 16 + j], kFp4x2[byte & 0xF] * d);
      EXPECT_EQ(out[s * 16 + j + 8], kFp4x2[byte >> 4] * d);
    }
  }
}

TEST(Quant, Q5_KRowMatchesFormula) {
  std::mt19937 rng(7);
  cpu::BlockQ5_K blk{};
  blk.d = f32_to_f16_bits(0.03125f);
  blk.dmin = f32_to_f16_bits(0.0625f);
  for (auto& s : blk.scales) s = static_cast<std::uint8_t>(rng());
  for (auto& q : blk.qh) q = static_cast<std::uint8_t>(rng());
  for (auto& q : blk.qs) q = static_cast<std::uint8_t>(rng());
  float out[256];
  cpu::dequantize_row(GgmlType::Q5_K, &blk, out, 256);
  // Independent formulation: element e of sub-block j (32 values).
  for (int e = 0; e < 256; ++e) {
    const int j = e / 32;    // sub-block 0..7
    const int pair = j / 2;  // 64-value group
    const int l = e % 32;
    const bool high = (j % 2) == 1;
    int sc, m;
    if (j < 4) {
      sc = blk.scales[j] & 63;
      m = blk.scales[j + 4] & 63;
    } else {
      sc = (blk.scales[j + 4] & 0xF) | ((blk.scales[j - 4] >> 6) << 4);
      m = (blk.scales[j + 4] >> 4) | ((blk.scales[j] >> 6) << 4);
    }
    const int q4 = high ? (blk.qs[pair * 32 + l] >> 4) : (blk.qs[pair * 32 + l] & 0xF);
    const int q5 = q4 + (((blk.qh[l] >> j) & 1) ? 16 : 0);
    const float expect = 0.03125f * static_cast<float>(sc) * static_cast<float>(q5) -
                         0.0625f * static_cast<float>(m);
    EXPECT_FLOAT_EQ(out[e], expect) << e;
  }
}

TEST(Quant, RejectsBadLengthAndType) {
  float out[32];
  cpu::BlockQ8_0 blk{};
  EXPECT_THROW(cpu::dequantize_row(GgmlType::Q8_0, &blk, out, 31), std::invalid_argument);
  EXPECT_THROW(cpu::dequantize_row(GgmlType::Q4_0, &blk, out, 32), std::invalid_argument);
}

TEST(Ops, MatmulMatchesNaiveForF32AndQ8_0) {
  std::mt19937 rng(11);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  constexpr int kIn = 96, kOut = 13, kTok = 5;
  std::vector<float> w(kIn * kOut), x(kTok * kIn);
  for (auto& v : w) v = dist(rng);
  for (auto& v : x) v = dist(rng);

  // Q8_0 copy of w, and its dequantized values as the reference.
  std::vector<cpu::BlockQ8_0> wq(kOut * kIn / 32);
  std::vector<float> wq_f(kIn * kOut);
  for (std::size_t b = 0; b < wq.size(); ++b) {
    wq[b].d = f32_to_f16_bits(0.0078125f);
    for (int i = 0; i < 32; ++i) wq[b].qs[i] = static_cast<std::int8_t>(rng() % 255 - 127);
  }
  for (int r = 0; r < kOut; ++r) {
    cpu::dequantize_row(GgmlType::Q8_0, &wq[static_cast<std::size_t>(r * kIn / 32)],
                        &wq_f[static_cast<std::size_t>(r * kIn)], kIn);
  }

  cpu::ThreadPool pool(3);
  for (int variant = 0; variant < 2; ++variant) {
    cpu::Weight W;
    W.n_in = kIn;
    W.n_out = kOut;
    const std::vector<float>& ref = variant == 0 ? w : wq_f;
    if (variant == 0) {
      W.type = GgmlType::F32;
      W.row_stride = kIn * sizeof(float);
      W.data = reinterpret_cast<const std::byte*>(w.data());
    } else {
      W.type = GgmlType::Q8_0;
      W.row_stride = kIn / 32 * sizeof(cpu::BlockQ8_0);
      W.data = reinterpret_cast<const std::byte*>(wq.data());
    }
    std::vector<float> y(kTok * kOut);
    cpu::matmul(pool, W, x.data(), kTok, kIn, y.data(), kOut);
    for (int t = 0; t < kTok; ++t) {
      for (int r = 0; r < kOut; ++r) {
        double s = 0;
        for (int k = 0; k < kIn; ++k) {
          s += static_cast<double>(ref[static_cast<std::size_t>(r * kIn + k)]) *
               x[static_cast<std::size_t>(t * kIn + k)];
        }
        EXPECT_NEAR(y[static_cast<std::size_t>(t * kOut + r)], s, 1e-4)
            << variant << " " << t << " " << r;
      }
    }
  }
}

// The tiled multi-token path (groups of rows and of four tokens, k in
// chunks, a group of three padded) must give exactly what one token at a
// time gives, for every shape: rows not a multiple of 4 or 16, n_in with a
// masked tail or across several k chunks, token counts around the groups,
// rows past one group (and wide rows, which take smaller groups); and the
// pooled matmul, whose split over rows and tokens must not matter.
TEST(Ops, MatmulTokenBlocksMatchOneTokenExactly) {
  std::mt19937 rng(5);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  cpu::ThreadPool pool(4);
  for (const int n_in : {40, 512, 1000, 2048, 3000, 8192}) {
    for (const int n_out : {3, 4, 17, 37, 70, 133}) {
      std::vector<float> w(static_cast<std::size_t>(n_out * n_in));
      for (auto& v : w) v = dist(rng);
      cpu::Weight W;
      W.type = GgmlType::F32;
      W.n_in = n_in;
      W.n_out = n_out;
      W.row_stride = static_cast<std::size_t>(n_in) * sizeof(float);
      W.data = reinterpret_cast<const std::byte*>(w.data());
      // Q4_K as well where n_in allows (dequantized rows in the scratch).
      std::vector<cpu::BlockQ4_K> q;
      if (n_in % 256 == 0) {
        q.resize(static_cast<std::size_t>(n_out * n_in / 256));
        for (auto& b : q) {
          auto* bytes = reinterpret_cast<std::uint8_t*>(&b);
          for (std::size_t i = 0; i < sizeof(b); ++i) bytes[i] = static_cast<std::uint8_t>(rng());
          b.d = f32_to_f16_bits(0.01f);
          b.dmin = f32_to_f16_bits(0.002f);
        }
      }
      for (int variant = 0; variant < (q.empty() ? 1 : 2); ++variant) {
        cpu::Weight V = W;
        if (variant == 1) {
          V.type = GgmlType::Q4_K;
          V.row_stride = static_cast<std::size_t>(n_in / 256) * sizeof(cpu::BlockQ4_K);
          V.data = reinterpret_cast<const std::byte*>(q.data());
        }
        for (const int n_tok : {2, 3, 4, 5, 7, 11, 16, 19, 35, 70}) {
          // Inputs with a stride that is a multiple of 4 KB (the aliasing case).
          const int stride = n_in <= 1024 ? 1024 : n_in;
          std::vector<float> x(static_cast<std::size_t>(n_tok * stride));
          for (auto& v : x) v = dist(rng);
          std::vector<float> y(static_cast<std::size_t>(n_tok * n_out)), y1(y.size());
          cpu::matmul_serial(V, x.data(), n_tok, stride, y.data(), n_out);
          for (int t = 0; t < n_tok; ++t)
            cpu::matmul_serial(V, x.data() + t * stride, 1, stride, y1.data() + t * n_out, n_out);
          ASSERT_EQ(0, std::memcmp(y.data(), y1.data(), y.size() * sizeof(float)))
              << "n_in " << n_in << " n_out " << n_out << " tokens " << n_tok << " variant " << variant;
          std::vector<float> yp(y.size());
          cpu::matmul(pool, V, x.data(), n_tok, stride, yp.data(), n_out);
          ASSERT_EQ(0, std::memcmp(y.data(), yp.data(), y.size() * sizeof(float)))
              << "pooled: n_in " << n_in << " n_out " << n_out << " tokens " << n_tok << " variant " << variant;
        }
      }
    }
  }
}

TEST(Ops, NormsAndSoftmax) {
  std::vector<float> x = {3.0f, 4.0f};
  cpu::l2_clip(x.data(), 2, 1.0f);
  EXPECT_FLOAT_EQ(x[0], 0.6f);
  EXPECT_FLOAT_EQ(x[1], 0.8f);
  std::vector<float> small = {0.3f, 0.4f};
  cpu::l2_clip(small.data(), 2, 1.0f);  // norm 0.5 < 1: unchanged
  EXPECT_FLOAT_EQ(small[0], 0.3f);

  std::vector<float> r = {1.0f, -1.0f, 1.0f, -1.0f};
  const float w[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  cpu::rms_norm(r.data(), w, r.data(), 4, 0.0f);
  EXPECT_FLOAT_EQ(r[1], -2.0f);
  EXPECT_FLOAT_EQ(r[3], -4.0f);

  std::vector<float> s = {0.0f, std::log(3.0f)};
  cpu::softmax(s.data(), 2);
  EXPECT_FLOAT_EQ(s[0], 0.25f);
  EXPECT_FLOAT_EQ(s[1], 0.75f);
}

TEST(ThreadPool, CoversRangeAndPropagatesErrors) {
  cpu::ThreadPool pool(4);
  std::vector<int> hits(1000, 0);
  for (int round = 0; round < 3; ++round) {
    pool.parallel_for(1000, 7, [&](std::int64_t b, std::int64_t e, int) {
      for (auto i = b; i < e; ++i) hits[static_cast<std::size_t>(i)]++;
    });
  }
  for (int h : hits) EXPECT_EQ(h, 3);
  EXPECT_THROW(pool.parallel_for(100, 1,
                                 [](std::int64_t b, std::int64_t, int) {
                                   if (b == 42) throw std::runtime_error("boom");
                                 }),
               std::runtime_error);
  // Still usable afterwards.
  std::atomic<int> n{0};
  pool.parallel_for(10, 1, [&](std::int64_t, std::int64_t, int) { n++; });
  EXPECT_EQ(n.load(), 10);
}
