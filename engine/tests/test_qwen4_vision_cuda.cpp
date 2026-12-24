// Qwen4 vision tower on CUDA (backend/cuda/vision_cuda.cu) against the CPU
// encoder (engine/vision, 16 threads) and llama.cpp b13415's CPU encoder
// (eval/oracle/llamacpp-b13415-qwen4-vision), on every CUDA device, with
// encode times (photo, 1920x1080 screenshot) printed per card.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "backend/cpu/quant.h"
#include "backend/cuda/device.h"
#include "backend/cuda/vision_cuda.h"
#include "model_paths.h"
#include "qwen_vision_fixtures.h"
#include "vision/vision.h"

namespace vis = doli::vision;
namespace t = doli::test;

namespace {

struct Cos {
  double min = 1, mean = 0;
  int n = 0, below = 0;  // tokens compared, tokens below 0.9999
};

double cosine(const float* a, const float* b, int n) {
  double ab = 0, aa = 0, bb = 0;
  for (int i = 0; i < n; ++i) {
    ab += static_cast<double>(a[i]) * b[i];
    aa += static_cast<double>(a[i]) * a[i];
    bb += static_cast<double>(b[i]) * b[i];
  }
  return ab / std::sqrt(aa * bb);
}

void add(Cos& c, double v) {
  c.min = std::min(c.min, v);
  c.mean += v;
  c.below += v < 0.9999;
  ++c.n;
}

Cos vs_encoded(const vis::Encoded& a, const vis::Encoded& b) {
  Cos c;
  for (std::int64_t r = 0; r < a.n_tokens(); ++r) add(c, cosine(a.row(r), b.row(r), a.n_out));
  c.mean /= std::max(1, c.n);
  return c;
}

// Against the oracle's FP16 rows: tokens 0, stride, 2 * stride, ...
Cos vs_oracle(const vis::Encoded& e, const t::QwenCase& qc) {
  const auto path = t::qwen_oracle_dir() / (qc.name + (qc.stride == 1 ? ".f16" : ".sample.f16"));
  const std::int64_t n_ref = (e.n_tokens() + qc.stride - 1) / qc.stride;
  std::vector<std::uint16_t> ref(static_cast<std::size_t>(n_ref * e.n_out));
  std::ifstream f(path, std::ios::binary);
  f.read(reinterpret_cast<char*>(ref.data()), static_cast<std::streamsize>(ref.size() * 2));
  EXPECT_EQ(static_cast<std::size_t>(f.gcount()), ref.size() * 2) << path;
  Cos c;
  std::vector<float> row(static_cast<std::size_t>(e.n_out));
  for (std::int64_t r = 0; r < n_ref; ++r) {
    for (int i = 0; i < e.n_out; ++i) row[static_cast<std::size_t>(i)] = doli::cpu::fp16_to_fp32(ref[static_cast<std::size_t>(r * e.n_out + i)]);
    add(c, cosine(e.row(r * qc.stride), row.data(), e.n_out));
  }
  c.mean /= std::max(1, c.n);
  return c;
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// CPU encodings of every case, computed once.
struct Reference {
  t::QwenCase c;
  vis::Image image;
  vis::Encoded cpu;
  double cpu_s = 0;
};

class Qwen4VisionCuda : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    if (!std::filesystem::exists(t::qwen4_mmproj_path())) return;
    try {
      devices_ = doli::cuda::enumerate_devices();
    } catch (const std::exception&) {
      devices_.clear();
    }
  }
  void SetUp() override {
    if (!std::filesystem::exists(t::qwen4_mmproj_path())) GTEST_SKIP() << "Qwen4 mmproj not found";
    if (devices_.empty()) GTEST_SKIP() << "no CUDA device";
  }
  static const std::vector<Reference>& refs() {
    if (refs_.empty()) {
      auto cpu = vis::Encoder::load(t::qwen4_mmproj_path());
      for (const auto& c : t::qwen_cases()) {
        Reference r;
        r.c = c;
        r.image = t::qwen_image(c);
        const auto t0 = std::chrono::steady_clock::now();
        r.cpu = cpu->encode(r.image);
        r.cpu_s = seconds_since(t0);
        refs_.push_back(std::move(r));
      }
    }
    return refs_;
  }
  static std::unique_ptr<vis::Encoder> gpu_encoder(int dev) {
    vis::Encoder::Options o;
    o.gpu_device = dev;
    return vis::Encoder::load(t::qwen4_mmproj_path(), o);
  }
  static inline std::vector<doli::cuda::DeviceInfo> devices_;
  static inline std::vector<Reference> refs_;
};

}  // namespace

// Per-token cosine on every card: against the CPU encoder, and against the
// oracle at least as close as the CPU encoder is. The photo's few tokens next
// to massive activations amplify any rounding difference (llama.cpp's flash
// attention on/off differ there by up to 0.9975, the CPU encoder sits at
// 0.90; see test_vision): there the GPU, CPU and oracle all differ at the
// percent level, everywhere else to 1e-4 or better.
TEST_F(Qwen4VisionCuda, MatchesCpuEncoderAndOracle) {
  const auto& rs = refs();
  ASSERT_EQ(rs.size(), 7u);
  for (const auto& d : devices_) {
    auto enc = gpu_encoder(d.index);
    ASSERT_EQ(enc->gpu_device(), d.index) << d.name;
    std::printf("device %d (%s): image, tokens | GPU vs CPU min / mean | GPU vs oracle min / mean (below 0.9999) | CPU vs oracle min / mean\n",
                d.index, d.name.c_str());
    for (const auto& r : rs) {
      const auto e = enc->encode(r.image);
      ASSERT_TRUE(enc->last_on_gpu()) << r.c.name;
      ASSERT_EQ(e.grid_w, r.cpu.grid_w);
      ASSERT_EQ(e.grid_h, r.cpu.grid_h);
      const Cos gc = vs_encoded(e, r.cpu);
      const Cos go = vs_oracle(e, r.c);
      const Cos co = vs_oracle(r.cpu, r.c);
      std::printf("  %-18s %5lld | %.6f / %.7f | %.6f / %.7f (%d of %d) | %.6f / %.7f\n", r.c.name.c_str(),
                  static_cast<long long>(e.n_tokens()), gc.min, gc.mean, go.min, go.mean, go.below, go.n, co.min,
                  co.mean);
      EXPECT_GE(gc.mean, 0.9995) << r.c.name;
      EXPECT_LE(gc.below, gc.n / 20) << r.c.name;
      EXPECT_GE(gc.min, r.c.name == "photo" ? 0.9 : 0.998) << r.c.name;
      EXPECT_GE(go.mean, co.mean - 5e-6) << r.c.name;  // as close to the oracle as the CPU
      // The oracle bar of test_vision (expect_qwen_agreement).
      EXPECT_GE(go.mean, 0.9995) << r.c.name;
      EXPECT_LE(go.below, go.n / 20) << r.c.name;
      EXPECT_GE(go.min, 0.85) << r.c.name;
    }
  }
}

// Small and odd grids (partial tiles everywhere), repeatability.
TEST_F(Qwen4VisionCuda, SmallImagesAndDeterminism) {
  auto cpu = vis::Encoder::load(t::qwen4_mmproj_path());
  auto enc = gpu_encoder(devices_.front().index);
  for (const auto& im : {vis::Image{1, 1, {200, 10, 30}}, t::screen(215, 403), t::screen(100, 30)}) {
    const auto g1 = enc->encode(im);
    ASSERT_TRUE(enc->last_on_gpu());
    const auto g2 = enc->encode(im);
    EXPECT_EQ(g1.embd, g2.embd);
    const auto c = cpu->encode(im);
    ASSERT_EQ(g1.n_tokens(), c.n_tokens());
    const Cos gc = vs_encoded(g1, c);
    EXPECT_GE(gc.min, 0.9999) << im.width << "x" << im.height;
  }
}

// A device that does not exist: the encoder loads and runs on the CPU.
TEST_F(Qwen4VisionCuda, FallsBackToCpu) {
  auto enc = gpu_encoder(97);
  EXPECT_EQ(enc->gpu_device(), -1);
  const auto e = enc->encode(vis::Image{1, 1, {200, 10, 30}});
  EXPECT_FALSE(enc->last_on_gpu());
  EXPECT_EQ(e.n_tokens(), 9);
}

// Encode wall time per card (not a check): photo and the 1920x1080
// screenshot, best of 3 after a warm-up, next to the CPU encoder's time
// (16 threads, one run) and the device memory one encode needs.
TEST_F(Qwen4VisionCuda, EncodeTiming) {
  const auto& rs = refs();
  for (const auto& d : devices_) {
    auto enc = gpu_encoder(d.index);
    ASSERT_EQ(enc->gpu_device(), d.index);
    enc->encode(rs.front().image);  // warm-up
    for (const auto& r : rs) {
      if (r.c.name != "photo" && r.c.name != "screen_1920x1080" && r.c.name != "screen_2880x1620") continue;
      double best = 1e30;
      for (int rep = 0; rep < 3; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        enc->encode(r.image);
        best = std::min(best, seconds_since(t0));
      }
      std::printf("device %d (%s) %-18s %5lld tokens: GPU %.1f ms, CPU (16 threads) %.0f ms, device memory %.1f MiB\n",
                  d.index, d.name.c_str(), r.c.name.c_str(), static_cast<long long>(r.cpu.n_tokens()), best * 1e3,
                  r.cpu_s * 1e3, static_cast<double>(enc->gpu_workspace_bytes(r.image.width, r.image.height)) / (1 << 20));
    }
    // The largest image the default cap allows: 46 x 46 merged tokens.
    std::printf("device %d: device memory for 2116 tokens %.1f MiB\n", d.index,
                static_cast<double>(enc->gpu_workspace_bytes(1472, 1472)) / (1 << 20));
  }
}
