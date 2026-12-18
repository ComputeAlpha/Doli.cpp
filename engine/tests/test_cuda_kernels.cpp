// Every CUDA kernel against the CPU reference, on every device (spec 5.9).
// Weights and activations are random; shapes are Inkling's where it matters.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#include <gtest/gtest.h>
#include <immintrin.h>

#include "backend/cpu/ops.h"
#include "backend/cpu/quant.h"
#include "backend/cuda/buffer.h"
#include "backend/cuda/cuda_check.h"
#include "backend/cuda/device.h"
#include "backend/cuda/kernels.h"

namespace cu = doli::cuda;
namespace cpu = doli::cpu;
using doli::gguf::GgmlType;
using i64 = std::int64_t;

namespace {

std::vector<cu::DeviceInfo> devices() {
  cu::pin_device_order();
  return cu::enumerate_devices();
}

std::uint16_t to_fp16(float f) { return _cvtss_sh(f, 0); }

template <class T>
cu::DeviceBuffer upload(int dev, const std::vector<T>& v) {
  cu::DeviceBuffer b(dev, std::max<std::size_t>(1, v.size() * sizeof(T)));
  DOLI_CUDA_CHECK(cudaMemcpy(b.data(), v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  return b;
}

template <class T>
std::vector<T> download(const cu::DeviceBuffer& b, std::size_t n) {
  std::vector<T> v(n);
  DOLI_CUDA_CHECK(cudaDeviceSynchronize());
  DOLI_CUDA_CHECK(cudaMemcpy(v.data(), b.data(), n * sizeof(T), cudaMemcpyDeviceToHost));
  return v;
}

std::vector<float> randn(std::mt19937& rng, std::size_t n, float scale = 1.0f) {
  std::normal_distribution<float> d(0.0f, scale);
  std::vector<float> v(n);
  for (auto& x : v) x = d(rng);
  return v;
}

// Random rows of a quantized type with realistic scales.
std::vector<std::uint8_t> random_weights(std::mt19937& rng, GgmlType t, i64 n_in, i64 rows) {
  const std::size_t rb = cpu::row_bytes(t, n_in);
  std::vector<std::uint8_t> out(rb * static_cast<std::size_t>(rows));
  std::uniform_int_distribution<int> byte(0, 255);
  std::uniform_real_distribution<float> scale(0.002f, 0.02f);
  for (auto& b : out) b = static_cast<std::uint8_t>(byte(rng));
  const i64 n = n_in * rows;
  switch (t) {
    case GgmlType::F32: {
      auto v = randn(rng, static_cast<std::size_t>(n), 0.05f);
      std::memcpy(out.data(), v.data(), out.size());
      break;
    }
    case GgmlType::F16:
    case GgmlType::BF16: {
      auto v = randn(rng, static_cast<std::size_t>(n), 0.05f);
      auto* p = reinterpret_cast<std::uint16_t*>(out.data());
      for (i64 i = 0; i < n; ++i) {
        if (t == GgmlType::F16) {
          p[i] = to_fp16(v[static_cast<std::size_t>(i)]);
        } else {
          std::uint32_t bits;
          std::memcpy(&bits, &v[static_cast<std::size_t>(i)], 4);
          p[i] = static_cast<std::uint16_t>(bits >> 16);
        }
      }
      break;
    }
    case GgmlType::Q8_0: {
      auto* b = reinterpret_cast<cpu::BlockQ8_0*>(out.data());
      for (i64 i = 0; i < n / 32; ++i) b[i].d = to_fp16(scale(rng) * 0.1f);
      break;
    }
    case GgmlType::Q4_K: {
      auto* b = reinterpret_cast<cpu::BlockQ4_K*>(out.data());
      for (i64 i = 0; i < n / 256; ++i) {
        b[i].d = to_fp16(scale(rng) * 0.05f);
        b[i].dmin = to_fp16(scale(rng) * 0.05f);
      }
      break;
    }
    case GgmlType::Q5_K: {
      auto* b = reinterpret_cast<cpu::BlockQ5_K*>(out.data());
      for (i64 i = 0; i < n / 256; ++i) {
        b[i].d = to_fp16(scale(rng) * 0.05f);
        b[i].dmin = to_fp16(scale(rng) * 0.05f);
      }
      break;
    }
    case GgmlType::NVFP4: {
      auto* b = reinterpret_cast<cpu::BlockNvfp4*>(out.data());
      std::uniform_int_distribution<int> sc(0x10, 0x30);
      for (i64 i = 0; i < n / 64; ++i) {
        for (auto& d : b[i].d) d = static_cast<std::uint8_t>(sc(rng));
      }
      break;
    }
    default:
      ADD_FAILURE() << "unhandled type";
  }
  return out;
}

const GgmlType kTypes[] = {GgmlType::F32,  GgmlType::F16,  GgmlType::BF16, GgmlType::Q8_0,
                           GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::NVFP4};

cpu::Weight cpu_weight(GgmlType t, i64 n_in, i64 n_out, const std::vector<std::uint8_t>& data) {
  cpu::Weight w;
  w.type = t;
  w.n_in = n_in;
  w.n_out = n_out;
  w.row_stride = cpu::row_bytes(t, n_in);
  w.data = reinterpret_cast<const std::byte*>(data.data());
  return w;
}

cu::Weight gpu_weight(GgmlType t, i64 n_in, i64 n_out, const cu::DeviceBuffer& data) {
  cu::Weight w;
  w.type = t;
  w.n_in = n_in;
  w.n_out = n_out;
  w.row_stride = cpu::row_bytes(t, n_in);
  w.data = data.data();
  w.expert_stride = w.row_stride * static_cast<std::size_t>(n_out);
  return w;
}

// |a - b| <= tol * (scale of the dot product).
void expect_close(const std::vector<float>& got, const std::vector<float>& ref, double rel,
                  const std::string& what) {
  ASSERT_EQ(got.size(), ref.size()) << what;
  double ref_scale = 0;
  for (float v : ref) ref_scale = std::max(ref_scale, static_cast<double>(std::fabs(v)));
  int bad = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double err = std::fabs(static_cast<double>(got[i]) - ref[i]);
    if (!(err <= rel * (ref_scale + 1e-30)) && ++bad <= 5) {
      ADD_FAILURE() << what << " [" << i << "]: " << got[i] << " vs " << ref[i];
    }
  }
}

}  // namespace

// Decoding is exact: a one-hot input picks single weights out of the product.
TEST(CudaKernels, WeightDecodeIsExact) {
  for (const auto& d : devices()) {
    cu::DeviceGuard g(d.index);
    std::mt19937 rng(1);
    for (GgmlType t : kTypes) {
      const i64 n_in = 512, n_out = 6;
      const auto w = random_weights(rng, t, n_in, n_out);
      const auto dw = upload(d.index, w);
      for (i64 k : {i64{0}, i64{7}, i64{100}, i64{255}, i64{256}, i64{511}}) {
        std::vector<float> x(static_cast<std::size_t>(n_in), 0.0f);
        x[static_cast<std::size_t>(k)] = 1.0f;
        const auto dx = upload(d.index, x);
        cu::DeviceBuffer dy(d.index, static_cast<std::size_t>(n_out) * 4);
        cu::mat_mul(gpu_weight(t, n_in, n_out, dw), dx.as<float>(), 1, n_in, dy.as<float>(), n_out,
                    nullptr);
        const auto y = download<float>(dy, static_cast<std::size_t>(n_out));
        std::vector<float> row(static_cast<std::size_t>(n_in));
        for (i64 r = 0; r < n_out; ++r) {
          cpu::dequantize_row(t, w.data() + static_cast<std::size_t>(r) * cpu::row_bytes(t, n_in),
                              row.data(), n_in);
          EXPECT_EQ(y[static_cast<std::size_t>(r)], row[static_cast<std::size_t>(k)])
              << d.name << " " << doli::gguf::type_traits(t).name << " row " << r << " k " << k;
        }
      }
    }
  }
}

TEST(CudaKernels, MatMulMatchesCpu) {
  for (const auto& d : devices()) {
    cu::DeviceGuard g(d.index);
    std::mt19937 rng(2);
    // n_out not a multiple of the tile; 24: the narrow-output kernel (float weights).
    for (GgmlType t : kTypes)
    for (const i64 n_out : {i64{200}, i64{24}}) {
      const i64 n_in = 768;
      const auto w = random_weights(rng, t, n_in, n_out);
      const auto dw = upload(d.index, w);
      for (i64 n_tok : {i64{1}, i64{3}, i64{8}, i64{9}, i64{70}}) {
        const i64 xs = n_in + 4, ys = n_out + 3;
        const auto x = randn(rng, static_cast<std::size_t>(n_tok * xs));
        std::vector<float> ref(static_cast<std::size_t>(n_tok * ys), 0.0f);
        cpu::matmul_serial(cpu_weight(t, n_in, n_out, w), x.data(), n_tok, xs, ref.data(), ys);
        const auto dx = upload(d.index, x);
        cu::DeviceBuffer dy(d.index, ref.size() * 4);
        DOLI_CUDA_CHECK(cudaMemset(dy.data(), 0, ref.size() * 4));
        cu::mat_mul(gpu_weight(t, n_in, n_out, dw), dx.as<float>(), n_tok, xs, dy.as<float>(), ys,
                    nullptr);
        // Quantized weights with more than 8 tokens run on the tensor cores
        // (FP16 operands, FP32 accumulate).
        const bool tc = n_tok > 8 && (t == GgmlType::Q8_0 || t == GgmlType::Q4_K ||
                                      t == GgmlType::Q5_K || t == GgmlType::NVFP4);
        expect_close(download<float>(dy, ref.size()), ref, tc ? 1e-3 : 1e-5,
                     d.name + " " + std::string(doli::gguf::type_traits(t).name) + " n_tok " +
                         std::to_string(n_tok) + " n_out " + std::to_string(n_out));
      }
    }
  }
}

// Routing, grouping, both expert mat-mul paths, SITU and the combine step,
// against a direct CPU evaluation of the same MoE block.
TEST(CudaKernels, MoeBlockMatchesCpu) {
  for (const auto& d : devices()) {
    cu::DeviceGuard g(d.index);
    std::mt19937 rng(3);
    const int NE = 16, KU = 4;
    const i64 E = 256, FF = 128;
    const auto gu_w = random_weights(rng, GgmlType::NVFP4, E, 2 * FF * NE);
    const auto dn_w = random_weights(rng, GgmlType::Q8_0, FF, E * NE);
    auto bias = randn(rng, NE, 0.1f);
    auto gu_scale = randn(rng, NE, 0.3f);
    auto dn_scale = randn(rng, NE, 0.3f);
    for (auto& s : gu_scale) s = 1.0f + std::fabs(s);
    for (auto& s : dn_scale) s = 1.0f + std::fabs(s);
    const auto d_gu = upload(d.index, gu_w), d_dn = upload(d.index, dn_w);
    const auto d_bias = upload(d.index, bias), d_gus = upload(d.index, gu_scale),
               d_dns = upload(d.index, dn_scale);
    // 4-8 rows: per-pair mat-vec; 16-160 rows: grouped mat-vec; 320: tiled.
    for (i64 T : {i64{1}, i64{2}, i64{4}, i64{40}, i64{80}}) {
      const auto logits = randn(rng, static_cast<std::size_t>(T * NE));
      const auto h = randn(rng, static_cast<std::size_t>(T * E));
      const auto d_logits = upload(d.index, logits), d_h = upload(d.index, h);
      const std::size_t P = static_cast<std::size_t>(T * KU);
      const std::size_t MT = static_cast<std::size_t>(cu::moe_max_tiles(static_cast<int>(P), NE));
      cu::DeviceBuffer sel(d.index, P * 4), wsel(d.index, P * 4), se(d.index, P * 4),
          xr(d.index, P * 4), pos(d.index, P * 4), offs(d.index, NE * 4), cnt(d.index, NE * 4),
          te(d.index, MT * 4), tr(d.index, MT * 4), nt(d.index, 4), gu(d.index, P * 2 * FF * 4),
          act(d.index, P * FF * 4), ys(d.index, P * E * 4),
          out(d.index, static_cast<std::size_t>(T * E) * 4);
      cu::router_topk(d_logits.as<float>(), d_bias.as<float>(), T, NE, KU, 8.0f, sel.as<int>(),
                      wsel.as<float>(), nullptr);
      cu::MoeSortOut so{se.as<int>(),  xr.as<int>(), pos.as<int>(), offs.as<int>(),
                        cnt.as<int>(), te.as<int>(), tr.as<int>(),  nt.as<int>()};
      cu::moe_sort(sel.as<int>(), T, KU, NE, so, nullptr);
      cu::MoeRows rows = cu::moe_rows(so, T, KU, NE);
      cu::Weight wgu = gpu_weight(GgmlType::NVFP4, E, 2 * FF, d_gu);
      cu::Weight wdn = gpu_weight(GgmlType::Q8_0, FF, E, d_dn);
      cu::mat_mul_experts(wgu, d_h.as<float>(), E, rows, gu.as<float>(), 2 * FF, nullptr);
      cu::situ(gu.as<float>(), static_cast<i64>(P), FF, se.as<int>(), d_gus.as<float>(), 4.0f,
               25.0f, act.as<float>(), nullptr);
      rows.x_rows = nullptr;
      cu::mat_mul_experts(wdn, act.as<float>(), FF, rows, ys.as<float>(), E, nullptr);
      cu::moe_combine(ys.as<float>(), pos.as<int>(), sel.as<int>(), wsel.as<float>(),
                      d_dns.as<float>(), T, KU, E, out.as<float>(), nullptr);
      const auto got = download<float>(out, static_cast<std::size_t>(T * E));
      const auto got_sel = download<int>(sel, P);

      // CPU reference (cpu_session.cpp, MoE section).
      std::vector<float> ref(static_cast<std::size_t>(T * E), 0.0f);
      for (i64 t = 0; t < T; ++t) {
        std::vector<float> prob(NE), key(NE);
        for (int e = 0; e < NE; ++e) {
          prob[e] = cpu::sigmoid(logits[static_cast<std::size_t>(t * NE + e)]);
          key[e] = prob[e] + bias[e];
        }
        std::vector<int> order(NE);
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + KU, order.end(), [&](int a, int b) {
          return key[a] > key[b] || (key[a] == key[b] && a < b);
        });
        float sum = 0;
        for (int k = 0; k < KU; ++k) sum += prob[order[k]];
        for (int k = 0; k < KU; ++k) {
          const int e = order[k];
          EXPECT_EQ(got_sel[static_cast<std::size_t>(t * KU + k)], e) << d.name;
          const float wk = prob[e] / (sum + 1e-20f) * 8.0f;
          std::vector<float> gv(static_cast<std::size_t>(2 * FF)), a(static_cast<std::size_t>(FF)),
              y(static_cast<std::size_t>(E));
          cpu::Weight cg = cpu_weight(GgmlType::NVFP4, E, 2 * FF, gu_w);
          cg.data += static_cast<std::size_t>(e) * cg.row_stride * static_cast<std::size_t>(2 * FF);
          cpu::matmul_serial(cg, h.data() + t * E, 1, E, gv.data(), 2 * FF);
          for (i64 f = 0; f < FF; ++f) {
            const float gg = gv[static_cast<std::size_t>(f)] * gu_scale[e];
            float u = gv[static_cast<std::size_t>(FF + f)] * gu_scale[e];
            u = 25.0f * std::tanh(u / 25.0f);
            a[static_cast<std::size_t>(f)] = 4.0f * std::tanh(gg / 4.0f) * cpu::sigmoid(gg) * u;
          }
          cpu::Weight cd = cpu_weight(GgmlType::Q8_0, FF, E, dn_w);
          cd.data += static_cast<std::size_t>(e) * cd.row_stride * static_cast<std::size_t>(E);
          cpu::matmul_serial(cd, a.data(), 1, FF, y.data(), E);
          for (i64 i = 0; i < E; ++i)
            ref[static_cast<std::size_t>(t * E + i)] +=
                y[static_cast<std::size_t>(i)] * wk * dn_scale[e];
        }
      }
      // 320 rows: tensor-core GEMM (FP16 operands).
      expect_close(got, ref, P > 256 ? 2e-3 : 2e-5, d.name + " MoE T " + std::to_string(T));
    }
  }
}

TEST(CudaKernels, NormsMixAndControlMatchCpu) {
  for (const auto& d : devices()) {
    cu::DeviceGuard g(d.index);
    std::mt19937 rng(4);
    const i64 T = 5, E = 2304;
    // rms_norm with weight, strided output.
    const auto x = randn(rng, static_cast<std::size_t>(T * E), 2.0f);
    const auto w = randn(rng, static_cast<std::size_t>(E));
    std::vector<float> ref(static_cast<std::size_t>(T * 2 * E), 0.0f);
    for (i64 t = 0; t < T; ++t)
      cpu::rms_norm(x.data() + t * E, w.data(), ref.data() + t * 2 * E, E, 1e-6f);
    const auto dx = upload(d.index, x), dw = upload(d.index, w);
    cu::DeviceBuffer dy(d.index, ref.size() * 4);
    DOLI_CUDA_CHECK(cudaMemset(dy.data(), 0, ref.size() * 4));
    cu::rms_norm(dx.as<float>(), E, dw.as<float>(), dy.as<float>(), 2 * E, T, E, 1e-6f, nullptr);
    expect_close(download<float>(dy, ref.size()), ref, 2e-6, d.name + " rms_norm");

    // Depth mix over 4 states with 3 queries.
    const int S = 4, nq = 3;
    std::vector<std::vector<float>> states;
    std::vector<cu::DeviceBuffer> dstates;
    cu::MixStates ms;
    for (int s = 0; s < S; ++s) {
      states.push_back(randn(rng, static_cast<std::size_t>(T * E)));
      dstates.push_back(upload(d.index, states.back()));
      ms.p[ms.n++] = dstates.back().as<float>();
    }
    const auto q = randn(rng, static_cast<std::size_t>(nq * E), 0.3f);
    const auto dq = upload(d.index, q);
    cu::DeviceBuffer dmix(d.index, static_cast<std::size_t>(T * nq * E) * 4);
    cu::depth_mix(ms, T, E, dq.as<float>(), nq, dmix.as<float>(), nullptr);
    std::vector<float> mref(static_cast<std::size_t>(T * nq * E));
    for (i64 t = 0; t < T; ++t) {
      for (int qi = 0; qi < nq; ++qi) {
        std::vector<float> p(S);
        for (int s = 0; s < S; ++s)
          p[s] = cpu::dot(states[s].data() + t * E, q.data() + qi * E, E) / std::sqrt(float(E));
        cpu::softmax(p.data(), S);
        for (i64 i = 0; i < E; ++i) {
          float a = 0;
          for (int s = 0; s < S; ++s) a += p[s] * states[s][static_cast<std::size_t>(t * E + i)];
          mref[static_cast<std::size_t>((t * nq + qi) * E + i)] = a;
        }
      }
    }
    expect_close(download<float>(dmix, mref.size()), mref, 1e-5, d.name + " depth_mix");

    // Controller update.
    auto cur = randn(rng, static_cast<std::size_t>(T * E));
    const auto msg = randn(rng, static_cast<std::size_t>(T * 4 * E));
    const auto gain = randn(rng, static_cast<std::size_t>(T * E));
    const auto forget = randn(rng, static_cast<std::size_t>(T * E));
    auto dcur = upload(d.index, cur);
    const auto dmsg = upload(d.index, msg), dg = upload(d.index, gain),
               df = upload(d.index, forget);
    cu::control_update(dcur.as<float>(), E, dmsg.as<float>() + E, 4 * E, dg.as<float>(),
                       df.as<float>(), T, E, nullptr);
    for (i64 t = 0; t < T; ++t) {
      for (i64 i = 0; i < E; ++i) {
        float& xv = cur[static_cast<std::size_t>(t * E + i)];
        const float fv = std::tanh(forget[static_cast<std::size_t>(t * E + i)]);
        const float gv = std::tanh(gain[static_cast<std::size_t>(t * E + i)]);
        xv = (xv - fv * xv) + gv * msg[static_cast<std::size_t>(t * 4 * E + E + i)];
      }
    }
    expect_close(download<float>(dcur, cur.size()), cur, 1e-6, d.name + " control_update");

    // Fused controller (decode path) against the unfused kernels.
    const i64 R = 64;
    const auto wdn = randn(rng, static_cast<std::size_t>(R * 2 * E), 0.02f);
    const auto wgn = randn(rng, static_cast<std::size_t>(E * R), 0.1f);
    const auto wfg = randn(rng, static_cast<std::size_t>(E * R), 0.1f);
    const auto ddn = upload(d.index, wdn), dgn = upload(d.index, wgn), dfg = upload(d.index, wfg);
    auto weight = [](const cu::DeviceBuffer& b, i64 n_in, i64 n_out) {
      cu::Weight cw;
      cw.type = doli::gguf::GgmlType::F32;
      cw.n_in = n_in;
      cw.n_out = n_out;
      cw.row_stride = static_cast<std::size_t>(n_in) * 4;
      cw.data = b.data();
      return cw;
    };
    const auto Wd = weight(ddn, 2 * E, R), Wg = weight(dgn, R, E), Wf = weight(dfg, R, E);
    const auto c0 = randn(rng, static_cast<std::size_t>(T * E));
    auto fused = upload(d.index, c0), plain = upload(d.index, c0);
    cu::DeviceBuffer gbuf(d.index, static_cast<std::size_t>(T * 2 * E) * 4),
        dctl(d.index, static_cast<std::size_t>(T * R) * 4),
        gn(d.index, static_cast<std::size_t>(T * E) * 4),
        fg(d.index, static_cast<std::size_t>(T * E) * 4);
    const float* m1 = dmsg.as<float>() + E;
    cu::rms_norm(plain.as<float>(), E, nullptr, gbuf.as<float>(), 2 * E, T, E, 1e-6f, nullptr);
    cu::rms_norm(m1, 4 * E, nullptr, gbuf.as<float>() + E, 2 * E, T, E, 1e-6f, nullptr);
    cu::mat_mul(Wd, gbuf.as<float>(), T, 2 * E, dctl.as<float>(), R, nullptr);
    cu::mat_mul(Wg, dctl.as<float>(), T, R, gn.as<float>(), E, nullptr);
    cu::mat_mul(Wf, dctl.as<float>(), T, R, fg.as<float>(), E, nullptr);
    cu::control_update(plain.as<float>(), E, m1, 4 * E, gn.as<float>(), fg.as<float>(), T, E,
                       nullptr);
    ASSERT_TRUE(cu::loop_control_fusable(Wd, Wg, Wf, T, E, fused.as<float>(), E, m1, 4 * E));
    EXPECT_FALSE(cu::loop_control_fusable(Wd, Wg, Wf, cu::kCtlMaxTokens + 1, E,
                                          fused.as<float>(), E, m1, 4 * E));
    cu::loop_control(fused.as<float>(), E, m1, 4 * E, Wd, Wg, Wf, T, E, 1e-6f, dctl.as<float>(),
                     nullptr);
    expect_close(download<float>(fused, c0.size()), download<float>(plain, c0.size()), 2e-5,
                 d.name + " loop_control");
  }
}

TEST(CudaKernels, ShortConvMatchesCpu) {
  for (const auto& d : devices()) {
    cu::DeviceGuard g(d.index);
    std::mt19937 rng(5);
    const int K = 4, H = K - 1, heads = 8;
    const i64 C = 1024;
    for (bool dyn : {false, true}) {
      auto state = randn(rng, static_cast<std::size_t>(C * H));
      const auto w = randn(rng, static_cast<std::size_t>(C * K), 0.5f);
      auto dstate = upload(d.index, state);
      const auto dw = upload(d.index, w);
      // Two chunks, so the state carries over.
      for (i64 T : {i64{7}, i64{1}, i64{9}, i64{150}}) {  // 9+: tiled kernel
        auto x = randn(rng, static_cast<std::size_t>(T * C));
        const auto taps = randn(rng, static_cast<std::size_t>(T * heads * K), 0.5f);
        auto dx = upload(d.index, x);
        const auto dt = upload(d.index, taps);
        cu::short_conv(dx.as<float>(), C, T, dw.as<float>(), K, dyn ? dt.as<float>() : nullptr,
                       heads, dstate.as<float>(), nullptr);
        // Reference: cpu_session.cpp convolve().
        std::vector<float> ext(static_cast<std::size_t>((H + T) * C));
        for (i64 ch = 0; ch < C; ++ch)
          for (int h = 0; h < H; ++h)
            ext[static_cast<std::size_t>(h * C + ch)] = state[static_cast<std::size_t>(ch * H + h)];
        std::copy(x.begin(), x.end(), ext.begin() + H * C);
        for (i64 ch = 0; ch < C; ++ch)
          for (int h = 0; h < H; ++h)
            state[static_cast<std::size_t>(ch * H + h)] =
                ext[static_cast<std::size_t>((T + h) * C + ch)];
        const float scale = 1.0f / std::sqrt(static_cast<float>((dyn ? 2 : 1) * K + 1));
        for (i64 t = 0; t < T; ++t) {
          for (i64 ch = 0; ch < C; ++ch) {
            float acc = 0;
            for (int k = 0; k < K; ++k)
              acc += ext[static_cast<std::size_t>((t + k) * C + ch)] *
                     w[static_cast<std::size_t>(ch * K + k)];
            if (dyn) {
              const float* tap = taps.data() + (t * heads + ch / (C / heads)) * K;
              for (int lag = 0; lag < K; ++lag)
                acc += ext[static_cast<std::size_t>((t + H - lag) * C + ch)] * tap[lag];
            }
            float& xv = x[static_cast<std::size_t>(t * C + ch)];
            xv = (xv + acc) * scale;
          }
        }
        expect_close(download<float>(dx, x.size()), x, 1e-6, d.name + " short_conv");
        expect_close(download<float>(dstate, state.size()), state, 0, d.name + " conv state");
      }
    }
  }
}

namespace {

// Reference attention over dequantized cache rows, as in cpu_session.cpp.
std::vector<float> ref_attention(const std::vector<float>& q, const std::vector<float>& r,
                                 const std::vector<float>& sinks, const std::vector<float>& kc,
                                 const std::vector<float>& vc, const std::vector<float>& rel_bias,
                                 i64 T, i64 p0, int H, int Hkv, int D, int n_rel, i64 cap, bool swa,
                                 i64 n_swa, i64 extent) {
  std::vector<float> out(static_cast<std::size_t>(T * H * D), 0.0f);
  const i64 n_kv = i64{Hkv} * D;
  for (i64 t = 0; t < T; ++t) {
    for (int h = 0; h < H; ++h) {
      const i64 pos = p0 + t, kvh = h / (H / Hkv);
      const float* rr = r.data() + (t * H + h) * n_rel;
      const float sink = sinks[static_cast<std::size_t>(t * H + h)];
      const i64 j0 = swa ? std::max<i64>(0, pos - n_swa + 1) : 0;
      std::vector<float> sc;
      float mx = 0;
      for (i64 j = j0; j <= pos; ++j) {
        const float* k = kc.data() + (j % cap) * n_kv + kvh * D;
        const i64 dist = pos - j;
        const float b =
            dist < extent ? cpu::dot(rel_bias.data() + dist * n_rel, rr, n_rel) - sink : -sink;
        const float s = cpu::dot(q.data() + (t * H + h) * D, k, D) / std::sqrt(float(D)) + b;
        sc.push_back(s);
        mx = std::max(mx, s);
      }
      double den = std::exp(0.0 - mx);
      for (auto& s : sc) {
        s = std::exp(s - mx);
        den += s;
      }
      float* o = out.data() + (t * H + h) * D;
      for (i64 j = j0; j <= pos; ++j) {
        const float wgt = static_cast<float>(sc[static_cast<std::size_t>(j - j0)] / den);
        const float* v = vc.data() + (j % cap) * n_kv + kvh * D;
        for (int dd = 0; dd < D; ++dd) o[dd] += wgt * v[dd];
      }
    }
  }
  return out;
}

}  // namespace

TEST(CudaKernels, KvStoreAndAttentionMatchCpu) {
  for (const auto& d : devices()) {
    cu::DeviceGuard g(d.index);
    std::mt19937 rng(6);
    const int H = 24, Hkv = 8, D = 128, n_rel = 16;
    const i64 n_kv = i64{Hkv} * D;
    struct Case {
      bool swa;
      cu::KvType kv;
      i64 p0, T;
      int host_blocks;  // leading 64-row blocks kept in pinned host memory (KV spill)
      bool dev_pos = false;  // position from device memory, splits for max_keys (graphs)
    };
    for (const Case c :
         {Case{true, cu::KvType::F16, 300, 6, 0}, Case{false, cu::KvType::F16, 300, 6, 0},
          Case{false, cu::KvType::Q8_0, 700, 1, 0}, Case{true, cu::KvType::F16, 0, 9, 0},
          Case{false, cu::KvType::F16, 5000, 1, 0}, Case{false, cu::KvType::Q8_0, 1000, 5, 9},
          Case{false, cu::KvType::F16, 500, 1, 3},
          // 16+ rows: the tiled tensor-core kernel (prefill chunks).
          Case{true, cu::KvType::F16, 100, 40, 0}, Case{true, cu::KvType::F16, 0, 50, 0},
          Case{false, cu::KvType::F16, 300, 70, 0}, Case{false, cu::KvType::Q8_0, 1000, 33, 9},
          Case{true, cu::KvType::Q8_0, 200, 16, 0}, Case{false, cu::KvType::F16, 2000, 64, 0, true},
          Case{true, cu::KvType::F16, 150, 48, 0, true},
          // 128+ rows: one key split, output written by the tiled kernel.
          Case{false, cu::KvType::F16, 400, 150, 0}, Case{true, cu::KvType::F16, 100, 200, 0, true},
          Case{false, cu::KvType::Q8_0, 300, 130, 2}, Case{true, cu::KvType::F16, 0, 129, 0}}) {
      const i64 n_swa = 64, extent = c.swa ? n_swa : 40;
      const i64 cap = c.swa ? n_swa + std::max<i64>(16, c.T) : c.p0 + c.T;
      const int block_rows = 64;
      const std::size_t rb = cu::kv_row_bytes(c.kv, n_kv);
      const std::size_t block_bytes = rb * block_rows;
      const int n_blocks = static_cast<int>((cap + block_rows - 1) / block_rows);
      const int n_host = std::min(c.host_blocks, n_blocks);
      // K and V: host blocks first, then device blocks.
      cu::PinnedBuffer kh(block_bytes * n_host + 1), vh(block_bytes * n_host + 1);
      cu::DeviceBuffer kd(d.index, block_bytes * (n_blocks - n_host) + 1),
          vd(d.index, block_bytes * (n_blocks - n_host) + 1);
      std::vector<void*> kt, vt;
      for (int b = 0; b < n_blocks; ++b) {
        const bool host = b < n_host;
        const std::size_t off = block_bytes * static_cast<std::size_t>(host ? b : b - n_host);
        kt.push_back(static_cast<char*>(host ? kh.data() : kd.data()) + off);
        vt.push_back(static_cast<char*>(host ? vh.data() : vd.data()) + off);
      }
      const auto dkt = upload(d.index, kt), dvt = upload(d.index, vt);
      cu::KvBlocks cache;
      cache.k = dkt.as<void*>();
      cache.v = dvt.as<void*>();
      cache.block_rows = block_rows;
      cache.cap = cap;
      cache.type = c.kv;
      // Fill positions 0 .. p0+T-1 in chunks of up to 16.
      std::vector<float> all_k;  // every stored K row, by position
      for (i64 p = 0; p < c.p0 + c.T; p += 16) {
        const i64 n = std::min<i64>(16, c.p0 + c.T - p);
        const auto k = randn(rng, static_cast<std::size_t>(n * n_kv), 0.2f);
        const auto v = randn(rng, static_cast<std::size_t>(n * n_kv));
        all_k.insert(all_k.end(), k.begin(), k.end());
        const auto dk = upload(d.index, k), dv = upload(d.index, v);
        cu::kv_store(dk.as<float>(), dv.as<float>(), n, n_kv, cache, p, nullptr);
        if (c.kv == cu::KvType::F16 && p == 0) {  // stored values are the FP16 roundings
          DOLI_CUDA_CHECK(cudaDeviceSynchronize());
          std::vector<std::uint16_t> raw(static_cast<std::size_t>(n * n_kv));
          DOLI_CUDA_CHECK(cudaMemcpy(raw.data(), kt[0], raw.size() * 2, cudaMemcpyDefault));
          for (std::size_t i = 0; i < raw.size(); ++i)
            ASSERT_EQ(cpu::fp16_to_fp32(raw[i]), _cvtsh_ss(to_fp16(k[i]))) << i;
        }
      }
      DOLI_CUDA_CHECK(cudaDeviceSynchronize());
      // Dequantize the caches on the CPU for the reference.
      auto deq = [&](const std::vector<void*>& table) {
        std::vector<float> out(static_cast<std::size_t>(cap * n_kv));
        std::vector<std::uint8_t> raw(rb);
        for (i64 row = 0; row < cap; ++row) {
          const char* src =
              static_cast<const char*>(table[static_cast<std::size_t>(row / block_rows)]) +
              static_cast<std::size_t>(row % block_rows) * rb;
          DOLI_CUDA_CHECK(cudaMemcpy(raw.data(), src, rb, cudaMemcpyDefault));
          float* o = out.data() + row * n_kv;
          if (c.kv == cu::KvType::F16) {
            cpu::dequantize_row(GgmlType::F16, raw.data(), o, n_kv);
          } else {  // Doli's 8-bit row: n int8 values, then n/32 FP16 scales
            const auto* qv = reinterpret_cast<const std::int8_t*>(raw.data());
            const auto* sc = reinterpret_cast<const std::uint16_t*>(raw.data() + n_kv);
            for (i64 i = 0; i < n_kv; ++i)
              o[i] = cpu::fp16_to_fp32(sc[i / 32]) * static_cast<float>(qv[i]);
          }
        }
        return out;
      };
      const auto kf = deq(kt), vf = deq(vt);
      if (!c.swa && c.kv == cu::KvType::Q8_0) {
        // Q8_0 rows: every value within half a quantization step of the input,
        // plus the FP16 rounding of the stored scale (up to 127 * 2^-11 steps).
        for (i64 row = 0; row < cap; ++row) {
          for (i64 b0 = 0; b0 < n_kv; b0 += 32) {
            float amax = 0;
            for (i64 i = b0; i < b0 + 32; ++i)
              amax = std::max(amax, std::fabs(all_k[static_cast<std::size_t>(row * n_kv + i)]));
            const float step = amax / 127.0f;
            for (i64 i = b0; i < b0 + 32; ++i) {
              const auto at = static_cast<std::size_t>(row * n_kv + i);
              ASSERT_LE(std::fabs(kf[at] - all_k[at]), (0.5f + 127.0f / 2048.0f) * step + 1e-6f)
                  << "row " << row << " value " << i;
            }
          }
        }
      }

      const auto q = randn(rng, static_cast<std::size_t>(c.T * H * D), 0.3f);
      const auto r = randn(rng, static_cast<std::size_t>(c.T * H * n_rel));
      const auto sinks = randn(rng, static_cast<std::size_t>(c.T * H));
      const auto rel = randn(rng, static_cast<std::size_t>(extent * n_rel), 0.3f);
      const auto dq = upload(d.index, q), dr = upload(d.index, r), ds = upload(d.index, sinks),
                 drel = upload(d.index, rel);
      const i64 max_keys = c.dev_pos ? c.p0 + c.T + 3000 : 0;
      const std::size_t pf =
          cu::attention_scratch_floats(c.T, H, D, c.dev_pos ? max_keys : c.p0 + c.T);
      const std::vector<i64> pos_host{c.p0};
      const auto dpos = upload(d.index, pos_host);
      cu::DeviceBuffer part(d.index, pf * 4),
          out(d.index, static_cast<std::size_t>(c.T * H * D) * 4);
      cu::AttnParams ap;
      ap.q = dq.as<float>();
      ap.r = dr.as<float>();
      ap.sinks = ds.as<float>();
      ap.kv = cache;
      ap.swa = c.swa;
      ap.n_swa = n_swa;
      ap.extent = extent;
      ap.rel_bias = drel.as<float>();
      ap.T = c.T;
      ap.p0 = c.p0;
      ap.H = H;
      ap.Hkv = Hkv;
      ap.D = D;
      ap.n_rel = n_rel;
      ap.out = out.as<float>();
      ap.partial = part.as<float>();
      ap.partial_floats = pf;
      if (c.dev_pos) {
        ap.p0_dev = dpos.as<i64>();
        ap.max_keys = max_keys;
      }
      cu::attention(ap, nullptr);
      const auto ref = ref_attention(q, r, sinks, kf, vf, rel, c.T, c.p0, H, Hkv, D, n_rel, cap,
                                     c.swa, n_swa, extent);
      // 16+ rows: FP16 Q and probabilities on the tensor cores.
      expect_close(download<float>(out, ref.size()), ref, c.T >= 16 ? 1e-3 : 2e-5,
                   d.name + (c.swa ? " swa" : " global") + " p0 " + std::to_string(c.p0) +
                       " host blocks " + std::to_string(n_host));
    }
  }
}

TEST(CudaKernels, AttnPrepMatchesCpu) {
  for (const auto& d : devices()) {
    cu::DeviceGuard g(d.index);
    std::mt19937 rng(7);
    const int H = 24, Hkv = 8, D = 128, n_rel = 16;
    const i64 T = 3, p0 = 9000;
    for (bool global : {false, true}) {
      auto q = randn(rng, static_cast<std::size_t>(T * H * D), 3.0f);
      auto k = randn(rng, static_cast<std::size_t>(T * Hkv * D), 3.0f);
      auto v = randn(rng, static_cast<std::size_t>(T * Hkv * D), 3.0f);
      auto r = randn(rng, static_cast<std::size_t>(T * H * n_rel), 3.0f);
      const auto qc = randn(rng, static_cast<std::size_t>(H * D));
      const auto rc = randn(rng, static_cast<std::size_t>(H * n_rel));
      auto dq = upload(d.index, q), dk = upload(d.index, k), dv = upload(d.index, v),
           dr = upload(d.index, r);
      const auto dqc = upload(d.index, qc), drc = upload(d.index, rc);
      cu::PrepParams p;
      p.q = dq.as<float>();
      p.k = dk.as<float>();
      p.v = dv.as<float>();
      p.r = dr.as<float>();
      p.q_clip = dqc.as<float>();
      p.rel_clip = drc.as<float>();
      p.T = T;
      p.p0 = p0;
      p.H = H;
      p.Hkv = Hkv;
      p.D = D;
      p.n_rel = n_rel;
      p.qk_clip = 22.627417f;
      p.rel_clip_t = 8.0f;
      p.rms_eps = 1e-6f;
      p.global = global;
      p.log_scale_alpha = 0.1f;
      p.log_scale_floor = 8192.0f;
      cu::attn_prep(p, nullptr);
      for (i64 t = 0; t < T; ++t) {
        const float pos1 = static_cast<float>(p0 + t) + 1.0f;
        const float tau = global ? 0.1f * std::log(std::max(1.0f, pos1 / 8192.0f)) + 1.0f : 1.0f;
        for (int h = 0; h < H; ++h) {
          float* qv = q.data() + (t * H + h) * D;
          for (int i = 0; i < D; ++i) qv[i] *= qc[static_cast<std::size_t>(h * D + i)];
          cpu::l2_clip(qv, D, 22.627417f);
          for (int i = 0; i < D; ++i) qv[i] *= tau;
          float* rv = r.data() + (t * H + h) * n_rel;
          for (int i = 0; i < n_rel; ++i) rv[i] *= rc[static_cast<std::size_t>(h * n_rel + i)];
          cpu::l2_clip(rv, n_rel, 8.0f);
          for (int i = 0; i < n_rel; ++i) rv[i] *= tau;
        }
        for (int h = 0; h < Hkv; ++h) {
          cpu::l2_clip(k.data() + (t * Hkv + h) * D, D, 22.627417f);
          float* vv = v.data() + (t * Hkv + h) * D;
          cpu::rms_norm(vv, nullptr, vv, D, 1e-6f);
        }
      }
      expect_close(download<float>(dq, q.size()), q, 2e-6, d.name + " prep q");
      expect_close(download<float>(dk, k.size()), k, 2e-6, d.name + " prep k");
      expect_close(download<float>(dv, v.size()), v, 2e-6, d.name + " prep v");
      expect_close(download<float>(dr, r.size()), r, 2e-6, d.name + " prep r");
    }
  }
}

TEST(CudaKernels, TopKLogprobsMatchCpu) {
  for (const auto& d : devices()) {
    cu::DeviceGuard g(d.index);
    std::mt19937 rng(8);
    const i64 n = 200058;
    auto x = randn(rng, static_cast<std::size_t>(n), 3.0f);
    x[777] = x[778] = 25.0f;  // a tie: the lower id comes first
    const auto dx = upload(d.index, x);
    const int k = 8;
    cu::DeviceBuffer ids(d.index, k * 4), lp(d.index, k * 4);
    cu::top_k_logprobs(dx.as<float>(), n, k, ids.as<int>(), lp.as<float>(), nullptr);
    const auto gi = download<int>(ids, k);
    const auto gl = download<float>(lp, k);
    std::vector<int> order(static_cast<std::size_t>(n));
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int a, int b) {
      return x[static_cast<std::size_t>(a)] > x[static_cast<std::size_t>(b)] ||
             (x[static_cast<std::size_t>(a)] == x[static_cast<std::size_t>(b)] && a < b);
    });
    double mx = -1e30, sum = 0;
    for (float v : x) mx = std::max(mx, static_cast<double>(v));
    for (float v : x) sum += std::exp(v - mx);
    const double lse = mx + std::log(sum);
    for (int i = 0; i < k; ++i) {
      EXPECT_EQ(gi[static_cast<std::size_t>(i)], order[static_cast<std::size_t>(i)])
          << d.name << " #" << i;
      EXPECT_NEAR(gl[static_cast<std::size_t>(i)],
                  x[static_cast<std::size_t>(order[static_cast<std::size_t>(i)])] - lse, 1e-4)
          << d.name;
    }
  }
}

// conv_rollback after a history-keeping chunk equals running only the kept
// tokens.
TEST(CudaKernels, ConvRollbackMatchesShorterChunk) {
  for (const auto& d : devices()) {
    cu::DeviceGuard g(d.index);
    std::mt19937 rng(11);
    const int K = 4, H = K - 1;
    const i64 C = 512, T = 6;
    const int hist_len = H + 8;
    const auto state0 = randn(rng, static_cast<std::size_t>(C * H));
    const auto w = randn(rng, static_cast<std::size_t>(C * K), 0.5f);
    const auto x = randn(rng, static_cast<std::size_t>(T * C));
    const auto dw = upload(d.index, w);
    for (int keep : {1, 2, 5, 6}) {
      auto ds = upload(d.index, state0);
      auto dx = upload(d.index, x);
      cu::DeviceBuffer hist(d.index, static_cast<std::size_t>(C * hist_len) * 4);
      cu::short_conv(dx.as<float>(), C, T, dw.as<float>(), K, nullptr, 0, ds.as<float>(), nullptr,
                     hist.as<float>(), hist_len);
      cu::conv_rollback(ds.as<float>(), hist.as<float>(), C, K, hist_len, keep, nullptr);
      auto rs = upload(d.index, state0);
      auto rx = upload(d.index, x);
      cu::short_conv(rx.as<float>(), C, keep, dw.as<float>(), K, nullptr, 0, rs.as<float>(),
                     nullptr);
      EXPECT_EQ(download<float>(ds, state0.size()), download<float>(rs, state0.size()))
          << d.name << " keep " << keep;
    }
  }
}

// Batched rows give each row's single-row result.
TEST(CudaKernels, TopKRowsMatchSingleRows) {
  for (const auto& d : devices()) {
    cu::DeviceGuard g(d.index);
    std::mt19937 rng(12);
    const i64 n = 5000, rows = 3;
    const int k = 4, stride = 32;
    const auto x = randn(rng, static_cast<std::size_t>(n * rows), 2.0f);
    const auto dx = upload(d.index, x);
    cu::DeviceBuffer ids(d.index, rows * stride * 4), lp(d.index, rows * stride * 4);
    cu::top_k_logprobs_rows(dx.as<float>(), rows, n, n, k, ids.as<int>(), lp.as<float>(), stride,
                            nullptr);
    const auto gi = download<int>(ids, static_cast<std::size_t>(rows * stride));
    for (i64 r = 0; r < rows; ++r) {
      cu::DeviceBuffer i1(d.index, k * 4), l1(d.index, k * 4);
      cu::top_k_logprobs(dx.as<float>() + r * n, n, k, i1.as<int>(), l1.as<float>(), nullptr);
      const auto si = download<int>(i1, k);
      for (int j = 0; j < k; ++j)
        EXPECT_EQ(gi[static_cast<std::size_t>(r * stride + j)], si[static_cast<std::size_t>(j)])
            << d.name << " row " << r;
    }
  }
}
