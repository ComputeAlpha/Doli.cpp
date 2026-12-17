// The hybrid-model CUDA kernels (backend/cuda/hybrid.h) against the Qwen4 CPU
// reference's arithmetic (graph/qwen4/cpu_session.cpp), on every device
// (spec qwen4 5.2, Q2). Inputs are random; shapes are Qwen4's where the
// kernels specialise (GDN head size 128, QSA head size 256), small elsewhere.
// Then the whole model on each card (reduced configuration, experts spilled
// to host memory) against the CPU reference, within the main 5.9 bands.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <immintrin.h>

#include "backend/cpu/ops.h"
#include "backend/cpu/quant.h"
#include "backend/cpu/thread_pool.h"
#include "backend/cuda/buffer.h"
#include "backend/cuda/cuda_check.h"
#include "backend/cuda/device.h"
#include "backend/cuda/hybrid.h"
#include "backend/cuda/kernels.h"
#include "common/json.h"
#include "gguf/gguf.h"
#include "graph/qwen4/cpu_session.h"
#include "graph/qwen4/cuda_session.h"
#include "graph/qwen4/model.h"
#include "model_paths.h"

namespace cu = doli::cuda;
namespace cpu = doli::cpu;
using doli::gguf::GgmlType;
using i64 = std::int64_t;

namespace {

std::vector<cu::DeviceInfo> devices() {
  cu::pin_device_order();
  return cu::enumerate_devices();
}

std::uint16_t to_f16(float f) { return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT); }
float from_f16(std::uint16_t h) { return _cvtsh_ss(h); }
std::size_t sz(i64 n) { return static_cast<std::size_t>(n); }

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

cu::DeviceBuffer zeros(int dev, std::size_t bytes) {
  cu::DeviceBuffer b(dev, std::max<std::size_t>(1, bytes));
  DOLI_CUDA_CHECK(cudaMemset(b.data(), 0, b.size()));
  return b;
}

std::vector<float> randn(std::mt19937& rng, std::size_t n, float scale = 1.0f, float mean = 0.0f) {
  std::normal_distribution<float> d(mean, scale);
  std::vector<float> v(n);
  for (auto& x : v) x = d(rng);
  return v;
}

cu::Weight f32_weight(const cu::DeviceBuffer& b, i64 n_in, i64 n_out) {
  cu::Weight w;
  w.type = GgmlType::F32;
  w.n_in = n_in;
  w.n_out = n_out;
  w.row_stride = sz(n_in) * 4;
  w.data = b.data();
  w.expert_stride = w.row_stride * sz(n_out);
  return w;
}

void matmul_ref(const std::vector<float>& w, i64 n_in, i64 n_out, const float* x, i64 T,
                i64 x_stride, float* y, i64 y_stride) {
  for (i64 t = 0; t < T; ++t)
    for (i64 r = 0; r < n_out; ++r) {
      double s = 0;
      for (i64 k = 0; k < n_in; ++k) s += double{w[sz(r * n_in + k)]} * x[t * x_stride + k];
      y[t * y_stride + r] = static_cast<float>(s);
    }
}

// |a - b| <= rel * max|ref| per element.
void expect_close(const std::vector<float>& got, const std::vector<float>& ref, double rel,
                  const std::string& what) {
  ASSERT_EQ(got.size(), ref.size()) << what;
  double scale = 0;
  for (float v : ref) scale = std::max(scale, double{std::fabs(v)});
  int bad = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double err = std::fabs(double{got[i]} - ref[i]);
    if (!(err <= rel * (scale + 1e-30)) && ++bad <= 5)
      ADD_FAILURE() << what << " [" << i << "]: " << got[i] << " vs " << ref[i];
  }
}

// ---- the CPU reference's arithmetic (cpu_session.cpp) ----------------------
float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float silu(float x) { return x / (1.0f + std::exp(-x)); }
float softplus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

void rms_norm(const float* x, const float* w, float* y, i64 n, float eps) {
  double sum = 0.0;
  for (i64 i = 0; i < n; ++i) sum += double{x[i]} * x[i];
  const float mean = static_cast<float>(sum / static_cast<double>(n));
  const float scale = 1.0f / std::sqrt(mean + eps);
  for (i64 i = 0; i < n; ++i) y[i] = w ? x[i] * scale * w[i] : x[i] * scale;
}

void rope(float* x, i64 p, int n_rot, float theta_scale) {
  const int half = n_rot / 2;
  float th = static_cast<float>(p);
  for (int i = 0; i < half; ++i) {
    const float c = std::cos(th), s = std::sin(th);
    const float x0 = x[i], x1 = x[i + half];
    x[i] = x0 * c - x1 * s;
    x[i + half] = x0 * s + x1 * c;
    th *= theta_scale;
  }
}

}  // namespace

// The mixer (hc_norm, the bottleneck, hc_lowrank, hc_mix_out) and the
// combine step, through mat_mul with F32 weights.
TEST(Qwen4Cuda, HyperConnectionsMatchCpu) {
  for (const auto& d : devices()) {
    cu::DeviceGuard g(d.index);
    std::mt19937 rng(11);
    const int HC = 4, R = 64;
    const i64 E = 256, HW = HC * E, NL = R + HC, T = 5;
    const auto res = randn(rng, sz(T * HW));
    const auto gamma = randn(rng, sz(HW), 0.2f, 1.0f);
    const auto wd = randn(rng, sz(NL * HW), 0.05f), wu = randn(rng, sz(HW * R), 0.1f);
    const auto out = randn(rng, sz(T * E));
    // CPU
    std::vector<float> xn(sz(T * HW)), lo(sz(T * NL)), gate(sz(T * HW)), cur(sz(T * E)),
        inject(sz(T * HC)), res2 = res;
    for (i64 r = 0; r < T * HC; ++r)
      rms_norm(res.data() + r * E, gamma.data() + (r % HC) * E, xn.data() + r * E, E, 1e-6f);
    matmul_ref(wd, HW, NL, xn.data(), T, HW, lo.data(), NL);
    for (i64 t = 0; t < T; ++t) {
      float* l = lo.data() + t * NL;
      for (i64 j = 0; j < NL; ++j) l[j] *= 1.0f / HC;
      for (int s = 0; s < HC; ++s) inject[sz(t * HC + s)] = l[R + s];
      for (i64 j = 0; j < R; ++j) l[j] = silu(l[j]);
    }
    matmul_ref(wu, R, HW, lo.data(), T, NL, gate.data(), HW);
    for (i64 t = 0; t < T; ++t)
      for (i64 e = 0; e < E; ++e) {
        float o = xn[sz(t * HW + e)] * sigmoid(gate[sz(t * HW + e)]);
        for (int s = 1; s < HC; ++s) o += xn[sz(t * HW + s * E + e)] * sigmoid(gate[sz(t * HW + s * E + e)]);
        cur[sz(t * E + e)] = o * (1.0f / HC);
      }
    for (i64 t = 0; t < T; ++t)
      for (int s = 0; s < HC; ++s)
        for (i64 e = 0; e < E; ++e)
          res2[sz((t * HC + s) * E + e)] += out[sz(t * E + e)] * (2.0f * sigmoid(inject[sz(t * HC + s)]));
    // GPU
    auto d_res = upload(d.index, res);
    const auto d_gamma = upload(d.index, gamma), d_wd = upload(d.index, wd), d_wu = upload(d.index, wu),
               d_out = upload(d.index, out);
    auto d_xn = zeros(d.index, sz(T * HW) * 4), d_lo = zeros(d.index, sz(T * NL) * 4),
         d_gate = zeros(d.index, sz(T * HW) * 4), d_cur = zeros(d.index, sz(T * E) * 4),
         d_inj = zeros(d.index, sz(T * HC) * 4);
    cu::hc_norm(d_res.as<float>(), d_gamma.as<float>(), T, HC, E, 1e-6f, d_xn.as<float>(), nullptr);
    cu::mat_mul(f32_weight(d_wd, HW, NL), d_xn.as<float>(), T, HW, d_lo.as<float>(), NL, nullptr);
    cu::hc_lowrank(d_lo.as<float>(), T, NL, R, HC, d_inj.as<float>(), nullptr);
    cu::mat_mul(f32_weight(d_wu, R, HW), d_lo.as<float>(), T, NL, d_gate.as<float>(), HW, nullptr);
    cu::hc_mix_out(d_xn.as<float>(), d_gate.as<float>(), T, HC, E, d_cur.as<float>(), nullptr);
    cu::hc_combine(d_res.as<float>(), d_out.as<float>(), d_inj.as<float>(), T, HC, E, nullptr);
    expect_close(download<float>(d_cur, cur.size()), cur, 1e-5, d.name + " hc_mix");
    expect_close(download<float>(d_inj, inject.size()), inject, 1e-5, d.name + " inject");
    expect_close(download<float>(d_res, res2.size()), res2, 1e-5, d.name + " hc_combine");
  }
}

// Convolution, L2 norms, the delta rule and the gated norm, in two chunks
// (5 tokens, then 1, then 3) so the convolution and recurrent state carry.
TEST(Qwen4Cuda, GatedDeltaNetMatchesCpu) {
  for (const auto& d : devices()) {
    cu::DeviceGuard g(d.index);
    std::mt19937 rng(12);
    const int HK = 2, HV = 4, D = 128, K = 4;
    const i64 C = 2 * HK * D + HV * D, V = HV * D, XS = C + V;
    const auto convw = randn(rng, sz(C * K), 0.4f);
    const auto dt_bias = randn(rng, sz(HV), 0.5f);
    auto a = randn(rng, sz(HV), 0.5f);
    for (auto& v : a) v = -std::exp(v);
    const auto norm = randn(rng, sz(D), 0.2f, 1.0f);
    std::vector<float> conv_state(sz((K - 1) * C), 0.0f), state(sz(HV * D * D), 0.0f);
    auto d_convw = upload(d.index, convw), d_dt = upload(d.index, dt_bias), d_a = upload(d.index, a),
         d_norm = upload(d.index, norm);
    auto d_cstate = zeros(d.index, conv_state.size() * 4), d_state = zeros(d.index, state.size() * 4);
    for (const i64 T : {i64{5}, i64{1}, i64{3}}) {
      const auto x = randn(rng, sz(T * XS));
      const auto ba = randn(rng, sz(T * 2 * HV));
      // CPU
      std::vector<float> conv(sz(T * C)), o(sz(T * V));
      for (i64 ch = 0; ch < C; ++ch) {
        std::vector<float> win(sz(K - 1 + T));
        for (int j = 0; j < K - 1; ++j) win[sz(j)] = conv_state[sz(j * C + ch)];
        for (i64 t = 0; t < T; ++t) win[sz(K - 1 + t)] = x[sz(t * XS + ch)];
        for (i64 t = 0; t < T; ++t) {
          float sum = 0;
          for (int k = 0; k < K; ++k) sum += win[sz(t + k)] * convw[sz(ch * K + k)];
          conv[sz(t * C + ch)] = silu(sum);
        }
        for (int j = 0; j < K - 1; ++j) conv_state[sz(j * C + ch)] = win[sz(T + j)];
      }
      for (i64 t = 0; t < T; ++t)
        for (int h = 0; h < 2 * HK; ++h) {
          float* p = conv.data() + t * C + h * D;
          rms_norm(p, nullptr, p, D, 1e-6f / D);
          for (int i = 0; i < D; ++i) p[i] *= 1.0f / std::sqrt(float{D});
        }
      for (int h = 0; h < HV; ++h) {
        float* s_ = state.data() + i64{h} * D * D;
        const int hk = h % HK;
        for (i64 t = 0; t < T; ++t) {
          const float* q = conv.data() + t * C + hk * D;
          const float* k = conv.data() + t * C + HK * D + hk * D;
          const float* v = conv.data() + t * C + 2 * HK * D + h * D;
          const float beta = sigmoid(ba[sz(t * 2 * HV + h)]);
          const float decay = std::exp(softplus(ba[sz(t * 2 * HV + HV + h)] + dt_bias[sz(h)]) * a[sz(h)]);
          for (i64 i = 0; i < i64{D} * D; ++i) s_[i] *= decay;
          std::vector<float> delta(D);
          for (int j = 0; j < D; ++j) {
            float kv = 0;
            for (int i = 0; i < D; ++i) kv += s_[j * D + i] * k[i];
            delta[sz(j)] = (v[j] - kv) * beta;
          }
          for (int j = 0; j < D; ++j)
            for (int i = 0; i < D; ++i) s_[j * D + i] += k[i] * delta[sz(j)];
          for (int j = 0; j < D; ++j) {
            float acc = 0;
            for (int i = 0; i < D; ++i) acc += s_[j * D + i] * q[i];
            o[sz(t * V + h * D + j)] = acc / std::sqrt(float{D});
          }
        }
      }
      std::vector<float> og = o;
      for (i64 t = 0; t < T; ++t)
        for (int h = 0; h < HV; ++h) {
          float* p = og.data() + t * V + h * D;
          rms_norm(p, norm.data(), p, D, 1e-6f);
          for (int i = 0; i < D; ++i) p[i] *= sigmoid(x[sz(t * XS + C + h * D + i)]);
        }
      // GPU
      const auto d_x = upload(d.index, x), d_ba = upload(d.index, ba);
      auto d_conv = zeros(d.index, conv.size() * 4), d_o = zeros(d.index, o.size() * 4);
      cu::gdn_conv(d_x.as<float>(), XS, T, C, d_convw.as<float>(), K, d_cstate.as<float>(),
                   d_conv.as<float>(), nullptr);
      cu::l2_norm_heads(d_conv.as<float>(), C, T, 2 * HK, D, 1e-6f, nullptr);
      const auto got_conv = download<float>(d_conv, conv.size());
      cu::gdn_recurrence(d_conv.as<float>(), C, d_ba.as<float>(), T, HK, HV, D, d_dt.as<float>(),
                         d_a.as<float>(), d_state.as<float>(), d_o.as<float>(), nullptr);
      const auto got_o = download<float>(d_o, o.size());
      cu::gdn_gate_norm(d_o.as<float>(), d_x.as<float>() + C, XS, T, HV, D, d_norm.as<float>(), 1e-6f,
                        nullptr);
      const std::string tag = d.name + " T " + std::to_string(T);
      expect_close(got_conv, conv, 1e-5, tag + " conv");
      expect_close(got_o, o, 1e-4, tag + " delta rule");
      expect_close(download<float>(d_o, og.size()), og, 1e-4, tag + " gated norm");
      expect_close(download<float>(d_state, state.size()), state, 1e-4, tag + " state");
    }
  }
}

// Preparation, cache stores, pooled keys, block selection (with fewer top
// blocks than visible ones, so the scores decide) and attention, over a
// sequence fed in chunks.
TEST(Qwen4Cuda, SparseAttentionMatchesCpu) {
  for (const auto& d : devices()) {
    cu::DeviceGuard g(d.index);
    std::mt19937 rng(13);
    const int H = 4, HKV = 2, D = 256, IH = 4, I = 128, P = 4, n_top = 3, n_rot = 64;
    const i64 KV = HKV * D, max_ctx = 64, max_sel = n_top * P + P - 1, max_blocks = max_ctx / P;
    const float theta_scale = std::pow(1e7f, -2.0f / n_rot), eps = 1e-6f;
    const auto q_norm = randn(rng, sz(D), 0.2f, 1.0f), k_norm = randn(rng, sz(D), 0.2f, 1.0f),
               iq_norm = randn(rng, sz(I), 0.2f, 1.0f), ik_norm = randn(rng, sz(I), 0.2f, 1.0f);
    std::vector<std::uint16_t> kc(sz(max_ctx * KV)), vc(sz(max_ctx * KV)), raw(sz(max_ctx * I)),
        pool(sz(max_blocks * I));
    const auto d_qn = upload(d.index, q_norm), d_kn = upload(d.index, k_norm),
               d_iqn = upload(d.index, iq_norm), d_ikn = upload(d.index, ik_norm);
    auto d_kc = zeros(d.index, kc.size() * 2), d_vc = zeros(d.index, vc.size() * 2),
         d_raw = zeros(d.index, raw.size() * 2), d_pool = zeros(d.index, pool.size() * 2);
    cu::RopeParams rp{n_rot, theta_scale};
    i64 p0 = 0;
    for (const i64 T : {i64{13}, i64{1}, i64{22}, i64{2}}) {
      const auto qf = randn(rng, sz(T * H * 2 * D));
      auto kr = randn(rng, sz(T * KV));
      const auto vr = randn(rng, sz(T * KV));
      auto iq = randn(rng, sz(T * IH * I));
      const auto ik = randn(rng, sz(T * I));
      // CPU
      std::vector<float> q(sz(T * H * D));
      auto kcpu = kr, iqcpu = iq;
      for (i64 t = 0; t < T; ++t) {
        const i64 p = p0 + t;
        for (int h = 0; h < H; ++h) {
          float* qh = q.data() + (t * H + h) * D;
          rms_norm(qf.data() + (t * H + h) * 2 * D, q_norm.data(), qh, D, eps);
          rope(qh, p, n_rot, theta_scale);
        }
        for (int gk = 0; gk < HKV; ++gk) {
          float* kh = kcpu.data() + t * KV + gk * D;
          rms_norm(kh, k_norm.data(), kh, D, eps);
          rope(kh, p, n_rot, theta_scale);
        }
        for (i64 i = 0; i < KV; ++i) {
          kc[sz(p * KV + i)] = to_f16(kcpu[sz(t * KV + i)]);
          vc[sz(p * KV + i)] = to_f16(vr[sz(t * KV + i)]);
        }
        for (int i = 0; i < I; ++i) raw[sz(p * I + i)] = to_f16(ik[sz(t * I + i)]);
        for (int h = 0; h < IH; ++h) {
          float* qh = iqcpu.data() + (t * IH + h) * I;
          rms_norm(qh, iq_norm.data(), qh, I, eps);
          rope(qh, p, n_rot, theta_scale);
        }
      }
      for (i64 b = p0 / P; b < (p0 + T) / P; ++b) {
        std::vector<float> acc(I);
        for (int i = 0; i < I; ++i) acc[sz(i)] = from_f16(raw[sz(b * P * I + i)]);
        for (int j = 1; j < P; ++j)
          for (int i = 0; i < I; ++i) acc[sz(i)] += from_f16(raw[sz((b * P + j) * I + i)]);
        for (int i = 0; i < I; ++i) acc[sz(i)] *= 1.0f / P;
        rms_norm(acc.data(), ik_norm.data(), acc.data(), I, eps);
        rope(acc.data(), b * P, n_rot, theta_scale);
        for (int i = 0; i < I; ++i) pool[sz(b * I + i)] = to_f16(acc[sz(i)]);
      }
      std::vector<std::vector<int>> sel(sz(T));
      std::vector<float> attn(sz(T * H * D));
      for (i64 t = 0; t < T; ++t) {
        const i64 p = p0 + t, n_vis = (p + 1) / P;
        std::vector<int> order(sz(n_vis));
        std::iota(order.begin(), order.end(), 0);
        if (n_vis > n_top) {
          std::vector<float> score(sz(n_vis));
          for (i64 b = 0; b < n_vis; ++b) {
            float s = 0;
            for (int h = 0; h < IH; ++h) {
              float dd = 0;
              for (int i = 0; i < I; ++i) dd += iqcpu[sz((t * IH + h) * I + i)] * from_f16(pool[sz(b * I + i)]);
              s += std::max(dd, 0.0f) / std::sqrt(float{I});
            }
            score[sz(b)] = s;
          }
          std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return score[sz(x)] > score[sz(y)]; });
          order.resize(n_top);
          std::sort(order.begin(), order.end());
        }
        for (int b : order)
          for (int j = 0; j < P; ++j) sel[sz(t)].push_back(static_cast<int>(b * P + j));
        for (i64 pp = n_vis * P; pp <= p; ++pp) sel[sz(t)].push_back(static_cast<int>(pp));
        for (int h = 0; h < H; ++h) {
          const int gk = h / (H / HKV);
          const auto& cells = sel[sz(t)];
          std::vector<float> w(cells.size());
          float mx = -INFINITY;
          for (std::size_t j = 0; j < cells.size(); ++j) {
            float dd = 0;
            for (int i = 0; i < D; ++i) dd += q[sz((t * H + h) * D + i)] * from_f16(kc[sz(cells[j] * KV + gk * D + i)]);
            w[j] = dd / std::sqrt(float{D});
            mx = std::max(mx, w[j]);
          }
          double sum = 0;
          for (auto& x : w) sum += (x = std::exp(x - mx));
          for (int i = 0; i < D; ++i) {
            float acc = 0;
            for (std::size_t j = 0; j < cells.size(); ++j)
              acc += from_f16(vc[sz(cells[j] * KV + gk * D + i)]) * static_cast<float>(w[j] / sum);
            attn[sz((t * H + h) * D + i)] = acc * sigmoid(qf[sz((t * H + h) * 2 * D + D + i)]);
          }
        }
      }
      // GPU
      const auto d_qf = upload(d.index, qf);
      auto d_k = upload(d.index, kr), d_v = upload(d.index, vr), d_iq = upload(d.index, iq),
           d_ik = upload(d.index, ik);
      auto d_q = zeros(d.index, q.size() * 4), d_attn = zeros(d.index, attn.size() * 4),
           d_sel = zeros(d.index, sz(T * max_sel) * 4), d_nsel = zeros(d.index, sz(T) * 4),
           d_scores = zeros(d.index, sz(T * max_blocks) * 4);
      cu::QsaPrep pr;
      pr.qf = d_qf.as<float>();
      pr.q = d_q.as<float>();
      pr.k = d_k.as<float>();
      pr.iq = d_iq.as<float>();
      pr.q_norm = d_qn.as<float>();
      pr.k_norm = d_kn.as<float>();
      pr.iq_norm = d_iqn.as<float>();
      pr.T = T;
      pr.p0 = p0;
      pr.H = H, pr.Hkv = HKV, pr.D = D, pr.IH = IH, pr.I = I;
      pr.eps = eps;
      pr.rope = rp;
      cu::qsa_prep(pr, nullptr);
      cu::store_f16_rows(d_k.as<float>(), KV, T, KV, d_kc.as<std::uint16_t>(), p0, nullptr);
      cu::store_f16_rows(d_v.as<float>(), KV, T, KV, d_vc.as<std::uint16_t>(), p0, nullptr);
      cu::store_f16_rows(d_ik.as<float>(), I, T, I, d_raw.as<std::uint16_t>(), p0, nullptr);
      cu::idx_pool(d_raw.as<std::uint16_t>(), p0 / P, (p0 + T) / P, P, I, d_ikn.as<float>(), eps, rp,
                   d_pool.as<std::uint16_t>(), nullptr);
      cu::IdxSelect is;
      is.iq = d_iq.as<float>();
      is.pool = d_pool.as<std::uint16_t>();
      is.T = T;
      is.p0 = p0;
      is.IH = IH, is.I = I, is.P = P, is.n_top = n_top;
      is.sel = d_sel.as<int>();
      is.n_sel = d_nsel.as<int>();
      is.max_sel = max_sel;
      is.scores = d_scores.as<float>();
      is.max_blocks = max_blocks;
      cu::idx_select(is, nullptr);
      cu::QsaAttn at;
      at.q = d_q.as<float>();
      at.qf = d_qf.as<float>();
      at.k = d_kc.as<std::uint16_t>();
      at.v = d_vc.as<std::uint16_t>();
      at.sel = d_sel.as<int>();
      at.n_sel = d_nsel.as<int>();
      at.T = T;
      at.max_sel = max_sel;
      at.H = H, at.Hkv = HKV, at.D = D;
      at.out = d_attn.as<float>();
      cu::qsa_attention(at, nullptr);

      const std::string tag = d.name + " p0 " + std::to_string(p0);
      expect_close(download<float>(d_q, q.size()), q, 1e-5, tag + " q");
      const auto got_kc = download<std::uint16_t>(d_kc, kc.size());
      const auto got_pool = download<std::uint16_t>(d_pool, pool.size());
      int k_diff = 0, pool_diff = 0;
      for (std::size_t i = 0; i < kc.size(); ++i) k_diff += std::fabs(from_f16(got_kc[i]) - from_f16(kc[i])) > 1e-3f;
      for (std::size_t i = 0; i < pool.size(); ++i) pool_diff += std::fabs(from_f16(got_pool[i]) - from_f16(pool[i])) > 1e-3f;
      EXPECT_EQ(k_diff, 0) << tag << " K cache";
      EXPECT_EQ(pool_diff, 0) << tag << " pooled keys";
      const auto got_sel = download<int>(d_sel, sz(T * max_sel));
      const auto got_n = download<int>(d_nsel, sz(T));
      for (i64 t = 0; t < T; ++t) {
        ASSERT_EQ(got_n[sz(t)], static_cast<int>(sel[sz(t)].size())) << tag << " t " << t;
        EXPECT_TRUE(std::equal(sel[sz(t)].begin(), sel[sz(t)].end(), got_sel.begin() + t * max_sel))
            << tag << " selection t " << t;
      }
      expect_close(download<float>(d_attn, attn.size()), attn, 1e-4, tag + " attention");
      p0 += T;
    }
  }
}

// The router (softmax, top 8 of 64, renormalised) and the shared expert's gate.
TEST(Qwen4Cuda, RouterAndSharedGateMatchCpu) {
  for (const auto& d : devices()) {
    cu::DeviceGuard g(d.index);
    std::mt19937 rng(14);
    const int NE = 64, KU = 8;
    const i64 T = 7, E = 96;
    auto logits = randn(rng, sz(T * NE), 2.0f);
    logits[3] = logits[5];  // a tie: the lower index first
    std::vector<int> sel(sz(T * KU));
    std::vector<float> wsel(sz(T * KU));
    for (i64 t = 0; t < T; ++t) {
      std::vector<float> p(logits.begin() + t * NE, logits.begin() + (t + 1) * NE);
      cpu::softmax(p.data(), NE);
      std::vector<int> order(NE);
      std::iota(order.begin(), order.end(), 0);
      std::partial_sort(order.begin(), order.begin() + KU, order.end(),
                        [&](int a, int b) { return p[sz(a)] != p[sz(b)] ? p[sz(a)] > p[sz(b)] : a < b; });
      float sum = 0;
      for (int k = 0; k < KU; ++k) sum += p[sz(order[sz(k)])];
      sum = std::max(sum, 6.103515625e-5f);
      for (int k = 0; k < KU; ++k) {
        sel[sz(t * KU + k)] = order[sz(k)];
        wsel[sz(t * KU + k)] = p[sz(order[sz(k)])] / sum;
      }
    }
    const auto d_logits = upload(d.index, logits);
    auto d_sel = zeros(d.index, sel.size() * 4), d_w = zeros(d.index, wsel.size() * 4);
    cu::router_softmax_topk(d_logits.as<float>(), T, NE, KU, d_sel.as<int>(), d_w.as<float>(), nullptr);
    EXPECT_EQ(download<int>(d_sel, sel.size()), sel) << d.name;
    expect_close(download<float>(d_w, wsel.size()), wsel, 1e-5, d.name + " router weights");

    auto out = randn(rng, sz(T * E));
    const auto y = randn(rng, sz(T * E)), gl = randn(rng, sz(T * 3));
    auto ref = out;
    for (i64 i = 0; i < T * E; ++i) ref[sz(i)] += y[sz(i)] * sigmoid(gl[sz((i / E) * 3)]);
    auto d_out = upload(d.index, out);
    const auto d_y = upload(d.index, y), d_g = upload(d.index, gl);
    cu::add_sigmoid_gated(d_out.as<float>(), d_y.as<float>(), d_g.as<float>(), 3, T, E, nullptr);
    expect_close(download<float>(d_out, ref.size()), ref, 1e-6, d.name + " shared gate");
  }
}

// The n-gram gate and the dilated convolution with its 9-row history.
TEST(Qwen4Cuda, NgramPathMatchesCpu) {
  for (const auto& d : devices()) {
    cu::DeviceGuard g(d.index);
    std::mt19937 rng(15);
    const int HC = 4, K = 4, DIL = 3, HIST = (K - 1) * DIL;
    const i64 E = 512, HW = HC * E, T = 6;
    const auto key = randn(rng, sz(T * HW)), resid = randn(rng, sz(T * HW)), value = randn(rng, sz(T * E));
    const auto nk = randn(rng, sz(HW), 0.2f, 1.0f), nq = randn(rng, sz(HW), 0.2f, 1.0f),
               nc = randn(rng, sz(HW), 0.2f, 1.0f), w = randn(rng, sz(HW * K), 0.3f);
    std::vector<float> padded(sz((HIST + T) * HW));
    auto hist = randn(rng, sz(HIST * HW));
    std::copy(hist.begin(), hist.end(), padded.begin());
    std::vector<float> gated(sz(T * HW));
    auto res = resid;
    for (i64 t = 0; t < T; ++t)
      for (int s = 0; s < HC; ++s) {
        std::vector<float> kn(sz(E)), qn(sz(E));
        rms_norm(key.data() + t * HW + s * E, nk.data() + s * E, kn.data(), E, 1e-6f);
        rms_norm(resid.data() + t * HW + s * E, nq.data() + s * E, qn.data(), E, 1e-6f);
        float sum = 0;
        for (i64 e = 0; e < E; ++e) sum += kn[sz(e)] * qn[sz(e)];
        const float sc = sum / std::sqrt(static_cast<float>(E));
        const float gg = sigmoid((sc > 0 ? 1.0f : sc < 0 ? -1.0f : 0.0f) * std::sqrt(std::max(std::fabs(sc), 1e-6f)));
        for (i64 e = 0; e < E; ++e) gated[sz(t * HW + s * E + e)] = value[sz(t * E + e)] * gg;
        rms_norm(gated.data() + t * HW + s * E, nc.data() + s * E, padded.data() + (HIST + t) * HW + s * E, E, 1e-6f);
      }
    for (i64 c = 0; c < HW; ++c)
      for (i64 t = 0; t < T; ++t) {
        float sum = 0;
        for (int k = 0; k < K; ++k) sum += w[sz(c * K + k)] * padded[sz((t + k * DIL) * HW + c)];
        res[sz(t * HW + c)] += gated[sz(t * HW + c)] + silu(sum);
      }
    const auto d_key = upload(d.index, key), d_val = upload(d.index, value), d_nk = upload(d.index, nk),
               d_nq = upload(d.index, nq), d_nc = upload(d.index, nc), d_w = upload(d.index, w);
    auto d_res = upload(d.index, resid), d_gated = zeros(d.index, gated.size() * 4);
    std::vector<float> pad0(padded.size(), 0.0f);
    std::copy(hist.begin(), hist.end(), pad0.begin());
    auto d_pad = upload(d.index, pad0);
    cu::ple_gate(d_key.as<float>(), d_res.as<float>(), d_val.as<float>(), d_nk.as<float>(), d_nq.as<float>(),
                 d_nc.as<float>(), T, HC, E, 1e-6f, d_gated.as<float>(), d_pad.as<float>() + HIST * HW, nullptr);
    cu::ple_conv(d_pad.as<float>(), d_w.as<float>(), K, DIL, T, HW, d_gated.as<float>(), d_res.as<float>(), nullptr);
    expect_close(download<float>(d_gated, gated.size()), gated, 1e-5, d.name + " gated");
    expect_close(download<float>(d_pad, padded.size()), padded, 1e-5, d.name + " conv input");
    expect_close(download<float>(d_res, res.size()), res, 1e-5, d.name + " residual");
  }
}

// Weight::split_x: the tensor-core GEMM takes the activations at f32-level
// precision, dense and per expert (Q8_0 and Q4_K weights, 64 tokens).
TEST(Qwen4Cuda, SplitActivationsReachF32) {
  for (const auto& d : devices()) {
    cu::DeviceGuard g(d.index);
    for (const GgmlType t : {GgmlType::Q8_0, GgmlType::Q4_K}) {
      std::mt19937 rng(16);
      const i64 K = 2048, N = 192, T = 64, NE = 16, KU = 8;
      // Random blocks with sane scales (as test_cuda_kernels' random_weights).
      const std::size_t rb = cpu::row_bytes(t, K);
      std::vector<std::uint8_t> wb(rb * sz(N * NE));
      std::uniform_int_distribution<int> byte(0, 255);
      std::uniform_real_distribution<float> scale(0.002f, 0.02f);
      for (auto& b : wb) b = static_cast<std::uint8_t>(byte(rng));
      if (t == GgmlType::Q8_0) {
        auto* b = reinterpret_cast<cpu::BlockQ8_0*>(wb.data());
        for (std::size_t i = 0; i < wb.size() / sizeof(cpu::BlockQ8_0); ++i) b[i].d = to_f16(scale(rng) * 0.1f);
      } else {
        auto* b = reinterpret_cast<cpu::BlockQ4_K*>(wb.data());
        for (std::size_t i = 0; i < wb.size() / sizeof(cpu::BlockQ4_K); ++i) {
          b[i].d = to_f16(scale(rng) * 0.05f);
          b[i].dmin = to_f16(scale(rng) * 0.05f);
        }
      }
      std::vector<float> wf(sz(N * NE * K));
      for (i64 r = 0; r < N * NE; ++r) cpu::dequantize_row(t, wb.data() + sz(r) * rb, wf.data() + r * K, K);
      // The weights as the tensor cores see them: a high and a low FP16 part
      // (tiny weights lose low bits to FP16 subnormals in both modes).
      for (auto& v : wf) {
        const float hi = from_f16(to_f16(v));
        v = hi + from_f16(to_f16(v - hi));
      }
      // Activations with a spread of magnitudes, as after a norm.
      auto x = randn(rng, sz(T * K), 1.0f);
      for (std::size_t i = 0; i < x.size(); i += 7) x[i] *= 30.0f;
      std::vector<int> sel(sz(T * KU));
      for (i64 tt = 0; tt < T; ++tt)
        for (i64 k = 0; k < KU; ++k) sel[sz(tt * KU + k)] = static_cast<int>((tt + 3 * k) % NE);
      // f64 references: dense (expert 0) and per routed pair.
      std::vector<double> ref(sz(T * N)), ref_e(sz(T * KU * N));
      for (i64 tt = 0; tt < T; ++tt)
        for (i64 n = 0; n < N; ++n) {
          double a = 0;
          for (i64 k = 0; k < K; ++k) a += double{wf[sz(n * K + k)]} * x[sz(tt * K + k)];
          ref[sz(tt * N + n)] = a;
          for (i64 j = 0; j < KU; ++j) {
            const i64 e = sel[sz(tt * KU + j)];
            double b = 0;
            for (i64 k = 0; k < K; ++k) b += double{wf[sz((e * N + n) * K + k)]} * x[sz(tt * K + k)];
            ref_e[sz((tt * KU + j) * N + n)] = b;
          }
        }
      const auto d_w = upload(d.index, wb);
      const auto d_x = upload(d.index, x);
      const auto d_sel = upload(d.index, sel);
      cu::Weight w;
      w.type = t;
      w.n_in = K;
      w.n_out = N;
      w.row_stride = rb;
      w.data = d_w.data();
      w.expert_stride = rb * sz(N);
      const int tiles = cu::moe_max_tiles(static_cast<int>(T * KU), static_cast<int>(NE));
      auto i32 = [&](i64 n) { return zeros(d.index, sz(n) * 4); };
      auto b_se = i32(T * KU), b_xr = i32(T * KU), b_pp = i32(T * KU), b_off = i32(NE), b_cnt = i32(NE),
           b_te = i32(tiles), b_tr = i32(tiles), b_nt = i32(1);
      cu::MoeSortOut so{b_se.as<int>(), b_xr.as<int>(), b_pp.as<int>(), b_off.as<int>(), b_cnt.as<int>(),
                        b_te.as<int>(), b_tr.as<int>(), b_nt.as<int>()};
      cu::moe_sort(d_sel.as<int>(), T, static_cast<int>(KU), static_cast<int>(NE), so, nullptr);
      const auto rows = cu::moe_rows(so, T, static_cast<int>(KU), static_cast<int>(NE));
      double err[2] = {0, 0}, err_e[2] = {0, 0}, scale_d = 0, scale_e = 0;
      for (double v : ref) scale_d = std::max(scale_d, std::fabs(v));
      for (double v : ref_e) scale_e = std::max(scale_e, std::fabs(v));
      for (int split = 0; split < 2; ++split) {
        w.split_x = split == 1;
        auto d_y = zeros(d.index, sz(T * N) * 4), d_ye = zeros(d.index, sz(T * KU * N) * 4);
        cu::mat_mul(w, d_x.as<float>(), T, K, d_y.as<float>(), N, nullptr);
        cu::mat_mul_experts(w, d_x.as<float>(), K, rows, d_ye.as<float>(), N, nullptr);
        const auto y = download<float>(d_y, sz(T * N));
        const auto ye = download<float>(d_ye, sz(T * KU * N));
        const auto pos = download<int>(b_pp, sz(T * KU));
        for (std::size_t i = 0; i < y.size(); ++i) err[split] = std::max(err[split], std::fabs(y[i] - ref[i]));
        for (i64 p = 0; p < T * KU; ++p)
          for (i64 n = 0; n < N; ++n)
            err_e[split] = std::max(err_e[split], std::fabs(ye[sz(i64{pos[sz(p)]} * N + n)] - ref_e[sz(p * N + n)]));
      }
      const std::string tag = d.name + " " + std::to_string(static_cast<int>(t));
      std::printf("%s: max error / scale  dense fp16 %.2e split %.2e  experts fp16 %.2e split %.2e\n", tag.c_str(),
                  err[0] / scale_d, err[1] / scale_d, err_e[0] / scale_e, err_e[1] / scale_e);
      // Measured: about 5e-7 of the output scale on both cards (FP16: 2e-4).
      // Without the per-block f32 accumulation, sm_86 stalls at 1.3e-5.
      EXPECT_LE(err[1], 2e-6 * scale_d) << tag << " dense";
      EXPECT_LE(err_e[1], 2e-6 * scale_e) << tag << " experts";
      EXPECT_LT(err[1] * 50, err[0]) << tag << " split should be far closer than fp16";
      EXPECT_LT(err_e[1] * 50, err_e[0]) << tag << " split should be far closer than fp16";
    }
  }
}

// ---------------------------------------------------------------------------
// The whole model
// ---------------------------------------------------------------------------

namespace {

namespace fs = std::filesystem;
namespace q4 = doli::qwen4;
namespace json = doli::json;

fs::path qwen4_path() { return doli::test::model_dir() / "qwen4" / "Qwen4-35B-A3B-Q4_K_M.gguf"; }
fs::path oracle_dir() { return doli::test::source_dir() / "eval" / "oracle" / "llamacpp-b13415-qwen4-cpu"; }

std::vector<double> log_softmax(const float* l, std::size_t n) {
  const double mx = *std::max_element(l, l + n);
  double s = 0;
  for (std::size_t i = 0; i < n; ++i) s += std::exp(l[i] - mx);
  const double z = mx + std::log(s);
  std::vector<double> out(n);
  for (std::size_t i = 0; i < n; ++i) out[i] = l[i] - z;
  return out;
}

// The main 5.9 bands between two of Doli's backends, over a run of steps:
// every step's likely (ref >= -2) and plausible (ref >= -5) log-prob
// differences, and the plausible mean.
struct Bands {
  double worst_likely = 0, worst_plausible = 0, sum_plausible = 0;
  int steps = 0, flips = 0;
  void add(const std::vector<double>& ref, const std::vector<double>& got) {
    double l = 0, p = 0;
    std::size_t ra = 0, ga = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
      const double d = std::fabs(got[i] - ref[i]);
      if (ref[i] >= -2.0) l = std::max(l, d);
      if (ref[i] >= -5.0) p = std::max(p, d);
      if (ref[i] > ref[ra]) ra = i;
      if (got[i] > got[ga]) ga = i;
    }
    std::vector<double> sorted = ref;
    std::nth_element(sorted.begin(), sorted.begin() + 1, sorted.end(), std::greater<>());
    if (ra != ga && sorted[0] - sorted[1] >= 1.0) ++flips;  // a decisive flip
    worst_likely = std::max(worst_likely, l);
    worst_plausible = std::max(worst_plausible, p);
    sum_plausible += p;
    ++steps;
  }
  void expect_within(const std::string& what) const {
    EXPECT_LE(worst_likely, 0.6) << what;
    EXPECT_LE(worst_plausible, 1.2) << what;
    EXPECT_LE(sum_plausible / std::max(steps, 1), 0.3) << what;
    EXPECT_EQ(flips, 0) << what;
  }
};

class Qwen4CudaModel : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    if (!fs::exists(qwen4_path())) return;
    file_ = new doli::gguf::GgufFile(doli::gguf::GgufFile::open(qwen4_path()));
    model_ = new q4::Model(q4::Model::load(*file_));
    pool_ = new cpu::ThreadPool(0);
    // chat_hello's prompt and the oracle's first steps (teacher forcing).
    const auto g = json::parse(doli::test::read_file(oracle_dir() / "generations" / "chat_hello.json"));
    for (const auto& v : g.at("prompt_tokens").as_array()) prompt_.push_back(static_cast<std::int32_t>(v.as_int()));
    for (const auto& st : g.at("steps").as_array()) {
      forced_.push_back(static_cast<std::int32_t>(st.at("id").as_int()));
      if (forced_.size() == kSteps) break;
    }
    q4::CpuSession::Options so;
    so.max_ctx = kCtx;
    q4::CpuSession ref(*model_, *pool_, so);
    ref_ = run(ref);
  }
  static void TearDownTestSuite() {
    delete pool_;
    delete model_;
    delete file_;
    pool_ = nullptr;
    model_ = nullptr;
    file_ = nullptr;
  }
  void SetUp() override {
    if (!file_) GTEST_SKIP() << "model not found: " << qwen4_path();
    if (devices().empty()) GTEST_SKIP() << "no CUDA devices";
  }

  static constexpr std::size_t kSteps = 12;
  static constexpr i64 kCtx = 512;

  // Log-probs after the prompt and after each forced token.
  static std::vector<std::vector<double>> run(doli::graph::Session& s) {
    std::vector<std::vector<double>> out;
    auto l = s.decode(prompt_);
    for (std::size_t i = 0; i < forced_.size(); ++i) {
      out.push_back(log_softmax(l.data(), l.size()));
      l = s.decode(std::span<const std::int32_t>(&forced_[i], 1));
    }
    return out;
  }

  // The weights on device d, experts that do not fit spilled; extra_host:
  // more layers to spill.
  static std::unique_ptr<q4::CudaModel> load(const cu::DeviceInfo& d, const q4::CudaSession::Options& so,
                                             const std::vector<int>& extra_host = {}) {
    cu::pin_device_order();
    std::size_t free_bytes = 0;
    for (const auto& e : cu::enumerate_devices())
      if (e.index == d.index) free_bytes = e.free_bytes;
    const std::size_t reserve = q4::CudaSession::device_reserve(model_->hp, so);
    q4::CudaModel::Options mo;
    mo.device = d.index;
    mo.host_expert_layers =
        q4::CudaModel::choose_host_experts(*model_, free_bytes > reserve ? free_bytes - reserve : 0);
    mo.host_expert_layers.insert(mo.host_expert_layers.end(), extra_host.begin(), extra_host.end());
    return std::make_unique<q4::CudaModel>(*model_, mo);
  }

  static inline doli::gguf::GgufFile* file_ = nullptr;
  static inline q4::Model* model_ = nullptr;
  static inline cpu::ThreadPool* pool_ = nullptr;
  static inline std::vector<std::int32_t> prompt_, forced_;
  static inline std::vector<std::vector<double>> ref_;
};

}  // namespace

// Prompt and teacher-forced steps on each card against the CPU reference.
TEST_F(Qwen4CudaModel, MatchesCpuReferenceOnEachCard) {
  for (const auto& d : devices()) {
    q4::CudaSession::Options so;
    so.max_ctx = kCtx;
    const auto cm = load(d, so);
    EXPECT_FALSE(cm->host_expert_layers.empty()) << d.name << ": expected a reduced configuration";
    q4::CudaSession s(*cm, so);
    const auto got = run(s);
    Bands b;
    for (std::size_t i = 0; i < got.size(); ++i) b.add(ref_[i], got[i]);
    b.expect_within(d.name);
    // reset() starts the same sequence again, bit for bit.
    s.reset();
    const auto again = run(s);
    EXPECT_EQ(again, got) << d.name << " after reset";
  }
}

// Prefill in chunks of 5 (the mat-vec path) agrees with one chunk (the
// tensor-core path) within the bands.
TEST_F(Qwen4CudaModel, ChunkingAgrees) {
  const auto d = devices().front();
  q4::CudaSession::Options so;
  so.max_ctx = kCtx;
  const auto cm = load(d, so);
  q4::CudaSession one(*cm, so);
  so.ubatch = 5;
  q4::CudaSession chunked(*cm, so);
  const auto a = run(one), b = run(chunked);
  Bands bands;
  for (std::size_t i = 0; i < a.size(); ++i) bands.add(a[i], b[i]);
  bands.expect_within(d.name);
}

// Experts read from mapped host memory give the same bits as from the device.
TEST_F(Qwen4CudaModel, ExpertSpillIsExact) {
  const auto d = devices().front();
  q4::CudaSession::Options so;
  so.max_ctx = kCtx;
  std::vector<std::vector<double>> a, b;
  std::vector<int> spilled;
  {
    const auto cm = load(d, so);
    spilled = cm->host_expert_layers;
    q4::CudaSession s(*cm, so);
    a = run(s);
  }
  std::vector<int> extra;
  for (int il = 0; il < model_->hp.n_layer && extra.size() < 4; ++il)
    if (std::find(spilled.begin(), spilled.end(), il) == spilled.end()) extra.push_back(il);
  ASSERT_FALSE(extra.empty());
  {
    const auto cm = load(d, so, extra);
    q4::CudaSession s(*cm, so);
    b = run(s);
  }
  EXPECT_EQ(a, b);
}
