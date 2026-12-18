// The hybrid-model CUDA kernels (backend/cuda/hybrid.h) against the Qwen4 CPU
// reference's arithmetic (graph/qwen4/cpu_session.cpp), on every device
// (spec qwen4 5.2, Q2). Inputs are random; shapes are Qwen4's where the
// kernels specialise (GDN head size 128, QSA head size 256), small elsewhere.
// Then the whole model on each card (reduced configuration, experts spilled
// to host memory) against the CPU reference, within the main 5.9 bands.

#include <algorithm>
#include <cmath>
#include <cstdlib>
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
#include "graph/qwen4/engine.h"
#include "graph/qwen4/cpu_experts.h"
#include "backend/cpu/thread_pool.h"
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
    // The cache in blocks of 8 positions, stored in reverse order, one of
    // them in mapped host memory: rows are found through the block table.
    const int shift = 3;
    const i64 n_kv_blocks = max_ctx >> shift;
    const std::size_t blk_bytes = (std::size_t{1} << shift) * 2 * sz(KV) * 2;
    auto d_kvmem = zeros(d.index, blk_bytes * sz(n_kv_blocks));
    cu::PinnedBuffer host_blk(blk_bytes);
    void* host_blk_dev = nullptr;
    DOLI_CUDA_CHECK(cudaHostGetDevicePointer(&host_blk_dev, host_blk.data(), 0));
    std::vector<void*> table(sz(n_kv_blocks));
    for (i64 b = 0; b < n_kv_blocks; ++b)
      table[sz(b)] = static_cast<char*>(d_kvmem.data()) + sz(n_kv_blocks - 1 - b) * blk_bytes;
    table[2] = host_blk_dev;
    const auto d_table = upload(d.index, table);
    const cu::KvRows kvr = cu::kv_rows(d_table.as<void* const>(), shift, cu::KvFormat::F16, HKV, D);
    auto d_pool = zeros(d.index, pool.size() * 2);
    auto d_counts = zeros(d.index, sz(n_kv_blocks) * 4), d_dist = zeros(d.index, 4 * 8);
    i64 n_selected_blocks = 0;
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
      std::vector<double> ent(sz(T * H));  // telemetry: attention entropy per head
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
          for (const float x : w)
            if (x > 0) ent[sz(t * H + h)] -= (x / sum) * std::log(x / sum);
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
      cu::kv_store(d_k.as<float>(), d_v.as<float>(), KV, T, p0, kvr, nullptr);
      // Raw indexer keys from the start of the first incomplete block.
      const i64 r0 = p0 / P * P;
      std::vector<float> rawf(sz((p0 + T - r0) * I));
      for (i64 pp = r0; pp < p0 + T; ++pp)
        for (int i = 0; i < I; ++i) rawf[sz((pp - r0) * I + i)] = pp < p0 ? from_f16(raw[sz(pp * I + i)]) : ik[sz((pp - p0) * I + i)];
      const auto d_rawf = upload(d.index, rawf);
      cu::idx_pool(d_rawf.as<float>(), r0, p0 / P, (p0 + T) / P, P, I, d_ikn.as<float>(), eps, rp,
                   cu::IdxFormat::F16, d_pool.data(), nullptr);
      cu::IdxSelect is;
      is.iq = d_iq.as<float>();
      is.pool = d_pool.data();
      is.T = T;
      is.p0 = p0;
      is.IH = IH, is.I = I, is.P = P, is.n_top = n_top;
      is.sel = d_sel.as<int>();
      is.n_sel = d_nsel.as<int>();
      is.max_sel = max_sel;
      is.scores = d_scores.as<float>();
      is.score_cap = 2 * max_blocks;  // several launches for the longer chunks
      is.counts = d_counts.as<int>();
      is.count_shift = shift;
      is.dist = d_dist.as<unsigned long long>();
      cu::idx_select(is, nullptr);
      cu::QsaAttn at;
      at.q = d_q.as<float>();
      at.qf = d_qf.as<float>();
      at.kv = kvr;
      at.sel = d_sel.as<int>();
      at.n_sel = d_nsel.as<int>();
      at.T = T;
      at.max_sel = max_sel;
      at.H = H;
      at.out = d_attn.as<float>();
      // Scratch for 3 queries: several groups for the longer chunks.
      at.part_cap = 3 * cu::qsa_part_floats(max_sel, H, D);
      auto d_part = zeros(d.index, sz(at.part_cap) * 4);
      at.part = d_part.as<float>();
      cu::qsa_attention(at, nullptr);
      for (i64 t = 0; t < T; ++t) n_selected_blocks += static_cast<i64>(sel[sz(t)].size()) / P;
      // Telemetry taps (frame version 2): entropy per head, selection shares
      // by distance, rows read from the block in host memory.
      auto d_ent = zeros(d.index, sz(T * H) * 2), d_share = zeros(d.index, sz(T * 4) * 2),
           d_hrows = zeros(d.index, sz(T) * 4);
      cu::qsa_entropy(at, d_ent.as<std::uint16_t>(), H, nullptr);
      cu::QsaSelTap tap;
      tap.sel = d_sel.as<int>();
      tap.n_sel = d_nsel.as<int>();
      tap.T = T;
      tap.p0 = p0;
      tap.max_sel = max_sel;
      tap.P = P;
      tap.kv = kvr;
      tap.host_lo = static_cast<const unsigned char*>(host_blk_dev);
      tap.host_hi = tap.host_lo + blk_bytes;
      tap.share = d_share.as<std::uint16_t>();
      tap.share_stride = 4;
      tap.host_rows = d_hrows.as<std::uint32_t>();
      tap.host_stride = 1;
      cu::qsa_select_tap(tap, nullptr);
      {
        const auto got_ent = download<std::uint16_t>(d_ent, sz(T * H));
        const auto got_share = download<std::uint16_t>(d_share, sz(T * 4));
        const auto got_hrows = download<std::uint32_t>(d_hrows, sz(T));
        for (i64 t = 0; t < T; ++t) {
          const i64 p = p0 + t;
          for (int h = 0; h < H; ++h)
            EXPECT_NEAR(from_f16(got_ent[sz(t * H + h)]), ent[sz(t * H + h)], 2e-3 + 1e-3 * ent[sz(t * H + h)])
                << d.name << " entropy t " << t << " h " << h;
          const auto& cells = sel[sz(t)];
          const i64 n_blocks = (static_cast<i64>(cells.size()) - (p % P + 1)) / P;
          EXPECT_EQ(from_f16(got_share[sz(t * 4)]), n_blocks > 0 ? 1.0f : 0.0f) << d.name << " share t " << t;
          for (int b = 1; b < 4; ++b) EXPECT_EQ(got_share[sz(t * 4 + b)], 0) << d.name << " share t " << t;
          const auto in_host = std::count_if(cells.begin(), cells.end(), [&](int c) { return (c >> shift) == 2; });
          EXPECT_EQ(got_hrows[sz(t)], static_cast<std::uint32_t>(in_host)) << d.name << " host rows t " << t;
        }
      }

      const std::string tag = d.name + " p0 " + std::to_string(p0);
      expect_close(download<float>(d_q, q.size()), q, 1e-5, tag + " q");
      auto d_back = zeros(d.index, sz((p0 + T) * 2 * KV) * 4);
      cu::kv_load(kvr, 0, p0 + T, d_back.as<float>(), nullptr);
      const auto back = download<float>(d_back, sz((p0 + T) * 2 * KV));
      const auto got_pool = download<std::uint16_t>(d_pool, pool.size());
      int k_diff = 0, pool_diff = 0;
      for (i64 pp = 0; pp < p0 + T; ++pp)
        for (i64 i = 0; i < KV; ++i)
          k_diff += std::fabs(back[sz(pp * 2 * KV + i)] - from_f16(kc[sz(pp * KV + i)])) > 1e-3f;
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
    // Selection statistics: one count per selected block (incomplete
    // blocks excluded), all at distance < 4K.
    const auto counts = download<int>(d_counts, sz(n_kv_blocks));
    const auto dist = download<unsigned long long>(d_dist, 4);
    EXPECT_EQ(std::accumulate(counts.begin(), counts.end(), i64{0}), n_selected_blocks) << d.name;
    EXPECT_EQ(static_cast<i64>(dist[0]), n_selected_blocks) << d.name;
    EXPECT_EQ(dist[1] + dist[2] + dist[3], 0u) << d.name;
  }
}

// The `256k` and `1m` cache formats: NVFP4 K/V rows with a per-head-row
// scale, FP8 pooled indexer keys with a per-key scale. Quantisation error
// within the formats' steps; attention over NVFP4 rows equals attention over
// the rows they decode to; FP8 keys within E4M3's precision of FP16 ones.
// Selection at depth: about 70K pooled keys drawn from 16 vectors (so
// exact score ties are common), n_top 512, against a CPU selection with the
// same arithmetic: the n_top best, ties to the lower block, in block order.
TEST(Qwen4Cuda, IndexerSelectsAtScale) {
  const int IH = 4, I = 128, P = 4, n_top = 512;
  const i64 T = 3, p0 = 280000, max_sel = n_top * P + P - 1;
  const i64 n_blocks = (p0 + T) / P;
  std::mt19937 rng(11);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<std::vector<std::uint16_t>> protos(16, std::vector<std::uint16_t>(I));
  for (auto& v : protos)
    for (auto& x : v) x = to_f16(nd(rng));
  std::vector<std::uint16_t> pool(sz(n_blocks * I));
  for (i64 b = 0; b < n_blocks; ++b) {
    const auto& v = protos[rng() % 16];
    std::copy(v.begin(), v.end(), pool.begin() + b * I);
  }
  std::vector<float> iq(sz(T * IH * I));
  for (auto& x : iq) x = nd(rng);
  for (const auto& d : devices()) {
    cu::DeviceGuard g(d.index);
    const auto d_pool = upload(d.index, pool), d_iq = upload(d.index, iq);
    auto d_sel = zeros(d.index, sz(T * max_sel) * 4), d_nsel = zeros(d.index, sz(T) * 4);
    auto d_scores = zeros(d.index, sz(2 * n_blocks) * 4);
    auto d_counts = zeros(d.index, sz(n_blocks) * 4);
    auto d_dist = zeros(d.index, 4 * 8);
    cu::IdxSelect is;
    is.iq = d_iq.as<float>();
    is.pool = d_pool.data();
    is.T = T;
    is.p0 = p0;
    is.IH = IH, is.I = I, is.P = P, is.n_top = n_top;
    is.sel = d_sel.as<int>();
    is.n_sel = d_nsel.as<int>();
    is.max_sel = max_sel;
    is.scores = d_scores.as<float>();
    is.score_cap = 2 * n_blocks;  // two launches
    is.counts = d_counts.as<int>();
    is.count_shift = 2;
    is.dist = d_dist.as<unsigned long long>();
    cu::idx_select(is, nullptr);
    const auto got = download<int>(d_sel, sz(T * max_sel));
    const auto got_n = download<int>(d_nsel, sz(T));
    const auto counts = download<int>(d_counts, sz(n_blocks));
    const auto dist = download<unsigned long long>(d_dist, 4);
    long n_ties = 0;
    for (i64 t = 0; t < T; ++t) {
      const i64 pos = p0 + t, n_vis = (pos + 1) / P;
      const float w = 1.0f / std::sqrt(static_cast<float>(I));
      std::vector<float> sc(sz(n_vis));
      for (i64 b = 0; b < n_vis; ++b) {
        float s = 0.0f;
        for (int h = 0; h < IH; ++h) {
          float dd = 0.0f;
          for (int i = 0; i < I; ++i)
            dd = std::fma(iq[sz((t * IH + h) * I + i)], from_f16(pool[sz(b * I + i)]), dd);
          s += w * std::max(dd * 1.0f, 0.0f);
        }
        sc[sz(b)] = s;
      }
      std::vector<i64> order(sz(n_vis));
      std::iota(order.begin(), order.end(), 0);
      std::stable_sort(order.begin(), order.end(), [&](i64 a, i64 b) { return sc[sz(a)] > sc[sz(b)]; });
      const float thr = sc[sz(order[n_top - 1])];
      n_ties += std::count(sc.begin(), sc.end(), thr);
      std::vector<i64> take(order.begin(), order.begin() + n_top);
      std::sort(take.begin(), take.end());
      std::vector<int> want;
      for (i64 b : take)
        for (int j = 0; j < P; ++j) want.push_back(static_cast<int>(b * P + j));
      for (i64 pp = n_vis * P; pp <= pos; ++pp) want.push_back(static_cast<int>(pp));
      ASSERT_EQ(got_n[sz(t)], static_cast<int>(want.size())) << d.name << " query " << t;
      const std::vector<int> g_t(got.begin() + t * max_sel, got.begin() + t * max_sel + got_n[sz(t)]);
      EXPECT_EQ(g_t, want) << d.name << " query " << t;
    }
    EXPECT_GT(n_ties, 3 * 16) << "the threshold should fall in a tie";
    EXPECT_EQ(std::accumulate(counts.begin(), counts.end(), 0L), T * n_top);
    EXPECT_EQ(dist[0] + dist[1] + dist[2] + dist[3], static_cast<unsigned long long>(T * n_top));
  }
}

// Prefill-sized selection over FP8 keys (tensor-core scores): the scores
// match an exact CPU computation to 1e-5 of the row's maximum, and every
// selected block scores at least as well as every block left out, up to
// that tolerance.
TEST(Qwen4Cuda, IndexerTensorCoreScores) {
  for (const i64 p0 : {i64{20000}, i64{300000}}) {
  const int IH = 4, I = 128, P = 4, n_top = 512;
  const i64 T = 40, max_sel = n_top * P + P - 1;
  const i64 n_blocks = (p0 + T) / P;
  auto e4m3 = [](std::uint8_t x) {
    const int sgn = x >> 7, e = (x >> 3) & 15, m = x & 7;
    const double v = e == 0 ? std::ldexp(double(m), -9) : std::ldexp(1.0 + double(m) / 8.0, e - 7);
    return sgn ? -v : v;
  };
  std::mt19937 rng(17);
  std::vector<std::uint8_t> pool(sz(n_blocks) * 132);
  for (i64 b = 0; b < n_blocks; ++b) {
    for (int i = 0; i < I; ++i) {
      auto v = static_cast<std::uint8_t>(rng() & 0xF7u);  // exponents up to 14: no NaN
      pool[sz(b * 132 + i)] = v;
    }
    const float scale = 0.01f * (1.0f + static_cast<float>(rng() % 100) / 100.0f);
    std::memcpy(&pool[sz(b * 132 + I)], &scale, 4);
  }
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> iq(sz(T * IH * I));
  for (auto& x : iq) x = nd(rng);
  for (const auto& d : devices()) {
    cu::DeviceGuard g(d.index);
    const auto d_pool = upload(d.index, pool), d_iq = upload(d.index, iq);
    auto d_sel = zeros(d.index, sz(T * max_sel) * 4), d_nsel = zeros(d.index, sz(T) * 4);
    auto d_scores = zeros(d.index, sz(T * n_blocks) * 4);
    cu::IdxSelect is;
    is.iq = d_iq.as<float>();
    is.pool = d_pool.data();
    is.fmt = cu::IdxFormat::FP8;
    is.T = T;
    is.p0 = p0;
    is.IH = IH, is.I = I, is.P = P, is.n_top = n_top;
    is.sel = d_sel.as<int>();
    is.n_sel = d_nsel.as<int>();
    is.max_sel = max_sel;
    is.scores = d_scores.as<float>();
    is.score_cap = T * n_blocks;  // one group of 40: the tensor-core path
    cu::idx_select(is, nullptr);
    const auto sc = download<float>(d_scores, sz(T * n_blocks));
    const auto got = download<int>(d_sel, sz(T * max_sel));
    const auto got_n = download<int>(d_nsel, sz(T));
    double worst = 0;
    for (i64 t = 0; t < T; ++t) {
      const i64 pos = p0 + t, n_vis = (pos + 1) / P;
      std::vector<double> ref(sz(n_vis));
      double mx = 0;
      for (i64 b = 0; b < n_vis; ++b) {
        float ks;
        std::memcpy(&ks, &pool[sz(b * 132 + I)], 4);
        double s = 0;
        for (int h = 0; h < IH; ++h) {
          double dd = 0;
          for (int i = 0; i < I; ++i) dd += double{iq[sz((t * IH + h) * I + i)]} * e4m3(pool[sz(b * 132 + i)]);
          s += std::max(dd * ks, 0.0) / std::sqrt(double{I});
        }
        ref[sz(b)] = s;
        mx = std::max(mx, s);
      }
      for (i64 b = 0; b < n_vis; ++b)
        worst = std::max(worst, std::fabs(sc[sz(t * n_blocks + b)] - ref[sz(b)]) / mx);
      ASSERT_EQ(got_n[sz(t)], n_top * P + static_cast<int>(pos + 1 - n_vis * P));
      std::vector<char> taken(sz(n_vis), 0);
      for (int j = 0; j < n_top; ++j) taken[sz(got[sz(t * max_sel + j * P)] / P)] = 1;
      double min_in = 1e300, max_out = -1e300;
      for (i64 b = 0; b < n_vis; ++b) (taken[sz(b)] ? min_in : max_out) = taken[sz(b)] ? std::min(min_in, ref[sz(b)]) : std::max(max_out, ref[sz(b)]);
      EXPECT_GE(min_in, max_out - 1e-5 * mx) << d.name << " query " << t;
    }
    std::printf("%s: tensor-core scores, max error / row max %.2e\n", d.name.c_str(), worst);
    EXPECT_LT(worst, 1e-5);

    // Decode-sized groups (up to 8 queries): coalesced scores with the
    // histogram selection; the same selection property, and the histogram
    // left zeroed for the next call.
    const std::size_t hist_bytes = 8 * cu::idx_hist_bytes(n_blocks);
    auto d_hist = zeros(d.index, hist_bytes);
    for (const i64 nq : {i64{1}, i64{8}}) {
      cu::IdxSelect ds = is;
      ds.T = nq;
      ds.p0 = p0 + T - nq;
      ds.iq = d_iq.as<float>() + (T - nq) * IH * I;
      ds.hist = static_cast<unsigned*>(d_hist.data());
      ds.hist_queries = 8;
      ds.hist_max_blocks = n_blocks;
      cu::idx_select(ds, nullptr);
      const auto sel = download<int>(d_sel, sz(nq * max_sel));
      const auto nsel2 = download<int>(d_nsel, sz(nq));
      const auto sc2 = download<float>(d_scores, sz(nq * n_blocks));
      double worst2 = 0;
      for (i64 tq = 0; tq < nq; ++tq) {
        const i64 t = T - nq + tq, pos = p0 + t, n_vis = (pos + 1) / P;
        std::vector<double> ref(sz(n_vis));
        double mx = 0;
        for (i64 b = 0; b < n_vis; ++b) {
          float ks;
          std::memcpy(&ks, &pool[sz(b * 132 + I)], 4);
          double sum = 0;
          for (int h = 0; h < IH; ++h) {
            double dd = 0;
            for (int i = 0; i < I; ++i) dd += double{iq[sz((t * IH + h) * I + i)]} * e4m3(pool[sz(b * 132 + i)]);
            sum += std::max(dd * ks, 0.0) / std::sqrt(double{I});
          }
          ref[sz(b)] = sum;
          mx = std::max(mx, sum);
        }
        // The stride of this call: blocks visible to its last query.
        const i64 stride2 = (p0 + T) / P;
        for (i64 b = 0; b < n_vis; ++b)
          worst2 = std::max(worst2, std::fabs(sc2[sz(tq * stride2 + b)] - ref[sz(b)]) / mx);
        const i64 tail = pos + 1 - n_vis * P;
        ASSERT_EQ(nsel2[sz(tq)], n_top * P + static_cast<int>(tail));
        for (i64 j = 0; j < tail; ++j) ASSERT_EQ(sel[sz(tq * max_sel + n_top * P + j)], static_cast<int>(n_vis * P + j));
        std::vector<char> taken(sz(n_vis), 0);
        int prev = -1;
        for (int j = 0; j < n_top; ++j) {
          const int r = sel[sz(tq * max_sel + j * P)];
          ASSERT_GT(r, prev) << "blocks out of order";
          prev = r;
          for (int jj = 1; jj < P; ++jj) ASSERT_EQ(sel[sz(tq * max_sel + j * P + jj)], r + jj);
          ASSERT_EQ(r % P, 0);
          ASSERT_FALSE(taken[sz(r / P)]) << "block selected twice";
          taken[sz(r / P)] = 1;
        }
        double min_in = 1e300, max_out = -1e300;
        for (i64 b = 0; b < n_vis; ++b)
          (taken[sz(b)] ? min_in : max_out) = taken[sz(b)] ? std::min(min_in, ref[sz(b)]) : std::max(max_out, ref[sz(b)]);
        EXPECT_GE(min_in, max_out - 1e-5 * mx) << d.name << " decode query " << t;
      }
      EXPECT_LT(worst2, 1e-5);
      for (int qq = 0; qq < 8; ++qq) {
        const auto h = download<unsigned>(d_hist, hist_bytes / 4);
        const auto* hq = h.data() + sz(qq) * (cu::idx_hist_bytes(n_blocks) / 4);
        EXPECT_TRUE(std::all_of(hq, hq + cu::idx_hist_bins, [](unsigned x) { return x == 0; })) << "histogram not cleared";
      }
      std::printf("%s: %lld decode queries, scores max error / row max %.2e\n", d.name.c_str(),
                  static_cast<long long>(nq), worst2);
    }
    // All keys equal: the threshold bin overflows the candidate buffer and
    // the selection falls back to the full radix; ties go to earlier blocks.
    {
      std::vector<std::uint8_t> flat(pool.size());
      for (i64 b = 0; b < n_blocks; ++b) std::memcpy(&flat[sz(b * 132)], &pool[0], 132);
      const auto d_flat = upload(d.index, flat);
      cu::IdxSelect ds = is;
      ds.pool = d_flat.data();
      ds.T = 1;
      ds.p0 = p0 + T - 1;
      ds.iq = d_iq.as<float>() + (T - 1) * IH * I;
      ds.hist = static_cast<unsigned*>(d_hist.data());
      ds.hist_queries = 8;
      ds.hist_max_blocks = n_blocks;
      cu::idx_select(ds, nullptr);
      const auto sel = download<int>(d_sel, sz(max_sel));
      for (int j = 0; j < n_top; ++j) ASSERT_EQ(sel[sz(j * P)], j * P) << d.name << " tie order";
      const auto h = download<unsigned>(d_hist, cu::idx_hist_bytes(n_blocks) / 4);
      EXPECT_TRUE(std::all_of(h.begin(), h.begin() + cu::idx_hist_bins, [](unsigned x) { return x == 0; }));
    }
  }
  }
}

// Prefill attention on tensor cores (Qwen4's 8 query heads per KV head,
// head size 256) against the scalar kernel, query by query, for each row
// format: equal to 1e-5 of the output's scale. Selections of 2,051 rows,
// short ones (empty splits) and rows of very different magnitudes.
TEST(Qwen4Cuda, QsaTensorCoreMatchesScalar) {
  const int HKV = 2, D = 256, H = 16, shift = 8;
  const i64 KV = HKV * D, n_rows = 12 * 256, T = 32, max_sel = 2051;
  std::mt19937 rng(41);
  std::vector<float> k(sz(n_rows * KV)), v(sz(n_rows * KV));
  std::uniform_real_distribution<float> lg(-2.0f, 1.0f);
  for (i64 r = 0; r < n_rows; ++r) {
    const float mk = std::pow(10.0f, lg(rng)), mv = std::pow(10.0f, lg(rng));
    for (i64 i = 0; i < KV; ++i) {
      k[sz(r * KV + i)] = randn(rng, 1, mk)[0];
      v[sz(r * KV + i)] = randn(rng, 1, mv)[0];
    }
  }
  k[sz(100 * KV + 7)] = 300.0f;
  std::fill(v.begin() + 200 * KV, v.begin() + 201 * KV, 0.0f);
  std::vector<int> sel(sz(T * max_sel), 0), nsel(sz(T));
  for (i64 t = 0; t < T; ++t) {
    const int n = t == 3 ? 5 : t == 4 ? 64 : t == 5 ? 65 : static_cast<int>(max_sel - (t % 3) * 700);
    nsel[sz(t)] = n;
    std::vector<int> all(sz(n_rows));
    std::iota(all.begin(), all.end(), 0);
    std::shuffle(all.begin(), all.end(), rng);
    std::sort(all.begin(), all.begin() + n);
    for (int j = 0; j < n; ++j) sel[sz(t * max_sel + j)] = all[sz(j)];
  }
  const auto qf = randn(rng, sz(T * H * 2 * D));
  std::vector<float> q(sz(T * H * D));
  for (i64 t = 0; t < T; ++t)
    for (int h = 0; h < H; ++h)
      for (int i = 0; i < D; ++i) q[sz((t * H + h) * D + i)] = qf[sz((t * H + h) * 2 * D + i)] * 0.1f;
  for (const auto& d : devices()) {
    cu::DeviceGuard g(d.index);
    for (const auto fmt : {cu::KvFormat::F16, cu::KvFormat::Q8, cu::KvFormat::NVFP4}) {
      const std::string fname = fmt == cu::KvFormat::F16 ? "F16" : fmt == cu::KvFormat::Q8 ? "Q8" : "NVFP4";
      cu::KvRows kvr = cu::kv_rows(nullptr, shift, fmt, HKV, D);
      const i64 n_blocks = n_rows >> shift;
      auto mem = zeros(d.index, sz(n_blocks) * (kvr.row_bytes() << shift));
      std::vector<void*> table;
      for (i64 b = 0; b < n_blocks; ++b) table.push_back(static_cast<std::byte*>(mem.data()) + sz(b) * (kvr.row_bytes() << shift));
      std::reverse(table.begin(), table.end());  // blocks need not be contiguous in order
      const auto d_table = upload(d.index, table);
      kvr.blocks = d_table.as<void* const>();
      const auto d_k = upload(d.index, k), d_v = upload(d.index, v);
      cu::kv_store(d_k.as<float>(), d_v.as<float>(), KV, n_rows, 0, kvr, nullptr);
      const auto d_q = upload(d.index, q), d_qf = upload(d.index, qf), d_sel = upload(d.index, sel),
                 d_nsel = upload(d.index, nsel);
      auto d_out = zeros(d.index, sz(T * H * D) * 4), d_ref = zeros(d.index, sz(T * H * D) * 4);
      cu::QsaAttn at;
      at.kv = kvr;
      at.max_sel = max_sel;
      at.H = H;
      at.part_cap = T * cu::qsa_part_floats(max_sel, H, D);
      auto d_part = zeros(d.index, sz(at.part_cap) * 4);
      at.part = d_part.as<float>();
      // Tensor cores: all 32 queries.
      at.q = d_q.as<float>();
      at.qf = d_qf.as<float>();
      at.sel = d_sel.as<int>();
      at.n_sel = d_nsel.as<int>();
      at.T = T;
      at.out = d_out.as<float>();
      cu::qsa_attention(at, nullptr);
      // Scalar: one query at a time.
      for (i64 t = 0; t < T; ++t) {
        cu::QsaAttn a1 = at;
        a1.q = d_q.as<float>() + t * H * D;
        a1.qf = d_qf.as<float>() + t * H * 2 * D;
        a1.sel = d_sel.as<int>() + t * max_sel;
        a1.n_sel = d_nsel.as<int>() + t;
        a1.T = 1;
        a1.out = d_ref.as<float>() + t * H * D;
        cu::qsa_attention(a1, nullptr);
      }
      const auto got = download<float>(d_out, sz(T * H * D)), ref = download<float>(d_ref, sz(T * H * D));
      double worst = 0;
      for (i64 t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
          double mx = 0, err = 0;
          for (int i = 0; i < D; ++i) {
            const auto o = sz((t * H + h) * D + i);
            mx = std::max(mx, std::fabs(double{ref[o]}));
            err = std::max(err, std::fabs(double{got[o]} - ref[o]));
          }
          if (mx > 0) worst = std::max(worst, err / mx);
        }
      }
      std::printf("%s: %s tensor-core attention, max error / head max %.2e\n", d.name.c_str(), fname.c_str(), worst);
      EXPECT_LT(worst, 1e-5) << d.name << " " << fname;
    }
  }
}

TEST(Qwen4Cuda, QsaCacheFormats) {
  auto e4m3 = [](std::uint8_t x) {
    const int sgn = x >> 7, e = (x >> 3) & 15, m = x & 7;
    const float v = e == 0 ? std::ldexp(static_cast<float>(m), -9) : std::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - 7);
    return sgn ? -v : v;
  };
  for (const auto& d : devices()) {
    cu::DeviceGuard g(d.index);
    std::mt19937 rng(29);
    const int HKV = 2, D = 256, H = 4, P = 4, I = 128;
    const i64 KV = HKV * D, T = 37;
    // Rows of very different magnitudes, one all zero, one with an outlier.
    std::vector<float> k(sz(T * KV)), v(sz(T * KV));
    std::uniform_real_distribution<float> lg(-3.0f, 2.0f);
    for (i64 t = 0; t < T; ++t) {
      const float mk = std::pow(10.0f, lg(rng)), mv = std::pow(10.0f, lg(rng));
      for (i64 i = 0; i < KV; ++i) {
        k[sz(t * KV + i)] = randn(rng, 1, mk)[0];
        v[sz(t * KV + i)] = randn(rng, 1, mv)[0];
      }
    }
    std::fill(v.begin() + 5 * KV, v.begin() + 6 * KV, 0.0f);
    k[sz(7 * KV + 3)] = 1e4f;
    for (const auto fmt : {cu::KvFormat::NVFP4, cu::KvFormat::Q8}) {
      const bool fp4 = fmt == cu::KvFormat::NVFP4;
      const std::string fname = fp4 ? "NVFP4" : "Q8";
      cu::KvRows kvr = cu::kv_rows(nullptr, 6, fmt, HKV, D);
      // 2 x 2 heads x (4 + 4 x 36), or x (8 x 2 + 256)
      EXPECT_EQ(kvr.row_bytes(), fp4 ? 592u : 1088u);
      auto mem = zeros(d.index, kvr.row_bytes() << kvr.block_shift);
      const std::vector<void*> table{mem.data()};
      const auto d_table = upload(d.index, table);
      kvr.blocks = d_table.as<void* const>();
      const auto d_k = upload(d.index, k), d_v = upload(d.index, v);
      cu::kv_store(d_k.as<float>(), d_v.as<float>(), KV, T, 0, kvr, nullptr);
      auto d_back = zeros(d.index, sz(T * 2 * KV) * 4);
      cu::kv_load(kvr, 0, T, d_back.as<float>(), nullptr);
      const auto back = download<float>(d_back, sz(T * 2 * KV));
      double worst_rel = 0;
      for (i64 t = 0; t < T; ++t) {
        for (int kvi = 0; kvi < 2; ++kvi) {
          const auto& src = kvi ? v : k;
          for (int h = 0; h < HKV; ++h) {
            double err2 = 0, ref2 = 0;
            const int SB = fp4 ? 16 : 32;
            for (int sb = 0; sb < D / SB; ++sb) {
              float amax = 0;
              for (int j = 0; j < SB; ++j) amax = std::max(amax, std::fabs(src[sz(t * KV + h * D + sb * SB + j)]));
              for (int j = 0; j < SB; ++j) {
                const i64 i = h * D + sb * SB + j;
                const float x = src[sz(t * KV + i)], y = back[sz((t * 2 + kvi) * KV + i)];
                // NVFP4: half the largest E2M1 gap (4 to 6) at a scale within
                // 1/16 of amax / 6. Q8: half a step of amax / 127 (FP16 scale).
                const float bound = fp4 ? amax / 6.0f * 1.07f : amax / 127.0f * 0.5f * 1.002f;
                ASSERT_LE(std::fabs(x - y), bound + 1e-30f) << d.name << " " << fname << " t " << t << " i " << i;
                err2 += double{x - y} * (x - y);
                ref2 += double{x} * x;
              }
            }
            if (ref2 > 0) worst_rel = std::max(worst_rel, std::sqrt(err2 / ref2));
            if (ref2 == 0) {
              EXPECT_EQ(err2, 0.0);
            }
          }
        }
      }
      std::printf("%s: %s worst relative row error %.4f\n", d.name.c_str(), fname.c_str(), worst_rel);
        EXPECT_LT(worst_rel, fp4 ? 0.2 : 0.01);

      // Attention over every row (n_top covers all blocks) against the decoded rows.
      const auto qf = randn(rng, sz(T * H * 2 * D));
      std::vector<float> q(sz(T * H * D));
      for (i64 t = 0; t < T; ++t)
        for (int h = 0; h < H; ++h)
          for (int i = 0; i < D; ++i) q[sz((t * H + h) * D + i)] = qf[sz((t * H + h) * 2 * D + i)] * 0.05f;
      const i64 max_sel = T + P;
      std::vector<int> sel(sz(T * max_sel)), nsel(sz(T));
      for (i64 t = 0; t < T; ++t) {
        nsel[sz(t)] = static_cast<int>(t + 1);
        for (i64 j = 0; j <= t; ++j) sel[sz(t * max_sel + j)] = static_cast<int>(j);
      }
      const auto d_q = upload(d.index, q), d_qf = upload(d.index, qf), d_sel = upload(d.index, sel),
                 d_nsel = upload(d.index, nsel);
      auto d_out = zeros(d.index, sz(T * H * D) * 4);
      cu::QsaAttn at;
      at.q = d_q.as<float>();
      at.qf = d_qf.as<float>();
      at.kv = kvr;
      at.sel = d_sel.as<int>();
      at.n_sel = d_nsel.as<int>();
      at.T = T;
      at.max_sel = max_sel;
      at.H = H;
      at.out = d_out.as<float>();
      at.part_cap = T * cu::qsa_part_floats(max_sel, H, D);
      auto d_part = zeros(d.index, sz(at.part_cap) * 4);
      at.part = d_part.as<float>();
      cu::qsa_attention(at, nullptr);
      std::vector<float> ref(sz(T * H * D));
      for (i64 t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
          const int gk = h / (H / HKV);
          std::vector<double> w(sz(t + 1));
          double mx = -1e300;
          for (i64 j = 0; j <= t; ++j) {
            double dd = 0;
            for (int i = 0; i < D; ++i) dd += double{q[sz((t * H + h) * D + i)]} * back[sz(j * 2 * KV + gk * D + i)];
            w[sz(j)] = dd / std::sqrt(double{D});
            mx = std::max(mx, w[sz(j)]);
          }
          double sum = 0;
          for (auto& x : w) sum += (x = std::exp(x - mx));
          for (int i = 0; i < D; ++i) {
            double acc = 0;
            for (i64 j = 0; j <= t; ++j) acc += back[sz((j * 2 + 1) * KV + gk * D + i)] * w[sz(j)] / sum;
            ref[sz((t * H + h) * D + i)] = static_cast<float>(acc * sigmoid(qf[sz((t * H + h) * 2 * D + D + i)]));
          }
        }
      }
      expect_close(download<float>(d_out, ref.size()), ref, 1e-4, d.name + " " + fname + " attention");
    }

    // FP8 pooled keys against FP16 ones.
    const i64 NB = 9;
    const auto raw = randn(rng, sz(NB * P * I));
    const auto kn = randn(rng, sz(I), 0.2f, 1.0f);
    const auto d_raw = upload(d.index, raw), d_kn = upload(d.index, kn);
    auto p16 = zeros(d.index, sz(NB) * cu::idx_key_bytes(cu::IdxFormat::F16, I));
    auto p8 = zeros(d.index, sz(NB) * cu::idx_key_bytes(cu::IdxFormat::FP8, I));
    EXPECT_EQ(cu::idx_key_bytes(cu::IdxFormat::FP8, I), 132u);
    const cu::RopeParams rp{64, std::pow(1e7f, -2.0f / 64)};
    cu::idx_pool(d_raw.as<float>(), 0, 0, NB, P, I, d_kn.as<float>(), 1e-6f, rp, cu::IdxFormat::F16, p16.data(), nullptr);
    cu::idx_pool(d_raw.as<float>(), 0, 0, NB, P, I, d_kn.as<float>(), 1e-6f, rp, cu::IdxFormat::FP8, p8.data(), nullptr);
    const auto h16 = download<std::uint16_t>(p16, sz(NB * I));
    const auto h8 = download<std::uint8_t>(p8, sz(NB) * 132);
    for (i64 b = 0; b < NB; ++b) {
      float ks;
      std::memcpy(&ks, h8.data() + b * 132 + I, 4);
      float amax = 0;
      for (int i = 0; i < I; ++i) amax = std::max(amax, std::fabs(from_f16(h16[sz(b * I + i)])));
      for (int i = 0; i < I; ++i) {
        const float a = from_f16(h16[sz(b * I + i)]), c = e4m3(h8[sz(b * 132 + i)]) * ks;
        ASSERT_LE(std::fabs(a - c), std::max(std::fabs(a) / 16.0f, amax * 0.002f) + 1e-3f * std::fabs(a))
            << d.name << " block " << b << " i " << i;
      }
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

// Per-expert placement (Q3): an expert pointer table addresses each expert
// wherever it lives (another device buffer, mapped host memory); a null entry
// gives zero rows. Every expert kernel (mat-vec, grouped mat-vec, tiled and
// tensor-core GEMM) matches the stacked call bit for bit.
TEST(Qwen4Cuda, ExpertPointerTables) {
  for (const auto& d : devices()) {
    cu::DeviceGuard g(d.index);
    for (const GgmlType t : {GgmlType::Q4_K, GgmlType::F32}) {
      std::mt19937 rng(23);
      const i64 K = 512, N = 96, NE = 16, KU = 8;
      const std::size_t rb = cpu::row_bytes(t, K), eb = rb * sz(N);
      std::vector<std::uint8_t> wb(eb * sz(NE));
      std::uniform_int_distribution<int> byte(0, 255);
      for (auto& b : wb) b = static_cast<std::uint8_t>(byte(rng));
      if (t == GgmlType::Q4_K) {
        auto* b = reinterpret_cast<cpu::BlockQ4_K*>(wb.data());
        for (std::size_t i = 0; i < wb.size() / sizeof(cpu::BlockQ4_K); ++i) {
          b[i].d = to_f16(0.001f);
          b[i].dmin = to_f16(0.0005f);
        }
      } else {
        auto v = randn(rng, wb.size() / 4, 0.05f);
        std::memcpy(wb.data(), v.data(), wb.size());
      }
      // Expert e's copy sits at slot (NE - 1 - e) of a second buffer; experts
      // 3 and 11 are null; expert 5 is read from mapped host memory.
      std::vector<std::uint8_t> perm(wb.size());
      for (i64 e = 0; e < NE; ++e)
        std::memcpy(perm.data() + sz(NE - 1 - e) * eb, wb.data() + sz(e) * eb, eb);
      const auto d_w = upload(d.index, wb), d_perm = upload(d.index, perm);
      cu::PinnedBuffer host(eb);
      std::memcpy(host.data(), wb.data() + 5 * eb, eb);
      void* host_dev = nullptr;
      DOLI_CUDA_CHECK(cudaHostGetDevicePointer(&host_dev, host.data(), 0));
      std::vector<const void*> table(sz(NE));
      for (i64 e = 0; e < NE; ++e) table[sz(e)] = static_cast<const char*>(d_perm.data()) + sz(NE - 1 - e) * eb;
      table[3] = table[11] = nullptr;
      table[5] = host_dev;
      const auto d_table = upload(d.index, table);
      cu::Weight w;
      w.type = t;
      w.n_in = K;
      w.n_out = N;
      w.row_stride = rb;
      w.data = d_w.data();
      w.expert_stride = eb;
      w.split_x = true;
      cu::Weight wt = w;
      wt.data = nullptr;
      wt.expert_ptr = d_table.as<const void*>();
      // 1 token: mat-vec; 8: grouped; 40 (320 rows): tiled / tensor cores.
      for (const i64 T : {i64{1}, i64{8}, i64{40}}) {
        const auto x = randn(rng, sz(T * K));
        std::vector<int> sel(sz(T * KU));
        for (i64 tt = 0; tt < T; ++tt)
          for (i64 k = 0; k < KU; ++k) sel[sz(tt * KU + k)] = static_cast<int>((tt * 5 + 2 * k) % NE);
        const auto d_x = upload(d.index, x);
        const auto d_sel = upload(d.index, sel);
        const int tiles = cu::moe_max_tiles(static_cast<int>(T * KU), static_cast<int>(NE));
        auto i32 = [&](i64 n) { return zeros(d.index, sz(n) * 4); };
        auto b_se = i32(T * KU), b_xr = i32(T * KU), b_pp = i32(T * KU), b_off = i32(NE),
             b_cnt = i32(NE), b_te = i32(tiles), b_tr = i32(tiles), b_nt = i32(1);
        cu::MoeSortOut so{b_se.as<int>(),  b_xr.as<int>(), b_pp.as<int>(), b_off.as<int>(),
                          b_cnt.as<int>(), b_te.as<int>(), b_tr.as<int>(), b_nt.as<int>()};
        cu::moe_sort(d_sel.as<int>(), T, static_cast<int>(KU), static_cast<int>(NE), so, nullptr);
        const auto rows = cu::moe_rows(so, T, static_cast<int>(KU), static_cast<int>(NE));
        auto y0 = zeros(d.index, sz(T * KU * N) * 4);
        cu::DeviceBuffer y1(d.index, sz(T * KU * N) * 4);
        DOLI_CUDA_CHECK(cudaMemset(y1.data(), 0x7f, y1.size()));  // poison: null rows must be written
        cu::mat_mul_experts(w, d_x.as<float>(), K, rows, y0.as<float>(), N, nullptr);
        cu::mat_mul_experts(wt, d_x.as<float>(), K, rows, y1.as<float>(), N, nullptr);
        const auto a = download<float>(y0, sz(T * KU * N));
        const auto b = download<float>(y1, sz(T * KU * N));
        const auto se = download<int>(b_se, sz(T * KU));
        int bad = 0;
        for (i64 i = 0; i < T * KU; ++i) {
          const int e = se[sz(i)];
          for (i64 n = 0; n < N; ++n) {
            const float want = (e == 3 || e == 11) ? 0.0f : a[sz(i * N + n)];
            if (std::memcmp(&want, &b[sz(i * N + n)], 4) != 0 && ++bad <= 3)
              ADD_FAILURE() << d.name << " T " << T << " row " << i << " expert " << e << ": "
                            << b[sz(i * N + n)] << " vs " << want;
          }
        }
      }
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
    std::printf("%s: worst likely %.3f, worst plausible %.3f, mean plausible %.3f, flips %d\n", what.c_str(),
                worst_likely, worst_plausible, sum_plausible / std::max(steps, 1), flips);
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

  // An engine on the given cards (pipeline order), `64k` mode sized for the
  // test, cold experts on the CPU unless `cold` says otherwise; budget_mib
  // caps each card (0: measured).
  static std::unique_ptr<q4::Engine> engine(std::vector<int> devs, q4::ColdPath cold = q4::ColdPath::kT3,
                                            std::vector<std::size_t> budget_mib = {}, int ubatch = 512,
                                            q4::CpuExperts::Precision t3 = q4::CpuExperts::Precision::kF32) {
    q4::Engine::Options eo;
    eo.mode = "64k";
    eo.max_ctx = kCtx;
    eo.ubatch = ubatch;
    eo.devices = std::move(devs);
    eo.cold = cold;
    eo.t2_min_tokens = 0;  // every cold expert on the CPU (T3), not the automatic share
    eo.t3_precision = t3;
    if (const char* v = std::getenv("DOLI_TEST_T3")) {  // f32 (default) | q8x3 | q8x2 | q8
      const std::string p = v;
      eo.t3_precision = p == "q8x3"   ? q4::CpuExperts::Precision::kQ8x3
                        : p == "q8"   ? q4::CpuExperts::Precision::kQ8
                        : p == "q8x2" ? q4::CpuExperts::Precision::kQ8x2
                                      : q4::CpuExperts::Precision::kF32;
    }
    for (auto b : budget_mib) eo.budgets.push_back(b << 20);
    return std::make_unique<q4::Engine>(*model_, eo);
  }

  static inline doli::gguf::GgufFile* file_ = nullptr;
  static inline q4::Model* model_ = nullptr;
  static inline cpu::ThreadPool* pool_ = nullptr;
  static inline std::vector<std::int32_t> prompt_, forced_;
  static inline std::vector<std::vector<double>> ref_;
};

}  // namespace

// Prompt and teacher-forced steps on each card against the CPU reference:
// the reduced configuration, cold experts on the CPU (T3).
// T3 precision on real experts: the quantized multi-level paths against
// the f32 path (weights decoded to f32 rows), per layer type.
TEST_F(Qwen4CudaModel, CpuExpertPrecision) {
  const auto& hp = model_->hp;
  cpu::ThreadPool pool(8);
  const i64 E = hp.n_embd, T = 4, KU = hp.n_expert_used;
  std::mt19937 rng(5);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> h(sz(T * E));
  for (auto& v : h) v = nd(rng);
  std::vector<int> sel(sz(T * KU));
  std::vector<float> wsel(sz(T * KU), 1.0f / static_cast<float>(KU));
  for (i64 i = 0; i < T * KU; ++i) sel[sz(i)] = static_cast<int>((i * 37 + 11) % hp.n_expert);
  for (int il : {0, 20, 39}) {
    const auto& L = model_->layers[sz(il)];
    q4::HostExperts x;
    x.gate = L.gate_exps, x.up = L.up_exps, x.down = L.down_exps;
    auto ptrs = [&](const cpu::Weight& w, std::vector<const std::byte*>& p) {
      p.resize(sz(hp.n_expert));
      for (int e = 0; e < hp.n_expert; ++e) p[sz(e)] = w.data + sz(e) * sz(w.n_out) * w.row_stride;
    };
    ptrs(L.gate_exps, x.gate_p);
    ptrs(L.up_exps, x.up_p);
    ptrs(L.down_exps, x.down_p);
    std::vector<float> ref(sz(T * E));
    {
      q4::CpuExperts c;
      c.precision = q4::CpuExperts::Precision::kF32;
      c.apply(pool, hp, x, h.data(), T, sel.data(), wsel.data(), ref.data());
    }
    for (auto pr : {q4::CpuExperts::Precision::kQ8, q4::CpuExperts::Precision::kQ8x2,
                    q4::CpuExperts::Precision::kQ8x3}) {
      q4::CpuExperts c;
      c.precision = pr;
      std::vector<float> got(sz(T * E));
      c.apply(pool, hp, x, h.data(), T, sel.data(), wsel.data(), got.data());
      double err = 0, mag = 0;
      for (std::size_t i = 0; i < got.size(); ++i) {
        err = std::max(err, static_cast<double>(std::fabs(got[i] - ref[i])));
        mag = std::max(mag, static_cast<double>(std::fabs(ref[i])));
      }
      std::printf("layer %d precision %d: max error / max %.3e\n", il, static_cast<int>(pr), err / mag);
      if (pr == q4::CpuExperts::Precision::kQ8x3) {
        EXPECT_LT(err / mag, 1e-5) << "layer " << il;
      }
    }
  }
}

TEST_F(Qwen4CudaModel, MatchesCpuReferenceOnEachCard) {
  for (const auto& d : devices()) {
    const auto en = engine({d.index});
    EXPECT_GT(en->plan().host_experts, 0) << d.name << ": expected a reduced configuration";
    auto& s = en->session();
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

// Image rows with M-RoPE positions (Q6): the rope and pooled-key kernels
// read the per-slot positions; each card agrees with the CPU reference.
TEST_F(Qwen4CudaModel, ImageRowsMatchCpuReference) {
  const auto& hp = model_->hp;
  const i64 E = hp.n_embd, at = 5, gw = 8, n_img = 48;
  std::vector<std::int32_t> seq(prompt_.begin(), prompt_.begin() + at);
  seq.insert(seq.end(), n_img, 248056);  // <|image_pad|>
  seq.insert(seq.end(), prompt_.begin() + at, prompt_.end());
  std::vector<float> img(sz(n_img * E));
  std::mt19937 rng(11);
  std::normal_distribution<float> nd(0.0f, 0.03f);
  for (auto& v : img) v = nd(rng);
  const doli::graph::Session::InputRows rows[] = {{at, n_img, img.data(), static_cast<int>(gw)}};
  auto run_img = [&](doli::graph::Session& s, bool grid) {
    doli::graph::Session::InputRows r = rows[0];
    if (!grid) r.grid_w = 0;
    std::vector<std::vector<double>> out;
    auto l = s.decode_with_rows(seq, std::span(&r, 1));
    for (std::size_t i = 0; i < forced_.size(); ++i) {
      out.push_back(log_softmax(l.data(), l.size()));
      l = s.decode(std::span<const std::int32_t>(&forced_[i], 1));
    }
    return out;
  };
  q4::CpuSession::Options so;
  so.max_ctx = kCtx;
  q4::CpuSession ref(*model_, *pool_, so);
  const auto want = run_img(ref, true);
  for (const auto& d : devices()) {
    const auto en = engine({d.index});
    auto& s = en->session();
    const auto got = run_img(s, true);
    Bands b;
    for (std::size_t i = 0; i < got.size(); ++i) b.add(want[i], got[i]);
    b.expect_within(d.name + " with an image");
    // The grid matters: sequential positions give other log-probs.
    s.reset();
    const auto flat = run_img(s, false);
    double moved = 0;
    for (std::size_t i = 0; i < flat.size(); ++i)
      for (std::size_t k = 0; k < flat[i].size(); ++k)
        if (want[i][k] >= -5.0) moved = std::max(moved, std::fabs(flat[i][k] - got[i][k]));
    std::printf("%s: largest change from the grid %.3f\n", d.name.c_str(), moved);
    EXPECT_GT(moved, 0.05);
    // reset() forgets the image.
    s.reset();
    EXPECT_EQ(run(s).size(), ref_.size());
  }
}

// Both cards as a pipeline (Titan V first, 3080 Ti with the head), against
// the CPU reference; steps through step() agree with decode().
TEST_F(Qwen4CudaModel, DualMatchesCpuReference) {
  if (devices().size() < 2) GTEST_SKIP() << "needs two cards";
  const auto en = engine({});
  ASSERT_EQ(en->n_stages(), 2u);
  std::printf("plan %s\n", en->plan().to_json().c_str());
  auto& s = en->session();
  const auto got = run(s);
  Bands b;
  for (std::size_t i = 0; i < got.size(); ++i) b.add(ref_[i], got[i]);
  b.expect_within("dual");
  // step(): the top-k of the same distributions.
  s.reset();
  s.decode(std::span<const std::int32_t>(prompt_.data(), prompt_.size() - 1));
  auto top = s.step(prompt_.back(), 8);
  for (std::size_t i = 0; i < 4; ++i) {
    const auto& ref = got[i];
    const auto best = static_cast<std::size_t>(std::max_element(ref.begin(), ref.end()) - ref.begin());
    EXPECT_EQ(static_cast<std::size_t>(top.ids[0]), best) << "step " << i;
    EXPECT_NEAR(top.logprobs[0], ref[best], 1e-4) << "step " << i;
    top = s.step(forced_[i], 8);
  }
}

// Prefill in chunks of 5 (the mat-vec path) agrees with one chunk (the
// tensor-core path) within the bands.
TEST_F(Qwen4CudaModel, ChunkingAgrees) {
  const auto d = devices().front();
  std::vector<std::vector<double>> a, b;
  {
    const auto en = engine({d.index});
    a = run(en->session());
  }
  {
    const auto en = engine({d.index}, q4::ColdPath::kT3, {}, 5);
    b = run(en->session());
  }
  Bands bands;
  for (std::size_t i = 0; i < a.size(); ++i) bands.add(a[i], b[i]);
  bands.expect_within(d.name);
}

// Experts read across PCIe (T2) give the same bits wherever they live: a
// smaller budget moves more experts to host memory.
TEST_F(Qwen4CudaModel, ExpertSpillIsExact) {
  const auto d = devices().front();
  std::vector<std::vector<double>> a, b;
  int host_a = 0, host_b = 0;
  {
    const auto en = engine({d.index}, q4::ColdPath::kT2);
    host_a = en->plan().host_experts;
    a = run(en->session());
  }
  {
    const auto en = engine({d.index}, q4::ColdPath::kT2, {6144});
    host_b = en->plan().host_experts;
    b = run(en->session());
  }
  EXPECT_GT(host_b, host_a);
  EXPECT_EQ(a, b);
}

// Spill under a reduced budget (Q3 exit criterion): with 6 GiB, about two
// thirds of the experts run on the CPU (T3), still within the bands of the
// CPU reference.
TEST_F(Qwen4CudaModel, ReducedBudgetWithinBands) {
  const auto d = devices().front();
  const auto en = engine({d.index}, q4::ColdPath::kT3, {6144});
  std::printf("%s: %d experts on the CPU\n", d.name.c_str(), en->plan().host_experts);
  EXPECT_GT(en->plan().host_experts, 5000);
  const auto got = run(en->session());
  Bands b;
  for (std::size_t i = 0; i < got.size(); ++i) b.add(ref_[i], got[i]);
  b.expect_within(d.name + " 6 GiB");
}

// `1m` mode's host-side rows (6.4): with the VRAM row budget cut to a few
// blocks per layer, blocks roll out to host memory, are read from there and
// promoted back; the output is bit-identical to the all-VRAM run.
TEST_F(Qwen4CudaModel, HostKvIsExact) {
  const auto d = devices().front();
  q4::Engine::Options eo;
  eo.mode = "1m";
  eo.max_ctx = 8192;
  eo.ubatch = 256;
  eo.devices = {d.index};
  // A copy whose indexer keeps 16 blocks (64 rows) instead of 512: with
  // the real 512, every one of the 26 storage blocks is selected on every
  // pass and nothing could be promoted. Both runs use the same copy.
  q4::Model narrow = *model_;
  narrow.hp.idx_top_k = 64;
  q4::Engine en(narrow, eo);
  std::vector<std::int32_t> prompt;
  while (prompt.size() < 6500) prompt.insert(prompt.end(), prompt_.begin(), prompt_.end());
  auto run_long = [&](q4::CudaSession& s) {
    std::vector<std::vector<float>> out;
    out.push_back(s.decode(prompt));
    for (std::size_t i = 0; i < 12; ++i)
      out.push_back(s.decode(std::span<const std::int32_t>(&forced_[i % forced_.size()], 1)));
    return out;
  };
  ASSERT_EQ(en.session().host_blocks_in_use(), 0);
  const auto all_vram = run_long(en.session());
  EXPECT_EQ(en.session().host_blocks_in_use(), 0);
  auto so = en.session_options();
  so.mode.vram_rows = 1536;  // 6 blocks of 256 per layer, of 26
  q4::CudaSession small(en.stages(), so);
  EXPECT_EQ(small.vram_blocks(), 6);
  const auto rolled = run_long(small);
  const auto st = small.take_stats();
  std::printf("%s: %lld host blocks, %llu rolled out, %llu promoted, %llu host rows read, %llu staged\n",
              d.name.c_str(), static_cast<long long>(small.host_blocks_in_use()), st.rolled_out, st.promoted,
              st.host_rows_read, st.staged_rows);
  EXPECT_GT(small.host_blocks_in_use(), 0);
  EXPECT_GT(st.host_rows_read, 0u);
  EXPECT_GT(st.promoted, 0u);
  EXPECT_GT(st.staged_rows, 0u);
  ASSERT_EQ(rolled.size(), all_vram.size());
  for (std::size_t i = 0; i < rolled.size(); ++i) EXPECT_TRUE(rolled[i] == all_vram[i]) << "pass " << i;
}
