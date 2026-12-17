#pragma once

// CUDA kernels for hybrid models (spec qwen4 5.2): hyper-connection residuals,
// Gated DeltaNet, sparse attention with a block indexer, softmax top-k MoE
// routing and the n-gram (PLE) path. Same conventions as kernels.h: every
// function is asynchronous on the given stream, pointers are device pointers
// (or mapped pinned host memory), rows are [rows][cols] with explicit strides.
//
// Each kernel has a unit test against the CPU reference
// (graph/qwen4/cpu_session.cpp; test_qwen4_cuda).

#include <cstdint>

#include <cuda_runtime.h>

#include "backend/cuda/kernels.h"

namespace doli::cuda {

// ---------------------------------------------------------------------------
// Hyper-connections (build_hc_mix / build_hc_combine)
// ---------------------------------------------------------------------------

// xn[t][s] = rms_norm(res[t][s]) * gamma[s] for hc streams of n values.
// res and xn: [T][hc * n].
void hc_norm(const float* res, const float* gamma, i64 T, int hc, i64 n, float eps, float* xn,
             cudaStream_t s);

// On the bottleneck output lo [T][n_lo] (n_lo = rank, or rank + hc with
// inject): lo *= 1 / hc; inject[t][j] = lo[t][rank + j] (if inject is set);
// silu on the first `rank` values.
void hc_lowrank(float* lo, i64 T, i64 n_lo, int rank, int hc, float* inject, cudaStream_t s);

// cur[t] = mean_s xn[t][s] * sigmoid(gate[t][s]). xn, gate: [T][hc * n].
void hc_mix_out(const float* xn, const float* gate, i64 T, int hc, i64 n, float* cur,
                cudaStream_t s);

// res[t][s] += 2 * sigmoid(inject[t][s]) * out[t]. res: [T][hc * n].
void hc_combine(float* res, const float* out, const float* inject, i64 T, int hc, i64 n,
                cudaStream_t s);

// res[t][s] = emb[t] for every stream.
void hc_broadcast(const float* emb, i64 T, int hc, i64 n, float* res, cudaStream_t s);

// ---------------------------------------------------------------------------
// Gated DeltaNet (build_layer_attn_linear)
// ---------------------------------------------------------------------------

// Causal depthwise convolution over [state; x] then SiLU:
// out[t][c] = silu(sum_k w[c][k] * win[t + k][c]), win = the K-1 values in
// `state` ([K-1][C], oldest first) followed by x[0..T) (x rows x_stride
// apart, channels 0..C). The state is updated to the last K-1 inputs.
void gdn_conv(const float* x, i64 x_stride, i64 T, i64 C, const float* w, int K, float* state,
              float* out, cudaStream_t s);

// L2 normalisation of n_heads heads of D values in each of T rows
// (stride apart): x * 1/sqrt(n) / sqrt(mean(x^2) + eps/n), as ggml computes it.
void l2_norm_heads(float* x, i64 stride, i64 T, int n_heads, int D, float eps, cudaStream_t s);

// The gated delta rule over T tokens, sequentially per value head.
// conv: [T][C] with q (hk heads), k (hk heads), v (hv heads) of D values,
// q and k already L2-normalised. ba: [T][2 hv] (beta logits, then alpha).
// Value head h reads q/k head h % hk. g = softplus(alpha + dt_bias) * a,
// S *= exp(g); delta = (v - S^T k) * sigmoid(beta); S += k delta^T;
// o = S^T q / sqrt(D). state: [hv][D][D] stored transposed
// (state[h][j][i] = S[i][j]). o: [T][hv * D].
void gdn_recurrence(const float* conv, i64 C, const float* ba, i64 T, int hk, int hv, int D,
                    const float* dt_bias, const float* a, float* state, float* o, cudaStream_t s);

// o[t][h] = rms_norm(o[t][h]) * norm * sigmoid(z[t][h]) per head of D values.
// z rows z_stride apart.
void gdn_gate_norm(float* o, const float* z, i64 z_stride, i64 T, int hv, int D, const float* norm,
                   float eps, cudaStream_t s);

// ---------------------------------------------------------------------------
// Sparse attention with a block indexer (build_layer_attn, QSA)
// ---------------------------------------------------------------------------

// Rotary embedding of text positions: the first n_rot dimensions of each
// head, NEOX pairs (i, i + n_rot/2), angle of pair i = p * theta_scale^i built
// by repeated float multiplication (ggml's interleaved M-RoPE with the same
// position on every axis).
struct RopeParams {
  int n_rot = 0;
  float theta_scale = 0;  // base^(-2 / n_rot), computed on the host
};

// Query/key preparation for positions p0 + t:
//   q[t][h] = rope(rms_norm(qf[t][h][0..D)) * q_norm)  (qf holds query and gate per head)
//   k[t][g] = rope(rms_norm(k[t][g]) * k_norm), in place
//   iq[t][h] = rope(rms_norm(iq[t][h]) * iq_norm), in place
struct QsaPrep {
  const float* qf = nullptr;  // [T][H][2D]
  float* q = nullptr;         // [T][H][D]
  float* k = nullptr;         // [T][Hkv][D]
  float* iq = nullptr;        // [T][IH][I]
  const float *q_norm = nullptr, *k_norm = nullptr, *iq_norm = nullptr;
  i64 T = 0, p0 = 0;
  int H = 0, Hkv = 0, D = 0, IH = 0, I = 0;
  float eps = 0;
  RopeParams rope;
};
void qsa_prep(const QsaPrep& p, cudaStream_t s);

// dst[(p0 + t) * n + i] = f16(src[t * src_stride + i]), T rows of n values.
void store_f16_rows(const float* src, i64 src_stride, i64 T, i64 n, std::uint16_t* dst, i64 p0,
                    cudaStream_t s);

// Pooled indexer keys of blocks [b0, b1): the mean of the block's P raw keys
// (FP16, [pos][I]), RMS-normed with k_norm, rotated to position b * P,
// stored FP16 at pool[b][I].
void idx_pool(const std::uint16_t* raw, i64 b0, i64 b1, int P, int I, const float* k_norm,
              float eps, const RopeParams& rope, std::uint16_t* pool, cudaStream_t s);

// Row selection for queries at p0 + t: the blocks complete at the query's
// position (b with b * P + P - 1 <= p), all of them when there are at most
// n_top, else the n_top best by sum_h relu(iq[t][h] . pool[b]) / sqrt(I)
// (ties to the lower block), in increasing order; each block contributes its
// P rows, then the query's own incomplete block p - p % P .. p.
// sel: [T][max_sel] row positions, n_sel: [T]. scores: scratch of
// T * max_blocks floats (max_blocks >= blocks visible to the last query).
struct IdxSelect {
  const float* iq = nullptr;             // [T][IH][I], prepared
  const std::uint16_t* pool = nullptr;   // [blocks][I]
  i64 T = 0, p0 = 0;
  int IH = 0, I = 0, P = 0, n_top = 0;
  int* sel = nullptr;
  int* n_sel = nullptr;
  i64 max_sel = 0;     // n_top * P + P - 1
  float* scores = nullptr;
  i64 max_blocks = 0;
};
void idx_select(const IdxSelect& p, cudaStream_t s);

// Attention of each query head over its selected rows, gated:
// out[t][h] = sigmoid(gate[t][h]) * sum_j softmax_j(q.k_j / sqrt(D)) v_j,
// k and v FP16 rows [pos][Hkv * D]; head h reads kv head h / (H / Hkv);
// gate[t][h] = qf[t][h][D..2D).
struct QsaAttn {
  const float* q = nullptr;   // [T][H][D]
  const float* qf = nullptr;  // [T][H][2D] (the gate half)
  const std::uint16_t* k = nullptr;
  const std::uint16_t* v = nullptr;
  const int* sel = nullptr;
  const int* n_sel = nullptr;
  i64 T = 0, max_sel = 0;
  int H = 0, Hkv = 0, D = 0;
  float* out = nullptr;  // [T][H][D]
};
void qsa_attention(const QsaAttn& p, cudaStream_t s);

// ---------------------------------------------------------------------------
// MoE
// ---------------------------------------------------------------------------

// Softmax over n_expert logits, the k largest (lower index on ties),
// weights p / max(sum of the k, 6.103515625e-5). sel/wsel: [T][k].
void router_softmax_topk(const float* logits, i64 T, int n_expert, int k, int* sel, float* wsel,
                         cudaStream_t s);

// out[t] += y[t] * sigmoid(g[t * g_stride]) (shared expert and its gate).
void add_sigmoid_gated(float* out, const float* y, const float* g, i64 g_stride, i64 T, i64 n,
                       cudaStream_t s);

// ---------------------------------------------------------------------------
// N-gram (PLE) path
// ---------------------------------------------------------------------------

// Per stream s of each token: kn = rms_norm(key[t][s]) * norm_key[s],
// qn = rms_norm(res[t][s]) * norm_query[s], sc = kn.qn / sqrt(n),
// g = sigmoid(sign(sc) sqrt(max(|sc|, 1e-6))), gated[t][s] = value[t] * g,
// conv_in[t][s] = rms_norm(gated[t][s]) * norm_conv[s].
// key, res, gated, conv_in: [T][hc * n]; value: [T][n].
void ple_gate(const float* key, const float* res, const float* value, const float* norm_key,
              const float* norm_query, const float* norm_conv, i64 T, int hc, i64 n, float eps,
              float* gated, float* conv_in, cudaStream_t s);

// Dilated causal convolution and residual add: with padded = [hist rows;
// conv_in rows] ([hist + T][W]),
// res[t][c] += gated[t][c] + silu(sum_k w[c][k] * padded[t + k * dil][c]).
void ple_conv(const float* padded, const float* w, int K, int dil, i64 T, i64 W,
              const float* gated, float* res, cudaStream_t s);

}  // namespace doli::cuda
