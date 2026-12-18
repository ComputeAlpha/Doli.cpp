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
// write_state false: the history is read but not advanced (speculative
// verify; the kept tokens are applied later).
void gdn_conv(const float* x, i64 x_stride, i64 T, i64 C, const float* w, int K, float* state,
              float* out, cudaStream_t s, bool write_state = true);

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
// write_state false: the state is read but left as it was (verify).
void gdn_recurrence(const float* conv, i64 C, const float* ba, i64 T, int hk, int hv, int D,
                    const float* dt_bias, const float* a, float* state, float* o, cudaStream_t s,
                    bool write_state = true);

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
  // M-RoPE positions by slot ([slot][3]: time, height, width; device or
  // mapped host memory), with the pairs per axis (ggml's interleaved
  // sections: pair i takes axis i % 3 while i < 3 * sections[axis]). Null:
  // a slot's position is the slot on every axis (text only).
  const int* pos = nullptr;
  int sections[4] = {0, 0, 0, 0};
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

// QSA cache formats (spec qwen4 3.2, 6.4).
//   K/V rows: F16, or NVFP4: per head row of D values an f32 scale, then
//     D / 64 ggml NVFP4 blocks (UE4M3 scale per 16 values, E2M1 values);
//     value = row scale * UE4M3 * E2M1. The row scale keeps every sub-block
//     scale in UE4M3's normal range whatever the row's magnitude.
//     Or Q8: per head row D / 32 FP16 scales (amax / 127 of each 32 values),
//     then D int8 values (Q8_0's information, laid out for aligned reads).
//   Pooled indexer keys: F16, or FP8 E4M3 values followed by an f32 scale.
enum class KvFormat { F16, NVFP4, Q8 };
enum class IdxFormat { F16, FP8 };
std::size_t kv_head_bytes(KvFormat f, int D);
std::size_t idx_key_bytes(IdxFormat f, int I);

// One QSA layer's K/V rows: position p's K row (Hkv heads), then its V row,
// at blocks[p >> block_shift] + (p & (2^block_shift - 1)) * row_bytes. A
// block pointer may be device or mapped host memory (`1m` mode rolls blocks
// out to host RAM, 6.4); the bytes are the same wherever a block lives.
struct KvRows {
  void* const* blocks = nullptr;  // device array of block pointers
  int block_shift = 8;
  KvFormat fmt = KvFormat::F16;
  int Hkv = 0, D = 0;
  std::size_t head_bytes = 0;  // kv_head_bytes(fmt, D)
  std::size_t half = 0;        // bytes of one K (or V) row: Hkv * head_bytes
  std::size_t row_bytes() const noexcept { return 2 * half; }
};
KvRows kv_rows(void* const* blocks, int block_shift, KvFormat fmt, int Hkv, int D);

// Staged host selections (`1m` prefill, Q4): the distinct row groups (P rows,
// one indexer block) that a chunk's queries select from host-memory blocks
// are gathered once into VRAM, and the selections are rewritten to virtual
// rows: rows from virt_row on resolve, through block-table entries past the
// real blocks, into the stage. Up to cap_groups groups are staged; the rest
// stay host reads. The attention reads the same bytes, so its output is
// unchanged.
struct KvStage {
  int* slot = nullptr;   // [groups of the context] stage slot, -1 when not staged (kept so between calls)
  int* list = nullptr;   // [list_cap] groups claimed, in slot order
  int* count = nullptr;  // [1] groups claimed (zero between calls)
  unsigned long long* total = nullptr;  // [2] running totals: groups staged, groups beyond the cap
  unsigned char* buf = nullptr;  // cap_groups * P rows
  int cap_groups = 0;
  std::int64_t virt_row = 0;     // first virtual row (real blocks << block_shift)
  const unsigned char* host_lo = nullptr;  // the layer's host blocks
  const unsigned char* host_hi = nullptr;
};
// Rewrites sel[T][max_sel] (n_sel[t] rows each) in place.
void kv_stage(const KvStage& st, const KvRows& kv, int* sel, const int* n_sel, std::int64_t T,
              std::int64_t max_sel, int P, cudaStream_t s);

// Stores T positions p0.. of K and V ([T][Hkv*D] f32, rows `stride` apart).
void kv_store(const float* k, const float* v, i64 stride, i64 T, i64 p0, const KvRows& kv,
              cudaStream_t s);
// Reads positions back as f32 [n][2][Hkv*D] (K then V), for tests and dumps.
void kv_load(const KvRows& kv, i64 p0, i64 n, float* out, cudaStream_t s);

// Pooled indexer keys of blocks [b0, b1): the mean of the block's P raw keys
// (f32 rows, raw row r holding position raw_p0 + r, each value rounded to
// FP16 first as the reference caches them), RMS-normed with k_norm,
// rotated to position b * P, stored in `fmt` at pool + b * idx_key_bytes.
void idx_pool(const float* raw, i64 raw_p0, i64 b0, i64 b1, int P, int I, const float* k_norm,
              float eps, const RopeParams& rope, IdxFormat fmt, void* pool, cudaStream_t s);

// Row selection for queries at p0 + t: the blocks complete at the query's
// position (b with b * P + P - 1 <= p), all of them when there are at most
// n_top, else the n_top best by sum_h relu(iq[t][h] . pool[b]) / sqrt(I)
// (ties to the lower block), in increasing order; each block contributes its
// P rows, then the query's own incomplete block p - p % P .. p.
// sel: [T][max_sel] row positions, n_sel: [T]. scores: scratch of
// score_cap floats; queries are scored in groups that fit it. Scores are
// summed in dimension order (F16 keys: the CPU reference's arithmetic);
// with FP8 keys, groups of 16 or more queries are scored on tensor cores
// (queries split into two FP16 parts, f32 accumulation: equal to about
// 1e-6 relative, so near-equal blocks may rank differently).
// Optional statistics (integer atomics; they never change the result):
// counts[(b * P) >> count_shift] += 1 per selected block, and
// dist[i] += 1 per selected block at distance (p - b * P) below 4K, 32K,
// 256K and beyond (spec qwen4 12).
struct IdxSelect {
  const float* iq = nullptr;  // [T][IH][I], prepared
  const void* pool = nullptr;
  IdxFormat fmt = IdxFormat::F16;
  i64 T = 0, p0 = 0;
  int IH = 0, I = 0, P = 0, n_top = 0;
  int* sel = nullptr;
  int* n_sel = nullptr;
  i64 max_sel = 0;  // n_top * P + P - 1
  float* scores = nullptr;
  i64 score_cap = 0;
  int* counts = nullptr;
  int count_shift = 0;
  unsigned long long* dist = nullptr;  // [4]
  // Optional (FP8 keys): [hist_queries][idx_hist_bins] zeroed counters. A
  // group of up to hist_queries queries is scored with a histogram and the
  // selection scans only the threshold bin's candidates; the counters are
  // left zeroed.
  unsigned* hist = nullptr;  // hist_queries x idx_hist_bytes(hist_max_blocks), zeroed
  int hist_queries = 0;
  i64 hist_max_blocks = 0;  // blocks the scratch is sized for (>= blocks visible)
};
inline constexpr int idx_hist_bins = 4096;
// Scratch bytes per query of the histogram selection (histogram, candidate
// list, per-chunk counts).
std::size_t idx_hist_bytes(i64 max_blocks);
void idx_select(const IdxSelect& p, cudaStream_t s);

// T3 fast lane (decode-sized calls): the MoE input and routing written
// straight into mapped host memory, then the request word set to seq; a
// host thread polls it, runs the CPU experts and sets the done word to seq.
// t3_wait_add spins until done reaches seq, then adds the host's result:
// out += h_out over n floats. Words are compared wrap-safe.
struct T3Mailbox {
  unsigned* req = nullptr;   // mapped host words: seq, layer, T (64-byte line)
  unsigned* done = nullptr;  // mapped host word, its own line
  float* h_cur = nullptr;    // [T][E]
  int* h_sel = nullptr;      // [T][KU]
  float* h_wsel = nullptr;   // [T][KU]
  float* h_out = nullptr;    // [T][E]
};
void t3_post(const T3Mailbox& mb, const float* cur, const int* sel, const float* wsel, i64 T, i64 E, int KU,
             int layer, unsigned seq, cudaStream_t s);
void t3_wait_add(const T3Mailbox& mb, float* out, i64 n, unsigned seq, cudaStream_t s);

// Attention of each query head over its selected rows, gated:
// out[t][h] = sigmoid(gate[t][h]) * sum_j softmax_j(q.k_j / sqrt(D)) v_j;
// head h reads kv head h / (H / Hkv); gate[t][h] = qf[t][h][D..2D).
// Split over the rows (flash-decoding): each CTA takes kQsaSplitRows of one
// query's selected rows for all the query heads of one KV head, so a row
// is decoded once for its H / Hkv heads; a second kernel merges the splits.
// part: scratch of part_cap floats (qsa_part_floats per query); queries
// run in groups that fit it.
inline constexpr int kQsaSplitRows = 64;
struct QsaAttn {
  const float* q = nullptr;   // [T][H][D]
  const float* qf = nullptr;  // [T][H][2D] (the gate half)
  KvRows kv;
  const int* sel = nullptr;
  const int* n_sel = nullptr;
  i64 T = 0, max_sel = 0;
  int H = 0;
  float* out = nullptr;  // [T][H][D]
  float* part = nullptr;
  i64 part_cap = 0;
};
inline i64 qsa_part_floats(i64 max_sel, int H, int D) {
  return static_cast<i64>(H) * ((max_sel + kQsaSplitRows - 1) / kQsaSplitRows) * (D + 2);
}
void qsa_attention(const QsaAttn& p, cudaStream_t s);

// Telemetry (frame version 2, Tier B): the entropy (nats, FP16) of each query
// head's attention weights over the rows qsa_attention reads (the selected
// blocks and the query's own block; Qwen4's QSA has no sink),
// out[t * out_stride + h]. Reads the same K rows again; results do not
// depend on it. Uses p.part as scratch (T * H * splits * 3 floats).
void qsa_entropy(const QsaAttn& p, std::uint16_t* out, i64 out_stride, cudaStream_t s);

// Telemetry of a selection (frame version 2), one query per row t at p0 + t:
//  - share (FP16, Tier B, may be null): share[t * share_stride + i] = the
//    share of the indexer-selected blocks at distance (p - first row of the
//    block) below 4K, 32K, 256K and beyond (the bins of IdxSelect::dist);
//    zeros when no block is selected. The query's own block is not counted.
//  - host_rows (Tier A, may be null): host_rows[t * host_stride] = selected
//    rows whose K/V block lives in [host_lo, host_hi) (`1m` mode).
struct QsaSelTap {
  const int* sel = nullptr;  // [T][max_sel] (idx_select)
  const int* n_sel = nullptr;
  i64 T = 0, p0 = 0, max_sel = 0;
  int P = 0;
  KvRows kv;
  const unsigned char* host_lo = nullptr;
  const unsigned char* host_hi = nullptr;
  std::uint16_t* share = nullptr;
  i64 share_stride = 0;
  std::uint32_t* host_rows = nullptr;
  i64 host_stride = 0;
};
void qsa_select_tap(const QsaSelTap& p, cudaStream_t s);

// ---------------------------------------------------------------------------
// MoE
// ---------------------------------------------------------------------------

// Softmax over n_expert logits, the k largest (lower index on ties),
// weights p / max(sum of the k, 6.103515625e-5). sel/wsel: [T][k].
// tap (telemetry, frame version 2, Tier A; may be null): row t writes
// ids[t * row_stride + j] and the weight as FP16 at gate[same] for j < k,
// the entropy (nats, FP16) of the softmax over all n_expert at
// entropy[t * entropy_stride], and how many of the k experts have
// resident[e] == 0 (not in VRAM) at cold[t * entropy_stride].
struct SoftmaxRouterTap {
  std::uint8_t* ids = nullptr;
  std::uint16_t* gate = nullptr;
  std::uint16_t* entropy = nullptr;
  std::uint8_t* cold = nullptr;
  const std::uint8_t* resident = nullptr;  // [n_expert]
  i64 row_stride = 0, entropy_stride = 0;
};
void router_softmax_topk(const float* logits, i64 T, int n_expert, int k, int* sel, float* wsel,
                         cudaStream_t s, const SoftmaxRouterTap* tap = nullptr);

// counts[ids[i]] += 1 for i < n (integer atomics; usage calibration).
void count_ids(const int* ids, i64 n, int* counts, cudaStream_t s);

// out[t] += y[t] * sigmoid(g[t * g_stride]) (shared expert and its gate).
// out[3][n_expert]: each of gate/up/down's table entry, or, where that is
// null (a cold expert) and counts[e] >= min_tokens, cold[k][e] (its mapped
// host address).
void expert_tables_t2(const void* const* gate, const void* const* up, const void* const* down,
                      const void* const* cold, const int* counts, int n_expert, int min_tokens, const void** out,
                      cudaStream_t s);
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
