#pragma once

// CUDA kernels for the Inkling 2 forward pass (spec 5.2). Every function is
// asynchronous on the given stream; pointers are device pointers (or mapped
// pinned host memory, which kernels read across PCIe). Shapes are row-major
// [rows][cols] with explicit row strides in elements.
//
// Each kernel has a unit test against the CPU reference (test_cuda_kernels).

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "gguf/ggml_types.h"

namespace doli::cuda {

using i64 = std::int64_t;

// A weight matrix in ggml layout (n_out rows of n_in values). For stacked
// expert tensors, expert e starts at data + e * expert_stride bytes.
struct Weight {
  gguf::GgmlType type = gguf::GgmlType::F32;
  i64 n_in = 0;
  i64 n_out = 0;
  std::size_t row_stride = 0;
  const void* data = nullptr;
  std::size_t expert_stride = 0;
};

// True for the weight types the matmul kernels decode.
bool supports(gguf::GgmlType type) noexcept;

// y[t][r] = sum_k w[r][k] * x[t][k], t < n_tok. Mat-vec kernel for
// n_tok <= 8, tiled kernel above. x_stride % 4 == 0 and 16-byte aligned x.
void mat_mul(const Weight& w, const float* x, i64 n_tok, i64 x_stride, float* y, i64 y_stride,
             cudaStream_t s);

// MoE routing in expert-sorted order (see moe_sort). Row i of the sorted list
// uses expert sorted_expert[i] and input row x_rows[i] (or i if x_rows is null).
// The batched path walks a list of row tiles (kMoeTileRows rows of one expert).
inline constexpr int kMoeTileRows = 64;
inline int moe_max_tiles(int n_rows, int n_expert) { return n_rows / kMoeTileRows + n_expert; }

struct MoeRows {
  const int* sorted_expert = nullptr;  // [n_rows]
  const int* x_rows = nullptr;         // [n_rows] or null
  const int* offsets = nullptr;        // [n_expert] first sorted row of each expert
  const int* counts = nullptr;         // [n_expert]
  const int* tile_expert = nullptr;    // [moe_max_tiles] expert of each row tile
  const int* tile_row = nullptr;       // [moe_max_tiles] first row of the tile within its expert
  const int* n_tiles = nullptr;        // [1]
  int n_rows = 0;                      // T * n_expert_used
  int n_expert = 0;
};

// y[i] = W[sorted_expert[i]] x[x_rows[i]] for every sorted row i.
void mat_mul_experts(const Weight& stacked, const float* x, i64 x_stride, const MoeRows& rows,
                     float* y, i64 y_stride, cudaStream_t s);

// y = x / sqrt(mean(x^2) + eps) [* w] per row; in place allowed.
void rms_norm(const float* x, i64 x_stride, const float* w, float* y, i64 y_stride, i64 rows, i64 n,
              float eps, cudaStream_t s);

// Depth mixing: out[t][q] = sum_s softmax_s(states[s][t] . query[q] / sqrt(E)) states[s][t].
inline constexpr int kMaxMixStates = 12;
struct MixStates {
  const float* p[kMaxMixStates] = {};
  int n = 0;
};
void depth_mix(const MixStates& states, i64 T, i64 E, const float* query, int n_q, float* out,
               cudaStream_t s);

// Loop controller update: cur = cur - tanh(forget) cur + tanh(gain) msg.
void control_update(float* cur, i64 cur_stride, const float* msg, i64 msg_stride, const float* gain,
                    const float* forget, i64 T, i64 E, cudaStream_t s);

// Causal short convolution with residual, in place on x [T][C]; `state` is
// [C][K-1] (oldest first) and is updated. `dyn` ([T][n_heads][K]) adds taps.
void short_conv(float* x, i64 C, i64 T, const float* w, int K, const float* dyn, int n_heads,
                float* state, cudaStream_t s);

// Per-head transforms before attention (positions p0 .. p0+T-1):
// Q *= q_clip, L2-clip to qk_clip; K L2-clip; V RMS-norm; R *= rel_clip,
// L2-clip to rel_clip_t; on global layers Q and R are scaled by tau(pos).
struct PrepParams {
  float* q = nullptr;  // [T][H*D]
  float* k = nullptr;  // [T][Hkv*D]
  float* v = nullptr;
  float* r = nullptr;  // [T][H*n_rel]
  const float* q_clip = nullptr;
  const float* rel_clip = nullptr;
  i64 T = 0, p0 = 0;
  const i64* p0_dev = nullptr;  // if set, the position is read here (graph replay)
  int H = 0, Hkv = 0, D = 0, n_rel = 0;
  float qk_clip = 0, rel_clip_t = 0, rms_eps = 0;
  bool global = false;
  float log_scale_alpha = 0, log_scale_floor = 1;
};
void attn_prep(const PrepParams& p, cudaStream_t s);

// KV row formats. Q8_0 rows hold the n int8 values first and then n/32 FP16
// scales (Doli's own layout: ggml's Q8_0 quantization, same size as Q8_0
// blocks, but 16-byte aligned value loads).
enum class KvType { F16, Q8_0 };
std::size_t kv_row_bytes(KvType t, i64 n);

// A K or V cache of `cap` rows (positions modulo cap) stored in fixed blocks
// of block_rows rows. Each block may live in device memory or in mapped
// pinned host memory (KV spill, tier T2); kernels read either directly.
// `k` and `v` are device arrays of ceil(cap / block_rows) block pointers.
struct KvBlocks {
  void* const* k = nullptr;
  void* const* v = nullptr;
  int block_rows = 0;
  i64 cap = 0;
  KvType type = KvType::F16;
};

// Writes K and V rows for positions p0.. (ring index (p0 + t) % cap).
// With p0_dev set, p0 is read from device memory instead.
void kv_store(const float* k, const float* v, i64 T, i64 n, const KvBlocks& cache, i64 p0,
              cudaStream_t s, const i64* p0_dev = nullptr);

struct AttnParams {
  const float* q = nullptr;      // [T][H*D], after attn_prep
  const float* r = nullptr;      // [T][H*n_rel]
  const float* sinks = nullptr;  // [T][H]
  KvBlocks kv;
  bool swa = false;
  i64 n_swa = 0;
  i64 extent = 0;                   // relative-bias rows; farther keys use the zero row
  const float* rel_bias = nullptr;  // [extent][n_rel]
  i64 T = 0, p0 = 0;
  // Graph replay: the position is read from p0_dev and the key range is split
  // for max_keys keys, so the launch shape does not depend on the position.
  const i64* p0_dev = nullptr;
  i64 max_keys = 0;
  int H = 0, Hkv = 0, D = 0, n_rel = 0;
  float* out = nullptr;      // [T][H*D]
  float* partial = nullptr;  // scratch, attention_scratch_floats()
  std::size_t partial_floats = 0;
};
// Scratch needed for a chunk of T tokens attending to at most n_keys keys.
std::size_t attention_scratch_floats(i64 T, int H, int D, i64 n_keys);
void attention(const AttnParams& p, cudaStream_t s);

// x[i] *= sigmoid(gate[i]).
void sigmoid_gate(float* x, const float* gate, i64 n, cudaStream_t s);
// out = a + b (out may alias either).
void add(const float* a, const float* b, float* out, i64 n, cudaStream_t s);
// x = cap * tanh(x / cap).
void softcap(float* x, i64 n, float cap, cudaStream_t s);

// The k largest of n logits (ids, highest first, lowest id on ties) and their
// log-probabilities under softmax over all n. k <= kMaxTopK.
inline constexpr int kMaxTopK = 32;
void top_k_logprobs(const float* logits, i64 n, int k, int* ids, float* logprobs, cudaStream_t s);

// Router: sigmoid probabilities, top-k on prob + bias (lowest index on
// ties), weights prob / (sum + 1e-20) * scale. sel/wsel are [T][k].
void router_topk(const float* logits, const float* bias, i64 T, int n_expert, int k, float scale,
                 int* sel, float* wsel, cudaStream_t s);

// Groups the T*k (token, slot) pairs by expert, in pair order within each
// expert. Fills the MoeRows arrays plus pos_of_pair[p] = sorted row of pair p.
struct MoeSortOut {
  int* sorted_expert = nullptr;  // [T*k]
  int* x_rows = nullptr;         // [T*k]
  int* pos_of_pair = nullptr;    // [T*k]
  int* offsets = nullptr;        // [n_expert]
  int* counts = nullptr;         // [n_expert]
  int* tile_expert = nullptr;    // [moe_max_tiles]
  int* tile_row = nullptr;       // [moe_max_tiles]
  int* n_tiles = nullptr;        // [1]
};
void moe_sort(const int* sel, i64 T, int k, int n_expert, const MoeSortOut& out, cudaStream_t s);
// The MoeRows view of a moe_sort result.
MoeRows moe_rows(const MoeSortOut& o, i64 T, int k, int n_expert);

// SITU activation on fused gate/up rows [n][2 FF] -> [n][FF], with the
// per-expert scale (scale may be null).
void situ(const float* gu, i64 n, i64 FF, const int* sorted_expert, const float* scale, float beta,
          float linear_beta, float* act, cudaStream_t s);

// out[t] = sum_k y[pos_of_pair[t*k+j]] * wsel[t*k+j] * down_scale[sel] (k order).
void moe_combine(const float* y_sorted, const int* pos_of_pair, const int* sel, const float* wsel,
                 const float* down_scale, i64 T, int k, i64 E, float* out, cudaStream_t s);

}  // namespace doli::cuda
