#pragma once

// Qwen4-35B-A3B on CUDA (spec qwen4 6, 7): a pipeline of one or two device
// stages. The first stage runs layers 0..split-1, the last the rest and the
// LM head; one hand-off per chunk (the 4 hyper-connection streams, 8,192
// values per token), staged through pinned host memory and ordered with
// events, so consecutive prefill chunks overlap across the two cards.
//
// Weights (CudaModel, one per stage): every tensor of the stage's layers is
// copied to device memory, except
//   - routed experts the plan leaves in host RAM (placement.h): copied to
//     pinned host memory; each layer addresses its experts through pointer
//     tables (cuda::Weight::expert_ptr). Cold experts run on the CPU (tier
//     T3: the session forks the MoE input to a host callback that runs
//     CpuExperts while the GPU runs the resident ones) or, with ColdPath::kT2,
//     are read by the kernels across PCIe;
//   - the token embedding and n-gram tables, which stay in the host mmap and
//     are gathered on the CPU (a handful of rows per token).
//
// QSA caches (spec 3.2, 6.4) per context mode: K/V rows FP16 or NVFP4 in
// blocks of 256 positions found through a block table; pooled indexer keys
// FP16 or FP8; only the raw indexer keys of the current incomplete block are
// kept. In `1m` mode a stage keeps a fixed number of row blocks per layer in
// VRAM and the rest in mapped pinned host memory, rolling out the least
// recently selected (KvBlocks in cuda_session.cpp); rows read from the host
// are the same bytes, so results do not depend on where a block lives.
//
// Activations f32, recurrent state f32.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "backend/cuda/buffer.h"
#include "backend/cuda/hybrid.h"
#include "backend/cuda/kernels.h"
#include "graph/decode_session.h"
#include "graph/qwen4/cpu_experts.h"
#include "graph/qwen4/cpu_session.h"
#include "graph/qwen4/model.h"

namespace doli::cpu {
class ThreadPool;
}

namespace doli::qwen4 {

// Context modes (spec 6.7).
struct ModeSpec {
  std::string name;
  std::int64_t max_ctx = 0;
  cuda::KvFormat kv = cuda::KvFormat::F16;
  cuda::IdxFormat idx = cuda::IdxFormat::F16;
  // Positions of K/V rows a stage keeps in VRAM per QSA layer (0: all).
  std::int64_t vram_rows = 0;
  static ModeSpec named(const std::string& name);  // 64k, 256k, 1m
};

enum class ColdPath { kT3, kT2 };

struct CudaLayer {
  bool recurrent = true;
  int cold_experts = 0;  // experts not in VRAM
  const float* hc_attn_norm = nullptr;
  const float* hc_ffn_norm = nullptr;
  cuda::Weight hc_attn_down_inject, hc_attn_up, hc_ffn_down_inject, hc_ffn_up;
  // GDN
  cuda::Weight qkv_gate, ssm_beta_alpha, ssm_out;
  const float* ssm_conv1d = nullptr;
  const float* ssm_dt_bias = nullptr;
  const float* ssm_a = nullptr;
  const float* ssm_norm = nullptr;
  // QSA
  cuda::Weight wq, wk, wv, wo, idx_q, idx_k;
  const float* q_norm = nullptr;
  const float* k_norm = nullptr;
  const float* idx_q_norm = nullptr;
  const float* idx_k_norm = nullptr;
  // N-gram path (ple_layer only)
  cuda::Weight ple_key, ple_value;
  const float* ple_norm_key = nullptr;
  const float* ple_norm_query = nullptr;
  const float* ple_norm_conv = nullptr;
  const float* ple_conv1d = nullptr;
  // MoE: routed experts through pointer tables; gate_inp_shexp as a one-row
  // F32 matrix.
  cuda::Weight gate_inp, gate_exps, up_exps, down_exps;
  cuda::Weight gate_inp_shexp, gate_shexp, up_shexp, down_shexp;
  HostExperts host;  // cold experts in pinned host memory (T3)
  // Device tables [3][n_expert] (gate, up, down): the mapped host address of
  // each cold expert, null for resident ones (prefill's T2 share).
  const void* const* cold_ptr = nullptr;
};

// The weights of one stage.
class CudaModel {
 public:
  struct Options {
    int device = 0;
    int l0 = 0, l1 = -1;  // layer range (l1 = -1: all)
    bool head = true;
    // [layer][expert] 1: in VRAM. Empty: every expert of the range.
    std::vector<std::vector<std::uint8_t>> resident;
    ColdPath cold = ColdPath::kT3;
    // Prefill GEMMs take the activations at about f32 precision
    // (cuda::Weight::split_x). Off: rounded to FP16, as for Inkling.
    bool split_activations = true;
    // The MTP block (head stage only; all its experts in VRAM). Must
    // outlive this object.
    const MtpWeights* mtp = nullptr;
  };
  // Copies the weights. `host` (and its GGUF file) must outlive this object.
  CudaModel(const Model& host, Options options);
  ~CudaModel();

  // Bytes of one routed expert (gate, up, down).
  static std::size_t expert_bytes(const Model& m);
  // Device bytes of layers [l0, l1) (and the head) apart from routed experts.
  static std::size_t fixed_bytes(const Model& m, int l0, int l1, bool head);
  // Device bytes of the MTP block.
  static std::size_t mtp_bytes(const Model& m, const MtpWeights& mtp);

  const Model& host;
  int device = 0;
  int l0 = 0, l1 = 0;
  bool head = true;
  ColdPath cold = ColdPath::kT3;
  std::vector<CudaLayer> layers;  // all n_layer; only [l0, l1) bound
  const float* out_hc_norm = nullptr;
  cuda::Weight out_hc_down, out_hc_up, output;
  // MTP block (spec 8.4): its layer (index n_layer), the input projection
  // and norms, and its own final mixer.
  bool has_mtp = false;
  CudaLayer mtp;
  cuda::Weight mtp_eh_proj, mtp_hc_head_down, mtp_hc_head_up;
  const float* mtp_enorm = nullptr;
  const float* mtp_hnorm = nullptr;
  const float* mtp_hc_head_norm = nullptr;
  bool split_activations = true;
  int cold_experts = 0;
  std::size_t device_bytes = 0;
  std::size_t host_bytes = 0;

 private:
  cuda::DeviceBuffer dev_;
  cuda::PinnedBuffer pinned_;
};

class CudaSession final : public graph::DecodeSession {
 public:
  struct Options {
    ModeSpec mode = ModeSpec::named("64k");
    std::int64_t max_ctx = 0;  // 0: the mode's
    int ubatch = 512;          // tokens per forward chunk
    // Workers for cold experts (T3); required when a stage has any.
    cpu::ThreadPool* t3_pool = nullptr;
    // T3 activation precision (CpuExperts::Precision).
    CpuExperts::Precision t3_precision = CpuExperts::Precision::kF32;
    // QSA selection statistics (spec 12) and, in `1m` mode, roll-out by
    // least recent selection: per-block selection counts.
    bool selection_stats = false;
    // Usage calibration: count each layer's routed experts, step() calls
    // (generated tokens) apart from decode() calls (prompt tokens).
    bool count_routing = false;
    // Decode-sized T3 calls through a polled mailbox instead of copies and a
    // host callback (spends one CPU core spinning while decoding).
    bool t3_lane = true;
    // Prefill (calls past the lane's size): cold experts routed to at least
    // this many of a chunk's tokens run on the GPU, reading their weights
    // from mapped host memory (T2), while the CPU (T3) takes the rest, so
    // the two finish a layer closer together. 0: all cold experts on the CPU.
    int t2_min_tokens = 0;
    // Run the MTP block (the head stage's model must have it): its cache
    // follows every committed token, and mtp_draft() proposes tokens.
    bool mtp = false;
    // Telemetry (spec qwen4 12): token frames of version 2 for the rows of
    // step() and verify() (prefill rows have none); capture starts on and
    // set_telemetry() switches it. Tier B on every tier_b_every-th token
    // (0: never); a verify chunk's rows all carry it.
    bool telemetry = false;
    int tier_b_every = 16;
  };
  // Longest verify() block (a draft of mtp::kMaxDraft plus the anchor).
  static constexpr int kVerifyMax = 8;
  // Same stages as CpuSession::Trace (data copied to the host and, for
  // "l_out", back after the hook).
  using Trace = CpuSession::Trace;

  // Stages in pipeline order (layer ranges contiguous from 0, the last with
  // the head). The models must outlive the session.
  CudaSession(std::vector<const CudaModel*> stages, Options options);
  // One stage.
  CudaSession(const CudaModel& model, Options options);
  ~CudaSession() override;

  // graph::Session
  std::vector<float> decode(std::span<const std::int32_t> tokens, bool all_logits = false) override;
  void reset() override;
  std::int64_t n_past() const noexcept override { return n_past_; }

  // graph::DecodeSession
  std::int64_t max_ctx() const noexcept override { return max_ctx_; }
  graph::TopK step(std::int32_t token, int k) override;
  std::vector<graph::TopK> verify(std::span<const std::int32_t> tokens, int k) override;
  void commit(int n_keep) override;
  // Rewind points and parking (spec 8.2, 8.3). snapshot(): the recurrent
  // state, the n-gram history, the indexer's partial block and the MTP's
  // state (about 60 MiB, host memory); restoring it needs the caches to
  // still hold the positions before it (the session checks: a rewind below
  // a snapshot's position, then new tokens, invalidates it). park(): the
  // same plus every cache row, restorable whatever ran since.
  std::unique_ptr<Snapshot> snapshot() override;
  std::unique_ptr<Snapshot> park() override;
  void restore(const Snapshot& s) override;
  bool can_restore(const Snapshot& s) const override;

  // MTP drafting (Options::mtp): n tokens proposed greedily after `anchor`,
  // the token at position n_past() (not yet run). Leaves the session's
  // state as it was.
  std::vector<std::int32_t> mtp_draft(std::int32_t anchor, int n);
  bool has_mtp() const noexcept { return opt_.mtp; }

  void set_feature_sink(FeatureSink) override {}
  const float* features() const noexcept override { return nullptr; }
  int head_device() const noexcept override;
  void* head_stream_handle() const noexcept override;
  const std::vector<telemetry::TokenFrame>& frames() const noexcept override { return frames_; }
  // Throws std::logic_error to switch on a session built without
  // Options::telemetry.
  void set_telemetry(bool on) override;

  void set_trace(Trace t) { trace_ = std::move(t); }

  // Benchmarks only: continues as if `pos` tokens had been decoded. The
  // caches hold stale rows, the indexer's pooled keys random values (so
  // selection scatters over the context as on real text), the recurrent
  // state zeros; costs do not depend on the values. Output is meaningless.
  void set_position_for_timing(std::int64_t pos);

  // Device bytes a stage running layers [l0, l1) allocates for its state,
  // caches and scratch (with `head`: the head's too).
  static std::size_t device_reserve(const HParams& hp, const Options& options, int l0, int l1, bool head);
  // Pinned host bytes for `1m` mode's host-side rows of that stage.
  static std::size_t host_kv_reserve(const HParams& hp, const Options& options, int l0, int l1);

  // Statistics since reset() (or the last take_stats()).
  struct Stats {
    // QSA selections by distance from the query: < 4K, < 32K, < 256K, beyond.
    unsigned long long selected_by_distance[4] = {};
    // `1m` mode: rows read from host blocks (selections of host-resident
    // blocks x 4), blocks rolled out and promoted.
    unsigned long long host_rows_read = 0, rolled_out = 0, promoted = 0;
    // `1m` prefill: distinct host rows staged in VRAM per layer and chunk,
    // and those beyond the stage's capacity (read in place).
    unsigned long long staged_rows = 0, unstaged_rows = 0;
    // T3: (token, expert) evaluations on the CPU, layer visits with any.
    unsigned long long cpu_expert_evals = 0, cpu_visits = 0;
    double cpu_expert_seconds = 0;
  };
  Stats take_stats();
  // count_routing: [layer][expert] selections since reset() (or the last
  // call), by step() (decode) and by decode() (prefill); cleared by the call.
  void take_routing(std::vector<std::int64_t>& decode, std::vector<std::int64_t>& prefill);
  // `1m` mode: K/V row blocks per QSA layer in VRAM and in host memory.
  std::int64_t vram_blocks() const noexcept;
  std::int64_t host_blocks_in_use() const noexcept;

 protected:
  std::int64_t n_embd_rows() const noexcept override { return n_embd_; }

 public:
  struct Impl;

 private:
  enum class Rows { kNone, kLast, kAll, kTopK, kVerify };
  std::vector<float> forward(std::span<const std::int32_t> tokens, std::int64_t first, Rows rows,
                             int top_k = 0, std::vector<graph::TopK>* top = nullptr);
  class SessionSnapshot;
  std::unique_ptr<SessionSnapshot> save(bool caches);

  std::vector<const CudaModel*> stages_;
  Options opt_;
  std::int64_t max_ctx_ = 0, n_past_ = 0, n_embd_ = 0;
  Trace trace_;
  std::vector<telemetry::TokenFrame> frames_;
  std::unique_ptr<Impl> impl_;
};

}  // namespace doli::qwen4
