#pragma once

// CUDA forward pass for Inkling 2 Mini, on one device or as a pipeline over
// two (spec 5.3): the edge device runs the prefix (layers 0-5), the suffix
// (18-23) and the head; the core device runs the three passes over layers
// 6-17. Same schedule and semantics as CpuSession (the reference);
// activations f32, KV caches FP16 or Q8_0.
//
// - Prefill runs in chunks of `ubatch` tokens; scratch is fixed at
//   construction and independent of the prompt length.
// - Between devices the hidden state and the depth-mixing blocks the other
//   device does not already hold are staged through pinned host memory
//   (no peer-to-peer path on this machine), ordered with events; no host
//   synchronisation per hop.
// - Single-token steps are captured as one CUDA graph per device segment and
//   replayed.
// - Global KV caches are stored in fixed blocks; leading blocks of a cache
//   can live in pinned host memory (KV spill, tier T2).

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "graph/inkling2_loop/cuda_model.h"
#include "graph/decode_session.h"
#include "graph/inkling2_loop/session.h"
#include "kv/kv.h"
#include "telemetry/frame.h"

namespace doli::cpu {
class ThreadPool;
}

namespace doli::inkling {

class CudaSession final : public graph::DecodeSession {
 public:
  struct Options {
    std::int64_t max_ctx = 8192;
    int ubatch = 256;
    kv::Storage global_kv = kv::Storage::F16;
    kv::Storage local_kv = kv::Storage::F16;
    bool profile_layers = false;  // record per-visit GPU time (adds events)
    // Chunks of at least this many tokens copy a host-resident layer's
    // experts to a device staging buffer (one DMA) instead of reading them
    // across PCIe tile by tile. Decode reads the few experts it needs in place.
    int stage_min_tokens = 16;
    // CPU-executed experts (tier T3, qwen4 spec 6.3): chunks shorter than
    // stage_min_tokens run the routed experts of host-resident layers on the
    // CPU, on this pool, instead of reading them across PCIe. One round trip
    // per such layer visit: the MoE input and routing go to the host, the
    // weighted expert sum comes back (a host node inside replayed graphs).
    // Null: off. Off while a visit hook is set (its expert taps need the
    // device path). With stage_min_tokens > ubatch every chunk runs this way
    // and the session holds no staging buffer (the one-card default: on both
    // cards here the CPU beats streaming at every chunk size, H0 report).
    cpu::ThreadPool* t3_pool = nullptr;
    bool t3_only() const noexcept { return t3_pool && stage_min_tokens > ubatch; }
    // Single-token steps are captured once as CUDA graphs and replayed.
    bool cuda_graphs = true;
    // Global KV block size (rows) and, per cache slot, the number of leading
    // blocks kept in pinned host memory. Empty: no spill.
    int kv_block_rows = 4096;
    std::vector<int> kv_host_blocks;
    // Speculative decoding (spec 5.7). feature_visits: layer visits whose
    // input is captured for the drafter (n_slots: the final-norm output),
    // collected on the head device as [T][n_features][n_embd] per chunk.
    // verify_max > 0 keeps convolution history so verify() chunks of up to
    // verify_max tokens can be partly rolled back by commit().
    std::vector<int> feature_visits;
    int verify_max = 0;
    // Telemetry (spec 6.1): Tier A for every row of single steps and verify
    // chunks, Tier B on every tier_b_every-th token. Prompt chunks have none.
    bool telemetry = false;
    int tier_b_every = 16;
  };

  // One device runs everything.
  CudaSession(const CudaModel& model, Options options);
  // Two devices: `edge` runs prefix and suffix, `core` the looped layers;
  // the head runs on the edge device, or on the core device when
  // head_on_core (a third hand-off). Each model must hold what it runs.
  CudaSession(const CudaModel& edge, const CudaModel& core, Options options,
              bool head_on_core = false);
  ~CudaSession() override;

  std::vector<float> decode(std::span<const std::int32_t> tokens, bool all_logits = false) override;

  // Generation step (spec 5.3: sampling on the head device): appends one
  // token and returns the k most likely next tokens with their
  // log-probabilities. Only those cross to the host, not the logits row.
  using TopK = graph::TopK;
  TopK step(std::int32_t token, int k) override;

  // Speculative verification: appends tokens (at most verify_max) and
  // returns the top-k of the next-token distribution after each of them.
  // commit(n_keep) then keeps the first n_keep tokens (1..size) and rewinds
  // the rest, convolution state included.
  std::vector<TopK> verify(std::span<const std::int32_t> tokens, int k) override;
  void commit(int n_keep) override;

  // Called after every chunk whose features should reach the drafter (all
  // chunks except verify()), on the head device's stream, with the chunk's
  // features in device memory (the stream argument is the head stream, a
  // cudaStream_t). After verify(), features() holds the rows of the
  // verified tokens until the next forward pass.
  void set_feature_sink(FeatureSink sink) override { sink_ = std::move(sink); }
  const float* features() const noexcept override;

  // Telemetry frames of the rows of the last single step or verify chunk
  // (after commit(), of the kept rows). `next`, the speculative counters and
  // the sampling time are left for the caller.
  const std::vector<telemetry::TokenFrame>& frames() const noexcept override { return frames_; }
  // Pauses or resumes capture (Options::telemetry allocates it; A/B benchmarks).
  void set_telemetry(bool on) override;

  // Replay capture (Tier C): called on the host after each layer visit is
  // enqueued, with device pointers that stay valid in stream order until the
  // next visit on that stream. The hook enqueues its own work on `stream`.
  // While a hook is set, chunks run without graph replay (same kernels).
  struct VisitTap {
    int visit = 0, layer = 0, device = 0;
    cudaStream_t stream = nullptr;
    std::int64_t p0 = 0, T = 0;
    const float* x = nullptr;           // [T][n_embd] after the visit
    const float* expert_out = nullptr;  // [T * k][n_embd] expert outputs, sorted order
    const int* pos_of_pair = nullptr;   // [T * k] sorted row of (token, slot)
    const int* sel = nullptr;           // [T * k] expert ids
    const float* gate = nullptr;        // [T * k] routing weights
    cuda::AttnParams attn;              // the visit's attention call
  };
  using VisitHook = std::function<void(const VisitTap&)>;
  void set_visit_hook(VisitHook hook) { visit_hook_ = std::move(hook); }
  cudaStream_t head_stream() const noexcept;
  int head_device() const noexcept override;
  void* head_stream_handle() const noexcept override { return head_stream(); }

  void reset() override;
  std::int64_t n_past() const noexcept override { return n_past_; }

 protected:
  std::int64_t n_embd_rows() const noexcept override { return host_.hp.n_embd; }

 public:
  std::int64_t max_ctx() const noexcept override { return opt_.max_ctx; }

  // Memory held by the session, summed over devices.
  std::size_t kv_bytes() const noexcept;       // device
  std::size_t kv_host_bytes() const noexcept;  // spilled blocks
  std::size_t scratch_bytes() const noexcept;
  const kv::Layout& kv_layout() const noexcept;

  // Bytes sent between devices per token in the last chunk: direction 0 is
  // edge -> core, 1 is core -> edge (0 on a single device).
  std::size_t hop_bytes_per_token(int direction) const noexcept;

  // With profile_layers: GPU milliseconds of each layer visit of the last
  // decode() chunk (48 entries), then the output head. Profiled chunks run
  // without graph replay (event nodes inside replayed graphs do not time
  // reliably); the kernels are the same either way.
  const std::vector<float>& last_visit_ms() const noexcept;
  void set_profile_layers(bool on);
  void set_cuda_graphs(bool on) noexcept { opt_.cuda_graphs = on; }

  // Scratch bytes one device's share would allocate.
  static std::size_t scratch_bytes_for(const HParams& hp, const Options& o);
  // Device memory to keep free for a single-device session: KV caches,
  // convolution state, scratch and a fixed margin for the CUDA context's
  // own allocations. With host_experts, adds the staging buffer for one
  // layer's experts.
  static std::size_t device_reserve(const Model& m, const Options& o, bool host_experts = true);
  // Bytes of one expert staging buffer.
  static std::size_t staging_bytes(const Model& m);
  // Fixed margin included in device_reserve.
  static std::size_t reserve_margin() noexcept;
  // Cache slots each segment owns.
  static std::vector<int> prefix_slots(const HParams& hp);
  static std::vector<int> core_slots(const HParams& hp);
  static std::vector<int> suffix_slots(const HParams& hp);

  // Timing only: moves the position to n without filling the caches, so
  // attention runs over n (stale) cache rows. Never use for real output.
  void set_position_for_timing(std::int64_t n);

 private:
  struct Impl;
  void init(std::vector<const CudaModel*> stage_models);
  const Model& host_;
  Options opt_;
  std::int64_t n_past_ = 0;
  int top_k_ = 0;  // > 0 while step() or verify() runs
  bool verifying_ = false;
  std::int64_t verify_p0_ = -1;
  int verify_T_ = 0;
  TopK last_top_;
  std::vector<TopK> last_rows_;
  FeatureSink sink_;
  std::vector<telemetry::TokenFrame> frames_;
  int since_tier_b_ = 0;
  bool tel_active_ = false;
  VisitHook visit_hook_;
  std::unique_ptr<Impl> impl_;
};

}  // namespace doli::inkling
