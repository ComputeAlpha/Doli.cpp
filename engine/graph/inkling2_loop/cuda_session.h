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
#include <memory>
#include <span>
#include <vector>

#include "graph/inkling2_loop/cuda_model.h"
#include "graph/inkling2_loop/session.h"
#include "kv/kv.h"

namespace doli::inkling {

class CudaSession final : public Session {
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
    // Single-token steps are captured once as CUDA graphs and replayed.
    bool cuda_graphs = true;
    // Global KV block size (rows) and, per cache slot, the number of leading
    // blocks kept in pinned host memory. Empty: no spill.
    int kv_block_rows = 4096;
    std::vector<int> kv_host_blocks;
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
  struct TopK {
    std::vector<std::int32_t> ids;  // highest first
    std::vector<float> logprobs;
  };
  TopK step(std::int32_t token, int k);
  void reset() override;
  std::int64_t n_past() const noexcept override { return n_past_; }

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
  int top_k_ = 0;  // > 0 while step() runs
  TopK last_top_;
  std::unique_ptr<Impl> impl_;
};

}  // namespace doli::inkling
