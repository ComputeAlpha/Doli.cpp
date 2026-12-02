#pragma once

// CUDA forward pass for Inkling 2 Mini on one device. Same schedule and
// semantics as CpuSession (the reference); activations f32, KV caches FP16 or
// Q8_0. Prefill runs in chunks of `ubatch` tokens, so scratch memory is fixed
// at construction and independent of the prompt length.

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
    // Single-token steps are captured once as a CUDA graph and replayed, so a
    // decode step costs one launch instead of ~2,600 (spec 5.3: nothing but
    // the token id and logits cross to the host per token).
    bool cuda_graphs = true;
  };

  CudaSession(const CudaModel& model, Options options);
  ~CudaSession() override;

  std::vector<float> decode(std::span<const std::int32_t> tokens, bool all_logits = false) override;
  void reset() override;
  std::int64_t n_past() const noexcept override { return n_past_; }

  // Device memory held by the session.
  std::size_t kv_bytes() const noexcept;
  std::size_t scratch_bytes() const noexcept;
  const kv::Layout& kv_layout() const noexcept;

  // With profile_layers: GPU milliseconds of each layer visit of the last
  // decode() chunk (48 entries), then the output head. Profiled chunks run
  // without graph replay (event nodes inside replayed graphs do not time
  // reliably); the kernels are the same either way.
  const std::vector<float>& last_visit_ms() const noexcept;
  void set_profile_layers(bool on);
  void set_cuda_graphs(bool on) noexcept { opt_.cuda_graphs = on; }

  // Scratch bytes a session with these options would allocate.
  static std::size_t scratch_bytes_for(const HParams& hp, const Options& o);
  // Device memory to keep free for a session: KV caches, convolution state,
  // scratch and a fixed margin for the CUDA context's own allocations.
  // With host_experts, adds the staging buffer for one layer's experts.
  static std::size_t device_reserve(const Model& m, const Options& o, bool host_experts = true);

  // Timing only: moves the position to n without filling the caches, so
  // attention runs over n (stale) cache rows. Never use for real output.
  void set_position_for_timing(std::int64_t n);

 private:
  struct Impl;
  const CudaModel& model_;
  Options opt_;
  std::int64_t n_past_ = 0;
  std::unique_ptr<Impl> impl_;
};

}  // namespace doli::inkling
