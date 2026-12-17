#pragma once

// Fast CPU session for Inkling 2 Mini (qwen4 spec 17.2, plan H0): the
// configuration that runs with no GPU. Same schedule and semantics as the
// CPU reference (CpuSession), which stays the simple numerical oracle; this
// one is built for speed:
//
// - weights read in their file formats by the quantized VNNI kernels
//   (backend/cpu/qmatmul), activations quantized to Q8_0 per 32 values;
// - FP16 K/V caches (local rings of n_swa + ubatch rows, global caches of
//   max_ctx rows);
// - decode attention split over key ranges of a fixed size, partial results
//   combined in a fixed order;
// - every parallel loop partitions outputs, so results do not depend on the
//   thread count or on scheduling (spec 7.3).
//
// The drafter is not supported (verify() throws); generation runs plain
// single steps.

#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

#include "backend/cpu/thread_pool.h"
#include "graph/decode_session.h"
#include "graph/inkling2_loop/model.h"

namespace doli::inkling {

class FastCpuSession final : public graph::DecodeSession {
 public:
  struct Options {
    std::int64_t max_ctx = 32768;
    int ubatch = 256;  // tokens per prefill chunk
    // Token frames for single-token steps (spec 6.1, as CudaSession): Tier A
    // every step, Tier B every tier_b_every steps. Stage times are host time.
    bool telemetry = false;
    int tier_b_every = 16;
  };

  // The pool runs every parallel loop; size it to the physical cores and pin
  // it (cpu::core_cpus()).
  FastCpuSession(const Model& model, cpu::ThreadPool& pool, Options options);
  ~FastCpuSession() override;

  std::vector<float> decode(std::span<const std::int32_t> tokens, bool all_logits = false) override;
  void reset() override;
  std::int64_t n_past() const noexcept override { return n_past_; }
  std::int64_t max_ctx() const noexcept override { return opt_.max_ctx; }

  using TopK = graph::TopK;
  TopK step(std::int32_t token, int k) override;
  std::vector<TopK> verify(std::span<const std::int32_t> tokens, int k) override;
  void commit(int n_keep) override;

  void set_feature_sink(FeatureSink) override {}
  const float* features() const noexcept override { return nullptr; }
  int head_device() const noexcept override { return -1; }
  void* head_stream_handle() const noexcept override { return nullptr; }

  const std::vector<telemetry::TokenFrame>& frames() const noexcept override { return frames_; }
  void set_telemetry(bool on) override;

  // Timing only: moves the position to n without filling the caches, so
  // attention runs over n (stale) cache rows. Never use for real output.
  void set_position_for_timing(std::int64_t n) {
    if (n < 0 || n >= opt_.max_ctx) throw std::out_of_range("set_position_for_timing");
    n_past_ = n;
  }

  // Bytes of the K/V caches and convolution state.
  std::size_t kv_bytes() const noexcept;
  // Host bytes a session with these options holds (caches; scratch excluded).
  static std::size_t kv_bytes_for(const HParams& hp, const Options& o);

 protected:
  std::int64_t n_embd_rows() const noexcept override { return model_.hp.n_embd; }

 private:
  struct Impl;
  const Model& model_;
  cpu::ThreadPool& pool_;
  Options opt_;
  std::int64_t n_past_ = 0;
  std::vector<telemetry::TokenFrame> frames_;
  bool tel_active_ = false;
  int since_tier_b_ = 0;
  std::unique_ptr<Impl> impl_;
};

}  // namespace doli::inkling
