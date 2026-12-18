#pragma once

// Fast CPU session for Qwen4 (spec qwen4 17.2, H1): configuration D, the
// whole model on the CPU. Same arithmetic as the CPU reference
// (cpu_session.h), step for step, so its logits are bit-identical to the
// reference's; what differs is how the work is spread:
//   - routed experts through CpuExperts (row tiles of every active expert
//     over all threads; the reference runs one expert per thread),
//   - decode-sized calls parallel over blocks and dimensions instead of
//     tokens (indexer scoring, the mixers' gates),
//   - buffers allocated once per session; the K/V caches are zero pages
//     until written, so an unused context costs no RAM.
// The reference stays the simple oracle; this is the session that serves.
// Snapshots and parking (spec 8.2, 8.3) as the CUDA session's; verify and
// commit stay unsupported (no CPU MTP drafter, Q5 report).

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "backend/cpu/thread_pool.h"
#include "graph/qwen4/cpu_session.h"
#include "graph/qwen4/model.h"
#include "graph/qwen4/positions.h"
#include "graph/decode_session.h"

namespace doli::qwen4 {

class FastCpuSession final : public graph::DecodeSession {
 public:
  struct Options {
    std::int64_t max_ctx = 65536;  // K/V cache length (FP16 rows and keys)
    int ubatch = 512;
    // Decode-time block selection: indexer blocks per parallel chunk (each
    // keeps its own top blocks before the merge). Tests lower it to reach
    // the chunked path at short contexts.
    int sel_chunk = 4096;
  };
  // Same stages as CpuSession::Trace.
  using Trace = CpuSession::Trace;

  FastCpuSession(const Model& model, cpu::ThreadPool& pool, Options options);
  ~FastCpuSession() override;

  std::vector<float> decode(std::span<const std::int32_t> tokens, bool all_logits = false) override;
  void reset() override;
  std::int64_t n_past() const noexcept override { return n_past_; }

  std::int64_t max_ctx() const noexcept override { return opt_.max_ctx; }
  graph::TopK step(std::int32_t token, int k) override;
  std::vector<graph::TopK> verify(std::span<const std::int32_t> tokens, int k) override;
  void commit(int n_keep) override;
  void set_feature_sink(FeatureSink) override {}
  const float* features() const noexcept override { return nullptr; }
  int head_device() const noexcept override { return -1; }
  void* head_stream_handle() const noexcept override { return nullptr; }
  const std::vector<telemetry::TokenFrame>& frames() const noexcept override { return frames_; }
  void set_telemetry(bool) override {}

  // Rewind points and parked sequences (spec 8.2, 8.3). A snapshot holds
  // the recurrent state, the convolution and n-gram histories; a parked one
  // also the cache rows below its position.
  std::unique_ptr<Snapshot> snapshot() override;
  std::unique_ptr<Snapshot> park() override;
  void restore(const Snapshot& s) override;
  bool can_restore(const Snapshot& s) const override;

  // Benchmarks: resets, then fills the caches for positions [0, pos) with
  // random rows and keys and continues from pos (state otherwise empty), so
  // decode can be timed at a context fill without a prefill.
  void set_position_for_timing(std::int64_t pos);

  void set_trace(Trace t) { trace_ = std::move(t); }
  const Model& model() const noexcept { return model_; }
  // Host bytes the caches of a session with these options use when full.
  static std::size_t cache_bytes(const HParams& hp, std::int64_t max_ctx);

  // Statistics since the last call: (token, expert) evaluations.
  unsigned long long take_expert_evals() noexcept {
    const auto n = expert_evals_;
    expert_evals_ = 0;
    return n;
  }

 protected:
  std::int64_t n_embd_rows() const noexcept override { return model_.hp.n_embd; }

 private:
  struct Impl;
  class SessionSnapshot;
  std::unique_ptr<SessionSnapshot> save(bool caches);
  enum class Rows { kNone, kLast, kAll };
  std::vector<float> forward(std::span<const std::int32_t> tokens, std::int64_t first, Rows rows);

  const Model& model_;
  cpu::ThreadPool& pool_;
  Options opt_;
  std::int64_t n_past_ = 0;
  Positions positions_;  // rotary positions (images: M-RoPE)
  unsigned long long expert_evals_ = 0;
  Trace trace_;
  std::vector<telemetry::TokenFrame> frames_;
  std::unique_ptr<Impl> impl_;
};

}  // namespace doli::qwen4
