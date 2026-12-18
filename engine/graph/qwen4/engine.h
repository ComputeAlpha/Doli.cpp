#pragma once

// The CUDA engine for Qwen4-35B-A3B (spec qwen4 6, 7): measures free memory
// on each card, plans the stages and the per-expert placement
// (placement.h) for a context mode, loads each stage's weights and builds
// the pipelined CudaSession. Device and memory queries happen here, never on
// the per-token path.
//
// Default pipeline: the sm_70 card (Titan V) runs the first layers with all
// their experts, the sm_86 card (3080 Ti) the rest and the head; with one
// card, it runs everything.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "backend/cpu/thread_pool.h"
#include "graph/qwen4/cuda_session.h"
#include "graph/qwen4/model.h"
#include "graph/qwen4/placement.h"

namespace doli::qwen4 {

class Engine {
 public:
  struct Options {
    std::string mode = "256k";
    std::int64_t max_ctx = 0;     // 0: the mode's
    std::int64_t vram_rows = -1;  // `1m`: K/V positions per layer in VRAM (-1: the mode's)
    // Cache formats instead of the mode's: K/V rows f16 | q8 | nvfp4,
    // indexer keys f16 | fp8 (empty: the mode's).
    std::string kv, idx;
    // Tokens per forward chunk; 0: automatic (kT2AutoUbatch with the
    // automatic T2 share on, else 512).
    int ubatch = 0;
    // CUDA ordinals in pipeline order; empty: sm_70 then sm_86 when both are
    // present, else the one card.
    std::vector<int> devices;
    int split = -1;  // layers on the first stage; -1: as many as fit whole
    std::string usage;  // usage table (bench/calibration); empty: uniform
    ColdPath cold = ColdPath::kT3;
    bool split_activations = true;
    // Bytes kept free per device beyond the session's own headroom (6.6).
    std::size_t reserve = std::size_t{400} << 20;
    // Testing: cap each device's budget (bytes, 0: measured), pipeline order.
    std::vector<std::size_t> budgets;
    // T3 pool: worker threads (0: one per physical core, each pinned to its
    // core), and how long an idle worker spins before it sleeps (decode
    // calls arrive every few tens of microseconds).
    int t3_threads = 0;
    int t3_spin_us = 200;
    // CudaSession::Options::t2_min_tokens; -1: automatic (one card whose
    // host link delivers kT2AutoMinGbps: kT2AutoTokens; otherwise 0).
    int t2_min_tokens = -1;
    CpuExperts::Precision t3_precision = CpuExperts::Precision::kF32;
    bool selection_stats = false;
    bool count_routing = false;
    // Telemetry frames (CudaSession::Options::telemetry, tier_b_every).
    bool telemetry = false;
    int tier_b_every = 16;
    // The MTP block (spec 8.4), on the head card with all its experts; its
    // weights and cache come out of the expert budget. Must outlive the
    // engine. Null: no drafter.
    const MtpWeights* mtp = nullptr;
  };

  Engine(const Model& model, Options options);
  ~Engine();

  CudaSession& session() { return *session_; }
  const Plan& plan() const noexcept { return plan_; }
  const ModeSpec& mode() const noexcept { return mode_; }
  double load_seconds() const noexcept { return load_s_; }
  const CudaModel& stage(std::size_t i) const { return *models_[i]; }
  std::size_t n_stages() const noexcept { return models_.size(); }
  std::vector<const CudaModel*> stages() const;
  cpu::ThreadPool* t3_pool() const noexcept { return pool_.get(); }
  // The options the session was built with (for further sessions on the
  // same weights, e.g. another mode's caches).
  const CudaSession::Options& session_options() const noexcept { return session_opt_; }
  // Host-to-device rate measured for the automatic T2 threshold (0: not
  // measured).
  double link_gbps() const noexcept { return link_gbps_; }

  // Here the 3080 Ti's link measures 13.3 GB/s (T2 helps), the Titan V's
  // Gen 3 x4 3.3 (T2 hurts).
  static constexpr double kT2AutoMinGbps = 8;
  static constexpr int kT2AutoTokens = 96;
  // Larger chunks spread each streamed expert over more tokens (H1: +8%
  // prefill on the 3080 Ti alone; 2048 displaces too many experts).
  static constexpr int kT2AutoUbatch = 1024;

 private:
  const Model& model_;
  Options opt_;
  ModeSpec mode_;
  UsageTable usage_;
  Plan plan_;
  std::unique_ptr<cpu::ThreadPool> pool_;
  std::vector<std::unique_ptr<CudaModel>> models_;
  std::unique_ptr<CudaSession> session_;
  CudaSession::Options session_opt_;
  double load_s_ = 0;
  double link_gbps_ = 0;
};

}  // namespace doli::qwen4
