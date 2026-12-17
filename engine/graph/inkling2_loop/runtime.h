#pragma once

// The hardware configuration an Inkling run uses, chosen at start-up (qwen4
// spec 17.1, plan H0):
//
//   dual   both cards: the pipelined two-device engine (Engine, spec 5.3)
//   gpuN   one card: the whole model on device N; experts that do not fit
//          stay in pinned host RAM, read across PCIe during prefill (T2)
//          and executed by the CPU during decode (T3)
//   cpu    no GPU: the fast CPU session
//
// --devices: "auto" (default: whatever the build and the machine provide),
// "cpu", a device index ("0", "1") or two ("0,1"). Device indices are CUDA
// ordinals in PCI bus order, as nvidia-smi numbers them.
//
// Built with or without CUDA; without it only "cpu" (and "auto") work.

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "backend/cpu/thread_pool.h"
#include "graph/decode_session.h"
#include "graph/inkling2_loop/model.h"
#include "kv/kv.h"

namespace doli::inkling {

class CudaModel;

struct RuntimeMode {
  std::string name;
  std::int64_t max_ctx = 0;
  kv::Storage global_kv = kv::Storage::F16;
};

class Runtime {
 public:
  struct Options {
    std::string devices = "auto";
    std::string mode;  // empty: the configuration's default
    std::optional<kv::Storage> global_kv;
    // Drafter (dual configuration only): features captured by the session,
    // verify chunks, and the drafter's device bytes on the head device.
    bool drafter = false;
    std::vector<int> feature_visits;
    int verify_max = 0;
    std::size_t drafter_bytes = 0;
    bool telemetry = false;
    int tier_b_every = 16;
    int threads = 0;  // CPU pool (CPU session and T3 experts); 0: physical cores
    // One card: chunks of at most this many tokens run host-resident experts
    // on the CPU (T3); longer chunks stream them to the card (T2). 0: default.
    int t3_max_tokens = 0;
  };

  Runtime(const Model& model, Options options);
  ~Runtime();

  graph::DecodeSession& session();
  // "dual", "gpu0", "gpu1", "cpu".
  const std::string& configuration() const noexcept { return config_; }
  // CUDA devices in use: {} (cpu), {n} or {edge, core}.
  const std::vector<int>& devices() const noexcept { return devices_; }
  const RuntimeMode& mode() const noexcept { return mode_; }
  int ubatch() const noexcept { return ubatch_; }
  // The placement as JSON (configuration-specific fields).
  std::string plan_json() const;
  // Rebuilds the session for another context mode (the sequence is lost).
  void set_mode(const std::string& mode);
  double last_load_seconds() const noexcept { return load_s_; }
  // Whether this configuration runs the drafter.
  bool drafter_supported() const noexcept { return config_ == "dual"; }
  // The device model holding the LM head (GPU configurations), else null.
  const CudaModel* head_model() const noexcept;
  bool cpu_baseline_ok() const noexcept;

  static RuntimeMode mode_spec(const std::string& name, const std::string& configuration);
  static std::string default_mode(const std::string& configuration);
  // Configuration "--devices" resolves to on this machine.
  static std::string resolve(const std::string& devices);

 private:
  struct Impl;
  const Model& model_;
  Options opt_;
  std::string config_;
  std::vector<int> devices_;
  RuntimeMode mode_;
  int ubatch_ = 0;
  double load_s_ = 0;
  std::unique_ptr<cpu::ThreadPool> pool_;
  std::unique_ptr<Impl> impl_;
  void build(const std::string& mode);
};

}  // namespace doli::inkling
