#pragma once

// The hardware configuration a Qwen4 run uses, chosen at start-up (spec
// qwen4 17.1, plan H1):
//
//   dual   both cards: the pipelined engine (Engine), Titan V stage first
//   gpuN   one card: Engine with that card alone; the planner keeps what
//          fits in VRAM and the cold experts run on the CPU (T3)
//   cpu    no GPU: the fast CPU session (FastCpuSession)
//
// --devices: "auto" (default: whatever the build and the machine provide),
// "cpu", a device index ("0", "1") or two ("0,1"). Device indices are CUDA
// ordinals in PCI bus order, as nvidia-smi numbers them.
//
// Context modes: on the cards the modes of section 6.4 (cache formats per
// mode); on the CPU the same names set only the context length, with FP16
// caches (the reference's), allocated as untouched pages.

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "backend/cpu/thread_pool.h"
#include "graph/decode_session.h"
#include "graph/qwen4/model.h"

#ifdef DOLI_WITH_CUDA
#include "graph/qwen4/engine.h"
#endif

namespace doli::qwen4 {

class FastCpuSession;

class Runtime {
 public:
  struct Options {
    std::string devices = "auto";
    std::string mode;          // empty: the configuration's default
    std::int64_t max_ctx = 0;  // 0: the mode's
    int threads = 0;           // CPU session pool; 0: one per physical core
    int cpu_ubatch = 512;
#ifdef DOLI_WITH_CUDA
    // GPU configurations: everything else the engine takes (its mode,
    // max_ctx and devices are set from the fields above).
    Engine::Options engine;
#endif
  };

  Runtime(const Model& model, Options options);
  ~Runtime();

  graph::DecodeSession& session();
  // "dual", "gpu0", "gpu1", "cpu".
  const std::string& configuration() const noexcept { return config_; }
  // CUDA devices in use: {} (cpu), {n} or both.
  const std::vector<int>& devices() const noexcept { return devices_; }
  const std::string& mode() const noexcept { return mode_; }
  std::int64_t max_ctx() const noexcept;
  // The plan as JSON: the engine's (cards) or {"configuration":"cpu",...}.
  std::string plan_json() const;
  double load_seconds() const noexcept { return load_s_; }

  // The session behind session(): one of these is set.
  FastCpuSession* cpu_session() noexcept;
#ifdef DOLI_WITH_CUDA
  Engine* engine() noexcept { return engine_.get(); }
#endif
  cpu::ThreadPool* cpu_pool() noexcept { return pool_.get(); }

  static std::string default_mode(const std::string& configuration);
  // Context length of a mode name.
  static std::int64_t mode_ctx(const std::string& mode);
  // Configuration "--devices" resolves to on this machine.
  static std::string resolve(const std::string& devices);

 private:
  const Model& model_;
  Options opt_;
  std::string config_, mode_;
  std::vector<int> devices_;
  double load_s_ = 0;
  std::unique_ptr<cpu::ThreadPool> pool_;
  std::unique_ptr<FastCpuSession> cpu_;
#ifdef DOLI_WITH_CUDA
  std::unique_ptr<Engine> engine_;
#endif
};

}  // namespace doli::qwen4
