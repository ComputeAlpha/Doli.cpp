#pragma once

// The dual-GPU engine for Inkling 2 Mini (spec 5.3-5.6): measures free
// memory, plans placement (placement::make_plan), loads each device's share
// of the weights and builds the pipelined CudaSession for a context mode.
//
// Context modes (spec 5.6):
//   32k   FP16 global KV
//   64k   8-bit global KV (default)
//   128k  8-bit global KV
// A mode switch re-reads free memory and re-plans; weights are reloaded only
// when the plan moves them. Device and memory queries happen here, never on
// the per-token path (spec 5.3, rule 1).

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "backend/cuda/device.h"
#include "graph/inkling2_loop/cuda_model.h"
#include "graph/inkling2_loop/cuda_session.h"
#include "graph/inkling2_loop/model.h"
#include "placement/placement.h"

namespace doli::inkling {

struct ModeSpec {
  std::string name;
  std::int64_t max_ctx = 0;
  kv::Storage global_kv = kv::Storage::Q8_0;
};

class Engine {
 public:
  struct Options {
    std::string mode = "64k";
    std::optional<kv::Storage> global_kv;  // overrides the mode's KV precision
    int ubatch = 256;
    int kv_block_rows = 4096;
    bool cuda_graphs = true;
    int core_device = -1;  // -1: the sm_86 card
    int edge_device = -1;  // -1: the sm_70 card
    // Bytes kept free on each device beyond the session's own margin
    // (per-device reserved_mb, spec 5.5).
    std::size_t core_reserved = 0, edge_reserved = 0;
    // Testing: cap the memory the planner may use (bytes, 0 = measured).
    std::size_t core_budget = 0, edge_budget = 0;
  };

  Engine(const Model& model, Options options);
  ~Engine();

  CudaSession& session() { return *session_; }
  const placement::Plan& plan() const noexcept { return plan_; }
  const ModeSpec& mode() const noexcept { return mode_; }
  // Rebuilds the session for another context mode (the sequence is lost).
  void set_mode(const std::string& mode);
  // Seconds spent loading weights in the last (re)build; 0 if none moved.
  double last_load_seconds() const noexcept { return load_s_; }

  static ModeSpec mode_spec(const std::string& name);

 private:
  placement::Plan make_plan(const ModeSpec& m);
  void build(const ModeSpec& m);

  const Model& model_;
  Options opt_;
  ModeSpec mode_;
  cuda::DeviceInfo core_dev_, edge_dev_;
  std::vector<placement::LayerSizes> layer_sizes_;
  std::size_t head_bytes_ = 0;
  placement::Plan plan_;
  std::unique_ptr<CudaModel> edge_, core_;
  std::unique_ptr<CudaSession> session_;
  double load_s_ = 0;
};

}  // namespace doli::inkling
