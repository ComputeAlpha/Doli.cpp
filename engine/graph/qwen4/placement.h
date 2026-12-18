#pragma once

// Qwen4 placement (spec qwen4 6.2, 6.6): the layers split into a pipeline of
// device stages (first stage: layers 0..split-1; last stage: the rest and
// the LM head), and on each stage the routed experts ranked one by one by
// expected decode use and kept in VRAM while they fit. The rest stay in host
// RAM and run on the CPU (tier T3) or are read across PCIe (T2).
//
// Pure arithmetic over byte sizes: the engine measures free memory and the
// session's own needs and passes them in.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace doli::qwen4 {

// Expert usage counts per layer and expert (bench/calibration/*.json, as
// written by bench/oracle/expert_usage.cpp and doli-calibrate --usage):
// "decode" counts routing of generated tokens and ranks placement, "prefill"
// breaks ties.
struct UsageTable {
  int n_layer = 0, n_expert = 0;
  std::vector<double> decode, prefill;  // [layer * n_expert + expert]
  std::string source;
  static UsageTable load(const std::string& path);
  static UsageTable uniform(int n_layer, int n_expert);
  bool empty() const noexcept { return decode.empty(); }
  // Ranking score: the decode count, prefill as a 1e-3 tie-break.
  double score(int layer, int expert) const;
};

struct StageDevice {
  int index = -1;
  std::string name;
  std::size_t budget = 0;  // bytes the stage may use (free minus reserve)
};

struct PlanRequest {
  int n_layer = 0, n_expert = 0;
  std::size_t expert_bytes = 0;  // one routed expert (gate, up, down)
  // Device bytes of a stage running layers [l0, l1) (with the head when
  // `head`) apart from its routed experts: weights, caches, state, scratch.
  std::function<std::size_t(int l0, int l1, bool head)> stage_bytes;
  std::vector<StageDevice> devices;  // pipeline order; the last runs the head
  int split = -1;                    // first stage's layer count; -1: auto
  // Titan V rule (6.2): every layer of a non-final stage keeps all its
  // experts. Auto split then takes the most layers that fit whole.
  bool whole_layers_first = true;
  const UsageTable* usage = nullptr;  // null: uniform
};

struct Plan {
  struct Stage {
    StageDevice device;
    int l0 = 0, l1 = 0;
    bool head = false;
    std::size_t fixed = 0;          // stage_bytes
    int resident_experts = 0;
    std::size_t margin = 0;         // budget left unused
  };
  std::vector<Stage> stages;
  std::vector<std::vector<std::uint8_t>> resident;  // [layer][expert] 1: in VRAM
  int host_experts = 0;
  std::size_t host_expert_bytes = 0;
  // Share of the usage table's decode accesses that land on resident
  // experts (in-sample; the held-out figure is lower).
  double resident_decode_share = 0;
  std::string usage_source;
  std::string to_json() const;
};

// Throws std::runtime_error when even the experts-free stages do not fit.
Plan make_plan(const PlanRequest& r);

}  // namespace doli::qwen4
