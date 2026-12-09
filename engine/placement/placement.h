#pragma once

// Placement planner (spec 5.5): assigns weights and KV caches to tiers for
// a two-device pipeline.
//
//   T0  core device VRAM   looped layers (6-17) and their caches
//   T1  edge device VRAM   prefix and suffix layers, their caches, the head
//   T2  pinned host RAM    spilled global-KV blocks, expert tensors
//   T3  CPU execution      not used by this planner (no plan needs it at the
//                          budgets of this machine); reported as unused
//
// Rules: the core is never split across devices; the plan is static (no
// movement during a token); it is logged as JSON. When a device is over
// budget the levers apply in order:
//   edge: move the head to the core device; spill edge global KV; edge experts to T2
//   core: spill core global KV (oldest blocks first); core experts to T2
// Pure arithmetic over byte sizes; the engine measures the sizes.

#include <cstddef>
#include <string>
#include <vector>

namespace doli::placement {

struct Device {
  int index = -1;
  std::string name;
  int sm = 0;
  std::size_t free_bytes = 0;      // measured at start-up / mode switch
  std::size_t reserved_bytes = 0;  // kept free (per-device reserved_mb)
};

struct LayerSizes {
  std::size_t base = 0;     // attention, router, norms, loop controller
  std::size_t experts = 0;  // stacked expert tensors
};

// One KV cache (layer evaluation).
struct KvSlot {
  int slot = 0;
  int segment = 0;  // 0 prefix, 1 core, 2 suffix
  bool global = false;
  int n_blocks = 1;             // global caches: blocks of the configured size
  std::size_t block_bytes = 0;  // K and V of one block
  std::size_t fixed_bytes = 0;  // local rings and convolution state (never spilled)
};

struct Request {
  std::vector<LayerSizes> layers;  // per physical layer
  int loop_start = 0, loop_end = 0;
  std::size_t head_bytes = 0;
  std::vector<KvSlot> kv;
  std::size_t scratch_bytes = 0;  // per device
  std::size_t staging_bytes = 0;  // per device holding T2 experts
  double expert_fraction = 0;     // experts read per token (k / n_expert)
  int core_passes = 1;            // evaluations per core layer per token
  Device core, edge;
  std::string mode;  // for the log, e.g. "64k"
};

struct DeviceUse {
  std::size_t weights = 0, head = 0, kv = 0, scratch = 0, staging = 0;
  std::size_t total() const { return weights + head + kv + scratch + staging; }
};

struct Plan {
  bool feasible = false;
  std::string reason;  // when not feasible
  std::string mode;
  Device core, edge;
  bool head_on_core = false;
  std::vector<int> core_layers, edge_layers;
  std::vector<int> host_experts_core, host_experts_edge;  // T2
  std::vector<int> kv_host_blocks;                        // per slot (leading blocks in T2)
  DeviceUse core_use, edge_use;
  std::size_t host_kv_bytes = 0, host_expert_bytes = 0;
  // Estimated PCIe reads per decoded token from T2 at a full context.
  std::size_t t2_bytes_per_token = 0;

  std::size_t budget(const Device& d) const {
    return d.free_bytes > d.reserved_bytes ? d.free_bytes - d.reserved_bytes : 0;
  }
  bool spills() const { return host_kv_bytes + host_expert_bytes > 0; }
  std::string to_json() const;
};

Plan make_plan(const Request& r);

}  // namespace doli::placement
