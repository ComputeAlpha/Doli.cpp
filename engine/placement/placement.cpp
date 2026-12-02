#include "placement/placement.h"

#include <algorithm>

#include "common/json_writer.h"

namespace doli::placement {

namespace {

bool is_core_layer(const Request& r, int l) { return l >= r.loop_start && l < r.loop_end; }

struct State {
  const Request& r;
  bool head_on_core = false;
  std::vector<bool> host_experts;  // per layer
  std::vector<int> kv_host;        // per kv entry

  DeviceUse use(bool core) const {
    DeviceUse u;
    bool any_host = false;
    for (std::size_t l = 0; l < r.layers.size(); ++l) {
      if (is_core_layer(r, static_cast<int>(l)) != core) continue;
      u.weights += r.layers[l].base;
      if (host_experts[l]) {
        any_host = true;
      } else {
        u.weights += r.layers[l].experts;
      }
    }
    if (head_on_core == core) u.head = r.head_bytes;
    for (std::size_t i = 0; i < r.kv.size(); ++i) {
      const auto& k = r.kv[i];
      if ((k.segment == 1) != core) continue;
      u.kv += k.fixed_bytes + static_cast<std::size_t>(k.n_blocks - kv_host[i]) * k.block_bytes;
    }
    u.scratch = r.scratch_bytes;
    if (any_host) u.staging = r.staging_bytes;
    return u;
  }
  std::size_t budget(bool core) const {
    const Device& d = core ? r.core : r.edge;
    return d.free_bytes > d.reserved_bytes ? d.free_bytes - d.reserved_bytes : 0;
  }
  bool fits(bool core) const { return use(core).total() <= budget(core); }

  // One more host block for every global cache on the device that has one
  // left. False when nothing could be spilled.
  bool spill_round(bool core) {
    bool any = false;
    for (std::size_t i = 0; i < r.kv.size(); ++i) {
      const auto& k = r.kv[i];
      if (!k.global || (k.segment == 1) != core || kv_host[i] >= k.n_blocks) continue;
      ++kv_host[i];
      any = true;
    }
    return any;
  }
  // Next layer of the device whose experts go to host memory.
  bool spill_experts(bool core) {
    for (int l = static_cast<int>(r.layers.size()) - 1; l >= 0; --l) {
      if (is_core_layer(r, l) != core || host_experts[static_cast<std::size_t>(l)]) continue;
      host_experts[static_cast<std::size_t>(l)] = true;
      return true;
    }
    return false;
  }
};

}  // namespace

Plan make_plan(const Request& r) {
  State st{r, false, std::vector<bool>(r.layers.size(), false), std::vector<int>(r.kv.size(), 0)};

  // Edge levers: head to the core device, edge KV to T2, edge experts to T2.
  if (!st.fits(false)) {
    st.head_on_core = true;
    if (!st.fits(true)) st.head_on_core = false;
  }
  while (!st.fits(false) && st.spill_round(false)) {
  }
  while (!st.fits(false) && st.spill_experts(false)) {
  }
  // Core levers: core KV to T2 (oldest blocks first), core experts to T2.
  while (!st.fits(true) && st.spill_round(true)) {
  }
  while (!st.fits(true) && st.spill_experts(true)) {
  }

  Plan p;
  p.mode = r.mode;
  p.core = r.core;
  p.edge = r.edge;
  p.head_on_core = st.head_on_core;
  p.core_use = st.use(true);
  p.edge_use = st.use(false);
  for (int l = 0; l < static_cast<int>(r.layers.size()); ++l) {
    const bool core = is_core_layer(r, l);
    (core ? p.core_layers : p.edge_layers).push_back(l);
    if (st.host_experts[static_cast<std::size_t>(l)]) {
      (core ? p.host_experts_core : p.host_experts_edge).push_back(l);
      p.host_expert_bytes += r.layers[static_cast<std::size_t>(l)].experts;
      p.t2_bytes_per_token += static_cast<std::size_t>(
          static_cast<double>(r.layers[static_cast<std::size_t>(l)].experts) * r.expert_fraction *
          (core ? r.core_passes : 1));
    }
  }
  int max_slot = -1;
  for (const auto& k : r.kv) max_slot = std::max(max_slot, k.slot);
  p.kv_host_blocks.assign(static_cast<std::size_t>(max_slot + 1), 0);
  for (std::size_t i = 0; i < r.kv.size(); ++i) {
    p.kv_host_blocks[static_cast<std::size_t>(r.kv[i].slot)] = st.kv_host[i];
    const std::size_t b = static_cast<std::size_t>(st.kv_host[i]) * r.kv[i].block_bytes;
    p.host_kv_bytes += b;
    p.t2_bytes_per_token += b;
  }
  p.feasible = st.fits(true) && st.fits(false);
  if (!p.feasible) {
    p.reason = !st.fits(true) ? "core device over budget with every lever applied"
                              : "edge device over budget with every lever applied";
  }
  return p;
}

std::string Plan::to_json() const {
  JsonWriter w;
  auto mib = [](std::size_t b) { return static_cast<std::int64_t>(b >> 20); };
  auto device = [&](const char* role, const Device& d, const DeviceUse& u,
                    const std::vector<int>& layers, const std::vector<int>& host) {
    w.key(role).begin_object();
    w.field("index", d.index);
    w.field("name", d.name);
    w.field("sm", d.sm);
    w.field("free_mib", mib(d.free_bytes));
    w.field("reserved_mib", mib(d.reserved_bytes));
    w.field("weights_mib", mib(u.weights));
    w.field("head_mib", mib(u.head));
    w.field("kv_mib", mib(u.kv));
    w.field("scratch_mib", mib(u.scratch));
    w.field("staging_mib", mib(u.staging));
    w.field("total_mib", mib(u.total()));
    w.field("margin_mib", static_cast<std::int64_t>(budget(d) >> 20) - mib(u.total()));
    w.key("layers").begin_array();
    for (int l : layers) w.value(l);
    w.end_array();
    w.key("t2_expert_layers").begin_array();
    for (int l : host) w.value(l);
    w.end_array();
    w.end_object();
  };
  w.begin_object();
  w.field("mode", mode);
  w.field("feasible", feasible);
  if (!feasible) w.field("reason", reason);
  w.field("head", head_on_core ? "core" : "edge");
  device("core", core, core_use, core_layers, host_experts_core);
  device("edge", edge, edge_use, edge_layers, host_experts_edge);
  w.key("t2").begin_object();
  w.field("kv_mib", mib(host_kv_bytes));
  w.field("experts_mib", mib(host_expert_bytes));
  w.field("pcie_mib_per_token", mib(t2_bytes_per_token));
  w.key("kv_host_blocks").begin_array();
  for (int b : kv_host_blocks) w.value(b);
  w.end_array();
  w.end_object();
  w.field("t3", "unused");
  w.end_object();
  return w.str();
}

}  // namespace doli::placement
