#include "graph/qwen4/placement.h"

#include <algorithm>
#include <fstream>
#include <numeric>
#include <sstream>
#include <stdexcept>

#include "common/json.h"

namespace doli::qwen4 {

namespace {

std::size_t mib(std::size_t b) { return b >> 20; }

std::vector<double> counts(const json::Value& v, int n_layer, int n_expert) {
  std::vector<double> out(static_cast<std::size_t>(n_layer * n_expert), 0.0);
  const auto& layers = v.as_array();
  if (static_cast<int>(layers.size()) != n_layer) throw std::runtime_error("usage table: layer count");
  for (int l = 0; l < n_layer; ++l) {
    const auto& row = layers[static_cast<std::size_t>(l)].as_array();
    if (static_cast<int>(row.size()) != n_expert) throw std::runtime_error("usage table: expert count");
    for (int e = 0; e < n_expert; ++e)
      out[static_cast<std::size_t>(l * n_expert + e)] = row[static_cast<std::size_t>(e)].as_double();
  }
  return out;
}

}  // namespace

UsageTable UsageTable::load(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot read usage table " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  const auto v = json::parse(ss.str());
  UsageTable t;
  t.n_layer = static_cast<int>(v.at("n_layer").as_int());
  t.n_expert = static_cast<int>(v.at("n_expert").as_int());
  t.decode = counts(v.at("decode"), t.n_layer, t.n_expert);
  if (const auto* p = v.find("prefill")) t.prefill = counts(*p, t.n_layer, t.n_expert);
  t.source = path;
  return t;
}

UsageTable UsageTable::uniform(int n_layer, int n_expert) {
  UsageTable t;
  t.n_layer = n_layer;
  t.n_expert = n_expert;
  t.decode.assign(static_cast<std::size_t>(n_layer * n_expert), 1.0);
  t.source = "uniform";
  return t;
}

double UsageTable::score(int layer, int expert) const {
  const auto i = static_cast<std::size_t>(layer * n_expert + expert);
  return decode[i] + (prefill.empty() ? 0.0 : 1e-3 * prefill[i]);
}

Plan make_plan(const PlanRequest& r) {
  if (r.devices.empty()) throw std::invalid_argument("placement: no devices");
  if (r.devices.size() > 2) throw std::invalid_argument("placement: at most two stages");
  const UsageTable uni = UsageTable::uniform(r.n_layer, r.n_expert);
  const UsageTable& use = r.usage && !r.usage->empty() ? *r.usage : uni;
  if (use.n_layer != r.n_layer || use.n_expert != r.n_expert)
    throw std::runtime_error("placement: the usage table does not match the model");
  const std::size_t layer_experts = r.expert_bytes * static_cast<std::size_t>(r.n_expert);

  Plan plan;
  plan.usage_source = use.source;
  // Layer ranges.
  std::vector<std::pair<int, int>> ranges;
  if (r.devices.size() == 1) {
    ranges.push_back({0, r.n_layer});
  } else {
    int split = r.split;
    if (split < 0) {
      // The most layers that fit whole on the first device.
      split = 0;
      for (int s = 1; s < r.n_layer; ++s) {
        const std::size_t need = r.stage_bytes(0, s, false) + layer_experts * static_cast<std::size_t>(s);
        if (need <= r.devices[0].budget) split = s;
      }
      if (split == 0) throw std::runtime_error("placement: no layer fits whole on " + r.devices[0].name);
    }
    if (split <= 0 || split >= r.n_layer) throw std::invalid_argument("placement: bad split");
    ranges.push_back({0, split});
    ranges.push_back({split, r.n_layer});
  }

  plan.resident.assign(static_cast<std::size_t>(r.n_layer), std::vector<std::uint8_t>(static_cast<std::size_t>(r.n_expert), 0));
  double total = 0, kept = 0;
  for (std::size_t si = 0; si < ranges.size(); ++si) {
    Plan::Stage st;
    st.device = r.devices[si];
    st.l0 = ranges[si].first;
    st.l1 = ranges[si].second;
    st.head = si + 1 == ranges.size();
    st.fixed = r.stage_bytes(st.l0, st.l1, st.head);
    if (st.fixed > st.device.budget) {
      throw std::runtime_error("placement: " + st.device.name + " needs " + std::to_string(mib(st.fixed)) +
                               " MiB before experts, budget " + std::to_string(mib(st.device.budget)) + " MiB");
    }
    std::size_t room = st.device.budget - st.fixed;
    const int n_layers = st.l1 - st.l0;
    std::size_t n_fit = room / r.expert_bytes;
    if (r.whole_layers_first && !st.head && n_fit < static_cast<std::size_t>(n_layers * r.n_expert))
      throw std::runtime_error("placement: the layers of " + st.device.name + " do not fit whole");
    // Rank this stage's experts.
    std::vector<std::pair<int, int>> order;
    for (int l = st.l0; l < st.l1; ++l)
      for (int e = 0; e < r.n_expert; ++e) order.push_back({l, e});
    std::stable_sort(order.begin(), order.end(), [&](const auto& a, const auto& b) {
      return use.score(a.first, a.second) > use.score(b.first, b.second);
    });
    n_fit = std::min(n_fit, order.size());
    for (std::size_t i = 0; i < n_fit; ++i)
      plan.resident[static_cast<std::size_t>(order[i].first)][static_cast<std::size_t>(order[i].second)] = 1;
    st.resident_experts = static_cast<int>(n_fit);
    st.margin = room - n_fit * r.expert_bytes;
    plan.host_experts += static_cast<int>(order.size() - n_fit);
    for (int l = st.l0; l < st.l1; ++l) {
      for (int e = 0; e < r.n_expert; ++e) {
        const double c = use.decode[static_cast<std::size_t>(l * r.n_expert + e)];
        total += c;
        if (plan.resident[static_cast<std::size_t>(l)][static_cast<std::size_t>(e)]) kept += c;
      }
    }
    plan.stages.push_back(st);
  }
  plan.host_expert_bytes = static_cast<std::size_t>(plan.host_experts) * r.expert_bytes;
  plan.resident_decode_share = total > 0 ? kept / total : 1.0;
  return plan;
}

std::string Plan::to_json() const {
  json::Value v{json::Object{}};
  json::Array st;
  for (const auto& s : stages) {
    json::Value o{json::Object{}};
    o.set("device", s.device.index);
    o.set("name", s.device.name);
    o.set("layers", json::Array{json::Value(s.l0), json::Value(s.l1 - 1)});
    o.set("head", s.head);
    o.set("budget_mib", static_cast<std::int64_t>(mib(s.device.budget)));
    o.set("fixed_mib", static_cast<std::int64_t>(mib(s.fixed)));
    o.set("resident_experts", s.resident_experts);
    o.set("margin_mib", static_cast<std::int64_t>(mib(s.margin)));
    st.push_back(std::move(o));
  }
  v.set("stages", std::move(st));
  json::Array per_layer;
  for (const auto& l : resident)
    per_layer.push_back(static_cast<std::int64_t>(std::accumulate(l.begin(), l.end(), 0)));
  v.set("resident_per_layer", std::move(per_layer));
  v.set("host_experts", host_experts);
  v.set("host_expert_mib", static_cast<std::int64_t>(mib(host_expert_bytes)));
  v.set("resident_decode_share", resident_decode_share);
  v.set("usage", usage_source);
  return json::dump(v);
}

}  // namespace doli::qwen4
