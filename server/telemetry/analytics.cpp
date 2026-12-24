#include "telemetry/analytics.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>

#include "telemetry/recorder.h"

namespace doli::server::analytics {

namespace {

constexpr int kVisits = tel::kVisits;
constexpr int kUsed = tel::kExpertsUsed;
constexpr int kCore = tel::kCoreLayers;
constexpr int kStages = tel::kNumStages;
constexpr const char* kStageNames[kStages] = {"prefix", "pass1", "pass2", "pass3", "suffix", "head", "sample"};
constexpr const char* kStageNamesV2[kStages] = {"stage1", "stage2", "head", "cpu_experts", "mtp_draft", "reserved",
                                                "sample"};
// Classes that get their own histogram (control tokens are folded into "all").
constexpr TokenClass kHistClasses[] = {TokenClass::kReasoning, TokenClass::kAnswer, TokenClass::kToolCall};

struct FileCloser {
  void operator()(std::FILE* f) const noexcept { std::fclose(f); }
};
using File = std::unique_ptr<std::FILE, FileCloser>;

File open_file(const std::filesystem::path& p) {
  File f(std::fopen(p.c_str(), "rb"));
  if (!f) throw TraceError("cannot open trace " + p.string());
  return f;
}

json::Value int_array(const std::vector<std::int64_t>& v) {
  json::Array a;
  a.reserve(v.size());
  for (auto x : v) a.emplace_back(x);
  return json::Value(std::move(a));
}

json::Value num_array(const double* v, std::size_t n) {
  json::Array a;
  a.reserve(n);
  for (std::size_t i = 0; i < n; ++i) a.emplace_back(std::isfinite(v[i]) ? v[i] : 0.0);
  return json::Value(std::move(a));
}

std::vector<double> to_doubles(const json::Value* v) {
  std::vector<double> out;
  if (!v || !v->is_array()) return out;
  for (const auto& x : v->as_array()) out.push_back(x.is_number() ? x.as_double() : 0.0);
  return out;
}

std::int64_t int_or(const json::Value& v, std::string_view key, std::int64_t dflt = 0) {
  const json::Value* x = v.find(key);
  return x && x->is_number() ? x->as_int() : dflt;
}

double num_or(const json::Value& v, std::string_view key, double dflt = 0) {
  const json::Value* x = v.find(key);
  return x && x->is_number() ? x->as_double() : dflt;
}

TokenClass frame_class(const std::vector<TokenClass>& classes, std::size_t k) {
  if (classes.empty()) return TokenClass::kAnswer;
  const std::size_t j = std::min(k + 1, classes.size() - 1);
  return classes[j];
}

// Running mean of fixed-size vectors.
struct MeanVec {
  std::vector<double> sum;
  std::int64_t n = 0;
  explicit MeanVec(std::size_t size = 0) : sum(size, 0.0) {}
  void add(const float* v) {
    for (std::size_t i = 0; i < sum.size(); ++i) sum[i] += static_cast<double>(v[i]);
    ++n;
  }
  std::vector<double> mean() const {
    std::vector<double> m(sum.size(), 0.0);
    if (n > 0)
      for (std::size_t i = 0; i < sum.size(); ++i) m[i] = sum[i] / static_cast<double>(n);
    return m;
  }
};

json::Value mean_json(const MeanVec& m) {
  const auto v = m.mean();
  return num_array(v.data(), v.size());
}

}  // namespace

void visit_layer(int visit, int& layer, int& pass) noexcept {
  if (visit < 6) {
    layer = visit;
    pass = 0;
  } else if (visit < 42) {
    layer = 6 + (visit - 6) % kCore;
    pass = 1 + (visit - 6) / kCore;
  } else {
    layer = 18 + (visit - 42);
    pass = 0;
  }
}

// --- Trace files ------------------------------------------------------------

TraceIndex index_trace(const std::filesystem::path& path) {
  auto f = open_file(path);
  tel::TraceHeader h{};
  if (std::fread(&h, sizeof h, 1, f.get()) != 1 || std::memcmp(h.magic, "DOLITRC", 8) != 0) {
    throw TraceError("not a Doli trace: " + path.string());
  }
  if (h.version != 1 || h.frame_size != static_cast<std::uint32_t>(kFrameSize)) {
    throw TraceError("unsupported trace version or frame size: " + path.string());
  }
  std::string meta(h.meta_len, '\0');
  if (h.meta_len && std::fread(meta.data(), 1, h.meta_len, f.get()) != h.meta_len) {
    throw TraceError("truncated trace header: " + path.string());
  }
  TraceIndex idx;
  idx.path = path;
  idx.frames_offset = static_cast<std::int64_t>(sizeof h) + h.meta_len;
  std::error_code ec;
  const auto size = static_cast<std::int64_t>(std::filesystem::file_size(path, ec));
  if (ec) throw TraceError("cannot stat trace " + path.string());
  idx.frame_count = std::max<std::int64_t>(0, (size - idx.frames_offset) / kFrameSize);
  try {
    idx.meta = meta.empty() ? json::Value(json::Object{}) : json::parse(meta);
  } catch (const json::ParseError&) {
    idx.meta = json::Object{};
  }
  return idx;
}

std::string read_frame_bytes(const TraceIndex& idx, std::int64_t start, std::int64_t count) {
  start = std::clamp<std::int64_t>(start, 0, idx.frame_count);
  count = std::clamp<std::int64_t>(count, 0, idx.frame_count - start);
  std::string out(static_cast<std::size_t>(count * kFrameSize), '\0');
  if (count == 0) return out;
  auto f = open_file(idx.path);
  if (std::fseek(f.get(), static_cast<long>(idx.frames_offset + start * kFrameSize), SEEK_SET) != 0 ||
      std::fread(out.data(), 1, out.size(), f.get()) != out.size()) {
    throw TraceError("cannot read frames from " + idx.path.string());
  }
  return out;
}

std::vector<tel::TokenFrame> read_frames(const std::filesystem::path& path) {
  std::vector<tel::TokenFrame> out;
  try {
    tel::TraceReader r(path);
    while (auto f = r.next()) {
      if (f->magic != tel::kFrameMagic) break;
      out.push_back(*f);
    }
  } catch (const std::exception& e) {
    throw TraceError(e.what());
  }
  return out;
}

// --- Per-run aggregates -------------------------------------------------------

namespace {

RunAggregates aggregate_v1(const std::vector<tel::TokenFrame>& frames, const std::vector<TokenClass>& classes) {
  const std::size_t hist_size = static_cast<std::size_t>(kVisits) * kExperts;
  std::map<TokenClass, std::vector<std::int64_t>> hist;
  std::vector<std::int64_t> all(hist_size, 0);
  std::map<TokenClass, std::int64_t> class_tokens;

  MeanVec entropy(kVisits), resid(kVisits);
  std::map<TokenClass, MeanVec> delta12, delta23;
  MeanVec delta12_all(kCore), delta23_all(kCore);
  std::array<double, kCore> overlap12{}, overlap23{}, overlap13{};

  std::array<double, kStages> stage_sum{};
  double hop_sum[2] = {0, 0}, round_sum = 0;
  std::int64_t rounds = 0, spec_rounds = 0, drafted = 0, accepted = 0;
  std::int64_t t2_sum = 0, kv_host_max = 0, tier_b = 0;

  for (std::size_t k = 0; k < frames.size(); ++k) {
    const auto& f = frames[k];
    const TokenClass c = frame_class(classes, k);
    ++class_tokens[c];
    auto& h = hist[c];
    if (h.empty()) h.assign(hist_size, 0);
    float ent[kVisits];
    for (int v = 0; v < kVisits; ++v) {
      for (int e = 0; e < kUsed; ++e) {
        const int x = f.expert[v][e];
        if (x >= kExperts) continue;
        const std::size_t i = static_cast<std::size_t>(v) * kExperts + static_cast<std::size_t>(x);
        ++all[i];
        ++h[i];
      }
      ent[v] = tel::half_to_float(f.router_entropy[v]);
    }
    entropy.add(ent);

    // Expert-set overlap between passes of each core layer (visits 6+i, 18+i, 30+i).
    for (int i = 0; i < kCore; ++i) {
      auto common = [&](int va, int vb) {
        int n = 0;
        for (int a = 0; a < kUsed; ++a)
          for (int b = 0; b < kUsed; ++b) n += f.expert[va][a] == f.expert[vb][b];
        return static_cast<double>(n) / kUsed;
      };
      overlap12[static_cast<std::size_t>(i)] += common(6 + i, 18 + i);
      overlap23[static_cast<std::size_t>(i)] += common(18 + i, 30 + i);
      overlap13[static_cast<std::size_t>(i)] += common(6 + i, 30 + i);
    }

    if (f.flags & tel::kTierB) {
      ++tier_b;
      resid.add(f.resid_norm);
      delta12_all.add(f.loop_delta[0]);
      delta23_all.add(f.loop_delta[1]);
      auto& d12 = delta12.try_emplace(c, kCore).first->second;
      auto& d23 = delta23.try_emplace(c, kCore).first->second;
      d12.add(f.loop_delta[0]);
      d23.add(f.loop_delta[1]);
    }

    // A round starts at row 0; its rows share the stage and round times.
    if (f.mtp_row == 0) {
      ++rounds;
      for (int s = 0; s < kStages; ++s) stage_sum[static_cast<std::size_t>(s)] += f.stage_ms[s];
      hop_sum[0] += f.hop_ms[0];
      hop_sum[1] += f.hop_ms[1];
      round_sum += f.round_ms;
      if (f.mtp_len > 0) {
        ++spec_rounds;
        drafted += f.mtp_len;
        accepted += f.mtp_accepted;
      }
    }
    t2_sum += f.t2_layers;
    kv_host_max = std::max<std::int64_t>(kv_host_max, f.kv_host_blocks);
  }

  const auto n = static_cast<std::int64_t>(frames.size());
  RunAggregates out;

  json::Value eh = json::Object{};
  eh.set("visits", kVisits);
  eh.set("experts", kExperts);
  json::Value tokens = json::Object{};
  tokens.set("all", n);
  json::Value cls = json::Object{};
  cls.set("all", int_array(all));
  for (const TokenClass c : kHistClasses) {
    const auto it = hist.find(c);
    if (it == hist.end()) continue;
    cls.set(to_string(c), int_array(it->second));
    tokens.set(to_string(c), class_tokens[c]);
  }
  eh.set("tokens", tokens);
  eh.set("classes", cls);
  out.expert_hist = eh;

  json::Value ls = json::Object{};
  ls.set("frame_version", 1);
  ls.set("frames", n);
  ls.set("tier_b_frames", tier_b);
  ls.set("router_entropy", mean_json(entropy));
  ls.set("resid_norm", mean_json(resid));
  json::Value ld = json::Object{};
  ld.set("pass12", mean_json(delta12_all));
  ld.set("pass23", mean_json(delta23_all));
  json::Value ld_cls = json::Object{};
  for (const TokenClass c : kHistClasses) {
    const auto a = delta12.find(c);
    if (a == delta12.end()) continue;
    json::Value x = json::Object{};
    x.set("tier_b_frames", a->second.n);
    x.set("pass12", mean_json(a->second));
    x.set("pass23", mean_json(delta23.at(c)));
    ld_cls.set(to_string(c), x);
  }
  ld.set("classes", ld_cls);
  ls.set("loop_delta", ld);
  json::Value ov = json::Object{};
  for (auto* arr : {&overlap12, &overlap23, &overlap13}) {
    if (n > 0)
      for (auto& x : *arr) x /= static_cast<double>(n);
  }
  ov.set("pass12", num_array(overlap12.data(), kCore));
  ov.set("pass23", num_array(overlap23.data(), kCore));
  ov.set("pass13", num_array(overlap13.data(), kCore));
  ls.set("routing_overlap", ov);
  out.loop_stats = ls;

  json::Value tp = json::Object{};
  tp.set("tokens", n);
  tp.set("rounds", rounds);
  json::Value per_token = json::Object{};
  double total = 0;
  for (int s = 0; s < kStages; ++s) total += stage_sum[static_cast<std::size_t>(s)];
  total += hop_sum[0] + hop_sum[1];
  for (int s = 0; s < kStages; ++s) {
    per_token.set(kStageNames[s], n > 0 ? stage_sum[static_cast<std::size_t>(s)] / static_cast<double>(n) : 0.0);
  }
  per_token.set("hop_edge_core", n > 0 ? hop_sum[0] / static_cast<double>(n) : 0.0);
  per_token.set("hop_core_edge", n > 0 ? hop_sum[1] / static_cast<double>(n) : 0.0);
  tp.set("ms_per_token", per_token);
  tp.set("stage_ms_total", total);
  tp.set("round_ms_total", round_sum);
  tp.set("wall_ms_per_token", n > 0 ? round_sum / static_cast<double>(n) : 0.0);
  json::Value spec = json::Object{};
  spec.set("rounds", spec_rounds);
  spec.set("drafted", drafted);
  spec.set("accepted", accepted);
  tp.set("speculative", spec);
  json::Value spill = json::Object{};
  spill.set("t2_layers_mean", n > 0 ? static_cast<double>(t2_sum) / static_cast<double>(n) : 0.0);
  spill.set("kv_host_blocks_max", kv_host_max);
  tp.set("spill", spill);
  out.throughput_breakdown = tp;
  return out;
}

// Version 2 (Qwen4-35B-A3B): 40 visits, one per layer; no loop. Tier hits
// (experts of the top-8 resident in VRAM or not) and QSA statistics take the
// loop's place in loop_stats.
RunAggregates aggregate_v2(const std::vector<tel::TokenFrame>& frames, const std::vector<TokenClass>& classes) {
  constexpr int V = tel::kQwen4Visits, E = kExpertsQwen4, Q = tel::kQsaLayers, H = tel::kQsaHeads,
                B = tel::kQsaDistBins;
  const std::size_t hist_size = static_cast<std::size_t>(V) * E;
  std::map<TokenClass, std::vector<std::int64_t>> hist;
  std::vector<std::int64_t> all(hist_size, 0);
  std::map<TokenClass, std::int64_t> class_tokens;
  MeanVec entropy(V), resid(V), cold(V), host_rows(Q), attn(static_cast<std::size_t>(Q) * H),
      select(static_cast<std::size_t>(Q) * B);
  std::map<TokenClass, MeanVec> cold_cls;
  std::array<double, kStages> stage_sum{};
  double hop_sum = 0, round_sum = 0, kv_vram_sum = 0, kv_host_sum = 0;
  std::int64_t rounds = 0, spec_rounds = 0, drafted = 0, accepted = 0, t2_sum = 0, kv_host_max = 0, tier_b = 0;
  std::int64_t cold_total = 0;

  for (std::size_t k = 0; k < frames.size(); ++k) {
    const tel::TokenFrameV2 f = tel::as_v2(frames[k]);
    const TokenClass c = frame_class(classes, k);
    ++class_tokens[c];
    auto& h = hist[c];
    if (h.empty()) h.assign(hist_size, 0);
    float ent[V], cv[V];
    for (int v = 0; v < V; ++v) {
      for (int e = 0; e < kUsed; ++e) {
        const int x = f.expert[v][e];
        const std::size_t i = static_cast<std::size_t>(v) * E + static_cast<std::size_t>(x);
        ++all[i];
        ++h[i];
      }
      ent[v] = tel::half_to_float(f.router_entropy[v]);
      cv[v] = static_cast<float>(f.cold[v]);
      cold_total += f.cold[v];
    }
    entropy.add(ent);
    cold.add(cv);
    cold_cls.try_emplace(c, V).first->second.add(cv);
    float hr[Q];
    for (int q = 0; q < Q; ++q) hr[q] = static_cast<float>(f.qsa_host_rows[q]);
    host_rows.add(hr);
    if (f.flags & tel::kTierB) {
      ++tier_b;
      resid.add(f.resid_norm);
      float a[Q * H], sel[Q * B];
      for (int q = 0; q < Q; ++q) {
        for (int hd = 0; hd < H; ++hd) a[q * H + hd] = tel::half_to_float(f.attn_entropy[q][hd]);
        for (int b = 0; b < B; ++b) sel[q * B + b] = tel::half_to_float(f.qsa_select[q][b]);
      }
      attn.add(a);
      select.add(sel);
      kv_vram_sum += static_cast<double>(f.kv_rows_vram);
      kv_host_sum += static_cast<double>(f.kv_rows_host);
    }
    if (f.mtp_row == 0) {
      ++rounds;
      for (int st = 0; st < kStages; ++st) stage_sum[static_cast<std::size_t>(st)] += f.stage_ms[st];
      hop_sum += f.hop_ms[0];
      round_sum += f.round_ms;
      if (f.mtp_len > 0) {
        ++spec_rounds;
        drafted += f.mtp_len;
        accepted += f.mtp_accepted;
      }
    }
    t2_sum += f.t2_layers;
    kv_host_max = std::max<std::int64_t>(kv_host_max, f.kv_host_blocks);
  }

  const auto n = static_cast<std::int64_t>(frames.size());
  const double dn = n > 0 ? static_cast<double>(n) : 1.0;
  RunAggregates out;

  json::Value eh = json::Object{};
  eh.set("visits", V);
  eh.set("experts", E);
  json::Value tokens = json::Object{};
  tokens.set("all", n);
  json::Value cls = json::Object{};
  cls.set("all", int_array(all));
  for (const TokenClass c : kHistClasses) {
    const auto it = hist.find(c);
    if (it == hist.end()) continue;
    cls.set(to_string(c), int_array(it->second));
    tokens.set(to_string(c), class_tokens[c]);
  }
  eh.set("tokens", tokens);
  eh.set("classes", cls);
  out.expert_hist = eh;

  json::Value ls = json::Object{};
  ls.set("frame_version", 2);
  ls.set("frames", n);
  ls.set("tier_b_frames", tier_b);
  ls.set("router_entropy", mean_json(entropy));
  ls.set("resid_norm", mean_json(resid));
  // Tier hits per token (qwen4_spec 11): routed experts found in VRAM.
  json::Value tiers = json::Object{};
  tiers.set("cold_per_visit", mean_json(cold));
  const double slots = static_cast<double>(n) * V * kUsed;
  tiers.set("vram_share", n > 0 ? 1.0 - static_cast<double>(cold_total) / slots : 0.0);
  tiers.set("cold_per_token", static_cast<double>(cold_total) / dn);
  json::Value tc = json::Object{};
  for (const TokenClass c : kHistClasses) {
    const auto it = cold_cls.find(c);
    if (it == cold_cls.end()) continue;
    json::Value x = json::Object{};
    x.set("frames", it->second.n);
    x.set("cold_per_visit", mean_json(it->second));
    tc.set(to_string(c), x);
  }
  tiers.set("classes", tc);
  ls.set("tiers", tiers);
  // QSA: selection by distance, attention entropy, rows read from host RAM.
  json::Value qsa = json::Object{};
  qsa.set("layers", Q);
  qsa.set("heads", H);
  qsa.set("bins", json::Value(json::Array{json::Value("4k"), json::Value("32k"), json::Value("256k"),
                                          json::Value("beyond")}));
  qsa.set("select", mean_json(select));        // Q x B, row-major
  qsa.set("attn_entropy", mean_json(attn));    // Q x H, row-major
  qsa.set("host_rows", mean_json(host_rows));  // per layer, per token
  qsa.set("kv_rows_vram", tier_b > 0 ? kv_vram_sum / static_cast<double>(tier_b) : 0.0);
  qsa.set("kv_rows_host", tier_b > 0 ? kv_host_sum / static_cast<double>(tier_b) : 0.0);
  ls.set("qsa", qsa);
  out.loop_stats = ls;

  json::Value tp = json::Object{};
  tp.set("tokens", n);
  tp.set("rounds", rounds);
  json::Value per_token = json::Object{};
  double total = hop_sum;
  for (int st = 0; st < kStages; ++st) {
    if (st == tel::kReserved5) continue;
    total += stage_sum[static_cast<std::size_t>(st)];
    per_token.set(kStageNamesV2[st], stage_sum[static_cast<std::size_t>(st)] / dn);
  }
  per_token.set("hop_stage12", hop_sum / dn);
  tp.set("ms_per_token", per_token);
  tp.set("stage_ms_total", total);
  tp.set("round_ms_total", round_sum);
  tp.set("wall_ms_per_token", round_sum / dn);
  json::Value spec = json::Object{};
  spec.set("rounds", spec_rounds);
  spec.set("drafted", drafted);
  spec.set("accepted", accepted);
  tp.set("speculative", spec);
  json::Value spill = json::Object{};
  spill.set("t2_layers_mean", static_cast<double>(t2_sum) / dn);
  spill.set("kv_host_blocks_max", kv_host_max);
  spill.set("cold_experts_per_token", static_cast<double>(cold_total) / dn);
  tp.set("spill", spill);
  out.throughput_breakdown = tp;
  return out;
}

}  // namespace

RunAggregates aggregate_run(const std::vector<tel::TokenFrame>& frames, const std::vector<TokenClass>& classes) {
  if (!frames.empty() && frames.front().version == tel::kFrameVersion2) return aggregate_v2(frames, classes);
  return aggregate_v1(frames, classes);
}

// --- Merging across runs ------------------------------------------------------

json::Value merge_expert_hist(const std::vector<json::Value>& rows) {
  // The shape of the first run's histogram (48 x 128 for Inkling, 40 x 256
  // for Qwen4); runs of another shape are left out.
  std::int64_t visits = kVisits, experts = kExperts;
  for (const auto& r : rows) {
    if (r.find("classes")) {
      visits = int_or(r, "visits", kVisits);
      experts = int_or(r, "experts", kExperts);
      break;
    }
  }
  const std::size_t hist_size = static_cast<std::size_t>(visits * experts);
  std::map<std::string, std::vector<std::int64_t>> sums;
  std::map<std::string, std::int64_t> tokens;
  std::int64_t runs = 0;
  for (const auto& r : rows) {
    const json::Value* cls = r.find("classes");
    if (!cls || !cls->is_object()) continue;
    if (int_or(r, "visits", kVisits) != visits || int_or(r, "experts", kExperts) != experts) continue;
    ++runs;
    for (const auto& [name, arr] : cls->as_object()) {
      if (!arr.is_array() || arr.size() != hist_size) continue;
      auto& s = sums[name];
      if (s.empty()) s.assign(hist_size, 0);
      std::size_t i = 0;
      for (const auto& x : arr.as_array()) s[i++] += x.as_int();
    }
    if (const json::Value* t = r.find("tokens"); t && t->is_object()) {
      for (const auto& [name, v] : t->as_object()) tokens[name] += v.as_int();
    }
  }
  json::Value out = json::Object{};
  out.set("runs", runs);
  out.set("visits", visits);
  out.set("experts", experts);
  json::Value t = json::Object{};
  for (const auto& [k, v] : tokens) t.set(k, v);
  out.set("tokens", t);
  json::Value c = json::Object{};
  for (const auto& [k, v] : sums) c.set(k, int_array(v));
  out.set("classes", c);
  return out;
}

namespace {

// Weighted mean of equally long arrays.
struct WeightedVec {
  std::vector<double> sum;
  double w = 0;
  void add(const json::Value* arr, double weight) {
    const auto v = to_doubles(arr);
    if (v.empty() || weight <= 0) return;
    if (sum.empty()) sum.assign(v.size(), 0.0);
    if (v.size() != sum.size()) return;
    for (std::size_t i = 0; i < v.size(); ++i) sum[i] += v[i] * weight;
    w += weight;
  }
  json::Value json() const {
    std::vector<double> m(sum.size(), 0.0);
    if (w > 0)
      for (std::size_t i = 0; i < sum.size(); ++i) m[i] = sum[i] / w;
    return num_array(m.data(), m.size());
  }
};

const json::Value* path(const json::Value& v, std::initializer_list<std::string_view> keys) {
  const json::Value* cur = &v;
  for (const auto k : keys) {
    if (!cur->is_object()) return nullptr;
    cur = cur->find(k);
    if (!cur) return nullptr;
  }
  return cur;
}

}  // namespace

json::Value merge_loop_stats(const std::vector<json::Value>& rows) {
  WeightedVec entropy, resid, d12, d23, o12, o23, o13;
  std::map<std::string, std::pair<WeightedVec, WeightedVec>> cls;
  std::map<std::string, std::int64_t> cls_frames;
  std::int64_t frames = 0, tier_b = 0;
  // Version 2 (Qwen4): tier hits and QSA statistics.
  const std::int64_t version = rows.empty() ? 1 : int_or(rows.front(), "frame_version", 1);
  WeightedVec cold, host_rows, select, attn;
  std::map<std::string, WeightedVec> cold_cls;
  std::map<std::string, std::int64_t> cold_cls_frames;
  double vram_share = 0, cold_tok = 0, kv_vram = 0, kv_host = 0;
  for (const auto& r : rows) {
    if (int_or(r, "frame_version", 1) != version) continue;  // another model's runs
    const auto n = static_cast<double>(int_or(r, "frames"));
    const auto nb = static_cast<double>(int_or(r, "tier_b_frames"));
    if (version == 2) {
      cold.add(path(r, {"tiers", "cold_per_visit"}), n);
      if (const json::Value* v = path(r, {"tiers", "vram_share"}); v && v->is_number()) vram_share += v->as_double() * n;
      if (const json::Value* v = path(r, {"tiers", "cold_per_token"}); v && v->is_number()) cold_tok += v->as_double() * n;
      if (const json::Value* c = path(r, {"tiers", "classes"}); c && c->is_object()) {
        for (const auto& [name, x] : c->as_object()) {
          const auto w = static_cast<double>(int_or(x, "frames"));
          cold_cls[name].add(x.find("cold_per_visit"), w);
          cold_cls_frames[name] += int_or(x, "frames");
        }
      }
      host_rows.add(path(r, {"qsa", "host_rows"}), n);
      select.add(path(r, {"qsa", "select"}), nb);
      attn.add(path(r, {"qsa", "attn_entropy"}), nb);
      if (const json::Value* v = path(r, {"qsa", "kv_rows_vram"}); v && v->is_number()) kv_vram += v->as_double() * nb;
      if (const json::Value* v = path(r, {"qsa", "kv_rows_host"}); v && v->is_number()) kv_host += v->as_double() * nb;
    }
    frames += int_or(r, "frames");
    tier_b += int_or(r, "tier_b_frames");
    entropy.add(r.find("router_entropy"), n);
    resid.add(r.find("resid_norm"), nb);
    d12.add(path(r, {"loop_delta", "pass12"}), nb);
    d23.add(path(r, {"loop_delta", "pass23"}), nb);
    o12.add(path(r, {"routing_overlap", "pass12"}), n);
    o23.add(path(r, {"routing_overlap", "pass23"}), n);
    o13.add(path(r, {"routing_overlap", "pass13"}), n);
    if (const json::Value* c = path(r, {"loop_delta", "classes"}); c && c->is_object()) {
      for (const auto& [name, x] : c->as_object()) {
        const auto w = static_cast<double>(int_or(x, "tier_b_frames"));
        cls[name].first.add(x.find("pass12"), w);
        cls[name].second.add(x.find("pass23"), w);
        cls_frames[name] += int_or(x, "tier_b_frames");
      }
    }
  }
  json::Value out = json::Object{};
  out.set("frame_version", version);
  out.set("runs", static_cast<std::int64_t>(rows.size()));
  out.set("frames", frames);
  out.set("tier_b_frames", tier_b);
  out.set("router_entropy", entropy.json());
  out.set("resid_norm", resid.json());
  if (version == 2) {
    const double dn = frames > 0 ? static_cast<double>(frames) : 1.0;
    const double db = tier_b > 0 ? static_cast<double>(tier_b) : 1.0;
    json::Value tiers = json::Object{};
    tiers.set("cold_per_visit", cold.json());
    tiers.set("vram_share", vram_share / dn);
    tiers.set("cold_per_token", cold_tok / dn);
    json::Value tc = json::Object{};
    for (const auto& [name, w] : cold_cls) {
      json::Value x = json::Object{};
      x.set("frames", cold_cls_frames[name]);
      x.set("cold_per_visit", w.json());
      tc.set(name, x);
    }
    tiers.set("classes", tc);
    out.set("tiers", tiers);
    json::Value qsa = json::Object{};
    qsa.set("layers", tel::kQsaLayers);
    qsa.set("heads", tel::kQsaHeads);
    qsa.set("bins", json::Value(json::Array{json::Value("4k"), json::Value("32k"), json::Value("256k"),
                                            json::Value("beyond")}));
    qsa.set("select", select.json());
    qsa.set("attn_entropy", attn.json());
    qsa.set("host_rows", host_rows.json());
    qsa.set("kv_rows_vram", kv_vram / db);
    qsa.set("kv_rows_host", kv_host / db);
    out.set("qsa", qsa);
    return out;
  }
  json::Value ld = json::Object{};
  ld.set("pass12", d12.json());
  ld.set("pass23", d23.json());
  json::Value lc = json::Object{};
  for (const auto& [name, p] : cls) {
    json::Value x = json::Object{};
    x.set("tier_b_frames", cls_frames[name]);
    x.set("pass12", p.first.json());
    x.set("pass23", p.second.json());
    lc.set(name, x);
  }
  ld.set("classes", lc);
  out.set("loop_delta", ld);
  json::Value ov = json::Object{};
  ov.set("pass12", o12.json());
  ov.set("pass23", o23.json());
  ov.set("pass13", o13.json());
  out.set("routing_overlap", ov);
  return out;
}

json::Value merge_throughput(const std::vector<json::Value>& rows) {
  std::int64_t tokens = 0, rounds = 0, spec_rounds = 0, drafted = 0, accepted = 0, kv_host_max = 0;
  double stage_total = 0, round_total = 0, t2_weighted = 0;
  std::map<std::string, double> per_token_sum;
  std::vector<std::string> order;
  for (const auto& r : rows) {
    const auto n = int_or(r, "tokens");
    tokens += n;
    rounds += int_or(r, "rounds");
    stage_total += num_or(r, "stage_ms_total");
    round_total += num_or(r, "round_ms_total");
    if (const json::Value* p = r.find("ms_per_token"); p && p->is_object()) {
      for (const auto& [k, v] : p->as_object()) {
        if (!per_token_sum.count(k)) order.push_back(k);
        per_token_sum[k] += v.as_double() * static_cast<double>(n);
      }
    }
    if (const json::Value* s = r.find("speculative"); s && s->is_object()) {
      spec_rounds += int_or(*s, "rounds");
      drafted += int_or(*s, "drafted");
      accepted += int_or(*s, "accepted");
    }
    if (const json::Value* s = r.find("spill"); s && s->is_object()) {
      t2_weighted += num_or(*s, "t2_layers_mean") * static_cast<double>(n);
      kv_host_max = std::max(kv_host_max, int_or(*s, "kv_host_blocks_max"));
    }
  }
  const double dn = tokens > 0 ? static_cast<double>(tokens) : 1.0;
  json::Value out = json::Object{};
  out.set("runs", static_cast<std::int64_t>(rows.size()));
  out.set("tokens", tokens);
  out.set("rounds", rounds);
  json::Value pt = json::Object{};
  for (const auto& k : order) pt.set(k, per_token_sum[k] / dn);
  out.set("ms_per_token", pt);
  // Share of GPU stage + hop time per stage.
  json::Value share = json::Object{};
  double sum = 0;
  for (const auto& k : order)
    if (k != "sample") sum += per_token_sum[k];
  for (const auto& k : order)
    if (k != "sample") share.set(k, sum > 0 ? per_token_sum[k] / sum : 0.0);
  out.set("gpu_share", share);
  out.set("stage_ms_total", stage_total);
  out.set("round_ms_total", round_total);
  out.set("wall_ms_per_token", round_total / dn);
  out.set("tokens_per_s", round_total > 0 ? static_cast<double>(tokens) * 1000.0 / round_total : 0.0);
  json::Value spec = json::Object{};
  spec.set("rounds", spec_rounds);
  spec.set("drafted", drafted);
  spec.set("accepted", accepted);
  spec.set("acceptance", drafted > 0 ? static_cast<double>(accepted) / static_cast<double>(drafted) : 0.0);
  out.set("speculative", spec);
  json::Value spill = json::Object{};
  spill.set("t2_layers_mean", t2_weighted / dn);
  spill.set("kv_host_blocks_max", kv_host_max);
  out.set("spill", spill);
  return out;
}

// --- Co-activation --------------------------------------------------------------

json::Value coactivation(const std::vector<std::filesystem::path>& traces, int visit, int top) {
  // The first frame read fixes the layout (frame version); frames of the
  // other version are skipped.
  int version = 0, visits = kVisits, n_experts = kExperts;
  std::vector<std::int64_t> pairs, per_expert;
  std::int64_t frames = 0;
  for (const auto& p : traces) {
    std::vector<tel::TokenFrame> fs;
    try {
      fs = read_frames(p);
    } catch (const TraceError&) {
      continue;  // a deleted or unreadable trace is skipped
    }
    for (const auto& f : fs) {
      if (version == 0) {
        version = f.version;
        visits = version == tel::kFrameVersion2 ? tel::kQwen4Visits : kVisits;
        n_experts = version == tel::kFrameVersion2 ? kExpertsQwen4 : kExperts;
        if (visit < 0 || visit >= visits) throw TraceError("visit must be in [0, " + std::to_string(visits - 1) + "]");
        pairs.assign(static_cast<std::size_t>(n_experts) * static_cast<std::size_t>(n_experts), 0);
        per_expert.assign(static_cast<std::size_t>(n_experts), 0);
      }
      if (f.version != version) continue;
      ++frames;
      std::uint8_t e[kUsed];
      if (version == tel::kFrameVersion2) std::memcpy(e, tel::as_v2(f).expert[visit], kUsed);
      else std::memcpy(e, f.expert[visit], kUsed);
      for (int a = 0; a < kUsed; ++a) {
        if (e[a] >= n_experts) continue;
        ++per_expert[e[a]];
        for (int b = a + 1; b < kUsed; ++b) {
          if (e[b] >= n_experts) continue;
          const int lo = std::min(e[a], e[b]), hi = std::max(e[a], e[b]);
          ++pairs[static_cast<std::size_t>(lo) * static_cast<std::size_t>(n_experts) + static_cast<std::size_t>(hi)];
        }
      }
    }
  }
  if (version == 0) {
    if (visit < 0 || visit >= kVisits) throw TraceError("visit must be in [0, 47]");
    per_expert.assign(kExperts, 0);
  }
  std::vector<std::pair<std::int64_t, int>> nz;
  for (std::size_t i = 0; i < pairs.size(); ++i)
    if (pairs[i] > 0) nz.emplace_back(pairs[i], static_cast<int>(i));
  std::sort(nz.begin(), nz.end(), [](const auto& a, const auto& b) {
    return a.first != b.first ? a.first > b.first : a.second < b.second;
  });
  if (top > 0 && nz.size() > static_cast<std::size_t>(top)) nz.resize(static_cast<std::size_t>(top));
  json::Value out = json::Object{};
  int layer = visit, pass = 0;
  if (version != tel::kFrameVersion2) visit_layer(visit, layer, pass);
  out.set("visit", visit);
  out.set("layer", layer);
  out.set("pass", pass);
  out.set("runs", static_cast<std::int64_t>(traces.size()));
  out.set("frames", frames);
  out.set("experts", int_array(per_expert));
  json::Array ps;
  for (const auto& [count, idx] : nz) {
    json::Array t;
    t.emplace_back(idx / n_experts);
    t.emplace_back(idx % n_experts);
    t.emplace_back(count);
    ps.emplace_back(std::move(t));
  }
  out.set("pairs", json::Value(std::move(ps)));
  return out;
}

}  // namespace doli::server::analytics
