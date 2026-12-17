// doli-inventory: reads a GGUF file and reports its metadata and tensor
// directory, grouped the way the placement planner sees the model.
//
//   doli-inventory <model.gguf> [--json <out.json>] [--tensors]
//
// The human summary goes to stdout. --json writes the full inventory
// (every metadata value except large tokenizer arrays, every tensor).

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "common/build_info.h"
#include "common/json_writer.h"
#include "gguf/gguf.h"

namespace {

using doli::JsonWriter;
using doli::gguf::Array;
using doli::gguf::GgufFile;
using doli::gguf::TensorInfo;
using doli::gguf::Value;
using doli::gguf::ValueType;

constexpr double kMiB = 1024.0 * 1024.0;
constexpr std::uint64_t kInlineArrayLimit = 256;  // longer arrays are summarised

double mib(std::uint64_t bytes) { return static_cast<double>(bytes) / kMiB; }

// "blk.12.attn_q.weight" -> 12,
// "v.blk.3.attn_qkv.weight" -> 3 (vision encoder blocks)
std::optional<int> layer_of(std::string_view name) {
  if (name.starts_with("v.")) name.remove_prefix(2);
  if (!name.starts_with("blk.")) return std::nullopt;
  name.remove_prefix(4);
  int layer = 0;
  const auto res = std::from_chars(name.data(), name.data() + name.size(), layer);
  if (res.ec != std::errc{} || res.ptr == name.data() || *res.ptr != '.') return std::nullopt;
  return layer;
}

std::string_view category_of(std::string_view name) {
  if (name == "token_embd.weight") return "embedding";
  if (name == "output.weight") return "lm_head";
  if (name.find("_exps.") != std::string_view::npos) return "experts";
  if (name.find("ffn_gate_inp") != std::string_view::npos ||
      name.find("exp_probs_b") != std::string_view::npos) {
    return "router";
  }
  if (name.find(".loop_") != std::string_view::npos) return "loop_controller";
  // Hybrid models (qwen4exp): n-gram tables, MTP block, shared expert,
  // hyper-connection mixers, linear-attention (GDN) and sparse-attention
  // indexer tensors. Inkling has none of these names.
  if (name.starts_with("per_layer_token_embd") || name.find(".ple_") != std::string_view::npos) {
    return "ngram";
  }
  if (name.find(".nextn.") != std::string_view::npos) return "mtp";
  if (name.find("_shexp") != std::string_view::npos) return "shared_expert";
  if (name.find(".hc_") != std::string_view::npos || name.starts_with("output_hc_")) {
    return "hyper_connection";
  }
  if (name.find(".ssm_") != std::string_view::npos ||
      name.find(".attn_qkv_gate") != std::string_view::npos) {
    return "linear_attention";
  }
  if (name.find(".indexer.") != std::string_view::npos) return "indexer";
  if (name.find(".attn_") != std::string_view::npos) return "attention";
  return "other";
}

struct Totals {
  std::uint64_t bytes = 0;
  std::uint64_t count = 0;
  void add(const TensorInfo& t) {
    bytes += t.n_bytes;
    ++count;
  }
};

struct Arch {
  std::string name;
  int block_count = 0;
  int loop_start = 0;
  int loop_end = 0;  // exclusive
  int loop_count = 1;
  std::vector<bool> is_local;  // per stored layer; true = sliding window
  std::int64_t sliding_window = 0;
  std::int64_t head_count_kv = 0;
  std::int64_t key_length = 0;
  std::int64_t value_length = 0;
  bool has_loop = false;
  // Hybrid models: per stored layer, true = recurrent (linear attention);
  // compress ratio > 0 = sparse attention with block-pooled indexer keys.
  std::vector<bool> is_recurrent;
  std::vector<std::int64_t> compress_ratio;
  int nextn_layers = 0;  // trailing MTP blocks
  bool is_clip = false;

  bool is_mtp(int layer) const { return nextn_layers > 0 && layer >= block_count - nextn_layers; }
  // Attention kind of a layer for the summary, or empty when unknown.
  std::string_view attn_kind(int layer) const {
    const auto li = static_cast<std::size_t>(layer);
    if (li < is_recurrent.size()) {
      if (is_recurrent[li]) return "gdn";
      return li < compress_ratio.size() && compress_ratio[li] > 0 ? "qsa" : "full";
    }
    if (li < is_local.size()) return is_local[li] ? "local" : "GLOBAL";
    return {};
  }

  bool in_loop(int layer) const { return has_loop && layer >= loop_start && layer < loop_end; }
  int evaluations(int layer) const { return in_loop(layer) ? loop_count : 1; }
  std::string_view role(int layer) const {
    if (is_mtp(layer)) return "mtp";
    if (!has_loop) return "layer";
    if (layer < loop_start) return "prefix";
    if (layer < loop_end) return "core";
    return "suffix";
  }
};

Arch read_arch(const GgufFile& f) {
  Arch a;
  a.name = std::string(f.require_string("general.architecture"));
  if (a.name == "clip") {
    // Vision projector files keep the encoder's keys under clip.vision.
    a.is_clip = true;
    a.block_count = static_cast<int>(f.get_int("clip.vision.block_count").value_or(0));
    return a;
  }
  const std::string p = a.name + ".";
  a.block_count = static_cast<int>(f.require_int(p + "block_count"));
  a.nextn_layers = static_cast<int>(f.get_int(p + "nextn_predict_layers").value_or(0));
  if (const Array* rec = f.get_array(p + "attention.recurrent_layers")) {
    if (auto b = rec->as_bools()) a.is_recurrent = *b;
  }
  if (const Array* cr = f.get_array(p + "attention.compress_ratios")) {
    if (auto v = cr->as_ints()) a.compress_ratio = *v;
  }
  if (auto s = f.get_int(p + "loop.start")) {
    a.has_loop = true;
    a.loop_start = static_cast<int>(*s);
    a.loop_end = static_cast<int>(f.require_int(p + "loop.end"));
    a.loop_count = static_cast<int>(f.require_int(p + "loop.count"));
  }
  if (const Array* pat = f.get_array(p + "attention.sliding_window_pattern")) {
    if (auto b = pat->as_bools()) a.is_local = *b;
  }
  a.sliding_window = f.get_int(p + "attention.sliding_window").value_or(0);
  if (const Array* kv = f.get_array(p + "attention.head_count_kv")) {
    if (auto v = kv->as_ints(); v && !v->empty()) a.head_count_kv = v->front();
  } else {
    a.head_count_kv = f.get_int(p + "attention.head_count_kv").value_or(0);
  }
  a.key_length = f.get_int(p + "attention.key_length").value_or(0);
  a.value_length = f.get_int(p + "attention.value_length").value_or(0);
  return a;
}

// ---------------------------------------------------------------------------
// Metadata rendering
// ---------------------------------------------------------------------------

void write_value_json(JsonWriter& j, const Value& v) {
  std::visit(
      [&j](const auto& x) {
        using T = std::decay_t<decltype(x)>;
        if constexpr (std::is_same_v<T, Array>) {
          if (x.count > kInlineArrayLimit) {
            j.begin_object()
                .field("array_of", doli::gguf::value_type_name(x.element_type))
                .field("length", x.count)
                .end_object();
          } else if (x.element_type == ValueType::STRING) {
            j.begin_array();
            for (auto s : x.strings) j.value(s);
            j.end_array();
          } else if (auto ints = x.as_ints()) {
            j.begin_array();
            for (auto i : *ints) j.value(i);
            j.end_array();
          } else if (auto fl = x.as_floats()) {
            j.begin_array();
            for (auto d : *fl) j.value(d);
            j.end_array();
          } else if (auto bs = x.as_bools()) {
            j.begin_array();
            for (bool b : *bs) j.value(b);
            j.end_array();
          }
        } else if constexpr (std::is_same_v<T, std::string_view> || std::is_same_v<T, bool>) {
          j.value(x);
        } else if constexpr (std::is_floating_point_v<T>) {
          j.value(static_cast<double>(x));
        } else if constexpr (std::is_signed_v<T>) {
          j.value(static_cast<std::int64_t>(x));
        } else {
          j.value(static_cast<std::uint64_t>(x));
        }
      },
      v);
}

std::string value_text(const Value& v) {
  if (const auto* s = std::get_if<std::string_view>(&v)) {
    std::string out(s->substr(0, 60));
    for (auto& c : out) {
      if (c == '\n') c = ' ';
    }
    if (s->size() > 60) out += "... (" + std::to_string(s->size()) + " chars)";
    return out;
  }
  if (const auto* a = std::get_if<Array>(&v); a && a->count > 32) {
    return std::string("[") + std::string(doli::gguf::value_type_name(a->element_type)) + " x " +
           std::to_string(a->count) + "]";
  }
  JsonWriter j(0);
  write_value_json(j, v);
  return j.str();
}

// ---------------------------------------------------------------------------
// Report
// ---------------------------------------------------------------------------

struct Report {
  std::map<std::string, Totals> by_type;
  std::map<std::string, Totals> by_category;
  std::map<int, std::map<std::string, Totals>> by_layer;  // layer -> category -> totals
  std::map<std::string, Totals> by_role;                  // prefix / core / suffix / global
  Totals all;
};

Report build_report(const GgufFile& f, const Arch& a) {
  Report r;
  for (const auto& t : f.tensors()) {
    r.all.add(t);
    r.by_type[std::string(doli::gguf::type_name(t.type))].add(t);
    const std::string cat(category_of(t.name));
    r.by_category[cat].add(t);
    if (auto layer = layer_of(t.name)) {
      r.by_layer[*layer][cat].add(t);
      r.by_role[std::string(a.role(*layer))].add(t);
    } else {
      r.by_role["global"].add(t);
    }
  }
  return r;
}

std::uint64_t layer_bytes(const std::map<std::string, Totals>& cats) {
  std::uint64_t b = 0;
  for (const auto& [_, t] : cats) b += t.bytes;
  return b;
}

// KV bytes per token for one attention evaluation (K and V), at a storage type.
double kv_bytes_per_token(const Arch& a, double bytes_per_value) {
  return static_cast<double>(a.head_count_kv * (a.key_length + a.value_length)) * bytes_per_value;
}

// Derived figures for hybrid models (qwen4exp): layer kinds, routed-expert
// sizes and per-token cache sizes of the sparse-attention layers.
void print_hybrid(const Arch& a, const Report& r) {
  std::string gdn, qsa;
  int n_gdn = 0, n_qsa = 0;
  std::uint64_t expert_bytes = 0;
  int expert_layers = 0;
  for (int l = 0; l < a.block_count; ++l) {
    if (a.is_mtp(l)) continue;
    const auto k = a.attn_kind(l);
    if (k == "gdn") {
      ++n_gdn;
    } else {
      ++n_qsa;
      qsa += (qsa.empty() ? "" : ",") + std::to_string(l);
    }
    if (auto it = r.by_layer.find(l); it != r.by_layer.end()) {
      if (auto e = it->second.find("experts"); e != it->second.end()) {
        expert_bytes += e->second.bytes;
        ++expert_layers;
      }
    }
  }
  std::printf("\nDerived (%s)\n", a.name.c_str());
  std::printf("  layers           : %d trunk (%d linear attention, %d sparse attention), %d MTP\n",
              a.block_count - a.nextn_layers, n_gdn, n_qsa, a.nextn_layers);
  std::printf("  sparse attention : layers %s\n", qsa.c_str());
  if (expert_layers > 0) {
    std::printf("  routed experts   : %.1f MiB in %d layers, %.1f MiB per layer\n", mib(expert_bytes),
                expert_layers, mib(expert_bytes) / expert_layers);
  }
  // K and V rows of the sparse-attention layers per token, at three storage
  // types: f16, q8_0 (34 bytes per 32 values), nvfp4 (36 bytes per 64 values).
  const double values = static_cast<double>(a.head_count_kv * (a.key_length + a.value_length));
  for (const std::int64_t ctx : {65536LL, 262144LL, 1048576LL}) {
    const double c = static_cast<double>(ctx) * n_qsa / kMiB;
    std::printf("  K/V rows %5lldK  : %8.1f MiB f16, %8.1f MiB q8_0, %8.1f MiB nvfp4\n",
                static_cast<long long>(ctx / 1024), values * 2.0 * c, values * 34.0 / 32.0 * c,
                values * 36.0 / 64.0 * c);
  }
}

void print_summary(const GgufFile& f, const Arch& a, const Report& r, const char* path,
                   bool list_tensors) {
  std::printf("File        : %s\n", path);
  std::printf("Size        : %zu bytes (%.1f MiB)\n", f.file_size(), mib(f.file_size()));
  std::printf("GGUF        : v%u, alignment %llu, data at byte %llu\n", f.version(),
              static_cast<unsigned long long>(f.alignment()),
              static_cast<unsigned long long>(f.data_offset()));
  std::printf("Contents    : %zu metadata keys, %zu tensors, %.3f MiB of tensor data\n\n",
              f.metadata().size(), f.tensors().size(), mib(r.all.bytes));

  std::printf("Metadata\n");
  for (const auto& [k, v] : f.metadata()) {
    std::printf("  %-48.*s %s\n", static_cast<int>(k.size()), k.data(), value_text(v).c_str());
  }

  std::printf("\nBy storage type\n");
  for (const auto& [name, t] : r.by_type) {
    std::printf("  %-10s %5llu tensors %12.1f MiB\n", name.c_str(),
                static_cast<unsigned long long>(t.count), mib(t.bytes));
  }

  std::printf("\nBy category\n");
  for (const auto& [name, t] : r.by_category) {
    std::printf("  %-16s %5llu tensors %12.1f MiB\n", name.c_str(),
                static_cast<unsigned long long>(t.count), mib(t.bytes));
  }

  std::printf("\nBy layer (MiB)\n");
  std::printf("  %5s %-7s %-6s %5s %10s %10s %10s\n", "layer", "role", "attn", "evals", "experts",
              "other", "total");
  for (const auto& [layer, cats] : r.by_layer) {
    const auto total = layer_bytes(cats);
    const auto exp_it = cats.find("experts");
    const std::uint64_t experts = exp_it == cats.end() ? 0 : exp_it->second.bytes;
    std::string_view kind = a.attn_kind(layer);
    if (kind.empty()) kind = "?";
    std::printf("  %5d %-7.*s %-6.*s %5d %10.1f %10.1f %10.1f\n", layer,
                static_cast<int>(a.role(layer).size()), a.role(layer).data(),
                static_cast<int>(kind.size()), kind.data(), a.evaluations(layer), mib(experts),
                mib(total - experts), mib(total));
  }

  std::printf("\nBy placement group (MiB)\n");
  for (const auto& [role, t] : r.by_role) {
    std::printf("  %-8s %5llu tensors %12.1f MiB\n", role.c_str(),
                static_cast<unsigned long long>(t.count), mib(t.bytes));
  }

  if (a.has_loop && !a.is_local.empty()) {
    std::printf("\nDerived (%s)\n", a.name.c_str());
    int evals = 0;
    int global_evals = 0;
    std::string globals;
    for (int l = 0; l < a.block_count; ++l) {
      evals += a.evaluations(l);
      if (static_cast<std::size_t>(l) < a.is_local.size() &&
          !a.is_local[static_cast<std::size_t>(l)]) {
        global_evals += a.evaluations(l);
        globals += (globals.empty() ? "" : ",") + std::to_string(l);
      }
    }
    std::printf("  loop             : layers %d-%d run %d times\n", a.loop_start, a.loop_end - 1,
                a.loop_count);
    std::printf("  evaluations      : %d per token (%d global, %d local)\n", evals, global_evals,
                evals - global_evals);
    std::printf("  global layers    : %s\n", globals.c_str());
    // q8_0 stores 32 values in 34 bytes.
    const double per_tok_f16 = kv_bytes_per_token(a, 2.0);
    const double per_tok_q8 = kv_bytes_per_token(a, 34.0 / 32.0);
    for (const std::int64_t ctx : {32768LL, 65536LL, 131072LL}) {
      const double c = static_cast<double>(ctx);
      std::printf("  global KV %4lldK   : %8.1f MiB f16, %8.1f MiB q8_0\n",
                  static_cast<long long>(ctx / 1024), per_tok_f16 * c * global_evals / kMiB,
                  per_tok_q8 * c * global_evals / kMiB);
    }
    std::printf("  local KV (window %lld): %8.1f MiB f16 (%d evaluations)\n",
                static_cast<long long>(a.sliding_window),
                per_tok_f16 * static_cast<double>(a.sliding_window) * (evals - global_evals) / kMiB,
                evals - global_evals);
  }

  if (!a.is_recurrent.empty()) print_hybrid(a, r);

  if (list_tensors) {
    std::printf("\nTensors\n");
    for (const auto& t : f.tensors()) {
      std::string shape;
      for (std::uint32_t d = 0; d < t.n_dims; ++d) {
        shape += (d ? " x " : "") + std::to_string(t.ne[d]);
      }
      const auto type = doli::gguf::type_name(t.type);
      std::printf("  %-40.*s %-6.*s %-22s %12.3f MiB\n", static_cast<int>(t.name.size()),
                  t.name.data(), static_cast<int>(type.size()), type.data(), shape.c_str(),
                  mib(t.n_bytes));
    }
  }
}

std::string build_json(const GgufFile& f, const Arch& a, const Report& r, const char* path) {
  JsonWriter j;
  j.begin_object();
  j.key("tool").begin_object();
  j.field("name", "doli-inventory");
  j.field("doli_version", doli::build_info().version);
  j.field("git_revision", doli::build_info().git_revision);
  j.end_object();

  j.key("file").begin_object();
  j.field("path", path);
  j.field("size_bytes", static_cast<std::uint64_t>(f.file_size()));
  j.field("gguf_version", f.version());
  j.field("alignment", f.alignment());
  j.field("data_offset", f.data_offset());
  j.field("tensor_count", static_cast<std::uint64_t>(f.tensors().size()));
  j.field("metadata_count", static_cast<std::uint64_t>(f.metadata().size()));
  j.field("tensor_bytes", r.all.bytes);
  j.end_object();

  j.key("metadata").begin_object();
  for (const auto& [k, v] : f.metadata()) {
    j.key(k);
    write_value_json(j, v);
  }
  j.end_object();

  const auto totals = [&j](std::string_view key, const std::map<std::string, Totals>& m) {
    j.key(key).begin_object();
    for (const auto& [name, t] : m) {
      j.key(name).begin_object().field("tensors", t.count).field("bytes", t.bytes).end_object();
    }
    j.end_object();
  };
  totals("by_type", r.by_type);
  totals("by_category", r.by_category);
  totals("by_placement_group", r.by_role);

  j.key("layers").begin_array();
  for (const auto& [layer, cats] : r.by_layer) {
    const std::size_t li = static_cast<std::size_t>(layer);
    j.begin_object();
    j.field("layer", layer);
    j.field("role", a.role(layer));
    if (li < a.is_recurrent.size()) {
      j.field("attention", a.attn_kind(layer));
    } else if (li < a.is_local.size()) {
      j.field("attention", a.is_local[li] ? "local" : "global");
    }
    j.field("evaluations_per_token", a.evaluations(layer));
    j.field("bytes", layer_bytes(cats));
    j.key("by_category").begin_object();
    for (const auto& [cat, t] : cats) j.field(cat, t.bytes);
    j.end_object();
    j.end_object();
  }
  j.end_array();

  j.key("tensors").begin_array();
  for (const auto& t : f.tensors()) {
    j.begin_object();
    j.field("name", t.name);
    j.field("type", doli::gguf::type_name(t.type));
    j.key("shape").begin_array();
    for (std::uint32_t d = 0; d < t.n_dims; ++d) j.value(t.ne[d]);
    j.end_array();
    j.field("offset", t.offset);
    j.field("bytes", t.n_bytes);
    j.field("category", category_of(t.name));
    if (auto layer = layer_of(t.name)) j.field("layer", *layer);
    j.end_object();
  }
  j.end_array();

  j.end_object();
  return j.str() + "\n";
}

void usage() {
  std::fprintf(stderr, "usage: doli-inventory <model.gguf> [--json <out.json>] [--tensors]\n");
}

}  // namespace

int main(int argc, char** argv) {
  const char* model = nullptr;
  const char* json_path = nullptr;
  bool list_tensors = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) {
      json_path = argv[++i];
    } else if (std::strcmp(argv[i], "--tensors") == 0) {
      list_tensors = true;
    } else if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
      usage();
      return 0;
    } else if (model == nullptr && argv[i][0] != '-') {
      model = argv[i];
    } else {
      usage();
      return 2;
    }
  }
  if (model == nullptr) {
    usage();
    return 2;
  }

  try {
    const auto f = GgufFile::open(model);
    const Arch a = read_arch(f);
    const Report r = build_report(f, a);
    print_summary(f, a, r, model, list_tensors);
    if (json_path != nullptr) {
      std::ofstream out(json_path, std::ios::binary);
      out << build_json(f, a, r, model);
      if (!out) {
        std::fprintf(stderr, "doli-inventory: cannot write %s\n", json_path);
        return 1;
      }
      std::printf("\nWrote %s\n", json_path);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "doli-inventory: %s\n", e.what());
    return 1;
  }
  return 0;
}
