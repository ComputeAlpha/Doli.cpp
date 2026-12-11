#include "store/settings.h"

#include <cmath>

#include "common/log.h"
#include "db/pg.h"

namespace doli::server {

namespace settings {

namespace {

json::Value obj(std::initializer_list<std::pair<const char*, json::Value>> kv) {
  json::Value v = json::Object{};
  for (const auto& [k, x] : kv) v.set(k, x);
  return v;
}

bool is_effort(const json::Value& v) {
  if (v.is_number()) return v.as_double() >= 0.0 && v.as_double() <= 0.99;
  if (!v.is_string()) return false;
  static const char* kNames[] = {"none", "minimal", "low", "medium", "high", "xhigh", "max"};
  for (const char* n : kNames)
    if (v.as_string() == n) return true;
  return false;
}

// Range and enum checks for leaves, by dotted path. Shape and types come
// from the defaults.
void check_leaf(const std::string& path, const json::Value& v) {
  auto range = [&](double lo, double hi) {
    const double x = v.as_double();
    if (!std::isfinite(x) || x < lo || x > hi) {
      throw SettingsError(path + ": must be in [" + json::format_double(lo) + ", " +
                          json::format_double(hi) + "]");
    }
  };
  auto integer = [&] {
    if (!v.is_int()) throw SettingsError(path + ": must be an integer");
  };
  if (path == "sampler.temperature") range(0, 5);
  else if (path == "sampler.top_p") range(0.01, 1);
  else if (path == "sampler.top_k") { integer(); range(0, 32); }
  else if (path == "sampler.min_p") range(0, 1);
  else if (path == "sampler.repeat_penalty") range(0.5, 3);
  else if (path == "sampler.presence_penalty" || path == "sampler.frequency_penalty") range(-2, 2);
  else if (path == "sampler.penalty_last_n") { integer(); range(0, 8192); }
  else if (path == "max_tokens") { integer(); range(16, 131072); }
  else if (path == "context_mode") {
    const auto& s = v.as_string();
    if (s != "32k" && s != "64k" && s != "128k") throw SettingsError(path + ": must be 32k, 64k or 128k");
  } else if (path == "kv_precision") {
    const auto& s = v.as_string();
    if (s != "auto" && s != "f16" && s != "q8_0") throw SettingsError(path + ": must be auto, f16 or q8_0");
  } else if (path == "reasoning_effort.adhoc" || path == "reasoning_effort.project" ||
             path == "reasoning_effort.think_harder") {
    if (!is_effort(v)) {
      throw SettingsError(path + ": must be none, minimal, low, medium, high, xhigh, max or a number in [0, 0.99]");
    }
  } else if (path == "telemetry.tier_b_every") { integer(); range(0, 4096); }
  else if (path == "telemetry.live_fps") { integer(); range(1, 120); }
  else if (path == "vision.max_image_tokens") { integer(); range(1, 4096); }
  else if (path == "agent.max_tool_rounds") { integer(); range(0, 32); }
  else if (path == "agent.tool_result_tokens") { integer(); range(256, 32768); }
  else if (path == "agent.summary_tokens") { integer(); range(128, 8192); }
  else if (path == "budget.system_tools") { integer(); range(512, 16384); }
  else if (path == "budget.retrieved") { integer(); range(1024, 65536); }
  else if (path == "web_search.base_url") {
    const auto& s = v.as_string();
    if (s.rfind("https://", 0) != 0 && s.rfind("http://127.0.0.1", 0) != 0 && s.rfind("http://localhost", 0) != 0)
      throw SettingsError(path + ": must be an https:// URL (or http://127.0.0.1 for tests)");
  }
  else if (path == "web_search.max_results") { integer(); range(1, 10); }
  else if (path == "web_search.timeout_ms") { integer(); range(1000, 120000); }
  else if (path == "web_search.fetch_max_chars") { integer(); range(1000, 200000); }
  else if (path == "table_query.statement_timeout_ms") { integer(); range(100, 60000); }
  else if (path == "table_query.max_rows") { integer(); range(1, 1000); }
  else if (path == "retrieval.chunk_tokens") { integer(); range(64, 4096); }
  else if (path == "retrieval.chunk_overlap") { integer(); range(0, 1024); }
  else if (path == "retrieval.dense_k" || path == "retrieval.sparse_k") { integer(); range(1, 400); }
  else if (path == "retrieval.fuse_keep") { integer(); range(1, 200); }
  else if (path == "retrieval.rerank_keep") { integer(); range(1, 50); }
  else if (path == "retrieval.rerank_max_tokens") { integer(); range(32, 4096); }
  else if (path == "retrieval.min_score") range(0, 1);
  else if (path == "retrieval.context_tokens") { integer(); range(256, 65536); }
  else if (path == "retrieval.ef_search") { integer(); range(10, 1000); }
  else if (path == "retrieval.follow_up_words") { integer(); range(0, 100); }
  else if (path == "retrieval.ts_config") {
    const auto& s = v.as_string();
    if (s != "english" && s != "simple") throw SettingsError(path + ": must be english or simple");
  } else if (path == "retrieval.query_instruction") {
    if (v.as_string().size() > 1000) throw SettingsError(path + ": at most 1000 bytes");
  }
}

bool same_kind(const json::Value& a, const json::Value& b) {
  if (a.is_number() && b.is_number()) return true;  // integer fields are checked per leaf
  return a.kind() == b.kind();
}

// Merges `patch` into `cur` following the shape of `shape` (the defaults).
json::Value merge_into(const json::Value& shape, const json::Value& cur, const json::Value& patch,
                       const std::string& prefix) {
  if (!patch.is_object()) throw SettingsError((prefix.empty() ? "settings" : prefix) + ": must be an object");
  json::Value out = cur;
  for (const auto& [key, val] : patch.as_object()) {
    const std::string path = prefix.empty() ? key : prefix + "." + key;
    const json::Value* sh = shape.find(key);
    if (!sh) throw SettingsError(path + ": unknown setting");
    // Nullable leaves: drafter (null = the mode's default).
    if (path == "drafter") {
      if (!val.is_null() && !val.is_bool()) throw SettingsError(path + ": must be true, false or null");
      out.set(key, val);
      continue;
    }
    // Effort leaves take a name or a number.
    if (prefix == "reasoning_effort") {
      check_leaf(path, val);
      out.set(key, val);
      continue;
    }
    if (sh->is_object()) {
      const json::Value* c = cur.find(key);
      out.set(key, merge_into(*sh, c ? *c : *sh, val, path));
      continue;
    }
    if (!same_kind(*sh, val)) {
      const char* want = sh->is_number() ? "a number" : sh->is_bool() ? "true or false" : "a string";
      throw SettingsError(path + ": must be " + std::string(want));
    }
    check_leaf(path, val);
    out.set(key, val);
  }
  return out;
}

}  // namespace

json::Value defaults() {
  // Sampling defaults are the model file's (spec 3.1): temperature 1.0,
  // top-k 0 (off), top-p 1.0, min-p 0.0.
  return obj({
      {"sampler", obj({{"temperature", 1.0},
                       {"top_k", 0},
                       {"top_p", 1.0},
                       {"min_p", 0.0},
                       {"repeat_penalty", 1.0},
                       {"presence_penalty", 0.0},
                       {"frequency_penalty", 0.0},
                       {"penalty_last_n", 64}})},
      {"max_tokens", 8192},  // spec 7.6: 8K output reserve
      {"context_mode", "64k"},
      {"drafter", json::Value()},
      // Global KV storage: auto is the mode's (8-bit in 128k, and in 64k
      // with the drafter); f16 or q8_0 override it (the M2.4 A/B).
      {"kv_precision", "auto"},
      // spec 8.3; think_harder is the per-message toggle.
      {"reasoning_effort", obj({{"adhoc", "low"}, {"project", "medium"}, {"think_harder", "high"}})},
      // spec 7.6: tool rounds per turn; one tool result's cap; the summary's length.
      {"agent", obj({{"max_tool_rounds", 8}, {"tool_result_tokens", 4096}, {"summary_tokens", 1024}})},
      // spec 7.6 at 64K: system + tools, retrieved context (tool results; RAG in M2.3).
      // The output reserve is max_tokens; history gets the rest.
      {"budget", obj({{"system_tools", 3072}, {"retrieved", 12288}})},
      // spec 7.5, P2-c: Ollama's web search API.
      {"web_search", obj({{"api_key", ""},
                          {"base_url", "https://ollama.com"},
                          {"max_results", 5},
                          {"timeout_ms", 15000},
                          {"fetch_max_chars", 24000}})},
      {"table_query", obj({{"statement_timeout_ms", 5000}, {"max_rows", 100}})},
      // spec 7.4. Chunking applies to documents indexed after a change.
      // The query side: dense and full-text candidates, fused (RRF), reranked;
      // passages below min_score (reranker p(yes)) are not given to the model.
      {"retrieval", obj({{"auto", true},
                         {"chunk_tokens", 512},
                         {"chunk_overlap", 64},
                         {"dense_k", 40},
                         {"sparse_k", 40},
                         {"fuse_keep", 30},
                         {"rerank_keep", 8},
                         {"rerank_max_tokens", 512},
                         {"min_score", 0.1},
                         {"context_tokens", 6144},
                         {"ef_search", 100},
                         {"follow_up_words", 12},
                         {"ts_config", "english"},
                         {"query_instruction",
                          "Given a question about the user's documents, retrieve passages that answer it"}})},
      {"telemetry", obj({{"tier_b_every", 16}, {"live_fps", 20}})},
      {"vision", obj({{"max_image_tokens", 1024}})},
  });
}

json::Value merge(const json::Value& current, const json::Value& patch) {
  return merge_into(defaults(), current, patch, "");
}

json::Value public_view(const json::Value& full) {
  json::Value out = full;
  if (const json::Value* ws = full.find("web_search"); ws && ws->is_object()) {
    json::Value w = json::Object{};
    for (const auto& [k, v] : ws->as_object()) {
      if (k == "api_key") w.set("api_key_set", v.is_string() && !v.as_string().empty());
      else w.set(k, v);
    }
    out.set("web_search", w);
  }
  return out;
}

json::Value sampling(const json::Value& full, const json::Value* overrides) {
  json::Value s = full.at("sampler");
  if (overrides && !overrides->is_null()) {
    if (!overrides->is_object()) throw SettingsError("sampling: must be an object");
    json::Value rest = json::Object{};
    json::Value seed;
    for (const auto& [k, v] : overrides->as_object()) {
      if (k == "seed") {
        if (!v.is_int() || v.as_int() < 0) throw SettingsError("sampling.seed: must be a non-negative integer");
        seed = v;
      } else {
        rest.set(k, v);
      }
    }
    s = merge_into(defaults().at("sampler"), s, rest, "sampler");
    if (!seed.is_null()) s.set("seed", seed);
  }
  return s;
}

}  // namespace settings

void SettingsStore::load() {
  db::PgConnection c(conninfo_);
  const auto r = c.exec("SELECT key, value::text FROM settings ORDER BY key");
  json::Value cur = settings::defaults();
  for (int i = 0; i < r.rows(); ++i) {
    const std::string key = r.at(i, 0);
    try {
      json::Value patch = json::Object{};
      patch.set(key, json::parse(r.at(i, 1)));
      cur = settings::merge(cur, patch);
    } catch (const std::exception& e) {
      log::warn("settings: ignoring stored {}: {}", key, e.what());
    }
  }
  std::lock_guard lock(mu_);
  current_ = cur;
}

json::Value SettingsStore::get() const {
  std::lock_guard lock(mu_);
  return current_;
}

json::Value SettingsStore::update(const json::Value& patch) {
  std::lock_guard lock(mu_);
  json::Value after = settings::merge(current_, patch);
  {
    db::PgConnection c(conninfo_);
    c.exec("BEGIN");
    try {
      for (const auto& [key, val] : patch.as_object()) {
        c.exec("INSERT INTO settings (key, value) VALUES ($1, $2::jsonb) "
               "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
               {key, json::dump(after.at(key))});
      }
      c.exec("COMMIT");
    } catch (...) {
      try {
        c.exec("ROLLBACK");
      } catch (...) {
      }
      throw;
    }
    current_ = after;
  }
  return after;
}

}  // namespace doli::server
