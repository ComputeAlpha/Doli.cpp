#include "config/config.h"

#include <unistd.h>

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <sstream>

namespace doli::server {
namespace fs = std::filesystem;

namespace {

fs::path home_dir() {
  const char* h = std::getenv("HOME");
  return h != nullptr ? fs::path(h) : fs::path("/");
}

fs::path expand(const std::string& p) {
  if (p == "~") return home_dir();
  if (p.starts_with("~/")) return home_dir() / p.substr(2);
  return p;
}

fs::path self_dir() {
  std::error_code ec;
  const fs::path exe = fs::read_symlink("/proc/self/exe", ec);
  return ec ? fs::current_path() : exe.parent_path();
}

// Walks one JSON object: every key must be handled, otherwise ConfigError.
class Reader {
 public:
  Reader(const json::Value& obj, std::string where) : obj_(obj), where_(std::move(where)) {
    if (!obj_.is_object()) fail(where_, "must be an object");
  }

  template <typename F>
  void on(const std::string& key, F&& f) {
    handlers_.emplace(key, std::forward<F>(f));
  }

  void run() {
    for (const auto& [k, v] : obj_.as_object()) {
      auto it = handlers_.find(k);
      if (it == handlers_.end()) fail(path(k), "unknown key");
      it->second(v, path(k));
    }
  }

  std::string path(const std::string& k) const { return where_.empty() ? k : where_ + "." + k; }

  [[noreturn]] static void fail(const std::string& where, const std::string& what) {
    throw ConfigError("config " + where + ": " + what);
  }

 private:
  const json::Value& obj_;
  std::string where_;
  std::map<std::string, std::function<void(const json::Value&, const std::string&)>> handlers_;
};

std::string get_string(const json::Value& v, const std::string& where) {
  if (!v.is_string()) Reader::fail(where, "must be a string");
  return v.as_string();
}
bool get_bool(const json::Value& v, const std::string& where) {
  if (!v.is_bool()) Reader::fail(where, "must be true or false");
  return v.as_bool();
}
int get_int(const json::Value& v, const std::string& where, std::int64_t lo, std::int64_t hi) {
  if (!v.is_int()) Reader::fail(where, "must be an integer");
  const auto x = v.as_int();
  if (x < lo || x > hi) {
    Reader::fail(where, "must be in [" + std::to_string(lo) + ", " + std::to_string(hi) + "]");
  }
  return static_cast<int>(x);
}
std::chrono::milliseconds get_ms(const json::Value& v, const std::string& where) {
  return std::chrono::milliseconds(get_int(v, where, 0, std::numeric_limits<int>::max()));
}

void apply_role(EngineRoleConfig& r, const json::Value& v, const std::string& where) {
  Reader rd(v, where);
  rd.on("enabled", [&](const json::Value& x, const std::string& w) { r.enabled = get_bool(x, w); });
  rd.on("startup_timeout_ms",
        [&](const json::Value& x, const std::string& w) { r.startup_timeout = get_ms(x, w); });
  rd.on("args", [&](const json::Value& x, const std::string& w) {
    if (!x.is_array()) Reader::fail(w, "must be an array of strings");
    r.args.clear();
    for (const auto& a : x.as_array()) r.args.push_back(get_string(a, w));
  });
  rd.run();
}

json::Value ms_json(std::chrono::milliseconds ms) { return static_cast<std::int64_t>(ms.count()); }

json::Value role_json(const EngineRoleConfig& r) {
  json::Value o = json::Object{};
  o.set("enabled", r.enabled);
  json::Array args;
  for (const auto& a : r.args) args.emplace_back(a);
  o.set("args", std::move(args));
  o.set("startup_timeout_ms", ms_json(r.startup_timeout));
  return o;
}

json::Value strings_json(const std::vector<std::string>& v) {
  json::Array a;
  for (const auto& s : v) a.emplace_back(s);
  return json::Value(std::move(a));
}

void apply_profile(ModelProfile& m, const json::Value& v, const std::string& where) {
  Reader rd(v, where);
  rd.on("model", [&](const json::Value& x, const std::string& w) { m.model = expand(get_string(x, w)); });
  rd.on("drafter", [&](const json::Value& x, const std::string& w) { m.drafter = expand(get_string(x, w)); });
  rd.on("mmproj", [&](const json::Value& x, const std::string& w) { m.mmproj = expand(get_string(x, w)); });
  rd.on("default_mode", [&](const json::Value& x, const std::string& w) {
    const std::string mode = get_string(x, w);
    if (!m.has_mode(mode)) Reader::fail(w, "not a mode of " + m.id);
    m.default_mode = mode;
  });
  rd.on("args", [&](const json::Value& x, const std::string& w) {
    if (!x.is_array()) Reader::fail(w, "must be an array of strings");
    m.args.clear();
    for (const auto& a : x.as_array()) m.args.push_back(get_string(a, w));
  });
  rd.run();
}

}  // namespace

bool ModelProfile::has_mode(const std::string& m) const {
  return std::find(modes.begin(), modes.end(), m) != modes.end();
}

bool ModelProfile::has_effort(const std::string& e) const {
  return std::find(efforts.begin(), efforts.end(), e) != efforts.end();
}

const std::vector<ModelProfile>& builtin_profiles() {
  static const std::vector<ModelProfile> p = [] {
    ModelProfile ink;
    ink.id = "inkling-2-mini";
    ink.label = "Inkling 2 Mini";
    ink.modes = {"32k", "64k", "128k"};
    ink.default_mode = "64k";
    ink.kv = {"auto", "f16", "q8_0"};
    ink.efforts = {"none", "minimal", "low", "medium", "high", "xhigh", "max"};
    ink.numeric_effort = true;
    ModelProfile q4;
    q4.id = "qwen4-35b-a3b";
    q4.label = "Qwen4 35B-A3B";
    const char* d = std::getenv("DOLI_MODEL_DIR");
    q4.model = (d != nullptr && *d != '\0' ? fs::path(d) : home_dir() / "models") / "qwen4" / "Qwen4-35B-A3B-Q4_K_M.gguf";
    q4.modes = {"64k", "256k", "1m"};
    q4.default_mode = "256k";
    q4.kv = {"auto"};  // each mode fixes its KV storage (qwen4_spec 6.7)
    q4.efforts = {"off", "low", "high", "xhigh"};
    q4.edit_tools = {"find-replace"};  // V0's VS Code session: replace_string_in_file, 6 of 6 edits applied
    q4.image_pixels_per_token = 32;
    q4.image_max_tokens = 2116;  // Q6 decision 1
    q4.image_nearest = true;
    return std::vector<ModelProfile>{ink, q4};
  }();
  return p;
}

const ModelProfile* Config::find_profile(const std::string& id) const {
  for (const auto& p : profiles)
    if (p.id == id) return &p;
  return nullptr;
}

const ModelProfile& Config::profile() const {
  const ModelProfile* p = find_profile(model);
  if (p == nullptr) throw ConfigError("config model: unknown profile " + model);
  return *p;
}

Config default_config() {
  Config c;
  c.engines.binary = self_dir() / "doli-engine";
  const char* runtime = std::getenv("XDG_RUNTIME_DIR");
  c.engines.socket_dir = runtime != nullptr && *runtime != '\0' ? fs::path(runtime) : fs::path("/tmp");
  const char* state = std::getenv("XDG_STATE_HOME");
  const fs::path state_dir =
      state != nullptr && *state != '\0' ? fs::path(state) : home_dir() / ".local" / "state";
  c.engines.runs_dir = state_dir / "doli" / "runs";
  const fs::path installed = self_dir().parent_path() / "share" / "doli" / "web";
  std::error_code ec;
  if (fs::is_regular_file(installed / "index.html", ec)) c.web_root = installed;
#ifdef DOLI_SOURCE_WEB_DIST
  else c.web_root = DOLI_SOURCE_WEB_DIST;
#endif
  return c;
}

void apply_json(Config& cfg, const json::Value& doc) {
  Reader top(doc, "");
  top.on("model", [&](const json::Value& v, const std::string& w) {
    const std::string id = get_string(v, w);
    if (cfg.find_profile(id) == nullptr) {
      std::string names;
      for (const auto& p : cfg.profiles) names += (names.empty() ? "" : ", ") + p.id;
      Reader::fail(w, "unknown model profile " + id + " (" + names + ")");
    }
    cfg.model = id;
  });
  top.on("profiles", [&](const json::Value& v, const std::string& w) {
    if (!v.is_object()) Reader::fail(w, "must be an object");
    for (const auto& [id, x] : v.as_object()) {
      auto it = std::find_if(cfg.profiles.begin(), cfg.profiles.end(), [&](const ModelProfile& p) { return p.id == id; });
      if (it == cfg.profiles.end()) Reader::fail(w + "." + id, "unknown model profile");
      apply_profile(*it, x, w + "." + id);
    }
  });
  top.on("host", [&](const json::Value& v, const std::string& w) { cfg.host = get_string(v, w); });
  top.on("port", [&](const json::Value& v, const std::string& w) { cfg.port = get_int(v, w, 1, 65535); });
  top.on("http_threads",
         [&](const json::Value& v, const std::string& w) { cfg.http_threads = get_int(v, w, 1, 64); });
  top.on("web_root", [&](const json::Value& v, const std::string& w) { cfg.web_root = expand(get_string(v, w)); });
  top.on("run_retention_days",
         [&](const json::Value& v, const std::string& w) { cfg.run_retention_days = get_int(v, w, 0, 36500); });
  top.on("upload_dir", [&](const json::Value& v, const std::string& w) { cfg.upload_dir = expand(get_string(v, w)); });
  top.on("log_level",
         [&](const json::Value& v, const std::string& w) { cfg.log_level = get_string(v, w); });
  top.on("database", [&](const json::Value& v, const std::string& w) {
    Reader rd(v, w);
    rd.on("conninfo",
          [&](const json::Value& x, const std::string& p) { cfg.db_conninfo = get_string(x, p); });
    rd.on("connections",
          [&](const json::Value& x, const std::string& p) { cfg.db_connections = get_int(x, p, 1, 64); });
    rd.on("timeout_ms",
          [&](const json::Value& x, const std::string& p) { cfg.db_timeout_ms = get_int(x, p, 100, 600000); });
    rd.on("startup_wait_ms", [&](const json::Value& x, const std::string& p) {
      cfg.db_startup_wait_ms = get_int(x, p, 0, 3600000);
    });
    rd.run();
  });
  top.on("engines", [&](const json::Value& v, const std::string& w) {
    auto& e = cfg.engines;
    Reader rd(v, w);
    rd.on("binary", [&](const json::Value& x, const std::string& p) { e.binary = expand(get_string(x, p)); });
    rd.on("socket_dir",
          [&](const json::Value& x, const std::string& p) { e.socket_dir = expand(get_string(x, p)); });
    rd.on("log_dir", [&](const json::Value& x, const std::string& p) { e.log_dir = expand(get_string(x, p)); });
    rd.on("runs_dir",
          [&](const json::Value& x, const std::string& p) { e.runs_dir = expand(get_string(x, p)); });
    rd.on("ping_interval_ms",
          [&](const json::Value& x, const std::string& p) { e.ping_interval = get_ms(x, p); });
    rd.on("ping_timeout_ms",
          [&](const json::Value& x, const std::string& p) { e.ping_timeout = get_ms(x, p); });
    rd.on("ping_failures",
          [&](const json::Value& x, const std::string& p) { e.ping_failures = get_int(x, p, 1, 100); });
    rd.on("stop_timeout_ms",
          [&](const json::Value& x, const std::string& p) { e.stop_timeout = get_ms(x, p); });
    rd.on("restart", [&](const json::Value& x, const std::string& p) {
      Reader rr(x, p);
      rr.on("backoff_initial_ms",
            [&](const json::Value& y, const std::string& q) { e.restart.backoff_initial = get_ms(y, q); });
      rr.on("backoff_max_ms",
            [&](const json::Value& y, const std::string& q) { e.restart.backoff_max = get_ms(y, q); });
      rr.on("stable_after_ms",
            [&](const json::Value& y, const std::string& q) { e.restart.stable_after = get_ms(y, q); });
      rr.on("max_consecutive_failures", [&](const json::Value& y, const std::string& q) {
        e.restart.max_consecutive_failures = get_int(y, q, 1, 1000);
      });
      rr.run();
    });
    rd.on("llm", [&](const json::Value& x, const std::string& p) { apply_role(e.llm, x, p); });
    rd.on("aux", [&](const json::Value& x, const std::string& p) { apply_role(e.aux, x, p); });
    rd.run();
  });
  top.run();
}

void apply_file(Config& cfg, const fs::path& path) {
  std::ifstream f(path);
  if (!f) throw ConfigError("cannot read config file " + path.string());
  std::stringstream ss;
  ss << f.rdbuf();
  json::Value doc;
  try {
    doc = json::parse(ss.str());
  } catch (const json::ParseError& e) {
    throw ConfigError("config file " + path.string() + ": " + e.what());
  }
  apply_json(cfg, doc);
}

void validate(const Config& cfg) {
  // Spec 4: the API has no authentication, so it must never listen beyond
  // this machine.
  if (cfg.host != "127.0.0.1" && cfg.host != "::1" && cfg.host != "localhost") {
    throw ConfigError("config host: must be a loopback address (127.0.0.1 or ::1), got " + cfg.host);
  }
  if (cfg.port < 1 || cfg.port > 65535) throw ConfigError("config port: out of range");
  (void)cfg.profile();  // throws for an unknown model
  const auto& e = cfg.engines;
  if (e.llm.enabled || e.aux.enabled) {
    if (::access(e.binary.c_str(), X_OK) != 0) {
      throw ConfigError("config engines.binary: not an executable file: " + e.binary.string());
    }
  }
  if (e.socket_dir.empty()) throw ConfigError("config engines.socket_dir: empty");
  // sockaddr_un.sun_path holds 108 bytes including the terminator.
  if (e.socket_path("llm").string().size() >= 108) {
    throw ConfigError("config engines.socket_dir: path too long for a Unix socket");
  }
  if (e.ping_timeout >= e.ping_interval) {
    throw ConfigError("config engines.ping_timeout_ms must be below ping_interval_ms");
  }
  if (e.restart.backoff_initial > e.restart.backoff_max) {
    throw ConfigError("config engines.restart.backoff_initial_ms exceeds backoff_max_ms");
  }
}

json::Value to_json(const Config& cfg) {
  const auto& e = cfg.engines;
  json::Value restart = json::Object{};
  restart.set("backoff_initial_ms", ms_json(e.restart.backoff_initial));
  restart.set("backoff_max_ms", ms_json(e.restart.backoff_max));
  restart.set("stable_after_ms", ms_json(e.restart.stable_after));
  restart.set("max_consecutive_failures", e.restart.max_consecutive_failures);

  json::Value engines = json::Object{};
  engines.set("binary", e.binary.string());
  engines.set("socket_dir", e.socket_dir.string());
  engines.set("log_dir", e.log_dir.string());
  engines.set("runs_dir", e.runs_dir.string());
  engines.set("ping_interval_ms", ms_json(e.ping_interval));
  engines.set("ping_timeout_ms", ms_json(e.ping_timeout));
  engines.set("ping_failures", e.ping_failures);
  engines.set("stop_timeout_ms", ms_json(e.stop_timeout));
  engines.set("restart", std::move(restart));
  engines.set("llm", role_json(e.llm));
  engines.set("aux", role_json(e.aux));

  // The conninfo can carry a password; only say whether one is set.
  const bool has_password = cfg.db_conninfo.find("password") != std::string::npos;
  json::Value db = json::Object{};
  db.set("conninfo", has_password ? std::string("(contains a password; not shown)") : cfg.db_conninfo);
  db.set("connections", cfg.db_connections);
  db.set("timeout_ms", cfg.db_timeout_ms);
  db.set("startup_wait_ms", cfg.db_startup_wait_ms);

  json::Value profiles = json::Object{};
  for (const auto& p : cfg.profiles) {
    json::Value x = json::Object{};
    x.set("label", p.label);
    x.set("model", p.model.string());
    x.set("drafter", p.drafter.string());
    x.set("mmproj", p.mmproj.string());
    x.set("modes", strings_json(p.modes));
    x.set("default_mode", p.default_mode);
    x.set("kv", strings_json(p.kv));
    x.set("args", strings_json(p.args));
    profiles.set(p.id, std::move(x));
  }

  json::Value o = json::Object{};
  o.set("model", cfg.model);
  o.set("profiles", std::move(profiles));
  o.set("host", cfg.host);
  o.set("port", cfg.port);
  o.set("http_threads", cfg.http_threads);
  o.set("log_level", cfg.log_level);
  o.set("web_root", cfg.web_root.string());
  o.set("upload_dir", cfg.upload_dir.string());
  o.set("run_retention_days", cfg.run_retention_days);
  o.set("database", std::move(db));
  o.set("engines", std::move(engines));
  return o;
}

}  // namespace doli::server
