#pragma once

// doli-server configuration: built-in defaults, then an optional JSON file
// (--config), then command-line overrides. Unknown keys in the file are an
// error, so a typo does not silently fall back to a default.

#include <chrono>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/json.h"

namespace doli::server {

class ConfigError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// Restart policy for one engine role (see supervisor/restart_policy.h).
struct RestartConfig {
  std::chrono::milliseconds backoff_initial{500};
  std::chrono::milliseconds backoff_max{30'000};
  // A run that stayed ready this long resets the failure count.
  std::chrono::milliseconds stable_after{60'000};
  // Consecutive failed starts or crashes before the role is marked failed
  // and left alone until a manual restart.
  int max_consecutive_failures = 5;
};

struct EngineRoleConfig {
  explicit EngineRoleConfig(std::string r = {}) : role(std::move(r)) {}
  std::string role;  // "llm" or "aux"
  bool enabled = true;
  std::vector<std::string> args;  // extra doli-engine arguments (--mode, --model, ...)
  std::chrono::milliseconds startup_timeout{180'000};
};

struct EnginesConfig {
  std::filesystem::path binary;      // doli-engine
  std::filesystem::path socket_dir;  // sockets are <dir>/doli-<role>.sock
  std::filesystem::path log_dir;     // empty: engine stderr goes to the server's stderr
  std::filesystem::path runs_dir;    // passed to the LLM role as --runs
  std::chrono::milliseconds ping_interval{5'000};
  std::chrono::milliseconds ping_timeout{2'000};
  int ping_failures = 3;  // consecutive missed pings before the engine is killed
  std::chrono::milliseconds stop_timeout{10'000};
  RestartConfig restart;
  EngineRoleConfig llm{"llm"};
  EngineRoleConfig aux{"aux"};

  std::filesystem::path socket_path(const std::string& role) const {
    return socket_dir / ("doli-" + role + ".sock");
  }
};

// A model the server can serve (qwen4_spec 4): the files, the context modes
// it offers and how settings map to engine flags. Built in per supported
// model; the config file can override the paths and add engine arguments,
// not add profiles (the engine's chat format and the settings' defaults
// belong to the model).
struct ModelProfile {
  std::string id;     // "inkling-2-mini", "qwen4-35b-a3b": hello.model.id, the settings key
  std::string label;  // for the interface
  std::filesystem::path model;    // GGUF; empty: the engine's default
  std::filesystem::path drafter;  // empty: the engine's default
  std::filesystem::path mmproj;   // empty: the engine's default (next to the model)
  std::vector<std::string> modes;  // context modes, as the engine names them
  std::string default_mode;        // Doli's chat (Q4 decision 1: Qwen4 runs 256k)
  std::vector<std::string> kv;     // kv_precision values; "auto" (the mode's) first
  std::vector<std::string> args;   // extra doli-engine arguments
  // Reasoning control (hello.capabilities.reasoning): the effort names, in
  // rising order, and whether a number in [0, 0.99] is accepted too.
  std::vector<std::string> efforts;
  bool numeric_effort = false;
  // VS Code's editTools for the model (qwen4_spec 9.3): the edit tools it is
  // known to drive reliably; empty: VS Code tries several and picks.
  std::vector<std::string> edit_tools;
  // Image geometry before the engine reports it (hello.image).
  int image_pixels_per_token = 40;
  int image_max_tokens = 4096;
  bool image_nearest = false;
  bool has_mode(const std::string& m) const;
  bool has_effort(const std::string& e) const;
};

// The built-in profiles, by id.
const std::vector<ModelProfile>& builtin_profiles();

struct Config {
  // The model this server serves (qwen4_spec 4): a profile id. Changing it
  // takes a restart.
  std::string model = "inkling-2-mini";
  std::vector<ModelProfile> profiles = builtin_profiles();
  const ModelProfile& profile() const;  // the served one (validate() checks it exists)
  const ModelProfile* find_profile(const std::string& id) const;

  std::string host = "127.0.0.1";  // loopback only (spec 4)
  int port = 8420;
  int http_threads = 4;
  std::string db_conninfo = "dbname=doli";  // Unix socket, peer authentication
  int db_connections = 4;
  // Longest wait for a query of the HTTP pool, connection included: while
  // PostgreSQL is down, requests fail after this (503) instead of queueing.
  int db_timeout_ms = 5000;
  // How long start-up waits for PostgreSQL to accept connections.
  int db_startup_wait_ms = 60000;
  std::string log_level = "info";
  // The built web app (web/dist). Empty: not served. Default: ../share/doli/web
  // next to the binary if it exists, else the source tree's web/dist.
  std::filesystem::path web_root;
  // Drogon's temporary files for multipart bodies; default: next to runs_dir.
  std::filesystem::path upload_dir;
  // Run records (engines.runs_dir) older than this are removed, keeping the
  // run's summary and aggregates (store/retention.h). 0: keep everything.
  int run_retention_days = 7;
  EnginesConfig engines;
};

// Defaults that depend on the environment: doli-engine next to this binary,
// sockets in $XDG_RUNTIME_DIR (or /tmp, as in docs/contracts/ipc.md), run
// records in $XDG_STATE_HOME/doli/runs (or ~/.local/state/doli/runs), the web
// app from ../share/doli/web or the source tree.
Config default_config();

// Applies a JSON document on top of `cfg` (throws ConfigError).
void apply_json(Config& cfg, const json::Value& doc);
// Reads and applies a JSON file (throws ConfigError).
void apply_file(Config& cfg, const std::filesystem::path& path);
// Rejects values the server cannot run with, such as a non-loopback host.
void validate(const Config& cfg);

// The effective configuration, for logging and GET /api/system.
json::Value to_json(const Config& cfg);

}  // namespace doli::server
