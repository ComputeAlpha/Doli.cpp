#pragma once
// User settings (spec 7.3 Settings): sampler defaults, output length,
// context mode, reasoning effort per chat type, web search key, telemetry
// rates and the image token cap. Stored as one `settings` row per top-level
// key over built-in defaults; cached in memory.
//
// Updates are partial (PUT merges objects) and validated against the
// defaults' shape: unknown keys, wrong types and out-of-range values are
// rejected with the dotted path of the offending key. Secrets (the web
// search key) are never returned; GET shows whether one is set.

#include <mutex>
#include <stdexcept>
#include <string>

#include "common/json.h"
#include "config/config.h"

namespace doli::server {

class SettingsError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

namespace settings {
// Keys stored per model profile (qwen4_spec 4, 11): the sampler, output
// length, context mode, drafter, KV precision, reasoning effort and image
// cap. The others (agent, retrieval, web search, ...) are shared.
bool model_key(const std::string& key);

// The defaults for a model (Inkling 2 Mini's when none is named).
json::Value defaults(const ModelProfile& m = builtin_profiles().front());
// current + patch, validated against the model's modes, KV precisions and
// effort values. Throws SettingsError.
json::Value merge(const json::Value& current, const json::Value& patch,
                  const ModelProfile& m = builtin_profiles().front());
// True when `v` is one of the model's effort values (a name, or a number
// when it takes one).
bool valid_effort(const json::Value& v, const ModelProfile& m);
// For GET: secrets replaced by "<name>_set": bool.
json::Value public_view(const json::Value& full);
// Engine sampling object from settings plus a request's overrides (validated
// the same way). Throws SettingsError.
json::Value sampling(const json::Value& full, const json::Value* overrides);
}  // namespace settings

class SettingsStore {
 public:
  // The settings of one model profile: its own rows for the model keys,
  // the shared rows for the rest.
  explicit SettingsStore(std::string conninfo, ModelProfile profile = builtin_profiles().front())
      : conninfo_(std::move(conninfo)), profile_(std::move(profile)), current_(settings::defaults(profile_)) {}

  // Reads the stored rows over the defaults (unknown or invalid stored keys
  // are ignored with a warning). Throws db::PgError.
  void load();
  json::Value get() const;
  // Validates `patch` against the current settings without storing it.
  // Throws SettingsError.
  json::Value check(const json::Value& patch) const;
  // Validates, stores and returns the new settings. Throws SettingsError or db::PgError.
  json::Value update(const json::Value& patch);
  const ModelProfile& profile() const noexcept { return profile_; }

 private:
  const std::string conninfo_;
  const ModelProfile profile_;
  mutable std::mutex mu_;
  json::Value current_;
};

}  // namespace doli::server
