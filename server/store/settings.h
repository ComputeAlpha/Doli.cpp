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

namespace doli::server {

class SettingsError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

namespace settings {
json::Value defaults();
// current + patch, validated. Throws SettingsError.
json::Value merge(const json::Value& current, const json::Value& patch);
// For GET: secrets replaced by "<name>_set": bool.
json::Value public_view(const json::Value& full);
// Engine sampling object from settings plus a request's overrides (validated
// the same way). Throws SettingsError.
json::Value sampling(const json::Value& full, const json::Value* overrides);
}  // namespace settings

class SettingsStore {
 public:
  explicit SettingsStore(std::string conninfo) : conninfo_(std::move(conninfo)) {}

  // Reads the stored rows over the defaults (unknown or invalid stored keys
  // are ignored with a warning). Throws db::PgError.
  void load();
  json::Value get() const;
  // Validates, stores and returns the new settings. Throws SettingsError or db::PgError.
  json::Value update(const json::Value& patch);

 private:
  const std::string conninfo_;
  mutable std::mutex mu_;
  json::Value current_ = settings::defaults();
};

}  // namespace doli::server
