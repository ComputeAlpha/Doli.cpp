#pragma once
// What the server knows about the model it serves (qwen4_spec 4, 9.1): the
// configured profile, refined by the engine's `hello` once the engine is
// ready. Everything model-specific the server needs comes from here, so no
// other part of the server names a model or its chat format.

#include <cstdint>
#include <string>
#include <vector>

#include "chat/images.h"
#include "common/json.h"
#include "config/config.h"

namespace doli::server {

struct ModelInfo {
  std::string id;            // profile id (hello.model.id)
  std::string label;         // for the interface
  std::string architecture;  // hello.model.architecture; empty before hello
  std::string file, quant;
  std::string chat_format;   // "inkling2", "qwen4"; empty before hello
  struct Mode {
    std::string name;
    std::int64_t max_ctx = 0;
    std::string kv;
  };
  std::vector<Mode> modes;
  std::string default_mode;
  std::vector<std::string> kv;  // kv_precision setting values
  std::vector<std::string> efforts;
  std::vector<std::string> edit_tools;  // the profile's VS Code editTools
  bool numeric_effort = false;
  std::string default_effort;
  json::Value capabilities;  // hello.capabilities, or what the profile implies
  json::Value layout;        // hello.layout (null before hello)
  json::Value image;         // hello.image (null without vision)
  std::string configuration; // hello.configuration ("dual", "gpu0", ...)
  std::vector<std::int32_t> turn_close;  // hello.turn_close
  ImageGeometry geometry;
  bool from_engine = false;  // built from a hello

  static ModelInfo from_profile(const ModelProfile& p);
  // The profile refined by the engine's hello (fields the hello lacks keep
  // the profile's values, so an older engine still works).
  static ModelInfo from_hello(const ModelProfile& p, const json::Value& hello);

  bool has_mode(const std::string& m) const;
  // Context length of a mode name; for names the model does not offer, the
  // length the name spells ("32k" = 32768, "1m" = 1048576), 0 if neither.
  std::int64_t ctx_of(const std::string& mode) const;
  // The smallest offered mode holding at least `ctx` tokens (the largest
  // when none does).
  std::string mode_for(std::int64_t ctx) const;
  // Whether a loop (Inkling's recurrent passes) is in the layout.
  bool has_loop() const;

  // An effort value in this model's terms: kept when the model takes it,
  // otherwise mapped by rank (none/off < minimal < low < medium < high <
  // xhigh < max; numbers by size) to the nearest value the model has.
  json::Value effort(const json::Value& wanted) const;
  // The effort that turns reasoning off (Inkling "none", Qwen4 "off").
  std::string effort_off() const;

  // GET /api/system's `model` block.
  json::Value to_json() const;
  // The VS Code chatLanguageModels.json model entry for this model, for the
  // "models" list of a customendpoint provider group (qwen4_spec 9.3):
  // `port` is the server's, `mode` is the API context mode (settings api.context_mode), `max_output`
  // the API output cap (settings api.max_tokens).
  // `first_effort` (settings api.reasoning_effort) is listed first: VS Code
  // sends the first value until the user picks one (V0 session).
  json::Value vscode_entry(const std::string& mode, int port, std::int64_t max_output,
                           const std::string& first_effort = {}) const;
};

}  // namespace doli::server
