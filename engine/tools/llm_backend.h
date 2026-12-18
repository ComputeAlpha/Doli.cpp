#pragma once

// The model behind doli-engine's llm role (spec qwen4 4, 9.1): the file's
// architecture picks one backend. A backend owns the weights, the tokenizer,
// the chat format, the session for the current mode and the drafter; the
// role (doli_engine.cpp) runs generations on them without knowing which
// model it serves.

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "chat/format.h"
#include "common/json.h"
#include "graph/decode_session.h"
#include "mtp/drafter.h"
#include "tokenizer/tokenizer.h"

namespace doli::engine {

struct BackendArgs {
  std::filesystem::path model, drafter;  // drafter empty: the model's default file
  std::string devices = "auto";
  std::string kv;     // Inkling global KV f16 | q8_0; empty: the mode's
  std::string profile;  // model profile name; empty: the architecture's
  std::filesystem::path usage;  // Qwen4 expert-usage table; empty: the default
  bool telemetry = false;
  int tier_b_every = 16;
  int threads = 0;
};

class LlmBackend {
 public:
  virtual ~LlmBackend() = default;

  // (Re)builds the session for a mode (empty: the configuration's default)
  // and the drafter (nullopt: the mode's default). Throws
  // std::invalid_argument for a mode the backend does not offer.
  virtual void build(const std::string& mode, std::optional<bool> drafter) = 0;
  virtual void validate_mode(const std::string& mode) const = 0;

  virtual const tok::Tokenizer& tokenizer() const = 0;
  virtual const chat::Format& format() const = 0;
  virtual graph::DecodeSession& session() = 0;
  virtual mtp::Drafter* drafter() = 0;  // null: no drafter
  virtual int n_vocab() const = 0;
  virtual int n_embd() const = 0;

  virtual std::string mode() const = 0;
  virtual std::string configuration() const = 0;
  virtual std::vector<int> devices() const = 0;
  virtual std::string plan_json() const = 0;
  virtual std::string kv_name() const = 0;  // cache storage of the current mode
  virtual int ubatch() const = 0;
  virtual std::string drafter_file() const = 0;  // "" without a drafter
  virtual bool telemetry() const = 0;            // frames are produced

  // `hello` (spec qwen4 9.1).
  virtual json::Value model_info() const = 0;  // id, architecture, file, quant
  virtual json::Value modes() const = 0;       // [{name, max_ctx, kv}]
  virtual json::Value layout() const = 0;
  virtual json::Value capabilities() const = 0;
};

// Opens the file and builds the backend of its architecture; throws for an
// architecture this build does not serve.
std::unique_ptr<LlmBackend> open_backend(const BackendArgs& args);

}  // namespace doli::engine
