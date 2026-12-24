#pragma once
// What generation jobs share: configuration, engines, settings, caches and
// the background aggregator. One instance per server, built in main().

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "common/json.h"
#include "config/config.h"
#include "gen/caches.h"
#include "gen/model_info.h"
#include "supervisor/engine_client.h"

namespace doli::server {

class WebClient;

class Supervisor;
class SettingsStore;
class GenerationQueue;
class Aggregator;

// Where a job's events go (an SSE response, or a collector in tests).
// Implementations are thread-safe: a waiting job is told its queue position
// from other threads.
class EventStream {
 public:
  virtual ~EventStream() = default;
  // False when the client is gone (the job then cancels itself).
  virtual bool send(const std::string& event, const json::Value& data) = 0;
  // Ends the stream; later sends are ignored.
  virtual void close() = 0;
};

struct Serving {
  Config config;
  Supervisor* supervisor = nullptr;
  SettingsStore* settings = nullptr;
  GenerationQueue* queue = nullptr;
  Aggregator* aggregator = nullptr;  // may be null (tests)
  std::shared_ptr<WebClient> web;    // web_search / web_fetch (agent/web.h); null: no web tools
  TokenCache tokens;
  ImageCache images;
  BusyChats busy;
};

// The LLM engine's command-line flags from the model profile and the
// settings: model files and profile name, context mode, Tier B rate,
// drafter, global KV precision (EngineProcess::set_args_provider).
std::vector<std::string> llm_engine_args(const json::Value& settings,
                                         const ModelProfile& profile = builtin_profiles().front());

// The served model: the running engine's hello over the configured
// profile, or the profile alone while no engine is ready.
ModelInfo current_model(const Serving& s);

// Status of the LLM engine as one `status` call reports it.
struct LlmState {
  std::shared_ptr<EngineClient> client;
  std::string mode;
  std::int64_t max_ctx = 0;
  bool vision = false;
  std::string engine_build;
  std::string plan_id;  // "<mode>-<hash of the plan JSON>"
  std::shared_ptr<const ModelInfo> model;  // from this engine's hello
};

// Waits for a ready LLM engine (up to `timeout`, checking `cancelled`
// every 100 ms) and returns its state. `waiting` is called once if it has to
// wait. Throws EngineError (engine_unavailable) when the role is disabled,
// failed or not ready in time; returns nullopt when cancelled.
std::optional<LlmState> wait_for_llm(Serving& s, std::chrono::milliseconds timeout,
                                     const std::function<bool()>& cancelled,
                                     const std::function<void(const json::Value&)>& waiting);

// A streaming engine request whose messages are handed to the calling
// thread (EngineClient handlers run on the reader thread).
class EngineStream {
 public:
  explicit EngineStream(std::shared_ptr<EngineClient> client);
  ~EngineStream();
  EngineStream(const EngineStream&) = delete;
  EngineStream& operator=(const EngineStream&) = delete;

  void start(json::Value msg);
  // The next message, or nullopt after `timeout`. After the final message
  // has been returned, always nullopt.
  std::optional<json::Value> next(std::chrono::milliseconds timeout);
  bool finished() const;
  // Sends `cancel` for the request (once).
  void cancel();

 private:
  struct Shared;
  std::shared_ptr<EngineClient> client_;
  std::shared_ptr<Shared> sh_;
  EngineClient::RequestId id_ = -1;
  bool cancel_sent_ = false;
};

}  // namespace doli::server
