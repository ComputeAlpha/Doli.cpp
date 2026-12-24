#pragma once
// The model's output as the engine's chat module reports it (ipc.md,
// revision 2026-12-18: `generate` with `events: "structured"`): `delta`
// events split into reasoning, answer text and tool calls, and `done`
// carrying the assembled message and each token's channel.
//
// The engine owns the chat format (qwen4_spec 9.2), so the server holds no
// parser of its own: this collects the deltas, forwards them to callbacks
// as they arrive and takes the final message from `done`.

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "common/json.h"

namespace doli::server {

// The class of each output token, for telemetry by content class.
enum class TokenClass : std::uint8_t { kControl, kReasoning, kAnswer, kToolCall };
const char* to_string(TokenClass c) noexcept;

struct ToolCall {
  std::string id;    // id_prefix + <n>, n counting from 1 within this output
  std::string name;
  json::Value arguments;  // the arguments object, or null when the call did not parse
  std::string raw;        // the call as generated (kept when not valid)
  bool valid = false;
  json::Value to_json() const;
};

class StructuredOutput {
 public:
  struct Callbacks {
    std::function<void(const std::string& text)> reasoning;  // reasoning delta
    std::function<void(const std::string& text)> answer;     // answer delta
    std::function<void(const ToolCall& call)> tool_call;     // a closed tool call
  };

  explicit StructuredOutput(Callbacks cb = {}, std::string id_prefix = "call_")
      : cb_(std::move(cb)), id_prefix_(std::move(id_prefix)) {}

  // One `delta` event.
  void delta(const json::Value& ev);
  // The `done` event: the assembled message replaces what the deltas built
  // (calls still open at the end are dropped, as the engine drops them) and
  // `token_channels` gives each token's class. Without a message (an engine
  // stream that ended early) the deltas' text stands.
  void done(const json::Value& ev);

  const std::string& reasoning() const noexcept { return reasoning_; }
  const std::string& answer() const noexcept { return answer_; }
  const std::vector<ToolCall>& tool_calls() const noexcept { return calls_; }
  // One entry per output token, in order (empty until `done`).
  const std::vector<TokenClass>& classes() const noexcept { return classes_; }

 private:
  Callbacks cb_;
  std::string id_prefix_;
  std::string reasoning_, answer_;
  std::vector<ToolCall> calls_;
  std::vector<std::string> open_names_;  // by delta index, until the call closes
  std::vector<TokenClass> classes_;
};

}  // namespace doli::server
