#pragma once
// Splits the model's output stream into reasoning, answer text and tool
// calls (the Inkling 2 chat format, engine/tokenizer/chat_template.h).
//
// A model turn is a series of messages, each opened by <|message_model|>:
//
//   <|message_model|><|content_thinking|>...<|end_message|>        reasoning
//   <|message_model|><|content_text|>...<|end_message|>            answer text
//   <|message_model|>NAME<|content_invoke_tool_json|>{...}<|end_message|>  tool call
//   <|content_model_end_sampling|>                                 end of turn
//
// Control tokens arrive as whole tokens whose text is "<|...|>" (ipc.md:
// `token` events render them that way). Text that arrives outside any
// message (a model that skips the header) counts as answer text. Unknown
// control tokens inside a message are dropped.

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
  json::Value arguments;  // the parsed `args` object, or null when unparsable
  std::string raw;        // the JSON text as generated
  bool valid = false;     // raw parsed as {"name": NAME, "args": {...}}
  json::Value to_json() const;
};

class OutputParser {
 public:
  struct Callbacks {
    std::function<void(const std::string& text)> reasoning;  // reasoning delta
    std::function<void(const std::string& text)> answer;     // answer delta
    std::function<void(const ToolCall& call)> tool_call;     // a closed tool call
  };

  explicit OutputParser(Callbacks cb = {}, std::string id_prefix = "call_")
      : cb_(std::move(cb)), id_prefix_(std::move(id_prefix)) {}

  // One `token` event: the token id and its text.
  void feed(std::int32_t token, const std::string& text);
  // The `done` event's text_tail (text still in the engine's UTF-8 buffer).
  void finish(const std::string& tail = {});

  const std::string& reasoning() const noexcept { return reasoning_; }
  const std::string& answer() const noexcept { return answer_; }
  const std::vector<ToolCall>& tool_calls() const noexcept { return calls_; }
  // One entry per token fed, in order.
  const std::vector<TokenClass>& classes() const noexcept { return classes_; }
  bool ended() const noexcept { return ended_; }  // saw end of sampling

  // True when `text` is a control token's rendering ("<|...|>").
  static bool is_control(std::int32_t token, const std::string& text);

 private:
  enum class State { kOutside, kHeader, kReasoning, kAnswer, kToolJson };
  void control(const std::string& tok);
  void text(const std::string& t);
  void close_tool_call();

  Callbacks cb_;
  std::string id_prefix_;
  State state_ = State::kOutside;
  std::string header_;  // text between <|message_model|> and the content marker
  std::string tool_name_, tool_json_;
  std::string reasoning_, answer_;
  std::vector<ToolCall> calls_;
  std::vector<TokenClass> classes_;
  bool ended_ = false;
};

}  // namespace doli::server
