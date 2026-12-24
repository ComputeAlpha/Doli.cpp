#pragma once
// The OpenAI Chat Completions format for /v1/chat/completions (qwen4_spec
// 9.3, V0): requests become engine `generate` messages, and the engine's
// structured output becomes completion chunks or a whole completion.
//
// Pure translation, no I/O: the HTTP routes are in api/openai.cpp, the job
// that runs a request in gen/api_turn.cpp. The contract the endpoint keeps
// is docs/contracts/openai.md.

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

#include "chat/structured.h"
#include "common/json.h"

namespace doli::server::openai {

// A request the endpoint refuses: an HTTP status and OpenAI's error object.
class ApiError : public std::runtime_error {
 public:
  ApiError(int status, std::string message, std::string param = {}, std::string type = "invalid_request_error")
      : std::runtime_error(message), status_(status), param_(std::move(param)), type_(std::move(type)) {}
  int status() const noexcept { return status_; }
  // {"error": {"message", "type", "param", "code"}}
  json::Value body() const;

 private:
  int status_;
  std::string param_, type_;
};

// The engine takes at most this many images per prompt (ipc.md `generate`).
constexpr std::size_t kMaxImages = 8;
// OpenAI allows up to four stop sequences.
constexpr std::size_t kMaxStops = 4;

struct ChatRequest {
  std::string model;     // echoed in responses; the served model answers
  json::Value messages;  // engine messages (image parts as {"type":"image"})
  json::Value tools;     // OpenAI tool declarations, or null
  // Image file bytes, one per image part in `messages`, in order. Older
  // images past kMaxImages become a text note in their message.
  std::vector<std::string> images;
  int images_omitted = 0;
  json::Value effort;    // the client's reasoning_effort (a string), or null
  json::Value sampling = json::Object{};  // temperature, top_p, penalties, seed
  std::optional<std::int64_t> max_tokens;
  std::vector<std::string> stop;  // text stop sequences
  bool stream = false;
  bool include_usage = false;  // stream_options.include_usage
  std::string tool_choice = "auto";  // auto | none | required | function:<name>
};

// Parses and checks a request body. Throws ApiError (400) naming the field.
ChatRequest parse_chat_request(const json::Value& body);

// Decodes a data: URL (data:image/png;base64,...) to bytes. Throws ApiError.
std::string decode_data_url(const std::string& url, const std::string& param);

// Usage from the engine's `done`: prompt and completion tokens, cached
// (reused) prompt tokens and reasoning tokens (token_channels 'r').
json::Value usage_json(const json::Value& done);

// Builds the response from the engine's structured output, for a stream
// (chunk objects) or a whole completion.
class CompletionBuilder {
 public:
  CompletionBuilder(std::string id, std::int64_t created, std::string model, std::vector<std::string> stop);

  // Feed from StructuredOutput's callbacks; each returns the chunks to send
  // now (stream mode). The first chunk carries the assistant role.
  std::vector<json::Value> reasoning(const std::string& text);
  std::vector<json::Value> text(const std::string& text);
  std::vector<json::Value> tool_call(const ToolCall& call);

  // A text stop sequence matched: the caller cancels the generation.
  bool stopped() const noexcept { return stopped_; }

  // The last chunks: held-back text, the finish reason and, with
  // include_usage, a usage chunk (choices empty). `engine_stop` is done's
  // stop_reason.
  std::vector<json::Value> finish(const std::string& engine_stop, const json::Value& usage, bool include_usage);
  // The whole completion (non-streaming).
  json::Value completion(const std::string& engine_stop, const json::Value& usage);

  // OpenAI's finish_reason for an engine stop reason and this output.
  std::string finish_reason(const std::string& engine_stop) const;

  // After finish() or completion(): the answer's reasoning, and the key the
  // client's copy of this message will have (memo_key).
  const std::string& reasoning_text() const noexcept { return reasoning_; }
  std::string key() const;

 private:
  json::Value chunk(json::Value delta, const json::Value& finish = json::Value()) ;
  std::vector<json::Value> emit_text(std::string text);

  std::string id_, model_;
  std::int64_t created_;
  std::vector<std::string> stop_;
  std::size_t hold_ = 0;  // longest stop sequence - 1: text held back for a match
  bool role_sent_ = false, stopped_ = false, after_call_ = false;
  std::string pending_;  // answer text not yet sent (possible stop prefix)
  std::string content_, reasoning_;
  json::Value calls_ = json::Array{};
  int valid_calls_ = 0;
};

// The key of an assistant message (engine form) in the ReasoningMemo: its
// first tool call's id (unique per generation), else its text.
std::string memo_key(const json::Value& assistant);

// The reasoning of recent answers. Agent clients often send earlier
// assistant messages back without their reasoning_content; the template
// then renders a different prefix than the engine holds and prefix reuse
// fails on every round. Putting the reasoning back restores the exact
// prefix (V0 prefix-reuse report). Thread safe; the oldest entries go first.
class ReasoningMemo {
 public:
  explicit ReasoningMemo(std::size_t capacity = 256) : capacity_(capacity) {}
  void remember(const std::string& key, const std::string& reasoning);
  // Fills reasoning_content into assistant messages that lack it; returns
  // how many it filled.
  int restore(json::Value& messages) const;

 private:
  mutable std::mutex mu_;
  std::size_t capacity_;
  std::deque<std::pair<std::string, std::string>> entries_;
};

// Agent sessions: which earlier run an answer belongs to, so a request that
// carries it continues that run's session (runs.session_of). Keyed like the
// reasoning memo (memo_key); in memory only, the last `capacity` answers.
class SessionIndex {
 public:
  explicit SessionIndex(std::size_t capacity = 1024) : capacity_(capacity) {}
  void remember(const std::string& key, std::int64_t session);
  // The session of the newest assistant message in `messages` that is known.
  std::optional<std::int64_t> find(const json::Value& messages) const;

 private:
  mutable std::mutex mu_;
  std::size_t capacity_;
  std::deque<std::pair<std::string, std::int64_t>> entries_;
};

}  // namespace doli::server::openai
