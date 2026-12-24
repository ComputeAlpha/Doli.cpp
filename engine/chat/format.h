#pragma once

// Per-model chat formats (spec qwen4 9.2): one implementation per format,
// behind one interface, so the engine renders prompts, splits its output
// into channels and constrains tool calls for whichever model it serves.
//
//   render   OpenAI-shaped messages, tools and reasoning options to prompt
//            token ids, plus the positions where the stable prefix ends (the
//            generator snapshots there, qwen4 8.2)
//   parser   the output token stream to channel deltas (reasoning, text,
//            tool_call) and, at the end, the assembled message
//   grammar  the tool-call constraint in the format's own syntax
//   recipe   the tokens that end a turn and the image placeholder
//
// Formats: "inkling2" (tokenizer/chat_template.h) and "qwen4"
// (tokenizer/qwen4_chat.h).

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "common/json.h"

namespace doli::tok {
class Tokenizer;
}

namespace doli::chat {

// Rendering options, as the request carries them (null: the format's
// default). Unknown or unsupported values throw tok::ChatError.
struct RenderOptions {
  json::Value reasoning_effort;   // inkling2: "none".."max" or a number; qwen4: "xhigh", "high", "low", "off"
  json::Value enable_thinking;    // qwen4: false means effort "off"
  json::Value preserve_thinking;  // qwen4
  json::Value tools;              // array of tool declarations, or null
  // qwen4: false leaves out the trailing assistant header, so a rendering of
  // a conversation is a prefix of the rendering of its continuation.
  // inkling2 has no generation prompt.
  bool add_generation_prompt = true;
  // Reads the fields above from a request object (missing fields stay null).
  static RenderOptions from_request(const json::Value& req);
};

struct Prompt {
  std::vector<std::int32_t> tokens;
  // Token counts at which the stable prefix ends, ascending: the end of the
  // format's own system part (effort line and tool list) and the end of the
  // caller's leading system messages. Positions equal to the prompt's
  // length are left out.
  std::vector<std::int64_t> prefix_ends;
  // The output parser starts inside the reasoning channel (the generation
  // prompt opened it).
  bool starts_in_reasoning = false;
};

enum class Channel { kReasoning, kText, kToolCall };
const char* to_string(Channel c) noexcept;

// One `delta` event (spec qwen4 9.2).
struct Delta {
  Channel channel = Channel::kText;
  std::string text;             // reasoning and text channels
  int index = -1;               // tool_call: the call's index in this output
  std::string name;             // tool_call: set on the call's first delta
  std::string arguments_delta;  // tool_call: JSON text of the arguments
  int valid = -1;               // tool_call: on the call's closing delta, 1 parsed, 0 not; -1 otherwise
  static Delta of(Channel c, std::string t) {
    Delta d;
    d.channel = c;
    d.text = std::move(t);
    return d;
  }
  json::Value to_json() const;  // {"channel", "text"} or {"channel", "index", "name"?, "arguments_delta"?}
};

struct ToolCall {
  std::string id;          // "call_<n>", n counting from 1 within this output
  std::string name;
  json::Value arguments;   // object, or null when the call did not parse
  std::string raw;         // the call as generated
  bool valid = false;
  json::Value to_json() const;
};

class Parser {
 public:
  virtual ~Parser() = default;
  // One output token and its text (complete UTF-8; control tokens as their
  // text). Appends the deltas it produces.
  virtual void feed(std::int32_t token, const std::string& text, std::vector<Delta>& out) = 0;
  // End of output; `tail` is text still buffered by the caller.
  virtual void finish(const std::string& tail, std::vector<Delta>& out) = 0;

  // The assembled message: {"reasoning", "text", "tool_calls": [ToolCall...]}.
  json::Value message() const;
  const std::string& reasoning() const noexcept { return reasoning_; }
  const std::string& text() const noexcept { return text_; }
  const std::vector<ToolCall>& tool_calls() const noexcept { return calls_; }
  // Per token fed, its channel (control tokens: -1).
  const std::vector<int>& channels() const noexcept { return channels_; }

 protected:
  std::string reasoning_, text_;
  std::vector<ToolCall> calls_;
  std::vector<int> channels_;
};

class Grammar {
 public:
  virtual ~Grammar() = default;
  // Removes candidates that would break the constraint (all kept when none
  // qualifies; the violation is counted).
  virtual void constrain(std::vector<std::int32_t>& ids, std::vector<float>& logprobs) = 0;
  virtual void accept(std::int32_t id) = 0;
  virtual int violations() const noexcept = 0;
};

class Format {
 public:
  virtual ~Format() = default;
  virtual const char* name() const noexcept = 0;  // "inkling2", "qwen4"

  virtual Prompt render(const json::Value& messages, const RenderOptions& options) const = 0;
  virtual std::string render_text(const json::Value& messages, const RenderOptions& options) const = 0;
  virtual std::unique_ptr<Parser> parser(const Prompt& prompt, const RenderOptions& options) const = 0;
  // Null when there is nothing to constrain (no tools declared).
  virtual std::unique_ptr<Grammar> grammar(const json::Value& tools) const = 0;

  // Turn recipe.
  virtual std::vector<std::int32_t> stop_tokens() const = 0;
  virtual std::int32_t image_token() const = 0;  // placeholder the engine expands per image row
  // Tokens that close an assistant turn the output left open (a length or
  // cancel stop), so a client holding the conversation's tokens can append
  // the next turn's rendering after them.
  virtual std::vector<std::int32_t> turn_close() const = 0;
  // How reasoning is controlled, for `hello`: {"option", "values", "default"}.
  virtual json::Value reasoning() const = 0;
};

// The format of a model architecture ("inkling2_loop", "qwen4exp"); throws
// std::invalid_argument for others. The tokenizer must outlive the format.
std::unique_ptr<Format> make_format(const std::string& architecture, const tok::Tokenizer& tok);

}  // namespace doli::chat
