#pragma once

// The Qwen4 chat format (tokenizer/qwen4_chat.h) behind chat::Format
// (spec qwen4 9.2).
//
// Output after the generation prompt `<|im_start|>assistant\n<think>`:
//   REASONING</think>TEXT<tool_call>\n<function=NAME>\n<parameter=ARG>\nVALUE\n</parameter>\n...
//   </function>\n</tool_call>...<|im_end|>
// (with effort "off" the prompt already closed the reasoning). <think>,
// </think>, <tool_call>, </tool_call> and <|im_end|> are single control
// tokens. Whitespace at the two ends of the reasoning and of the text is
// dropped, as the template trims them in history. Parameter values are
// strings unless the tool's schema gives the parameter another JSON type,
// in which case the value is parsed as JSON (and kept as a string when it
// does not parse). A tool call is reported in two deltas: its name when
// `<function=NAME>` is complete, its arguments when it closes.
//
// Grammar: inside <tool_call> the text must follow the format above with a
// declared function name, declared parameter names (when the schema lists
// properties) and, for parameters of a non-string JSON type, a JSON value;
// </tool_call> is allowed only after </function>, and no other control
// token inside a call.

#include "chat/format.h"
#include "sampler/grammar.h"

namespace doli::chat {

// The XML tool-call syntax, checked one character at a time; copyable so a
// candidate can be tried on a copy.
class Qwen4CallSyntax {
 public:
  struct Tool {
    std::string name;
    // Declared parameters with a non-string JSON type flag; empty: any name.
    std::vector<std::pair<std::string, bool>> params;
  };
  explicit Qwen4CallSyntax(const std::vector<Tool>* tools) : tools_(tools) {}

  // False when `c` cannot continue a call (the state is then undefined).
  bool feed(char c);
  // `</tool_call>` may follow now.
  bool can_close() const noexcept { return s_ == S::kClosed; }

 private:
  enum class S : std::uint8_t {
    kLead,       // whitespace, then "<function="
    kFnLit,      // inside "<function="
    kFnName,     // function name, up to '>'
    kAfterOpen,  // whitespace, then "<parameter=" or "</function>"
    kTag,        // inside one of those two literals
    kParamName,  // parameter name, up to '>'
    kValueStart, // the newline after "<parameter=NAME>"
    kValue,      // value text, up to "\n</parameter>"
    kClosed,     // after "</function>": whitespace only
  };
  bool name_char(char c) const noexcept;
  bool value_char(char c);

  const std::vector<Tool>* tools_;
  S s_ = S::kLead;
  std::string lit_;   // literal matched so far (kFnLit, kTag)
  std::string name_;  // function or parameter name read so far
  int tool_ = -1;     // index of the function in tools_ (-1: undeclared, any)
  bool json_ = false; // the current parameter's value is JSON
  std::string hold_;  // value characters that may begin "\n</parameter>"
  sampler::JsonPrefix jp_;  // the JSON value so far
};

class Qwen4Format final : public Format {
 public:
  explicit Qwen4Format(const tok::Tokenizer& tok);
  const char* name() const noexcept override { return "qwen4"; }
  Prompt render(const json::Value& messages, const RenderOptions& options) const override;
  std::string render_text(const json::Value& messages, const RenderOptions& options) const override;
  std::unique_ptr<Parser> parser(const Prompt& prompt, const RenderOptions& options) const override;
  std::unique_ptr<Grammar> grammar(const json::Value& tools) const override;
  std::vector<std::int32_t> stop_tokens() const override { return {im_end_, eot_}; }
  std::int32_t image_token() const override { return image_; }
  std::vector<std::int32_t> turn_close() const override { return {im_end_}; }
  json::Value reasoning() const override;

  // Declared tools and their parameters' JSON types, from OpenAI tool
  // declarations.
  static std::vector<Qwen4CallSyntax::Tool> tools_of(const json::Value& tools);

 private:
  const tok::Tokenizer& tok_;
  std::int32_t im_end_ = -1, eot_ = -1, image_ = -1, newline_ = -1;
  std::int32_t think_ = -1, think_end_ = -1, call_ = -1, call_end_ = -1;
};

}  // namespace doli::chat
