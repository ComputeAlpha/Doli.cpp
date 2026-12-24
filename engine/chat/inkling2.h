#pragma once

// The Inkling 2 chat format (tokenizer/chat_template.h) behind chat::Format.
//
// Output: a model turn is a series of messages, each opened by
// <|message_model|>:
//   <|message_model|><|content_thinking|>...<|end_message|>        reasoning
//   <|message_model|><|content_text|>...<|end_message|>            text
//   <|message_model|>NAME<|content_invoke_tool_json|>{...}<|end_message|>  tool call
//   <|content_model_end_sampling|>                                 end of turn
// Text outside any message (a model that skips the header) counts as text.
// A tool call is reported in one delta when it closes (name and arguments).
// Same rules as the server's parser it replaces (server/chat/output_parser).

#include "chat/format.h"

namespace doli::chat {

class Inkling2Format final : public Format {
 public:
  explicit Inkling2Format(const tok::Tokenizer& tok);
  const char* name() const noexcept override { return "inkling2"; }
  Prompt render(const json::Value& messages, const RenderOptions& options) const override;
  std::string render_text(const json::Value& messages, const RenderOptions& options) const override;
  std::unique_ptr<Parser> parser(const Prompt& prompt, const RenderOptions& options) const override;
  std::unique_ptr<Grammar> grammar(const json::Value& tools) const override;
  std::vector<std::int32_t> stop_tokens() const override;
  std::int32_t image_token() const override { return image_; }
  std::vector<std::int32_t> turn_close() const override;
  json::Value reasoning() const override;

 private:
  const tok::Tokenizer& tok_;
  std::int32_t image_ = -1, end_message_ = -1, invoke_ = -1;
};

}  // namespace doli::chat
