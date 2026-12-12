#pragma once

// The Inkling 2 chat format, implemented directly from the Jinja template in
// the GGUF (tokenizer.chat_template). It produces the same text as llama.cpp's
// Jinja engine for every input the template accepts, and throws ChatError
// where the template raises an exception.
//
// Messages, tools and tool calls use the OpenAI chat-completions shapes:
//   {"role": "user"|"assistant"|"system"|"tool", "content": string | [parts],
//    "reasoning_content"?, "tool_calls"?: [{"id"?, "function": {"name", "arguments": {...}}}],
//    "name"?, "tool_call_id"?}
//
// The template has no generation prompt: a prompt for the model to answer
// ends with the last message's <|end_message|>.

#include <stdexcept>
#include <cstdint>
#include <string>
#include <vector>

#include "common/json.h"

namespace doli::tok {

class Tokenizer;

class ChatError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

struct ChatOptions {
  // null: the template default (0.9). A string ("none" ... "max") or a number in [0, 0.99].
  json::Value reasoning_effort;
  // null or an array of tool declarations.
  json::Value tools;
};

std::string render_chat(const json::Value& messages, const ChatOptions& options = {});

// The same rendering in parts: template structure (special: one control
// token each) and content (text from messages, names, arguments, tool
// declarations). Concatenated, the parts are render_chat's text.
struct ChatPart {
  std::string text;
  bool special = false;
};
std::vector<ChatPart> render_chat_parts(const json::Value& messages, const ChatOptions& options = {});

// The prompt's token ids. Unlike encode(render_chat(...), true), text in the
// content that spells a control token ("<|end_message|>" quoted in a
// document, say) stays text: content cannot end a message, switch roles or
// claim an image slot. Otherwise the ids are the same.
std::vector<std::int32_t> encode_chat(const Tokenizer& tok, const json::Value& messages,
                                      const ChatOptions& options = {});

// Special-token strings used by the format.
namespace chat_tokens {
inline constexpr const char* kUser = "<|message_user|>";
inline constexpr const char* kModel = "<|message_model|>";
inline constexpr const char* kSystem = "<|message_system|>";
inline constexpr const char* kTool = "<|message_tool|>";
inline constexpr const char* kText = "<|content_text|>";
inline constexpr const char* kThinking = "<|content_thinking|>";
inline constexpr const char* kImage = "<|content_image|>";
inline constexpr const char* kImagePlaceholder = "<|unused_200054|>";
inline constexpr const char* kXml = "<|content_xml|>";
inline constexpr const char* kInvokeToolJson = "<|content_invoke_tool_json|>";
inline constexpr const char* kEndMessage = "<|end_message|>";
inline constexpr const char* kEndSampling = "<|content_model_end_sampling|>";
}  // namespace chat_tokens

}  // namespace doli::tok
