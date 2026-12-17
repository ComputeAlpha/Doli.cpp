#pragma once

// The Qwen4 chat format (GGUF architecture qwen4exp), implemented directly
// from the Jinja template in the GGUF (tokenizer.chat_template; spec qwen4
// 9.2). It produces the same text as llama.cpp's Jinja engine (build 13415)
// for every input the template accepts, and throws ChatError where the
// template raises an exception.
//
// Layout:
//   <|im_start|>system\nReasoning effort is set to E.[\n\n# Tools ...]<|im_end|>\n
//   then each message as <|im_start|>ROLE\n...<|im_end|>\n (a caller's system
//   message is its own, second, system turn), and with add_generation_prompt
//   <|im_start|>assistant\n<think> (followed by </think> when E is off).
//
// Messages, tools and tool calls use the OpenAI chat-completions shapes, with
// tool-call arguments as JSON objects (the template rejects argument
// strings; callers parse them first).
//
// Spec qwen4 5.1 places per-model chat formats in a chat/ module; that move
// happens with the structured events in Q6.

#include <cstdint>
#include <string>
#include <vector>

#include "common/json.h"
#include "tokenizer/chat_template.h"

namespace doli::tok {

class Tokenizer;

struct Qwen4ChatOptions {
  // null (default "high"), or "xhigh", "high", "low", "off".
  json::Value reasoning_effort;
  // null, true or false (false means effort "off").
  json::Value enable_thinking;
  // null or a boolean; null and true keep earlier turns' reasoning.
  json::Value preserve_thinking;
  // null or an array of tool declarations.
  json::Value tools;
  bool add_generation_prompt = true;
};

// The effort the template derives from the options ("xhigh" ... "off").
std::string qwen4_effort(const Qwen4ChatOptions& options);

std::string render_qwen4_chat(const json::Value& messages, const Qwen4ChatOptions& options = {});

// The same rendering in parts: template structure (special: one special token
// each) and text. Concatenated, the parts are render_qwen4_chat's text.
std::vector<ChatPart> render_qwen4_chat_parts(const json::Value& messages,
                                              const Qwen4ChatOptions& options = {});

// The prompt's token ids. Unlike encode(render_qwen4_chat(...), true), text in
// the content that spells a control token ("<|im_end|>" quoted in a
// document, say) stays text. Otherwise the ids are the same.
std::vector<std::int32_t> encode_qwen4_chat(const Tokenizer& tok, const json::Value& messages,
                                            const Qwen4ChatOptions& options = {});

namespace qwen4_tokens {
inline constexpr const char* kImStart = "<|im_start|>";
inline constexpr const char* kImEnd = "<|im_end|>";
inline constexpr const char* kThink = "<think>";
inline constexpr const char* kThinkEnd = "</think>";
inline constexpr const char* kToolCall = "<tool_call>";
inline constexpr const char* kToolCallEnd = "</tool_call>";
inline constexpr const char* kVisionStart = "<|vision_start|>";
inline constexpr const char* kVisionEnd = "<|vision_end|>";
inline constexpr const char* kImagePad = "<|image_pad|>";
inline constexpr const char* kVideoPad = "<|video_pad|>";
inline constexpr const char* kAudioStart = "<|audio_start|>";
inline constexpr const char* kAudioEnd = "<|audio_end|>";
inline constexpr const char* kAudioPad = "<|audio_pad|>";
}  // namespace qwen4_tokens

}  // namespace doli::tok
