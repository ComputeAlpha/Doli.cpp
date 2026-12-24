#include "chat/format.h"

#include <stdexcept>

#include "chat/inkling2.h"
#include "chat/qwen4.h"

namespace doli::chat {

RenderOptions RenderOptions::from_request(const json::Value& req) {
  RenderOptions o;
  if (!req.is_object()) return o;
  if (const auto* v = req.find("reasoning_effort")) o.reasoning_effort = *v;
  if (const auto* v = req.find("enable_thinking")) o.enable_thinking = *v;
  if (const auto* v = req.find("preserve_thinking")) o.preserve_thinking = *v;
  if (const auto* v = req.find("tools")) o.tools = *v;
  if (const auto* v = req.find("add_generation_prompt"); v && v->is_bool()) o.add_generation_prompt = v->as_bool();
  return o;
}

const char* to_string(Channel c) noexcept {
  switch (c) {
    case Channel::kReasoning: return "reasoning";
    case Channel::kText: return "text";
    case Channel::kToolCall: return "tool_call";
  }
  return "?";
}

json::Value Delta::to_json() const {
  json::Value v = json::Object{};
  v.set("channel", to_string(channel));
  if (channel == Channel::kToolCall) {
    v.set("index", static_cast<std::int64_t>(index));
    if (!name.empty()) v.set("name", name);
    if (!arguments_delta.empty()) v.set("arguments_delta", arguments_delta);
    if (valid >= 0) v.set("valid", valid == 1);
  } else {
    v.set("text", text);
  }
  return v;
}

json::Value ToolCall::to_json() const {
  json::Value v = json::Object{};
  v.set("id", id);
  v.set("name", name);
  v.set("arguments", arguments);
  v.set("valid", valid);
  if (!valid) v.set("raw", raw);
  return v;
}

json::Value Parser::message() const {
  json::Value m = json::Object{};
  m.set("reasoning", reasoning_);
  m.set("text", text_);
  json::Value calls = json::Array{};
  for (const auto& c : calls_) calls.push_back(c.to_json());
  m.set("tool_calls", calls);
  return m;
}

std::unique_ptr<Format> make_format(const std::string& architecture, const tok::Tokenizer& tok) {
  if (architecture == "inkling2_loop") return std::make_unique<Inkling2Format>(tok);
  if (architecture == "qwen4exp") return std::make_unique<Qwen4Format>(tok);
  throw std::invalid_argument("no chat format for architecture '" + architecture + "'");
}

}  // namespace doli::chat
