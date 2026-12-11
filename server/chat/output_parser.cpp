#include "chat/output_parser.h"

namespace doli::server {

namespace {
constexpr const char* kMessageModel = "<|message_model|>";
constexpr const char* kThinking = "<|content_thinking|>";
constexpr const char* kText = "<|content_text|>";
constexpr const char* kInvoke = "<|content_invoke_tool_json|>";
constexpr const char* kEndMessage = "<|end_message|>";
constexpr const char* kEndSampling = "<|content_model_end_sampling|>";
constexpr std::int32_t kFirstSpecialId = 200000;  // control tokens of the Inkling 2 vocabulary
}  // namespace

const char* to_string(TokenClass c) noexcept {
  switch (c) {
    case TokenClass::kControl: return "control";
    case TokenClass::kReasoning: return "reasoning";
    case TokenClass::kAnswer: return "answer";
    case TokenClass::kToolCall: return "tool_call";
  }
  return "?";
}

json::Value ToolCall::to_json() const {
  json::Value v = json::Object{};
  v.set("id", id);
  v.set("name", name);
  v.set("arguments", arguments);
  if (!valid) v.set("raw", raw);
  v.set("valid", valid);
  return v;
}

bool OutputParser::is_control(std::int32_t token, const std::string& text) {
  return token >= kFirstSpecialId && text.size() >= 4 && text.compare(0, 2, "<|") == 0 &&
         text.compare(text.size() - 2, 2, "|>") == 0;
}

void OutputParser::feed(std::int32_t token, const std::string& t) {
  if (is_control(token, t)) {
    classes_.push_back(TokenClass::kControl);
    control(t);
    return;
  }
  switch (state_) {
    case State::kReasoning: classes_.push_back(TokenClass::kReasoning); break;
    case State::kHeader:
    case State::kToolJson: classes_.push_back(TokenClass::kToolCall); break;
    default: classes_.push_back(TokenClass::kAnswer); break;
  }
  text(t);
}

void OutputParser::finish(const std::string& tail) {
  if (!tail.empty()) text(tail);
  // A turn cut short (length, cancel) may leave a tool call open; it is not
  // reported, since its JSON is incomplete. A header with text but no marker
  // is answer text the model wrote after <|message_model|>.
  if (state_ == State::kHeader && !header_.empty()) {
    const std::string h = std::move(header_);
    header_.clear();
    state_ = State::kAnswer;
    text(h);
  }
}

void OutputParser::control(const std::string& tok) {
  if (tok == kEndSampling) {
    if (state_ == State::kToolJson) close_tool_call();
    state_ = State::kOutside;
    ended_ = true;
    return;
  }
  if (tok == kMessageModel) {
    if (state_ == State::kToolJson) close_tool_call();
    state_ = State::kHeader;
    header_.clear();
    return;
  }
  if (tok == kEndMessage) {
    if (state_ == State::kToolJson) close_tool_call();
    state_ = State::kOutside;
    return;
  }
  if (state_ == State::kHeader) {
    if (tok == kThinking) {
      state_ = State::kReasoning;
    } else if (tok == kInvoke) {
      state_ = State::kToolJson;
      tool_name_ = header_;
      tool_json_.clear();
    } else {
      // kText, <|content_xml|> or anything else: answer text.
      state_ = State::kAnswer;
    }
    header_.clear();
    return;
  }
  // Other control tokens inside or between messages carry no text.
}

void OutputParser::text(const std::string& t) {
  if (t.empty()) return;
  switch (state_) {
    case State::kHeader: header_ += t; return;
    case State::kToolJson: tool_json_ += t; return;
    case State::kReasoning:
      reasoning_ += t;
      if (cb_.reasoning) cb_.reasoning(t);
      return;
    case State::kOutside:
      state_ = State::kAnswer;  // text without a header
      [[fallthrough]];
    case State::kAnswer:
      answer_ += t;
      if (cb_.answer) cb_.answer(t);
      return;
  }
}

void OutputParser::close_tool_call() {
  ToolCall call;
  call.id = id_prefix_ + std::to_string(calls_.size() + 1);
  call.name = tool_name_;
  call.raw = tool_json_;
  try {
    const json::Value v = json::parse(tool_json_);
    const json::Value* name = v.is_object() ? v.find("name") : nullptr;
    const json::Value* args = v.is_object() ? v.find("args") : nullptr;
    if (name && name->is_string() && args && args->is_object()) {
      call.arguments = *args;
      call.valid = name->as_string() == tool_name_;
      if (!call.valid) call.arguments = json::Value();
    }
  } catch (const std::exception&) {
    // Left invalid; the agent loop (M2.2) reports it back to the model.
  }
  tool_name_.clear();
  tool_json_.clear();
  calls_.push_back(call);
  if (cb_.tool_call) cb_.tool_call(calls_.back());
}

}  // namespace doli::server
