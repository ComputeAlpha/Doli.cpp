#include "chat/structured.h"

namespace doli::server {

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

namespace {

std::string str(const json::Value& o, const char* k) {
  const json::Value* v = o.find(k);
  return v && v->is_string() ? v->as_string() : std::string();
}

}  // namespace

void StructuredOutput::delta(const json::Value& ev) {
  const std::string channel = str(ev, "channel");
  if (channel == "reasoning") {
    const std::string t = str(ev, "text");
    reasoning_ += t;
    if (cb_.reasoning && !t.empty()) cb_.reasoning(t);
    return;
  }
  if (channel == "text") {
    const std::string t = str(ev, "text");
    answer_ += t;
    if (cb_.answer && !t.empty()) cb_.answer(t);
    return;
  }
  if (channel != "tool_call") return;
  const json::Value* ix = ev.find("index");
  if (!ix || !ix->is_int() || ix->as_int() < 0) return;
  const auto i = static_cast<std::size_t>(ix->as_int());
  if (open_names_.size() <= i) open_names_.resize(i + 1);
  if (auto n = str(ev, "name"); !n.empty()) open_names_[i] = n;
  const json::Value* valid = ev.find("valid");
  if (!valid || !valid->is_bool()) return;  // not the closing delta
  ToolCall c;
  c.id = id_prefix_ + std::to_string(calls_.size() + 1);
  c.name = open_names_[i];
  c.valid = valid->as_bool();
  if (c.valid) {
    try {
      c.arguments = json::parse(str(ev, "arguments_delta"));
      if (!c.arguments.is_object()) {
        c.valid = false;
        c.arguments = json::Value();
      }
    } catch (const std::exception&) {
      c.valid = false;
    }
  }
  calls_.push_back(c);
  if (cb_.tool_call) cb_.tool_call(calls_.back());
}

void StructuredOutput::done(const json::Value& ev) {
  if (const json::Value* m = ev.find("message"); m && m->is_object()) {
    reasoning_ = str(*m, "reasoning");
    answer_ = str(*m, "text");
    std::vector<ToolCall> calls;
    if (const json::Value* tc = m->find("tool_calls"); tc && tc->is_array()) {
      for (const auto& x : tc->as_array()) {
        if (!x.is_object()) continue;
        ToolCall c;
        c.id = id_prefix_ + std::to_string(calls.size() + 1);
        c.name = str(x, "name");
        const json::Value* v = x.find("valid");
        c.valid = v && v->is_bool() && v->as_bool();
        if (const json::Value* a = x.find("arguments"); c.valid && a && a->is_object()) c.arguments = *a;
        else c.valid = false;
        c.raw = str(x, "raw");
        calls.push_back(std::move(c));
      }
    }
    calls_ = std::move(calls);
  }
  classes_.clear();
  const std::string ch = str(ev, "token_channels");
  classes_.reserve(ch.size());
  for (const char c : ch) {
    classes_.push_back(c == 'r'   ? TokenClass::kReasoning
                       : c == 't' ? TokenClass::kAnswer
                       : c == 'k' ? TokenClass::kToolCall
                                  : TokenClass::kControl);
  }
}

}  // namespace doli::server
