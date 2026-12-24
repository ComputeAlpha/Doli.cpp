#pragma once
// The fake engine's chat module: the Inkling 2 output stream split into the
// structured events the real engine sends with `events: "structured"`
// (ipc.md, revision 2026-12-18; engine/chat/inkling2.cpp). Header-only, for
// doli-fake-engine.
//
//   <|message_model|><|content_thinking|>...<|end_message|>        reasoning
//   <|message_model|><|content_text|>...<|end_message|>            answer text
//   <|message_model|>NAME<|content_invoke_tool_json|>{...}<|end_message|>  tool call
//   <|content_model_end_sampling|>                                 end of turn

#include <cstdint>
#include <string>
#include <vector>

#include "common/json.h"

namespace doli::fake {

class ChatModule {
 public:
  // One output token (control tokens as their "<|...|>" text); appends the
  // `delta` event bodies (without type and id) it produces.
  void feed(bool control, const std::string& t, std::vector<json::Value>& out) {
    if (control) {
      channels_.push_back('c');
      on_control(t, out);
      return;
    }
    channels_.push_back(state_ == S::kReasoning ? 'r' : (state_ == S::kHeader || state_ == S::kJson) ? 'k' : 't');
    on_text(t, out);
  }

  void finish(const std::string& tail, std::vector<json::Value>& out) {
    if (!tail.empty()) on_text(tail, out);
    if (state_ == S::kHeader && !header_.empty()) {
      const std::string h = std::move(header_);
      header_.clear();
      state_ = S::kText;
      on_text(h, out);
    }
  }

  // done.message
  json::Value message() const {
    json::Value m = json::Object{};
    m.set("reasoning", reasoning_);
    m.set("text", text_);
    m.set("tool_calls", calls_);
    return m;
  }
  const std::string& channels() const { return channels_; }

 private:
  enum class S { kOutside, kHeader, kReasoning, kText, kJson };

  static json::Value delta(const char* channel) {
    json::Value d = json::Object{};
    d.set("channel", channel);
    return d;
  }

  void on_control(const std::string& tok, std::vector<json::Value>& out) {
    if (tok == "<|content_model_end_sampling|>" || tok == "<|message_model|>" || tok == "<|end_message|>") {
      if (state_ == S::kJson) close_call(out);
      state_ = tok == "<|message_model|>" ? S::kHeader : S::kOutside;
      header_.clear();
      return;
    }
    if (state_ == S::kHeader) {
      if (tok == "<|content_thinking|>") {
        state_ = S::kReasoning;
      } else if (tok == "<|content_invoke_tool_json|>") {
        state_ = S::kJson;
        name_ = header_;
        json_.clear();
        json::Value d = delta("tool_call");
        d.set("index", static_cast<std::int64_t>(calls_.size()));
        d.set("name", name_);
        out.push_back(d);
      } else {
        state_ = S::kText;
      }
      header_.clear();
    }
  }

  void on_text(const std::string& t, std::vector<json::Value>& out) {
    if (t.empty()) return;
    switch (state_) {
      case S::kHeader: header_ += t; return;
      case S::kJson: json_ += t; return;
      case S::kReasoning: {
        reasoning_ += t;
        json::Value d = delta("reasoning");
        d.set("text", t);
        out.push_back(d);
        return;
      }
      case S::kOutside:
        state_ = S::kText;
        [[fallthrough]];
      case S::kText: {
        text_ += t;
        json::Value d = delta("text");
        d.set("text", t);
        out.push_back(d);
        return;
      }
    }
  }

  void close_call(std::vector<json::Value>& out) {
    json::Value c = json::Object{};
    c.set("id", "call_" + std::to_string(calls_.size() + 1));
    c.set("name", name_);
    bool valid = false;
    json::Value args;
    try {
      const json::Value v = json::parse(json_);
      const json::Value* n = v.is_object() ? v.find("name") : nullptr;
      const json::Value* a = v.is_object() ? v.find("args") : nullptr;
      if (n && n->is_string() && a && a->is_object() && n->as_string() == name_) {
        valid = true;
        args = *a;
      }
    } catch (const std::exception&) {
    }
    c.set("arguments", args);
    c.set("valid", valid);
    if (!valid) c.set("raw", json_);
    json::Value d = delta("tool_call");
    d.set("index", static_cast<std::int64_t>(calls_.size()));
    if (valid) d.set("arguments_delta", json::dump(args));
    d.set("valid", valid);
    out.push_back(d);
    calls_.push_back(c);
    name_.clear();
    json_.clear();
  }

  S state_ = S::kOutside;
  std::string header_, name_, json_, reasoning_, text_, channels_;
  json::Value calls_ = json::Array{};
};

}  // namespace doli::fake
