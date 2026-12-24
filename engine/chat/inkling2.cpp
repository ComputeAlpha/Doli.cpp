#include "chat/inkling2.h"

#include "sampler/grammar.h"
#include "tokenizer/chat_template.h"
#include "tokenizer/tokenizer.h"

namespace doli::chat {

namespace ct = tok::chat_tokens;

namespace {

tok::ChatOptions options_of(const RenderOptions& o) {
  tok::ChatOptions co;
  co.reasoning_effort = o.reasoning_effort;
  co.tools = o.tools;
  return co;
}

// Token counts after each of the first `n` occurrences of `end` in `tokens`
// (strictly inside the prompt).
std::vector<std::int64_t> ends_after(const std::vector<std::int32_t>& tokens, std::int32_t end, std::size_t n,
                                     std::size_t skip_newline_token_after, std::int32_t newline) {
  std::vector<std::int64_t> out;
  for (std::size_t i = 0; i < tokens.size() && out.size() < n; ++i) {
    if (tokens[i] != end) continue;
    std::size_t p = i + 1;
    if (skip_newline_token_after && p < tokens.size() && tokens[p] == newline) ++p;
    out.push_back(static_cast<std::int64_t>(p));
  }
  return out;
}

std::size_t leading_system(const json::Value& messages) {
  std::size_t n = 0;
  if (!messages.is_array()) return 0;
  for (const auto& m : messages.as_array()) {
    const auto* r = m.is_object() ? m.find("role") : nullptr;
    if (!r || !r->is_string() || (r->as_string() != "system" && r->as_string() != "developer")) break;
    ++n;
  }
  return n;
}

class Inkling2Parser final : public Parser {
 public:
  Inkling2Parser(const tok::Tokenizer& tok) : tok_(tok) {}

  void feed(std::int32_t token, const std::string& t, std::vector<Delta>& out) override {
    if (tok_.is_control(token)) {
      channels_.push_back(-1);
      control(t, out);
      return;
    }
    switch (state_) {
      case S::kReasoning: channels_.push_back(static_cast<int>(Channel::kReasoning)); break;
      case S::kHeader:
      case S::kToolJson: channels_.push_back(static_cast<int>(Channel::kToolCall)); break;
      default: channels_.push_back(static_cast<int>(Channel::kText)); break;
    }
    text(t, out);
  }

  void finish(const std::string& tail, std::vector<Delta>& out) override {
    if (!tail.empty()) text(tail, out);
    // A call cut short (length, cancel) is not reported: its JSON is
    // incomplete. A header with text but no marker is text.
    if (state_ == S::kHeader && !header_.empty()) {
      const std::string h = std::move(header_);
      header_.clear();
      state_ = S::kText;
      text(h, out);
    }
  }

 private:
  enum class S { kOutside, kHeader, kReasoning, kText, kToolJson };

  void control(const std::string& t, std::vector<Delta>& out) {
    if (t == ct::kEndSampling || t == ct::kModel || t == ct::kEndMessage) {
      if (state_ == S::kToolJson) close_call(out);
      state_ = t == ct::kModel ? S::kHeader : S::kOutside;
      header_.clear();
      return;
    }
    if (state_ == S::kHeader) {
      if (t == ct::kThinking) {
        state_ = S::kReasoning;
      } else if (t == ct::kInvokeToolJson) {
        state_ = S::kToolJson;
        name_ = header_;
        json_.clear();
      } else {
        state_ = S::kText;  // <|content_text|>, <|content_xml|>, anything else
      }
      header_.clear();
    }
  }

  void text(const std::string& t, std::vector<Delta>& out) {
    if (t.empty()) return;
    switch (state_) {
      case S::kHeader: header_ += t; return;
      case S::kToolJson: json_ += t; return;
      case S::kReasoning:
        reasoning_ += t;
        out.push_back(Delta::of(Channel::kReasoning, t));
        return;
      case S::kOutside:
        state_ = S::kText;
        [[fallthrough]];
      case S::kText:
        text_ += t;
        out.push_back(Delta::of(Channel::kText, t));
        return;
    }
  }

  void close_call(std::vector<Delta>& out) {
    ToolCall c;
    c.id = "call_" + std::to_string(calls_.size() + 1);
    c.name = name_;
    c.raw = json_;
    try {
      const json::Value v = json::parse(json_);
      const json::Value* name = v.is_object() ? v.find("name") : nullptr;
      const json::Value* args = v.is_object() ? v.find("args") : nullptr;
      if (name && name->is_string() && args && args->is_object() && name->as_string() == name_) {
        c.arguments = *args;
        c.valid = true;
      }
    } catch (const std::exception&) {
    }
    Delta d;
    d.channel = Channel::kToolCall;
    d.index = static_cast<int>(calls_.size());
    d.name = c.name;
    d.arguments_delta = c.valid ? json::dump(c.arguments) : std::string();
    d.valid = c.valid ? 1 : 0;
    out.push_back(std::move(d));
    calls_.push_back(std::move(c));
    name_.clear();
    json_.clear();
  }

  const tok::Tokenizer& tok_;
  S state_ = S::kOutside;
  std::string header_, name_, json_;
};

class Inkling2Grammar final : public Grammar {
 public:
  Inkling2Grammar(sampler::ToolCallGrammar::Tokens t, std::vector<std::string> names, const tok::Tokenizer& tok)
      : g_(t, std::move(names), [&tok](std::int32_t id) { return tok.piece(id, true); },
           [&tok](std::int32_t id) { return tok.is_control(id); }) {}
  void constrain(std::vector<std::int32_t>& ids, std::vector<float>& lp) override { g_.constrain(ids, lp); }
  void accept(std::int32_t id) override { g_.accept(id); }
  int violations() const noexcept override { return g_.violations(); }

 private:
  sampler::ToolCallGrammar g_;
};

}  // namespace

Inkling2Format::Inkling2Format(const tok::Tokenizer& tok) : tok_(tok) {
  image_ = tok.find(ct::kImagePlaceholder).value_or(-1);
  end_message_ = tok.find(ct::kEndMessage).value_or(-1);
  invoke_ = tok.find(ct::kInvokeToolJson).value_or(-1);
}

Prompt Inkling2Format::render(const json::Value& messages, const RenderOptions& options) const {
  Prompt p;
  p.tokens = tok::encode_chat(tok_, messages, options_of(options));
  const std::size_t n = leading_system(messages);
  if (n > 0) {
    auto e = ends_after(p.tokens, end_message_, n, 0, -1);
    if (e.size() == n && e.back() < static_cast<std::int64_t>(p.tokens.size())) p.prefix_ends.push_back(e.back());
  }
  return p;
}

std::string Inkling2Format::render_text(const json::Value& messages, const RenderOptions& options) const {
  return tok::render_chat(messages, options_of(options));
}

std::unique_ptr<Parser> Inkling2Format::parser(const Prompt&, const RenderOptions&) const {
  return std::make_unique<Inkling2Parser>(tok_);
}

std::unique_ptr<Grammar> Inkling2Format::grammar(const json::Value& tools) const {
  if (!tools.truthy()) return nullptr;
  std::vector<std::string> names;
  if (tools.is_array()) {
    for (const auto& t : tools.as_array()) {
      const auto* fn = t.find("function");
      const auto* name = (fn ? fn : &t)->find("name");
      if (name && name->is_string()) names.push_back(name->as_string());
    }
  }
  return std::make_unique<Inkling2Grammar>(sampler::ToolCallGrammar::Tokens{invoke_, end_message_}, std::move(names),
                                           tok_);
}

std::vector<std::int32_t> Inkling2Format::stop_tokens() const { return {tok_.eos()}; }

std::vector<std::int32_t> Inkling2Format::turn_close() const {
  return {end_message_, tok_.find(ct::kEndSampling).value_or(tok_.eos())};
}

json::Value Inkling2Format::reasoning() const {
  json::Value r = json::Object{};
  r.set("option", "reasoning_effort");
  json::Value v = json::Array{};
  for (const char* s : {"none", "minimal", "low", "medium", "high", "xhigh", "max"}) v.push_back(s);
  r.set("values", v);
  r.set("numeric", true);  // a number in [0, 0.99] is accepted too
  r.set("default", "high");
  return r;
}

}  // namespace doli::chat
