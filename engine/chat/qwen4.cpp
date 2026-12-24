#include "chat/qwen4.h"

#include <algorithm>

#include "tokenizer/qwen4_chat.h"
#include "tokenizer/tokenizer.h"

namespace doli::chat {

namespace qt = tok::qwen4_tokens;

namespace {

constexpr std::string_view kFunction = "<function=";
constexpr std::string_view kParameter = "<parameter=";
constexpr std::string_view kFunctionEnd = "</function>";
constexpr std::string_view kValueEnd = "\n</parameter>";

bool is_ws(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

tok::Qwen4ChatOptions options_of(const RenderOptions& o) {
  tok::Qwen4ChatOptions q;
  q.reasoning_effort = o.reasoning_effort;
  q.enable_thinking = o.enable_thinking;
  q.preserve_thinking = o.preserve_thinking;
  q.tools = o.tools;
  q.add_generation_prompt = o.add_generation_prompt;
  return q;
}

bool starts_with(std::string_view s, std::string_view p) { return s.substr(0, p.size()) == p; }

// One output channel's text with the whitespace at its two ends dropped:
// leading whitespace is skipped, trailing whitespace held until more text
// follows.
class Trimmed {
 public:
  // Appends to `all` and returns the text to emit now.
  std::string push(std::string_view t, std::string& all) {
    if (!started_) {
      std::size_t b = 0;
      while (b < t.size() && is_ws(t[b])) ++b;
      t.remove_prefix(b);
      if (t.empty()) return {};
      started_ = true;
    }
    std::size_t e = t.size();
    while (e > 0 && is_ws(t[e - 1])) --e;
    if (e == 0) {
      held_ += t;
      return {};
    }
    std::string out = std::move(held_);
    out += t.substr(0, e);
    held_ = std::string(t.substr(e));
    all += out;
    return out;
  }
  // The channel ends here: held whitespace is dropped; the next text starts
  // a new run (its leading whitespace skipped too).
  void cut() {
    held_.clear();
    started_ = false;
  }

 private:
  bool started_ = false;
  std::string held_;
};

const Qwen4CallSyntax::Tool* find_tool(const std::vector<Qwen4CallSyntax::Tool>& tools, const std::string& name) {
  for (const auto& t : tools)
    if (t.name == name) return &t;
  return nullptr;
}

class Qwen4Parser final : public Parser {
 public:
  Qwen4Parser(const Qwen4Format& f, const tok::Tokenizer& tok, bool reasoning, std::vector<Qwen4CallSyntax::Tool> tools)
      : tok_(tok), tools_(std::move(tools)), state_(reasoning ? S::kReasoning : S::kText) {
    (void)f;
    think_ = tok.find(qt::kThink).value_or(-1);
    think_end_ = tok.find(qt::kThinkEnd).value_or(-1);
    call_ = tok.find(qt::kToolCall).value_or(-1);
    call_end_ = tok.find(qt::kToolCallEnd).value_or(-1);
    im_end_ = tok.find(qt::kImEnd).value_or(-1);
  }

  void feed(std::int32_t token, const std::string& t, std::vector<Delta>& out) override {
    if (tok_.is_control(token)) {
      channels_.push_back(-1);
      control(token, out);
      return;
    }
    channels_.push_back(static_cast<int>(state_ == S::kReasoning ? Channel::kReasoning
                                         : state_ == S::kCall    ? Channel::kToolCall
                                                                 : Channel::kText));
    text(t, out);
  }

  void finish(const std::string& tail, std::vector<Delta>& out) override {
    if (!tail.empty()) text(tail, out);
    // A call cut short (length, cancel) is not reported.
  }

 private:
  enum class S { kReasoning, kText, kCall, kEnded };

  void control(std::int32_t id, std::vector<Delta>& out) {
    if (state_ == S::kEnded) return;
    if (state_ == S::kCall) {
      if (id == call_end_) {
        close_call(out);
        state_ = S::kText;
        txt_.cut();
      } else if (id == im_end_) {
        state_ = S::kEnded;  // unterminated call: not reported
      }
      return;
    }
    if (id == think_) {
      txt_.cut();
      state_ = S::kReasoning;
    } else if (id == think_end_) {
      rsn_.cut();
      state_ = S::kText;
    } else if (id == call_) {
      rsn_.cut();
      txt_.cut();
      state_ = S::kCall;
      raw_.clear();
      named_ = false;
    } else if (id == im_end_) {
      rsn_.cut();
      txt_.cut();
      state_ = S::kEnded;
    }
  }

  void text(const std::string& t, std::vector<Delta>& out) {
    switch (state_) {
      case S::kReasoning:
        if (auto d = rsn_.push(t, reasoning_); !d.empty()) out.push_back(Delta::of(Channel::kReasoning, std::move(d)));
        return;
      case S::kText:
        if (auto d = txt_.push(t, text_); !d.empty()) out.push_back(Delta::of(Channel::kText, std::move(d)));
        return;
      case S::kCall: {
        raw_ += t;
        if (!named_) {
          const auto f = raw_.find(kFunction);
          const auto e = f == std::string::npos ? f : raw_.find('>', f);
          if (e != std::string::npos) {
            named_ = true;
            Delta d;
            d.channel = Channel::kToolCall;
            d.index = static_cast<int>(calls_.size());
            d.name = raw_.substr(f + kFunction.size(), e - f - kFunction.size());
            out.push_back(std::move(d));
          }
        }
        return;
      }
      case S::kEnded:
        return;
    }
  }

  void close_call(std::vector<Delta>& out) {
    ToolCall c;
    c.id = "call_" + std::to_string(calls_.size() + 1);
    c.raw = raw_;
    parse_call(raw_, c);
    Delta d;
    d.channel = Channel::kToolCall;
    d.index = static_cast<int>(calls_.size());
    if (!named_) d.name = c.name;
    d.arguments_delta = c.valid ? json::dump(c.arguments) : std::string();
    d.valid = c.valid ? 1 : 0;
    out.push_back(std::move(d));
    calls_.push_back(std::move(c));
  }

  void parse_call(std::string_view s, ToolCall& c) const {
    std::size_t i = 0;
    auto skip_ws = [&] {
      while (i < s.size() && is_ws(s[i])) ++i;
    };
    skip_ws();
    if (!starts_with(s.substr(i), kFunction)) return;
    i += kFunction.size();
    const auto gt = s.find('>', i);
    if (gt == std::string_view::npos) return;
    c.name = std::string(s.substr(i, gt - i));
    i = gt + 1;
    const Qwen4CallSyntax::Tool* tool = find_tool(tools_, c.name);
    if (!tools_.empty() && !tool) return;
    json::Value args = json::Object{};
    for (;;) {
      skip_ws();
      if (starts_with(s.substr(i), kFunctionEnd)) break;
      if (!starts_with(s.substr(i), kParameter)) return;
      i += kParameter.size();
      const auto pg = s.find('>', i);
      if (pg == std::string_view::npos) return;
      const std::string key(s.substr(i, pg - i));
      i = pg + 1;
      if (i < s.size() && s[i] == '\n') ++i;
      auto end = s.find(kValueEnd, i);
      std::size_t next;
      if (end == std::string_view::npos) {
        end = s.find("</parameter>", i);
        if (end == std::string_view::npos) return;
        next = end + std::string_view("</parameter>").size();
      } else {
        next = end + kValueEnd.size();
      }
      const std::string value(s.substr(i, end - i));
      bool as_json = false;
      if (tool)
        for (const auto& [n, j] : tool->params)
          if (n == key) as_json = j;
      json::Value v = value;
      if (as_json) {
        try {
          v = json::parse(value);
        } catch (const std::exception&) {
          v = value;
        }
      }
      args.set(key, v);
      i = next;
    }
    c.arguments = std::move(args);
    c.valid = true;
  }

  const tok::Tokenizer& tok_;
  std::vector<Qwen4CallSyntax::Tool> tools_;
  S state_;
  Trimmed rsn_, txt_;
  std::string raw_;
  bool named_ = false;
  std::int32_t think_ = -1, think_end_ = -1, call_ = -1, call_end_ = -1, im_end_ = -1;
};

class Qwen4Grammar final : public Grammar {
 public:
  Qwen4Grammar(const tok::Tokenizer& tok, std::vector<Qwen4CallSyntax::Tool> tools)
      : tok_(tok), tools_(std::move(tools)), syn_(&tools_) {
    call_ = tok.find(qt::kToolCall).value_or(-1);
    call_end_ = tok.find(qt::kToolCallEnd).value_or(-1);
  }

  void constrain(std::vector<std::int32_t>& ids, std::vector<float>& lp) override {
    if (!inside_) return;
    std::vector<std::int32_t> ki;
    std::vector<float> kl;
    for (std::size_t i = 0; i < ids.size(); ++i) {
      if (allowed(ids[i])) {
        ki.push_back(ids[i]);
        kl.push_back(lp[i]);
      }
    }
    if (ki.empty()) {
      ++violations_;
      return;
    }
    ids = std::move(ki);
    lp = std::move(kl);
  }

  void accept(std::int32_t id) override {
    if (!inside_) {
      if (id == call_) {
        inside_ = true;
        syn_ = Qwen4CallSyntax(&tools_);
      }
      return;
    }
    if (id == call_end_) {
      inside_ = false;
      return;
    }
    if (tok_.is_control(id)) return;  // only after a violation
    for (char c : tok_.piece(id, false)) syn_.feed(c);
  }

  int violations() const noexcept override { return violations_; }

 private:
  bool allowed(std::int32_t id) const {
    if (id == call_end_) return syn_.can_close();
    if (tok_.is_control(id)) return false;
    Qwen4CallSyntax s = syn_;
    for (char c : tok_.piece(id, false))
      if (!s.feed(c)) return false;
    return true;
  }

  const tok::Tokenizer& tok_;
  std::vector<Qwen4CallSyntax::Tool> tools_;
  Qwen4CallSyntax syn_;
  bool inside_ = false;
  int violations_ = 0;
  std::int32_t call_ = -1, call_end_ = -1;
};

}  // namespace

// ---------------------------------------------------------------------------
// Qwen4CallSyntax
// ---------------------------------------------------------------------------

bool Qwen4CallSyntax::name_char(char c) const noexcept {
  return c != '>' && c != '<' && !is_ws(c);
}

bool Qwen4CallSyntax::value_char(char c) { return !json_ || jp_.feed(std::string_view(&c, 1)); }

bool Qwen4CallSyntax::feed(char c) {
  switch (s_) {
    case S::kLead:
      if (is_ws(c)) return true;
      if (c != '<') return false;
      lit_ = "<";
      s_ = S::kFnLit;
      return true;
    case S::kFnLit:
      lit_ += c;
      if (!starts_with(kFunction, lit_)) return false;
      if (lit_.size() == kFunction.size()) {
        s_ = S::kFnName;
        name_.clear();
      }
      return true;
    case S::kFnName: {
      const bool any = !tools_ || tools_->empty();
      if (c == '>') {
        if (name_.empty()) return false;
        tool_ = -1;
        if (!any) {
          for (std::size_t i = 0; i < tools_->size(); ++i)
            if ((*tools_)[i].name == name_) tool_ = static_cast<int>(i);
          if (tool_ < 0) return false;
        }
        s_ = S::kAfterOpen;
        return true;
      }
      if (!name_char(c)) return false;
      name_ += c;
      if (any) return true;
      return std::any_of(tools_->begin(), tools_->end(), [&](const Tool& t) { return starts_with(t.name, name_); });
    }
    case S::kAfterOpen:
      if (is_ws(c)) return true;
      if (c != '<') return false;
      lit_ = "<";
      s_ = S::kTag;
      return true;
    case S::kTag:
      lit_ += c;
      if (lit_ == kParameter) {
        s_ = S::kParamName;
        name_.clear();
        return true;
      }
      if (lit_ == kFunctionEnd) {
        s_ = S::kClosed;
        return true;
      }
      return starts_with(kParameter, lit_) || starts_with(kFunctionEnd, lit_);
    case S::kParamName: {
      const auto* params = tool_ >= 0 ? &(*tools_)[static_cast<std::size_t>(tool_)].params : nullptr;
      const bool any = !params || params->empty();
      if (c == '>') {
        if (name_.empty()) return false;
        json_ = false;
        if (!any) {
          const auto it = std::find_if(params->begin(), params->end(), [&](const auto& p) { return p.first == name_; });
          if (it == params->end()) return false;
          json_ = it->second;
        }
        jp_ = sampler::JsonPrefix();
        hold_.clear();
        s_ = S::kValueStart;
        return true;
      }
      if (!name_char(c)) return false;
      name_ += c;
      if (any) return true;
      return std::any_of(params->begin(), params->end(), [&](const auto& p) { return starts_with(p.first, name_); });
    }
    case S::kValueStart:
      if (c != '\n') return false;
      s_ = S::kValue;
      return true;
    case S::kValue:
      hold_ += c;
      while (!hold_.empty() && !starts_with(kValueEnd, hold_)) {
        if (!value_char(hold_.front())) return false;
        hold_.erase(0, 1);
      }
      if (hold_ == kValueEnd) {
        if (json_) {
          sampler::JsonPrefix j = jp_;  // a trailing space ends a bare number
          if (!j.feed(" ") || !j.complete()) return false;
        }
        hold_.clear();
        s_ = S::kAfterOpen;
      }
      return true;
    case S::kClosed:
      return is_ws(c);
  }
  return false;
}

// ---------------------------------------------------------------------------
// Qwen4Format
// ---------------------------------------------------------------------------

Qwen4Format::Qwen4Format(const tok::Tokenizer& tok) : tok_(tok) {
  im_end_ = tok.find(qt::kImEnd).value_or(-1);
  eot_ = tok.find("<|endoftext|>").value_or(-1);
  image_ = tok.find(qt::kImagePad).value_or(-1);
  const auto nl = tok.encode("\n", false);
  newline_ = nl.size() == 1 ? nl[0] : -1;
}

std::vector<Qwen4CallSyntax::Tool> Qwen4Format::tools_of(const json::Value& tools) {
  std::vector<Qwen4CallSyntax::Tool> out;
  if (!tools.is_array()) return out;
  for (const auto& t : tools.as_array()) {
    if (!t.is_object()) continue;
    const auto* fn = t.find("function");
    const json::Value& f = fn && fn->is_object() ? *fn : t;
    const auto* name = f.find("name");
    if (!name || !name->is_string()) continue;
    Qwen4CallSyntax::Tool tool;
    tool.name = name->as_string();
    const auto* params = f.find("parameters");
    const auto* props = params && params->is_object() ? params->find("properties") : nullptr;
    if (props && props->is_object()) {
      for (const auto& [k, schema] : props->as_object()) {
        // JSON unless the schema says string (or gives no single type).
        bool as_json = false;
        const auto* ty = schema.is_object() ? schema.find("type") : nullptr;
        if (ty && ty->is_string()) as_json = ty->as_string() != "string";
        tool.params.emplace_back(k, as_json);
      }
    }
    out.push_back(std::move(tool));
  }
  return out;
}

Prompt Qwen4Format::render(const json::Value& messages, const RenderOptions& options) const {
  const auto q = options_of(options);
  Prompt p;
  p.tokens = tok::encode_qwen4_chat(tok_, messages, q);
  p.starts_in_reasoning = tok::qwen4_effort(q) != "off";
  // Ends of the format's system turn (effort line, tools) and of the
  // caller's leading system messages: after their <|im_end|>\n.
  std::size_t lead = 0;
  for (const auto& m : messages.as_array()) {
    const auto* r = m.is_object() ? m.find("role") : nullptr;
    if (!r || !r->is_string() || (r->as_string() != "system" && r->as_string() != "developer")) break;
    ++lead;
  }
  std::size_t seen = 0;
  const auto n = static_cast<std::int64_t>(p.tokens.size());
  for (std::size_t i = 0; i < p.tokens.size() && seen <= lead; ++i) {
    if (p.tokens[i] != im_end_) continue;
    ++seen;
    std::size_t e = i + 1;
    if (e < p.tokens.size() && p.tokens[e] == newline_) ++e;
    if ((seen == 1 || seen == lead + 1) && static_cast<std::int64_t>(e) < n) p.prefix_ends.push_back(static_cast<std::int64_t>(e));
  }
  return p;
}

std::string Qwen4Format::render_text(const json::Value& messages, const RenderOptions& options) const {
  return tok::render_qwen4_chat(messages, options_of(options));
}

std::unique_ptr<Parser> Qwen4Format::parser(const Prompt& prompt, const RenderOptions& options) const {
  return std::make_unique<Qwen4Parser>(*this, tok_, prompt.starts_in_reasoning, tools_of(options.tools));
}

std::unique_ptr<Grammar> Qwen4Format::grammar(const json::Value& tools) const {
  if (!tools.truthy()) return nullptr;
  return std::make_unique<Qwen4Grammar>(tok_, tools_of(tools));
}

json::Value Qwen4Format::reasoning() const {
  json::Value r = json::Object{};
  r.set("option", "reasoning_effort");
  json::Value v = json::Array{};
  for (const char* s : {"off", "low", "high", "xhigh"}) v.push_back(s);
  r.set("values", v);
  r.set("default", "high");
  return r;
}

}  // namespace doli::chat
