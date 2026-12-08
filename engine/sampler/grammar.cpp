#include "sampler/grammar.h"

#include <algorithm>
#include <cctype>

namespace doli::sampler {

namespace {

bool is_ws(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }
bool is_digit(char c) { return c >= '0' && c <= '9'; }

}  // namespace

bool JsonPrefix::feed(std::string_view bytes) {
  for (char c : bytes) {
    if (!step(c)) return false;
  }
  return true;
}

bool JsonPrefix::complete() const noexcept {
  return done_ && stack_.empty() && s_ == S::kAfter;
}

bool JsonPrefix::end_number() {
  // Terminal number states: after "0", in integer digits, fraction digits, exponent digits.
  if (num_ != 1 && num_ != 2 && num_ != 4 && num_ != 7) return false;
  s_ = S::kAfter;
  if (stack_.empty()) done_ = true;
  return true;
}

bool JsonPrefix::step(char c) {
  auto value_done = [&] {
    s_ = S::kAfter;
    if (stack_.empty()) done_ = true;
  };
  switch (s_) {
    case S::kString:
      if (c == '"') {
        if (key_) {
          key_ = false;
          s_ = S::kColon;
        } else {
          value_done();
        }
      } else if (c == '\\') {
        s_ = S::kEscape;
      } else if (static_cast<unsigned char>(c) < 0x20) {
        return false;
      }
      return true;
    case S::kEscape:
      if (c == '"' || c == '\\' || c == '/' || c == 'b' || c == 'f' || c == 'n' || c == 'r' || c == 't') {
        s_ = S::kString;
        return true;
      }
      if (c == 'u') {
        s_ = S::kUnicode;
        n_hex_ = 0;
        return true;
      }
      return false;
    case S::kUnicode:
      if (!std::isxdigit(static_cast<unsigned char>(c))) return false;
      if (++n_hex_ == 4) s_ = S::kString;
      return true;
    case S::kLiteral:
      if (literal_.empty() || literal_[0] != c) return false;
      literal_.erase(0, 1);
      if (literal_.empty()) value_done();
      return true;
    case S::kNumber:
      switch (num_) {
        case 0:  // after '-'
          if (c == '0') num_ = 1;
          else if (is_digit(c)) num_ = 2;
          else return false;
          return true;
        case 1:  // after leading 0
        case 2:  // integer digits
          if (num_ == 2 && is_digit(c)) return true;
          if (c == '.') { num_ = 3; return true; }
          if (c == 'e' || c == 'E') { num_ = 5; return true; }
          break;
        case 3:  // after '.'
          if (is_digit(c)) { num_ = 4; return true; }
          return false;
        case 4:  // fraction digits
          if (is_digit(c)) return true;
          if (c == 'e' || c == 'E') { num_ = 5; return true; }
          break;
        case 5:  // after 'e'
          if (c == '+' || c == '-') { num_ = 6; return true; }
          if (is_digit(c)) { num_ = 7; return true; }
          return false;
        case 6:  // after exponent sign
          if (is_digit(c)) { num_ = 7; return true; }
          return false;
        case 7:  // exponent digits
          if (is_digit(c)) return true;
          break;
        default:
          return false;
      }
      if (!end_number()) return false;
      return step(c);
    default:
      break;
  }
  if (is_ws(c)) return true;
  switch (s_) {
    case S::kValueOrEnd:
      if (c == ']') {
        stack_.pop_back();
        value_done();
        return true;
      }
      [[fallthrough]];
    case S::kValue:
      switch (c) {
        case '{': stack_.push_back('{'); s_ = S::kKeyOrEnd; return true;
        case '[': stack_.push_back('['); s_ = S::kValueOrEnd; return true;
        case '"': key_ = false; s_ = S::kString; return true;
        case '-': num_ = 0; s_ = S::kNumber; return true;
        case 't': literal_ = "rue"; s_ = S::kLiteral; return true;
        case 'f': literal_ = "alse"; s_ = S::kLiteral; return true;
        case 'n': literal_ = "ull"; s_ = S::kLiteral; return true;
        default:
          if (c == '0') { num_ = 1; s_ = S::kNumber; return true; }
          if (is_digit(c)) { num_ = 2; s_ = S::kNumber; return true; }
          return false;
      }
    case S::kKeyOrEnd:
      if (c == '}') {
        stack_.pop_back();
        value_done();
        return true;
      }
      [[fallthrough]];
    case S::kKey:
      if (c != '"') return false;
      key_ = true;
      s_ = S::kString;
      return true;
    case S::kColon:
      if (c != ':') return false;
      s_ = S::kValue;
      return true;
    case S::kAfter:
      if (stack_.empty()) return false;  // only whitespace after the top-level value
      if (c == ',') {
        s_ = stack_.back() == '{' ? S::kKey : S::kValue;
        return true;
      }
      if ((c == '}' && stack_.back() == '{') || (c == ']' && stack_.back() == '[')) {
        stack_.pop_back();
        value_done();
        return true;
      }
      return false;
    default:
      return false;
  }
}

ToolCallGrammar::ToolCallGrammar(Tokens tokens, std::vector<std::string> names,
                                 std::function<std::string(std::int32_t)> piece,
                                 std::function<bool(std::int32_t)> is_special)
    : tok_(tokens), piece_(std::move(piece)), special_(std::move(is_special)) {
  for (const auto& n : names) {
    std::string esc;
    for (char c : n) {
      if (c == '"' || c == '\\') esc += '\\';
      esc += c;
    }
    prefixes_.push_back("{\"name\":\"" + esc + "\",\"args\":");
  }
}

bool ToolCallGrammar::text_ok(const std::string& text, const JsonPrefix& json, std::size_t pos) const {
  JsonPrefix j = json;
  if (!j.feed(std::string_view(text).substr(pos))) return false;
  if (prefixes_.empty()) return true;
  for (const auto& p : prefixes_) {
    if (text.size() <= p.size()) {
      if (p.compare(0, text.size(), text) == 0) return true;
      continue;
    }
    if (text.compare(0, p.size(), p) != 0) continue;
    // The arguments are an object.
    const auto first = text.find_first_not_of(" \t\r\n", p.size());
    if (first == std::string::npos || text[first] == '{') return true;
  }
  return false;
}

bool ToolCallGrammar::allowed(std::int32_t id) const {
  if (!inside_) return true;
  if (id == tok_.end_message) return json_.complete();
  if (special_(id)) return false;
  const std::string p = piece_(id);
  if (p.empty()) return false;
  return text_ok(text_ + p, json_, text_.size());
}

void ToolCallGrammar::constrain(std::vector<std::int32_t>& ids, std::vector<float>& logprobs) {
  if (!inside_) return;
  std::vector<std::int32_t> keep_ids;
  std::vector<float> keep_lp;
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (allowed(ids[i])) {
      keep_ids.push_back(ids[i]);
      keep_lp.push_back(logprobs[i]);
    }
  }
  if (keep_ids.empty()) {
    ++violations_;
    return;
  }
  ids = std::move(keep_ids);
  logprobs = std::move(keep_lp);
}

void ToolCallGrammar::accept(std::int32_t id) {
  if (!inside_) {
    if (id == tok_.invoke_json) {
      inside_ = true;
      text_.clear();
      json_ = JsonPrefix{};
    }
    return;
  }
  if (id == tok_.end_message || special_(id)) {
    inside_ = false;
    return;
  }
  const std::string p = piece_(id);
  text_ += p;
  json_.feed(p);
}

}  // namespace doli::sampler
