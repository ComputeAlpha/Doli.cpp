#pragma once

// Constraint for tool calls (spec 5.1 sampler; plan M1.6).
//
// Inkling 2 writes a tool call as
//   <|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>
// (the chat template's render_tool_calls). Outside a call nothing is
// constrained. After <|content_invoke_tool_json|> the text must stay a
// prefix of {"name":"<declared tool>","args":<JSON object>} (whitespace
// allowed between JSON tokens), and once the object is closed only
// <|end_message|> may follow. Candidates that would break this are removed
// before sampling.
//
// The engine samples from the top candidates of each position (32 at most),
// so a constraint can only choose among them. If none qualifies the
// candidates are left as they are and the violation is counted.

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace doli::sampler {

// Incremental JSON syntax check over bytes (RFC 8259 grammar, any value).
class JsonPrefix {
 public:
  // Feeds bytes; false (and the state is undefined) when they cannot
  // continue a JSON text.
  bool feed(std::string_view bytes);
  // A complete value has been read (trailing whitespace allowed).
  bool complete() const noexcept;

 private:
  enum class S : std::uint8_t {
    kValue,      // expecting a value
    kAfter,      // after a value (in a container: , or close; top level: done)
    kKeyOrEnd,   // after '{': key string or '}'
    kKey,        // after ',' in an object: key string
    kColon,      // after a key
    kValueOrEnd, // after '[': value or ']'
    kString,     // inside a string
    kEscape,     // after a backslash
    kUnicode,    // inside \uXXXX (n_hex_ digits read)
    kNumber,     // inside a number (sub-state in num_)
    kLiteral,    // inside true/false/null
  };
  bool step(char c);
  bool end_number();

  S s_ = S::kValue;
  std::vector<char> stack_;  // '{' or '['
  bool key_ = false;         // the string being read is an object key
  int n_hex_ = 0;
  int num_ = 0;              // number sub-state
  std::string literal_;      // remaining characters of a literal
  bool done_ = false;        // top-level value complete
};

class ToolCallGrammar {
 public:
  struct Tokens {
    std::int32_t invoke_json = -1;  // <|content_invoke_tool_json|>
    std::int32_t end_message = -1;  // <|end_message|>
  };
  // piece(id) is the token's text (control tokens rendered); is_special(id)
  // tells control tokens apart. names: the declared tools (empty: any name).
  ToolCallGrammar(Tokens tokens, std::vector<std::string> names,
                  std::function<std::string(std::int32_t)> piece,
                  std::function<bool(std::int32_t)> is_special);

  // Removes candidates (and their log-probabilities) that would break the
  // constraint. Leaves them all when none qualifies.
  void constrain(std::vector<std::int32_t>& ids, std::vector<float>& logprobs);
  // Advances past a picked token.
  void accept(std::int32_t id);

  bool inside() const noexcept { return inside_; }
  int violations() const noexcept { return violations_; }

 private:
  bool allowed(std::int32_t id) const;
  bool text_ok(const std::string& text, const JsonPrefix& json, std::size_t pos) const;

  Tokens tok_;
  std::vector<std::string> prefixes_;  // {"name":"NAME","args":  per tool
  std::function<std::string(std::int32_t)> piece_;
  std::function<bool(std::int32_t)> special_;
  bool inside_ = false;
  std::string text_;  // text since <|content_invoke_tool_json|>
  JsonPrefix json_;
  int violations_ = 0;
};

}  // namespace doli::sampler
