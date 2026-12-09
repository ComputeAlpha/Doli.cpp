#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace doli::json {

class ParseError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

class Value;
using Array = std::vector<Value>;
// Objects keep insertion order; lookups are linear (objects here are small).
using Object = std::vector<std::pair<std::string, Value>>;

// A JSON document value. Integers that fit in int64 keep their exact value;
// other numbers are doubles.
class Value {
 public:
  enum class Kind { kNull, kBool, kInt, kDouble, kString, kArray, kObject };

  Value() = default;
  Value(std::nullptr_t) {}
  Value(bool b) : v_(b) {}
  Value(int i) : v_(static_cast<std::int64_t>(i)) {}
  Value(std::int64_t i) : v_(i) {}
  Value(double d) : v_(d) {}
  Value(const char* s) : v_(std::string(s)) {}
  Value(std::string s) : v_(std::move(s)) {}
  Value(std::string_view s) : v_(std::string(s)) {}
  Value(Array a) : v_(std::make_shared<Array>(std::move(a))) {}
  Value(Object o) : v_(std::make_shared<Object>(std::move(o))) {}

  Kind kind() const noexcept { return static_cast<Kind>(v_.index()); }
  bool is_null() const noexcept { return kind() == Kind::kNull; }
  bool is_bool() const noexcept { return kind() == Kind::kBool; }
  bool is_number() const noexcept { return kind() == Kind::kInt || kind() == Kind::kDouble; }
  bool is_int() const noexcept { return kind() == Kind::kInt; }
  bool is_string() const noexcept { return kind() == Kind::kString; }
  bool is_array() const noexcept { return kind() == Kind::kArray; }
  bool is_object() const noexcept { return kind() == Kind::kObject; }

  bool as_bool() const;
  std::int64_t as_int() const;  // Int, or a Double with an integral value
  double as_double() const;     // any number
  const std::string& as_string() const;
  const Array& as_array() const;
  const Object& as_object() const;
  Array& as_array();
  Object& as_object();

  // Object member lookup; nullptr when absent or when this is not an object.
  const Value* find(std::string_view key) const noexcept;
  // Object member lookup that throws std::out_of_range when absent.
  const Value& at(std::string_view key) const;
  // Array element.
  const Value& at(std::size_t i) const;
  std::size_t size() const;  // array or object size

  // Appends or replaces an object member.
  Value& set(std::string key, Value v);
  // Appends an array element.
  Value& push_back(Value v);

  // "Truthy" in the Jinja sense: false for null, false, 0, "", [] and {}.
  bool truthy() const noexcept;

 private:
  std::variant<std::monostate, bool, std::int64_t, double, std::string, std::shared_ptr<Array>,
               std::shared_ptr<Object>>
      v_;
};

struct DumpOptions {
  bool sort_keys = false;
  // Compact separators (",", ":") when true; Python's default (", ", ": ") when false.
  bool compact = true;
  // Escape non-ASCII as \uXXXX (Python's ensure_ascii).
  bool ensure_ascii = false;
};

Value parse(std::string_view text);
std::string dump(const Value& v, const DumpOptions& opts = {});

// Shortest round-trip representation of a double, in Python repr style
// ("0.5", "1e-05", "3.0"). Used for numbers rendered into prompts.
std::string format_double(double d);

}  // namespace doli::json
