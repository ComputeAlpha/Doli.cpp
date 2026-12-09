#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace doli {

// Minimal streaming JSON writer for tool output and reports. Produces
// indented, valid JSON; misuse (e.g. a value without a key inside an object)
// is caught by assertions in debug builds.
class JsonWriter {
 public:
  explicit JsonWriter(int indent = 2) : indent_(indent) {}

  JsonWriter& begin_object();
  JsonWriter& end_object();
  JsonWriter& begin_array();
  JsonWriter& end_array();
  JsonWriter& key(std::string_view k);

  JsonWriter& value(std::string_view v);
  JsonWriter& value(const char* v) { return value(std::string_view(v)); }
  JsonWriter& value(bool v);
  JsonWriter& value(std::int64_t v);
  JsonWriter& value(std::uint64_t v);
  JsonWriter& value(int v) { return value(static_cast<std::int64_t>(v)); }
  JsonWriter& value(unsigned v) { return value(static_cast<std::uint64_t>(v)); }
  JsonWriter& value(double v);  // NaN and infinities are written as null
  JsonWriter& null();
  // A value that is already serialized JSON (inserted as is).
  JsonWriter& raw(std::string_view json);

  template <typename T>
  JsonWriter& field(std::string_view k, const T& v) {
    key(k);
    return value(v);
  }

  const std::string& str() const noexcept { return out_; }

  static std::string escape(std::string_view s);

 private:
  // One char per open container: 'o'/'a' = empty object/array,
  // 'O'/'A' = object/array with at least one member.
  bool in_object() const noexcept { return !stack_.empty() && (stack_.back() | 0x20) == 'o'; }
  bool top_empty() const noexcept { return stack_.back() >= 'a'; }
  void mark_top_nonempty() noexcept { stack_.back() = static_cast<char>(stack_.back() & ~0x20); }
  void before_value();
  void newline();

  std::string out_;
  std::string stack_;
  int indent_;
  bool after_key_ = false;
};

}  // namespace doli
