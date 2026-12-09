#include "agent/schema.h"

#include <cmath>

namespace doli::server {

namespace {

bool is_type(const json::Value& v, const std::string& t) {
  if (t == "string") return v.is_string();
  if (t == "number") return v.is_number();
  if (t == "integer") {
    if (v.is_int()) return true;
    if (!v.is_number()) return false;
    const double d = v.as_double();
    return std::isfinite(d) && d == std::floor(d) && std::fabs(d) < 9.0e15;
  }
  if (t == "boolean") return v.is_bool();
  if (t == "object") return v.is_object();
  if (t == "array") return v.is_array();
  if (t == "null") return v.is_null();
  return true;  // unknown type names do not constrain
}

std::string kind_name(const json::Value& v) {
  if (v.is_null()) return "null";
  if (v.is_bool()) return "a boolean";
  if (v.is_int()) return "an integer";
  if (v.is_number()) return "a number";
  if (v.is_string()) return "a string";
  if (v.is_array()) return "an array";
  return "an object";
}

// UTF-8 code points.
std::size_t length(const std::string& s) {
  std::size_t n = 0;
  for (unsigned char c : s) n += (c & 0xC0) != 0x80;
  return n;
}

}  // namespace

std::string schema_error(const json::Value& value, const json::Value& schema, const std::string& path) {
  if (!schema.is_object()) return {};
  if (const auto* t = schema.find("type")) {
    bool ok = false;
    std::string want;
    if (t->is_string()) {
      ok = is_type(value, t->as_string());
      want = t->as_string();
    } else if (t->is_array()) {
      for (const auto& x : t->as_array()) {
        if (!x.is_string()) continue;
        ok = ok || is_type(value, x.as_string());
        want += (want.empty() ? "" : " or ") + x.as_string();
      }
    } else {
      ok = true;
    }
    if (!ok) return path + ": must be " + want + ", not " + kind_name(value);
  }
  if (const auto* e = schema.find("enum"); e && e->is_array()) {
    bool found = false;
    std::string list;
    for (const auto& x : e->as_array()) {
      found = found || json::dump(x) == json::dump(value);
      list += (list.empty() ? "" : ", ") + json::dump(x);
    }
    if (!found) return path + ": must be one of " + list;
  }
  if (value.is_number()) {
    if (const auto* m = schema.find("minimum"); m && m->is_number() && value.as_double() < m->as_double())
      return path + ": must be at least " + json::dump(*m);
    if (const auto* m = schema.find("maximum"); m && m->is_number() && value.as_double() > m->as_double())
      return path + ": must be at most " + json::dump(*m);
  }
  if (value.is_string()) {
    const auto n = length(value.as_string());
    if (const auto* m = schema.find("minLength"); m && m->is_number() && static_cast<double>(n) < m->as_double())
      return path + ": must be at least " + json::dump(*m) + " characters";
    if (const auto* m = schema.find("maxLength"); m && m->is_number() && static_cast<double>(n) > m->as_double())
      return path + ": must be at most " + json::dump(*m) + " characters";
  }
  if (value.is_array()) {
    const auto n = static_cast<double>(value.size());
    if (const auto* m = schema.find("minItems"); m && m->is_number() && n < m->as_double())
      return path + ": needs at least " + json::dump(*m) + " items";
    if (const auto* m = schema.find("maxItems"); m && m->is_number() && n > m->as_double())
      return path + ": takes at most " + json::dump(*m) + " items";
    if (const auto* items = schema.find("items")) {
      for (std::size_t i = 0; i < value.size(); ++i) {
        auto err = schema_error(value.at(i), *items, path + "[" + std::to_string(i) + "]");
        if (!err.empty()) return err;
      }
    }
  }
  if (value.is_object()) {
    const auto* props = schema.find("properties");
    if (const auto* req = schema.find("required"); req && req->is_array()) {
      for (const auto& r : req->as_array()) {
        if (r.is_string() && !value.find(r.as_string())) return path + "." + r.as_string() + ": is required";
      }
    }
    const auto* extra = schema.find("additionalProperties");
    const bool closed = extra && extra->is_bool() && !extra->as_bool();
    for (const auto& [k, v] : value.as_object()) {
      const json::Value* ps = props && props->is_object() ? props->find(k) : nullptr;
      if (!ps) {
        if (closed) return path + "." + k + ": unknown argument";
        continue;
      }
      auto err = schema_error(v, *ps, path + "." + k);
      if (!err.empty()) return err;
    }
  }
  return {};
}

}  // namespace doli::server
