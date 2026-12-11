#include "agent/tools.h"

namespace doli::server {

ToolResult tool_error(const std::string& code, const std::string& message) {
  ToolResult r;
  r.ok = false;
  r.error_code = code;
  r.content = "Error: " + message;
  json::Value d = json::Object{};
  d.set("error", code);
  d.set("message", message);
  r.data = d;
  return r;
}

Tool* Toolset::find(const std::string& name) const {
  for (const auto& t : tools_)
    if (t->name() == name) return t.get();
  return nullptr;
}

std::vector<std::string> Toolset::names() const {
  std::vector<std::string> out;
  for (const auto& t : tools_) out.push_back(t->name());
  return out;
}

json::Value Toolset::declarations(const json::Value& descriptions) const {
  json::Value out = json::Array{};
  for (const auto& t : tools_) {
    std::string desc = t->description();
    if (descriptions.is_object()) {
      if (const auto* d = descriptions.find(t->name()); d && d->is_string() && !d->as_string().empty())
        desc = d->as_string();
    }
    json::Value fn = json::Object{};
    fn.set("name", t->name());
    fn.set("description", desc);
    fn.set("parameters", t->parameters());
    json::Value decl = json::Object{};
    decl.set("type", "function");
    decl.set("function", fn);
    out.push_back(decl);
  }
  return out;
}

bool clip_text(std::string& text, std::size_t max_chars) {
  if (text.size() <= max_chars) return false;
  std::size_t cut = max_chars;
  while (cut > 0 && (static_cast<unsigned char>(text[cut]) & 0xC0) == 0x80) --cut;
  const std::size_t dropped = text.size() - cut;
  text.resize(cut);
  text += "\n[... " + std::to_string(dropped) + " more characters not shown]";
  return true;
}

}  // namespace doli::server
