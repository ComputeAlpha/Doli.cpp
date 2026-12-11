#pragma once
// Tools the model can call in the agent loop (spec 7.5, 7.6).
//
// A tool declares a name, a description and a JSON Schema for its
// arguments; the chat template puts the declarations in the prompt and the
// engine grammar keeps calls well-formed. The loop validates the arguments
// (agent/schema.h) before running a tool. A tool never throws for bad input
// or a failing service: it returns ok=false with a message the model can
// act on.

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "common/json.h"

namespace doli::server {

struct ToolContext {
  std::int64_t chat_id = 0;
  std::optional<std::int64_t> project_id;
  json::Value settings;                  // the full settings (store/settings.h)
  std::string conninfo;                  // the application database
  std::function<bool()> cancelled;       // the turn was cancelled: give up early
  std::size_t max_chars = 16384;         // cap on ToolResult::content
};

struct ToolResult {
  bool ok = true;
  std::string content;      // what the model reads
  json::Value data;         // structured result for the client and the database
  std::string error_code;   // when !ok: bad_arguments, unavailable, rate_limited, failed, ...
};

ToolResult tool_error(const std::string& code, const std::string& message);

class Tool {
 public:
  virtual ~Tool() = default;
  virtual std::string name() const = 0;
  virtual std::string description() const = 0;  // the built-in description
  virtual json::Value parameters() const = 0;   // JSON Schema of the arguments
  virtual ToolResult run(const json::Value& args, const ToolContext& ctx) = 0;
};

using ToolPtr = std::shared_ptr<Tool>;

// The tools of one turn.
class Toolset {
 public:
  void add(ToolPtr t) { tools_.push_back(std::move(t)); }
  bool empty() const noexcept { return tools_.empty(); }
  std::size_t size() const noexcept { return tools_.size(); }
  Tool* find(const std::string& name) const;
  std::vector<std::string> names() const;
  // OpenAI-style declarations for the chat template. `descriptions`
  // (object name -> text, from the active 'tools' prompt version) replaces
  // built-in descriptions.
  json::Value declarations(const json::Value& descriptions = {}) const;

 private:
  std::vector<ToolPtr> tools_;
};

// Cuts text to at most max_chars bytes on a UTF-8 boundary, with a note
// saying how much was left out. Returns true when it cut.
bool clip_text(std::string& text, std::size_t max_chars);

}  // namespace doli::server
