#include "tokenizer/chat_template.h"

#include <algorithm>
#include <string_view>
#include <vector>

namespace doli::tok {

namespace {

namespace ct = chat_tokens;

// `x.key is defined and x.key` in Jinja terms.
const json::Value* truthy_member(const json::Value& obj, std::string_view key) {
  const json::Value* v = obj.find(key);
  return v && v->truthy() ? v : nullptr;
}

std::string str_or_empty(const json::Value* v) {
  return v && v->is_string() ? v->as_string() : std::string();
}

std::string trim(std::string_view s) {
  const auto is_ws = [](char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
  };
  std::size_t b = 0, e = s.size();
  while (b < e && is_ws(s[b])) ++b;
  while (e > b && is_ws(s[e - 1])) --e;
  return std::string(s.substr(b, e - b));
}

std::string thinking_effort(const json::Value& effort) {
  double num = 0.9;
  if (effort.is_string()) {
    static const std::vector<std::pair<std::string_view, double>> kMap = {
        {"none", 0.0}, {"minimal", 0.1}, {"low", 0.2}, {"medium", 0.7},
        {"high", 0.9}, {"xhigh", 0.99},  {"max", 0.99}};
    const std::string key = trim(effort.as_string());
    const auto it =
        std::find_if(kMap.begin(), kMap.end(), [&](const auto& p) { return p.first == key; });
    if (it == kMap.end()) throw ChatError("Unknown reasoning_effort: " + effort.as_string());
    num = it->second;
  } else if (effort.is_number()) {
    num = effort.as_double();
  } else if (!effort.is_null()) {
    throw ChatError("reasoning_effort must be a string or a number");
  }
  if (num < 0.0 || num > 0.99) throw ChatError("reasoning_effort must be in [0.0, 0.99]");
  std::string out = std::string(ct::kSystem) + ct::kText + "Thinking effort level: ";
  out += num == 0.0 ? "0" : json::format_double(num);
  out += ct::kEndMessage;
  return out;
}

std::string tool_declarations(const json::Value& tools) {
  json::Value specs = json::Array{};
  for (const auto& tool : tools.as_array()) {
    const json::Value* fn_member = tool.find("function");
    const json::Value& fn = fn_member ? *fn_member : tool;
    json::Value spec = json::Object{};
    const json::Value* desc = truthy_member(fn, "description");
    spec.set("description", desc ? *desc : json::Value(""));
    const json::Value* name = fn.find("name");
    spec.set("name", name ? *name : json::Value());
    const json::Value* params = truthy_member(fn, "parameters");
    spec.set("parameters", params ? *params : json::Value(json::Object{}));
    const json::Value* type = truthy_member(tool, "type");
    spec.set("type", type ? *type : json::Value("function"));
    specs.push_back(std::move(spec));
  }
  json::DumpOptions opts;
  opts.sort_keys = true;
  opts.compact = true;
  return std::string(ct::kSystem) + "tool_declare" + ct::kXml + json::dump(specs, opts) +
         ct::kEndMessage;
}

std::string role_token(const std::string& role) {
  if (role == "user") return ct::kUser;
  if (role == "assistant") return ct::kModel;
  if (role == "system") return ct::kSystem;
  if (role == "tool") return ct::kTool;
  throw ChatError("Unknown message role: " + role);
}

std::string render_tool_calls(const json::Value& message, const json::Value& tool_calls) {
  std::string out;
  const json::Value* msg_name = truthy_member(message, "name");
  for (const auto& tc : tool_calls.as_array()) {
    const json::Value& fn = tc.at("function");
    const json::Value* name = fn.find("name");
    if (!name || !name->is_string()) throw ChatError("tool call function name must be a string");
    if (msg_name && (!msg_name->is_string() || msg_name->as_string() != name->as_string())) {
      throw ChatError("assistant name " + str_or_empty(msg_name) +
                      " does not match its tool call " + name->as_string());
    }
    const json::Value* args_member = truthy_member(fn, "arguments");
    const json::Value args = args_member ? *args_member : json::Value(json::Object{});
    if (args.is_string()) {
      throw ChatError(
          "tool call arguments must be a parsed object, not a JSON string; canonicalize upstream");
    }
    if (!args.is_object()) throw ChatError("tool call arguments must be an object");

    json::DumpOptions name_opts;
    name_opts.sort_keys = true;
    json::DumpOptions value_opts;  // separators=(",", ":"), insertion order
    json::DumpOptions key_opts;
    key_opts.compact = false;

    out += ct::kModel;
    out += name->as_string();
    out += ct::kInvokeToolJson;
    out += "{\"name\":" + json::dump(*name, name_opts) + ",\"args\":{";
    std::vector<const std::pair<std::string, json::Value>*> members;
    for (const auto& m : args.as_object()) members.push_back(&m);
    std::stable_sort(members.begin(), members.end(),
                     [](const auto* a, const auto* b) { return a->first < b->first; });
    for (std::size_t i = 0; i < members.size(); ++i) {
      if (i) out += ',';
      out += json::dump(json::Value(members[i]->first), key_opts) + ":" +
             json::dump(members[i]->second, value_opts);
    }
    out += "}}";
    out += ct::kEndMessage;
  }
  return out;
}

std::string render_content(const json::Value& message, const std::string& role,
                           const std::string& rtok) {
  std::string out;
  const json::Value* content = message.find("content");
  const bool assistant = role == "assistant";
  const json::Value* tool_calls = truthy_member(message, "tool_calls");
  const json::Value* reasoning = truthy_member(message, "reasoning_content");

  if (assistant && reasoning) {
    out += rtok + ct::kThinking + str_or_empty(reasoning) + ct::kEndMessage;
  }

  if (content && content->is_string() &&
      (!content->as_string().empty() || !(assistant && (tool_calls || reasoning)))) {
    out += rtok + ct::kText + content->as_string() + ct::kEndMessage;
  } else if (content && content->truthy()) {
    if (!content->is_array())
      throw ChatError("message content must be a string or a list of parts");
    for (const auto& part : content->as_array()) {
      if (part.is_string()) {
        out += rtok + ct::kText + part.as_string() + ct::kEndMessage;
        continue;
      }
      const json::Value* type = part.find("type");
      const std::string t = type && type->is_string() ? type->as_string() : std::string();
      if (!type || t == "text" || t == "input_text") {
        const json::Value* text = part.find("text");
        out += rtok + ct::kText + str_or_empty(text) + ct::kEndMessage;
      } else if (t == "image" || t == "input_image" || t == "image_url") {
        if (role != "user" && role != "tool") {
          throw ChatError("Image content is only supported for user and tool messages");
        }
        out += rtok + ct::kImage + ct::kImagePlaceholder + ct::kEndMessage;
      } else if (t == "audio" || t == "input_audio" || t == "audio_url") {
        throw ChatError("Inkling 2 does not accept audio input");
      } else {
        throw ChatError("Unsupported content part type: " + t);
      }
    }
  }

  if (assistant && tool_calls) out += render_tool_calls(message, *tool_calls);
  if (assistant) out += ct::kEndSampling;
  return out;
}

}  // namespace

std::string render_chat(const json::Value& messages, const ChatOptions& options) {
  if (!messages.is_array()) throw ChatError("messages must be an array");
  std::string out;
  if (options.tools.truthy()) out += tool_declarations(options.tools);

  bool effort_emitted = false;
  const auto& msgs = messages.as_array();
  for (const auto& message : msgs) {
    const json::Value* role_v = message.find("role");
    const std::string role = role_v && role_v->is_string() ? role_v->as_string() : std::string();
    std::string header = role_token(role);
    if (!effort_emitted && role != "system") {
      out += thinking_effort(options.reasoning_effort);
      effort_emitted = true;
    }

    if (role == "tool") {
      if (const json::Value* name = truthy_member(message, "name")) {
        header += str_or_empty(name);
      } else if (const json::Value* id = truthy_member(message, "tool_call_id")) {
        for (const auto& prev : msgs) {
          const json::Value* prev_role = prev.find("role");
          if (!prev_role || !prev_role->is_string() || prev_role->as_string() != "assistant")
            continue;
          const json::Value* calls = truthy_member(prev, "tool_calls");
          if (!calls || !calls->is_array()) continue;
          for (const auto& tc : calls->as_array()) {
            const json::Value* tc_id = tc.find("id");
            const json::Value* fn = tc.find("function");
            const json::Value* fn_name = fn ? fn->find("name") : nullptr;
            if (tc_id && json::dump(*tc_id) == json::dump(*id) && fn_name) {
              header += fn_name->is_string() ? fn_name->as_string() : json::dump(*fn_name);
            }
          }
        }
      }
    } else if (role == "assistant") {
      if (const json::Value* name = truthy_member(message, "name")) header += str_or_empty(name);
    }

    out += render_content(message, role, header);
  }

  if (!effort_emitted) out += thinking_effort(options.reasoning_effort);
  return out;
}

}  // namespace doli::tok
