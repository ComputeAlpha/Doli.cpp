#include "tokenizer/chat_template.h"

#include <algorithm>
#include <string_view>
#include <vector>

#include "tokenizer/tokenizer.h"

namespace doli::tok {

namespace {

namespace ct = chat_tokens;

// The rendering as it is built: template structure (control tokens) apart
// from content (text, which must never become control tokens).
class Out {
 public:
  void special(std::string_view s) { parts.push_back({std::string(s), true}); }
  void text(std::string_view s) {
    if (s.empty()) return;
    if (!parts.empty() && !parts.back().special) parts.back().text += s;
    else parts.push_back({std::string(s), false});
  }
  std::vector<ChatPart> parts;
};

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

void thinking_effort(Out& out, const json::Value& effort) {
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
  out.special(ct::kSystem);
  out.special(ct::kText);
  out.text("Thinking effort level: ");
  out.text(num == 0.0 ? "0" : json::format_double(num));
  out.special(ct::kEndMessage);
}

void tool_declarations(Out& out, const json::Value& tools) {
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
  out.special(ct::kSystem);
  out.text("tool_declare");
  out.special(ct::kXml);
  out.text(json::dump(specs, opts));
  out.special(ct::kEndMessage);
}

const char* role_token(const std::string& role) {
  if (role == "user") return ct::kUser;
  if (role == "assistant") return ct::kModel;
  if (role == "system") return ct::kSystem;
  if (role == "tool") return ct::kTool;
  throw ChatError("Unknown message role: " + role);
}

void render_tool_calls(Out& out, const json::Value& message, const json::Value& tool_calls) {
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

    out.special(ct::kModel);
    out.text(name->as_string());
    out.special(ct::kInvokeToolJson);
    out.text("{\"name\":" + json::dump(*name, name_opts) + ",\"args\":{");
    std::vector<const std::pair<std::string, json::Value>*> members;
    for (const auto& m : args.as_object()) members.push_back(&m);
    std::stable_sort(members.begin(), members.end(),
                     [](const auto* a, const auto* b) { return a->first < b->first; });
    for (std::size_t i = 0; i < members.size(); ++i) {
      if (i) out.text(",");
      out.text(json::dump(json::Value(members[i]->first), key_opts) + ":" +
               json::dump(members[i]->second, value_opts));
    }
    out.text("}}");
    out.special(ct::kEndMessage);
  }
}

// The message header: the role token and, for tool and named assistant
// messages, a name (text).
struct Header {
  const char* role;
  std::string name;
};

void render_content(Out& out, const json::Value& message, const std::string& role, const Header& h) {
  auto part = [&](const char* kind, std::string_view body) {
    out.special(h.role);
    out.text(h.name);
    out.special(kind);
    out.text(body);
    out.special(ct::kEndMessage);
  };
  const json::Value* content = message.find("content");
  const bool assistant = role == "assistant";
  const json::Value* tool_calls = truthy_member(message, "tool_calls");
  const json::Value* reasoning = truthy_member(message, "reasoning_content");

  if (assistant && reasoning) {
    part(ct::kThinking, str_or_empty(reasoning));
  }

  if (content && content->is_string() &&
      (!content->as_string().empty() || !(assistant && (tool_calls || reasoning)))) {
    part(ct::kText, content->as_string());
  } else if (content && content->truthy()) {
    if (!content->is_array())
      throw ChatError("message content must be a string or a list of parts");
    for (const auto& p : content->as_array()) {
      if (p.is_string()) {
        part(ct::kText, p.as_string());
        continue;
      }
      const json::Value* type = p.find("type");
      const std::string t = type && type->is_string() ? type->as_string() : std::string();
      if (!type || t == "text" || t == "input_text") {
        const json::Value* text = p.find("text");
        part(ct::kText, str_or_empty(text));
      } else if (t == "image" || t == "input_image" || t == "image_url") {
        if (role != "user" && role != "tool") {
          throw ChatError("Image content is only supported for user and tool messages");
        }
        out.special(h.role);
        out.text(h.name);
        out.special(ct::kImage);
        out.special(ct::kImagePlaceholder);
        out.special(ct::kEndMessage);
      } else if (t == "audio" || t == "input_audio" || t == "audio_url") {
        throw ChatError("Inkling 2 does not accept audio input");
      } else {
        throw ChatError("Unsupported content part type: " + t);
      }
    }
  }

  if (assistant && tool_calls) render_tool_calls(out, message, *tool_calls);
  if (assistant) out.special(ct::kEndSampling);
}

}  // namespace

std::vector<ChatPart> render_chat_parts(const json::Value& messages, const ChatOptions& options) {
  if (!messages.is_array()) throw ChatError("messages must be an array");
  Out out;
  if (options.tools.truthy()) tool_declarations(out, options.tools);

  bool effort_emitted = false;
  const auto& msgs = messages.as_array();
  for (const auto& message : msgs) {
    const json::Value* role_v = message.find("role");
    const std::string role = role_v && role_v->is_string() ? role_v->as_string() : std::string();
    Header header{role_token(role), {}};
    if (!effort_emitted && role != "system") {
      thinking_effort(out, options.reasoning_effort);
      effort_emitted = true;
    }

    if (role == "tool") {
      if (const json::Value* name = truthy_member(message, "name")) {
        header.name += str_or_empty(name);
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
              header.name += fn_name->is_string() ? fn_name->as_string() : json::dump(*fn_name);
            }
          }
        }
      }
    } else if (role == "assistant") {
      if (const json::Value* name = truthy_member(message, "name")) header.name += str_or_empty(name);
    }

    render_content(out, message, role, header);
  }

  if (!effort_emitted) thinking_effort(out, options.reasoning_effort);
  return std::move(out.parts);
}

std::string render_chat(const json::Value& messages, const ChatOptions& options) {
  std::string out;
  for (const auto& p : render_chat_parts(messages, options)) out += p.text;
  return out;
}

std::vector<Token> encode_chat(const Tokenizer& tok, const json::Value& messages, const ChatOptions& options) {
  std::vector<Token> out;
  for (const auto& p : render_chat_parts(messages, options)) {
    if (p.special) {
      if (const auto id = tok.find(p.text); id && tok.is_control(*id)) {
        out.push_back(*id);
        continue;
      }
    }
    // Content: control-token text in it stays text. (A structure token the
    // vocabulary lacks is encoded the way the template text would be.)
    const auto t = tok.encode(p.text, p.special);
    out.insert(out.end(), t.begin(), t.end());
  }
  return out;
}

}  // namespace doli::tok
