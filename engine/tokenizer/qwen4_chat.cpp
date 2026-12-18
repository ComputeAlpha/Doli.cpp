#include "tokenizer/qwen4_chat.h"

#include <algorithm>
#include <optional>
#include <string_view>

#include "tokenizer/tokenizer.h"

namespace doli::tok {

namespace {

namespace qt = qwen4_tokens;

class Out {
 public:
  void special(std::string_view s) { parts.push_back({std::string(s), true}); }
  void text(std::string_view s) {
    if (s.empty()) return;
    if (!parts.empty() && !parts.back().special) parts.back().text += s;
    else parts.push_back({std::string(s), false});
  }
  void append(const Out& o) {
    for (const auto& p : o.parts) p.special ? special(p.text) : text(p.text);
  }
  bool empty() const {
    return std::all_of(parts.begin(), parts.end(), [](const ChatPart& p) { return p.text.empty(); });
  }
  std::vector<ChatPart> parts;
};

// Jinja's tojson as llama.cpp renders it: Python separators, keys in order.
std::string tojson(const json::Value& v) {
  json::DumpOptions o;
  o.compact = false;
  return json::dump(v, o);
}

// Jinja's trim: strips leading and trailing whitespace.
std::string_view trim_view(std::string_view s) {
  const auto is_ws = [](char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
  };
  std::size_t b = 0, e = s.size();
  while (b < e && is_ws(s[b])) ++b;
  while (e > b && is_ws(s[e - 1])) --e;
  return s.substr(b, e - b);
}

// Trims an Out (its text parts at the two ends; special parts are never blank).
Out trim(Out o) {
  // Left.
  if (!o.parts.empty() && !o.parts.front().special) {
    auto& t = o.parts.front().text;
    std::size_t b = 0;
    while (b < t.size() && trim_view(std::string_view(t).substr(b, 1)).empty()) ++b;
    t.erase(0, b);
  }
  // Right.
  if (!o.parts.empty() && !o.parts.back().special) {
    auto& t = o.parts.back().text;
    std::size_t e = t.size();
    while (e > 0 && trim_view(std::string_view(t).substr(e - 1, 1)).empty()) --e;
    t.erase(e);
  }
  std::erase_if(o.parts, [](const ChatPart& p) { return !p.special && p.text.empty(); });
  return o;
}

const json::Value* member(const json::Value& obj, std::string_view key) {
  return obj.is_object() ? obj.find(key) : nullptr;
}

std::string type_of(const json::Value& item) {
  const auto* t = member(item, "type");
  return t && t->is_string() ? t->as_string() : std::string();
}

// `x | string` for an id.
std::string as_jinja_string(const json::Value& v) {
  if (v.is_string()) return v.as_string();
  if (v.is_null()) return "None";
  if (v.is_bool()) return v.as_bool() ? "True" : "False";
  return json::dump(v);
}

// macro render_content
Out render_content(const json::Value* content) {
  Out out;
  if (!content || content->is_null()) return out;
  if (content->is_string()) {
    out.text(content->as_string());
  } else if (content->is_array()) {
    for (const auto& item : content->as_array()) {
      if (item.is_string()) {
        out.text(item.as_string());
        continue;
      }
      if (!item.is_object()) throw ChatError("content part is not a string or an object");
      const std::string type = type_of(item);
      if (type == "text") {
        const auto* t = item.find("text");
        if (t && t->truthy()) out.text(t->is_string() ? t->as_string() : tojson(*t));
      } else if (type == "image" || type == "image_url") {
        out.special(qt::kVisionStart);
        out.special(qt::kImagePad);
        out.special(qt::kVisionEnd);
      } else if (type == "video" || type == "video_url") {
        out.special(qt::kVisionStart);
        out.special(qt::kVideoPad);
        out.special(qt::kVisionEnd);
      } else if (type == "audio" || type == "audio_url") {
        out.special(qt::kAudioStart);
        out.special(qt::kAudioPad);
        out.special(qt::kAudioEnd);
      } else {
        const auto* t = member(item, "type");
        throw ChatError("Unexpected content part type " + (t ? as_jinja_string(*t) : "None") +
                        ". Supported types are text, image, image_url, video, video_url, audio "
                        "and audio_url.");
      }
    }
  } else {
    out.text(tojson(*content));
  }
  return out;
}

// macro render_reasoning
std::string render_reasoning(const json::Value& r) {
  if (r.is_null()) return {};
  if (r.is_string()) return r.as_string();
  if (r.is_array()) {
    std::string s;
    for (const auto& item : r.as_array()) {
      if (item.is_string()) {
        s += item.as_string();
        continue;
      }
      if (!item.is_object()) throw ChatError("reasoning part is not a string or an object");
      const auto* t = item.find("type");
      if (!t || t->is_null() || (t->is_string() && t->as_string() == "text")) {
        const auto* tx = item.find("text");
        if (tx && tx->truthy()) s += tx->is_string() ? tx->as_string() : tojson(*tx);
      } else {
        s += tojson(item);
      }
    }
    return s;
  }
  return tojson(r);
}

// macro render_tools
void render_tools(Out& out, const json::Value& tools) {
  out.text(
      "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
      "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
  if (!tools.is_array()) throw ChatError("tools must be an array");
  for (const auto& tool : tools.as_array()) {
    if (!tool.is_object()) throw ChatError("Unexpected tool spec " + tojson(tool) +
                                           ". Expected a function schema dict.");
    const auto* fn = tool.find("function");
    if (type_of(tool) == "function" && fn) {
      out.text(tojson(tool));
    } else if (fn) {
      out.text(tojson(json::Value(json::Object{{"type", "function"}, {"function", *fn}})));
    } else {
      out.text(tojson(json::Value(json::Object{{"type", "function"}, {"function", tool}})));
    }
    out.text("\n");
  }
  out.text(
      "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
      "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
      "{parameter-value}\n</parameter>\n</function>\n</tool_call>");
}

// macro render_tool_calls
void render_tool_calls(Out& out, const json::Value& calls) {
  if (!calls.is_array()) throw ChatError("tool_calls must be an array");
  for (const auto& call : calls.as_array()) {
    if (!call.is_object()) throw ChatError("tool call is not an object");
    const json::Value* fn = call.find("function");
    std::string name;
    const json::Value* args = nullptr;
    const json::Value& src = fn && fn->is_object() ? *fn : call;
    if (const auto* n = src.find("name"); n && !n->is_null()) name = as_jinja_string(*n);
    args = src.find("arguments");
    out.special(qt::kToolCall);
    out.text("\n<function=" + name + ">\n");
    if (args && args->is_object()) {
      for (const auto& [k, v] : args->as_object()) {
        out.text("<parameter=" + k + ">\n");
        out.text(v.is_string() ? v.as_string() : tojson(v));
        out.text("\n</parameter>\n");
      }
    } else if (args && !args->is_null() &&
               (!args->is_string() || !trim_view(args->as_string()).empty())) {
      throw ChatError("Unexpected argument types. Expected dict.");
    }
    out.text("</function>\n");
    out.special(qt::kToolCallEnd);
  }
}

// The template's reordering of text-only tool-result runs by tool_call_id.
std::vector<const json::Value*> order_messages(const json::Value& messages) {
  struct Pending {
    std::optional<std::size_t> position;
    const json::Value* message;
  };
  std::vector<const json::Value*> out;
  std::vector<std::string> call_ids;
  std::vector<Pending> pending;
  bool unresolved = false;

  const auto& arr = messages.as_array();
  for (std::size_t i = 0; i <= arr.size(); ++i) {
    const json::Value* m = i < arr.size() ? &arr[i] : nullptr;
    const json::Value* role = m ? member(*m, "role") : nullptr;
    const bool is_tool = role && role->is_string() && role->as_string() == "tool";
    if (!m || !is_tool) {
      if (!unresolved) {
        std::stable_sort(pending.begin(), pending.end(),
                         [](const Pending& a, const Pending& b) { return *a.position < *b.position; });
      }
      for (const auto& p : pending) out.push_back(p.message);
      pending.clear();
      unresolved = false;
      if (m) {
        if (role && role->is_string() && role->as_string() == "assistant") {
          call_ids.clear();
          const auto* calls = m->find("tool_calls");
          if (calls && calls->is_array()) {
            for (const auto& c : calls->as_array()) {
              if (!c.is_object()) continue;
              const auto* id = c.find("id");
              if (id && !id->is_null()) call_ids.push_back(as_jinja_string(*id));
            }
          }
        }
        out.push_back(m);
      }
    } else {
      const auto* content = m->find("content");
      if (content && content->is_array()) {
        for (const auto& part : content->as_array()) {
          if (!part.is_string() && type_of(part) != "text") unresolved = true;
        }
      } else if (content && !content->is_null() && !content->is_string()) {
        unresolved = true;
      }
      const auto* cid = m->find("tool_call_id");
      std::optional<std::size_t> position;
      if (cid && !cid->is_null()) {
        const std::string key = as_jinja_string(*cid);
        for (std::size_t k = 0; k < call_ids.size(); ++k) {
          if (call_ids[k] == key) {
            position = k;
            break;
          }
        }
      }
      if (!position) unresolved = true;
      pending.push_back({position, m});
    }
  }
  return out;
}

const json::Value& bool_or_null(const json::Value& v, const char* what) {
  if (!v.is_null() && !v.is_bool()) {
    throw ChatError(std::string("Unexpected ") + what + " " + tojson(v) +
                    ". Expected true, false or none.");
  }
  return v;
}

}  // namespace

std::string qwen4_effort(const Qwen4ChatOptions& o) {
  const json::Value& thinking = bool_or_null(o.enable_thinking, "enable_thinking");
  std::optional<std::string> effort;
  if (!o.reasoning_effort.is_null()) {
    const json::Value& e = o.reasoning_effort;
    const std::string s = e.is_string() ? e.as_string() : std::string();
    if (!e.is_string() || (s != "xhigh" && s != "high" && s != "low" && s != "off")) {
      throw ChatError("Unexpected reasoning effort " + as_jinja_string(e) +
                      ". Supported efforts are xhigh, high, low and off.");
    }
    effort = s;
  }
  if (thinking.is_null()) return effort.value_or("high");
  if (thinking.as_bool()) {
    if (effort == "off") {
      throw ChatError("Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.");
    }
    return effort.value_or("high");
  }
  if (effort && *effort != "off") {
    throw ChatError("Conflicting thinking settings: enable_thinking=false with reasoning_effort=" +
                    *effort + ".");
  }
  return "off";
}

std::vector<ChatPart> render_qwen4_chat_parts(const json::Value& messages,
                                              const Qwen4ChatOptions& options) {
  if (!messages.is_array()) throw ChatError("messages must be an array");
  const std::string effort = qwen4_effort(options);
  const json::Value& pt = bool_or_null(options.preserve_thinking, "preserve_thinking");
  const bool preserve = pt.is_null() || pt.as_bool();

  Out out;
  out.special(qt::kImStart);
  out.text("system\nReasoning effort is set to " + effort + ".");
  if (options.tools.truthy()) {
    out.text("\n\n");
    render_tools(out, options.tools);
  }
  out.special(qt::kImEnd);
  out.text("\n");

  const auto ordered = order_messages(messages);

  // With preserve_thinking=false, reasoning survives only on and after the
  // last user turn.
  std::ptrdiff_t last_user = -1;
  if (!preserve) {
    for (std::size_t i = 0; i < ordered.size(); ++i) {
      const auto* r = member(*ordered[i], "role");
      if (r && r->is_string() && r->as_string() == "user") last_user = static_cast<std::ptrdiff_t>(i);
    }
  }

  for (std::size_t i = 0; i < ordered.size(); ++i) {
    const json::Value& m = *ordered[i];
    if (!m.is_object()) throw ChatError("message is not an object");
    const auto* role_v = m.find("role");
    std::string role = role_v && role_v->is_string() ? role_v->as_string() : std::string();
    if (role == "developer") role = "system";
    if (role == "system" || role == "user") {
      out.special(qt::kImStart);
      out.text(role + "\n");
      out.append(render_content(m.find("content")));
      out.special(qt::kImEnd);
      out.text("\n");
    } else if (role == "assistant") {
      std::string reasoning;
      if (!preserve && static_cast<std::ptrdiff_t>(i) < last_user) {
        reasoning.clear();
      } else if (const auto* rc = m.find("reasoning_content")) {
        reasoning = std::string(trim_view(render_reasoning(*rc)));
      } else if (const auto* r = m.find("reasoning")) {
        reasoning = std::string(trim_view(render_reasoning(*r)));
      }
      const Out content = trim(render_content(m.find("content")));
      out.special(qt::kImStart);
      out.text("assistant\n");
      out.special(qt::kThink);
      if (effort == "off" && reasoning.empty()) {
        out.special(qt::kThinkEnd);
      } else {
        out.text(reasoning);
        out.special(qt::kThinkEnd);
      }
      out.append(content);
      if (const auto* calls = m.find("tool_calls"); calls && calls->truthy()) {
        render_tool_calls(out, *calls);
      }
      out.special(qt::kImEnd);
      out.text("\n");
    } else if (role == "tool") {
      out.special(qt::kImStart);
      out.text("tool\n");
      out.append(render_content(m.find("content")));
      out.text("\n");
      out.special(qt::kImEnd);
      out.text("\n");
    } else {
      throw ChatError("Unexpected message role " + (role_v ? as_jinja_string(*role_v) : "None") +
                      ". Supported roles are system, developer, user, assistant and tool.");
    }
  }

  if (options.add_generation_prompt) {
    out.special(qt::kImStart);
    out.text("assistant\n");
    out.special(qt::kThink);
    if (effort == "off") out.special(qt::kThinkEnd);
  }
  return out.parts;
}

std::string render_qwen4_chat(const json::Value& messages, const Qwen4ChatOptions& options) {
  std::string s;
  for (const auto& p : render_qwen4_chat_parts(messages, options)) s += p.text;
  return s;
}

std::vector<std::int32_t> encode_qwen4_chat(const Tokenizer& tok, const json::Value& messages,
                                            const Qwen4ChatOptions& options) {
  std::vector<std::int32_t> out;
  for (const auto& p : render_qwen4_chat_parts(messages, options)) {
    if (p.special) {
      if (const auto id = tok.find(p.text)) {
        out.push_back(*id);
        continue;
      }
    }
    const auto t = tok.encode(p.text, false);
    out.insert(out.end(), t.begin(), t.end());
  }
  return out;
}

}  // namespace doli::tok
