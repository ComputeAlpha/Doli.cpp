#include "chat/openai.h"

#include <algorithm>
#include <cmath>
#include <map>

#include "chat/images.h"

namespace doli::server::openai {

namespace {

json::Value obj(std::initializer_list<std::pair<const char*, json::Value>> kv) {
  json::Value v = json::Object{};
  for (const auto& [k, x] : kv) v.set(k, x);
  return v;
}

[[noreturn]] void bad(const std::string& param, const std::string& what) {
  throw ApiError(400, param + ": " + what, param);
}

// A message's content as text: a string, or the text parts of an array.
std::string text_of(const json::Value* c, const std::string& param) {
  if (!c || c->is_null()) return {};
  if (c->is_string()) return c->as_string();
  if (!c->is_array()) bad(param, "a string or an array of content parts");
  std::string out;
  for (std::size_t i = 0; i < c->size(); ++i) {
    const auto& p = c->at(i);
    const auto* type = p.find("type");
    if (!type || !type->is_string()) bad(param + "[" + std::to_string(i) + "].type", "required");
    if (type->as_string() != "text") bad(param + "[" + std::to_string(i) + "].type", "only text parts are allowed here");
    const auto* t = p.find("text");
    if (!t || !t->is_string()) bad(param + "[" + std::to_string(i) + "].text", "a string");
    if (!out.empty()) out += "\n";
    out += t->as_string();
  }
  return out;
}

struct UserPart {
  bool image = false;
  std::string text;   // text part
  std::string bytes;  // image part
};

double number(const json::Value& v, const std::string& param, double lo, double hi) {
  if (!v.is_number()) bad(param, "a number");
  const double x = v.as_double();
  if (!std::isfinite(x) || x < lo || x > hi)
    bad(param, "must be in [" + json::format_double(lo) + ", " + json::format_double(hi) + "]");
  return x;
}

}  // namespace

json::Value ApiError::body() const {
  return obj({{"error", obj({{"message", what()},
                             {"type", type_},
                             {"param", param_.empty() ? json::Value() : json::Value(param_)},
                             {"code", json::Value()}})}});
}

std::string decode_data_url(const std::string& url, const std::string& param) {
  if (url.rfind("data:", 0) != 0) {
    throw ApiError(400, param + ": only data: URLs are accepted (the server does not fetch images)", param);
  }
  const auto comma = url.find(',');
  if (comma == std::string::npos || url.substr(0, comma).find(";base64") == std::string::npos)
    bad(param, "a base64 data: URL");
  try {
    return base64_decode(std::string_view(url).substr(comma + 1));
  } catch (const std::exception&) {
    bad(param, "malformed base64");
  }
}

ChatRequest parse_chat_request(const json::Value& body) {
  if (!body.is_object()) throw ApiError(400, "the request body must be a JSON object");
  ChatRequest r;
  // Fields that are accepted and ignored, or checked for one value.
  static const char* kKnown[] = {"model", "messages", "tools", "tool_choice", "parallel_tool_calls", "max_tokens",
                                 "max_completion_tokens", "temperature", "top_p", "presence_penalty",
                                 "frequency_penalty", "seed", "stop", "stream", "stream_options", "reasoning_effort",
                                 "n", "user", "metadata", "store", "response_format", "logprobs", "top_logprobs",
                                 "logit_bias", "service_level", "service_tier", "prediction", "modalities"};
  for (const auto& [k, v] : body.as_object()) {
    (void)v;
    if (std::find(std::begin(kKnown), std::end(kKnown), k) == std::end(kKnown)) bad(k, "unknown field");
  }

  if (const auto* m = body.find("model"); m && m->is_string()) r.model = m->as_string();

  // --- messages -------------------------------------------------------------------
  const auto* msgs = body.find("messages");
  if (!msgs || !msgs->is_array() || msgs->size() == 0) bad("messages", "a non-empty array");
  // Tool call ids to names, for tool results (which carry only the id).
  std::map<std::string, std::string> call_names;
  // Image parts in order: (message index in out, part index), counted to drop the oldest.
  std::vector<std::vector<UserPart>> user_parts;
  json::Value out = json::Array{};
  std::vector<std::ptrdiff_t> user_slot;  // out index -> user_parts index, -1 otherwise
  for (std::size_t i = 0; i < msgs->size(); ++i) {
    const std::string p = "messages[" + std::to_string(i) + "]";
    const auto& m = msgs->at(i);
    if (!m.is_object()) bad(p, "an object");
    const auto* role_v = m.find("role");
    if (!role_v || !role_v->is_string()) bad(p + ".role", "required");
    std::string role = role_v->as_string();
    if (role == "developer") role = "system";
    json::Value e = json::Object{};
    if (role == "system") {
      e.set("role", "system");
      e.set("content", text_of(m.find("content"), p + ".content"));
      user_slot.push_back(-1);
    } else if (role == "user") {
      e.set("role", "user");
      std::vector<UserPart> parts;
      const auto* c = m.find("content");
      if (c && c->is_array()) {
        for (std::size_t j = 0; j < c->size(); ++j) {
          const std::string pp = p + ".content[" + std::to_string(j) + "]";
          const auto& part = c->at(j);
          const auto* type = part.find("type");
          if (!type || !type->is_string()) bad(pp + ".type", "required");
          if (type->as_string() == "text") {
            const auto* t = part.find("text");
            if (!t || !t->is_string()) bad(pp + ".text", "a string");
            parts.push_back({false, t->as_string(), {}});
          } else if (type->as_string() == "image_url") {
            const auto* iu = part.find("image_url");
            const json::Value* url = iu && iu->is_object() ? iu->find("url") : iu;
            if (!url || !url->is_string()) bad(pp + ".image_url.url", "a string");
            parts.push_back({true, {}, decode_data_url(url->as_string(), pp + ".image_url.url")});
          } else {
            bad(pp + ".type", "text or image_url");
          }
        }
      } else {
        parts.push_back({false, text_of(c, p + ".content"), {}});
      }
      user_slot.push_back(static_cast<std::ptrdiff_t>(user_parts.size()));
      user_parts.push_back(std::move(parts));
    } else if (role == "assistant") {
      e.set("role", "assistant");
      e.set("content", text_of(m.find("content"), p + ".content"));
      for (const char* k : {"reasoning_content", "reasoning"}) {
        if (const auto* rc = m.find(k); rc && rc->is_string() && !rc->as_string().empty()) {
          e.set("reasoning_content", *rc);
          break;
        }
      }
      if (const auto* tc = m.find("tool_calls"); tc && !tc->is_null()) {
        if (!tc->is_array()) bad(p + ".tool_calls", "an array");
        json::Value calls = json::Array{};
        for (std::size_t j = 0; j < tc->size(); ++j) {
          const std::string pp = p + ".tool_calls[" + std::to_string(j) + "]";
          const auto& call = tc->at(j);
          const auto* fn = call.find("function");
          if (!fn || !fn->is_object()) bad(pp + ".function", "required");
          const auto* name = fn->find("name");
          if (!name || !name->is_string() || name->as_string().empty()) bad(pp + ".function.name", "required");
          json::Value args = json::Object{};
          if (const auto* a = fn->find("arguments"); a && !a->is_null()) {
            if (a->is_object()) {
              args = *a;
            } else if (a->is_string()) {
              if (!a->as_string().empty()) {
                try {
                  args = json::parse(a->as_string());
                } catch (const std::exception&) {
                  bad(pp + ".function.arguments", "not valid JSON");
                }
                if (!args.is_object()) bad(pp + ".function.arguments", "a JSON object");
              }
            } else {
              bad(pp + ".function.arguments", "a JSON string");
            }
          }
          json::Value c = obj({{"function", obj({{"name", *name}, {"arguments", args}})}});
          if (const auto* id = call.find("id"); id && id->is_string()) {
            c.set("id", *id);
            call_names[id->as_string()] = name->as_string();
          }
          calls.push_back(c);
        }
        if (calls.size() > 0) e.set("tool_calls", calls);
      }
      user_slot.push_back(-1);
    } else if (role == "tool") {
      e.set("role", "tool");
      std::string name;
      if (const auto* id = m.find("tool_call_id"); id && id->is_string()) {
        e.set("tool_call_id", *id);
        if (auto it = call_names.find(id->as_string()); it != call_names.end()) name = it->second;
      }
      if (const auto* n = m.find("name"); name.empty() && n && n->is_string()) name = n->as_string();
      e.set("name", name);
      e.set("content", text_of(m.find("content"), p + ".content"));
      user_slot.push_back(-1);
    } else {
      bad(p + ".role", "system, developer, user, assistant or tool");
    }
    out.push_back(e);
  }

  // Images: the newest kMaxImages are kept; older ones become a note.
  std::size_t total = 0;
  for (const auto& parts : user_parts)
    for (const auto& x : parts) total += x.image;
  std::size_t skip = total > kMaxImages ? total - kMaxImages : 0;
  r.images_omitted = static_cast<int>(skip);
  json::Value final_msgs = json::Array{};
  for (std::size_t i = 0; i < out.size(); ++i) {
    if (user_slot[i] < 0) {
      final_msgs.push_back(out.at(i));
      continue;
    }
    const auto& parts = user_parts[static_cast<std::size_t>(user_slot[i])];
    json::Value e = json::Object{};
    e.set("role", "user");
    bool any_image = false;
    for (const auto& x : parts) any_image |= x.image;
    if (!any_image) {
      std::string t;
      for (const auto& x : parts) t += (t.empty() ? "" : "\n") + x.text;
      e.set("content", t);
    } else {
      json::Value cp = json::Array{};
      for (const auto& x : parts) {
        if (!x.image) {
          cp.push_back(obj({{"type", "text"}, {"text", x.text}}));
        } else if (skip > 0) {
          --skip;
          cp.push_back(obj({{"type", "text"}, {"text", "[an earlier image, omitted]"}}));
        } else {
          cp.push_back(obj({{"type", "image"}}));
          r.images.push_back(x.bytes);
        }
      }
      e.set("content", cp);
    }
    final_msgs.push_back(e);
  }
  r.messages = std::move(final_msgs);

  // --- tools --------------------------------------------------------------------------
  if (const auto* t = body.find("tools"); t && !t->is_null()) {
    if (!t->is_array()) bad("tools", "an array");
    for (std::size_t i = 0; i < t->size(); ++i) {
      const std::string p = "tools[" + std::to_string(i) + "]";
      const auto& d = t->at(i);
      const auto* type = d.find("type");
      if (!type || !type->is_string() || type->as_string() != "function") bad(p + ".type", "must be function");
      const auto* fn = d.find("function");
      const auto* name = fn ? fn->find("name") : nullptr;
      if (!name || !name->is_string() || name->as_string().empty()) bad(p + ".function.name", "required");
    }
    if (t->size() > 0) r.tools = *t;
  }
  if (const auto* tc = body.find("tool_choice"); tc && !tc->is_null()) {
    if (tc->is_string()) {
      const auto& s = tc->as_string();
      if (s != "auto" && s != "none" && s != "required") bad("tool_choice", "auto, none, required or a function");
      r.tool_choice = s;
    } else if (tc->is_object()) {
      const auto* fn = tc->find("function");
      const auto* name = fn ? fn->find("name") : nullptr;
      if (!name || !name->is_string()) bad("tool_choice.function.name", "required");
      r.tool_choice = "function:" + name->as_string();
    } else {
      bad("tool_choice", "a string or an object");
    }
  }
  if (r.tool_choice == "none") r.tools = json::Value();

  // --- sampling and limits ----------------------------------------------------------------
  if (const auto* v = body.find("temperature"); v && !v->is_null())
    r.sampling.set("temperature", number(*v, "temperature", 0, 2));
  if (const auto* v = body.find("top_p"); v && !v->is_null()) r.sampling.set("top_p", number(*v, "top_p", 0.01, 1));
  if (const auto* v = body.find("presence_penalty"); v && !v->is_null())
    r.sampling.set("presence_penalty", number(*v, "presence_penalty", -2, 2));
  if (const auto* v = body.find("frequency_penalty"); v && !v->is_null())
    r.sampling.set("frequency_penalty", number(*v, "frequency_penalty", -2, 2));
  if (const auto* v = body.find("seed"); v && !v->is_null()) {
    if (!v->is_int()) bad("seed", "an integer");
    r.sampling.set("seed", static_cast<std::int64_t>(v->as_int() & 0x7FFFFFFF));
  }
  for (const char* k : {"max_completion_tokens", "max_tokens"}) {
    if (const auto* v = body.find(k); v && !v->is_null()) {
      if (!v->is_int() || v->as_int() < 1) bad(k, "a positive integer");
      if (!r.max_tokens) r.max_tokens = v->as_int();
    }
  }
  if (const auto* v = body.find("stop"); v && !v->is_null()) {
    if (v->is_string()) {
      r.stop.push_back(v->as_string());
    } else if (v->is_array()) {
      for (std::size_t i = 0; i < v->size(); ++i) {
        if (!v->at(i).is_string()) bad("stop", "a string or an array of strings");
        r.stop.push_back(v->at(i).as_string());
      }
    } else {
      bad("stop", "a string or an array of strings");
    }
    if (r.stop.size() > kMaxStops) bad("stop", "at most 4 sequences");
    for (const auto& x : r.stop)
      if (x.empty()) bad("stop", "sequences must not be empty");
  }
  if (const auto* v = body.find("n"); v && !v->is_null() && (!v->is_int() || v->as_int() != 1)) bad("n", "only 1");
  if (const auto* v = body.find("logprobs"); v && v->is_bool() && v->as_bool()) bad("logprobs", "not supported");
  if (const auto* v = body.find("reasoning_effort"); v && !v->is_null()) {
    if (!v->is_string()) bad("reasoning_effort", "a string");
    r.effort = *v;
  }
  if (const auto* v = body.find("stream"); v && !v->is_null()) {
    if (!v->is_bool()) bad("stream", "true or false");
    r.stream = v->as_bool();
  }
  if (const auto* so = body.find("stream_options"); so && so->is_object()) {
    if (const auto* iu = so->find("include_usage"); iu && iu->is_bool()) r.include_usage = iu->as_bool();
  }
  return r;
}

json::Value usage_json(const json::Value& done) {
  const std::int64_t prompt = done.find("prompt_tokens") ? done.at("prompt_tokens").as_int() : 0;
  const std::int64_t out = done.find("output") ? static_cast<std::int64_t>(done.at("output").size()) : 0;
  const std::int64_t cached = done.find("reused_tokens") ? done.at("reused_tokens").as_int() : 0;
  std::int64_t reasoning = 0;
  if (const auto* ch = done.find("token_channels"); ch && ch->is_string())
    reasoning = std::count(ch->as_string().begin(), ch->as_string().end(), 'r');
  return obj({{"prompt_tokens", prompt},
              {"completion_tokens", out},
              {"total_tokens", prompt + out},
              {"prompt_tokens_details", obj({{"cached_tokens", cached}})},
              {"completion_tokens_details", obj({{"reasoning_tokens", reasoning}})}});
}

// --- CompletionBuilder ------------------------------------------------------------------

CompletionBuilder::CompletionBuilder(std::string id, std::int64_t created, std::string model,
                                     std::vector<std::string> stop)
    : id_(std::move(id)), model_(std::move(model)), created_(created), stop_(std::move(stop)) {
  for (const auto& s : stop_) hold_ = std::max(hold_, s.size() - 1);
}

json::Value CompletionBuilder::chunk(json::Value delta, const json::Value& finish) {
  if (!role_sent_) {
    json::Value d = obj({{"role", "assistant"}});
    for (const auto& [k, v] : delta.as_object()) d.set(k, v);
    delta = d;
    role_sent_ = true;
  }
  json::Value choice = obj({{"index", 0}, {"delta", delta}, {"logprobs", json::Value()}, {"finish_reason", finish}});
  return obj({{"id", id_},
              {"object", "chat.completion.chunk"},
              {"created", created_},
              {"model", model_},
              {"choices", json::Array{choice}}});
}

std::vector<json::Value> CompletionBuilder::reasoning(const std::string& text) {
  if (stopped_ || text.empty()) return {};
  reasoning_ += text;
  return {chunk(obj({{"reasoning_content", text}}))};
}

std::vector<json::Value> CompletionBuilder::emit_text(std::string text) {
  if (text.empty()) return {};
  content_ += text;
  return {chunk(obj({{"content", text}}))};
}

std::vector<json::Value> CompletionBuilder::text(const std::string& text) {
  if (stopped_ || text.empty()) return {};
  // The engine trims each text segment; a segment after a tool call is
  // separated from the text before it by a blank line.
  if (after_call_ && !(content_.empty() && pending_.empty())) pending_ += "\n\n";
  after_call_ = false;
  pending_ += text;
  if (stop_.empty()) return emit_text(std::exchange(pending_, {}));
  // The earliest match of any stop sequence ends the answer there.
  std::size_t cut = std::string::npos;
  for (const auto& s : stop_) cut = std::min(cut, pending_.find(s));
  if (cut != std::string::npos) {
    stopped_ = true;
    return emit_text(pending_.substr(0, cut));
  }
  // Hold back what could be the start of a stop sequence.
  if (pending_.size() <= hold_) return {};
  std::size_t send = pending_.size() - hold_;
  // Do not split a UTF-8 character.
  while (send > 0 && (static_cast<unsigned char>(pending_[send]) & 0xC0) == 0x80) --send;
  std::string out = pending_.substr(0, send);
  pending_.erase(0, send);
  return emit_text(std::move(out));
}

std::vector<json::Value> CompletionBuilder::tool_call(const ToolCall& c) {
  if (stopped_) return {};
  if (!c.valid) {
    // A call that did not parse reaches the client as text, so it is not lost.
    return text(c.raw);
  }
  const auto index = static_cast<std::int64_t>(calls_.size());
  json::Value fn = obj({{"name", c.name}, {"arguments", json::dump(c.arguments)}});
  json::Value call = obj({{"id", c.id}, {"type", "function"}, {"function", fn}});
  calls_.push_back(call);
  ++valid_calls_;
  after_call_ = true;
  json::Value streamed = call;
  streamed.set("index", index);
  return {chunk(obj({{"tool_calls", json::Array{streamed}}}))};
}

std::string CompletionBuilder::finish_reason(const std::string& engine_stop) const {
  if (stopped_) return "stop";
  if (engine_stop == "length" || engine_stop == "context") return "length";
  if (valid_calls_ > 0) return "tool_calls";
  return "stop";
}

std::vector<json::Value> CompletionBuilder::finish(const std::string& engine_stop, const json::Value& usage,
                                                   bool include_usage) {
  std::vector<json::Value> out;
  if (!stopped_ && !pending_.empty()) {
    auto t = emit_text(std::exchange(pending_, {}));
    out.insert(out.end(), t.begin(), t.end());
  }
  out.push_back(chunk(json::Object{}, finish_reason(engine_stop)));
  if (include_usage) {
    out.push_back(obj({{"id", id_},
                       {"object", "chat.completion.chunk"},
                       {"created", created_},
                       {"model", model_},
                       {"choices", json::Array{}},
                       {"usage", usage}}));
  }
  return out;
}

json::Value CompletionBuilder::completion(const std::string& engine_stop, const json::Value& usage) {
  if (!stopped_ && !pending_.empty()) content_ += std::exchange(pending_, {});
  json::Value msg = obj({{"role", "assistant"},
                         {"content", content_.empty() && valid_calls_ > 0 ? json::Value() : json::Value(content_)}});
  if (!reasoning_.empty()) msg.set("reasoning_content", reasoning_);
  if (valid_calls_ > 0) msg.set("tool_calls", calls_);
  json::Value choice =
      obj({{"index", 0}, {"message", msg}, {"logprobs", json::Value()}, {"finish_reason", finish_reason(engine_stop)}});
  return obj({{"id", id_},
              {"object", "chat.completion"},
              {"created", created_},
              {"model", model_},
              {"choices", json::Array{choice}},
              {"usage", usage}});
}

std::string CompletionBuilder::key() const {
  if (valid_calls_ > 0) return "call:" + calls_.at(0).at("id").as_string();
  return "text:" + content_ + pending_;
}

std::string memo_key(const json::Value& assistant) {
  if (const auto* tc = assistant.find("tool_calls"); tc && tc->is_array() && tc->size() > 0) {
    if (const auto* id = tc->at(0).find("id"); id && id->is_string()) return "call:" + id->as_string();
    return {};
  }
  const auto* c = assistant.find("content");
  return c && c->is_string() ? "text:" + c->as_string() : std::string();
}

void ReasoningMemo::remember(const std::string& key, const std::string& reasoning) {
  if (reasoning.empty() || key.empty() || key == "text:") return;
  std::lock_guard lock(mu_);
  entries_.emplace_back(key, reasoning);
  while (entries_.size() > capacity_) entries_.pop_front();
}

int ReasoningMemo::restore(json::Value& messages) const {
  if (!messages.is_array()) return 0;
  std::lock_guard lock(mu_);
  int filled = 0;
  json::Value out = json::Array{};
  for (std::size_t i = 0; i < messages.size(); ++i) {
    json::Value m = messages.at(i);
    const auto* role = m.find("role");
    const auto* rc = m.find("reasoning_content");
    if (role && role->is_string() && role->as_string() == "assistant" &&
        (!rc || !rc->is_string() || rc->as_string().empty())) {
      const std::string k = memo_key(m);
      for (auto it = entries_.rbegin(); !k.empty() && it != entries_.rend(); ++it) {
        if (it->first == k) {
          m.set("reasoning_content", it->second);
          ++filled;
          break;
        }
      }
    }
    out.push_back(m);
  }
  messages = std::move(out);
  return filled;
}

void SessionIndex::remember(const std::string& key, std::int64_t session) {
  if (key.empty() || key == "text:") return;
  std::lock_guard lock(mu_);
  entries_.emplace_back(key, session);
  while (entries_.size() > capacity_) entries_.pop_front();
}

std::optional<std::int64_t> SessionIndex::find(const json::Value& messages) const {
  if (!messages.is_array()) return std::nullopt;
  std::lock_guard lock(mu_);
  for (std::size_t i = messages.size(); i-- > 0;) {
    const json::Value& m = messages.at(i);
    const auto* role = m.find("role");
    if (!role || !role->is_string() || role->as_string() != "assistant") continue;
    const std::string k = memo_key(m);
    if (k.empty() || k == "text:") continue;
    for (auto it = entries_.rbegin(); it != entries_.rend(); ++it)
      if (it->first == k) return it->second;
  }
  return std::nullopt;
}

}  // namespace doli::server::openai
