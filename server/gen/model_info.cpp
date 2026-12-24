#include "gen/model_info.h"

#include <algorithm>
#include <cctype>
#include <cmath>

namespace doli::server {

namespace {

json::Value strings(const std::vector<std::string>& v) {
  json::Value a = json::Array{};
  for (const auto& s : v) a.push_back(s);
  return a;
}

// Context length a mode name spells: "32k" = 32768, "1m" = 1048576.
std::int64_t spelled_ctx(const std::string& m) {
  if (m.size() < 2) return 0;
  const char unit = static_cast<char>(std::tolower(static_cast<unsigned char>(m.back())));
  std::int64_t n = 0;
  for (std::size_t i = 0; i + 1 < m.size(); ++i) {
    if (!std::isdigit(static_cast<unsigned char>(m[i]))) return 0;
    n = n * 10 + (m[i] - '0');
  }
  return unit == 'k' ? n * 1024 : unit == 'm' ? n * 1024 * 1024 : 0;
}

// Rank of an effort name on one scale shared by the models.
double effort_rank(const std::string& e) {
  if (e == "none" || e == "off") return 0;
  if (e == "minimal") return 1;
  if (e == "low") return 2;
  if (e == "medium") return 3;
  if (e == "high") return 4;
  if (e == "xhigh") return 5;
  if (e == "max") return 6;
  return -1;
}

}  // namespace

ModelInfo ModelInfo::from_profile(const ModelProfile& p) {
  ModelInfo m;
  m.id = p.id;
  m.label = p.label;
  for (const auto& name : p.modes) m.modes.push_back({name, spelled_ctx(name), ""});
  m.default_mode = p.default_mode;
  m.kv = p.kv;
  m.efforts = p.efforts;
  m.edit_tools = p.edit_tools;
  m.numeric_effort = p.numeric_effort;
  m.default_effort = p.has_effort("high") ? "high" : (p.efforts.empty() ? "" : p.efforts.back());
  m.geometry.pixels_per_token = p.image_pixels_per_token;
  m.geometry.max_tokens = p.image_max_tokens;
  m.geometry.nearest = p.image_nearest;
  m.capabilities = json::Object{};
  return m;
}

ModelInfo ModelInfo::from_hello(const ModelProfile& p, const json::Value& hello) {
  ModelInfo m = from_profile(p);
  if (!hello.is_object()) return m;
  m.from_engine = true;
  auto str = [](const json::Value* v) { return v && v->is_string() ? v->as_string() : std::string(); };
  if (const auto* mo = hello.find("model"); mo && mo->is_object()) {
    if (auto id = str(mo->find("id")); !id.empty()) m.id = id;
    m.architecture = str(mo->find("architecture"));
    m.file = str(mo->find("file"));
    m.quant = str(mo->find("quant"));
  }
  m.chat_format = str(hello.find("chat_format"));
  m.configuration = str(hello.find("configuration"));
  if (const auto* ms = hello.find("modes"); ms && ms->is_array() && ms->size() > 0) {
    m.modes.clear();
    for (const auto& x : ms->as_array()) {
      if (!x.is_object()) continue;
      Mode md;
      md.name = str(x.find("name"));
      if (const auto* c = x.find("max_ctx"); c && c->is_number()) md.max_ctx = c->as_int();
      md.kv = str(x.find("kv"));
      if (!md.name.empty()) m.modes.push_back(md);
    }
    if (!m.has_mode(m.default_mode) && !m.modes.empty()) m.default_mode = m.modes.back().name;
  }
  if (const auto* c = hello.find("capabilities"); c && c->is_object()) {
    m.capabilities = *c;
    if (const auto* r = c->find("reasoning"); r && r->is_object()) {
      if (const auto* v = r->find("values"); v && v->is_array() && v->size() > 0) {
        m.efforts.clear();
        for (const auto& e : v->as_array())
          if (e.is_string()) m.efforts.push_back(e.as_string());
      }
      if (const auto* n = r->find("numeric"); n && n->is_bool()) m.numeric_effort = n->as_bool();
      if (auto d = str(r->find("default")); !d.empty()) m.default_effort = d;
    }
  }
  if (const auto* l = hello.find("layout")) m.layout = *l;
  if (const auto* im = hello.find("image"); im && im->is_object()) {
    m.image = *im;
    m.geometry = ImageGeometry::from_hello(*im);
  }
  if (const auto* tc = hello.find("turn_close"); tc && tc->is_array()) {
    for (const auto& t : tc->as_array())
      if (t.is_int()) m.turn_close.push_back(static_cast<std::int32_t>(t.as_int()));
  }
  return m;
}

bool ModelInfo::has_mode(const std::string& name) const {
  return std::any_of(modes.begin(), modes.end(), [&](const Mode& x) { return x.name == name; });
}

std::int64_t ModelInfo::ctx_of(const std::string& name) const {
  for (const auto& x : modes)
    if (x.name == name && x.max_ctx > 0) return x.max_ctx;
  return spelled_ctx(name);
}

std::string ModelInfo::mode_for(std::int64_t ctx) const {
  const Mode* best = nullptr;
  const Mode* largest = nullptr;
  for (const auto& x : modes) {
    if (!largest || x.max_ctx > largest->max_ctx) largest = &x;
    if (x.max_ctx >= ctx && (!best || x.max_ctx < best->max_ctx)) best = &x;
  }
  if (best) return best->name;
  return largest ? largest->name : std::string();
}

bool ModelInfo::has_loop() const { return layout.is_object() && layout.find("loop") != nullptr; }

json::Value ModelInfo::effort(const json::Value& wanted) const {
  if (wanted.is_null()) return wanted;
  if (wanted.is_number()) {
    if (numeric_effort) return wanted;
    // A number in [0, 0.99] onto the names: 0 is off, the rest spread evenly.
    const double x = std::clamp(wanted.as_double(), 0.0, 0.99);
    if (efforts.empty()) return json::Value();
    if (x <= 0.0) return efforts.front();
    const std::size_t n = efforts.size() - 1;
    const auto i = 1 + std::min(n - 1, static_cast<std::size_t>(x * static_cast<double>(n)));
    return efforts[std::min(i, n)];
  }
  if (!wanted.is_string()) return json::Value();
  const std::string& w = wanted.as_string();
  if (std::find(efforts.begin(), efforts.end(), w) != efforts.end()) return wanted;
  const double r = effort_rank(w);
  if (r < 0) return default_effort.empty() ? json::Value() : json::Value(default_effort);
  // The nearest rank; ties go up (more reasoning rather than less).
  const std::string* best = nullptr;
  double best_d = 1e9;
  for (const auto& e : efforts) {
    const double er = effort_rank(e);
    if (er < 0) continue;
    const double d = std::abs(er - r) - (er > r ? 0.01 : 0.0);
    if (d < best_d) {
      best_d = d;
      best = &e;
    }
  }
  return best ? json::Value(*best) : json::Value(default_effort);
}

std::string ModelInfo::effort_off() const {
  for (const auto& e : efforts)
    if (effort_rank(e) == 0) return e;
  return efforts.empty() ? std::string("none") : efforts.front();
}

json::Value ModelInfo::to_json() const {
  json::Value m = json::Object{};
  m.set("id", id);
  m.set("label", label);
  m.set("architecture", architecture);
  m.set("file", file);
  m.set("quant", quant);
  m.set("chat_format", chat_format);
  m.set("configuration", configuration);
  json::Value ms = json::Array{};
  for (const auto& x : modes) {
    json::Value v = json::Object{};
    v.set("name", x.name);
    v.set("max_ctx", x.max_ctx);
    if (!x.kv.empty()) v.set("kv", x.kv);
    ms.push_back(v);
  }
  m.set("modes", ms);
  m.set("default_mode", default_mode);
  m.set("kv_precisions", strings(kv));
  json::Value r = json::Object{};
  r.set("values", strings(efforts));
  r.set("numeric", numeric_effort);
  r.set("default", default_effort);
  r.set("off", effort_off());
  m.set("reasoning", r);
  m.set("capabilities", capabilities);
  m.set("layout", layout);
  m.set("image", image);
  m.set("loop", has_loop());
  m.set("from_engine", from_engine);
  return m;
}

json::Value ModelInfo::vscode_entry(const std::string& mode, int port, std::int64_t max_output,
                                    const std::string& first_effort) const {
  // qwen4_spec 9.3 (V0): one model entry for the "models" list of a
  // customendpoint provider group (VS Code puts vendor and apiKey on the
  // group). The url is the full path, as VS Code's docs recommend. The window is the API mode's
  // length (agent requests switch the engine up to it); the input may use
  // what the output cap leaves.
  json::Value e = json::Object{};
  e.set("id", id);
  e.set("name", "Doli " + label);
  e.set("url", "http://127.0.0.1:" + std::to_string(port) + "/v1/chat/completions");
  e.set("apiType", "chat-completions");
  e.set("streaming", true);
  e.set("toolCalling", true);
  const json::Value* vis = capabilities.is_object() ? capabilities.find("vision") : nullptr;
  e.set("vision", vis && vis->is_bool() ? vis->as_bool() : !image.is_null());
  const std::int64_t window = ctx_of(mode);
  max_output = std::min(max_output, window / 2);
  e.set("contextWindow", window);
  e.set("maxInputTokens", window - max_output);
  e.set("maxOutputTokens", max_output);
  e.set("thinking", true);
  json::Value efforts_j = json::Array{};
  // The agent default first (VS Code sends the first until the user picks),
  // then the rest in rising order.
  if (std::find(efforts.begin(), efforts.end(), first_effort) != efforts.end()) efforts_j.push_back(first_effort);
  for (const auto& x : efforts)
    if (x != first_effort) efforts_j.push_back(x);
  if (!efforts.empty()) {
    e.set("supportsReasoningEffort", efforts_j);
    e.set("reasoningEffortFormat", "chat-completions");
  }
  if (!edit_tools.empty()) {
    json::Value tools = json::Array{};
    for (const auto& x : edit_tools) tools.push_back(x);
    e.set("editTools", tools);
  }
  return e;
}

}  // namespace doli::server
