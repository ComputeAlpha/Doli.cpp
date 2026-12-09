#include "agent/web.h"

#include <curl/curl.h>

#include <algorithm>
#include <mutex>
#include <thread>
#include <variant>

#include "common/log.h"

namespace doli::server {

namespace {

using Clock = std::chrono::steady_clock;

struct CurlGlobal {
  CurlGlobal() { curl_global_init(CURL_GLOBAL_DEFAULT); }
  ~CurlGlobal() { curl_global_cleanup(); }
};

void curl_init_once() {
  static CurlGlobal g;
  (void)g;
}

std::size_t write_cb(char* p, std::size_t size, std::size_t n, void* user) {
  auto* s = static_cast<std::string*>(user);
  constexpr std::size_t kMaxBody = 16u << 20;  // a reply larger than this is not a search reply
  if (s->size() + size * n > kMaxBody) return 0;
  s->append(p, size * n);
  return size * n;
}

std::size_t header_cb(char* p, std::size_t size, std::size_t n, void* user) {
  std::string h(p, size * n);
  auto* r = static_cast<HttpResult*>(user);
  std::string lower = h;
  std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return std::tolower(c); });
  if (lower.rfind("retry-after:", 0) == 0) {
    try {
      r->retry_after_s = std::stod(h.substr(12));
    } catch (...) {
    }
  }
  return size * n;
}

int progress_cb(void* user, curl_off_t, curl_off_t, curl_off_t, curl_off_t) {
  const auto* cancelled = static_cast<const std::function<bool()>*>(user);
  return (*cancelled && (*cancelled)()) ? 1 : 0;
}

class CurlClient : public WebClient {
 public:
  HttpResult post_json(const std::string& url, const std::string& body, const std::string& bearer,
                       std::chrono::milliseconds timeout, const std::function<bool()>& cancelled) override {
    curl_init_once();
    HttpResult r;
    CURL* c = curl_easy_init();
    if (!c) {
      r.error = "curl_easy_init failed";
      return r;
    }
    curl_slist* headers = nullptr;
    headers = curl_slist_append(headers, "Content-Type: application/json");
    headers = curl_slist_append(headers, "Accept: application/json");
    const std::string auth = "Authorization: Bearer " + bearer;
    headers = curl_slist_append(headers, auth.c_str());
    curl_easy_setopt(c, CURLOPT_URL, url.c_str());
    curl_easy_setopt(c, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(c, CURLOPT_POSTFIELDS, body.c_str());
    curl_easy_setopt(c, CURLOPT_POSTFIELDSIZE, static_cast<long>(body.size()));
    curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, write_cb);
    curl_easy_setopt(c, CURLOPT_WRITEDATA, &r.body);
    curl_easy_setopt(c, CURLOPT_HEADERFUNCTION, header_cb);
    curl_easy_setopt(c, CURLOPT_HEADERDATA, &r);
    curl_easy_setopt(c, CURLOPT_TIMEOUT_MS, static_cast<long>(timeout.count()));
    curl_easy_setopt(c, CURLOPT_CONNECTTIMEOUT_MS, std::min<long>(10000, static_cast<long>(timeout.count())));
    curl_easy_setopt(c, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(c, CURLOPT_USERAGENT, "doli-server");
    curl_easy_setopt(c, CURLOPT_PROTOCOLS_STR, "http,https");
    curl_easy_setopt(c, CURLOPT_FOLLOWLOCATION, 0L);
    curl_easy_setopt(c, CURLOPT_NOPROGRESS, 0L);
    curl_easy_setopt(c, CURLOPT_XFERINFOFUNCTION, progress_cb);
    curl_easy_setopt(c, CURLOPT_XFERINFODATA, &cancelled);
    const CURLcode rc = curl_easy_perform(c);
    if (rc == CURLE_OK) {
      curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &r.status);
    } else {
      r.error = rc == CURLE_ABORTED_BY_CALLBACK ? "cancelled" : curl_easy_strerror(rc);
    }
    curl_slist_free_all(headers);
    curl_easy_cleanup(c);
    return r;
  }
};

// Settings and the shared call path of both tools.
struct WebSettings {
  std::string key, base;
  int max_results = 5;
  std::chrono::milliseconds timeout{15000};
  std::size_t fetch_max_chars = 24000;
};

WebSettings web_settings(const json::Value& s) {
  WebSettings w;
  const auto& ws = s.at("web_search");
  w.key = ws.at("api_key").as_string();
  w.base = ws.at("base_url").as_string();
  while (!w.base.empty() && w.base.back() == '/') w.base.pop_back();
  w.max_results = static_cast<int>(ws.at("max_results").as_int());
  w.timeout = std::chrono::milliseconds(ws.at("timeout_ms").as_int());
  w.fetch_max_chars = static_cast<std::size_t>(ws.at("fetch_max_chars").as_int());
  return w;
}

// POSTs, retrying one 429. Returns the parsed reply or a tool error.
std::variant<json::Value, ToolResult> call(WebClient& client, const WebSettings& w, const std::string& path,
                                           const json::Value& body, const ToolContext& ctx) {
  if (w.key.empty()) return tool_error("unavailable", "web search has no API key; set one in Settings");
  for (int attempt = 0;; ++attempt) {
    if (ctx.cancelled && ctx.cancelled()) return tool_error("cancelled", "the turn was cancelled");
    const auto r = client.post_json(w.base + path, json::dump(body), w.key, w.timeout, ctx.cancelled);
    if (r.status == 200) {
      try {
        return json::parse(r.body);
      } catch (const std::exception&) {
        return tool_error("failed", "the search service sent a reply that is not JSON");
      }
    }
    if (r.status == 429 && attempt == 0) {
      const double wait = r.retry_after_s >= 0 ? std::min(r.retry_after_s, 5.0) : 2.0;
      log::info("web: rate limited; retrying in {:.1f} s", wait);
      const auto until = Clock::now() + std::chrono::milliseconds(static_cast<int>(wait * 1000));
      while (Clock::now() < until) {
        if (ctx.cancelled && ctx.cancelled()) return tool_error("cancelled", "the turn was cancelled");
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      }
      continue;
    }
    if (r.status == 429) return tool_error("rate_limited", "the search service is rate limiting; try again later");
    if (r.status == 401 || r.status == 403) return tool_error("unavailable", "the web search API key was rejected");
    if (r.status == 0) {
      if (r.error == "cancelled") return tool_error("cancelled", "the turn was cancelled");
      return tool_error("failed", "the search service could not be reached: " + r.error);
    }
    std::string detail;
    try {
      const auto j = json::parse(r.body);
      if (const auto* e = j.find("error"); e && e->is_string()) detail = ": " + e->as_string();
    } catch (...) {
    }
    return tool_error("failed", "the search service answered " + std::to_string(r.status) + detail);
  }
}

std::string str_field(const json::Value& o, const char* k) {
  const auto* v = o.find(k);
  return v && v->is_string() ? v->as_string() : std::string();
}

class WebSearchTool : public Tool {
 public:
  explicit WebSearchTool(std::shared_ptr<WebClient> c) : client_(std::move(c)) {}
  std::string name() const override { return "web_search"; }
  std::string description() const override {
    return "Search the web. Returns titles, URLs and short excerpts. Use it for current events or facts you are "
           "not sure of; cite the URLs you use.";
  }
  json::Value parameters() const override {
    return json::parse(R"J({"type": "object", "properties": {
        "query": {"type": "string", "description": "The search query", "minLength": 1, "maxLength": 400},
        "max_results": {"type": "integer", "description": "How many results (1-10)", "minimum": 1, "maximum": 10}},
      "required": ["query"], "additionalProperties": false})J");
  }
  ToolResult run(const json::Value& args, const ToolContext& ctx) override {
    const auto w = web_settings(ctx.settings);
    json::Value body = json::Object{};
    body.set("query", args.at("query"));
    const auto* n = args.find("max_results");
    body.set("max_results", n ? n->as_int() : static_cast<std::int64_t>(w.max_results));
    auto r = call(*client_, w, "/api/web_search", body, ctx);
    if (auto* e = std::get_if<ToolResult>(&r)) return *e;
    const auto& reply = std::get<json::Value>(r);
    const auto* results = reply.find("results");
    ToolResult out;
    json::Value items = json::Array{};
    std::string text;
    int i = 0;
    if (results && results->is_array()) {
      // Share the text budget between the results.
      const std::size_t each = std::max<std::size_t>(400, ctx.max_chars / std::max<std::size_t>(1, results->size()));
      for (const auto& x : results->as_array()) {
        std::string excerpt = str_field(x, "content");
        clip_text(excerpt, each);
        json::Value item = json::Object{};
        item.set("title", str_field(x, "title"));
        item.set("url", str_field(x, "url"));
        item.set("content", excerpt);
        items.push_back(item);
        text += "[" + std::to_string(++i) + "] " + str_field(x, "title") + "\n" + str_field(x, "url") + "\n" +
                excerpt + "\n\n";
      }
    }
    if (i == 0) text = "No results.";
    clip_text(text, ctx.max_chars);
    out.content = text;
    json::Value d = json::Object{};
    d.set("query", args.at("query"));
    d.set("results", items);
    out.data = d;
    return out;
  }

 private:
  std::shared_ptr<WebClient> client_;
};

class WebFetchTool : public Tool {
 public:
  explicit WebFetchTool(std::shared_ptr<WebClient> c) : client_(std::move(c)) {}
  std::string name() const override { return "web_fetch"; }
  std::string description() const override {
    return "Fetch one web page and return its main text and links. Use it to read a page found with web_search.";
  }
  json::Value parameters() const override {
    return json::parse(R"J({"type": "object", "properties": {
        "url": {"type": "string", "description": "http(s) URL of the page", "minLength": 4, "maxLength": 2000}},
      "required": ["url"], "additionalProperties": false})J");
  }
  ToolResult run(const json::Value& args, const ToolContext& ctx) override {
    std::string url = args.at("url").as_string();
    const auto scheme = url.find("://");
    if (scheme == std::string::npos) url = "https://" + url;
    else if (url.rfind("http://", 0) != 0 && url.rfind("https://", 0) != 0)
      return tool_error("bad_arguments", "only http and https URLs can be fetched");
    const auto w = web_settings(ctx.settings);
    json::Value body = json::Object{};
    body.set("url", url);
    auto r = call(*client_, w, "/api/web_fetch", body, ctx);
    if (auto* e = std::get_if<ToolResult>(&r)) return *e;
    const auto& reply = std::get<json::Value>(r);
    std::string content = str_field(reply, "content");
    const bool cut = clip_text(content, std::min(w.fetch_max_chars, ctx.max_chars));
    json::Value links = json::Array{};
    std::string link_text;
    if (const auto* l = reply.find("links"); l && l->is_array()) {
      int n = 0;
      for (const auto& x : l->as_array()) {
        if (!x.is_string()) continue;
        links.push_back(x);
        if (n++ < 20) link_text += "- " + x.as_string() + "\n";
      }
    }
    ToolResult out;
    out.content = "Title: " + str_field(reply, "title") + "\nURL: " + url + "\n\n" + content;
    if (!link_text.empty()) out.content += "\n\nLinks:\n" + link_text;
    clip_text(out.content, ctx.max_chars);
    json::Value d = json::Object{};
    d.set("url", url);
    d.set("title", str_field(reply, "title"));
    d.set("content_chars", static_cast<std::int64_t>(str_field(reply, "content").size()));
    d.set("truncated", cut);
    d.set("links", static_cast<std::int64_t>(links.size()));
    out.data = d;
    return out;
  }

 private:
  std::shared_ptr<WebClient> client_;
};

}  // namespace

std::shared_ptr<WebClient> make_curl_client() { return std::make_shared<CurlClient>(); }

ToolPtr make_web_search_tool(std::shared_ptr<WebClient> client) {
  return std::make_shared<WebSearchTool>(std::move(client));
}
ToolPtr make_web_fetch_tool(std::shared_ptr<WebClient> client) {
  return std::make_shared<WebFetchTool>(std::move(client));
}

}  // namespace doli::server
