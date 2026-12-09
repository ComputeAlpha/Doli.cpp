#pragma once
// web_search and web_fetch (spec 7.5; P2-c closed 2026-12-09): Ollama's web
// search API, the only outbound network call Doli makes. Both tools exist
// only in chats with web search turned on and with an API key set.
//
//   POST {base_url}/api/web_search  {"query", "max_results" <= 10}
//        -> {"results": [{"title", "url", "content"}]}
//   POST {base_url}/api/web_fetch   {"url"}
//        -> {"title", "content", "links": [url]}
//   Authorization: Bearer <key>
//
// No limits are published. Doli caps what it returns to the model
// (web_search.fetch_max_chars, agent.tool_result_tokens), retries a 429
// once after Retry-After (at most 5 s), and gives up on a cancelled turn
// within ~100 ms.

#include <chrono>
#include <functional>
#include <memory>
#include <string>

#include "agent/tools.h"

namespace doli::server {

struct HttpResult {
  long status = 0;      // 0: no response (error says why)
  std::string body;
  std::string error;
  double retry_after_s = -1;
};

// One JSON POST; the seam the tests replace or point at a local server.
class WebClient {
 public:
  virtual ~WebClient() = default;
  virtual HttpResult post_json(const std::string& url, const std::string& body, const std::string& bearer,
                               std::chrono::milliseconds timeout, const std::function<bool()>& cancelled) = 0;
};

// libcurl.
std::shared_ptr<WebClient> make_curl_client();

ToolPtr make_web_search_tool(std::shared_ptr<WebClient> client);
ToolPtr make_web_fetch_tool(std::shared_ptr<WebClient> client);

}  // namespace doli::server
