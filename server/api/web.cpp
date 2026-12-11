#include "api/web.h"

#include <drogon/HttpAppFramework.h>

#include <cstring>

#include "store/embedded.h"

namespace doli::server {
namespace web {
extern const EmbeddedFile kWebFiles[];
extern const std::size_t kWebFiles_count;
}  // namespace web

void register_web_routes(AppContext&) {
  const char* page = nullptr;
  for (std::size_t i = 0; i < web::kWebFiles_count; ++i)
    if (std::strcmp(web::kWebFiles[i].path, "index.html") == 0) page = web::kWebFiles[i].text;
  if (!page) return;
  drogon::app().registerHandler(
      "/",
      [page](const drogon::HttpRequestPtr&, std::function<void(const drogon::HttpResponsePtr&)>&& cb) {
        auto r = drogon::HttpResponse::newHttpResponse();
        r->setContentTypeCode(drogon::CT_TEXT_HTML);
        r->setBody(page);
        r->addHeader("Cache-Control", "no-store");
        r->addHeader("Content-Security-Policy",
                     "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' data:");
        r->addHeader("X-Content-Type-Options", "nosniff");
        cb(r);
      },
      {drogon::Get});
}

}  // namespace doli::server
