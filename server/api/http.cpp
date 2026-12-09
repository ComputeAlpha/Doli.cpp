#include "api/http.h"

namespace doli::server {

drogon::HttpResponsePtr json_response(const json::Value& body, drogon::HttpStatusCode status) {
  auto r = drogon::HttpResponse::newHttpResponse();
  r->setStatusCode(status);
  r->setContentTypeCode(drogon::CT_APPLICATION_JSON);
  r->setBody(json::dump(body));
  return r;
}

drogon::HttpResponsePtr json_error(drogon::HttpStatusCode status, const std::string& code,
                                   const std::string& message) {
  json::Value err = json::Object{};
  err.set("code", code);
  err.set("message", message);
  json::Value body = json::Object{};
  body.set("error", std::move(err));
  return json_response(body, status);
}

}  // namespace doli::server
