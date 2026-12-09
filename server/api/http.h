#pragma once

// Shared pieces of the HTTP API: the application context handed to every
// route group, and JSON response helpers. Bodies are written with
// doli::json, the same JSON type the engine and the IPC client use.

#include <drogon/HttpResponse.h>
#include <drogon/orm/DbClient.h>

#include <chrono>
#include <string>

#include "config/config.h"
#include "common/json.h"

namespace doli::server {

class Supervisor;

struct AppContext {
  Config config;
  Supervisor* supervisor = nullptr;
  drogon::orm::DbClientPtr db;
  std::chrono::steady_clock::time_point started_at = std::chrono::steady_clock::now();
};

drogon::HttpResponsePtr json_response(const json::Value& body,
                                      drogon::HttpStatusCode status = drogon::k200OK);

// {"error": {"code": ..., "message": ...}}
drogon::HttpResponsePtr json_error(drogon::HttpStatusCode status, const std::string& code,
                                   const std::string& message);

}  // namespace doli::server
