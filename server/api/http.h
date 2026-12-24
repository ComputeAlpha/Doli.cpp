#pragma once
// Shared pieces of the HTTP API: the application context handed to every
// route group, JSON helpers, SQL-to-JSON responses, server-sent events and
// a pool for blocking work. Bodies are written with doli::json, the same
// JSON type the engine and the IPC client use.
//
// Errors are {"error": {"code", "message"}} with a 4xx/5xx status.

#include <drogon/HttpRequest.h>
#include <drogon/HttpResponse.h>
#include <drogon/orm/DbClient.h>

#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "common/json.h"
#include "config/config.h"
#include "gen/serving.h"

namespace trantor {
class ConcurrentTaskQueue;
}

namespace doli::server {

class Supervisor;
class SettingsStore;
class LiveFeed;
class DeviceMonitor;
class RunRetention;
namespace rag {
class IngestWorker;
}
namespace eval {
class EvalRunner;
}

struct AppContext {
  Config config;
  Supervisor* supervisor = nullptr;
  drogon::orm::DbClientPtr db;
  std::chrono::steady_clock::time_point started_at = std::chrono::steady_clock::now();
  // M2.1 serving core (all optional in health-only tests).
  Serving* serving = nullptr;
  SettingsStore* settings = nullptr;
  LiveFeed* live = nullptr;
  DeviceMonitor* devices = nullptr;
  trantor::ConcurrentTaskQueue* blocking = nullptr;  // engine calls, file reads, image decoding
  rag::IngestWorker* ingest = nullptr;               // document indexing (M2.3)
  eval::EvalRunner* evals = nullptr;                 // evaluation runs (M2.4)
  RunRetention* retention = nullptr;                 // run records on disk (M3.5)
};

using Callback = std::function<void(const drogon::HttpResponsePtr&)>;
using SharedCallback = std::shared_ptr<Callback>;
using SqlArgs = std::vector<std::optional<std::string>>;

drogon::HttpResponsePtr json_response(const json::Value& body,
                                      drogon::HttpStatusCode status = drogon::k200OK);
// A body that is already JSON text.
drogon::HttpResponsePtr raw_json_response(std::string body, drogon::HttpStatusCode status = drogon::k200OK);
// {"error": {"code": ..., "message": ...}}
drogon::HttpResponsePtr json_error(drogon::HttpStatusCode status, const std::string& code,
                                   const std::string& message);

// The request body as a JSON object (an empty body is {}); nullopt after
// responding with 400.
std::optional<json::Value> json_body(const drogon::HttpRequestPtr& req, const Callback& cb);

// Query parameter as an integer; nullopt when absent. Throws
// std::invalid_argument with a message naming the parameter when malformed.
std::optional<std::int64_t> int_param(const drogon::HttpRequestPtr& req, const std::string& name);
// A path id, or nullopt (after responding with 404) when not a positive integer.
std::optional<std::int64_t> path_id(const std::string& s, const Callback& cb);

// Runs a query returning at most one row whose first column is JSON text and
// responds with it (or with 404 not_found_message when there is no row or
// the value is NULL). `wrap` names a key to wrap the value in ({"wrap": v}).
void sql_json(AppContext& ctx, Callback cb, const std::string& sql, const SqlArgs& args,
              const std::string& not_found_message = {}, drogon::HttpStatusCode ok = drogon::k200OK);

// Runs a statement and calls `then` with the result, or responds 500/4xx
// for database errors (unique violation -> 409, foreign key -> 404, check -> 400).
void sql_exec(AppContext& ctx, const SharedCallback& cb, const std::string& sql, const SqlArgs& args,
              std::function<void(const drogon::orm::Result&)> then);

// Maps a database error to a response.
drogon::HttpResponsePtr db_error_response(const drogon::orm::DrogonDbException& e);

// The response for an unexpected exception: 503 database_unavailable when
// PostgreSQL cannot be reached (a db::PgError of class 08 or 57P), else 500
// internal.
drogon::HttpResponsePtr exception_response(const std::exception& e);

// Runs fn on the blocking pool; fn responds through cb.
void run_blocking(AppContext& ctx, std::function<void()> fn);

// --- Server-sent events --------------------------------------------------------

// An EventStream over a Drogon async stream response. Thread-safe.
class SseStream : public EventStream {
 public:
  explicit SseStream(drogon::ResponseStreamPtr stream) : stream_(std::move(stream)) {}
  ~SseStream() override { close(); }
  bool send(const std::string& event, const json::Value& data) override;
  // A comment line (": text"), e.g. a keep-alive.
  bool comment(const std::string& text);
  // A bare `data:` line, as OpenAI's streams send them (no event name).
  bool data(const std::string& payload);
  void close() override;
  bool open() const;

 private:
  bool write(const std::string& chunk);
  mutable std::mutex mu_;
  drogon::ResponseStreamPtr stream_;
};

// The response for an SSE endpoint: `on_open` gets the stream once the
// headers are sent. Open streams get a keep-alive comment every 15 s (also
// how a vanished client is noticed while nothing else is sent).
drogon::HttpResponsePtr sse_response(std::function<void(std::shared_ptr<SseStream>)> on_open);

// Starts the keep-alive timer (call once, before app().run()).
void start_sse_keepalive();

}  // namespace doli::server
