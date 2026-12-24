#include "api/http.h"

#include <drogon/HttpAppFramework.h>
#include <drogon/orm/Exception.h>
#include <trantor/utils/ConcurrentTaskQueue.h>

#include <list>

#include "common/log.h"
#include "db/pg.h"

namespace doli::server {

drogon::HttpResponsePtr json_response(const json::Value& body, drogon::HttpStatusCode status) {
  return raw_json_response(json::dump(body), status);
}

drogon::HttpResponsePtr raw_json_response(std::string body, drogon::HttpStatusCode status) {
  auto r = drogon::HttpResponse::newHttpResponse();
  r->setStatusCode(status);
  r->setContentTypeCode(drogon::CT_APPLICATION_JSON);
  r->setBody(std::move(body));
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

std::optional<json::Value> json_body(const drogon::HttpRequestPtr& req, const Callback& cb) {
  const std::string_view body = req->body();
  if (body.find_first_not_of(" \t\r\n") == std::string_view::npos) return json::Value(json::Object{});
  try {
    json::Value v = json::parse(body);
    if (!v.is_object()) {
      cb(json_error(drogon::k400BadRequest, "bad_request", "the body must be a JSON object"));
      return std::nullopt;
    }
    return v;
  } catch (const std::exception& e) {
    cb(json_error(drogon::k400BadRequest, "bad_request", std::string("invalid JSON: ") + e.what()));
    return std::nullopt;
  }
}

std::optional<std::int64_t> int_param(const drogon::HttpRequestPtr& req, const std::string& name) {
  const auto& params = req->getParameters();
  const auto it = params.find(name);
  if (it == params.end() || it->second.empty()) return std::nullopt;
  std::size_t used = 0;
  std::int64_t v = 0;
  try {
    v = std::stoll(it->second, &used);
  } catch (...) {
    used = 0;
  }
  if (used != it->second.size()) throw std::invalid_argument(name + ": not an integer");
  return v;
}

std::optional<std::int64_t> path_id(const std::string& s, const Callback& cb) {
  std::size_t used = 0;
  std::int64_t v = 0;
  try {
    v = std::stoll(s, &used);
  } catch (...) {
    used = 0;
  }
  if (used != s.size() || v <= 0) {
    cb(json_error(drogon::k404NotFound, "not_found", "no such id: " + s));
    return std::nullopt;
  }
  return v;
}

drogon::HttpResponsePtr exception_response(const std::exception& e) {
  if (const auto* pe = dynamic_cast<const db::PgError*>(&e)) {
    const auto& st = pe->sqlstate();
    if (st.rfind("08", 0) == 0 || st == "57P01" || st == "57P02" || st == "57P03") {
      log::warn("http: database unavailable: {}", e.what());
      return json_error(drogon::k503ServiceUnavailable, "database_unavailable", e.what());
    }
  }
  return json_error(drogon::k500InternalServerError, "internal", e.what());
}

drogon::HttpResponsePtr db_error_response(const drogon::orm::DrogonDbException& e) {
  std::string state;
  if (const auto* se = dynamic_cast<const drogon::orm::SqlError*>(&e.base())) state = se->sqlState();
  const std::string msg = e.base().what();
  if (state == "23505") return json_error(drogon::k409Conflict, "conflict", msg);
  if (state == "23503") return json_error(drogon::k404NotFound, "not_found", "a referenced row does not exist");
  if (state == "23514" || state == "22P02" || state == "22003" || state == "22007" || state == "22008") {
    return json_error(drogon::k400BadRequest, "bad_request", msg);
  }
  // No connection (PostgreSQL down or restarting): temporary.
  if (dynamic_cast<const drogon::orm::TimeoutError*>(&e) != nullptr ||
      dynamic_cast<const drogon::orm::BrokenConnection*>(&e.base()) != nullptr || state.rfind("08", 0) == 0 ||
      state == "57P01" || state == "57P03") {
    log::warn("http: database unavailable: {}", msg);
    return json_error(drogon::k503ServiceUnavailable, "database_unavailable", msg);
  }
  log::error("http: database: {}", msg);
  return json_error(drogon::k500InternalServerError, "database", msg);
}

namespace {

drogon::orm::internal::SqlBinder bind(drogon::orm::DbClient& db, const std::string& sql, const SqlArgs& args) {
  auto binder = db << sql;
  for (const auto& a : args) {
    if (a) binder << *a;
    else binder << nullptr;
  }
  return binder;
}

}  // namespace

void sql_json(AppContext& ctx, Callback callback, const std::string& sql, const SqlArgs& args,
              const std::string& not_found_message, drogon::HttpStatusCode ok) {
  auto cb = std::make_shared<Callback>(std::move(callback));
  auto binder = bind(*ctx.db, sql, args);
  binder >> [cb, not_found_message, ok](const drogon::orm::Result& r) {
    if (r.empty() || r[0][0].isNull()) {
      (*cb)(json_error(drogon::k404NotFound, "not_found", not_found_message.empty() ? "not found" : not_found_message));
      return;
    }
    (*cb)(raw_json_response(r[0][0].as<std::string>(), ok));
  };
  binder >> [cb](const drogon::orm::DrogonDbException& e) { (*cb)(db_error_response(e)); };
}

void sql_exec(AppContext& ctx, const SharedCallback& cb, const std::string& sql, const SqlArgs& args,
              std::function<void(const drogon::orm::Result&)> then) {
  auto binder = bind(*ctx.db, sql, args);
  binder >> [cb, then = std::move(then)](const drogon::orm::Result& r) {
    try {
      then(r);
    } catch (const std::exception& e) {
      (*cb)(exception_response(e));
    }
  };
  binder >> [cb](const drogon::orm::DrogonDbException& e) { (*cb)(db_error_response(e)); };
}

void run_blocking(AppContext& ctx, std::function<void()> fn) {
  if (ctx.blocking) {
    ctx.blocking->runTaskInQueue(std::move(fn));
  } else {
    std::thread(std::move(fn)).detach();
  }
}

// --- SSE ------------------------------------------------------------------------------

bool SseStream::write(const std::string& chunk) {
  std::lock_guard lock(mu_);
  if (!stream_) return false;
  if (!stream_->send(chunk)) {
    stream_->close();
    stream_.reset();
    return false;
  }
  return true;
}

bool SseStream::send(const std::string& event, const json::Value& data) {
  return write("event: " + event + "\ndata: " + json::dump(data) + "\n\n");
}

bool SseStream::comment(const std::string& text) { return write(": " + text + "\n\n"); }

bool SseStream::data(const std::string& payload) { return write("data: " + payload + "\n\n"); }

void SseStream::close() {
  std::lock_guard lock(mu_);
  if (stream_) {
    stream_->close();
    stream_.reset();
  }
}

bool SseStream::open() const {
  std::lock_guard lock(mu_);
  return stream_ != nullptr;
}

namespace {
std::mutex g_streams_mu;
std::list<std::weak_ptr<SseStream>> g_streams;
}  // namespace

drogon::HttpResponsePtr sse_response(std::function<void(std::shared_ptr<SseStream>)> on_open) {
  auto r = drogon::HttpResponse::newAsyncStreamResponse(
      [on_open = std::move(on_open)](drogon::ResponseStreamPtr rs) {
        auto s = std::make_shared<SseStream>(std::move(rs));
        {
          std::lock_guard lock(g_streams_mu);
          g_streams.push_back(s);
        }
        s->comment("doli");  // flushes the headers to the client at once
        on_open(s);
      },
      /*disableKickoffTimeout=*/true);
  r->setContentTypeString("text/event-stream");
  r->addHeader("Cache-Control", "no-cache");
  r->addHeader("X-Accel-Buffering", "no");
  return r;
}

void start_sse_keepalive() {
  drogon::app().getLoop()->runEvery(15.0, [] {
    std::vector<std::shared_ptr<SseStream>> live;
    {
      std::lock_guard lock(g_streams_mu);
      for (auto it = g_streams.begin(); it != g_streams.end();) {
        if (auto s = it->lock(); s && s->open()) {
          live.push_back(std::move(s));
          ++it;
        } else {
          it = g_streams.erase(it);
        }
      }
    }
    for (auto& s : live) s->comment("keep-alive");
  });
}

}  // namespace doli::server
