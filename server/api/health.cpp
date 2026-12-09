#include "api/health.h"

#include <drogon/HttpAppFramework.h>
#include <unistd.h>

#include <memory>

#include "common/build_info.h"
#include "supervisor/supervisor.h"

namespace doli::server {

namespace {

json::Value health_body(const AppContext& ctx, json::Value database) {
  const auto& bi = build_info();
  json::Value server = json::Object{};
  server.set("version", std::string(bi.version));
  server.set("git_revision", std::string(bi.git_revision));
  server.set("pid", static_cast<std::int64_t>(::getpid()));
  server.set("uptime_s",
             std::chrono::duration<double>(std::chrono::steady_clock::now() - ctx.started_at).count());

  const bool db_ok = database.at("ok").as_bool();
  const bool engines_ok = ctx.supervisor == nullptr || ctx.supervisor->all_ready();

  json::Value body = json::Object{};
  body.set("status", db_ok && engines_ok ? "ok" : "degraded");
  body.set("server", std::move(server));
  body.set("database", std::move(database));
  body.set("engines", ctx.supervisor != nullptr ? ctx.supervisor->status_json() : json::Value(json::Object{}));
  return body;
}

}  // namespace

void register_health_routes(AppContext& ctx) {
  drogon::app().registerHandler(
      "/api/health",
      [&ctx](const drogon::HttpRequestPtr&, std::function<void(const drogon::HttpResponsePtr&)>&& callback) {
        const auto t0 = std::chrono::steady_clock::now();
        auto cb = std::make_shared<std::function<void(const drogon::HttpResponsePtr&)>>(std::move(callback));
        ctx.db->execSqlAsync(
            "SELECT coalesce(max(version), 0) FROM schema_migrations",
            [&ctx, cb, t0](const drogon::orm::Result& r) {
              json::Value db = json::Object{};
              db.set("ok", true);
              db.set("latency_ms",
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
              db.set("schema_version", static_cast<std::int64_t>(r[0][0].as<int>()));
              db.set("error", nullptr);
              (*cb)(json_response(health_body(ctx, std::move(db))));
            },
            [&ctx, cb](const drogon::orm::DrogonDbException& e) {
              json::Value db = json::Object{};
              db.set("ok", false);
              db.set("latency_ms", nullptr);
              db.set("schema_version", nullptr);
              db.set("error", std::string(e.base().what()));
              (*cb)(json_response(health_body(ctx, std::move(db))));
            });
      },
      {drogon::Get});
}

}  // namespace doli::server
