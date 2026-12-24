#include "api/evals.h"

#include <drogon/HttpAppFramework.h>

#include "eval/runner.h"

namespace doli::server {

namespace {

using drogon::HttpRequestPtr;

constexpr const char* kRunJson =
    "json_build_object('id', r.id, 'status', r.status, 'request', r.request, 'set_version', r.set_version, "
    "'summary', r.summary, 'error', r.error, 'started_at', r.started_at, 'finished_at', r.finished_at)";

}  // namespace

void register_eval_routes(AppContext& ctx) {
  auto& app = drogon::app();
  using drogon::Get;
  using drogon::Post;

  app.registerHandler(
      "/api/evals",
      [&ctx](const HttpRequestPtr&, Callback&& cb) {
        if (!ctx.evals) {
          cb(json_error(drogon::k503ServiceUnavailable, "unavailable", "evaluation is not available"));
          return;
        }
        const auto& set = ctx.evals->set();
        json::Value cases = json::Array{};
        for (const auto& c : set.cases) {
          json::Value v = json::Object{};
          v.set("name", c.name);
          v.set("category", c.category);
          v.set("project", c.project);
          v.set("question", c.question);
          cases.push_back(v);
        }
        json::Value s = json::Object{};
        s.set("version", set.version);
        s.set("reference_project", set.project_name);
        s.set("documents", static_cast<std::int64_t>(set.documents.size()));
        s.set("cases", cases);
        const std::string set_json = json::dump(s), status_json = json::dump(ctx.evals->status());
        sql_json(ctx, std::move(cb),
                 std::string("SELECT json_build_object('set', $1::json, 'status', $2::json, 'runs', coalesce((SELECT "
                             "json_agg(x.j ORDER BY x.id DESC) FROM (SELECT r.id, ") +
                     kRunJson + " AS j FROM eval_runs r ORDER BY r.id DESC LIMIT 20) x), '[]'::json))::text",
                 {set_json, status_json});
      },
      {Get});

  app.registerHandler(
      "/api/evals/runs",
      [&ctx](const HttpRequestPtr& req, Callback&& cb) {
        if (!ctx.evals) {
          cb(json_error(drogon::k503ServiceUnavailable, "unavailable", "evaluation is not available"));
          return;
        }
        const auto body = json_body(req, cb);
        if (!body) return;
        eval::RunRequest r;
        try {
          r = eval::parse_request(*body, ctx.evals->set(), ctx.config.profile());
        } catch (const std::invalid_argument& e) {
          cb(json_error(drogon::k400BadRequest, "bad_request", e.what()));
          return;
        }
        run_blocking(ctx, [&ctx, cb = std::move(cb), r] {
          try {
            const auto id = ctx.evals->start(r);
            json::Value v = json::Object{};
            v.set("id", id);
            cb(json_response(v, drogon::k202Accepted));
          } catch (const std::runtime_error& e) {
            cb(json_error(drogon::k409Conflict, "eval_running", e.what()));
          }
        });
      },
      {Post});

  app.registerHandler(
      "/api/evals/runs/{id}",
      [&ctx](const HttpRequestPtr&, Callback&& cb, const std::string& sid) {
        const auto id = path_id(sid, cb);
        if (!id) return;
        sql_json(ctx, std::move(cb),
                 std::string("SELECT json_build_object('run', ") + kRunJson +
                     ", 'results', coalesce((SELECT json_agg(json_build_object('case', c.name, 'category', c.category, "
                     "'config', e.config, 'passed', e.passed, 'score', e.score, 'answer', e.output, 'details', "
                     "e.details, 'engine_build', e.engine_build, 'prompt_version_id', e.prompt_version_id, 'run_id', "
                     "e.run_id, 'created_at', e.created_at) ORDER BY e.id) FROM eval_results e JOIN eval_cases c ON "
                     "c.id = e.case_id WHERE e.eval_run_id = r.id), '[]'::json))::text FROM eval_runs r WHERE r.id = "
                     "$1::bigint",
                 {std::to_string(*id)}, "no evaluation run " + sid);
      },
      {Get});

  app.registerHandler(
      "/api/evals/runs/{id}/cancel",
      [&ctx](const HttpRequestPtr&, Callback&& cb, const std::string& sid) {
        const auto id = path_id(sid, cb);
        if (!id) return;
        if (!ctx.evals) {
          cb(json_error(drogon::k503ServiceUnavailable, "unavailable", "evaluation is not available"));
          return;
        }
        const auto st = ctx.evals->status();
        if (!st.at("running").as_bool() || st.at("run_id").as_int() != *id) {
          cb(json_error(drogon::k409Conflict, "not_running", "evaluation run " + sid + " is not running"));
          return;
        }
        ctx.evals->cancel();
        json::Value v = json::Object{};
        v.set("cancelling", true);
        cb(json_response(v, drogon::k202Accepted));
      },
      {Post});
}

}  // namespace doli::server
