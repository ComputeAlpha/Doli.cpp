#include "api/runs.h"

#include <drogon/HttpAppFramework.h>

#include "common/log.h"
#include "db/pg.h"
#include "gen/control_jobs.h"
#include "gen/queue.h"
#include "gen/worker_db.h"
#include "telemetry/analytics.h"
#include "telemetry/live.h"

namespace doli::server {

namespace {

using drogon::HttpRequestPtr;
using Params = std::vector<std::optional<std::string>>;
namespace an = analytics;

std::optional<std::string> opt(const std::optional<std::int64_t>& v) {
  return v ? std::optional<std::string>(std::to_string(*v)) : std::nullopt;
}

std::optional<std::string> opt_str(const std::string& s) {
  return s.empty() ? std::nullopt : std::optional<std::string>(s);
}

struct RunFilter {
  std::optional<std::int64_t> run, chat, project;
  std::string from, to, kind = "chat";
  // Runs of one model only (frames and expert counts differ per model);
  // default the served model, "" every model.
  std::string model;
  std::int64_t limit = 1000;
};

// Parses the analytics filters; responds 400 and returns nullopt when bad.
std::optional<RunFilter> run_filter(const AppContext& ctx, const HttpRequestPtr& req, const Callback& cb,
                                    std::int64_t default_limit) {
  RunFilter f;
  f.model = req->getParameters().count("model_id") ? req->getParameter("model_id") : ctx.config.model;
  try {
    f.run = int_param(req, "run_id");
    f.chat = int_param(req, "chat_id");
    f.project = int_param(req, "project_id");
    f.limit = std::clamp<std::int64_t>(int_param(req, "limit").value_or(default_limit), 1, 100000);
  } catch (const std::invalid_argument& e) {
    cb(json_error(drogon::k400BadRequest, "bad_request", e.what()));
    return std::nullopt;
  }
  f.from = req->getParameter("from");
  f.to = req->getParameter("to");
  if (req->getParameters().count("kind")) f.kind = req->getParameter("kind");
  if (f.run) {
    f.kind.clear();  // an explicit run of any kind, and of any model
    f.model.clear();
  }
  return f;
}

// WHERE clause over runs r / chats c with parameters $1..$6 and $8; $7 is the limit.
const char* const kRunWhere =
    "($1::bigint IS NULL OR r.id = $1::bigint) AND ($2::bigint IS NULL OR r.chat_id = $2::bigint) AND "
    "($3::bigint IS NULL OR c.project_id = $3::bigint) AND ($4::timestamptz IS NULL OR r.created_at >= "
    "$4::timestamptz) AND ($5::timestamptz IS NULL OR r.created_at < $5::timestamptz) AND "
    "(coalesce($6, '') = '' OR r.kind = $6) AND (coalesce($8, '') = '' OR r.model_id = $8)";

Params filter_params(const RunFilter& f) {
  return {opt(f.run),  opt(f.chat), opt(f.project), opt_str(f.from), opt_str(f.to), f.kind, std::to_string(f.limit),
          f.model};
}

json::Value filter_json(const RunFilter& f) {
  json::Value v = json::Object{};
  v.set("run_id", f.run ? json::Value(*f.run) : json::Value());
  v.set("chat_id", f.chat ? json::Value(*f.chat) : json::Value());
  v.set("project_id", f.project ? json::Value(*f.project) : json::Value());
  v.set("from", f.from.empty() ? json::Value() : json::Value(f.from));
  v.set("to", f.to.empty() ? json::Value() : json::Value(f.to));
  v.set("kind", f.kind.empty() ? json::Value() : json::Value(f.kind));
  v.set("model_id", f.model.empty() ? json::Value() : json::Value(f.model));
  v.set("limit", f.limit);
  return v;
}

// Merges one run_aggregates column over the filtered runs.
void analytics_route(AppContext& ctx, const HttpRequestPtr& req, Callback cb, const std::string& column,
                     json::Value (*merge)(const std::vector<json::Value>&)) {
  auto f = run_filter(ctx, req, cb, 1000);
  if (!f) return;
  run_blocking(ctx, [&ctx, cb = std::move(cb), f = *f, column, merge] {
    try {
      const auto r = worker_db(ctx.config.db_conninfo)
                         .exec("SELECT a." + column + "::text FROM run_aggregates a JOIN runs r ON r.id = a.run_id "
                                   "LEFT JOIN chats c ON c.id = r.chat_id WHERE " + kRunWhere +
                                   " ORDER BY r.id DESC LIMIT $7::int",
                               filter_params(f));
      std::vector<json::Value> rows;
      rows.reserve(static_cast<std::size_t>(r.rows()));
      for (int i = 0; i < r.rows(); ++i) rows.push_back(json::parse(r.at(i, 0)));
      json::Value out = merge(rows);
      out.set("filter", filter_json(f));
      cb(json_response(out));
    } catch (const db::PgError& e) {
      const bool bad_input = e.sqlstate().rfind("22", 0) == 0;
      cb(json_error(bad_input ? drogon::k400BadRequest : drogon::k500InternalServerError,
                    bad_input ? "bad_request" : "database", e.what()));
    } catch (const std::exception& e) {
      cb(exception_response(e));
    }
  });
}

}  // namespace

void register_run_routes(AppContext& ctx) {
  auto& app = drogon::app();
  using drogon::Get;
  using drogon::Post;

  app.registerHandler(
      "/api/runs",
      [&ctx](const HttpRequestPtr& req, Callback&& cb) {
        std::optional<std::int64_t> chat, limit, offset, session;
        try {
          chat = int_param(req, "chat_id");
          session = int_param(req, "session_of");
          limit = int_param(req, "limit");
          offset = int_param(req, "offset");
        } catch (const std::invalid_argument& e) {
          cb(json_error(drogon::k400BadRequest, "bad_request", e.what()));
          return;
        }
        sql_json(ctx, std::move(cb),
                 "SELECT json_build_object('runs', coalesce(json_agg(x ORDER BY x.id DESC), '[]'::json))::text FROM ("
                 "SELECT r.id, r.chat_id, r.kind, r.replay_of, r.engine_run_id, r.engine_build, r.plan_id, "
                 "r.context_mode, r.stop_reason, r.prompt_tokens, r.output_tokens, r.reused_tokens, "
                 "r.reasoning_effort, (r.timings->>'decode_tps')::float8 AS decode_tps, "
                 "(r.timings->>'ttft_ms')::float8 AS ttft_ms, r.frame_count, r.error, r.created_at, r.model_id, r.source, "
                 "r.session_of, r.round, (r.timings->>'reasoning_tokens')::bigint AS reasoning_tokens, "
                 "EXISTS (SELECT 1 FROM run_aggregates a WHERE a.run_id = r.id) AS has_aggregates "
                 "FROM runs r WHERE ($1::bigint IS NULL OR r.chat_id = $1::bigint) AND "
                 "(coalesce($2, '') = '' OR r.kind = $2) AND (coalesce($5, '') = '' OR r.model_id = $5) AND "
                 "(coalesce($6, '') = '' OR r.source = $6) AND ($7::bigint IS NULL OR r.session_of = $7::bigint) "
                 "ORDER BY r.id DESC LIMIT $3::int OFFSET $4::int) x",
                 {opt(chat), req->getParameter("kind"), std::to_string(std::clamp<std::int64_t>(limit.value_or(50), 1, 1000)),
                  std::to_string(std::max<std::int64_t>(offset.value_or(0), 0)), req->getParameter("model_id"),
                  req->getParameter("source"), opt(session)});
      },
      {Get});

  app.registerHandler(
      "/api/runs/{id}",
      [&ctx](const HttpRequestPtr&, Callback&& cb, const std::string& sid) {
        const auto id = path_id(sid, cb);
        if (!id) return;
        sql_json(ctx, std::move(cb),
                 "SELECT json_build_object('id', r.id, 'chat_id', r.chat_id, 'kind', r.kind, 'replay_of', r.replay_of, "
                 "'prompt_version_id', r.prompt_version_id, 'engine_run_id', r.engine_run_id, 'engine_build', "
                 "r.engine_build, 'seed', r.seed, 'sampler', r.sampler, 'plan_id', r.plan_id, 'context_mode', "
                 "r.context_mode, 'reasoning_effort', r.reasoning_effort, 'stop_reason', r.stop_reason, "
                 "'prompt_tokens', r.prompt_tokens, 'output_tokens', r.output_tokens, 'reused_tokens', "
                 "r.reused_tokens, 'timings', r.timings, 'error', r.error, 'trace_path', r.trace_path, "
                 "'frame_count', r.frame_count, 'created_at', r.created_at, 'model_id', r.model_id, 'source', r.source, "
                 "'session_of', r.session_of, 'round', r.round, "
                 "'session_runs', (SELECT count(*) FROM runs x WHERE r.session_of IS NOT NULL AND x.session_of = r.session_of), "
                 "'message_id', (SELECT m.id FROM messages m WHERE m.run_id = r.id LIMIT 1), "
                 "'replays', (SELECT coalesce(json_agg(x.id ORDER BY x.id), '[]'::json) FROM runs x WHERE "
                 "x.replay_of = r.id), "
                 "'aggregates', (SELECT json_build_object('loop_stats', a.loop_stats, 'throughput_breakdown', "
                 "a.throughput_breakdown, 'computed_at', a.computed_at) FROM run_aggregates a WHERE a.run_id = r.id)"
                 ")::text FROM runs r WHERE r.id = $1::bigint",
                 {std::to_string(*id)}, "no run " + sid);
      },
      {Get});

  app.registerHandler(
      "/api/runs/{id}/frames",
      [&ctx](const HttpRequestPtr& req, Callback&& cb, const std::string& sid) {
        const auto id = path_id(sid, cb);
        if (!id) return;
        std::optional<std::int64_t> start, count;
        try {
          start = int_param(req, "start");
          count = int_param(req, "count");
        } catch (const std::invalid_argument& e) {
          cb(json_error(drogon::k400BadRequest, "bad_request", e.what()));
          return;
        }
        run_blocking(ctx, [&ctx, cb = std::move(cb), id = *id, sid, start, count] {
          try {
            const auto r = worker_db(ctx.config.db_conninfo)
                               .exec("SELECT trace_path FROM runs WHERE id = $1", Params{std::to_string(id)});
            if (r.rows() == 0) {
              cb(json_error(drogon::k404NotFound, "not_found", "no run " + sid));
              return;
            }
            const auto path = r.get(0, 0);
            if (!path || !std::filesystem::exists(*path)) {
              cb(json_error(drogon::k404NotFound, "no_trace", "run " + sid + " has no trace file"));
              return;
            }
            const auto idx = an::index_trace(*path);
            constexpr std::int64_t kMax = 16384;  // 32 MiB per response
            const std::int64_t s = std::clamp<std::int64_t>(start.value_or(0), 0, idx.frame_count);
            const std::int64_t n = std::clamp<std::int64_t>(count.value_or(kMax), 0, std::min(kMax, idx.frame_count - s));
            auto resp = drogon::HttpResponse::newHttpResponse();
            resp->setContentTypeString("application/octet-stream");
            resp->addHeader("X-Frame-Size", std::to_string(an::kFrameSize));
            resp->addHeader("X-Frame-Start", std::to_string(s));
            resp->addHeader("X-Frame-Count", std::to_string(n));
            resp->addHeader("X-Frame-Total", std::to_string(idx.frame_count));
            std::string body = an::read_frame_bytes(idx, s, n);
            // The frames' own version (bytes 4-5 of each frame; one model per
            // run): 1 for Inkling, 2 for Qwen4. The trace header stays 1.
            int version = 1;
            if (body.size() >= 6)
              version = static_cast<unsigned char>(body[4]) | (static_cast<unsigned char>(body[5]) << 8);
            resp->addHeader("X-Frame-Version", std::to_string(version));
            resp->setBody(std::move(body));
            cb(resp);
          } catch (const std::exception& e) {
            cb(exception_response(e));
          }
        });
      },
      {Get});

  app.registerHandler(
      "/api/runs/{id}/replay",
      [&ctx](const HttpRequestPtr&, Callback&& cb, const std::string& sid) {
        const auto id = path_id(sid, cb);
        if (!id) return;
        if (!ctx.serving) {
          cb(json_error(drogon::k503ServiceUnavailable, "unavailable", "generation is not enabled"));
          return;
        }
        auto scb = std::make_shared<Callback>(std::move(cb));
        ctx.serving->queue->submit(std::make_shared<ReplayJob>(*ctx.serving, *id, [scb](const json::Value& r) {
          if (r.at("ok").as_bool()) {
            (*scb)(json_response(r));
            return;
          }
          const auto& code = r.at("code").as_string();
          const auto status = code == "not_found"                                   ? drogon::k404NotFound
                               : code == "not_replayable" || code == "mode_mismatch" ? drogon::k409Conflict
                               : code == "cancelled"                                 ? drogon::k409Conflict
                               : code == kErrConnect || code == kErrDisconnected     ? drogon::k503ServiceUnavailable
                                                                                     : drogon::k500InternalServerError;
          (*scb)(json_error(status, code, r.at("message").as_string()));
        }));
      },
      {Post});

  app.registerHandler(
      "/api/analytics/experts",
      [&ctx](const HttpRequestPtr& req, Callback&& cb) {
        analytics_route(ctx, req, std::move(cb), "expert_hist", &an::merge_expert_hist);
      },
      {Get});
  app.registerHandler(
      "/api/analytics/loop",
      [&ctx](const HttpRequestPtr& req, Callback&& cb) {
        analytics_route(ctx, req, std::move(cb), "loop_stats", &an::merge_loop_stats);
      },
      {Get});
  app.registerHandler(
      "/api/analytics/throughput",
      [&ctx](const HttpRequestPtr& req, Callback&& cb) {
        analytics_route(ctx, req, std::move(cb), "throughput_breakdown", &an::merge_throughput);
      },
      {Get});

  app.registerHandler(
      "/api/analytics/coactivation",
      [&ctx](const HttpRequestPtr& req, Callback&& cb) {
        auto f = run_filter(ctx, req, cb, 50);
        if (!f) return;
        std::optional<std::int64_t> visit, layer, pass, top;
        try {
          visit = int_param(req, "visit");
          layer = int_param(req, "layer");
          pass = int_param(req, "pass");
          top = int_param(req, "top");
        } catch (const std::invalid_argument& e) {
          cb(json_error(drogon::k400BadRequest, "bad_request", e.what()));
          return;
        }
        // Inkling: 48 visits (layers 6-17 run three passes); Qwen4: 40, one per layer.
        const bool loop = f->model.empty() || f->model == "inkling-2-mini";
        const std::int64_t visits = loop ? 48 : 40;
        if (!visit && layer) {
          const auto l = *layer, p = pass.value_or(0);
          if (!loop) {
            if (l >= 0 && l < visits && p == 0) visit = l;
          } else if (l >= 0 && l < 6 && p == 0) {  // layer 0-23; pass 1-3 for the looped layers 6-17
            visit = l;
          } else if (l >= 6 && l < 18 && p >= 1 && p <= 3) {
            visit = 6 + (p - 1) * 12 + (l - 6);
          } else if (l >= 18 && l < 24 && p == 0) {
            visit = 42 + (l - 18);
          }
        }
        if (!visit || *visit < 0 || *visit >= visits) {
          cb(json_error(drogon::k400BadRequest, "bad_request",
                        loop ? "give visit (0-47), or layer (0-23) with pass (1-3 for layers 6-17, else 0)"
                             : "give visit (0-39) or layer (0-39)"));
          return;
        }
        run_blocking(ctx, [&ctx, cb = std::move(cb), f = *f, visit = *visit, top = top.value_or(200)] {
          try {
            const auto r = worker_db(ctx.config.db_conninfo)
                               .exec(std::string("SELECT r.trace_path FROM runs r LEFT JOIN chats c ON c.id = r.chat_id "
                                                 "WHERE r.trace_path IS NOT NULL AND ") +
                                         kRunWhere + " ORDER BY r.id DESC LIMIT $7::int",
                                     filter_params(f));
            std::vector<std::filesystem::path> traces;
            for (int i = 0; i < r.rows(); ++i) traces.emplace_back(r.at(i, 0));
            json::Value out = an::coactivation(traces, static_cast<int>(visit), static_cast<int>(top));
            out.set("filter", filter_json(f));
            cb(json_response(out));
          } catch (const std::exception& e) {
            cb(exception_response(e));
          }
        });
      },
      {Get});

  app.registerHandler(
      "/api/live",
      [&ctx](const HttpRequestPtr&, Callback&& cb) {
        if (!ctx.live) {
          cb(json_error(drogon::k503ServiceUnavailable, "unavailable", "live telemetry is not enabled"));
          return;
        }
        cb(sse_response([&ctx](std::shared_ptr<SseStream> s) {
          s->send("stats", ctx.live->last_stats());
          auto id = std::make_shared<int>(0);
          *id = ctx.live->subscribe([&ctx, id, s](const std::string& event, const json::Value& data) mutable {
            // Holds the stream until the client goes away.
            if (!s || !s->send(event, data)) {
              if (s) s->close();
              s.reset();
              // Unsubscribing from inside the callback is safe: the feed
              // calls a copy of the subscriber list.
              ctx.live->unsubscribe(*id);
            }
          });
        }));
      },
      {Get});
}

}  // namespace doli::server
