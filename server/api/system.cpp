#include "api/system.h"

#include <drogon/HttpAppFramework.h>
#include <unistd.h>

#include "common/build_info.h"
#include "common/log.h"
#include "gen/control_jobs.h"
#include "gen/queue.h"
#include "store/retention.h"
#include "store/settings.h"
#include "supervisor/supervisor.h"
#include "telemetry/devices.h"
#include "telemetry/live.h"

namespace doli::server {

namespace {

using drogon::HttpRequestPtr;

drogon::HttpResponsePtr outcome_response(const json::Value& r) {
  if (r.at("ok").as_bool()) return json_response(r);
  const std::string code = r.at("code").as_string();
  const auto status = code == "bad_request"                               ? drogon::k400BadRequest
                      : code == "not_found"                               ? drogon::k404NotFound
                      : code == "cancelled"                               ? drogon::k409Conflict
                      : code == kErrConnect || code == kErrDisconnected   ? drogon::k503ServiceUnavailable
                                                                          : drogon::k500InternalServerError;
  return json_error(status, code, r.at("message").as_string());
}

json::Value server_info(const AppContext& ctx) {
  const auto& bi = build_info();
  json::Value s = json::Object{};
  s.set("version", std::string(bi.version));
  s.set("git_revision", std::string(bi.git_revision));
  s.set("pid", static_cast<std::int64_t>(::getpid()));
  s.set("uptime_s", std::chrono::duration<double>(std::chrono::steady_clock::now() - ctx.started_at).count());
  s.set("host", ctx.config.host);
  s.set("port", ctx.config.port);
  return s;
}

}  // namespace

void register_system_routes(AppContext& ctx) {
  auto& app = drogon::app();
  using drogon::Get;
  using drogon::Post;
  using drogon::Put;

  app.registerHandler(
      "/api/system",
      [&ctx](const HttpRequestPtr&, Callback&& cb) {
        run_blocking(ctx, [&ctx, cb = std::move(cb)] {
          json::Value out = json::Object{};
          out.set("server", server_info(ctx));
          out.set("engines", ctx.supervisor ? ctx.supervisor->status_json() : json::Value(json::Object{}));
          // The LLM engine's own status: mode, KV precision, placement plan.
          json::Value llm;
          if (EngineProcess* p = ctx.supervisor ? ctx.supervisor->get("llm") : nullptr) {
            if (auto c = p->client()) {
              try {
                json::Value st = c->call(json::Value(json::Object{{"type", "status"}}), std::chrono::seconds(2));
                json::Value clean = json::Object{};
                for (const auto& [k, v] : st.as_object())
                  if (k != "type" && k != "id") clean.set(k, v);
                llm = clean;
              } catch (const EngineError& e) {
                llm = json::Object{};
                llm.set("error", e.what());
              }
            }
          }
          out.set("llm", llm);
          out.set("devices", ctx.devices ? ctx.devices->read_json() : json::Value(json::Array{}));
          if (ctx.retention) {
            if (auto st = ctx.retention->storage(); !st.is_null()) out.set("storage", std::move(st));
          }
          if (ctx.devices && !ctx.devices->available()) out.set("devices_error", ctx.devices->error());
          if (ctx.serving) out.set("queue", ctx.serving->queue->snapshot());
          if (ctx.live) out.set("live", ctx.live->last_stats());
          // The mode the engine runs in: agent requests (api.context_mode)
          // switch it up without changing the chats' default (settings).
          if (ctx.settings) out.set("context_mode", ctx.settings->get().at("context_mode"));
          if (llm.is_object())
            if (const auto* lm = llm.find("mode"); lm && lm->is_string() && !lm->as_string().empty())
              out.set("context_mode", *lm);
          // The served model (qwen4_spec 4, 11): what the interface shows or
          // hides, and a ready-made VS Code entry (qwen4_spec 9.3).
          if (ctx.serving) {
            const ModelInfo m = current_model(*ctx.serving);
            json::Value mj = m.to_json();
            // Agent requests run in the API mode (this engine's largest when it lacks it).
            std::string mode = m.modes.empty() ? m.default_mode : m.modes.back().name;
            std::int64_t max_output = 8192;
            std::string effort;
            if (ctx.settings) {
              const json::Value st = ctx.settings->get();
              if (m.has_mode(st.at("api").at("context_mode").as_string())) mode = st.at("api").at("context_mode").as_string();
              max_output = st.at("api").at("max_tokens").as_int();
              if (const auto* e = st.at("api").find("reasoning_effort"); e && e->is_string()) effort = e->as_string();
            }
            mj.set("vscode_entry", m.vscode_entry(mode, ctx.config.port, max_output, effort));
            json::Value others = json::Array{};
            for (const auto& p : ctx.config.profiles) {
              json::Value o = json::Object{};
              o.set("id", p.id);
              o.set("label", p.label);
              others.push_back(o);
            }
            mj.set("profiles", others);
            out.set("model", mj);
          }
          cb(json_response(out));
        });
      },
      {Get});

  app.registerHandler(
      "/api/system/engine/restart",
      [&ctx](const HttpRequestPtr& req, Callback&& cb) {
        auto body = json_body(req, cb);
        if (!body) return;
        std::string role = "llm";
        bool now = false;
        if (const auto* r = body->find("role")) {
          if (!r->is_string() || (r->as_string() != "llm" && r->as_string() != "aux")) {
            cb(json_error(drogon::k400BadRequest, "bad_request", "role: llm or aux"));
            return;
          }
          role = r->as_string();
        }
        if (const auto* n = body->find("now")) {
          if (!n->is_bool()) {
            cb(json_error(drogon::k400BadRequest, "bad_request", "now: true or false"));
            return;
          }
          now = n->as_bool();
        }
        EngineProcess* p = ctx.supervisor ? ctx.supervisor->get(role) : nullptr;
        if (!p) {
          cb(json_error(drogon::k503ServiceUnavailable, "unavailable", "no supervisor"));
          return;
        }
        if (role == "aux" || now || !ctx.serving) {
          // Immediate: a running generation ends with engine_disconnected.
          p->restart();
          if (ctx.serving && role == "llm") ctx.serving->tokens.clear();
          run_blocking(ctx, [&ctx, p, cb = std::move(cb), role] {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            const auto& rc = role == "llm" ? ctx.config.engines.llm : ctx.config.engines.aux;
            const bool ready = p->wait_ready(rc.startup_timeout + std::chrono::seconds(5));
            const auto st = p->status();
            json::Value out = st.to_json();
            out.set("ok", ready);
            cb(json_response(out, ready ? drogon::k200OK : drogon::k503ServiceUnavailable));
          });
          return;
        }
        auto scb = std::make_shared<Callback>(std::move(cb));
        ctx.serving->queue->submit(std::make_shared<RestartJob>(
            *ctx.serving, "requested over HTTP", [scb](const json::Value& r) { (*scb)(outcome_response(r)); }));
      },
      {Post});

  app.registerHandler(
      "/api/system/context-mode",
      [&ctx](const HttpRequestPtr& req, Callback&& cb) {
        auto body = json_body(req, cb);
        if (!body) return;
        const auto* m = body->find("mode");
        const ModelProfile& prof = ctx.settings ? ctx.settings->profile() : ctx.config.profile();
        if (!m || !m->is_string() || !prof.has_mode(m->as_string())) {
          std::string names;
          for (const auto& x : prof.modes) names += (names.empty() ? "" : ", ") + x;
          cb(json_error(drogon::k400BadRequest, "bad_request", "mode: one of " + names + " (" + prof.id + ")"));
          return;
        }
        json::Value drafter;
        if (const auto* d = body->find("drafter")) {
          if (!d->is_bool() && !d->is_null()) {
            cb(json_error(drogon::k400BadRequest, "bad_request", "drafter: true, false or null"));
            return;
          }
          drafter = *d;
        }
        if (!ctx.serving) {
          cb(json_error(drogon::k503ServiceUnavailable, "unavailable", "generation is not enabled"));
          return;
        }
        auto scb = std::make_shared<Callback>(std::move(cb));
        ctx.serving->queue->submit(std::make_shared<ModeJob>(
            *ctx.serving, m->as_string(), drafter, [scb](const json::Value& r) { (*scb)(outcome_response(r)); }));
      },
      {Post});

  app.registerHandler(
      "/api/settings",
      [&ctx](const HttpRequestPtr&, Callback&& cb) { cb(json_response(settings::public_view(ctx.settings->get()))); },
      {Get});

  app.registerHandler(
      "/api/settings",
      [&ctx](const HttpRequestPtr& req, Callback&& cb) {
        auto body = json_body(req, cb);
        if (!body) return;
        try {
          ctx.settings->check(*body);  // validate before any work
        } catch (const SettingsError& e) {
          cb(json_error(drogon::k400BadRequest, "bad_request", e.what()));
          return;
        }
        run_blocking(ctx, [&ctx, cb = std::move(cb), patch = *body] {
          json::Value before, after;
          try {
            before = ctx.settings->get();
            after = ctx.settings->update(patch);
          } catch (const SettingsError& e) {
            cb(json_error(drogon::k400BadRequest, "bad_request", e.what()));
            return;
          } catch (const std::exception& e) {
            cb(json_error(drogon::k500InternalServerError, "database", e.what()));
            return;
          }
          // Apply what changed.
          json::Value applied = json::Array{};
          auto changed = [&](const char* a, const char* b = nullptr) {
            const json::Value& x = b ? before.at(a).at(b) : before.at(a);
            const json::Value& y = b ? after.at(a).at(b) : after.at(a);
            return json::dump(x) != json::dump(y);
          };
          if (ctx.live && changed("telemetry", "live_fps")) {
            ctx.live->set_fps(static_cast<int>(after.at("telemetry").at("live_fps").as_int()));
            applied.push_back("live_fps");
          }
          if (ctx.serving) {
            auto log_outcome = [](const char* what) {
              return [what](const json::Value& r) {
                if (!r.at("ok").as_bool()) log::warn("settings: {} failed: {}", what, r.at("message").as_string());
              };
            };
            if (changed("context_mode") || changed("drafter")) {
              const auto job = ctx.serving->queue->submit(std::make_shared<ModeJob>(
                  *ctx.serving, after.at("context_mode").as_string(), after.at("drafter"), log_outcome("mode switch")));
              json::Value a = json::Object{};
              a.set("set_mode_job", job);
              applied.push_back(a);
            } else if (changed("telemetry", "tier_b_every") || changed("kv_precision")) {
              const auto job = ctx.serving->queue->submit(std::make_shared<RestartJob>(
                  *ctx.serving, changed("kv_precision") ? "kv_precision changed" : "telemetry.tier_b_every changed",
                  log_outcome("restart")));
              json::Value a = json::Object{};
              a.set("restart_job", job);
              applied.push_back(a);
            }
          }
          json::Value out = settings::public_view(after);
          out.set("applied", applied);
          cb(json_response(out));
        });
      },
      {Put});

  app.registerHandler(
      "/api/prompts",
      [&ctx](const HttpRequestPtr& req, Callback&& cb) {
        const auto name = req->getParameter("name");
        sql_json(ctx, std::move(cb),
                 "SELECT json_build_object('prompts', coalesce(json_agg(json_build_object('id', p.id, 'name', p.name, "
                 "'body', p.body, 'active', p.active, 'note', p.note, 'profile', p.profile, 'created_at', p.created_at, "
                 "'runs', "
                 "(SELECT count(*) FROM runs r WHERE r.prompt_version_id = p.id)) ORDER BY p.name, p.id DESC), "
                 "'[]'::json))::text FROM prompt_versions p WHERE $1 = '' OR p.name = $1",
                 {name});
      },
      {Get});

  app.registerHandler(
      "/api/prompts",
      [&ctx](const HttpRequestPtr& req, Callback&& cb) {
        auto body = json_body(req, cb);
        if (!body) return;
        const auto* name = body->find("name");
        const auto* text = body->find("body");
        const auto* note = body->find("note");
        const auto* act = body->find("activate");
        const auto* prof = body->find("profile");  // null or absent: every model
        for (const auto& [k, v] : body->as_object()) {
          if (k != "name" && k != "body" && k != "note" && k != "activate" && k != "profile") {
            cb(json_error(drogon::k400BadRequest, "bad_request", k + ": unknown field"));
            return;
          }
        }
        if (!name || !name->is_string() || name->as_string().empty() || name->as_string().size() > 100 || !text ||
            !text->is_string() || (note && !note->is_string()) || (act && !act->is_bool())) {
          cb(json_error(drogon::k400BadRequest, "bad_request",
                        "expected {name: non-empty string, body: string, note?: string, activate?: bool, "
                        "profile?: model profile id or null}"));
          return;
        }
        if (prof && !prof->is_null() && (!prof->is_string() || !ctx.config.find_profile(prof->as_string()))) {
          cb(json_error(drogon::k400BadRequest, "bad_request", "profile: a model profile id or null"));
          return;
        }
        const std::optional<std::string> profile =
            prof && prof->is_string() ? std::optional<std::string>(prof->as_string()) : std::nullopt;
        if (name->as_string() == "tools") {
          // {tool name: description}, over the built-in descriptions (agent/policy.h).
          bool ok = false;
          try {
            const auto d = json::parse(text->as_string());
            ok = d.is_object();
            for (const auto& [k, v] : ok ? d.as_object() : json::Object{}) ok = ok && v.is_string();
          } catch (const std::exception&) {
          }
          if (!ok) {
            cb(json_error(drogon::k400BadRequest, "bad_request",
                          "a 'tools' prompt body is a JSON object of tool name to description"));
            return;
          }
        }
        const bool activate = act && act->as_bool();
        sql_json(ctx, std::move(cb),
                 "WITH off AS (UPDATE prompt_versions SET active = false WHERE $4::boolean AND name = $1 AND active "
                 "AND profile IS NOT DISTINCT FROM $5 RETURNING id), p AS (INSERT INTO prompt_versions (name, body, "
                 "note, active, profile) SELECT $1, $2, $3, $4::boolean, $5 FROM (SELECT count(*) FROM off) x "
                 "RETURNING *) SELECT json_build_object('id', p.id, 'name', p.name, 'body', p.body, 'active', p.active, "
                 "'note', p.note, 'profile', p.profile, 'created_at', p.created_at)::text FROM p",
                 {name->as_string(), text->as_string(), note ? note->as_string() : std::string(),
                  activate ? "true" : "false", profile},
                 {}, drogon::k201Created);
      },
      {Post});

  app.registerHandler(
      "/api/prompts/{id}/activate",
      [&ctx](const HttpRequestPtr&, Callback&& cb, const std::string& sid) {
        const auto id = path_id(sid, cb);
        if (!id) return;
        sql_json(ctx, std::move(cb),
                 "WITH target AS (SELECT id, name, profile FROM prompt_versions WHERE id = $1::bigint), "
                 "off AS (UPDATE prompt_versions p SET active = false FROM target t WHERE p.name = t.name AND p.active "
                 "AND p.profile IS NOT DISTINCT FROM t.profile AND p.id <> t.id RETURNING p.id), "
                 "p AS (UPDATE prompt_versions p SET active = true FROM target t, (SELECT count(*) FROM off) x "
                 "WHERE p.id = t.id RETURNING p.*) "
                 "SELECT json_build_object('id', p.id, 'name', p.name, 'body', p.body, 'active', p.active, 'note', "
                 "p.note, 'profile', p.profile, 'created_at', p.created_at)::text FROM p",
                 {std::to_string(*id)}, "no prompt version " + sid);
      },
      {Post});
}

}  // namespace doli::server
