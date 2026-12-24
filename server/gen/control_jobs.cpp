#include "gen/control_jobs.h"

#include <filesystem>
#include <fstream>
#include <sstream>

#include "common/log.h"
#include "db/pg.h"
#include "gen/worker_db.h"
#include "store/settings.h"
#include "supervisor/supervisor.h"
#include "telemetry/aggregator.h"

namespace doli::server {

namespace {
using Params = std::vector<std::optional<std::string>>;
using Clock = std::chrono::steady_clock;

json::Value obj(std::initializer_list<std::pair<const char*, json::Value>> kv) {
  json::Value v = json::Object{};
  for (const auto& [k, x] : kv) v.set(k, x);
  return v;
}
}  // namespace

json::Value job_failure(const std::string& code, const std::string& message) {
  return obj({{"ok", false}, {"code", code}, {"message", message}});
}

// --- ModeJob ---------------------------------------------------------------------------

ModeJob::ModeJob(Serving& s, std::string mode, json::Value drafter, JobCallback cb)
    : s_(s), mode_(std::move(mode)), drafter_(std::move(drafter)), cb_(std::move(cb)) {}

json::Value ModeJob::describe() const { return obj({{"mode", mode_}}); }

void ModeJob::dropped() { cb_(job_failure("cancelled", "the mode switch was cancelled before it ran")); }

void ModeJob::run() {
  try {
    auto st = wait_for_llm(s_, s_.config.engines.llm.startup_timeout, [this] { return cancelled(); }, nullptr);
    if (!st) {
      dropped();
      return;
    }
    if (!st->model->has_mode(mode_)) {
      cb_(job_failure("bad_request", "mode " + mode_ + " is not offered by " + st->model->id));
      return;
    }
    json::Value req = obj({{"type", "set_mode"}, {"mode", mode_}});
    if (!drafter_.is_null()) req.set("drafter", drafter_);
    const auto t0 = Clock::now();
    json::Value r = st->client->call(req, std::chrono::minutes(5));
    s_.tokens.clear();  // the engine dropped its session
    json::Value patch = obj({{"context_mode", mode_}});
    if (!drafter_.is_null()) patch.set("drafter", drafter_);
    s_.settings->update(patch);
    r.set("ok", true);
    r.set("switch_ms", std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    r.set("type", json::Value());
    json::Value out = json::Object{};
    for (const auto& [k, v] : r.as_object())
      if (k != "type" && k != "id") out.set(k, v);
    log::info("engine: context mode {} ({} s)", mode_, out.find("load_s") ? out.at("load_s").as_double() : 0.0);
    cb_(out);
  } catch (const EngineError& e) {
    cb_(job_failure(e.code(), e.what()));
  } catch (const std::exception& e) {
    cb_(job_failure("internal", e.what()));
  }
}

// --- RestartJob ------------------------------------------------------------------------

RestartJob::RestartJob(Serving& s, std::string reason, JobCallback cb)
    : s_(s), reason_(std::move(reason)), cb_(std::move(cb)) {}

json::Value RestartJob::describe() const { return obj({{"reason", reason_}}); }

void RestartJob::dropped() { cb_(job_failure("cancelled", "the restart was cancelled before it ran")); }

void RestartJob::run() {
  EngineProcess* p = s_.supervisor ? s_.supervisor->get("llm") : nullptr;
  if (!p || !s_.config.engines.llm.enabled) {
    cb_(job_failure(kErrConnect, "the LLM engine is disabled"));
    return;
  }
  log::info("engine: restarting llm ({})", reason_);
  const auto t0 = Clock::now();
  p->restart();
  s_.tokens.clear();
  // restart() returns at once; wait for the new process.
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  const bool ready = p->wait_ready(s_.config.engines.llm.startup_timeout + std::chrono::seconds(5));
  const auto st = p->status();
  if (!ready) {
    cb_(job_failure(kErrConnect, "the LLM engine did not come back: " +
                                     (st.last_error.empty() ? st.last_exit : st.last_error)));
    return;
  }
  cb_(obj({{"ok", true},
           {"state", to_string(st.state)},
           {"pid", static_cast<std::int64_t>(st.pid)},
           {"restart_ms", std::chrono::duration<double, std::milli>(Clock::now() - t0).count()}}));
}

// --- ReplayJob ---------------------------------------------------------------------------

ReplayJob::ReplayJob(Serving& s, std::int64_t run_id, JobCallback cb)
    : s_(s), run_id_(run_id), cb_(std::move(cb)) {}

json::Value ReplayJob::describe() const { return obj({{"run_id", run_id_}}); }

void ReplayJob::dropped() { cb_(job_failure("cancelled", "the replay was cancelled before it ran")); }

void ReplayJob::run() {
  try {
    replay();
  } catch (const EngineError& e) {
    cb_(job_failure(e.code(), e.what()));
  } catch (const db::PgError& e) {
    cb_(job_failure("database", e.what()));
  } catch (const std::exception& e) {
    cb_(job_failure("internal", e.what()));
  }
}

void ReplayJob::replay() {
  auto& db = worker_db(s_.config.db_conninfo);
  const auto row = db.exec("SELECT engine_run_id, chat_id, context_mode, coalesce(model_id, '') FROM runs WHERE id = $1",
                           Params{std::to_string(run_id_)});
  if (row.rows() == 0) {
    cb_(job_failure("not_found", "no run " + std::to_string(run_id_)));
    return;
  }
  // A run replays only under the model that produced it: its tokens are that model's.
  if (const std::string m = row.at(0, 3); !m.empty() && m != s_.config.model) {
    cb_(job_failure("not_replayable", "the run was produced by " + m + "; the server now serves " + s_.config.model));
    return;
  }
  const auto engine_run = row.get(0, 0);
  if (!engine_run) {
    cb_(job_failure("not_replayable", "the run has no engine record"));
    return;
  }
  const auto rec_path = std::filesystem::path(s_.config.engines.runs_dir) / *engine_run / "run.json";
  std::ifstream f(rec_path);
  if (!f) {
    cb_(job_failure("not_replayable", "the run record " + rec_path.string() + " is missing"));
    return;
  }
  std::stringstream ss;
  ss << f.rdbuf();
  const json::Value rec = json::parse(ss.str());
  if (const auto* im = rec.find("images"); im && im->is_array()) {
    cb_(job_failure("not_replayable", "runs with images cannot be replayed from their record"));
    return;
  }
  const auto& prompt = rec.at("prompt_tokens");
  const auto& original = rec.at("output_tokens").as_array();
  const std::int64_t reused = rec.find("reused") ? rec.at("reused").as_int() : 0;

  auto st = wait_for_llm(s_, s_.config.engines.llm.startup_timeout, [this] { return cancelled(); }, nullptr);
  if (!st) {
    dropped();
    return;
  }
  const std::string rec_mode = rec.find("mode") ? rec.at("mode").as_string() : st->mode;
  if (rec_mode != st->mode) {
    cb_(job_failure("mode_mismatch", "the run used the " + rec_mode + " context; the engine runs " + st->mode +
                                         ". Switch the mode first."));
    return;
  }
  json::Value gen = obj({{"type", "generate"},
                         {"prompt", prompt},
                         {"sampling", rec.at("sampling")},
                         {"max_tokens", static_cast<std::int64_t>(std::max<std::size_t>(original.size(), 1))},
                         {"reuse_prefix", false}});
  EngineStream es(st->client);
  es.start(gen);
  json::Value done, error;
  for (;;) {
    if (cancelled()) es.cancel();
    auto m = es.next(std::chrono::milliseconds(50));
    if (!m) {
      if (es.finished()) break;
      continue;
    }
    const auto& type = m->at("type").as_string();
    if (type == "done") {
      done = *m;
      break;
    }
    if (type == "error") {
      error = *m;
      break;
    }
  }
  if (done.is_null()) {
    cb_(error.is_null() ? job_failure(kErrDisconnected, "the engine stream ended")
                        : job_failure(error.at("code").as_string(), error.at("message").as_string()));
    return;
  }
  const auto& out = done.at("output").as_array();
  std::int64_t first_mismatch = -1;
  const std::size_t n = std::min(out.size(), original.size());
  for (std::size_t i = 0; i < n; ++i) {
    if (out[i].as_int() != original[i].as_int()) {
      first_mismatch = static_cast<std::int64_t>(i);
      break;
    }
  }
  if (first_mismatch < 0 && out.size() != original.size()) first_mismatch = static_cast<std::int64_t>(n);
  const bool match = first_mismatch < 0;

  std::optional<std::string> new_engine_run, trace;
  if (const auto* rid = done.find("run_id"); rid && rid->is_string()) {
    new_engine_run = rid->as_string();
    const auto p = std::filesystem::path(s_.config.engines.runs_dir) / rid->as_string() / "frames.trace";
    if (std::filesystem::exists(p)) trace = p.string();
  }
  json::Value timings = done.at("timings");
  json::Value result = obj({{"match", match},
                            {"first_mismatch", first_mismatch < 0 ? json::Value() : json::Value(first_mismatch)},
                            {"original_tokens", static_cast<std::int64_t>(original.size())},
                            {"replay_tokens", static_cast<std::int64_t>(out.size())},
                            {"exact_expected", reused == 0},
                            {"stop_reason", done.at("stop_reason")}});
  timings.set("replay", result);
  const auto seed = rec.at("sampling").find("seed");
  const auto ins = db.exec(
      "INSERT INTO runs (chat_id, engine_run_id, engine_build, seed, sampler, plan_id, context_mode, stop_reason, "
      "prompt_tokens, output_tokens, timings, trace_path, kind, replay_of, reused_tokens, model_id) "
      "VALUES (NULL, $1, $2, $3, $4::jsonb, $5, $6, $7, $8, $9, $10::jsonb, $11, 'replay', $12, 0, $13) RETURNING id",
      Params{new_engine_run, st->engine_build,
             seed ? std::optional<std::string>(std::to_string(seed->as_int())) : std::nullopt,
             json::dump(rec.at("sampling")), st->plan_id, st->mode, done.at("stop_reason").as_string(),
             std::to_string(done.at("prompt_tokens").as_int()), std::to_string(out.size()), json::dump(timings),
             trace, std::to_string(run_id_), st->model->id});
  const std::int64_t new_id = std::stoll(ins.at(0, 0));
  if (trace && s_.aggregator) s_.aggregator->enqueue(new_id, *trace, {});
  json::Value r = result;
  r.set("ok", true);
  r.set("run_id", new_id);
  r.set("replay_of", run_id_);
  r.set("timings", done.at("timings"));
  cb_(r);
}

}  // namespace doli::server
