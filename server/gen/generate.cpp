#include "gen/generate.h"

#include <filesystem>
#include <mutex>
#include <random>

namespace doli::server {

namespace {

using Params = std::vector<std::optional<std::string>>;

double ms_since(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}
std::optional<std::string> opt(const std::string& s) {
  return s.empty() ? std::nullopt : std::optional<std::string>(s);
}
std::optional<std::string> opt_id(std::int64_t id) {
  return id > 0 ? std::optional<std::string>(std::to_string(id)) : std::nullopt;
}

}  // namespace

std::int32_t random_seed() {
  static std::mt19937 rng{std::random_device{}()};
  static std::mutex mu;
  std::lock_guard lock(mu);
  return static_cast<std::int32_t>(rng() & 0x7FFFFFFF);
}


// Runs one generate to its end, feeding the parser; checks `cancelled` every 20 ms.
GenOutcome run_generate(const std::shared_ptr<EngineClient>& client, json::Value gen, StructuredOutput& parser,
                        const std::function<bool()>& cancelled, const std::function<void(const json::Value&)>& started,
                        const std::function<void()>& first_token, std::chrono::steady_clock::time_point t_start) {
  GenOutcome o;
  EngineStream es(client);
  gen.set("events", "structured");  // the engine's chat module splits the output (qwen4_spec 9.2)
  es.start(gen);
  bool first = true;
  for (;;) {
    if (cancelled()) es.cancel();
    auto m = es.next(std::chrono::milliseconds(20));
    if (!m) {
      if (es.finished()) break;
      continue;
    }
    const std::string& type = m->at("type").as_string();
    if (type == "started") {
      if (const auto* p = m->find("prompt_tokens"); p && p->is_number()) o.prompt_tokens = p->as_int();
      if (started) started(*m);
    } else if (type == "delta") {
      if (first) {
        first = false;
        o.ttft_ms = ms_since(t_start);
        if (first_token) first_token();
      }
      parser.delta(*m);
    } else if (type == "done") {
      o.done = *m;
      parser.done(*m);
      break;
    } else if (type == "error") {
      o.error = *m;
      break;
    }
  }
  return o;
}


std::int64_t insert_run(db::PgConnection& db, std::optional<std::int64_t> chat, const RunRecord& r) {
  const auto res = db.exec(
      "INSERT INTO runs (chat_id, prompt_version_id, engine_run_id, engine_build, seed, sampler, plan_id, "
      "context_mode, stop_reason, prompt_tokens, output_tokens, timings, trace_path, kind, reused_tokens, "
      "reasoning_effort, error, turn_of, round, prompt_versions, model_id, source, session_of) VALUES ($1, $2, $3, $4, "
      "$5, $6::jsonb, $7, $8, $9, $10, $11, $12::jsonb, $13, $14, $15, $16, $17, $18, $19, $20::jsonb, $21, $22, $23) "
      "RETURNING id",
      Params{chat ? std::optional<std::string>(std::to_string(*chat)) : std::nullopt,
             r.prompt_version_id ? std::optional<std::string>(std::to_string(*r.prompt_version_id)) : std::nullopt,
             r.engine_run_id, r.engine_build, std::to_string(r.seed), json::dump(r.sampler), r.plan_id, r.mode,
             r.stop_reason, std::to_string(r.prompt_tokens), std::to_string(r.output_tokens), json::dump(r.timings),
             r.trace_path, r.kind, std::to_string(r.reused), r.effort, r.error, opt_id(r.turn_of),
             r.round > 0 ? std::optional<std::string>(std::to_string(r.round)) : std::nullopt,
             json::dump(r.prompt_versions), opt(r.model_id), r.source,
             r.session_of ? std::optional<std::string>(std::to_string(*r.session_of)) : std::nullopt});
  const auto id = std::stoll(res.at(0, 0));
  // The first run of an agent session is its own session.
  if (r.source == "api" && !r.session_of)
    db.exec("UPDATE runs SET session_of = id WHERE id = $1", Params{std::to_string(id)});
  return id;
}


// The engine run record and trace of a `done`.
void engine_record(const json::Value& done, const std::string& runs_dir, RunRecord& r) {
  if (done.is_null()) return;
  if (const auto* rid = done.find("run_id"); rid && rid->is_string()) {
    r.engine_run_id = rid->as_string();
    const auto p = std::filesystem::path(runs_dir) / rid->as_string() / "frames.trace";
    if (std::filesystem::exists(p)) r.trace_path = p.string();
  }
}


}  // namespace doli::server
