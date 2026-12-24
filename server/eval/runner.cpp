#include "eval/runner.h"

#include <algorithm>
#include <future>
#include <map>
#include <set>
#include <stdexcept>

#include "common/log.h"
#include "gen/chat_turn.h"
#include "gen/model_info.h"
#include "gen/control_jobs.h"
#include "gen/queue.h"
#include "gen/serving.h"
#include "rag/ingest.h"
#include "store/settings.h"
#include "supervisor/engine_client.h"
#include "supervisor/supervisor.h"

namespace doli::server::eval {

namespace {

using Params = std::vector<std::optional<std::string>>;
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

constexpr auto kCaseTimeout = 20min;
constexpr auto kIndexTimeout = 30min;

// Collects a turn's events.
class Sink : public EventStream {
 public:
  bool send(const std::string& event, const json::Value& data) override {
    std::lock_guard lk(mu_);
    if (!closed_) events_.emplace_back(event, data);
    return true;
  }
  void close() override {
    std::lock_guard lk(mu_);
    closed_ = true;
    cv_.notify_all();
  }
  bool wait(std::chrono::milliseconds t) {
    std::unique_lock lk(mu_);
    return cv_.wait_for(lk, t, [this] { return closed_; });
  }
  std::vector<std::pair<std::string, json::Value>> events() {
    std::lock_guard lk(mu_);
    return events_;
  }

 private:
  std::mutex mu_;
  std::condition_variable cv_;
  bool closed_ = false;
  std::vector<std::pair<std::string, json::Value>> events_;
};

void rollback(db::PgConnection& c) {
  try {
    c.exec("ROLLBACK");
  } catch (...) {
  }
}

double mean(const std::vector<double>& v) {
  if (v.empty()) return -1;
  double s = 0;
  for (double x : v) s += x;
  return s / static_cast<double>(v.size());
}

json::Value num_or_null(double v) { return v < 0 ? json::Value() : json::Value(v); }

// Context length a mode name spells ("32k", "256k", "1m"), 0 if none.
std::int64_t mode_ctx(const std::string& m) {
  return ModelInfo::from_profile(ModelProfile{}).ctx_of(m);
}

}  // namespace

json::Value RunRequest::to_json() const {
  json::Value v = json::Object{};
  json::Value cats = json::Array{}, cs = json::Array{}, cfg = json::Array{};
  for (const auto& c : categories) cats.push_back(c);
  for (const auto& c : cases) cs.push_back(c);
  for (const auto& c : configs) cfg.push_back(c);
  v.set("categories", cats);
  v.set("cases", cs);
  v.set("configs", cfg);
  return v;
}

RunRequest parse_request(const json::Value& body, const EvalSet& set, const ModelProfile& model) {
  RunRequest r;
  if (!body.is_object()) throw std::invalid_argument("body: an object");
  std::set<std::string> cats, names;
  for (const auto& c : set.cases) {
    cats.insert(c.category);
    names.insert(c.name);
  }
  for (const auto& [k, v] : body.as_object()) {
    if (k == "categories" || k == "cases") {
      if (!v.is_array()) throw std::invalid_argument(k + ": an array of strings");
      for (const auto& x : v.as_array()) {
        if (!x.is_string()) throw std::invalid_argument(k + ": an array of strings");
        const auto& known = k == "categories" ? cats : names;
        if (!known.count(x.as_string())) throw std::invalid_argument(k + ": unknown " + x.as_string());
        (k == "categories" ? r.categories : r.cases).push_back(x.as_string());
      }
    } else if (k == "configs") {
      if (!v.is_array() || v.as_array().size() > 4) throw std::invalid_argument("configs: an array of at most 4");
      for (const auto& c : v.as_array()) {
        if (!c.is_object()) throw std::invalid_argument("configs: objects");
        for (const auto& [ck, cv] : c.as_object()) {
          auto listed = [](const std::vector<std::string>& values) {
            std::string out;
            for (const auto& x : values) out += (out.empty() ? "" : ", ") + x;
            return out;
          };
          if (ck == "kv_precision") {
            if (!cv.is_string() || std::find(model.kv.begin(), model.kv.end(), cv.as_string()) == model.kv.end())
              throw std::invalid_argument("configs.kv_precision: " + listed(model.kv) + " (" + model.id + ")");
          } else if (ck == "context_mode") {
            if (!cv.is_string() || !model.has_mode(cv.as_string()))
              throw std::invalid_argument("configs.context_mode: " + listed(model.modes) + " (" + model.id + ")");
          } else {
            throw std::invalid_argument("configs: unknown field " + ck);
          }
        }
        r.configs.push_back(c);
      }
    } else {
      throw std::invalid_argument("unknown field " + k);
    }
  }
  if (r.configs.empty()) r.configs.push_back(json::Object{});
  return r;
}

json::Value summarize(const std::vector<CaseResult>& results) {
  json::Value out = json::Object{};
  json::Value cats = json::Object{};
  std::map<std::string, std::pair<int, int>> by;
  int passed = 0;
  std::vector<double> precision, ttft, tps;
  int cites_cases = 0, cited = 0;
  std::int64_t calls = 0, errors = 0, violations = 0;
  for (const auto& r : results) {
    auto& b = by[r.category];
    b.second++;
    b.first += r.passed;
    passed += r.passed;
    if (r.has_cites_check) {
      ++cites_cases;
      cited += r.cited_expected;
    }
    if (r.citation_precision >= 0) precision.push_back(r.citation_precision);
    if (r.ttft_ms >= 0) ttft.push_back(r.ttft_ms);
    if (r.decode_tps > 0) tps.push_back(r.decode_tps);
    calls += r.tool_calls;
    errors += r.tool_errors;
    violations += r.grammar_violations;
  }
  for (const auto& [k, v] : by) {
    json::Value c = json::Object{};
    c.set("passed", static_cast<std::int64_t>(v.first));
    c.set("total", static_cast<std::int64_t>(v.second));
    c.set("rate", v.second ? static_cast<double>(v.first) / v.second : 0.0);
    cats.set(k, c);
  }
  out.set("categories", cats);
  out.set("passed", static_cast<std::int64_t>(passed));
  out.set("total", static_cast<std::int64_t>(results.size()));
  out.set("rate", results.empty() ? 0.0 : static_cast<double>(passed) / static_cast<double>(results.size()));
  out.set("citation_precision", num_or_null(mean(precision)));
  out.set("expected_cited_rate",
          cites_cases ? json::Value(static_cast<double>(cited) / cites_cases) : json::Value());
  json::Value tools = json::Object{};
  tools.set("calls", calls);
  tools.set("errors", errors);
  tools.set("grammar_violations", violations);
  tools.set("validity", calls ? json::Value(1.0 - static_cast<double>(errors) / static_cast<double>(calls)) : json::Value());
  out.set("tool_calls", tools);
  out.set("ttft_ms_mean", num_or_null(mean(ttft)));
  out.set("decode_tps_mean", num_or_null(mean(tps)));
  return out;
}

struct EvalRunner::CaseRun {
  Outcome outcome;
  json::Value details = json::Object{};
  std::optional<std::int64_t> run_id, chat_id, persona_id;
  std::string engine_build, mode;
  json::Value prompts;
  double ttft_ms = -1, decode_tps = -1;
  bool cancelled = false, skipped = false;
};

EvalRunner::EvalRunner(Serving& s, std::string conninfo, rag::IngestWorker* ingest, const EvalSet* set)
    : s_(s), conninfo_(std::move(conninfo)), ingest_(ingest), set_(set ? *set : builtin_set()) {}

EvalRunner::~EvalRunner() { stop(); }

void EvalRunner::fail_stale(db::PgConnection& c) {
  c.exec("UPDATE eval_runs SET status = 'failed', error = 'the server stopped during the run', finished_at = now() "
         "WHERE status = 'running'");
}

std::int64_t EvalRunner::start(const RunRequest& r) {
  std::lock_guard lk(mu_);
  if (running_) throw std::runtime_error("an evaluation run is already running");
  if (thread_.joinable()) thread_.join();
  db::PgConnection c(conninfo_);
  const auto id = std::stoll(c.exec("INSERT INTO eval_runs (request, set_version, model_id) VALUES ($1::jsonb, $2, $3) "
                                    "RETURNING id",
                                    Params{json::dump(r.to_json()), set_.version, s_.config.model})
                                 .at(0, 0));
  running_ = true;
  cancel_ = false;
  run_id_ = id;
  done_ = 0;
  total_ = 0;
  config_index_ = 0;
  current_case_.clear();
  thread_ = std::thread([this, id, r] { run(id, r); });
  return id;
}

void EvalRunner::cancel() {
  std::int64_t job = 0;
  {
    std::lock_guard lk(mu_);
    if (!running_) return;
    cancel_ = true;
    job = current_job_;
  }
  if (job && s_.queue) s_.queue->cancel(job);
}

void EvalRunner::stop() {
  cancel();
  if (thread_.joinable()) thread_.join();
}

json::Value EvalRunner::status() const {
  std::lock_guard lk(mu_);
  json::Value v = json::Object{};
  v.set("running", running_);
  v.set("run_id", run_id_ ? json::Value(run_id_) : json::Value());
  if (running_) {
    v.set("config", static_cast<std::int64_t>(config_index_));
    v.set("case", current_case_);
    v.set("done", static_cast<std::int64_t>(done_));
    v.set("total", static_cast<std::int64_t>(total_));
  }
  return v;
}

bool EvalRunner::wait_idle(std::chrono::milliseconds timeout) {
  std::unique_lock lk(mu_);
  return idle_cv_.wait_for(lk, timeout, [this] { return !running_; });
}

std::int64_t EvalRunner::sync(db::PgConnection& c) {
  c.exec("BEGIN");
  try {
    auto pr = c.exec("SELECT id FROM projects WHERE eval AND name = $1", Params{set_.project_name});
    std::int64_t project = 0;
    if (pr.rows() == 0) {
      project = std::stoll(c.exec("INSERT INTO projects (name, description, eval) VALUES ($1, $2, true) RETURNING id",
                                  Params{set_.project_name, "Reference project of the evaluation set (eval/doli)."})
                               .at(0, 0));
    } else {
      project = std::stoll(pr.at(0, 0));
    }
    bool changed = false;
    std::string keep = "{";
    for (const auto& [path, content] : set_.documents) {
      const auto u = rag::upsert_document(c, project, path, content, rag::document_kind(path));
      changed = changed || u.change != "unchanged";
      keep += (keep.size() > 1 ? "," : "") + std::string("\"") + path + "\"";
    }
    keep += "}";
    const auto gone = c.exec("DELETE FROM documents WHERE project_id = $1 AND NOT (path = ANY($2::text[])) RETURNING id",
                             Params{std::to_string(project), keep});
    for (const auto& e : set_.cases) {
      c.exec("INSERT INTO eval_cases (name, category, project_id, input, expected) VALUES ($1, $2, $3, $4::jsonb, "
             "$5::jsonb) ON CONFLICT (name) DO UPDATE SET category = EXCLUDED.category, project_id = "
             "EXCLUDED.project_id, input = EXCLUDED.input, expected = EXCLUDED.expected",
             Params{e.name, e.category, e.project ? std::optional<std::string>(std::to_string(project)) : std::nullopt,
                    json::dump(e.input_json()), json::dump(e.expect)});
    }
    c.exec("COMMIT");
    if ((changed || gone.rows() > 0) && ingest_) ingest_->wake();
    return project;
  } catch (...) {
    rollback(c);
    throw;
  }
}

bool EvalRunner::wait_indexed(db::PgConnection& c, std::int64_t project, std::string& error) {
  const auto until = Clock::now() + kIndexTimeout;
  while (!cancelled()) {
    const auto r = c.exec("SELECT count(*) FILTER (WHERE status IN ('pending', 'indexing')), "
                          "count(*) FILTER (WHERE status = 'error'), string_agg(path, ', ') FILTER (WHERE status = "
                          "'error') FROM documents WHERE project_id = $1",
                          Params{std::to_string(project)});
    if (r.at(0, 0) == "0") {
      if (r.at(0, 1) != "0") error = "documents failed to index: " + r.at(0, 2);
      return true;
    }
    if (Clock::now() > until) {
      error = "the reference project was not indexed in time (is the aux engine running?)";
      return false;
    }
    std::this_thread::sleep_for(200ms);
  }
  return false;
}

bool EvalRunner::apply_config(const json::Value& config, std::string& error) {
  if (!s_.settings) return true;
  const json::Value cur = s_.settings->get();
  json::Value patch = json::Object{};
  bool kv_changed = false, mode_changed = false;
  if (const auto* kv = config.find("kv_precision"); kv && cur.at("kv_precision").as_string() != kv->as_string()) {
    patch.set("kv_precision", *kv);
    kv_changed = true;
  }
  if (const auto* m = config.find("context_mode"); m && cur.at("context_mode").as_string() != m->as_string()) {
    patch.set("context_mode", *m);
    mode_changed = true;
  }
  if (!kv_changed && !mode_changed) return true;
  s_.settings->update(patch);
  const json::Value now = s_.settings->get();
  auto done = std::make_shared<std::promise<json::Value>>();
  auto cb = [done](const json::Value& o) { done->set_value(o); };
  // The engine's flags carry both, so a KV change restarts it in the new
  // mode; a mode change alone is a set_mode.
  if (kv_changed) {
    s_.queue->submit(std::make_shared<RestartJob>(s_, "evaluation: " + json::dump(patch), cb));
  } else {
    s_.queue->submit(std::make_shared<ModeJob>(s_, now.at("context_mode").as_string(), now.at("drafter"), cb));
  }
  const auto o = done->get_future().get();
  if (!o.at("ok").as_bool()) {
    error = "applying " + json::dump(patch) + " failed: " + o.at("message").as_string();
    return false;
  }
  return true;
}

EvalRunner::CaseRun EvalRunner::run_case(db::PgConnection& c, std::int64_t run_id, std::int64_t project,
                                         const EvalCase& e) {
  CaseRun cr;
  const auto chat = std::stoll(
      c.exec("INSERT INTO chats (title, project_id, eval_run_id, context_mode) VALUES ($1, $2, $3, $4) RETURNING id",
             Params{"eval: " + e.name, e.project ? std::optional<std::string>(std::to_string(project)) : std::nullopt,
                    std::to_string(run_id),
                    s_.settings ? s_.settings->get().at("context_mode").as_string() : std::string("64k")})
          .at(0, 0));
  cr.chat_id = chat;
  std::vector<std::string> messages = e.turns;
  messages.push_back(e.long_spec.is_null() ? e.question : long_message(e.long_spec, e.question));
  std::vector<std::pair<std::string, json::Value>> events;
  for (std::size_t i = 0; i < messages.size(); ++i) {
    if (cancelled()) {
      cr.cancelled = true;
      return cr;
    }
    const auto user = std::stoll(c.exec("INSERT INTO messages (chat_id, role, content) VALUES ($1, 'user', $2) "
                                        "RETURNING id",
                                        Params{std::to_string(chat), messages[i]})
                                     .at(0, 0));
    TurnRequest req;
    req.chat_id = chat;
    req.user_message_id = user;
    req.max_tokens = e.max_tokens;
    req.reasoning_effort = e.effort;
    req.run_kind = "eval";
    if (!s_.busy.claim(chat)) throw std::runtime_error("evaluation chat busy");
    auto sink = std::make_shared<Sink>();
    const auto job = s_.queue->submit(std::make_shared<ChatTurnJob>(s_, req, sink));
    {
      std::lock_guard lk(mu_);
      current_job_ = job;
    }
    if (cancelled()) s_.queue->cancel(job);
    if (!sink->wait(kCaseTimeout)) {
      s_.queue->cancel(job);
      sink->wait(60s);
      cr.outcome.error = "timeout";
    }
    {
      std::lock_guard lk(mu_);
      current_job_ = 0;
    }
    events = sink->events();
    if (cancelled()) {
      cr.cancelled = true;
      return cr;
    }
  }

  // The scored (last) turn.
  json::Value done, stats;
  for (const auto& [name, d] : events) {
    if (name == "tool_call" && d.at("round").as_int() > 0) {
      cr.outcome.tools.push_back(d.at("name").as_string());
      if (!cr.outcome.tool_calls.is_array()) cr.outcome.tool_calls = json::Array{};
      json::Value tc = json::Object{};
      tc.set("name", d.at("name"));
      if (const auto* a = d.find("arguments")) tc.set("arguments", *a);
      cr.outcome.tool_calls.push_back(tc);
    }
    if (name == "tool_result" && d.at("round").as_int() > 0) {
      if (const auto* er = d.find("error"); er && er->is_string() &&
                                            (er->as_string() == "bad_arguments" || er->as_string() == "unknown_tool"))
        ++cr.outcome.tool_errors;
    }
    if (name == "error" && cr.outcome.error.empty()) cr.outcome.error = d.at("code").as_string();
    if (name == "done") done = d;
    if (name == "stats") stats = d;
  }
  if (done.is_null()) {
    if (cr.outcome.error.empty()) cr.outcome.error = "no_done_event";
    return cr;
  }
  cr.outcome.stop_reason = done.at("stop_reason").is_string() ? done.at("stop_reason").as_string() : "";
  if (const auto* ct = done.find("citations")) cr.outcome.citations = *ct;
  if (const auto* mid = done.find("message_id"); mid && mid->is_number()) {
    const auto m = c.exec("SELECT content FROM messages WHERE id = $1", Params{std::to_string(mid->as_int())});
    if (m.rows()) cr.outcome.answer = m.at(0, 0);
  }
  if (const auto* rid = done.find("run_id"); rid && rid->is_number()) cr.run_id = rid->as_int();
  // Per round: grammar violations, TTFT (first round), decode rate (all
  // rounds' output over their decode time), prompt versions.
  if (const auto* ids = done.find("run_ids"); ids && ids->is_array() && !ids->as_array().empty()) {
    std::string arr = "{";
    for (const auto& x : ids->as_array()) arr += (arr.size() > 1 ? "," : "") + std::to_string(x.as_int());
    arr += "}";
    const auto r = c.exec(
        "SELECT coalesce(sum((timings->>'grammar_violations')::int), 0), "
        "(array_agg((timings->>'ttft_ms')::float8 ORDER BY round))[1], "
        "sum(output_tokens), sum((timings->>'generate_ms')::float8), "
        "(array_agg(engine_build ORDER BY round DESC))[1], (array_agg(context_mode ORDER BY round DESC))[1], "
        "(array_agg(prompt_version_id ORDER BY round DESC))[1], (array_agg(prompt_versions ORDER BY round DESC))[1], "
        "sum(prompt_tokens), max(round) FROM runs WHERE id = ANY($1::bigint[])",
        Params{arr});
    cr.outcome.grammar_violations = std::stoll(r.at(0, 0));
    if (r.get(0, 1)) cr.ttft_ms = std::stod(r.at(0, 1));
    if (r.get(0, 2) && r.get(0, 3) && std::stod(r.at(0, 3)) > 0)
      cr.decode_tps = std::stod(r.at(0, 2)) * 1000.0 / std::stod(r.at(0, 3));
    cr.engine_build = r.at(0, 4);
    cr.mode = r.get(0, 5).value_or("");
    if (r.get(0, 6)) cr.persona_id = std::stoll(r.at(0, 6));
    cr.prompts = r.get(0, 7) ? json::parse(r.at(0, 7)) : json::Value();
    cr.details.set("prompt_tokens", static_cast<std::int64_t>(r.get(0, 8) ? std::stoll(r.at(0, 8)) : 0));
    cr.details.set("rounds", static_cast<std::int64_t>(r.get(0, 9) ? std::stoll(r.at(0, 9)) : 0));
  }
  if (!stats.is_null()) {
    if (const auto* rt = stats.find("retrieval")) cr.details.set("retrieval", *rt);
    if (const auto* tn = stats.find("turn")) cr.details.set("turn", *tn);
  }
  return cr;
}

void EvalRunner::run(std::int64_t id, RunRequest req) {
  json::Value summary = json::Object{};
  std::string status = "done", error;
  try {
    db::PgConnection c(conninfo_);
    std::vector<const EvalCase*> cases;
    for (const auto& e : set_.cases) {
      const bool cat_ok = req.categories.empty() ||
                          std::find(req.categories.begin(), req.categories.end(), e.category) != req.categories.end();
      const bool name_ok = req.cases.empty() || std::find(req.cases.begin(), req.cases.end(), e.name) != req.cases.end();
      if (cat_ok && name_ok) cases.push_back(&e);
    }
    {
      std::lock_guard lk(mu_);
      total_ = static_cast<int>(cases.size() * req.configs.size());
    }
    const auto project = sync(c);
    std::string index_error;
    const bool any_project = std::any_of(cases.begin(), cases.end(), [](const EvalCase* e) { return e->project; });
    if (any_project && !wait_indexed(c, project, index_error) && !cancelled()) throw std::runtime_error(index_error);
    if (!index_error.empty()) summary.set("index_warning", index_error);
    json::Value before = json::Object{};
    if (s_.settings) {
      before.set("kv_precision", s_.settings->get().at("kv_precision"));
      before.set("context_mode", s_.settings->get().at("context_mode"));
    }
    json::Value per = json::Array{};
    for (std::size_t ci = 0; ci < req.configs.size() && !cancelled(); ++ci) {
      {
        std::lock_guard lk(mu_);
        config_index_ = static_cast<int>(ci);
      }
      const auto& config = req.configs[ci];
      std::string cfg_error;
      if (!apply_config(config, cfg_error)) throw std::runtime_error(cfg_error);
      // What the engine reports, for the record.
      std::string global_kv;
      try {
        if (auto st = wait_for_llm(s_, 300s, [this] { return cancelled(); }, nullptr)) {
          global_kv = st->client->call(json::parse(R"({"type": "status"})"), 10s).at("global_kv").as_string();
        }
      } catch (const std::exception& ex) {
        log::warn("eval: engine status: {}", ex.what());
      }
      std::vector<CaseResult> results;
      const std::int64_t ctx = s_.settings ? mode_ctx(s_.settings->get().at("context_mode").as_string()) : 0;
      json::Value skipped = json::Array{};
      for (const EvalCase* e : cases) {
        if (cancelled()) break;
        if (e->min_ctx > 0 && ctx > 0 && ctx < e->min_ctx) {
          skipped.push_back(e->name);
          std::lock_guard lk(mu_);
          ++done_;
          continue;
        }
        {
          std::lock_guard lk(mu_);
          current_case_ = e->name;
        }
        const auto t0 = Clock::now();
        CaseRun cr = run_case(c, id, project, *e);
        if (cr.cancelled) break;
        const Score sc = score(e->expect, cr.outcome);
        CaseResult res;
        res.category = e->category;
        res.passed = sc.passed;
        res.citation_precision = sc.citation_precision;
        res.has_cites_check = e->expect.find("cites") != nullptr || e->expect.find("cites_all") != nullptr;
        res.cited_expected = sc.cited_expected;
        res.tool_calls = static_cast<std::int64_t>(cr.outcome.tools.size());
        res.tool_errors = cr.outcome.tool_errors;
        res.grammar_violations = cr.outcome.grammar_violations;
        res.ttft_ms = cr.ttft_ms;
        res.decode_tps = cr.decode_tps;
        results.push_back(res);

        json::Value cfg = config;
        cfg.set("index", static_cast<std::int64_t>(ci));
        cfg.set("global_kv", global_kv);
        cfg.set("context_mode", cr.mode);
        cfg.set("prompt_versions", cr.prompts);
        json::Value d = cr.details;
        d.set("checks", sc.checks);
        json::Value tools = json::Array{};
        for (const auto& t : cr.outcome.tools) tools.push_back(t);
        d.set("tools", tools);
        d.set("tool_calls", cr.outcome.tool_calls);
        d.set("citations", cr.outcome.citations);
        d.set("citation_precision", num_or_null(sc.citation_precision));
        d.set("ttft_ms", num_or_null(cr.ttft_ms));
        d.set("decode_tps", num_or_null(cr.decode_tps));
        d.set("total_ms", std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        d.set("chat_id", cr.chat_id ? json::Value(*cr.chat_id) : json::Value());
        if (!cr.outcome.error.empty()) d.set("error", cr.outcome.error);
        d.set("stop_reason", cr.outcome.stop_reason);
        c.exec("INSERT INTO eval_results (case_id, engine_build, prompt_version_id, run_id, config, passed, score, "
               "output, details, eval_run_id) SELECT id, $2, $3, $4, $5::jsonb, $6, $7, $8, $9::jsonb, $10 "
               "FROM eval_cases WHERE name = $1",
               Params{e->name, cr.engine_build,
                      cr.persona_id ? std::optional<std::string>(std::to_string(*cr.persona_id)) : std::nullopt,
                      cr.run_id ? std::optional<std::string>(std::to_string(*cr.run_id)) : std::nullopt,
                      json::dump(cfg), sc.passed ? "true" : "false", std::to_string(sc.score), cr.outcome.answer,
                      json::dump(d), std::to_string(id)});
        log::info("eval {}: {} {} ({:.0f}%)", id, e->name, sc.passed ? "passed" : "FAILED", sc.score * 100);
        std::lock_guard lk(mu_);
        ++done_;
      }
      json::Value s = summarize(results);
      s.set("skipped", skipped);
      json::Value cfg = config;
      cfg.set("global_kv", global_kv);
      if (s_.settings) cfg.set("context_mode", s_.settings->get().at("context_mode"));
      s.set("config", cfg);
      per.push_back(s);
      json::Value partial = json::Object{};
      partial.set("configs", per);
      c.exec("UPDATE eval_runs SET summary = $2::jsonb WHERE id = $1", Params{std::to_string(id), json::dump(partial)});
    }
    summary.set("configs", per);
    // Back to the settings the run found.
    if (s_.settings) {
      std::string err;
      if (!apply_config(before, err)) log::warn("eval: restoring the settings: {}", err);
    }
    if (cancelled()) status = "cancelled";
  } catch (const std::exception& ex) {
    status = "failed";
    error = ex.what();
    log::error("eval {}: {}", id, ex.what());
  }
  try {
    db::PgConnection c(conninfo_);
    c.exec("UPDATE eval_runs SET status = $2, error = $3, summary = $4::jsonb, finished_at = now() WHERE id = $1",
           Params{std::to_string(id), status, error.empty() ? std::nullopt : std::optional<std::string>(error),
                  json::dump(summary)});
  } catch (const std::exception& ex) {
    log::error("eval {}: recording the outcome: {}", id, ex.what());
  }
  std::lock_guard lk(mu_);
  running_ = false;
  current_case_.clear();
  idle_cv_.notify_all();
}

}  // namespace doli::server::eval
