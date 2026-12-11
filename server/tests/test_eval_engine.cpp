// The evaluation set with the real engines (M2.4, gpu): the whole set in
// 64k mode with FP16 and with 8-bit global KV, and in 128k mode (8-bit, its
// default), for the KV comparison of the spec 12 risk table.
// Prints each configuration's summary and every failed case; asserts only
// that the run completed. Thresholds are the Phase 2 gate's, see
// docs/reports/m2.4-doli-eval.md.
//
//   DOLI_EVAL_CASES=a,b      only these cases
//   DOLI_EVAL_CONFIGS=64k/f16,128k/auto   configurations as MODE/KV, MODE or KV
//                            (default: 64k/f16, 64k/q8_0, 128k/auto)

#include <gtest/gtest.h>

#include <cstdlib>
#include <sstream>

#include "chat_test_support.h"
#include "eval/runner.h"
#include "rag/ingest.h"

namespace doli::server {
namespace {

using Params = std::vector<std::optional<std::string>>;

std::vector<std::string> split(const char* s) {
  std::vector<std::string> out;
  if (!s) return out;
  std::stringstream ss(s);
  std::string x;
  while (std::getline(ss, x, ','))
    if (!x.empty()) out.push_back(x);
  return out;
}

TEST(EvalEngine, FullSetKvAB) {
  DOLI_REQUIRE_DB();
  test::TempDir dir;
  test::TempDatabase tdb;
  {
    db::PgConnection c(tdb.conninfo());
    db::migrate(c, db::builtin_migrations());
  }
  Config cfg = default_config();
  cfg.db_conninfo = tdb.conninfo();
  cfg.engines.binary = test::engine_bin();
  cfg.engines.socket_dir = dir.path();
  cfg.engines.log_dir = dir.path() / "logs";
  cfg.engines.runs_dir = dir.path() / "runs";
  cfg.engines.aux.startup_timeout = 120s;
  cfg.engines.llm.startup_timeout = 180s;
  SettingsStore settings(cfg.db_conninfo);
  settings.load();
  settings.update(json::parse(R"({"sampler": {"temperature": 0.0}})"));
  Supervisor supervisor(cfg.engines);
  supervisor.get("llm")->set_args_provider([&settings] { return llm_engine_args(settings.get()); });
  GenerationQueue queue;
  Serving s;
  s.config = cfg;
  s.supervisor = &supervisor;
  s.settings = &settings;
  s.queue = &queue;
  supervisor.start();
  queue.start();
  ASSERT_TRUE(supervisor.get("aux")->wait_ready(120s)) << supervisor.get("aux")->status().last_error;
  ASSERT_TRUE(supervisor.get("llm")->wait_ready(180s)) << supervisor.get("llm")->status().last_error;
  rag::IngestWorker ingest(cfg.db_conninfo, &supervisor, &settings);
  ingest.start();
  eval::EvalRunner runner(s, cfg.db_conninfo, &ingest);

  json::Value body = json::Object{};
  if (const auto cases = split(std::getenv("DOLI_EVAL_CASES")); !cases.empty()) {
    json::Value a = json::Array{};
    for (const auto& c : cases) a.push_back(c);
    body.set("cases", a);
  }
  auto configs = split(std::getenv("DOLI_EVAL_CONFIGS"));
  if (configs.empty()) configs = {"64k/f16", "64k/q8_0", "128k/auto"};
  json::Value cs = json::Array{};
  for (const auto& c : configs) {  // MODE/KV, MODE or KV
    json::Value o = json::Object{};
    const auto slash = c.find('/');
    const std::string a = c.substr(0, slash), b = slash == std::string::npos ? "" : c.substr(slash + 1);
    if (a.back() == 'k') {
      o.set("context_mode", a);
      if (!b.empty()) o.set("kv_precision", b);
    } else {
      o.set("kv_precision", a);
    }
    cs.push_back(o);
  }
  body.set("configs", cs);
  const auto t0 = std::chrono::steady_clock::now();
  const auto id = runner.start(eval::parse_request(body, runner.set()));
  ASSERT_TRUE(runner.wait_idle(std::chrono::hours(3)));
  const double minutes = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 60;

  db::PgConnection c(cfg.db_conninfo);
  const auto run = c.exec("SELECT status, coalesce(error, ''), summary FROM eval_runs WHERE id = $1",
                          Params{std::to_string(id)});
  ASSERT_EQ(run.at(0, 0), "done") << run.at(0, 1);
  std::printf("[ metric ] evaluation run %lld: %.1f min, set %s\n", static_cast<long long>(id), minutes,
              runner.set().version.c_str());
  const auto summary = json::parse(run.at(0, 2));
  for (const auto& cfg_summary : summary.at("configs").as_array())
    std::printf("[ summary ] %s\n", json::dump(cfg_summary).c_str());
  const auto rs = c.exec(
      "SELECT (e.config->>'context_mode') || '/' || (e.config->>'global_kv'), c.name, e.passed, e.score, e.output, e.details FROM eval_results e JOIN "
      "eval_cases c ON c.id = e.case_id WHERE e.eval_run_id = $1 ORDER BY e.id",
      Params{std::to_string(id)});
  for (int i = 0; i < rs.rows(); ++i) {
    const auto d = json::parse(rs.at(i, 5));
    std::string failed;
    for (const auto& ch : d.at("checks").as_array())
      if (!ch.at("ok").as_bool())
        failed += " " + ch.at("check").as_string() +
                  (ch.find("detail") ? "(" + ch.at("detail").as_string() + ")" : std::string());
    std::string tools;
    for (const auto& t : d.at("tools").as_array()) tools += (tools.empty() ? "" : ",") + t.as_string();
    std::string answer = rs.at(i, 4);
    for (auto& ch : answer)
      if (ch == '\n') ch = ' ';
    if (answer.size() > 260) answer = answer.substr(0, 260) + "...";
    const auto num = [&](const char* k) { return d.find(k) && d.at(k).is_number() ? d.at(k).as_double() : -1.0; };
    std::printf("[ case ] %-12s %-26s %s %.2f prompt %.0f, ttft %.0f ms, %.1f tok/s, tools [%s]%s\n",
                rs.at(i, 0).c_str(), rs.at(i, 1).c_str(), rs.at(i, 2) == "t" ? "pass" : "FAIL", std::stod(rs.at(i, 3)),
                num("prompt_tokens"), num("ttft_ms"), num("decode_tps"), tools.c_str(), failed.c_str());
    if (rs.at(i, 2) != "t") {
      std::printf("           answer: %s\n", answer.c_str());
      if (d.at("tool_calls").is_array()) std::printf("           calls: %s\n", json::dump(d.at("tool_calls")).c_str());
      if (const auto* rt = d.find("retrieval")) std::printf("           retrieval: %s\n", json::dump(*rt).substr(0, 400).c_str());
    }
  }
  runner.stop();
  ingest.stop();
  queue.stop();
  supervisor.stop();
}

}  // namespace
}  // namespace doli::server
