// The evaluation runner over the fake engines (M2.4): the full path (sync,
// indexing, chat turns, scoring, results), the KV A/B restarting the
// engine, cancelling, and a run that a stopped server left behind.

#include <gtest/gtest.h>

#include "chat_test_support.h"
#include "eval/runner.h"
#include "rag/ingest.h"

namespace doli::server {
namespace {

using Params = std::vector<std::optional<std::string>>;

const char* kGarden =
    "# Garden\n"
    "\n"
    "## Tomatoes\n"
    "\n"
    "Tomatoes need full sun and deep watering twice a week.\n"
    "\n"
    "## Roses\n"
    "\n"
    "Roses are pruned in late winter.\n";

// The fake LLM answers "Echo: <question>"; [cite] cites the first passage,
// [call NAME {args}] calls a tool first.
const char* kCases = R"({
  "reference_project": "Eval reference",
  "cases": [
    {"name": "watering", "category": "retrieval", "project": true,
     "question": "How often are tomatoes watered? [cite]",
     "expect": {"contains": ["tomatoes"], "cites": ["garden.md"]}},
    {"name": "no_cite", "category": "retrieval", "project": true,
     "question": "When are roses pruned?",
     "expect": {"cites": ["garden.md"]}},
    {"name": "outline", "category": "tool_use", "project": true,
     "question": "[call doc_outline {\"document\": \"garden.md\"}] headings",
     "expect": {"tools": ["doc_outline"]}},
    {"name": "arithmetic", "category": "tool_use", "project": false,
     "question": "what is 391",
     "expect": {"contains": ["391"], "no_tools": true}},
    {"name": "wrong", "category": "refusal", "project": false,
     "question": "nothing to see",
     "expect": {"refusal": true}},
    {"name": "follow_up", "category": "retrieval", "project": false,
     "turns": ["first message"], "question": "second message",
     "expect": {"contains": ["second message"], "absent": ["first message"]}},
    {"name": "needle", "category": "long", "project": false,
     "long": {"tokens": 2000, "position": 0.1, "seed": 3}, "question": "What is the code?",
     "expect": {"contains": ["4-7-1-9"]}}
  ]
})";

class Eval : public ChatFixture {
 protected:
  void SetUp() override {
    ChatFixture::SetUp();
    if (IsSkipped()) return;
    cfg_.engines.aux.enabled = true;
    cfg_.engines.aux.startup_timeout = 5s;
    set_ = std::make_unique<eval::EvalSet>(eval::parse_set(kCases, {{"garden.md", kGarden}}));
  }
  void TearDown() override {
    if (runner_) runner_->stop();
    if (ingest_) ingest_->stop();
    ChatFixture::TearDown();
  }
  void start_all(std::vector<std::string> llm = {}) {
    start(std::move(llm));
    ASSERT_TRUE(supervisor_->get("aux")->wait_ready(5s));
    // As doli-server: the engine's flags follow the settings.
    supervisor_->get("llm")->set_args_provider([this] { return llm_engine_args(settings_->get()); });
    ingest_ = std::make_unique<rag::IngestWorker>(cfg_.db_conninfo, supervisor_.get(), settings_.get());
    ingest_->start();
    runner_ = std::make_unique<eval::EvalRunner>(*serving_, cfg_.db_conninfo, ingest_.get(), set_.get());
  }
  std::string one(const std::string& sql, const Params& p = {}) { return db().exec(sql, p).at(0, 0); }

  std::unique_ptr<eval::EvalSet> set_;
  std::unique_ptr<rag::IngestWorker> ingest_;
  std::unique_ptr<eval::EvalRunner> runner_;
};

TEST_F(Eval, RunsTheSetAndStoresScoredResults) {
  start_all();
  const auto id = runner_->start(eval::parse_request(json::parse("{}"), *set_));
  ASSERT_TRUE(runner_->wait_idle(60s));
  const auto run = db().exec("SELECT status, error, set_version, summary FROM eval_runs WHERE id = $1",
                             Params{std::to_string(id)});
  ASSERT_EQ(run.at(0, 0), "done") << run.at(0, 1);
  EXPECT_EQ(run.at(0, 2), set_->version);

  auto result = [&](const std::string& name) {
    return db().exec("SELECT e.passed, e.score, e.output, e.details, e.config, e.engine_build, e.run_id FROM "
                     "eval_results e JOIN eval_cases c ON c.id = e.case_id WHERE c.name = $1 AND e.eval_run_id = $2",
                     Params{name, std::to_string(id)});
  };
  // Retrieval ran first, and [cite] cited the passage.
  const auto w = result("watering");
  ASSERT_EQ(w.rows(), 1);
  EXPECT_EQ(w.at(0, 0), "t") << w.at(0, 3);
  const auto wd = json::parse(w.at(0, 3));
  EXPECT_EQ(wd.at("citations").as_array().at(0).at("path").as_string(), "garden.md");
  EXPECT_DOUBLE_EQ(wd.at("citation_precision").as_double(), 1.0);
  EXPECT_TRUE(wd.find("retrieval"));
  EXPECT_GT(wd.at("ttft_ms").as_double(), 0);
  EXPECT_EQ(w.at(0, 2).rfind("Echo: How often are tomatoes watered?", 0), 0u);
  EXPECT_FALSE(w.at(0, 5).empty());  // engine build
  EXPECT_EQ(one("SELECT kind FROM runs WHERE id = $1", Params{w.at(0, 6)}), "eval");
  const auto cfg = json::parse(w.at(0, 4));
  EXPECT_EQ(cfg.at("global_kv").as_string(), "f16");
  EXPECT_EQ(cfg.at("context_mode").as_string(), "64k");
  EXPECT_TRUE(cfg.at("prompt_versions").at("persona").is_null());  // built-in
  EXPECT_EQ(cfg.at("prompt_versions").at("text_hash").as_string().size(), 16u);

  // No citation: that check fails, the case fails, the score is partial.
  const auto nc = result("no_cite");
  EXPECT_EQ(nc.at(0, 0), "f");
  EXPECT_DOUBLE_EQ(std::stod(nc.at(0, 1)), 0.5);
  EXPECT_EQ(result("outline").at(0, 0), "t") << result("outline").at(0, 3);
  EXPECT_EQ(result("arithmetic").at(0, 0), "t");
  EXPECT_EQ(result("wrong").at(0, 0), "f");
  // Earlier turns are answered but only the last is scored.
  EXPECT_EQ(result("follow_up").at(0, 0), "t") << result("follow_up").at(0, 2);
  EXPECT_EQ(result("needle").at(0, 0), "t");

  const auto summary = json::parse(run.at(0, 3)).at("configs").as_array().at(0);
  EXPECT_EQ(summary.at("total").as_int(), 7);
  EXPECT_EQ(summary.at("passed").as_int(), 5);
  EXPECT_EQ(summary.at("categories").at("retrieval").at("passed").as_int(), 2);
  EXPECT_DOUBLE_EQ(summary.at("expected_cited_rate").as_double(), 0.5);
  EXPECT_EQ(summary.at("tool_calls").at("calls").as_int(), 1);

  // Evaluation chats and the reference project stay out of the lists.
  EXPECT_EQ(one("SELECT count(*) FROM chats WHERE eval_run_id = $1", Params{std::to_string(id)}), "7");
  EXPECT_EQ(one("SELECT eval FROM projects WHERE name = 'Eval reference'"), "t");
  EXPECT_EQ(one("SELECT count(*) FROM eval_cases"), "7");

  // A second run reuses the project and its index.
  const auto indexed_at = one("SELECT indexed_at FROM documents WHERE path = 'garden.md'");
  const auto id2 = runner_->start(eval::parse_request(json::parse(R"({"cases": ["arithmetic"]})"), *set_));
  ASSERT_TRUE(runner_->wait_idle(30s));
  EXPECT_EQ(one("SELECT status FROM eval_runs WHERE id = $1", Params{std::to_string(id2)}), "done");
  EXPECT_EQ(one("SELECT count(*) FROM projects WHERE eval"), "1");
  EXPECT_EQ(one("SELECT indexed_at FROM documents WHERE path = 'garden.md'"), indexed_at);
  EXPECT_EQ(one("SELECT count(*) FROM eval_results WHERE eval_run_id = $1", Params{std::to_string(id2)}), "1");
}

TEST_F(Eval, KvAbRestartsTheEngineAndRestoresTheSetting) {
  start_all();
  const auto id = runner_->start(eval::parse_request(
      json::parse(R"({"cases": ["arithmetic", "needle"], "configs": [{"kv_precision": "f16"},
                    {"kv_precision": "q8_0"}]})"),
      *set_));
  ASSERT_TRUE(runner_->wait_idle(60s));
  EXPECT_EQ(one("SELECT status FROM eval_runs WHERE id = $1", Params{std::to_string(id)}), "done");
  const auto r = db().exec("SELECT e.config->>'global_kv', e.config->>'kv_precision', count(*) FROM eval_results e "
                           "WHERE eval_run_id = $1 GROUP BY 1, 2 ORDER BY 2",
                           Params{std::to_string(id)});
  ASSERT_EQ(r.rows(), 2);
  EXPECT_EQ(r.at(0, 0), "f16");
  EXPECT_EQ(r.at(0, 2), "2");
  EXPECT_EQ(r.at(1, 0), "q8_0");  // the engine reported the new storage
  EXPECT_EQ(r.at(1, 2), "2");
  // Back to what the run found, and the engine with it.
  EXPECT_EQ(settings_->get().at("kv_precision").as_string(), "auto");
  ASSERT_TRUE(supervisor_->get("llm")->wait_ready(5s));
  auto st = wait_for_llm(*serving_, 5s, [] { return false; }, nullptr);
  ASSERT_TRUE(st);
  EXPECT_EQ(st->client->call(json::parse(R"({"type": "status"})"), 5s).at("global_kv").as_string(), "f16");
}

TEST_F(Eval, CancelStopsTheCaseInProgress) {
  start_all({"--token-ms", "20"});
  // Long answers: each case takes seconds with 20 ms per token.
  const auto id = runner_->start(eval::parse_request(json::parse(R"({"categories": ["retrieval", "long"]})"), *set_));
  EXPECT_THROW(runner_->start(eval::parse_request(json::parse("{}"), *set_)), std::runtime_error);
  ASSERT_TRUE(test::eventually(
      [&] {
        const auto st = runner_->status();
        const auto* c = st.find("case");
        return c && c->as_string() == "no_cite";
      },
      20s));
  const auto t0 = std::chrono::steady_clock::now();
  runner_->cancel();
  ASSERT_TRUE(runner_->wait_idle(10s));
  EXPECT_LT(std::chrono::steady_clock::now() - t0, 3s);
  EXPECT_EQ(one("SELECT status FROM eval_runs WHERE id = $1", Params{std::to_string(id)}), "cancelled");
  EXPECT_EQ(one("SELECT count(*) FROM eval_results WHERE eval_run_id = $1", Params{std::to_string(id)}), "1");
  EXPECT_FALSE(runner_->status().at("running").as_bool());
}

TEST_F(Eval, RunsLeftRunningAreMarkedFailed) {
  db().exec("INSERT INTO eval_runs (status) VALUES ('running')");
  eval::EvalRunner::fail_stale(db());
  EXPECT_EQ(one("SELECT status || ': ' || error FROM eval_runs"), "failed: the server stopped during the run");
}

}  // namespace
}  // namespace doli::server
