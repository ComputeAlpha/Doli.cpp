// The agent loop end to end below HTTP (label db): tool rounds on the
// reused prefix, argument validation, the round limit, cancellation inside
// a tool, history summarisation, the effort policy and the table_query
// sandbox. The fake engine scripts the model ([call ...] markers); the
// web service is scripted in-process.

#include <gtest/gtest.h>

#include <atomic>
#include <thread>

#include "agent/tables.h"
#include "agent/web.h"
#include "chat_test_support.h"

namespace doli::server {
namespace {

using Params = std::vector<std::optional<std::string>>;

// Answers web_search with one result naming the query; blocks while `hold` is set.
class FakeWeb : public WebClient {
 public:
  std::atomic<int> calls{0};
  std::atomic<bool> hold{false};
  HttpResult post_json(const std::string& url, const std::string& body, const std::string&,
                       std::chrono::milliseconds, const std::function<bool()>& cancelled) override {
    ++calls;
    while (hold) {
      if (cancelled && cancelled()) return {0, "", "cancelled", -1};
      std::this_thread::sleep_for(5ms);
    }
    const auto q = json::parse(body);
    if (url.find("web_fetch") != std::string::npos)
      return {200, R"({"title": "T", "content": "page text", "links": []})", "", -1};
    return {200,
            "{\"results\": [{\"title\": \"About " + q.at("query").as_string() +
                "\", \"url\": \"https://r.test\", \"content\": \"Found it.\"}]}",
            "", -1};
  }
};

class AgentLoop : public ChatFixture {
 protected:
  void start_agent(const std::string& settings_patch = "{}") {
    start();
    web_ = std::make_shared<FakeWeb>();
    serving_->web = web_;
    settings_->update(json::parse(R"({"web_search": {"api_key": "test-key"}})"));
    settings_->update(json::parse(settings_patch));
  }
  std::int64_t web_chat() {
    const auto c = new_chat();
    db().exec("UPDATE chats SET web_search_enabled = true WHERE id = $1", Params{std::to_string(c)});
    return c;
  }
  std::vector<json::Value> events(const std::shared_ptr<Collector>& t, const std::string& name) {
    std::vector<json::Value> out;
    for (const auto& e : t->events())
      if (e.first == name) out.push_back(e.second);
    return out;
  }
  std::shared_ptr<FakeWeb> web_;
};

TEST_F(AgentLoop, ToolRoundRunsStoresAndReusesThePrefix) {
  start_agent();
  const auto chat = web_chat();
  auto t = turn(chat, R"(find it [call web_search {"query":"doli"}])");
  ASSERT_TRUE(t->wait_closed(10s));
  ASSERT_EQ(t->names().back(), "done") << json::dump(t->last("error"));
  const auto done = t->last("done");
  EXPECT_EQ(done.at("rounds").as_int(), 2);
  EXPECT_EQ(done.at("stop_reason").as_string(), "stop");
  EXPECT_EQ(done.at("run_ids").size(), 2u);

  const auto call = t->last("tool_call");
  EXPECT_EQ(call.at("name").as_string(), "web_search");
  EXPECT_EQ(call.at("id").as_string(), "call_1_1");
  EXPECT_EQ(call.at("round").as_int(), 1);
  const auto res = t->last("tool_result");
  EXPECT_TRUE(res.at("ok").as_bool());
  EXPECT_EQ(res.at("id").as_string(), "call_1_1");
  EXPECT_NE(res.at("content").as_string().find("About doli"), std::string::npos);
  EXPECT_EQ(res.at("data").at("results").size(), 1u);
  EXPECT_EQ(web_->calls.load(), 1);
  // Round 2 answers from the result.
  EXPECT_NE(t->text("token").find("Tool results: <[1] About doli"), std::string::npos) << t->text("token");

  // Round 2 reused everything the engine held from round 1.
  const auto st = t->last("stats");
  EXPECT_TRUE(st.at("prompt_from_cache").as_bool());
  EXPECT_EQ(st.at("turn").at("rounds").as_int(), 2);
  EXPECT_EQ(st.at("turn").at("tool_calls").as_int(), 1);
  EXPECT_EQ(st.at("tools").size(), 2u);  // web_search, web_fetch
  const auto r1 = db().exec("SELECT prompt_tokens, output_tokens FROM runs WHERE round = 1 AND chat_id = $1",
                            Params{std::to_string(chat)});
  EXPECT_EQ(st.at("reused_tokens").as_int(), std::stoll(r1.at(0, 0)) + std::stoll(r1.at(0, 1)) - 1);

  // Stored: user, assistant (call), tool, assistant (answer).
  const auto m = db().exec("SELECT role, round, turn_of, tool_name, tool_call_id, tool_result->>'ok', "
                           "tool_calls IS NOT NULL FROM messages WHERE chat_id = $1 ORDER BY id",
                           Params{std::to_string(chat)});
  ASSERT_EQ(m.rows(), 4);
  EXPECT_EQ(m.at(1, 0), "assistant");
  EXPECT_EQ(m.at(1, 6), "t");
  EXPECT_EQ(m.at(2, 0), "tool");
  EXPECT_EQ(m.at(2, 3), "web_search");
  EXPECT_EQ(m.at(2, 4), "call_1_1");
  EXPECT_EQ(m.at(2, 5), "true");
  EXPECT_EQ(m.at(3, 0), "assistant");
  EXPECT_EQ(m.at(3, 1), "2");
  EXPECT_EQ(m.at(3, 2), m.at(2, 2));  // same turn

  // The next turn still reuses the whole conversation.
  auto t2 = turn(chat, "thanks");
  ASSERT_TRUE(t2->wait_closed(10s));
  ASSERT_EQ(t2->names().back(), "done");
  EXPECT_TRUE(t2->last("stats").at("prompt_from_cache").as_bool());
  EXPECT_EQ(t2->last("done").at("rounds").as_int(), 1);
}

TEST_F(AgentLoop, BadArgumentsAndUnknownToolsAreAnsweredNotRun) {
  start_agent();
  const auto chat = web_chat();
  auto t = turn(chat, R"(go [call web_search {"q":"x"}] [call nope {}])");
  ASSERT_TRUE(t->wait_closed(10s));
  ASSERT_EQ(t->names().back(), "done") << json::dump(t->last("error"));
  const auto results = events(t, "tool_result");
  ASSERT_EQ(results.size(), 2u);
  EXPECT_FALSE(results[0].at("ok").as_bool());
  EXPECT_EQ(results[0].at("error").as_string(), "bad_arguments");
  EXPECT_NE(results[0].at("content").as_string().find("args.query: is required"), std::string::npos);
  EXPECT_EQ(results[1].at("error").as_string(), "unknown_tool");
  EXPECT_EQ(web_->calls.load(), 0);
  EXPECT_NE(t->text("token").find("Error:"), std::string::npos);
}

TEST_F(AgentLoop, NoWebToolsWithoutTheChatToggleOrAKey) {
  start_agent();
  auto t = turn(new_chat(), R"(go [call web_search {"query":"x"}])");  // toggle off
  ASSERT_TRUE(t->wait_closed(10s));
  EXPECT_EQ(t->last("stats").at("tools").size(), 0u);
  EXPECT_EQ(t->last("tool_result").at("error").as_string(), "unknown_tool");
  settings_->update(json::parse(R"({"web_search": {"api_key": ""}})"));
  auto t2 = turn(web_chat(), "hello");
  ASSERT_TRUE(t2->wait_closed(10s));
  EXPECT_EQ(t2->last("stats").at("tools").size(), 0u);
  EXPECT_EQ(web_->calls.load(), 0);
}

TEST_F(AgentLoop, RoundLimitEndsTheTurn) {
  start_agent(R"({"agent": {"max_tool_rounds": 2}})");
  const auto chat = web_chat();
  auto t = turn(chat, R"(again [loop web_search {"query":"x"}])");
  ASSERT_TRUE(t->wait_closed(10s));
  ASSERT_EQ(t->names().back(), "done") << json::dump(t->last("error"));
  const auto done = t->last("done");
  EXPECT_EQ(done.at("rounds").as_int(), 3);
  EXPECT_EQ(done.at("stop_reason").as_string(), "tool_limit");
  const auto results = events(t, "tool_result");
  ASSERT_EQ(results.size(), 2u);
  EXPECT_NE(results[1].at("content").as_string().find("last tool round"), std::string::npos);
  std::vector<std::int64_t> rounds;
  for (const auto& e : events(t, "status"))
    if (e.at("state").as_string() == "round") rounds.push_back(e.at("round").as_int());
  EXPECT_EQ(rounds, (std::vector<std::int64_t>{2, 3}));
  EXPECT_EQ(std::stoll(db().exec("SELECT count(*) FROM runs WHERE chat_id = $1", Params{std::to_string(chat)}).at(0, 0)),
            3);
}

TEST_F(AgentLoop, CancelWhileAToolRuns) {
  start_agent();
  web_->hold = true;
  const auto chat = web_chat();
  auto t = turn(chat, R"(slow [call web_search {"query":"x"}])");
  ASSERT_TRUE(test::eventually(
      [&] {
        for (const auto& e : events(t, "status"))
          if (e.at("state").as_string() == "tool") return true;
        return false;
      },
      5s));
  const auto t0 = std::chrono::steady_clock::now();
  EXPECT_GT(queue_.cancel_active(), 0);
  ASSERT_TRUE(t->wait_closed(5s));
  EXPECT_LT(std::chrono::steady_clock::now() - t0, 1s);
  EXPECT_EQ(t->last("done").at("stop_reason").as_string(), "cancelled");
  EXPECT_EQ(t->last("tool_result").at("error").as_string(), "cancelled");
  web_->hold = false;
  // The chat goes on.
  auto t2 = turn(chat, "next");
  ASSERT_TRUE(t2->wait_closed(10s));
  EXPECT_EQ(t2->names().back(), "done");
}

TEST_F(AgentLoop, SummarisesOldHistoryIntoAPinnedMessage) {
  // A 4,000-token context with small fixed shares: history gets ~3,200.
  cfg_.engines.llm.args.push_back("--max-ctx");
  cfg_.engines.llm.args.push_back("4000");
  start_agent(R"({"max_tokens": 256, "budget": {"system_tools": 512, "retrieved": 1024}})");
  // Budget arithmetic below assumes a persona of this size (the M2.2 text),
  // pinned so that edits to the built-in persona do not move it.
  db().exec("INSERT INTO prompt_versions (name, body, active) VALUES ('persona', $1, true)",
            Params{"You are Doli, a local assistant running entirely on the user's own computer. You are warm, direct, concise and practical. Help with day-to-day tasks, questions about the user's documents and data, and explanations of their own project material.\nGround your answers: when you use a tool, rely on what it returned and say where facts came from. When results are empty or weak, say so instead of guessing. Never claim to have done something you did not do."});
  const auto chat = new_chat();
  const std::string filler(700, 'w');
  std::shared_ptr<Collector> t;
  int summaries = 0;
  for (int i = 0; i < 5; ++i) {
    t = turn(chat, "turn " + std::to_string(i) + " " + filler);
    ASSERT_TRUE(t->wait_closed(20s));
    ASSERT_EQ(t->names().back(), "done") << i << ": " << json::dump(t->last("error"));
    for (const auto& e : events(t, "status")) summaries += e.at("state").as_string() == "summarised";
  }
  EXPECT_GE(summaries, 1);
  const auto s = db().exec("SELECT content, summary_through, run_id FROM messages WHERE chat_id = $1 AND pinned "
                           "ORDER BY id DESC LIMIT 1",
                           Params{std::to_string(chat)});
  ASSERT_EQ(s.rows(), 1);
  EXPECT_EQ(s.at(0, 0).rfind("Summary of the earlier conversation:\nSummary: ", 0), 0u) << s.at(0, 0);
  const auto kind = db().exec("SELECT kind, turn_of IS NOT NULL FROM runs WHERE id = $1", Params{s.at(0, 2)});
  EXPECT_EQ(kind.at(0, 0), "summary");
  // The history the model sees stays within its share.
  const auto st = t->last("stats");
  EXPECT_LE(st.at("turn").at("history_tokens").as_int(), st.at("budget").at("history").as_int() + 1000);
  EXPECT_LT(st.at("prompt_tokens").as_int(), 4000 - 256);
}

TEST_F(AgentLoop, EffortPolicyPerTurn) {
  start_agent();
  const auto chat = new_chat();
  auto t = turn(chat, "plain");
  ASSERT_TRUE(t->wait_closed(10s));
  EXPECT_EQ(t->last("stats").at("effort").at("source").as_string(), "adhoc");
  EXPECT_EQ(t->last("stats").at("effort").at("value").as_string(), "low");
  TurnRequest hard;
  hard.think_harder = true;
  auto t2 = turn(chat, "harder", hard);
  ASSERT_TRUE(t2->wait_closed(10s));
  EXPECT_EQ(t2->last("stats").at("effort").at("value").as_string(), "high");
  // A different effort is a different prefix: no reuse across the switch.
  EXPECT_FALSE(t2->last("stats").at("prompt_from_cache").as_bool());
  const auto proj = std::stoll(db().exec("INSERT INTO projects (name) VALUES ('p') RETURNING id").at(0, 0));
  const auto pc = std::stoll(db().exec("INSERT INTO chats (title, project_id) VALUES ('t', $1) RETURNING id",
                                       Params{std::to_string(proj)})
                                 .at(0, 0));
  auto t3 = turn(pc, "project");
  ASSERT_TRUE(t3->wait_closed(10s));
  EXPECT_EQ(t3->last("stats").at("effort").at("value").as_string(), "medium");
  const auto run = db().exec("SELECT reasoning_effort, prompt_versions->>'persona' FROM runs ORDER BY id DESC LIMIT 1");
  EXPECT_EQ(run.at(0, 0), "medium");
  EXPECT_FALSE(run.get(0, 1).has_value());  // the built-in persona
}

// --- table_query: the sandbox (needs CREATEROLE) ---------------------------------------

class TableSandbox : public AgentLoop {
 protected:
  void SetUp() override {
    AgentLoop::SetUp();
    if (IsSkipped()) return;
    if (!sandbox_supported(db())) GTEST_SKIP() << "the database user lacks CREATEROLE (deploy/postgres.md)";
    project_ = std::stoll(db().exec("INSERT INTO projects (name) VALUES ('data') RETURNING id").at(0, 0));
  }
  void TearDown() override {
    if (conn_ && !IsSkipped()) gc_sandboxes(db(), true);  // roles outlive the test database
    AgentLoop::TearDown();
  }
  ToolResult query(const std::string& sql, const std::string& patch = "{}") {
    ToolContext c;
    c.settings = settings::merge(settings::defaults(), json::parse(patch));
    c.conninfo = cfg_.db_conninfo;
    c.project_id = project_;
    c.max_chars = 8000;
    json::Value args = json::Object{};
    args.set("sql", sql);
    return make_table_query_tool(project_, list_tables(db(), project_))->run(args, c);
  }
  std::int64_t project_ = 0;
};

TEST_F(TableSandbox, ImportsCsvAndAnswersQueries) {
  const auto info = import_csv(db(), project_, "", "Sales 2024.csv",
                               "region,amount,day\nNorth,10.5,2024-01-01\nSouth,4,2024-01-02\nNorth,1.5,2024-01-03\n",
                               false);
  EXPECT_EQ(info.name, "sales_2024");
  EXPECT_EQ(info.row_count, 3);
  EXPECT_EQ(info.columns[1].type, "double precision");
  EXPECT_THROW(import_csv(db(), project_, "", "Sales 2024.csv", "a\n1\n", false), TableError);  // exists
  import_csv(db(), project_, "", "Sales 2024.csv", "region,amount,day\nEast,1,2024-01-01\n", true);  // replace
  import_csv(db(), project_, "sales_2024", "", "region,amount\nNorth,10.5\nSouth,4\nNorth,1.5\n", true);

  auto r = query("SELECT region, sum(amount) AS total FROM sales_2024 GROUP BY region ORDER BY region;");
  ASSERT_TRUE(r.ok) << r.content;
  EXPECT_EQ(r.data.at("columns").at(1).as_string(), "total");
  ASSERT_EQ(r.data.at("rows").size(), 2u);
  EXPECT_EQ(r.data.at("rows").at(0).at(1).as_string(), "12");
  EXPECT_NE(r.content.find("| North | 12 |"), std::string::npos) << r.content;

  r = query("SELECT * FROM sales_2024", R"({"table_query": {"max_rows": 2}})");
  EXPECT_TRUE(r.data.at("more").as_bool());
  EXPECT_NE(r.content.find("more rows exist"), std::string::npos);

  drop_table(db(), project_, "sales_2024");
  EXPECT_TRUE(list_tables(db(), project_).empty());
}

TEST_F(TableSandbox, CannotEscapeItsSchema) {
  import_csv(db(), project_, "t", "", "a\n1\n", false);
  // The application's own tables.
  auto r = query("SELECT count(*) FROM public.chats");
  EXPECT_FALSE(r.ok);
  EXPECT_NE(r.content.find("permission denied"), std::string::npos) << r.content;
  // Back to the server's role mid-statement, then read through a function.
  r = query("SELECT set_config('role', 'none', true), query_to_xml('select count(*) from public.messages', true, true, '')");
  EXPECT_FALSE(r.ok) << r.content;
  EXPECT_NE(r.content.find("permission denied"), std::string::npos) << r.content;
  // Not even to the server's own role (the database owner) by name.
  r = query("SELECT set_config('role', (SELECT pg_get_userbyid(datdba) FROM pg_database WHERE datname = "
            "current_database()), true), query_to_xml('select count(*) from public.messages', true, true, '')");
  EXPECT_FALSE(r.ok) << r.content;
  std::printf("[escape attempt: %s]\n", r.content.c_str());
  // Writes and second statements do not survive the wrapping subquery.
  EXPECT_FALSE(query("DELETE FROM t").ok);
  EXPECT_FALSE(query("SELECT 1; DROP TABLE t").ok);
  EXPECT_FALSE(query("SELECT 1) AS x; DROP TABLE t; SELECT * FROM (SELECT 1").ok);
  // Another project's schema.
  const auto other = std::stoll(db().exec("INSERT INTO projects (name) VALUES ('o') RETURNING id").at(0, 0));
  import_csv(db(), other, "secret", "", "s\nhidden\n", false);
  r = query("SELECT * FROM tq_p" + std::to_string(other) + ".secret");
  EXPECT_FALSE(r.ok);
  // Runaway queries stop at the timeout.
  r = query("SELECT pg_sleep(5)", R"({"table_query": {"statement_timeout_ms": 200}})");
  EXPECT_EQ(r.error_code, "timeout");
  // The table is intact.
  EXPECT_EQ(std::stoll(db().exec("SELECT count(*) FROM tq_p" + std::to_string(project_) + ".t").at(0, 0)), 1);
}

TEST_F(TableSandbox, OfferedInProjectChatsWithTables) {
  start_agent();
  import_csv(db(), project_, "nums", "", "n\n1\n2\n3\n", false);
  const auto chat = std::stoll(db().exec("INSERT INTO chats (title, project_id) VALUES ('t', $1) RETURNING id",
                                         Params{std::to_string(project_)})
                                   .at(0, 0));
  auto t = turn(chat, R"(sum [call table_query {"sql":"SELECT sum(n) AS s FROM nums"}])");
  ASSERT_TRUE(t->wait_closed(10s));
  ASSERT_EQ(t->names().back(), "done") << json::dump(t->last("error"));
  const auto res = t->last("tool_result");
  ASSERT_TRUE(res.at("ok").as_bool()) << res.at("content").as_string();
  EXPECT_EQ(res.at("data").at("rows").at(0).at(0).as_string(), "6");
  // The declaration lists the table for the model.
  EXPECT_EQ(t->last("stats").at("tools").at(0).as_string(), "table_query");
  // Deleting the project leaves objects behind until the next collection.
  db().exec("DELETE FROM projects WHERE id = $1", Params{std::to_string(project_)});
  gc_sandboxes(db());
  EXPECT_EQ(db().exec("SELECT 1 FROM pg_namespace WHERE nspname = $1", Params{"tq_p" + std::to_string(project_)}).rows(),
            0);
}

}  // namespace
}  // namespace doli::server
