// Chat turns against the real LLM engine (label gpu): prefix reuse through
// the real chat template, cancellation within a token, an engine killed
// mid-turn, run aggregates from real frames, and replay. Needs both cards
// and the models in ~/models (deploy/models.md); a database (deploy/postgres.md).

#include <gtest/gtest.h>
#include <signal.h>

#include <future>

#include "chat_test_support.h"
#include "db/migrate.h"
#include "db/pg.h"
#include "gen/chat_turn.h"
#include "gen/control_jobs.h"
#include "gen/queue.h"
#include "store/settings.h"
#include "supervisor/supervisor.h"
#include "telemetry/aggregator.h"
#include "test_support.h"

namespace doli::server {
namespace {

using namespace std::chrono_literals;
using Params = std::vector<std::optional<std::string>>;
using Clock = std::chrono::steady_clock;

class EngineTurn : public ::testing::Test {
 protected:
  void SetUp() override {
    DOLI_REQUIRE_DB();
    tdb_ = std::make_unique<test::TempDatabase>();
    {
      db::PgConnection c(tdb_->conninfo());
      db::migrate(c, db::builtin_migrations());
    }
    cfg_.db_conninfo = tdb_->conninfo();
    cfg_.engines.binary = test::engine_bin();
    cfg_.engines.socket_dir = dir_.path();
    cfg_.engines.log_dir = dir_.path() / "logs";
    cfg_.engines.runs_dir = dir_.path() / "runs";
    cfg_.engines.aux.enabled = false;
    settings_ = std::make_unique<SettingsStore>(cfg_.db_conninfo);
    settings_->load();
    // Greedy, short answers: the tests compare runs.
    settings_->update(json::parse(R"({"sampler": {"temperature": 0.0}, "reasoning_effort": {"adhoc": "none"}})"));
    supervisor_ = std::make_unique<Supervisor>(cfg_.engines);
    aggregator_ = std::make_unique<Aggregator>(cfg_.db_conninfo);
    serving_.config = cfg_;
    serving_.supervisor = supervisor_.get();
    serving_.settings = settings_.get();
    serving_.queue = &queue_;
    serving_.aggregator = aggregator_.get();
    supervisor_->start();
    aggregator_->start();
    queue_.start();
    ASSERT_TRUE(supervisor_->get("llm")->wait_ready(120s)) << supervisor_->get("llm")->status().last_error;
  }
  void TearDown() override {
    queue_.stop();
    if (aggregator_) aggregator_->stop();
    if (supervisor_) supervisor_->stop();
  }
  db::PgConnection& db() {
    if (!conn_) conn_ = std::make_unique<db::PgConnection>(cfg_.db_conninfo);
    return *conn_;
  }
  std::int64_t new_chat() {
    return std::stoll(db().exec("INSERT INTO chats (title) VALUES ('t') RETURNING id").at(0, 0));
  }
  std::shared_ptr<Collector> turn(std::int64_t chat, const std::string& text, int max_tokens = 256) {
    TurnRequest r;
    r.chat_id = chat;
    r.max_tokens = max_tokens;
    r.user_message_id = std::stoll(db().exec("INSERT INTO messages (chat_id, role, content) VALUES ($1, 'user', $2) "
                                             "RETURNING id",
                                             Params{std::to_string(chat), text})
                                       .at(0, 0));
    auto out = std::make_shared<Collector>();
    EXPECT_TRUE(serving_.busy.claim(chat));
    queue_.submit(std::make_shared<ChatTurnJob>(serving_, r, out));
    return out;
  }

  test::TempDir dir_;
  std::unique_ptr<test::TempDatabase> tdb_;
  Config cfg_ = default_config();
  std::unique_ptr<db::PgConnection> conn_;
  std::unique_ptr<SettingsStore> settings_;
  std::unique_ptr<Supervisor> supervisor_;
  std::unique_ptr<Aggregator> aggregator_;
  GenerationQueue queue_;
  Serving serving_;
};

TEST_F(EngineTurn, SecondTurnReusesTheWholeConversation) {
  const auto chat = new_chat();
  auto t1 = turn(chat, "What is 2+2? Answer with just the number.");
  ASSERT_TRUE(t1->wait_closed(120s));
  ASSERT_EQ(t1->names().back(), "done") << json::dump(t1->last("error"));
  EXPECT_NE(t1->text("token").find('4'), std::string::npos) << t1->text("token");
  const auto s1 = t1->last("stats");
  EXPECT_EQ(s1.at("reused_tokens").as_int(), 0);

  auto t2 = turn(chat, "And 3+3? Just the number.");
  ASSERT_TRUE(t2->wait_closed(120s));
  ASSERT_EQ(t2->names().back(), "done") << json::dump(t2->last("error"));
  EXPECT_NE(t2->text("token").find('6'), std::string::npos) << t2->text("token");
  const auto s2 = t2->last("stats");
  EXPECT_TRUE(s2.at("prompt_from_cache").as_bool());
  // The engine holds the previous prompt and output except the last token.
  EXPECT_EQ(s2.at("reused_tokens").as_int(),
            s1.at("prompt_tokens").as_int() + s1.at("output_tokens").as_int() - 1);
  std::printf("[turn 1: prompt %lld, ttft %.1f ms | turn 2: prompt %lld, reused %lld, ttft %.1f ms]\n",
              static_cast<long long>(s1.at("prompt_tokens").as_int()), s1.at("timings").at("ttft_ms").as_double(),
              static_cast<long long>(s2.at("prompt_tokens").as_int()),
              static_cast<long long>(s2.at("reused_tokens").as_int()), s2.at("timings").at("ttft_ms").as_double());

  // Rendering from the database gives the same tokens the engine holds.
  serving_.tokens.clear();
  auto t3 = turn(chat, "And 4+4? Just the number.");
  ASSERT_TRUE(t3->wait_closed(120s));
  const auto s3 = t3->last("stats");
  EXPECT_FALSE(s3.at("prompt_from_cache").as_bool());
  std::printf("[turn 3 rendered from the database: prompt %lld, reused %lld]\n",
              static_cast<long long>(s3.at("prompt_tokens").as_int()),
              static_cast<long long>(s3.at("reused_tokens").as_int()));
}

TEST_F(EngineTurn, CancelWithinATokenThenContinue) {
  const auto chat = new_chat();
  auto t = turn(chat, "Count from 1 to 1000, one number per line, nothing else.", 4000);
  // Wait for 20 answer tokens.
  ASSERT_TRUE(test::eventually(
      [&] {
        int n = 0;
        for (const auto& e : t->events()) n += e.first == "token";
        return n >= 20;
      },
      120s));
  const std::size_t before = t->events().size();
  const auto t0 = Clock::now();
  ASSERT_GT(queue_.cancel_active(), 0);
  ASSERT_TRUE(t->wait_closed(10s));
  const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  const auto events = t->events();
  int after = 0;
  for (std::size_t i = before; i < events.size(); ++i)
    after += events[i].first == "token" || events[i].first == "reasoning";
  std::printf("[cancel: closed after %.1f ms, %d token(s) after the cancel]\n", ms, after);
  EXPECT_LE(after, 2);
  EXPECT_LT(ms, 500);
  EXPECT_EQ(t->last("done").at("stop_reason").as_string(), "cancelled");

  // The cancelled turn is closed off; the next turn reuses everything.
  auto t2 = turn(chat, "Stop. What is 5+5? Just the number.");
  ASSERT_TRUE(t2->wait_closed(120s));
  ASSERT_EQ(t2->names().back(), "done");
  const auto s1 = t->last("stats"), s2 = t2->last("stats");
  EXPECT_TRUE(s2.at("prompt_from_cache").as_bool());
  EXPECT_GT(s2.at("reused_tokens").as_int(), s1.at("prompt_tokens").as_int());
}

TEST_F(EngineTurn, EngineKilledMidTurnRecoversWithoutServerRestart) {
  const auto chat = new_chat();
  auto t = turn(chat, "Count from 1 to 1000, one number per line, nothing else.", 4000);
  ASSERT_TRUE(t->wait_event("token", 120s));
  const auto pid = supervisor_->get("llm")->status().pid;
  const auto t0 = Clock::now();
  ::kill(pid, SIGKILL);
  ASSERT_TRUE(t->wait_closed(10s));
  EXPECT_EQ(t->last("error").at("code").as_string(), kErrDisconnected);
  auto t2 = turn(chat, "What is 2+2? Just the number.");
  ASSERT_TRUE(t2->wait_closed(180s));
  ASSERT_EQ(t2->names().back(), "done") << json::dump(t2->last("error"));
  const double s = std::chrono::duration<double>(Clock::now() - t0).count();
  std::printf("[kill -9 to the next answer: %.2f s]\n", s);
  EXPECT_NE(supervisor_->get("llm")->status().pid, pid);
  EXPECT_EQ(t2->last("stats").at("reused_tokens").as_int(), 0);
}

TEST_F(EngineTurn, AggregatesAndReplay) {
  const auto chat = new_chat();
  auto t = turn(chat, "Name three primary colours, comma separated.");
  ASSERT_TRUE(t->wait_closed(120s));
  ASSERT_EQ(t->names().back(), "done");
  const auto run_id = t->last("done").at("run_id").as_int();
  const auto out_tokens = t->last("stats").at("output_tokens").as_int();
  ASSERT_TRUE(aggregator_->wait_idle(30s));
  const auto a = db().exec(
      "SELECT r.frame_count, (a.throughput_breakdown->>'tokens')::int, a.throughput_breakdown->>'wall_ms_per_token' "
      "FROM runs r JOIN run_aggregates a ON a.run_id = r.id WHERE r.id = $1",
      Params{std::to_string(run_id)});
  ASSERT_EQ(a.rows(), 1);
  EXPECT_EQ(std::stoll(a.at(0, 0)), out_tokens - 1);
  std::printf("[real run: %lld frames, %.2f ms per token]\n", static_cast<long long>(std::stoll(a.at(0, 0))),
              std::stod(a.at(0, 2)));

  std::promise<json::Value> p;
  queue_.submit(std::make_shared<ReplayJob>(serving_, run_id, [&p](const json::Value& v) { p.set_value(v); }));
  auto f = p.get_future();
  ASSERT_EQ(f.wait_for(120s), std::future_status::ready);
  const auto r = f.get();
  ASSERT_TRUE(r.at("ok").as_bool()) << json::dump(r);
  EXPECT_TRUE(r.at("exact_expected").as_bool());
  EXPECT_TRUE(r.at("match").as_bool()) << json::dump(r);
}

}  // namespace
}  // namespace doli::server
