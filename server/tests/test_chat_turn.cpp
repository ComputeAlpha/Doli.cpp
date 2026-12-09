// Chat turns end to end below HTTP: a throw-away database, the fake engine
// under the real supervisor, the generation queue and ChatTurnJob. Covers
// the event sequence, storage, prefix reuse across turns, images, context
// limits, cancellation, an engine crash mid-turn and run aggregates.
// Label: db.

#include <gtest/gtest.h>

#include <condition_variable>
#include <future>
#include <filesystem>
#include <mutex>

#include "chat/images.h"
#include "db/migrate.h"
#include "db/pg.h"
#include "gen/chat_turn.h"
#include "gen/control_jobs.h"
#include "gen/queue.h"
#include "gen/serving.h"
#include "store/settings.h"
#include "supervisor/supervisor.h"
#include "telemetry/aggregator.h"
#include "chat_test_support.h"
#include "test_support.h"

namespace doli::server {
namespace {

using namespace std::chrono_literals;
using Params = std::vector<std::optional<std::string>>;

TurnRequest max_tokens(int n) {
  TurnRequest r;
  r.max_tokens = n;
  return r;
}

TurnRequest request(std::int64_t chat, std::int64_t message) {
  TurnRequest r;
  r.chat_id = chat;
  r.user_message_id = message;
  return r;
}

class ChatTurnTest : public ::testing::Test {
 protected:
  void SetUp() override {
    DOLI_REQUIRE_DB();
    tdb_ = std::make_unique<test::TempDatabase>();
    {
      db::PgConnection c(tdb_->conninfo());
      db::migrate(c, db::builtin_migrations());
    }
    cfg_.db_conninfo = tdb_->conninfo();
    cfg_.engines.binary = test::fake_engine_bin();
    cfg_.engines.socket_dir = dir_.path();
    cfg_.engines.log_dir = dir_.path() / "logs";
    cfg_.engines.runs_dir = dir_.path() / "runs";
    cfg_.engines.ping_interval = 200ms;
    cfg_.engines.ping_timeout = 100ms;
    cfg_.engines.restart.backoff_initial = 50ms;
    cfg_.engines.restart.backoff_max = 200ms;
    cfg_.engines.llm.args = {"--token-ms", "1"};
    cfg_.engines.llm.startup_timeout = 5s;
    cfg_.engines.aux.enabled = false;
  }

  void start(std::vector<std::string> extra = {}) {
    for (auto& a : extra) cfg_.engines.llm.args.push_back(a);
    settings_ = std::make_unique<SettingsStore>(cfg_.db_conninfo);
    settings_->load();
    supervisor_ = std::make_unique<Supervisor>(cfg_.engines);
    aggregator_ = std::make_unique<Aggregator>(cfg_.db_conninfo);
    serving_ = std::make_unique<Serving>();
    serving_->config = cfg_;
    serving_->supervisor = supervisor_.get();
    serving_->settings = settings_.get();
    serving_->queue = &queue_;
    serving_->aggregator = aggregator_.get();
    supervisor_->start();
    aggregator_->start();
    queue_.start();
    ASSERT_TRUE(supervisor_->get("llm")->wait_ready(5s));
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
  std::int64_t new_chat(const std::string& mode = "64k") {
    return std::stoll(db().exec("INSERT INTO chats (title, context_mode) VALUES ('t', $1) RETURNING id",
                                Params{mode})
                          .at(0, 0));
  }
  std::int64_t user_message(std::int64_t chat, const std::string& text) {
    return std::stoll(db().exec("INSERT INTO messages (chat_id, role, content) VALUES ($1, 'user', $2) RETURNING id",
                                Params{std::to_string(chat), text})
                          .at(0, 0));
  }
  std::shared_ptr<Collector> turn(std::int64_t chat, const std::string& text, TurnRequest extra = {}) {
    extra.chat_id = chat;
    extra.user_message_id = user_message(chat, text);
    return submit(extra);
  }
  std::shared_ptr<Collector> submit(const TurnRequest& r) {
    auto out = std::make_shared<Collector>();
    EXPECT_TRUE(serving_->busy.claim(r.chat_id));
    queue_.submit(std::make_shared<ChatTurnJob>(*serving_, r, out));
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
  std::unique_ptr<Serving> serving_;
};

TEST_F(ChatTurnTest, StreamsStoresAndReusesThePrefix) {
  start();
  const auto chat = new_chat();
  auto t1 = turn(chat, "hello");
  ASSERT_TRUE(t1->wait_closed(10s));
  const auto names = t1->names();
  ASSERT_FALSE(names.empty());
  EXPECT_EQ(names.front(), "queue");
  EXPECT_EQ(names.back(), "done");
  EXPECT_EQ(t1->text("token"), "Echo: hello");
  EXPECT_EQ(t1->text("reasoning"), "The user wrote 5 bytes.");
  const auto done = t1->last("done");
  EXPECT_EQ(done.at("stop_reason").as_string(), "stop");
  const auto stats = t1->last("stats");
  EXPECT_EQ(stats.at("reused_tokens").as_int(), 0);
  EXPECT_FALSE(stats.at("prompt_from_cache").as_bool());
  EXPECT_GT(stats.at("reasoning_tokens").as_int(), 0);
  EXPECT_EQ(stats.at("answer_tokens").as_int(), static_cast<std::int64_t>(std::string("Echo: hello").size()));
  std::vector<std::string> states;
  for (const auto& [n, d] : t1->events())
    if (n == "status") states.push_back(d.at("state").as_string());
  EXPECT_EQ(states, (std::vector<std::string>{"prompt", "prefill", "generating", "saving"}));

  // Stored: the assistant message and its run.
  const auto m = db().exec("SELECT role, content, reasoning, status, run_id FROM messages WHERE id = $1",
                           Params{std::to_string(done.at("message_id").as_int())});
  ASSERT_EQ(m.rows(), 1);
  EXPECT_EQ(m.at(0, 0), "assistant");
  EXPECT_EQ(m.at(0, 1), "Echo: hello");
  EXPECT_EQ(m.at(0, 2), "The user wrote 5 bytes.");
  EXPECT_EQ(m.at(0, 3), "complete");
  EXPECT_EQ(std::stoll(m.at(0, 4)), done.at("run_id").as_int());
  const auto r = db().exec(
      "SELECT kind, stop_reason, engine_build, plan_id, context_mode, trace_path, sampler->>'seed', "
      "reasoning_effort, timings ? 'ttft_ms' FROM runs WHERE id = $1",
      Params{std::to_string(done.at("run_id").as_int())});
  EXPECT_EQ(r.at(0, 0), "chat");
  EXPECT_EQ(r.at(0, 1), "stop");
  EXPECT_EQ(r.at(0, 2), "fake");
  EXPECT_EQ(r.at(0, 3).rfind("64k-", 0), 0u);
  EXPECT_EQ(r.at(0, 4), "64k");
  EXPECT_TRUE(std::filesystem::exists(r.at(0, 5)));
  EXPECT_FALSE(r.at(0, 6).empty());  // a seed is always recorded
  EXPECT_EQ(r.at(0, 7), "low");      // ad hoc chat default (spec 8.3)
  EXPECT_EQ(r.at(0, 8), "t");

  // Second turn: the prompt continues exactly what the engine holds.
  auto t2 = turn(chat, "again");
  ASSERT_TRUE(t2->wait_closed(10s));
  EXPECT_EQ(t2->text("token"), "Echo: again");
  const auto s2 = t2->last("stats");
  EXPECT_TRUE(s2.at("prompt_from_cache").as_bool());
  EXPECT_GT(s2.at("reused_tokens").as_int(), 0);
  EXPECT_EQ(s2.at("reused_tokens").as_int() + 1, stats.at("prompt_tokens").as_int() + stats.at("output_tokens").as_int());

  // Aggregates are computed in the background.
  ASSERT_TRUE(aggregator_->wait_idle(5s));
  const auto a = db().exec(
      "SELECT r.frame_count, (a.expert_hist->'tokens'->>'answer')::int, (a.throughput_breakdown->>'tokens')::int "
      "FROM runs r JOIN run_aggregates a ON a.run_id = r.id WHERE r.id = $1",
      Params{std::to_string(done.at("run_id").as_int())});
  ASSERT_EQ(a.rows(), 1);
  EXPECT_EQ(std::stoll(a.at(0, 0)), stats.at("output_tokens").as_int() - 1);
  EXPECT_GT(std::stoll(a.at(0, 1)), 5);
  EXPECT_EQ(a.at(0, 2), a.at(0, 0));
}

TEST_F(ChatTurnTest, RendersFromTheDatabaseWithoutTheCache) {
  start();
  const auto chat = new_chat();
  ASSERT_TRUE(turn(chat, "one")->wait_closed(10s));
  serving_->tokens.clear();  // e.g. after a server restart
  auto t = turn(chat, "two");
  ASSERT_TRUE(t->wait_closed(10s));
  EXPECT_EQ(t->text("token"), "Echo: two");
  EXPECT_FALSE(t->last("stats").at("prompt_from_cache").as_bool());
  // The rendering matches what the engine held, so the prefix is still reused.
  EXPECT_GT(t->last("stats").at("reused_tokens").as_int(), 0);
}

TEST_F(ChatTurnTest, ToolCallsAreStreamedAndStored) {
  start();
  const auto chat = new_chat();
  auto t = turn(chat, "please [tool]");
  ASSERT_TRUE(t->wait_closed(10s));
  const auto call = t->last("tool_call");
  ASSERT_TRUE(call.is_object());
  EXPECT_EQ(call.at("name").as_string(), "lookup");
  EXPECT_EQ(call.at("arguments").at("q").as_string(), "x");
  EXPECT_TRUE(call.at("valid").as_bool());
  const auto m = db().exec("SELECT tool_calls->0->>'name', content FROM messages WHERE id = $1",
                           Params{std::to_string(t->last("done").at("message_id").as_int())});
  EXPECT_EQ(m.at(0, 0), "lookup");
  EXPECT_EQ(m.at(0, 1), "");
  // The next turn renders the stored call back into the prompt.
  auto t2 = turn(chat, "thanks");
  ASSERT_TRUE(t2->wait_closed(10s));
  EXPECT_EQ(t2->last("done").at("stop_reason").as_string(), "stop");
}

TEST_F(ChatTurnTest, QueuesTurnsOfDifferentChatsInOrder) {
  start({"--token-ms", "5"});
  const auto a = new_chat(), b = new_chat(), c = new_chat();
  auto ta = turn(a, "first [long]", max_tokens(60));
  auto tb = turn(b, "second");
  auto tc = turn(c, "third");
  ASSERT_TRUE(ta->wait_closed(10s));
  ASSERT_TRUE(tb->wait_closed(10s));
  ASSERT_TRUE(tc->wait_closed(10s));
  // c waited behind a and b: told position 2, then 1.
  std::vector<std::int64_t> pos;
  for (const auto& [n, d] : tc->events())
    if (n == "queue") pos.push_back(d.at("position").as_int());
  EXPECT_EQ(pos, (std::vector<std::int64_t>{2, 1}));
  EXPECT_EQ(ta->last("done").at("stop_reason").as_string(), "length");
  EXPECT_EQ(tc->text("token"), "Echo: third");
  // The busy marks were released.
  EXPECT_FALSE(serving_->busy.busy(a));
  EXPECT_FALSE(serving_->busy.busy(c));
}

TEST_F(ChatTurnTest, CancelStopsWithinATokenAndKeepsThePartialAnswer) {
  start({"--token-ms", "20"});
  const auto chat = new_chat();
  auto t = turn(chat, "go [long]");
  ASSERT_TRUE(t->wait_event("token", 5s));
  const auto active = queue_.snapshot().at("active");
  ASSERT_TRUE(active.is_object());
  const auto t0 = std::chrono::steady_clock::now();
  EXPECT_EQ(queue_.cancel_active(), active.at("job_id").as_int());
  ASSERT_TRUE(t->wait_closed(5s));
  const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  EXPECT_LT(ms, 500);
  const auto done = t->last("done");
  EXPECT_EQ(done.at("stop_reason").as_string(), "cancelled");
  const auto m = db().exec("SELECT status, content FROM messages WHERE id = $1",
                           Params{std::to_string(done.at("message_id").as_int())});
  EXPECT_EQ(m.at(0, 0), "cancelled");
  const std::string partial = m.at(0, 1);
  EXPECT_FALSE(partial.empty());
  const std::string full = "Echo: go [long]";  // then " more" until cancelled
  EXPECT_TRUE(partial.size() <= full.size() ? full.compare(0, partial.size(), partial) == 0
                                            : partial.rfind(full, 0) == 0)
      << partial;
  // The chat continues after a cancelled turn (closing tokens appended).
  auto t2 = turn(chat, "next");
  ASSERT_TRUE(t2->wait_closed(10s));
  EXPECT_EQ(t2->text("token"), "Echo: next");
  EXPECT_GT(t2->last("stats").at("reused_tokens").as_int(), 0);
}

TEST_F(ChatTurnTest, ClientGoneCancelsTheTurn) {
  start({"--token-ms", "20"});
  const auto chat = new_chat();
  auto t = turn(chat, "go [long]");
  ASSERT_TRUE(t->wait_event("token", 5s));
  t->go_away();
  ASSERT_TRUE(queue_.wait_idle(5s));
  const auto m = db().exec("SELECT status FROM messages WHERE chat_id = $1 AND role = 'assistant'",
                           Params{std::to_string(chat)});
  ASSERT_EQ(m.rows(), 1);
  EXPECT_EQ(m.at(0, 0), "cancelled");
}

TEST_F(ChatTurnTest, CancelWhileQueuedStoresNothing) {
  start({"--token-ms", "20"});
  const auto a = new_chat(), b = new_chat();
  auto ta = turn(a, "busy [long]");
  ASSERT_TRUE(ta->wait_event("token", 5s));
  auto tb = turn(b, "waiting");
  ASSERT_TRUE(tb->wait_event("queue", 2s));
  const auto waiting = queue_.snapshot().at("waiting");
  ASSERT_EQ(waiting.size(), 1u);
  EXPECT_TRUE(queue_.cancel(waiting.at(0).at("job_id").as_int()));
  ASSERT_TRUE(tb->wait_closed(2s));
  EXPECT_EQ(tb->last("done").at("stop_reason").as_string(), "cancelled");
  EXPECT_TRUE(tb->last("done").at("message_id").is_null());
  EXPECT_FALSE(serving_->busy.busy(b));
  queue_.cancel_active();
  ASSERT_TRUE(ta->wait_closed(5s));
  EXPECT_EQ(db().exec("SELECT count(*) FROM messages WHERE chat_id = $1 AND role = 'assistant'",
                      Params{std::to_string(b)})
                .at(0, 0),
            "0");
}

TEST_F(ChatTurnTest, EngineCrashMidTurnIsAnErrorAndTheNextTurnWorks) {
  start();
  const auto chat = new_chat();
  auto t = turn(chat, "boom [crash]");
  ASSERT_TRUE(t->wait_closed(10s));
  EXPECT_EQ(t->names().back(), "error");
  const auto err = t->last("error");
  EXPECT_EQ(err.at("code").as_string(), kErrDisconnected);
  ASSERT_TRUE(err.at("message_id").is_int());
  const auto m = db().exec("SELECT status, error IS NOT NULL FROM messages WHERE id = $1",
                           Params{std::to_string(err.at("message_id").as_int())});
  EXPECT_EQ(m.at(0, 0), "error");
  EXPECT_EQ(m.at(0, 1), "t");
  // The supervisor restarts the engine; the chat state is in the database.
  auto t2 = turn(chat, "after");
  ASSERT_TRUE(t2->wait_closed(15s));
  EXPECT_EQ(t2->text("token"), "Echo: after");
  EXPECT_EQ(t2->last("stats").at("reused_tokens").as_int(), 0);  // the new engine holds nothing
  EXPECT_GE(supervisor_->get("llm")->status().starts, 2);
}

TEST_F(ChatTurnTest, ContextLimits) {
  start({"--max-ctx", "400"});
  const auto chat = new_chat();
  // Room is clamped: the prompt fits, max_tokens shrinks.
  auto t = turn(chat, "short", max_tokens(1000));
  ASSERT_TRUE(t->wait_closed(10s));
  const auto st = t->last("stats");
  EXPECT_TRUE(st.at("max_tokens_clamped").as_bool());
  EXPECT_EQ(st.at("max_ctx").as_int(), 400);
  // A prompt that leaves less than 256 tokens is refused.
  auto t2 = turn(chat, std::string(300, 'x'));
  ASSERT_TRUE(t2->wait_closed(10s));
  EXPECT_EQ(t2->last("error").at("code").as_string(), "context_overflow");
}

TEST_F(ChatTurnTest, ImagesAreSentWithEveryTurn) {
  start();
  const auto chat = new_chat();
  const auto uid = user_message(chat, "what is this?");
  const std::string png = base64_decode(
      "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAIAAAB7QOjdAAAADUlEQVR4nGP4zwAE/wEHAAH/4iOeWQAAAABJRU5ErkJggg==");
  db().exec("INSERT INTO images (message_id, ordinal, mime, width, height, tokens, bytes, data) "
            "VALUES ($1, 0, 'image/png', 2, 1, 1, $2, decode($3, 'base64'))",
            Params{std::to_string(uid), std::to_string(png.size()), base64_encode(png)});
  auto t = submit(request(chat, uid));
  ASSERT_TRUE(t->wait_closed(10s));
  EXPECT_EQ(t->names().back(), "done");
  EXPECT_EQ(t->last("stats").at("images").at("count").as_int(), 1);
  // The fake engine checks one image per placeholder: a second turn resends it.
  auto t2 = turn(chat, "and now?");
  ASSERT_TRUE(t2->wait_closed(10s));
  EXPECT_EQ(t2->names().back(), "done");
  EXPECT_EQ(t2->last("stats").at("images").at("count").as_int(), 1);
}

TEST_F(ChatTurnTest, ChatModeSwitchesTheEngineUp) {
  start();
  const auto chat = new_chat("128k");
  auto t = turn(chat, "big");
  ASSERT_TRUE(t->wait_closed(10s));
  std::vector<std::string> states;
  for (const auto& [n, d] : t->events())
    if (n == "status") states.push_back(d.at("state").as_string());
  ASSERT_FALSE(states.empty());
  EXPECT_EQ(states.front(), "switching_mode");
  EXPECT_EQ(t->last("stats").at("context_mode").as_string(), "128k");
  EXPECT_EQ(settings_->get().at("context_mode").as_string(), "128k");
  // A 32k chat runs in the bigger mode without switching down.
  auto t2 = turn(new_chat("32k"), "small");
  ASSERT_TRUE(t2->wait_closed(10s));
  EXPECT_EQ(t2->last("stats").at("context_mode").as_string(), "128k");
}

TEST_F(ChatTurnTest, DeletedChatEndsWithNotFound) {
  start({"--token-ms", "20"});
  const auto chat = new_chat();
  auto t = turn(chat, "go [long]", max_tokens(40));
  ASSERT_TRUE(t->wait_event("token", 5s));
  db().exec("DELETE FROM chats WHERE id = $1", Params{std::to_string(chat)});
  ASSERT_TRUE(t->wait_closed(10s));
  EXPECT_EQ(t->last("error").at("code").as_string(), "not_found");
}

// Runs a control job and waits for its outcome.
json::Value run_job(GenerationQueue& q, const std::function<std::shared_ptr<Job>(JobCallback)>& make) {
  std::promise<json::Value> p;
  auto f = p.get_future();
  q.submit(make([&p](const json::Value& v) { p.set_value(v); }));
  if (f.wait_for(30s) != std::future_status::ready) return job_failure("test", "timeout");
  return f.get();
}

TEST_F(ChatTurnTest, ModeJobSwitchesAndPersists) {
  start();
  const auto r = run_job(queue_, [&](JobCallback cb) {
    return std::make_shared<ModeJob>(*serving_, "32k", json::Value(), cb);
  });
  ASSERT_TRUE(r.at("ok").as_bool()) << json::dump(r);
  EXPECT_EQ(r.at("mode").as_string(), "32k");
  EXPECT_EQ(settings_->get().at("context_mode").as_string(), "32k");
  const auto bad = run_job(queue_, [&](JobCallback cb) {
    return std::make_shared<ModeJob>(*serving_, "7k", json::Value(), cb);
  });
  EXPECT_FALSE(bad.at("ok").as_bool());
  EXPECT_EQ(bad.at("code").as_string(), "bad_request");
}

TEST_F(ChatTurnTest, RestartJobBringsUpANewProcess) {
  start();
  const auto pid = supervisor_->get("llm")->status().pid;
  const auto r = run_job(queue_, [&](JobCallback cb) {
    return std::make_shared<RestartJob>(*serving_, "test", cb);
  });
  ASSERT_TRUE(r.at("ok").as_bool()) << json::dump(r);
  EXPECT_NE(r.at("pid").as_int(), pid);
}

TEST_F(ChatTurnTest, ReplayReproducesARun) {
  start();
  const auto chat = new_chat();
  auto t = turn(chat, "replay me");
  ASSERT_TRUE(t->wait_closed(10s));
  const auto run_id = t->last("done").at("run_id").as_int();
  const auto r = run_job(queue_, [&](JobCallback cb) {
    return std::make_shared<ReplayJob>(*serving_, run_id, cb);
  });
  ASSERT_TRUE(r.at("ok").as_bool()) << json::dump(r);
  EXPECT_TRUE(r.at("match").as_bool());
  EXPECT_TRUE(r.at("exact_expected").as_bool());
  EXPECT_EQ(r.at("replay_tokens").as_int(), r.at("original_tokens").as_int());
  const auto row = db().exec("SELECT kind, replay_of, chat_id IS NULL FROM runs WHERE id = $1",
                             Params{std::to_string(r.at("run_id").as_int())});
  EXPECT_EQ(row.at(0, 0), "replay");
  EXPECT_EQ(std::stoll(row.at(0, 1)), run_id);
  EXPECT_EQ(row.at(0, 2), "t");
  const auto missing = run_job(queue_, [&](JobCallback cb) {
    return std::make_shared<ReplayJob>(*serving_, 999999, cb);
  });
  EXPECT_EQ(missing.at("code").as_string(), "not_found");
}

}  // namespace
}  // namespace doli::server
