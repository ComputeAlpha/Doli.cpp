// Chat turns against the real LLM engine (label gpu): prefix reuse through
// the real chat template, cancellation within a token, an engine killed
// mid-turn, run aggregates from real frames, and replay. Needs both cards
// (or DOLI_TEST_LLM_ARGS="--devices ...") and the models in ~/models
// (deploy/models.md); a database (deploy/postgres.md).

#include <gtest/gtest.h>

#include <cstdlib>
#include <fstream>
#include <sstream>
#include <signal.h>

#include <future>

#include "chat_test_support.h"
#include "db/migrate.h"
#include "db/pg.h"
#include "gen/chat_turn.h"
#include "gen/control_jobs.h"
#include "agent/web.h"
#include "gen/queue.h"
#include "store/settings.h"
#include "supervisor/supervisor.h"
#include "telemetry/aggregator.h"
#include "test_support.h"

#include "gen/serving.h"

// Built twice: for Inkling 2 Mini, and with DOLI_CHAT_TURN_QWEN4 for Qwen4
// 35B-A3B (profile qwen4-35b-a3b, 64k, reasoning off), so the same turns run
// under both models (qwen4_spec Q7).
#ifdef DOLI_CHAT_TURN_QWEN4
#define EngineTurn Qwen4EngineTurn
#endif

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
    // DOLI_TEST_LLM_ARGS: extra engine arguments, space-separated, e.g.
    // "--devices cpu --mode 32k" to run these turns in another hardware
    // configuration (qwen4 spec 17.1).
    if (const char* extra = std::getenv("DOLI_TEST_LLM_ARGS")) {
      std::istringstream in(extra);
      for (std::string a; in >> a;) {
        if (a == "cpu") slow_ = 8;  // decode about 6x slower than on the cards
        cfg_.engines.llm.args.push_back(a);
      }
    }
#ifdef DOLI_CHAT_TURN_QWEN4
    cfg_.model = "qwen4-35b-a3b";
#endif
    settings_ = std::make_unique<SettingsStore>(cfg_.db_conninfo, cfg_.profile());
    settings_->load();
    // Greedy, short answers: the tests compare runs.
#ifdef DOLI_CHAT_TURN_QWEN4
    settings_->update(json::parse(R"({"sampler": {"temperature": 0.0}, "reasoning_effort": {"adhoc": "off"},
                                      "context_mode": "64k"})"));
#else
    settings_->update(json::parse(R"({"sampler": {"temperature": 0.0}, "reasoning_effort": {"adhoc": "none"}})"));
#endif
    // Failure injection (M3.5): a test writes a token count to this file to
    // make the engine's next generation fail like a lost GPU.
    ::setenv("DOLI_INJECT_CUDA_FAULT_FILE", fault_file().c_str(), 1);
    supervisor_ = std::make_unique<Supervisor>(cfg_.engines);
    // The model, mode and drafter flags from the profile and settings, as doli-server passes them.
    supervisor_->get("llm")->set_args_provider([this] { return llm_engine_args(settings_->get(), settings_->profile()); });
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
  std::string fault_file() const { return (dir_.path() / "inject-cuda-fault").string(); }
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
  int slow_ = 1;  // generation waits scale by this (the CPU configuration)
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
      120s * slow_));
  const std::size_t before = t->events().size();
  std::printf("[before the cancel: %zu reasoning bytes; reasoning starts: %s]\n", t->text("reasoning").size(),
              t->text("reasoning").substr(0, 200).c_str());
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
  ASSERT_TRUE(t->wait_event("token", 120s * slow_));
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

// M3.5 failure injection: a CUDA fault in the middle of an answer (what a GPU
// reset or Xid error looks like to the engine). The engine reports
// cuda_fault, exits with 4, and the supervisor restarts it at once; the chat
// goes on.
TEST_F(EngineTurn, CudaFaultMidTurnRestartsTheEngine) {
  const auto chat = new_chat();
  const auto pid = supervisor_->get("llm")->status().pid;
  std::ofstream(fault_file()) << 5;
  auto t = turn(chat, "Count from 1 to 100, one number per line, nothing else.", 400);
  ASSERT_TRUE(t->wait_closed(120s));
  ASSERT_EQ(t->names().back(), "error");
  EXPECT_EQ(t->last("error").at("code").as_string(), "cuda_fault") << json::dump(t->last("error"));
  const auto t0 = Clock::now();
  auto t2 = turn(chat, "What is 2+2? Just the number.");
  ASSERT_TRUE(t2->wait_closed(180s));
  ASSERT_EQ(t2->names().back(), "done") << json::dump(t2->last("error"));
  std::printf("[CUDA fault to the next answer: %.2f s]\n", std::chrono::duration<double>(Clock::now() - t0).count());
  const auto st = supervisor_->get("llm")->status();
  EXPECT_NE(st.pid, pid);
  EXPECT_FALSE(std::filesystem::exists(fault_file()));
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

// --- M2.2: the agent loop with the real model -------------------------------------------

class FactWeb : public WebClient {
 public:
  std::atomic<int> calls{0};
  std::string last_body;
  HttpResult post_json(const std::string&, const std::string& body, const std::string&, std::chrono::milliseconds,
                       const std::function<bool()>&) override {
    ++calls;
    last_body = body;
    return {200,
            R"({"results": [{"title": "Doli project FAQ", "url": "https://doli-project.org/faq",
                "content": "The Doli project's mascot is a purple owl named Pim, chosen in 2026."}]})",
            "", -1};
  }
};

TEST_F(EngineTurn, NativeToolCallRoundTrip) {
  auto web = std::make_shared<FactWeb>();
  serving_.web = web;
  settings_->update(json::parse(R"({"web_search": {"api_key": "k"}})"));
  const auto chat = new_chat();
  db().exec("UPDATE chats SET web_search_enabled = true WHERE id = $1", Params{std::to_string(chat)});
  auto t = turn(chat, "Use the web_search tool to find the name of the Doli project's mascot, then tell me the name.",
                1024);
  ASSERT_TRUE(t->wait_closed(180s));
  ASSERT_EQ(t->names().back(), "done") << json::dump(t->last("error"));
  const auto done = t->last("done");
  int calls = 0, valid = 0;
  for (const auto& e : t->events()) {
    if (e.first != "tool_call") continue;
    ++calls;
    valid += e.second.at("valid").as_bool() && e.second.at("name").as_string() == "web_search";
  }
  std::printf("[tool loop: %lld rounds, %d call(s), %d valid, stop %s; search body %s]\n",
              static_cast<long long>(done.at("rounds").as_int()), calls, valid,
              done.at("stop_reason").as_string().c_str(), web->last_body.c_str());
  std::printf("[final answer: %s]\n", t->text("token").substr(0, 300).c_str());
  EXPECT_GE(calls, 1);
  EXPECT_EQ(valid, calls);
  EXPECT_GE(web->calls.load(), 1);
  EXPECT_GE(done.at("rounds").as_int(), 2);
  EXPECT_EQ(done.at("stop_reason").as_string(), "stop");
  EXPECT_NE(t->text("token").find("Pim"), std::string::npos) << t->text("token");
  const auto st = t->last("stats");
  EXPECT_TRUE(st.at("prompt_from_cache").as_bool());
  const auto gv = st.at("timings").find("grammar_violations");
  ASSERT_NE(gv, nullptr);
  EXPECT_EQ(gv->as_int(), 0);
  // Round 2 reused round 1 exactly.
  const auto r1 = db().exec("SELECT prompt_tokens, output_tokens FROM runs WHERE chat_id = $1 AND round = 1",
                            Params{std::to_string(chat)});
  EXPECT_EQ(db().exec("SELECT reused_tokens FROM runs WHERE chat_id = $1 AND round = 2", Params{std::to_string(chat)})
                .at(0, 0),
            std::to_string(std::stoll(r1.at(0, 0)) + std::stoll(r1.at(0, 1)) - 1));
  std::printf("[round 2: prompt %lld, reused %lld, ttft %.1f ms]\n",
              static_cast<long long>(st.at("prompt_tokens").as_int()),
              static_cast<long long>(st.at("reused_tokens").as_int()), st.at("timings").at("ttft_ms").as_double());
}

TEST_F(EngineTurn, SummarisesWithTheRealModel) {
  // History share at 64K with 128-token replies: 65,536 - 16,384 - 45,056 - 128 = 3,968 tokens;
  // each message below is ~2,800, so turns 2 and 3 summarise (the second on top of the first).
  settings_->update(json::parse(R"({"budget": {"system_tools": 16384, "retrieved": 45056}})"));
  const auto chat = new_chat();
  const std::string facts[] = {
      "My name is Ravi and I am planning a garden. Remember: the plot is 6 by 4 metres and faces south.",
      "I want tomatoes, basil and beans. My budget is 120 euros.",
      "The soil is clay. My neighbour Anna offered compost."};
  std::string filler;
  for (int i = 0; i < 250; ++i) filler += "Background note " + std::to_string(i) + ": nothing important here. ";
  std::shared_ptr<Collector> t;
  int summarised = 0;
  for (const auto& f : facts) {
    t = turn(chat, f + "\n\n" + filler + "\n\nReply with one short sentence.", 128);
    ASSERT_TRUE(t->wait_closed(180s));
    ASSERT_EQ(t->names().back(), "done") << json::dump(t->last("error"));
    for (const auto& e : t->events())
      summarised += e.first == "status" && e.second.at("state").as_string() == "summarised";
    const auto st = t->last("stats");
    std::printf("[turn: history %lld of %lld, prompt %lld]\n",
                static_cast<long long>(st.at("turn").at("history_tokens").as_int()),
                static_cast<long long>(st.at("budget").at("history").as_int()),
                static_cast<long long>(st.at("prompt_tokens").as_int()));
  }
  EXPECT_EQ(summarised, 2);
  const auto s = db().exec("SELECT content FROM messages WHERE chat_id = $1 AND pinned ORDER BY id DESC LIMIT 1",
                           Params{std::to_string(chat)});
  ASSERT_EQ(s.rows(), 1);
  std::printf("[summary: %s]\n", s.at(0, 0).substr(0, 600).c_str());
  auto q = turn(chat, "What size is my plot and what is my budget? Answer briefly.", 256);
  ASSERT_TRUE(q->wait_closed(180s));
  ASSERT_EQ(q->names().back(), "done");
  std::printf("[after the summary: %s]\n", q->text("token").c_str());
  const auto a = q->text("token");
  EXPECT_NE(a.find("120"), std::string::npos) << a;
}

}  // namespace
}  // namespace doli::server
