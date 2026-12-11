// EngineClient and Supervisor against doli-fake-engine (label unit): the
// protocol client, request routing, cancellation, disconnects, and every
// supervisor path (crash, failed start, hang, orphan, manual restart).

#include <gtest/gtest.h>

#include <fstream>
#include <future>
#include <mutex>
#include <vector>

#include "supervisor/engine_client.h"
#include "supervisor/supervisor.h"
#include "test_support.h"

namespace doli::server {
namespace {

using namespace std::chrono_literals;
using test::Child;
using test::eventually;
using test::TempDir;

json::Value msg(const std::string& type) {
  json::Value m = json::Object{};
  m.set("type", type);
  return m;
}

// A fake engine process on a fresh socket.
struct FakeEngine {
  TempDir dir;
  std::string socket = (dir.path() / "doli-llm.sock").string();
  std::unique_ptr<Child> child;

  explicit FakeEngine(std::vector<std::string> extra = {}, const std::string& role = "llm") {
    if (role != "llm") socket = (dir.path() / ("doli-" + role + ".sock")).string();
    std::vector<std::string> args = {test::fake_engine_bin(), "--role", role, "--socket", socket};
    args.insert(args.end(), extra.begin(), extra.end());
    child = std::make_unique<Child>(args);
  }
  std::shared_ptr<EngineClient> connect(const std::string& role = "llm") {
    std::shared_ptr<EngineClient> c;
    eventually(
        [&] {
          try {
            c = EngineClient::connect(socket, role, 1000ms);
            return true;
          } catch (const EngineError&) {
            return false;
          }
        },
        5000ms);
    return c;
  }
};

// Collects a streamed request's messages.
struct Stream {
  std::mutex mu;
  std::vector<json::Value> msgs;
  std::promise<json::Value> final_msg;
  EngineClient::Handler handler() {
    return [this](const json::Value& m, bool final) {
      {
        std::lock_guard lk(mu);
        msgs.push_back(m);
      }
      if (final) final_msg.set_value(m);
    };
  }
  std::size_t count(const std::string& type) {
    std::lock_guard lk(mu);
    std::size_t n = 0;
    for (const auto& m : msgs) n += m.at("type").as_string() == type;
    return n;
  }
};

TEST(EngineClient, HelloPingAndRoleCheck) {
  FakeEngine e;
  auto c = e.connect();
  ASSERT_TRUE(c);
  EXPECT_EQ(c->role(), "llm");
  EXPECT_EQ(c->hello().at("protocol").as_int(), 1);
  EXPECT_EQ(c->peer_pid(), e.child->pid());
  const auto pong = c->call(msg("ping"), 1000ms);
  EXPECT_EQ(pong.at("type").as_string(), "pong");
  EXPECT_EQ(pong.at("state").as_string(), "idle");

  try {
    EngineClient::connect(e.socket, "aux", 1000ms);
    FAIL() << "role mismatch accepted";
  } catch (const EngineError& err) {
    EXPECT_EQ(err.code(), kErrProtocol);
  }
}

TEST(EngineClient, RefusesOtherProtocolVersion) {
  FakeEngine e({"--protocol", "2"});
  try {
    test::eventually([&] { return std::filesystem::exists(e.socket); }, 5000ms);
    EngineClient::connect(e.socket, "llm", 2000ms);
    FAIL() << "protocol 2 accepted";
  } catch (const EngineError& err) {
    EXPECT_EQ(err.code(), kErrProtocol) << err.what();
  }
}

TEST(EngineClient, ConnectFailsWithoutEngine) {
  TempDir d;
  try {
    EngineClient::connect((d.path() / "none.sock").string(), "llm", 500ms);
    FAIL();
  } catch (const EngineError& err) {
    EXPECT_EQ(err.code(), kErrConnect);
  }
}

TEST(EngineClient, EngineErrorsAndTimeouts) {
  FakeEngine e;
  auto c = e.connect();
  ASSERT_TRUE(c);
  try {
    c->call(msg("frobnicate"), 1000ms);
    FAIL();
  } catch (const EngineError& err) {
    EXPECT_EQ(err.code(), "unknown_op");
  }
  auto slow = msg("sleep");
  slow.set("ms", 500);
  try {
    c->call(slow, 50ms);
    FAIL();
  } catch (const EngineError& err) {
    EXPECT_EQ(err.code(), kErrTimeout);
  }
  EXPECT_EQ(c->pending(), 0u);  // the timed-out request was forgotten
  // The late reply is dropped and the connection stays usable.
  std::this_thread::sleep_for(600ms);
  EXPECT_EQ(c->call(msg("ping"), 1000ms).at("type").as_string(), "pong");
}

TEST(EngineClient, StreamsTokensThenDone) {
  FakeEngine e;
  auto c = e.connect();
  ASSERT_TRUE(c);
  Stream s;
  auto g = msg("generate");
  g.set("max_tokens", 10);
  c->submit(g, s.handler());
  auto fut = s.final_msg.get_future();
  ASSERT_EQ(fut.wait_for(5s), std::future_status::ready);
  const auto done = fut.get();
  EXPECT_EQ(done.at("type").as_string(), "done");
  EXPECT_EQ(done.at("stop_reason").as_string(), "length");
  EXPECT_EQ(s.count("started"), 1u);
  EXPECT_EQ(s.count("token"), 10u);
  std::lock_guard lk(s.mu);
  EXPECT_EQ(s.msgs.front().at("type").as_string(), "started");
}

TEST(EngineClient, RoutesInterleavedRequestsById) {
  FakeEngine e({"--token-ms", "20"});
  auto c = e.connect();
  ASSERT_TRUE(c);
  Stream a, b;
  auto g = msg("generate");
  g.set("max_tokens", 5);
  c->submit(g, a.handler());
  c->submit(g, b.handler());  // queued behind a in the engine
  // Control ops are answered while a job runs (once the engine has taken a up).
  ASSERT_TRUE(test::eventually([&] { return a.count("started") == 1; }, 2s));
  const auto pong = c->call(msg("ping"), 1000ms);
  EXPECT_EQ(pong.at("state").as_string(), "busy");
  EXPECT_EQ(pong.at("queued").as_int(), 1);
  auto fa = a.final_msg.get_future();
  auto fb = b.final_msg.get_future();
  ASSERT_EQ(fb.wait_for(5s), std::future_status::ready);
  ASSERT_EQ(fa.wait_for(0s), std::future_status::ready);
  EXPECT_EQ(a.count("token"), 5u);
  EXPECT_EQ(b.count("token"), 5u);
}

TEST(EngineClient, CancelActiveAndQueued) {
  FakeEngine e({"--token-ms", "20"});
  auto c = e.connect();
  ASSERT_TRUE(c);
  Stream a, b;
  auto g = msg("generate");
  g.set("max_tokens", 1000);
  const auto ida = c->submit(g, a.handler());
  const auto idb = c->submit(g, b.handler());
  ASSERT_TRUE(eventually([&] { return a.count("token") >= 2; }, 5000ms));
  c->cancel(idb);
  auto fb = b.final_msg.get_future();
  ASSERT_EQ(fb.wait_for(2s), std::future_status::ready);
  EXPECT_EQ(fb.get().at("stop_reason").as_string(), "cancelled");
  EXPECT_EQ(b.count("token"), 0u);

  c->cancel(ida);
  auto fa = a.final_msg.get_future();
  ASSERT_EQ(fa.wait_for(2s), std::future_status::ready);
  EXPECT_EQ(fa.get().at("stop_reason").as_string(), "cancelled");
  EXPECT_LT(a.count("token"), 1000u);
}

TEST(EngineClient, EngineDeathFailsOpenRequests) {
  FakeEngine e({"--token-ms", "20"});
  auto c = e.connect();
  ASSERT_TRUE(c);
  Stream a;
  auto g = msg("generate");
  g.set("max_tokens", 1000);
  c->submit(g, a.handler());
  ASSERT_TRUE(eventually([&] { return a.count("token") >= 1; }, 5000ms));
  e.child->signal(SIGKILL);
  auto fa = a.final_msg.get_future();
  ASSERT_EQ(fa.wait_for(2s), std::future_status::ready);
  const auto m = fa.get();
  EXPECT_EQ(m.at("type").as_string(), "error");
  EXPECT_EQ(m.at("code").as_string(), kErrDisconnected);
  EXPECT_TRUE(eventually([&] { return !c->connected(); }, 1000ms));

  // Requests after the disconnect fail at once.
  Stream late;
  c->submit(msg("ping"), late.handler());
  auto fl = late.final_msg.get_future();
  ASSERT_EQ(fl.wait_for(0s), std::future_status::ready);
  EXPECT_EQ(fl.get().at("code").as_string(), kErrDisconnected);
}

TEST(EngineClient, CloseFailsOpenRequests) {
  FakeEngine e({"--token-ms", "20"});
  auto c = e.connect();
  ASSERT_TRUE(c);
  Stream a;
  auto g = msg("generate");
  g.set("max_tokens", 1000);
  c->submit(g, a.handler());
  c->close();
  auto fa = a.final_msg.get_future();
  ASSERT_EQ(fa.wait_for(1s), std::future_status::ready);
  EXPECT_EQ(fa.get().at("code").as_string(), kErrDisconnected);
}

// ---------------------------------------------------------------------------
// Supervisor
// ---------------------------------------------------------------------------

struct SupervisedFake {
  std::unique_ptr<TempDir> own;  // unless the caller supplies a directory
  std::filesystem::path root;
  EnginesConfig cfg;

  explicit SupervisedFake(std::vector<std::string> args = {}, std::filesystem::path dir = {}) {
    if (dir.empty()) {
      own = std::make_unique<TempDir>();
      dir = own->path();
    }
    root = dir;
    cfg.binary = test::fake_engine_bin();
    cfg.socket_dir = root;
    cfg.log_dir = root / "logs";
    cfg.runs_dir.clear();
    cfg.ping_interval = 100ms;
    cfg.ping_timeout = 50ms;
    cfg.ping_failures = 2;
    cfg.stop_timeout = 2000ms;
    cfg.restart.backoff_initial = 50ms;
    cfg.restart.backoff_max = 200ms;
    cfg.restart.max_consecutive_failures = 3;
    cfg.llm.args = std::move(args);
    cfg.llm.startup_timeout = 3000ms;
    cfg.aux.enabled = false;
  }
};

TEST(Supervisor, StartsPingsAndStopsCleanly) {
  SupervisedFake f;
  EngineProcess p(f.cfg, f.cfg.llm);
  p.start();
  ASSERT_TRUE(p.wait_ready(5s));
  auto s = p.status();
  EXPECT_EQ(s.state, EngineState::kReady);
  EXPECT_EQ(s.starts, 1);
  EXPECT_GT(s.pid, 0);
  EXPECT_EQ(s.hello.at("role").as_string(), "llm");
  ASSERT_TRUE(p.client());
  ASSERT_TRUE(eventually([&] { return p.status().last_ping_ms >= 0; }, 2000ms));
  const pid_t pid = s.pid;

  p.stop();
  s = p.status();
  EXPECT_EQ(s.state, EngineState::kStopped);
  EXPECT_FALSE(test::process_alive(pid));
  EXPECT_EQ(s.last_exit, "stopped by the supervisor");
  EXPECT_FALSE(std::filesystem::exists(f.cfg.socket_path("llm")));  // the engine removed it
  EXPECT_FALSE(p.client());
}

TEST(Supervisor, RestartsAfterKill) {
  SupervisedFake f;
  EngineProcess p(f.cfg, f.cfg.llm);
  p.start();
  ASSERT_TRUE(p.wait_ready(5s));
  const pid_t first = p.status().pid;
  ::kill(first, SIGKILL);
  ASSERT_TRUE(eventually(
      [&] {
        auto s = p.status();
        return s.state == EngineState::kReady && s.pid != first;
      },
      5000ms));
  const auto s = p.status();
  EXPECT_EQ(s.starts, 2);
  EXPECT_EQ(s.consecutive_failures, 1);
  EXPECT_EQ(s.last_exit, "killed by signal SIGKILL");
}

TEST(Supervisor, UsageErrorFailsWithoutRetry) {
  SupervisedFake f({"--bogus-flag"});
  EngineProcess p(f.cfg, f.cfg.llm);
  p.start();
  EXPECT_FALSE(p.wait_ready(5s));
  const auto s = p.status();
  EXPECT_EQ(s.state, EngineState::kFailed);
  EXPECT_EQ(s.starts, 1);
  EXPECT_NE(s.last_error.find("usage error"), std::string::npos) << s.last_error;
}

TEST(Supervisor, RetriesFailedStartsThenRecovers) {
  SupervisedFake f;
  const auto state = (f.root / "runs.txt").string();
  f.cfg.llm.args = {"--fail-times", "2", "--fail-code", "3", "--state-file", state};
  EngineProcess p(f.cfg, f.cfg.llm);
  p.start();
  ASSERT_TRUE(p.wait_ready(5s));
  const auto s = p.status();
  EXPECT_EQ(s.starts, 3);
  EXPECT_EQ(s.consecutive_failures, 2);
  EXPECT_EQ(s.last_exit, "exited with status 3 (load failure)");
}

TEST(Supervisor, GivesUpAfterRepeatedLoadFailuresUntilManualRestart) {
  SupervisedFake f;
  const auto state = (f.root / "runs.txt").string();
  f.cfg.llm.args = {"--fail-times", "3", "--fail-code", "3", "--state-file", state};
  EngineProcess p(f.cfg, f.cfg.llm);
  p.start();
  EXPECT_FALSE(p.wait_ready(5s));
  auto s = p.status();
  EXPECT_EQ(s.state, EngineState::kFailed);
  EXPECT_EQ(s.starts, 3);
  // The fourth start succeeds (fail-times 3): a manual restart recovers.
  p.restart();
  ASSERT_TRUE(eventually([&] { return p.status().state == EngineState::kReady; }, 5000ms));
  s = p.status();
  EXPECT_EQ(s.starts, 4);
  EXPECT_EQ(s.consecutive_failures, 0);
}

TEST(Supervisor, KillsAnEngineThatStopsAnsweringPings) {
  SupervisedFake f({"--hang-after-ms", "300"});
  EngineProcess p(f.cfg, f.cfg.llm);
  p.start();
  ASSERT_TRUE(p.wait_ready(5s));
  const pid_t first = p.status().pid;
  ASSERT_TRUE(eventually([&] { return p.status().starts >= 2; }, 5000ms));
  EXPECT_FALSE(test::process_alive(first));
  EXPECT_EQ(p.status().last_exit, "killed by the supervisor: not responding");
}

TEST(Supervisor, KillsAnEngineThatNeverSaysHello) {
  SupervisedFake f({"--load-ms", "10000"});
  f.cfg.llm.startup_timeout = 500ms;
  f.cfg.restart.max_consecutive_failures = 1;
  EngineProcess p(f.cfg, f.cfg.llm);
  p.start();
  EXPECT_FALSE(p.wait_ready(5s));
  const auto s = p.status();
  EXPECT_EQ(s.state, EngineState::kFailed);
  EXPECT_NE(s.last_error.find("not responding"), std::string::npos) << s.last_error;
}

TEST(Supervisor, ManualRestartReplacesARunningEngine) {
  SupervisedFake f;
  EngineProcess p(f.cfg, f.cfg.llm);
  p.start();
  ASSERT_TRUE(p.wait_ready(5s));
  const pid_t first = p.status().pid;
  p.restart();
  ASSERT_TRUE(eventually(
      [&] {
        auto s = p.status();
        return s.state == EngineState::kReady && s.pid != first;
      },
      5000ms));
  EXPECT_FALSE(test::process_alive(first));
  EXPECT_EQ(p.status().consecutive_failures, 0);
}

TEST(Supervisor, RefusesAnOrphanOnTheSocket) {
  SupervisedFake f;
  f.cfg.restart.max_consecutive_failures = 1;
  // Someone else's engine already serves the socket path.
  Child orphan({test::fake_engine_bin(), "--role", "llm", "--socket", f.cfg.socket_path("llm").string()});
  ASSERT_TRUE(eventually([&] { return std::filesystem::exists(f.cfg.socket_path("llm")); }, 5000ms));
  EngineProcess p(f.cfg, f.cfg.llm);
  p.start();
  EXPECT_FALSE(p.wait_ready(5s));
  const auto s = p.status();
  EXPECT_EQ(s.state, EngineState::kFailed);
  EXPECT_NE(s.last_exit.find("status 5"), std::string::npos) << s.last_exit;
  EXPECT_TRUE(test::process_alive(orphan.pid()));  // not ours: left alone
}

TEST(Supervisor, EngineGoesAwayWhenItsMonitorDies) {
  // PR_SET_PDEATHSIG: a server crash must not leave engines behind. Run the
  // supervisor in a child process and kill that process.
  TempDir dir;
  const auto socket = dir.path() / "doli-llm.sock";
  const pid_t holder = ::fork();
  if (holder == 0) {
    SupervisedFake f({}, dir.path());  // this process is killed: no temp dir of its own
    EngineProcess p(f.cfg, f.cfg.llm);
    p.start();
    p.wait_ready(5s);
    std::ofstream(dir.path() / "pid") << p.status().pid;
    ::pause();
    ::_exit(0);
  }
  ASSERT_TRUE(eventually([&] { return std::filesystem::exists(dir.path() / "pid"); }, 5000ms));
  pid_t engine = -1;
  eventually(
      [&] {
        std::ifstream(dir.path() / "pid") >> engine;
        return engine > 0;
      },
      1000ms);
  ASSERT_TRUE(test::process_alive(engine));
  ::kill(holder, SIGKILL);
  ::waitpid(holder, nullptr, 0);
  // The engine's parent is gone, so it is reparented and reaped by init.
  EXPECT_TRUE(eventually([&] { return !test::process_alive(engine); }, 5000ms));
}

}  // namespace
}  // namespace doli::server
