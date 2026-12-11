// The doli-server binary end to end, with fake engines (label db): start-up
// migrations, /api/health, engine restart under the running server, clean
// shutdown, and start-up refusals.

#include <gtest/gtest.h>

#include <fstream>
#include <sstream>

#include "common/json.h"
#include "db/migrate.h"
#include "db/pg.h"
#include "test_support.h"

namespace doli::server {
namespace {

using namespace std::chrono_literals;
using test::Child;
using test::eventually;

struct RunningServer {
  test::TempDir dir;
  test::TempDatabase db;
  int port = test::free_port();
  std::unique_ptr<Child> child;

  explicit RunningServer(const std::string& extra_config = "") {
    const auto cfg = dir.path() / "server.json";
    std::ofstream(cfg) << R"({"engines": {"ping_interval_ms": 200, "ping_timeout_ms": 100,
                              "restart": {"backoff_initial_ms": 50}}})";
    std::vector<std::string> args = {test::server_bin(),
                                     "--config", cfg.string(),
                                     "--port", std::to_string(port),
                                     "--db", db.conninfo(),
                                     "--engine-bin", test::fake_engine_bin(),
                                     "--socket-dir", dir.path().string(),
                                     "--log-dir", (dir.path() / "logs").string(),
                                     "--runs-dir", (dir.path() / "runs").string()};
    if (!extra_config.empty()) args.push_back(extra_config);
    child = std::make_unique<Child>(args, dir.path() / "server.log");
  }

  std::optional<json::Value> health() {
    auto r = test::http_request(port, "GET", "/api/health");
    if (!r || r->status != 200) return std::nullopt;
    return json::parse(r->body);
  }
  bool wait_status(const std::string& want, std::chrono::milliseconds t = 10'000ms) {
    return eventually(
        [&] {
          auto h = health();
          return h && h->at("status").as_string() == want;
        },
        t);
  }
  std::string log() {
    std::ifstream f(dir.path() / "server.log");
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
  }
};

class ServerHttp : public ::testing::Test {
 protected:
  void SetUp() override { DOLI_REQUIRE_DB(); }
};

TEST_F(ServerHttp, HealthReportsDatabaseAndEngines) {
  RunningServer s;
  ASSERT_TRUE(s.wait_status("ok")) << s.log();
  const auto h = *s.health();
  EXPECT_TRUE(h.at("database").at("ok").as_bool());
  EXPECT_EQ(h.at("database").at("schema_version").as_int(), db::builtin_migrations().back().version);
  for (const char* role : {"llm", "aux"}) {
    const auto& e = h.at("engines").at(role);
    EXPECT_EQ(e.at("state").as_string(), "ready") << role;
    EXPECT_EQ(e.at("hello").at("role").as_string(), role);
    EXPECT_EQ(e.at("starts").as_int(), 1);
  }
  // The server migrated the database on start-up.
  db::PgConnection c(s.db.conninfo());
  EXPECT_EQ(db::schema_version(c), db::builtin_migrations().back().version);

  const auto missing = test::http_request(s.port, "GET", "/api/nope");
  ASSERT_TRUE(missing);
  EXPECT_EQ(missing->status, 404);
}

TEST_F(ServerHttp, EngineCrashIsRepairedWithoutServerRestart) {
  RunningServer s;
  ASSERT_TRUE(s.wait_status("ok")) << s.log();
  const auto llm_pid = s.health()->at("engines").at("llm").at("pid").as_int();
  ::kill(static_cast<pid_t>(llm_pid), SIGKILL);
  ASSERT_TRUE(eventually(
      [&] {
        auto h = s.health();
        if (!h) return false;
        const auto& e = h->at("engines").at("llm");
        return e.at("state").as_string() == "ready" && e.at("pid").as_int() != llm_pid;
      },
      10'000ms))
      << s.log();
  const auto h = *s.health();
  EXPECT_EQ(h.at("status").as_string(), "ok");
  EXPECT_EQ(h.at("engines").at("llm").at("starts").as_int(), 2);
  EXPECT_EQ(h.at("engines").at("llm").at("last_exit").as_string(), "killed by signal SIGKILL");
  EXPECT_EQ(h.at("engines").at("aux").at("starts").as_int(), 1);  // untouched
  EXPECT_TRUE(test::process_alive(s.child->pid()));
}

TEST_F(ServerHttp, SigtermStopsEnginesAndExitsCleanly) {
  RunningServer s;
  ASSERT_TRUE(s.wait_status("ok")) << s.log();
  const auto h = *s.health();
  const auto llm = static_cast<pid_t>(h.at("engines").at("llm").at("pid").as_int());
  const auto aux = static_cast<pid_t>(h.at("engines").at("aux").at("pid").as_int());
  s.child->signal(SIGTERM);
  const auto st = s.child->wait_for(15'000ms);
  ASSERT_TRUE(st) << "server did not exit\n" << s.log();
  EXPECT_TRUE(WIFEXITED(*st));
  EXPECT_EQ(WEXITSTATUS(*st), 0);
  EXPECT_FALSE(test::process_alive(llm));
  EXPECT_FALSE(test::process_alive(aux));
  EXPECT_FALSE(std::filesystem::exists(s.dir.path() / "doli-llm.sock"));
  EXPECT_FALSE(std::filesystem::exists(s.dir.path() / "doli-aux.sock"));
}

TEST_F(ServerHttp, DegradedWhileAnEngineIsDown) {
  RunningServer s("--no-aux");
  ASSERT_TRUE(s.wait_status("ok")) << s.log();
  // A stopped process keeps its socket but answers nothing.
  const auto pid = s.health()->at("engines").at("llm").at("pid").as_int();
  ::kill(static_cast<pid_t>(pid), SIGSTOP);
  ASSERT_TRUE(s.wait_status("degraded", 5000ms)) << s.log();  // missed pings
  ASSERT_TRUE(s.wait_status("ok")) << s.log();                // killed and replaced
  const auto h = *s.health();
  EXPECT_NE(h.at("engines").at("llm").at("pid").as_int(), pid);
  EXPECT_EQ(h.at("engines").at("llm").at("last_exit").as_string(), "killed by the supervisor: not responding");
  EXPECT_EQ(s.health()->at("engines").at("aux").at("state").as_string(), "stopped");
}

TEST(ServerStartup, RefusesNonLoopbackHost) {
  test::TempDir dir;
  const auto cfg = dir.path() / "bad.json";
  std::ofstream(cfg) << R"({"host": "0.0.0.0"})";
  Child c({test::server_bin(), "--config", cfg.string(), "--no-engines"}, dir.path() / "log");
  const auto st = c.wait_for(5000ms);
  ASSERT_TRUE(st);
  EXPECT_EQ(WEXITSTATUS(*st), 1);
}

TEST(ServerStartup, ExitsWhenTheDatabaseIsUnreachable) {
  test::TempDir dir;
  Child c({test::server_bin(), "--no-engines", "--db", "dbname=doli_no_such_database_xyz"}, dir.path() / "log");
  const auto st = c.wait_for(10'000ms);
  ASSERT_TRUE(st);
  EXPECT_EQ(WEXITSTATUS(*st), 3);
}

}  // namespace
}  // namespace doli::server
