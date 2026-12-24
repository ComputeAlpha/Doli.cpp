// Config, migration naming and restart policy: pure logic (label unit).

#include <gtest/gtest.h>

#include "config/config.h"
#include "db/migrate.h"
#include "supervisor/restart_policy.h"

namespace doli::server {
namespace {

using namespace std::chrono_literals;

TEST(Config, DefaultsAreLoopbackAndValid) {
  auto c = default_config();
  EXPECT_EQ(c.host, "127.0.0.1");
  EXPECT_EQ(c.port, 8420);
  EXPECT_EQ(c.engines.socket_path("llm").filename(), "doli-llm.sock");
  EXPECT_EQ(c.engines.binary.filename(), "doli-engine");
  c.engines.llm.enabled = c.engines.aux.enabled = false;  // no engine binary needed
  EXPECT_NO_THROW(validate(c));
}

TEST(Config, AppliesNestedJson) {
  auto c = default_config();
  apply_json(c, json::parse(R"({
    "port": 9000,
    "database": {"conninfo": "dbname=x", "connections": 2},
    "engines": {"socket_dir": "/tmp/s", "ping_interval_ms": 1000, "ping_timeout_ms": 100,
                "restart": {"max_consecutive_failures": 2},
                "llm": {"args": ["--mode", "32k"], "startup_timeout_ms": 5000},
                "aux": {"enabled": false}}})"));
  EXPECT_EQ(c.port, 9000);
  EXPECT_EQ(c.db_conninfo, "dbname=x");
  EXPECT_EQ(c.db_connections, 2);
  EXPECT_EQ(c.engines.socket_path("aux"), "/tmp/s/doli-aux.sock");
  EXPECT_EQ(c.engines.ping_interval, 1000ms);
  EXPECT_EQ(c.engines.restart.max_consecutive_failures, 2);
  EXPECT_EQ(c.engines.llm.args, (std::vector<std::string>{"--mode", "32k"}));
  EXPECT_EQ(c.engines.llm.startup_timeout, 5000ms);
  EXPECT_FALSE(c.engines.aux.enabled);
  EXPECT_TRUE(c.engines.llm.enabled);
}

TEST(Config, RejectsUnknownKeysAndBadTypes) {
  auto c = default_config();
  EXPECT_THROW(apply_json(c, json::parse(R"({"prot": 1})")), ConfigError);
  EXPECT_THROW(apply_json(c, json::parse(R"({"engines": {"llm": {"enable": true}}})")), ConfigError);
  EXPECT_THROW(apply_json(c, json::parse(R"({"port": "80"})")), ConfigError);
  EXPECT_THROW(apply_json(c, json::parse(R"({"port": 70000})")), ConfigError);
  EXPECT_THROW(apply_json(c, json::parse(R"({"engines": {"llm": {"args": [1]}}})")), ConfigError);
  try {
    apply_json(c, json::parse(R"({"engines": {"restart": {"backof_max_ms": 1}}})"));
    FAIL();
  } catch (const ConfigError& e) {
    EXPECT_NE(std::string(e.what()).find("engines.restart.backof_max_ms"), std::string::npos) << e.what();
  }
}

TEST(Config, ModelProfiles) {
  auto c = default_config();
  EXPECT_EQ(c.model, "inkling-2-mini");
  EXPECT_EQ(c.profile().default_mode, "64k");
  apply_json(c, json::parse(R"({"model": "qwen4-35b-a3b",
      "profiles": {"qwen4-35b-a3b": {"model": "/m/q.gguf", "default_mode": "1m", "args": ["--devices", "0"]}}})"));
  EXPECT_EQ(c.profile().id, "qwen4-35b-a3b");
  EXPECT_EQ(c.profile().model, "/m/q.gguf");
  EXPECT_EQ(c.profile().default_mode, "1m");
  EXPECT_EQ(c.profile().args, (std::vector<std::string>{"--devices", "0"}));
  EXPECT_TRUE(c.profile().has_mode("256k"));
  EXPECT_FALSE(c.profile().has_mode("32k"));
  EXPECT_EQ(to_json(c).at("model").as_string(), "qwen4-35b-a3b");
  EXPECT_EQ(to_json(c).at("profiles").at("qwen4-35b-a3b").at("default_mode").as_string(), "1m");
  // Unknown profiles and modes are errors; profiles cannot be added.
  EXPECT_THROW(apply_json(c, json::parse(R"({"model": "llama"})")), ConfigError);
  EXPECT_THROW(apply_json(c, json::parse(R"({"profiles": {"llama": {}}})")), ConfigError);
  EXPECT_THROW(apply_json(c, json::parse(R"({"profiles": {"inkling-2-mini": {"default_mode": "256k"}}})")),
               ConfigError);
  c.model = "nope";
  EXPECT_THROW(c.profile(), ConfigError);
}

TEST(Config, RefusesNonLoopbackHost) {
  auto c = default_config();
  c.engines.llm.enabled = c.engines.aux.enabled = false;
  for (const char* h : {"0.0.0.0", "192.168.1.10", "::"}) {
    c.host = h;
    EXPECT_THROW(validate(c), ConfigError) << h;
  }
  c.host = "::1";
  EXPECT_NO_THROW(validate(c));
}

TEST(Config, RefusesMissingEngineBinaryOnlyWhenEnginesEnabled) {
  auto c = default_config();
  c.engines.binary = "/nonexistent/doli-engine";
  EXPECT_THROW(validate(c), ConfigError);
  c.engines.llm.enabled = c.engines.aux.enabled = false;
  EXPECT_NO_THROW(validate(c));
}

TEST(Config, HidesPasswordsInDump) {
  auto c = default_config();
  c.db_conninfo = "dbname=doli password=secret";
  const auto s = json::dump(to_json(c));
  EXPECT_EQ(s.find("secret"), std::string::npos);
}

TEST(Migrations, FileNames) {
  EXPECT_EQ(db::migration_version("0001_initial.sql"), 1);
  EXPECT_EQ(db::migration_version("0042_chunk_indexes.sql"), 42);
  EXPECT_EQ(db::migration_version("initial.sql"), -1);
  EXPECT_EQ(db::migration_version("0001initial.sql"), -1);
  EXPECT_EQ(db::migration_version("0001_.sql"), -1);
  EXPECT_EQ(db::migration_version("0001_initial.txt"), -1);
}

TEST(Migrations, BuiltinsAreSortedAndChecksummed) {
  const auto& m = db::builtin_migrations();
  ASSERT_FALSE(m.empty());
  EXPECT_EQ(m.front().version, 1);
  EXPECT_EQ(m.front().name, "0001_initial.sql");
  for (std::size_t i = 1; i < m.size(); ++i) EXPECT_LT(m[i - 1].version, m[i].version);
  EXPECT_NE(m.front().sql.find("CREATE TABLE chunks"), std::string_view::npos);
  EXPECT_EQ(db::migration_checksum("abc"), db::migration_checksum("abc"));
  EXPECT_NE(db::migration_checksum("abc"), db::migration_checksum("abd"));
  EXPECT_EQ(db::migration_checksum("").size(), 16u);
}

// ---------------------------------------------------------------------------
// Restart policy
// ---------------------------------------------------------------------------

RestartConfig policy() {
  RestartConfig r;
  r.backoff_initial = 500ms;
  r.backoff_max = 4000ms;
  r.stable_after = 60'000ms;
  r.max_consecutive_failures = 5;
  return r;
}

EngineExit exited(int code) { return {EngineExit::Kind::kExited, code}; }

TEST(RestartPolicy, RequestedStopStops) {
  const auto d = decide_restart({EngineExit::Kind::kRequested, 0}, 3, policy());
  EXPECT_EQ(d.action, RestartDecision::Action::kStop);
  EXPECT_EQ(d.consecutive_failures, 0);
}

TEST(RestartPolicy, UsageErrorFailsAtOnce) {
  const auto d = decide_restart(exited(2), 0, policy());
  EXPECT_EQ(d.action, RestartDecision::Action::kFail);
  EXPECT_NE(d.reason.find("usage"), std::string::npos);
}

TEST(RestartPolicy, CleanUnrequestedExitRestartsWithoutCountingAFailure) {
  const auto d = decide_restart(exited(0), 2, policy());
  EXPECT_EQ(d.action, RestartDecision::Action::kRestart);
  EXPECT_EQ(d.consecutive_failures, 2);
  EXPECT_EQ(d.delay, 500ms);
}

TEST(RestartPolicy, FirstCudaFaultRestartsImmediately) {
  auto d = decide_restart(exited(4), 0, policy());
  EXPECT_EQ(d.action, RestartDecision::Action::kRestart);
  EXPECT_EQ(d.delay, 0ms);
  EXPECT_NE(d.reason.find("CUDA"), std::string::npos);
  d = decide_restart(exited(4), 1, policy());  // the second one in a row backs off
  EXPECT_EQ(d.delay, 1000ms);
}

TEST(RestartPolicy, BackoffDoublesAndCaps) {
  const RestartConfig p = policy();
  std::vector<std::chrono::milliseconds> delays;
  int failures = 0;
  for (int i = 0; i < 4; ++i) {
    const auto d = decide_restart({EngineExit::Kind::kSignaled, 9}, failures, p);
    ASSERT_EQ(d.action, RestartDecision::Action::kRestart);
    delays.push_back(d.delay);
    failures = d.consecutive_failures;
  }
  EXPECT_EQ(delays, (std::vector<std::chrono::milliseconds>{500ms, 1000ms, 2000ms, 4000ms}));
  auto p2 = p;
  p2.max_consecutive_failures = 100;
  EXPECT_EQ(decide_restart(exited(3), 20, p2).delay, 4000ms);  // capped
}

TEST(RestartPolicy, GivesUpAfterMaxConsecutiveFailures) {
  int failures = 0;
  RestartDecision d;
  for (int i = 0; i < 5; ++i) {
    d = decide_restart(exited(3), failures, policy());
    failures = d.consecutive_failures;
  }
  EXPECT_EQ(d.action, RestartDecision::Action::kFail);
  EXPECT_EQ(failures, 5);
}

TEST(RestartPolicy, StableRunResetsTheCount) {
  EngineExit e{EngineExit::Kind::kSignaled, 11};
  e.was_ready = true;
  e.ready_for = 120'000ms;
  const auto d = decide_restart(e, 4, policy());
  EXPECT_EQ(d.action, RestartDecision::Action::kRestart);
  EXPECT_EQ(d.consecutive_failures, 1);
  EXPECT_EQ(d.delay, 500ms);
  EXPECT_NE(d.reason.find("SIGSEGV"), std::string::npos);
}

TEST(RestartPolicy, HangCountsAsFailure) {
  const auto d = decide_restart({EngineExit::Kind::kHung, 0}, 0, policy());
  EXPECT_EQ(d.action, RestartDecision::Action::kRestart);
  EXPECT_EQ(d.consecutive_failures, 1);
}

}  // namespace
}  // namespace doli::server
