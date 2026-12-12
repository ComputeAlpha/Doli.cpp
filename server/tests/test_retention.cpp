// Run records on disk (store/retention.h, M3.5), label db: the retention
// sweep against a real schema and a temporary runs directory, and the
// cascade of migration 0006.

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>

#include "db/migrate.h"
#include "db/pg.h"
#include "store/retention.h"
#include "test_support.h"

namespace doli::server {
namespace {

namespace fs = std::filesystem;
using namespace std::chrono_literals;
using Params = std::vector<std::optional<std::string>>;

class Retention : public ::testing::Test {
 protected:
  void SetUp() override {
    DOLI_REQUIRE_DB();
    tdb_ = std::make_unique<test::TempDatabase>();
    c_ = std::make_unique<db::PgConnection>(tdb_->conninfo());
    db::migrate(*c_, db::builtin_migrations());
    chat_ = std::stoll(c_->exec("INSERT INTO chats (title) VALUES ('t') RETURNING id").at(0, 0));
  }
  fs::path runs() const { return dir_.path() / "runs"; }
  // A run of `chat_` made `age_days` ago, with its directory on disk.
  std::int64_t run(const std::string& engine_id, int age_days, std::optional<std::int64_t> replay_of = {}) {
    const auto d = runs() / engine_id;
    fs::create_directories(d);
    std::ofstream(d / "frames.trace") << std::string(4000, 'f');
    std::ofstream(d / "run.json") << "{}";
    const auto id = std::stoll(
        c_->exec("INSERT INTO runs (chat_id, engine_run_id, trace_path, frame_count, frames_offset, kind, replay_of, "
                 "created_at) VALUES ($1, $2, $3, 2, 0, $4, $5, now() - make_interval(days => $6::int)) RETURNING id",
                 Params{replay_of ? std::nullopt : std::optional(std::to_string(chat_)), engine_id,
                        (d / "frames.trace").string(), replay_of ? "replay" : "chat",
                        replay_of ? std::optional(std::to_string(*replay_of)) : std::nullopt, std::to_string(age_days)})
            .at(0, 0));
    c_->exec("INSERT INTO run_aggregates (run_id, expert_hist, loop_stats, throughput_breakdown) "
             "VALUES ($1, '{}', '{}', '{}')",
             Params{std::to_string(id)});
    return id;
  }
  void orphan(const std::string& name, std::chrono::hours age) {
    const auto d = runs() / name;
    fs::create_directories(d);
    std::ofstream(d / "frames.trace") << "x";
    const auto t = fs::file_time_type::clock::now() - age;
    fs::last_write_time(d / "frames.trace", t);
    fs::last_write_time(d, t);
  }

  test::TempDir dir_;
  std::unique_ptr<test::TempDatabase> tdb_;
  std::unique_ptr<db::PgConnection> c_;
  std::int64_t chat_ = 0;
};

TEST_F(Retention, OldRunsLoseTheirRecordButKeepTheirSummary) {
  const auto old_run = run("20261101-100000-1", 10);
  const auto new_run = run("20261210-100000-2", 1);
  orphan("20261101-090000-7", 3h);   // a deleted chat's run, long untouched
  orphan("20261211-090000-8", 0h);   // maybe a generation in progress
  orphan("fake-12-3", 5h);
  fs::create_directories(runs() / "notes");  // not a run: never touched
  RunRetention r(tdb_->conninfo(), runs(), 7);
  const auto s = r.sweep(*c_, 1h);
  EXPECT_EQ(s.expired, 1);
  EXPECT_EQ(s.orphans, 2);
  EXPECT_GT(s.bytes, 4000u);
  EXPECT_FALSE(fs::exists(runs() / "20261101-100000-1"));
  EXPECT_TRUE(fs::exists(runs() / "20261210-100000-2" / "frames.trace"));
  EXPECT_FALSE(fs::exists(runs() / "20261101-090000-7"));
  EXPECT_TRUE(fs::exists(runs() / "20261211-090000-8"));
  EXPECT_FALSE(fs::exists(runs() / "fake-12-3"));
  EXPECT_TRUE(fs::exists(runs() / "notes"));
  const auto o = c_->exec("SELECT trace_path IS NULL, frame_count IS NULL, (SELECT count(*) FROM run_aggregates a "
                          "WHERE a.run_id = r.id) FROM runs r WHERE id = $1",
                          Params{std::to_string(old_run)});
  EXPECT_EQ(o.at(0, 0), "t");
  EXPECT_EQ(o.at(0, 1), "t");
  EXPECT_EQ(o.at(0, 2), "1");  // the aggregates stay: history and analytics
  EXPECT_EQ(c_->exec("SELECT frame_count FROM runs WHERE id = $1", Params{std::to_string(new_run)}).at(0, 0), "2");
  // A second sweep finds nothing new.
  const auto again = r.sweep(*c_, 1h);
  EXPECT_EQ(again.expired + again.orphans, 0);
}

TEST_F(Retention, ZeroDaysKeepsEverythingButOrphans) {
  run("20250101-100000-1", 400);
  orphan("20250101-090000-2", 3h);
  RunRetention r(tdb_->conninfo(), runs(), 0);
  const auto s = r.sweep(*c_, 1h);
  EXPECT_EQ(s.expired, 0);
  EXPECT_EQ(s.orphans, 1);
  EXPECT_TRUE(fs::exists(runs() / "20250101-100000-1"));
}

TEST_F(Retention, DeletingAChatDeletesItsRunsAndTheirReplays) {
  const auto a = run("20261210-100000-1", 0);
  run("20261210-100000-2", 0, a);  // a replay of a
  const auto other = std::stoll(c_->exec("INSERT INTO chats (title) VALUES ('u') RETURNING id").at(0, 0));
  c_->exec("INSERT INTO runs (chat_id, kind) VALUES ($1, 'chat')", Params{std::to_string(other)});
  c_->exec("DELETE FROM chats WHERE id = $1", Params{std::to_string(chat_)});
  EXPECT_EQ(c_->exec("SELECT count(*) FROM runs").at(0, 0), "1");
  EXPECT_EQ(c_->exec("SELECT count(*) FROM run_aggregates").at(0, 0), "0");
  // Their directories are now unreferenced; remove_runs (the API) takes them at once.
  RunRetention r(tdb_->conninfo(), runs(), 7);
  r.remove_runs({"20261210-100000-1", "20261210-100000-2", "../../etc"});
  EXPECT_FALSE(fs::exists(runs() / "20261210-100000-1"));
  EXPECT_FALSE(fs::exists(runs() / "20261210-100000-2"));
}

TEST(RetentionIds, OnlyRunIdsAreTouched) {
  EXPECT_TRUE(RunRetention::is_run_id("20261211-162927-1"));
  EXPECT_TRUE(RunRetention::is_run_id("fake-1234-5"));
  for (const char* bad : {"", "..", "../x", "20261211-162927-1/..", "notes", "20261211-162927-", "/tmp"})
    EXPECT_FALSE(RunRetention::is_run_id(bad)) << bad;
}

}  // namespace
}  // namespace doli::server
