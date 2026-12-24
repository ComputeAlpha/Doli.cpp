// Migrations and the spec 7.7 schema on a throw-away database (label db).

#include <gtest/gtest.h>

#include <algorithm>
#include <set>

#include "db/migrate.h"
#include "db/pg.h"
#include "store/settings.h"
#include "test_support.h"

namespace doli::server {
namespace {

using db::PgConnection;
using db::PgError;

class DbSchema : public ::testing::Test {
 protected:
  void SetUp() override {
    DOLI_REQUIRE_DB();
    tmp_ = std::make_unique<test::TempDatabase>();
    c_ = std::make_unique<PgConnection>(tmp_->conninfo());
  }
  void TearDown() override {
    c_.reset();
    tmp_.reset();
  }
  std::string one(const std::string& sql, const std::vector<std::optional<std::string>>& p = {}) {
    return c_->exec(sql, p).at(0, 0);
  }

  std::unique_ptr<test::TempDatabase> tmp_;
  std::unique_ptr<PgConnection> c_;
};

TEST_F(DbSchema, AppliesEveryTableOnce) {
  const auto r = db::migrate(*c_, db::builtin_migrations());
  EXPECT_EQ(r.applied.size(), db::builtin_migrations().size());
  EXPECT_EQ(r.schema_version, db::builtin_migrations().back().version);

  std::set<std::string> tables;
  auto t = c_->exec("SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'");
  for (int i = 0; i < t.rows(); ++i) tables.insert(t.at(i, 0));
  for (const char* want : {"projects", "documents", "chunks", "chats", "messages", "runs", "run_aggregates",
                           "prompt_versions", "eval_cases", "eval_results", "settings", "schema_migrations"}) {
    EXPECT_TRUE(tables.count(want)) << "missing table " << want;
  }

  // Second run: nothing to do.
  const auto again = db::migrate(*c_, db::builtin_migrations());
  EXPECT_TRUE(again.applied.empty());
  EXPECT_EQ(again.schema_version, r.schema_version);
}

TEST_F(DbSchema, EmbeddingIs1024DimVector) {
  db::migrate(*c_, db::builtin_migrations());
  EXPECT_EQ(one("SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
                "WHERE attrelid = 'chunks'::regclass AND attname = 'embedding'"),
            "vector(1024)");
  // A cosine distance works on the column type.
  EXPECT_EQ(one("SELECT (array_fill(1::real, ARRAY[1024])::vector(1024) <=> "
                "array_fill(1::real, ARRAY[1024])::vector(1024))::text"),
            "0");
}

TEST_F(DbSchema, RefusesAChangedMigration) {
  db::migrate(*c_, db::builtin_migrations());
  c_->exec("UPDATE schema_migrations SET checksum = 'deadbeefdeadbeef' WHERE version = 1");
  try {
    db::migrate(*c_, db::builtin_migrations());
    FAIL();
  } catch (const PgError& e) {
    EXPECT_NE(std::string(e.what()).find("was changed after it was applied"), std::string::npos) << e.what();
  }
}

TEST_F(DbSchema, RefusesANewerSchema) {
  db::migrate(*c_, db::builtin_migrations());
  c_->exec("INSERT INTO schema_migrations (version, name, checksum) VALUES (9999, '9999_future.sql', 'x')");
  try {
    db::migrate(*c_, db::builtin_migrations());
    FAIL();
  } catch (const PgError& e) {
    EXPECT_NE(std::string(e.what()).find("newer than this build"), std::string::npos) << e.what();
  }
}

TEST_F(DbSchema, FailedMigrationRollsBackCompletely) {
  db::migrate(*c_, db::builtin_migrations());
  auto list = db::builtin_migrations();
  static const std::string bad = "CREATE TABLE half_done (x int); SELECT no_such_function();";
  list.push_back({list.back().version + 1, "9998_bad.sql", bad});
  EXPECT_THROW(db::migrate(*c_, list), PgError);
  EXPECT_EQ(one("SELECT to_regclass('public.half_done') IS NULL"), "t");
  EXPECT_EQ(db::schema_version(*c_), db::builtin_migrations().back().version);
}

TEST_F(DbSchema, OnlyOneActivePromptVersionPerName) {
  db::migrate(*c_, db::builtin_migrations());
  c_->exec("INSERT INTO prompt_versions (name, body, active) VALUES ('persona', 'v1', true)");
  c_->exec("INSERT INTO prompt_versions (name, body, active) VALUES ('persona', 'v2', false)");
  c_->exec("INSERT INTO prompt_versions (name, body, active) VALUES ('tools', 't1', true)");
  try {
    c_->exec("INSERT INTO prompt_versions (name, body, active) VALUES ('persona', 'v3', true)");
    FAIL();
  } catch (const PgError& e) {
    EXPECT_EQ(e.sqlstate(), "23505");  // unique_violation
  }
}

TEST_F(DbSchema, DeletesCascadeToRuns) {
  db::migrate(*c_, db::builtin_migrations());
  const auto project = one("INSERT INTO projects (name) VALUES ('p') RETURNING id");
  const auto doc = one(
      "INSERT INTO documents (project_id, path, content_hash) VALUES ($1, 'a.md', 'h') RETURNING id", {project});
  c_->exec("INSERT INTO chunks (document_id, project_id, ordinal, line_start, line_end, text) "
           "VALUES ($1, $2, 0, 1, 3, 'x')",
           {doc, project});
  const auto chat = one("INSERT INTO chats (project_id, title) VALUES ($1, 'c') RETURNING id", {project});
  const auto run = one("INSERT INTO runs (chat_id, seed) VALUES ($1, 7) RETURNING id", {chat});
  c_->exec("INSERT INTO messages (chat_id, role, content, run_id) VALUES ($1, 'assistant', 'hi', $2)",
           {chat, run});
  c_->exec("INSERT INTO run_aggregates (run_id) VALUES ($1)", {run});

  c_->exec("DELETE FROM projects WHERE id = $1", {project});
  EXPECT_EQ(one("SELECT count(*) FROM documents"), "0");
  EXPECT_EQ(one("SELECT count(*) FROM chunks"), "0");
  EXPECT_EQ(one("SELECT count(*) FROM chats"), "0");
  EXPECT_EQ(one("SELECT count(*) FROM messages"), "0");
  // Runs go with their chat (migration 0006, decision 2026-12-11; until then
  // they stayed, detached).
  EXPECT_EQ(one("SELECT count(*) FROM runs"), "0");
  EXPECT_EQ(one("SELECT count(*) FROM run_aggregates"), "0");
}

TEST_F(DbSchema, SettingsAreKeptPerModelProfile) {
  db::migrate(*c_, db::builtin_migrations());
  const auto& ps = builtin_profiles();
  SettingsStore ink(tmp_->conninfo(), ps[0]);
  ink.load();
  ink.update(json::parse(R"({"context_mode": "128k", "agent": {"max_tool_rounds": 3}})"));
  SettingsStore q4(tmp_->conninfo(), ps[1]);
  q4.load();
  // A model key is the profile's own; a shared key is shared.
  EXPECT_EQ(q4.get().at("context_mode").as_string(), "256k");
  EXPECT_EQ(q4.get().at("agent").at("max_tool_rounds").as_int(), 3);
  q4.update(json::parse(R"({"context_mode": "1m"})"));
  SettingsStore again(tmp_->conninfo(), ps[0]);
  again.load();
  EXPECT_EQ(again.get().at("context_mode").as_string(), "128k");
  EXPECT_EQ(one("SELECT count(*) FROM settings WHERE key = 'context_mode'"), "2");
  EXPECT_EQ(one("SELECT profile FROM settings WHERE key = 'agent'"), "");
}

TEST_F(DbSchema, MigrationMovesModelSettingsToInkling) {
  // Settings stored before 0007 were Inkling's.
  auto upto = db::builtin_migrations();
  while (!upto.empty() && upto.back().version >= 7) upto.pop_back();
  db::migrate(*c_, upto);
  c_->exec(R"(INSERT INTO settings (key, value) VALUES ('context_mode', '"128k"'), ('agent', '{"max_tool_rounds": 2}'))");
  c_->exec("INSERT INTO chats (context_mode) VALUES ('128k')");
  db::migrate(*c_, db::builtin_migrations());
  EXPECT_EQ(one("SELECT profile FROM settings WHERE key = 'context_mode'"), "inkling-2-mini");
  EXPECT_EQ(one("SELECT profile FROM settings WHERE key = 'agent'"), "");
  SettingsStore ink(tmp_->conninfo(), builtin_profiles()[0]);
  ink.load();
  EXPECT_EQ(ink.get().at("context_mode").as_string(), "128k");
  EXPECT_EQ(ink.get().at("agent").at("max_tool_rounds").as_int(), 2);
}

TEST_F(DbSchema, ChecksRejectBadValues) {
  db::migrate(*c_, db::builtin_migrations());
  const auto chat = one("INSERT INTO chats DEFAULT VALUES RETURNING id");
  EXPECT_THROW(c_->exec("INSERT INTO messages (chat_id, role) VALUES ($1, 'robot')", {chat}), PgError);
  EXPECT_THROW(c_->exec("UPDATE chats SET context_mode = '512k'"), PgError);
  c_->exec("UPDATE chats SET context_mode = '256k'");  // Qwen4's modes (0007)
  c_->exec("INSERT INTO runs (chat_id, model_id) VALUES ($1, 'qwen4-35b-a3b')", {chat});
  EXPECT_THROW(c_->exec("UPDATE runs SET source = 'other'"), PgError);
  const auto project = one("INSERT INTO projects (name) VALUES ('p') RETURNING id");
  EXPECT_THROW(c_->exec("INSERT INTO documents (project_id, path, content_hash, status) "
                        "VALUES ($1, 'a', 'h', 'weird')",
                        {project}),
               PgError);
  c_->exec("INSERT INTO documents (project_id, path, content_hash) VALUES ($1, 'a', 'h')", {project});
  EXPECT_THROW(c_->exec("INSERT INTO documents (project_id, path, content_hash) VALUES ($1, 'a', 'h2')", {project}),
               PgError);  // one row per path in a project
}

}  // namespace
}  // namespace doli::server
