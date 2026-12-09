#pragma once
// Shared by the chat turn tests: an EventStream that records events, and a
// fixture with a throw-away database, the fake engine under the real
// supervisor, the generation queue and the serving state.

#include <gtest/gtest.h>

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "common/json.h"
#include "db/migrate.h"
#include "db/pg.h"
#include "gen/chat_turn.h"
#include "gen/queue.h"
#include "gen/serving.h"
#include "store/settings.h"
#include "supervisor/supervisor.h"
#include "telemetry/aggregator.h"
#include "test_support.h"

namespace doli::server {

// Collects events; thread-safe.
class Collector : public EventStream {
 public:
  bool send(const std::string& event, const json::Value& data) override {
    std::lock_guard lock(mu_);
    if (closed_) return true;
    events_.emplace_back(event, data);
    cv_.notify_all();
    return !gone_;
  }
  void close() override {
    std::lock_guard lock(mu_);
    closed_ = true;
    cv_.notify_all();
  }
  void go_away() {
    std::lock_guard lock(mu_);
    gone_ = true;
  }
  bool wait_closed(std::chrono::milliseconds t) {
    std::unique_lock lock(mu_);
    return cv_.wait_for(lock, t, [this] { return closed_; });
  }
  bool wait_event(const std::string& name, std::chrono::milliseconds t) {
    std::unique_lock lock(mu_);
    return cv_.wait_for(lock, t, [&] {
      for (const auto& e : events_)
        if (e.first == name) return true;
      return false;
    });
  }
  std::vector<std::pair<std::string, json::Value>> events() {
    std::lock_guard lock(mu_);
    return events_;
  }
  std::vector<std::string> names() {
    std::vector<std::string> n;
    for (const auto& e : events()) n.push_back(e.first);
    return n;
  }
  json::Value last(const std::string& name) {
    json::Value v;
    for (const auto& e : events())
      if (e.first == name) v = e.second;
    return v;
  }
  std::string text(const std::string& name) {
    std::string s;
    for (const auto& e : events())
      if (e.first == name) s += e.second.at("text").as_string();
    return s;
  }

 private:
  std::mutex mu_;
  std::condition_variable cv_;
  std::vector<std::pair<std::string, json::Value>> events_;
  bool closed_ = false, gone_ = false;
};

using namespace std::chrono_literals;

inline TurnRequest max_tokens(int n) {
  TurnRequest r;
  r.max_tokens = n;
  return r;
}

inline TurnRequest request(std::int64_t chat, std::int64_t message) {
  TurnRequest r;
  r.chat_id = chat;
  r.user_message_id = message;
  return r;
}

class ChatFixture : public ::testing::Test {
 protected:
  using Params = std::vector<std::optional<std::string>>;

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

}  // namespace doli::server
