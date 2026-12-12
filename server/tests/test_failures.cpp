// Failure tests of the Phase 2 gate (item 4), label db: the real server
// with fake engines.
//   - DatabaseRestart: PostgreSQL stops while a turn streams and starts
//     again; the server reports it, fails fast while it is down, and works
//     afterwards without a restart. Runs its own throw-away cluster
//     (initdb/pg_ctl in a temporary directory, no sudo), so the system
//     cluster is never touched.
//   - CancelStorm: many turns queued at once, cancelled by chat, by job, as
//     the active job and by clients that go away, all at the same time;
//     every stream ends, the queue drains, every chat takes a new turn.
// (The engine killed mid-generation is ServerApi.EngineKilledMidTurnThenRecovers
// and, with the real engine, EngineTurn.EngineKilledMidTurnRecoversWithoutServerRestart.)
//
// Added in M3.5 (failure injection, spec phase 8):
//   - DatabaseNotUpAtStart: the server waits for PostgreSQL at start-up
//     instead of exiting into systemd's restart limit.
//   - OversizeAndHostileUploads: bodies over the 64 MiB limit, files over
//     4 MiB, too many files, a 4 MiB message, a PNG that claims 30000 x 30000
//     pixels; each is refused and the server keeps serving.
//   - AuxEngineKilledWhileIndexing: the aux engine dies mid-ingest; once the
//     supervisor restarts it, every document is indexed.
// (A GPU fault, exit 4, is ChatTurnTest.EngineCrashMidTurnIsAnErrorAndTheNextTurnWorks
// with the fake engine and EngineTurn.CudaFaultMidTurnRestartsTheEngine with
// the real one.)

#include <gtest/gtest.h>

#include <signal.h>

#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <thread>

#include "common/json.h"
#include "db/pg.h"
#include "http_client.h"
#include "server_fixture.h"
#include "test_support.h"

namespace doli::server {
namespace {

using namespace std::chrono_literals;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using test::eventually;
using test::J;
using test::request;
using test::Response;
using test::Server;
using test::SseEvent;

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// A PostgreSQL 16 cluster in a temporary directory, listening on a Unix
// socket in that directory and a free port number.
class TempCluster {
 public:
  TempCluster() {
    const char* env = std::getenv("DOLI_PG_BIN");
    bin_ = env ? env : "/usr/lib/postgresql/16/bin";
    if (!fs::exists(fs::path(bin_) / "initdb")) return;
    port_ = test::free_port();
    data_ = dir_.path() / "data";
    ok_ = run("'" + bin_ + "/initdb' -D '" + data_.string() + "' --auth=trust --no-sync -E UTF8 >'" +
              (dir_.path() / "initdb.log").string() + "' 2>&1") &&
          start();
    if (ok_) {
      db::PgConnection c("host=" + dir_.path().string() + " port=" + std::to_string(port_) + " dbname=postgres");
      c.exec("CREATE DATABASE doli");
    }
  }
  ~TempCluster() {
    if (ok_) stop();
  }
  bool ok() const { return ok_; }
  std::string conninfo() const {
    return "host=" + dir_.path().string() + " port=" + std::to_string(port_) + " dbname=doli";
  }
  bool start() {
    return run("'" + bin_ + "/pg_ctl' -D '" + data_.string() + "' -l '" + (dir_.path() / "pg.log").string() +
               "' -w -o \"-p " + std::to_string(port_) + " -k '" + dir_.path().string() +
               "' -c listen_addresses='' -c fsync=off\" start >/dev/null 2>&1");
  }
  bool stop() {
    return run("'" + bin_ + "/pg_ctl' -D '" + data_.string() + "' -m fast -w stop >/dev/null 2>&1");
  }

 private:
  static bool run(const std::string& cmd) { return std::system(cmd.c_str()) == 0; }
  test::TempDir dir_;
  std::string bin_;
  fs::path data_;
  int port_ = 0;
  bool ok_ = false;
};

std::string say_body(const std::string& text, int max_tokens = 64) {
  json::Value b = json::Object{};
  b.set("content", text);
  b.set("max_tokens", max_tokens);
  return json::dump(b);
}

std::string terminal(const Response& r) { return r.events.empty() ? std::string() : r.events.back().event; }

TEST(Failures, DatabaseRestart) {
  DOLI_REQUIRE_DB();
  TempCluster pg;
  if (!pg.ok()) GTEST_SKIP() << "no PostgreSQL 16 binaries (set DOLI_PG_BIN)";
  Server s(5, false, pg.conninfo());
  const int p = s.port;
  struct DumpLog {
    Server& s;
    ~DumpLog() {
      if (::testing::Test::HasFailure()) std::printf("--- server log ---\n%s\n", s.log().c_str());
    }
  } dump{s};
  const auto chat = J(request(p, "POST", "/api/chats", "{}")).at("id").as_int();
  const std::string cpath = "/api/chats/" + std::to_string(chat) + "/messages";
  const auto other = J(request(p, "POST", "/api/chats", "{}")).at("id").as_int();
  ASSERT_EQ(terminal(request(p, "POST", cpath, say_body("before"))), "done");

  // A turn streams while the database goes away and comes back.
  Response inflight;
  std::atomic<bool> streaming{false};
  std::thread t([&] {
    inflight = request(p, "POST", cpath, say_body("during [long]", 3000), [&](const SseEvent& e) {
      if (e.event == "token") streaming = true;
      return true;
    });
  });
  struct Join {
    std::thread& t;
    ~Join() {
      if (t.joinable()) t.join();
    }
  } join_on_exit{t};
  ASSERT_TRUE(eventually([&] { return streaming.load(); }, 10s));
  const auto t_down = Clock::now();
  ASSERT_TRUE(pg.stop());
  std::printf("[ metric ] database stopped in %.0f ms\n", ms_since(t_down));

  // While it is down: health says so, and requests fail fast instead of hanging.
  ASSERT_TRUE(eventually(
      [&] {
        const auto h = request(p, "GET", "/api/health");
        return h.status == 200 && J(h).at("status").as_string() == "degraded" &&
               !J(h).at("database").at("ok").as_bool();
      },
      10s));
  auto t0 = Clock::now();
  const auto down_list = request(p, "GET", "/api/chats");
  const double down_ms = ms_since(t0);
  EXPECT_GE(down_list.status, 500) << down_list.body;
  EXPECT_LT(down_ms, 6000);  // database.timeout_ms (5 s) at most
  t0 = Clock::now();
  const auto down_say = request(p, "POST", "/api/chats/" + std::to_string(chat) + "/messages", say_body("x"));
  EXPECT_EQ(down_say.status, 409) << down_say.body;  // that chat's turn is still running
  const auto down_other =
      request(p, "POST", "/api/chats/" + std::to_string(other) + "/messages", say_body("x"));
  EXPECT_EQ(down_other.status, 503) << down_other.body;
  if (down_other.status == 503) {
    EXPECT_EQ(J(down_other).at("error").at("code").as_string(), "database_unavailable");
  }
  std::printf("[ metric ] while down: GET /api/chats -> %d in %.0f ms; POST message (other chat) -> %d in %.0f ms\n",
              down_list.status, down_ms, down_other.status, ms_since(t0));
  // The streaming turn keeps going (the engine does not need the database).
  std::this_thread::sleep_for(500ms);

  // Back up: everything works again without restarting the server.
  ASSERT_TRUE(pg.start());
  const auto t_up = Clock::now();
  ASSERT_TRUE(eventually(
      [&] {
        const auto h = request(p, "GET", "/api/health");
        return h.status == 200 && J(h).at("status").as_string() == "ok";
      },
      15s))
      << s.log();
  std::printf("[ metric ] health ok %.0f ms after the database started\n", ms_since(t_up));
  request(p, "POST", "/api/generation/cancel", R"({"chat_id": )" + std::to_string(chat) + "}");
  if (t.joinable()) t.join();
  const auto end = terminal(inflight);
  if (end != "done" && end != "error") {
    std::printf("[ debug ] status %d, %zu events, body %zu bytes; last 600:\n%s\n", inflight.status,
                inflight.events.size(), inflight.body.size(),
                inflight.body.substr(inflight.body.size() > 600 ? inflight.body.size() - 600 : 0).c_str());
  }
  EXPECT_TRUE(end == "done" || end == "error") << inflight.body.substr(inflight.body.size() > 2000 ? inflight.body.size() - 2000 : 0);
  std::printf("[ metric ] the turn that spanned the outage ended with %s%s\n", end.c_str(),
              end == "error" ? (" (" + inflight.events.back().data.at("code").as_string() + ")").c_str() : "");

  // Every kind of request works again: the pool (Drogon) and the worker connections reconnected.
  EXPECT_EQ(request(p, "GET", "/api/chats").status, 200);
  const auto after = request(p, "POST", cpath, say_body("after"));
  ASSERT_EQ(terminal(after), "done") << after.body;
  EXPECT_EQ(request(p, "POST", "/api/chats", R"({"title": "new"})").status, 201);
  const auto msgs = J(request(p, "GET", cpath)).at("messages");
  int users = 0;
  for (const auto& m : msgs.as_array()) users += m.at("role").as_string() == "user";
  EXPECT_EQ(users, 3);  // before, during, after (the rejected one was never stored)
  EXPECT_EQ(J(request(p, "GET", "/api/runs?chat_id=" + std::to_string(chat))).at("runs").size() >= 2, true);

  // A second outage while idle, to show it is not a one-off.
  ASSERT_TRUE(pg.stop());
  ASSERT_TRUE(pg.start());
  ASSERT_TRUE(eventually([&] { return request(p, "GET", "/api/chats").status == 200; }, 15s));
  EXPECT_EQ(terminal(request(p, "POST", cpath, say_body("again"))), "done");
}

TEST(Failures, CancelStorm) {
  DOLI_REQUIRE_DB();
  Server s(3);
  const int p = s.port;
  const auto pid_before = J(request(p, "GET", "/api/system")).at("engines").at("llm").at("pid").as_int();
  constexpr int kChats = 16;
  std::vector<std::int64_t> chats;
  for (int i = 0; i < kChats; ++i) chats.push_back(J(request(p, "POST", "/api/chats", "{}")).at("id").as_int());

  // Every chat queues a turn that would run for about 6 s.
  std::vector<Response> streams(kChats);
  std::vector<std::thread> readers;
  std::vector<double> ended_ms(kChats, -1);
  const auto t_start = Clock::now();
  std::atomic<int> queued{0};
  for (int i = 0; i < kChats; ++i) {
    readers.emplace_back([&, i] {
      const bool goes_away = i % 4 == 3;  // a client that closes the connection after the first event
      bool counted = false;
      streams[i] = request(p, "POST", "/api/chats/" + std::to_string(chats[i]) + "/messages",
                           say_body("storm " + std::to_string(i) + " [long]", 2000), [&](const SseEvent& e) {
                             if (!counted && e.event == "queue") {
                               counted = true;
                               ++queued;
                             }
                             return !goes_away;
                           });
      ended_ms[i] = ms_since(t_start);
    });
  }
  ASSERT_TRUE(eventually([&] { return queued.load() == kChats; }, 10s));

  // The storm: by chat, by job id (twice), the active one repeatedly, and an unknown job.
  const auto snap = J(request(p, "GET", "/api/queue"));
  std::vector<std::int64_t> job_ids;
  for (const auto& w : snap.at("waiting").as_array()) job_ids.push_back(w.at("job_id").as_int());
  std::vector<std::thread> storm;
  std::atomic<int> cancel_errors{0};
  for (int i = 0; i < kChats; i += 4) {
    storm.emplace_back([&, i] {
      if (request(p, "POST", "/api/generation/cancel", R"({"chat_id": )" + std::to_string(chats[i]) + "}").status != 200)
        ++cancel_errors;
    });
  }
  for (std::size_t k = 0; k < job_ids.size(); k += 3) {
    for (int rep = 0; rep < 2; ++rep) {
      storm.emplace_back([&, k] {
        if (request(p, "POST", "/api/generation/cancel", R"({"job_id": )" + std::to_string(job_ids[k]) + "}").status != 200)
          ++cancel_errors;
      });
    }
  }
  storm.emplace_back([&] {
    for (int n = 0; n < 40; ++n) {
      if (request(p, "POST", "/api/generation/cancel", "{}").status != 200) ++cancel_errors;
      std::this_thread::sleep_for(25ms);
    }
  });
  storm.emplace_back([&] {
    if (request(p, "POST", "/api/generation/cancel", R"({"job_id": 987654321})").status != 200) ++cancel_errors;
  });
  for (auto& t : storm) t.join();
  // Whatever is left gets cancelled as the active job until the queue is empty.
  ASSERT_TRUE(eventually(
      [&] {
        request(p, "POST", "/api/generation/cancel", "{}");
        const auto q = J(request(p, "GET", "/api/queue"));
        return q.at("active").is_null() && q.at("waiting").size() == 0 && q.at("preparing").size() == 0;
      },
      30s))
      << json::dump(J(request(p, "GET", "/api/queue")));
  for (auto& t : readers) t.join();
  const double drained_ms = ms_since(t_start);
  EXPECT_EQ(cancel_errors.load(), 0);

  // Every stream that was read to its end ended with done, as cancelled (or
  // finished if it ran before the storm reached it).
  int cancelled = 0, finished = 0, went_away = 0;
  for (int i = 0; i < kChats; ++i) {
    if (i % 4 == 3) {
      ++went_away;
      continue;
    }
    ASSERT_EQ(terminal(streams[i]), "done") << i << ": " << streams[i].body.substr(0, 500);
    const auto reason = streams[i].events.back().data.at("stop_reason").as_string();
    if (reason == "cancelled") ++cancelled;
    else ++finished;
  }
  std::printf("[ metric ] cancel storm: %d turns, %d cancelled, %d finished, %d clients went away; drained in %.0f ms\n",
              kChats, cancelled, finished, went_away, drained_ms);
  EXPECT_GE(cancelled, kChats / 2);

  // Every chat takes a new turn (busy flags released, also for clients that went away).
  for (int i = 0; i < kChats; ++i) {
    Response r;
    ASSERT_TRUE(eventually(
        [&] {
          r = request(p, "POST", "/api/chats/" + std::to_string(chats[i]) + "/messages", say_body("still there?"));
          return r.status != 409;
        },
        10s))
        << i;
    ASSERT_EQ(terminal(r), "done") << i << ": " << r.body.substr(0, 500);
    EXPECT_EQ(r.events.back().data.at("stop_reason").as_string(), "stop");
    // Stored states are consistent: no assistant message left without a final status.
    const auto stored = J(request(p, "GET", "/api/chats/" + std::to_string(chats[i]) + "/messages"));
    for (const auto& m : stored.at("messages").as_array()) {
      if (m.at("role").as_string() != "assistant") continue;
      const auto st = m.at("status").as_string();
      EXPECT_TRUE(st == "complete" || st == "cancelled") << json::dump(m);
    }
  }
  // The engine was never restarted for it, and the server is healthy.
  EXPECT_EQ(J(request(p, "GET", "/api/system")).at("engines").at("llm").at("pid").as_int(), pid_before);
  EXPECT_EQ(J(request(p, "GET", "/api/health")).at("status").as_string(), "ok");
}

TEST(Failures, DatabaseNotUpAtStart) {
  DOLI_REQUIRE_DB();
  TempCluster pg;
  if (!pg.ok()) GTEST_SKIP() << "no PostgreSQL 16 binaries (set DOLI_PG_BIN)";
  ASSERT_TRUE(pg.stop());
  Server s(Server::Deferred{});
  s.conninfo_ = pg.conninfo();
  std::thread later([&] {
    std::this_thread::sleep_for(3s);
    pg.start();
  });
  s.start_fake();  // waits up to 10 s for a healthy server
  later.join();
  EXPECT_NE(s.log().find("db: waiting for PostgreSQL"), std::string::npos) << s.log();
  const auto chat = s.new_chat();
  EXPECT_EQ(terminal(s.say(chat, "hello")), "done");
}

// A PNG header that claims 30000 x 30000 pixels (2.7 GB as RGB).
constexpr const char* kPngBomb =
    "iVBORw0KGgoAAAANSUhEUgAAdTAAAHUwCAIAAADpRW/tAAAADElEQVR4nGNgoAwAAABAAAG3NHzvAAAAAElFTkSuQmCC";

TEST(Failures, OversizeAndHostileUploads) {
  DOLI_REQUIRE_DB();
  Server s;
  const int p = s.port;
  const auto project = J(request(p, "POST", "/api/projects", R"({"name": "uploads"})")).at("id").as_int();
  const std::string docs = "/api/projects/" + std::to_string(project) + "/documents";
  auto doc = [](const std::string& path, std::size_t bytes) {
    json::Value d = json::Object{};
    d.set("path", path);
    d.set("content", "# T\n" + std::string(bytes > 4 ? bytes - 4 : 0, 'x'));
    return d;
  };

  // Over the 64 MiB body limit: 413, before the body is parsed.
  const auto huge = request(p, "POST", docs, std::string(65u << 20, ' '));
  EXPECT_EQ(huge.status, 413) << huge.body.substr(0, 200);
  // One file over 4 MiB, or more than 500 files: the whole request is refused.
  json::Value big = json::Object{};
  big.set("documents", json::Array{doc("big.md", (4u << 20) + 1)});
  const auto r1 = request(p, "POST", docs, json::dump(big));
  EXPECT_EQ(r1.status, 400);
  EXPECT_NE(r1.body.find("larger than 4 MiB"), std::string::npos) << r1.body;
  json::Array many;
  for (int i = 0; i < 501; ++i) many.push_back(doc("d" + std::to_string(i) + ".md", 10));
  json::Value lots = json::Object{};
  lots.set("documents", std::move(many));
  EXPECT_EQ(request(p, "POST", docs, json::dump(lots)).status, 400);
  EXPECT_EQ(s.get(docs).at("documents").size(), 0u);

  // A message over 4 MiB, and an image that would decode to 2.7 GB.
  const auto chat = s.new_chat();
  const std::string msgs = "/api/chats/" + std::to_string(chat) + "/messages";
  EXPECT_EQ(request(p, "POST", msgs, say_body(std::string((4u << 20) + 1, 'a'))).status, 400);
  json::Value bomb = json::Object{};
  bomb.set("content", "what is this?");
  bomb.set("images", json::Array{std::string("data:image/png;base64,") + kPngBomb});
  const auto r2 = request(p, "POST", msgs, json::dump(bomb));
  EXPECT_EQ(r2.status, 400);
  EXPECT_NE(r2.body.find("too large"), std::string::npos) << r2.body;
  EXPECT_EQ(s.get(msgs).at("messages").size(), 0u);

  // The server is unharmed: health, a turn, an upload of the right size.
  EXPECT_EQ(J(request(p, "GET", "/api/health")).at("status").as_string(), "ok");
  EXPECT_EQ(terminal(s.say(chat, "still fine?")), "done");
  json::Value ok = json::Object{};
  ok.set("documents", json::Array{doc("fine.md", 4u << 20)});
  EXPECT_EQ(request(p, "POST", docs, json::dump(ok)).status, 202);
}

TEST(Failures, AuxEngineKilledWhileIndexing) {
  DOLI_REQUIRE_DB();
  Server s(Server::Deferred{});
  const auto cfg = s.dir.path() / "server.json";
  std::ofstream(cfg) << R"({"engines": {"ping_interval_ms": 200, "ping_timeout_ms": 100,
                            "restart": {"backoff_initial_ms": 50}, "aux": {"args": ["--aux-ms", "20"]}}})";
  s.start(cfg, test::fake_engine_bin(), true, 10s);
  const int p = s.port;
  const auto project = J(request(p, "POST", "/api/projects", R"({"name": "ingest"})")).at("id").as_int();
  const std::string docs = "/api/projects/" + std::to_string(project) + "/documents";
  json::Array list;
  for (int i = 0; i < 40; ++i) {
    json::Value d = json::Object{};
    d.set("path", "notes/n" + std::to_string(i) + ".md");
    std::string body = "# Note " + std::to_string(i) + "\n";
    for (int k = 0; k < 6; ++k) body += "\n## Part " + std::to_string(k) + "\n\nSome text about topic " + std::to_string(i * 7 + k) + ".\n";
    d.set("content", body);
    list.push_back(std::move(d));
  }
  json::Value up = json::Object{};
  up.set("documents", std::move(list));
  ASSERT_EQ(request(p, "POST", docs, json::dump(up)).status, 202);

  auto counts = [&] {
    std::map<std::string, int> c;
    const auto now = s.get(docs);
    for (const auto& d : now.at("documents").as_array()) ++c[d.at("status").as_string()];
    return c;
  };
  ASSERT_TRUE(eventually([&] { return counts()["ready"] >= 3; }, 20s));
  const auto pid = s.get("/api/system").at("engines").at("aux").at("pid").as_int();
  ASSERT_GT(pid, 0);
  ::kill(static_cast<pid_t>(pid), SIGKILL);
  const int ready_at_kill = counts()["ready"];
  EXPECT_LT(ready_at_kill, 40) << "indexing finished before the engine was killed";
  std::map<std::string, int> c;
  const bool done = eventually(
      [&] {
        c = counts();
        return c["ready"] + c["error"] == 40;
      },
      60s);
  ASSERT_TRUE(done) << "ready " << c["ready"] << ", error " << c["error"] << ", pending " << c["pending"]
                    << ", indexing " << c["indexing"] << "\n"
                    << s.log();
  EXPECT_EQ(c["ready"], 40) << "documents left in error after the aux engine came back";
  EXPECT_NE(s.get("/api/system").at("engines").at("aux").at("pid").as_int(), pid);
}

TEST(Failures, DeletingAChatRemovesItsRunRecords) {
  DOLI_REQUIRE_DB();
  Server s;
  const int p = s.port;
  const auto chat = s.new_chat();
  const auto keep = s.new_chat();
  ASSERT_EQ(terminal(s.say(chat, "hello")), "done");
  ASSERT_EQ(terminal(s.say(keep, "stay")), "done");
  db::PgConnection c(s.db.conninfo());
  const auto ids = c.exec("SELECT engine_run_id, chat_id FROM runs WHERE engine_run_id IS NOT NULL ORDER BY id");
  ASSERT_EQ(ids.rows(), 2);
  const auto gone = s.dir.path() / "runs" / ids.at(0, 0), kept = s.dir.path() / "runs" / ids.at(1, 0);
  ASSERT_TRUE(fs::exists(gone));
  ASSERT_EQ(request(p, "DELETE", "/api/chats/" + std::to_string(chat)).status, 204);
  EXPECT_TRUE(eventually([&] { return !fs::exists(gone); }, 5s));
  EXPECT_TRUE(fs::exists(kept));
  EXPECT_EQ(c.exec("SELECT count(*) FROM runs").at(0, 0), "1");
  // Disk use on the System screen, measured again after the delete.
  json::Value st;
  ASSERT_TRUE(eventually([&] {
    st = s.get("/api/system");
    return st.find("storage") && st.at("storage").at("run_dirs").as_int() == 1;
  }, 5s)) << json::dump(st);
  EXPECT_EQ(st.at("storage").at("retention_days").as_int(), 7);
  EXPECT_GT(st.at("storage").at("database_bytes").as_int(), 0);
}

}  // namespace
}  // namespace doli::server
