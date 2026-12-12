// Records the frontend fixtures (M2.5, label gpu): the real server with the
// real engines over HTTP, a project made of the evaluation reference
// documents, and chats that exercise every event type. Writes, under
// <build>/contract/fixtures/, or $DOLI_FIXTURES_DIR (to refresh the committed
// set: DOLI_FIXTURES_DIR=docs/contracts/fixtures; decision 2026-12-12, so a
// GPU-tier run never rewrites the source tree):
//   sse/*.sse       raw server-sent event streams as sent on the wire
//   rest/*.json     responses of the REST endpoints the screens read
//   frames/*.bin    a range of a real run's telemetry frames, with the
//                   response headers in frames/index.json
// and checks every exchange against docs/contracts/openapi.yaml, so the
// contract is also validated on real model output. Paths under $HOME are
// written as "~".

#include <gtest/gtest.h>

#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <thread>

#include "common/json.h"
#include "contract_recording.h"
#include "http_client.h"
#include "server_fixture.h"
#include "test_support.h"

namespace doli::server {
namespace {

using namespace std::chrono_literals;
namespace fs = std::filesystem;
using test::eventually;
using test::J;
using test::request;
using test::Response;
using test::Server;
using test::SseEvent;

std::string sanitize(std::string s) {
  if (const char* home = std::getenv("HOME"); home && *home) {
    const std::string h = home;
    for (std::size_t i; (i = s.find(h)) != std::string::npos;) s.replace(i, h.size(), "~");
  }
  return s;
}

class Fixtures {
 public:
  explicit Fixtures(fs::path root) : root_(std::move(root)) {
    for (const char* d : {"sse", "rest", "frames"}) fs::create_directories(root_ / d);
  }
  void text(const std::string& rel, const std::string& body) {
    std::ofstream(root_ / rel, std::ios::binary) << sanitize(body);
    std::printf("[ fixture ] %s (%zu bytes)\n", rel.c_str(), body.size());
  }
  void json(const std::string& name, const Response& r) {
    ASSERT_EQ(r.status / 100, 2) << name << ": " << r.body;
    text("rest/" + name + ".json", r.body);
  }
  void sse(const std::string& name, const Response& r) {
    ASSERT_EQ(r.status, 200) << name << ": " << r.body;
    text("sse/" + name + ".sse", r.body);
  }
  const fs::path& root() const { return root_; }
  void binary(const std::string& rel, const std::string& bytes) {
    std::ofstream(root_ / rel, std::ios::binary) << bytes;
    std::printf("[ fixture ] %s (%zu bytes)\n", rel.c_str(), bytes.size());
  }

 private:
  fs::path root_;
};

std::string read_file(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

std::string events_summary(const Response& r) {
  std::string s;
  for (const auto& e : r.events) {
    if (e.event == "token" || e.event == "reasoning") continue;
    s += e.event + (e.event == "status" ? "(" + e.data.at("state").as_string() + ")" : "") + " ";
  }
  return s;
}

TEST(Fixtures, RecordedFromTheRealEngines) {
  DOLI_REQUIRE_DB();
  ASSERT_TRUE(test::contract_checker_available()) << "python3 with jsonschema and yaml";
  const char* out_env = std::getenv("DOLI_FIXTURES_DIR");
  Fixtures fx(out_env ? fs::path(out_env) : fs::path(DOLI_CONTRACT_OUT) / "fixtures");
  const auto rec_file = fs::path(DOLI_CONTRACT_OUT) / "exchanges-engine.jsonl";
  fs::create_directories(rec_file.parent_path());

  Server s{Server::Real{}};
  const int p = s.port;
  {
    test::Recording rec(rec_file);
    auto get = [&](const std::string& path) {
      auto r = request(p, "GET", path);
      EXPECT_EQ(r.status, 200) << path << ": " << r.body;
      return r;
    };
    auto post = [&](const std::string& path, const std::string& body, int status) {
      auto r = request(p, "POST", path, body);
      EXPECT_EQ(r.status, status) << path << ": " << r.body.substr(0, 500);
      return r;
    };

    fx.json("health", get("/api/health"));
    fx.json("system", get("/api/system"));
    fx.json("settings", get("/api/settings"));
    fx.json("prompts", get("/api/prompts"));
    fx.json("evals", get("/api/evals"));

    // A project of the evaluation reference documents.
    const auto project = J(post("/api/projects", R"({"name": "Workshop", "description": "Community bike workshop handbook"})", 201));
    const auto pid = project.at("id").as_int();
    const std::string pbase = "/api/projects/" + std::to_string(pid);
    json::Value docs = json::Array{};
    const fs::path ref = fs::path(DOLI_SOURCE_DIR) / "eval/doli/reference";
    for (const auto& e : fs::recursive_directory_iterator(ref)) {
      if (!e.is_regular_file()) continue;
      json::Value d = json::Object{};
      d.set("path", fs::relative(e.path(), ref).string());
      d.set("content", read_file(e.path()));
      docs.push_back(d);
    }
    json::Value body = json::Object{};
    body.set("documents", docs);
    fx.json("documents-upload", post(pbase + "/documents", json::dump(body), 202));
    ASSERT_TRUE(eventually(
        [&] {
          const auto c = J(request(p, "GET", pbase + "/documents")).at("counts");
          return c.at("ready").as_int() + c.at("error").as_int() == static_cast<std::int64_t>(docs.size());
        },
        600s))
        << s.log();
    const auto listing = get(pbase + "/documents");
    fx.json("documents", listing);
    std::int64_t menu_id = 0;
    const auto listed = J(listing);
    for (const auto& d : listed.at("documents").as_array())
      if (d.at("path").as_string() == "handbook/service-menu.md") menu_id = d.at("id").as_int();
    ASSERT_GT(menu_id, 0);
    fx.json("document", get("/api/documents/" + std::to_string(menu_id) + "?content=true"));
    fx.json("tables", get(pbase + "/tables"));
    const auto tables = J(get(pbase + "/tables")).at("tables");
    if (tables.size() > 0) fx.json("table", get(pbase + "/tables/" + tables.at(0).at("name").as_string()));
    fx.json("search", post(pbase + "/search", R"({"query": "How much is a full service?"})", 200));

    // The live feed while an ad hoc chat answers.
    std::atomic<bool> stop_live{false}, live_open{false};
    Response live;
    std::thread live_thread([&] {
      int frames = 0;
      live = request(p, "GET", "/api/live", {}, [&](const SseEvent& e) {
        live_open = true;
        if (e.event == "frame") ++frames;
        return !stop_live.load() && frames < 16;
      });
    });
    ASSERT_TRUE(eventually([&] { return live_open.load(); }, 10s));
    const auto adhoc = J(post("/api/chats", R"({"title": "Chain wear", "reasoning_effort": "low"})", 201));
    const std::string abase = "/api/chats/" + std::to_string(adhoc.at("id").as_int());
    const auto a1 = post(abase + "/messages",
                         R"({"content": "In three short bullet points: why do bicycle chains wear out?"})", 200);
    stop_live = true;
    live_thread.join();
    ASSERT_EQ(a1.events.back().event, "done") << a1.body.substr(0, 2000);
    fx.sse("chat-adhoc", a1);
    fx.sse("live", live);
    const auto adhoc_run = a1.events.back().data.at("run_id").as_int();

    // A project chat: retrieval, tool calls, citations; then a follow-up.
    const auto pchat = J(post("/api/chats", R"({"project_id": )" + std::to_string(pid) + R"(, "title": "Prices"})", 201));
    const std::string cbase = "/api/chats/" + std::to_string(pchat.at("id").as_int());
    const auto p1 = post(cbase + "/messages",
                         R"({"content": "With the labour price rise the board approved, what will a full service cost from January 2027?"})",
                         200);
    ASSERT_EQ(p1.events.back().event, "done") << p1.body.substr(0, 2000);
    std::printf("[ events ] project: %s\n", events_summary(p1).c_str());
    fx.sse("chat-project", p1);
    const auto p2 = post(cbase + "/messages",
                         R"({"content": "And what would a volunteer pay for an 11-speed chain?"})", 200);
    ASSERT_EQ(p2.events.back().event, "done") << p2.body.substr(0, 2000);
    std::printf("[ events ] follow-up: %s\n", events_summary(p2).c_str());
    fx.sse("chat-project-followup", p2);

    // A turn cancelled while it answers.
    const auto cc = J(post("/api/chats", R"({"title": "Cancelled"})", 201)).at("id").as_int();
    int tokens = 0;
    bool cancel_sent = false;
    std::thread canceller;
    const auto c1 = request(p, "POST", "/api/chats/" + std::to_string(cc) + "/messages",
                            R"({"content": "Write a long, detailed history of the bicycle.", "reasoning_effort": "none"})",
                            [&](const SseEvent& e) {
                              if (e.event == "token" && ++tokens == 30 && !cancel_sent) {
                                cancel_sent = true;
                                canceller = std::thread([&] {
                                  request(p, "POST", "/api/generation/cancel", R"({"chat_id": )" + std::to_string(cc) + "}");
                                });
                              }
                              return true;
                            });
    if (canceller.joinable()) canceller.join();
    ASSERT_EQ(c1.events.back().event, "done") << c1.body.substr(0, 2000);
    EXPECT_EQ(c1.events.back().data.at("stop_reason").as_string(), "cancelled");
    fx.sse("chat-cancelled", c1);

    // What the screens read afterwards.
    fx.json("chats", get("/api/chats"));
    fx.json("chat", get(cbase));
    fx.json("messages-project", get(cbase + "/messages"));
    fx.json("messages-adhoc", get(abase + "/messages"));
    fx.json("queue", get("/api/queue"));
    fx.json("runs", get("/api/runs"));
    ASSERT_TRUE(eventually(
        [&] { return J(request(p, "GET", "/api/runs/" + std::to_string(adhoc_run))).at("aggregates").is_object(); },
        60s));
    fx.json("run", get("/api/runs/" + std::to_string(adhoc_run)));
    fx.json("analytics-experts", get("/api/analytics/experts"));
    fx.json("analytics-loop", get("/api/analytics/loop"));
    fx.json("analytics-throughput", get("/api/analytics/throughput"));
    fx.json("analytics-coactivation", get("/api/analytics/coactivation?layer=8&pass=2&top=50"));

    // A range of the ad hoc run's frames.
    const auto fr = get("/api/runs/" + std::to_string(adhoc_run) + "/frames?start=0&count=128");
    ASSERT_EQ(fr.status, 200);
    fx.binary("frames/run-adhoc-0-128.bin", fr.body);
    json::Value idx = json::Object{};
    idx.set("file", "run-adhoc-0-128.bin");
    idx.set("request", "/api/runs/{id}/frames?start=0&count=128");
    for (const char* h : {"x-frame-size", "x-frame-start", "x-frame-count", "x-frame-total", "x-frame-version"})
      idx.set(h, static_cast<std::int64_t>(std::stoll(fr.headers.at(h))));
    fx.text("frames/index.json", json::dump(idx));
    EXPECT_EQ(fr.body.size(), static_cast<std::size_t>(std::stoll(fr.headers.at("x-frame-size")) *
                                                       std::stoll(fr.headers.at("x-frame-count"))));
    std::printf("[ contract ] %d exchanges recorded\n", rec.count());
  }
  EXPECT_EQ(test::check_contract(rec_file, true), 0);
  // Indented, for reading and diffs.
  const std::string fmt = "python3 '" DOLI_SOURCE_DIR "/server/tests/format_fixtures.py' " + fx.root().string() +
                          "/rest/*.json " + fx.root().string() + "/frames/index.json";
  EXPECT_EQ(std::system(fmt.c_str()), 0);
}

}  // namespace
}  // namespace doli::server
