// The HTTP API against its contract (M2.5, label db): walks every endpoint
// of docs/contracts/openapi.yaml through the real server with fake engines,
// records each exchange (request, status, headers, JSON body or SSE events)
// and has server/tests/check_api_contract.py check them:
//   - every operation of the contract was called and answered with a 2xx;
//   - every exchange matches an operation and a status the contract lists;
//   - every JSON body and SSE event validates against its schema.
// The exchanges are left in <build>/contract/exchanges.jsonl.

#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <atomic>
#include <thread>

#include "common/json.h"
#include "contract_recording.h"
#include "http_client.h"
#include "server_fixture.h"
#include "test_support.h"

namespace doli::server {
namespace {

using namespace std::chrono_literals;
using test::eventually;
using test::J;
using test::Recording;
using test::request;
using test::request_as;
using test::Response;
using test::Server;
using test::SseEvent;

std::string multipart(const std::string& boundary, const std::vector<std::pair<std::string, std::string>>& fields,
                      const std::vector<std::tuple<std::string, std::string, std::string>>& files) {
  std::string mp;
  for (const auto& [k, v] : fields)
    mp += "--" + boundary + "\r\nContent-Disposition: form-data; name=\"" + k + "\"\r\n\r\n" + v + "\r\n";
  for (const auto& [field, name, data] : files)
    mp += "--" + boundary + "\r\nContent-Disposition: form-data; name=\"" + field + "\"; filename=\"" + name +
          "\"\r\nContent-Type: application/octet-stream\r\n\r\n" + data + "\r\n";
  return mp + "--" + boundary + "--\r\n";
}

// A 2x1 PNG as a data URL, and one with a broken checksum.
const char* const kPng =
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAIAAAB7QOjdAAAADUlEQVR4nGP4zwAE/wEHAAH/4iOeWQAAAABJRU5ErkJggg==";
const char* const kBadPng =
    "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAFklEQVR4nGP4z8DAwMDAxMDAwMDAAAANHQEDasKb6QAAAABJRU5ErkJggg==";

TEST(ApiContract, EveryOperationMatchesTheContract) {
  DOLI_REQUIRE_DB();
  if (!test::contract_checker_available())
    GTEST_SKIP() << "python3 with jsonschema and yaml is needed for the check";
  const auto dir = std::filesystem::path(DOLI_CONTRACT_OUT);
  std::filesystem::create_directories(dir);
  const auto file = dir / "exchanges.jsonl";
  Server s(2, true);
  {
    Recording rec(file);
    const int p = s.port;
    auto expect = [&](const std::string& m, const std::string& path, const std::string& body, int status) {
      const auto r = request(p, m, path, body);
      EXPECT_EQ(r.status, status) << m << " " << path << ": " << r.body;
      return r;
    };

    // Health and system.
    expect("GET", "/api/health", "", 200);
    ASSERT_TRUE(eventually([&] { return J(request(p, "GET", "/api/health")).at("status").as_string() == "ok"; }, 10s));
    expect("GET", "/api/system", "", 200);
    expect("GET", "/api/queue", "", 200);
    expect("GET", "/", "", 200);

    // Settings.
    expect("GET", "/api/settings", "", 200);
    expect("PUT", "/api/settings", R"({"sampler": {"temperature": 0.7}})", 200);
    expect("PUT", "/api/settings", R"({"sampler": {"temperature": "hot"}})", 400);
    expect("PUT", "/api/settings", "not json", 400);

    // Prompts.
    expect("GET", "/api/prompts", "", 200);
    const auto pr = expect("POST", "/api/prompts", R"({"name": "persona", "body": "You are Doli.", "note": "contract"})", 201);
    const auto prompt_id = J(pr).at("id").as_int();
    expect("POST", "/api/prompts", R"({"name": ""})", 400);
    expect("POST", "/api/prompts/" + std::to_string(prompt_id) + "/activate", "", 200);
    expect("POST", "/api/prompts/999999/activate", "", 404);
    expect("GET", "/api/prompts?name=persona", "", 200);

    // Projects, tables, documents, search.
    expect("GET", "/api/projects", "", 200);
    const auto proj = J(expect("POST", "/api/projects", R"({"name": "Workshop", "description": "contract"})", 201));
    const auto pid = proj.at("id").as_int();
    const std::string pbase = "/api/projects/" + std::to_string(pid);
    expect("POST", "/api/projects", R"({"description": "no name"})", 400);
    expect("GET", pbase, "", 200);
    expect("PATCH", pbase, R"({"description": "renamed"})", 200);
    expect("PATCH", pbase, R"({})", 400);
    expect("GET", "/api/projects/999999", "", 404);

    expect("POST", pbase + "/tables", R"({"name": "parts", "csv": "part,price\nchain,27.5\ntyre,24.9\n"})", 201);
    const std::string b = "contractboundary";
    const auto mpt = request_as(p, "POST", pbase + "/tables",
                                multipart(b, {{"name", "hours"}}, {{"file", "hours.csv", "day,open\nmon,9\n"}}),
                                "multipart/form-data; boundary=" + b);
    EXPECT_EQ(mpt.status, 201) << mpt.body;
    expect("POST", pbase + "/tables", R"({"name": "x"})", 400);
    expect("GET", pbase + "/tables", "", 200);
    expect("GET", pbase + "/tables/parts", "", 200);
    expect("GET", pbase + "/tables/nope", "", 404);
    expect("DELETE", pbase + "/tables/hours", "", 204);

    const std::string doc =
        "---\ntitle: Opening hours\n---\n# Opening hours\n\n## Weekdays\n\nOpen 9 to 6.\n\n## Saturday\n\n"
        "Open 9 to 2.\n\n| day | open |\n|---|---|\n| sat | 9 |\n";
    json::Value d = json::Object{};
    d.set("path", "handbook/hours.md");
    d.set("content", doc);
    const auto up = expect("POST", pbase + "/documents", json::dump(d), 202);
    const auto did = J(up).at("documents").at(0).at("id").as_int();
    const auto mpd = request_as(
        p, "POST", pbase + "/documents",
        multipart(b, {{"paths", R"(["guides/truing.mdx"])"}},
                  {{"files", "truing.mdx", "import X from 'x';\n\n# Truing\n\nRunout under 0.5 mm.\n"}}),
        "multipart/form-data; boundary=" + b);
    EXPECT_EQ(mpd.status, 202) << mpd.body;
    expect("POST", pbase + "/documents", R"({"path": "x.txt", "content": "x"})", 400);
    expect("POST", "/api/projects/999999/documents", R"({"path": "x.md", "content": "x"})", 404);
    ASSERT_TRUE(eventually(
        [&] { return J(request(p, "GET", pbase + "/documents")).at("counts").at("ready").as_int() == 2; }, 15s))
        << s.log();
    expect("GET", pbase + "/documents", "", 200);
    expect("GET", "/api/documents/" + std::to_string(did), "", 200);
    expect("GET", "/api/documents/" + std::to_string(did) + "?content=true", "", 200);
    expect("GET", "/api/documents/999999", "", 404);
    expect("POST", pbase + "/search", R"({"query": "When is it open on Saturday?", "k": 4})", 200);
    expect("POST", pbase + "/search", R"({"query": "Saturday", "rerank": false})", 200);
    expect("POST", pbase + "/search", R"({"query": ""})", 400);
    expect("POST", "/api/documents/" + std::to_string(did) + "/reindex", R"({"full": true})", 202);
    expect("POST", "/api/documents/" + std::to_string(did) + "/reindex", R"({"fast": true})", 400);
    ASSERT_TRUE(eventually(
        [&] { return J(request(p, "GET", pbase + "/documents")).at("counts").at("ready").as_int() == 2; }, 15s));

    // Chats and generation.
    expect("GET", "/api/chats", "", 200);
    const auto adhoc = J(expect("POST", "/api/chats", R"({"title": "Ad hoc", "reasoning_effort": "low"})", 201));
    const std::string cbase = "/api/chats/" + std::to_string(adhoc.at("id").as_int());
    expect("POST", "/api/chats", R"({"context_mode": "16k"})", 400);
    expect("POST", "/api/chats", R"({"project_id": 999999})", 404);
    expect("GET", cbase, "", 200);
    expect("PATCH", cbase, R"({"title": "Renamed", "web_search_enabled": false})", 200);
    expect("GET", "/api/chats/999999", "", 404);
    expect("GET", "/api/chats?limit=x", "", 400);
    const auto turn = expect("POST", cbase + "/messages", R"({"content": "hello there", "max_tokens": 256})", 200);
    ASSERT_EQ(turn.events.back().event, "done") << turn.body;
    const auto run_id = turn.events.back().data.at("run_id").as_int();
    expect("POST", cbase + "/messages", R"({"content": ""})", 400);
    expect("POST", "/api/chats/999999/messages", R"({"content": "x"})", 404);

    // An image (JSON, base64) and its URL.
    json::Value im = json::Object{};
    im.set("content", "what is this?");
    im.set("images", json::Array{json::Value(std::string(kPng))});
    const auto ir = expect("POST", cbase + "/messages", json::dump(im), 200);
    EXPECT_EQ(ir.events.back().event, "done") << ir.body;
    im.set("images", json::Array{json::Value(std::string(kBadPng))});
    expect("POST", cbase + "/messages", json::dump(im), 400);
    const auto msgs = J(expect("GET", cbase + "/messages", "", 200)).at("messages");
    std::int64_t image_id = 0;
    for (const auto& m : msgs.as_array())
      for (const auto& i : m.at("images").as_array()) image_id = i.at("id").as_int();
    ASSERT_GT(image_id, 0);
    expect("GET", "/api/images/" + std::to_string(image_id), "", 200);
    expect("GET", "/api/images/999999", "", 404);
    expect("GET", cbase + "/messages?after_id=1&limit=2", "", 200);

    // A project chat: retrieval, a tool round, citations.
    const auto pchat =
        J(expect("POST", "/api/chats", R"({"project_id": )" + std::to_string(pid) + "}", 201)).at("id").as_int();
    const auto pr2 = expect("POST", "/api/chats/" + std::to_string(pchat) + "/messages",
                            R"({"content": "When is the shop open on Saturday? [cite] [call doc_outline {\"document\": \"handbook/hours.md\"}]"})",
                            200);
    EXPECT_EQ(pr2.events.back().event, "done") << pr2.body;
    EXPECT_NE(test::find_event(pr2, "citation"), nullptr) << pr2.body;
    // A long message: the older history is summarised first.
    json::Value big = json::Object{};
    big.set("content", std::string(70000, 'x'));
    const auto sum = expect("POST", "/api/chats/" + std::to_string(pchat) + "/messages", json::dump(big), 200);
    // (Under sanitizers the fake engine can be slow enough on this prompt for the
    // test's short ping timeout to restart it: then the turn ends with an error.)
    EXPECT_TRUE(sum.events.back().event == "done" || sum.events.back().event == "error") << sum.body.substr(0, 500);
    // The engine restarted mid-turn: the stream ends with an error event.
    {
      const auto ec = J(expect("POST", "/api/chats", "{}", 201)).at("id").as_int();
      Response broken;
      std::atomic<bool> generating{false};
      ASSERT_TRUE(eventually([&] { return J(request(p, "GET", "/api/health")).at("status").as_string() == "ok"; }, 30s));
      std::thread t([&] {
        broken = request(p, "POST", "/api/chats/" + std::to_string(ec) + "/messages", R"({"content": "long [long]"})",
                         [&](const SseEvent& e) {
                           if (e.event == "token") generating = true;
                           return true;
                         });
      });
      ASSERT_TRUE(eventually([&] { return generating.load(); }, 30s));
      expect("POST", "/api/system/engine/restart", R"({"now": true})", 200);
      t.join();
      ASSERT_FALSE(broken.events.empty());
      EXPECT_EQ(broken.events.back().event, "error") << broken.body.substr(0, 500);
      ASSERT_TRUE(eventually([&] { return J(request(p, "GET", "/api/health")).at("status").as_string() == "ok"; }, 30s));
    }
    // An error event: a tool call the model gets wrong still ends with done;
    // an engine that goes away mid-turn ends with error.
    const auto tool_err = expect("POST", "/api/chats/" + std::to_string(pchat) + "/messages",
                                 R"({"content": "bad call [call doc_read {\"document_id\": \"x\"}]"})", 200);
    EXPECT_EQ(tool_err.events.back().event, "done") << tool_err.body;

    // Busy chat, cancellation, queue.
    std::thread slow([&] {
      request(p, "POST", cbase + "/messages", R"({"content": "a long one [long]"})");
    });
    ASSERT_TRUE(eventually([&] { return !J(request(p, "GET", "/api/queue")).at("active").is_null(); }, 5s));
    expect("GET", "/api/queue", "", 200);
    expect("POST", cbase + "/messages", R"({"content": "again"})", 409);
    expect("DELETE", cbase, "", 409);
    expect("POST", "/api/generation/cancel", R"({"chat_id": )" + std::to_string(adhoc.at("id").as_int()) + "}", 200);
    slow.join();
    expect("POST", "/api/generation/cancel", R"({"job_id": 999999})", 200);
    expect("POST", "/api/generation/cancel", R"({"chat_id": "x"})", 400);

    // Runs, frames, replay, analytics.
    expect("GET", "/api/runs", "", 200);
    expect("GET", "/api/runs?kind=chat&limit=5", "", 200);
    ASSERT_TRUE(eventually(
        [&] { return J(request(p, "GET", "/api/runs/" + std::to_string(run_id))).at("aggregates").is_object(); }, 5s));
    expect("GET", "/api/runs/" + std::to_string(run_id), "", 200);
    expect("GET", "/api/runs/999999", "", 404);
    expect("GET", "/api/runs/" + std::to_string(run_id) + "/frames?start=0&count=4", "", 200);
    expect("GET", "/api/runs/999999/frames", "", 404);
    expect("POST", "/api/runs/" + std::to_string(run_id) + "/replay", "", 200);
    expect("POST", "/api/runs/999999/replay", "", 404);
    expect("GET", "/api/analytics/experts", "", 200);
    expect("GET", "/api/analytics/loop?chat_id=" + std::to_string(adhoc.at("id").as_int()), "", 200);
    expect("GET", "/api/analytics/throughput?kind=chat", "", 200);
    expect("GET", "/api/analytics/coactivation?layer=7&pass=2&top=20", "", 200);
    expect("GET", "/api/analytics/coactivation", "", 400);
    expect("GET", "/api/analytics/experts?from=not-a-date", "", 400);

    // Live feed: the first stats event and a few frames during a turn.
    std::atomic<bool> live_open{false};
    std::thread live([&] {
      request(p, "GET", "/api/live", {}, [&](const SseEvent& e) {
        live_open = true;
        static int frames = 0;
        if (e.event == "frame") ++frames;
        return frames < 2;
      });
    });
    ASSERT_TRUE(eventually([&] { return live_open.load(); }, 5s));
    request(p, "POST", cbase + "/messages", R"({"content": "make a few frames for the live feed"})");
    live.join();

    // Engine control.
    expect("POST", "/api/system/context-mode", R"({"mode": "64k"})", 200);
    expect("POST", "/api/system/context-mode", R"({"mode": "16k"})", 400);
    expect("POST", "/api/system/engine/restart", R"({"role": "aux", "now": true})", 200);
    expect("POST", "/api/system/engine/restart", R"({})", 200);
    expect("POST", "/api/system/engine/restart", R"({"role": "gpu"})", 400);

    // Evaluation (two cases of the built-in set, one configuration).
    expect("GET", "/api/evals", "", 200);
    const auto ev = expect("POST", "/api/evals/runs", R"({"cases": ["ref_sunday", "fmt_three_bullets"]})", 202);
    const auto eid = J(ev).at("id").as_int();
    expect("POST", "/api/evals/runs", R"({"cases": ["ref_sunday"]})", 409);
    expect("POST", "/api/evals/runs", R"({"cases": ["no_such_case"]})", 400);
    ASSERT_TRUE(eventually(
        [&] {
          return J(request(p, "GET", "/api/evals/runs/" + std::to_string(eid))).at("run").at("status").as_string() !=
                 "running";
        },
        120s));
    expect("GET", "/api/evals/runs/" + std::to_string(eid), "", 200);
    expect("GET", "/api/evals/runs/999999", "", 404);
    expect("POST", "/api/evals/runs/" + std::to_string(eid) + "/cancel", "", 409);
    const auto ev2 = expect("POST", "/api/evals/runs", R"({"categories": ["formatting"]})", 202);
    expect("POST", "/api/evals/runs/" + std::to_string(J(ev2).at("id").as_int()) + "/cancel", "", 202);
    ASSERT_TRUE(eventually([&] { return !J(request(p, "GET", "/api/evals")).at("status").at("running").as_bool(); },
                           60s));

    // Deletes last.
    expect("DELETE", cbase, "", 204);
    expect("DELETE", cbase, "", 404);
    expect("DELETE", "/api/documents/" + std::to_string(did), "", 204);
    expect("DELETE", "/api/documents/" + std::to_string(did), "", 404);
    expect("DELETE", pbase, "", 204);
    expect("DELETE", pbase, "", 404);
    std::printf("[ contract ] %d exchanges recorded in %s\n", rec.count(), file.c_str());
  }
  EXPECT_EQ(test::check_contract(file), 0);
}

}  // namespace
}  // namespace doli::server
