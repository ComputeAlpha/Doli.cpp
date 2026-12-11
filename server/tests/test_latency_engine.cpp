// Latency report of the Phase 2 gate (item 3), label gpu: the real server
// with the real engines over HTTP.
//   1. Retrieval breakdown: embed, dense search, full-text search, fetch,
//      rerank and total, over the evaluation retrieval questions, both as
//      the automatic retrieval of project chat turns and through the search
//      endpoint; corpus: the evaluation reference documents plus the
//      repository's own docs.
//   2. Queue wait: one turn alone, then four turns sent at once.
//   3. Time to first token through the API (client-measured, from sending
//      the request to the first reasoning or answer text) against the
//      engine directly (a generate on the engine's own socket, from submit
//      to the first token), at the same number of prefilled tokens.
// Prints [ metric ] lines and writes <build>/contract/latency.json.

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <fstream>
#include <future>
#include <numeric>
#include <thread>

#include "common/json.h"
#include "http_client.h"
#include "server_fixture.h"
#include "supervisor/engine_client.h"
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

// The last event of a stream, or "" when the request failed without one.
std::string last_event(const Response& r) { return r.events.empty() ? std::string() : r.events.back().event; }

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

struct Stat {
  std::vector<double> v;
  void add(double x) { v.push_back(x); }
  double pct(double q) const {
    if (v.empty()) return -1;
    auto s = v;
    std::sort(s.begin(), s.end());
    return s[static_cast<std::size_t>(q * static_cast<double>(s.size() - 1) + 0.5)];
  }
  double mean() const { return v.empty() ? -1 : std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size()); }
  json::Value to_json() const {
    json::Value o = json::Object{};
    o.set("n", static_cast<std::int64_t>(v.size()));
    o.set("mean", mean());
    o.set("p50", pct(0.5));
    o.set("p95", pct(0.95));
    o.set("max", pct(1.0));
    return o;
  }
};

std::string read_file(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

// Deterministic filler text: workshop notes, about 11 tokens a sentence.
std::string filler(std::size_t sentences) {
  static const char* const subj[] = {"The volunteer", "A customer", "The mechanic", "Our trainee", "The supplier"};
  static const char* const verb[] = {"checked", "replaced", "adjusted", "cleaned", "ordered"};
  static const char* const obj[] = {"the rear derailleur", "a worn chain", "the brake pads", "two inner tubes",
                                    "the headset bearings", "a spoke key"};
  std::string s;
  for (std::size_t i = 0; i < sentences; ++i) {
    s += subj[i % 5];
    s += ' ';
    s += verb[(i / 5) % 5];
    s += ' ';
    s += obj[(i / 25) % 6];
    s += " on bench " + std::to_string(i % 7 + 1) + " in week " + std::to_string(i % 52 + 1) + ". ";
  }
  return s;
}

struct ApiTurn {
  Response r;
  double ttft_client_ms = -1;  // request sent -> first reasoning/token event
  double total_client_ms = -1;
};

ApiTurn api_turn(int port, std::int64_t chat, const std::string& content, int max_tokens = 48,
                 const std::string& effort = "none") {
  json::Value b = json::Object{};
  b.set("content", content);
  b.set("max_tokens", max_tokens);
  b.set("reasoning_effort", effort);
  ApiTurn t;
  const auto t0 = Clock::now();
  t.r = request(port, "POST", "/api/chats/" + std::to_string(chat) + "/messages", json::dump(b), [&](const SseEvent& e) {
    if (t.ttft_client_ms < 0 && (e.event == "token" || e.event == "reasoning")) t.ttft_client_ms = ms_since(t0);
    return true;
  });
  t.total_client_ms = ms_since(t0);
  return t;
}

// A generate on the engine's socket: ms from submit to the first token.
double direct_ttft(const std::shared_ptr<EngineClient>& c, const std::vector<std::int64_t>& prompt) {
  json::Value ids = json::Array{};
  for (auto t : prompt) ids.push_back(t);
  json::Value g = json::Object{};
  g.set("type", "generate");
  g.set("prompt", ids);
  g.set("max_tokens", 2);
  g.set("reuse_prefix", false);
  json::Value smp = json::Object{};
  smp.set("temperature", 0.0);
  g.set("sampling", smp);
  auto done = std::make_shared<std::promise<void>>();
  auto first = std::make_shared<std::atomic<double>>(-1.0);
  const auto t0 = Clock::now();
  c->submit(g, [done, first, t0](const json::Value& m, bool final) {
    if (m.at("type").as_string() == "token" && first->load() < 0) first->store(ms_since(t0));
    if (final) done->set_value();
  });
  done->get_future().wait_for(300s);
  return first->load();
}

TEST(Latency, RetrievalQueueAndTtft) {
  DOLI_REQUIRE_DB();
  std::setvbuf(stdout, nullptr, _IOLBF, 0);  // keep the metrics if the test dies
  Server s{Server::Real{}};
  ASSERT_EQ(J(request(s.port, "GET", "/api/health")).at("status").as_string(), "ok") << s.log();
  const int p = s.port;
  json::Value report = json::Object{};

  // --- Corpus -----------------------------------------------------------------------
  const auto pid = J(request(p, "POST", "/api/projects", R"({"name": "Latency"})")).at("id").as_int();
  const std::string pbase = "/api/projects/" + std::to_string(pid);
  json::Value docs = json::Array{};
  auto add_tree = [&](const fs::path& root, const std::string& prefix) {
    for (auto it = fs::recursive_directory_iterator(root); it != fs::recursive_directory_iterator(); ++it) {
      const auto& e = *it;
      if (e.is_directory() && e.path().filename() == "node_modules") {
        it.disable_recursion_pending();
        continue;
      }
      const auto ext = e.path().extension();
      if (!e.is_regular_file() || (ext != ".md" && ext != ".mdx")) continue;
      json::Value d = json::Object{};
      d.set("path", prefix + fs::relative(e.path(), root).string());
      d.set("content", read_file(e.path()));
      docs.push_back(d);
    }
  };
  add_tree(fs::path(DOLI_SOURCE_DIR) / "eval/doli/reference", "");
  add_tree(fs::path(DOLI_SOURCE_DIR) / "docs", "repo-docs/");
  json::Value body = json::Object{};
  body.set("documents", docs);
  const auto t_ingest = Clock::now();
  ASSERT_EQ(request(p, "POST", pbase + "/documents", json::dump(body)).status, 202);
  ASSERT_TRUE(eventually(
      [&] {
        const auto c = J(request(p, "GET", pbase + "/documents")).at("counts");
        return c.at("ready").as_int() + c.at("error").as_int() == static_cast<std::int64_t>(docs.size());
      },
      1200s));
  const auto listing = J(request(p, "GET", pbase + "/documents"));
  std::int64_t chunks = 0;
  for (const auto& d : listing.at("documents").as_array()) chunks += d.at("chunk_count").as_int();
  std::printf("[ metric ] corpus: %zu documents, %lld chunks, indexed in %.1f s\n", docs.size(),
              static_cast<long long>(chunks), ms_since(t_ingest) / 1000);
  json::Value corpus = json::Object{};
  corpus.set("documents", static_cast<std::int64_t>(docs.size()));
  corpus.set("chunks", chunks);
  report.set("corpus", corpus);

  // --- 1. Retrieval breakdown ------------------------------------------------------------
  std::vector<std::string> questions;
  {
    const auto set = json::parse(read_file(fs::path(DOLI_SOURCE_DIR) / "eval/doli/cases.json"));
    for (const auto& c : set.at("cases").as_array())
      if (c.at("category").as_string() == "retrieval" && c.find("turns") == nullptr)
        questions.push_back(c.at("question").as_string());
  }
  std::map<std::string, Stat> search_t, turn_t;
  Stat turn_ttft, turn_retrieval_total;
  for (const auto& q : questions) {
    json::Value sb = json::Object{};
    sb.set("query", q);
    const auto sr = request(p, "POST", pbase + "/search", json::dump(sb));
    ASSERT_EQ(sr.status, 200) << sr.body;
    const auto sj = J(sr);
    for (const auto& [k, v] : sj.at("timings").as_object()) search_t[k].add(v.as_double());
  }
  for (const auto& q : questions) {
    const auto chat =
        J(request(p, "POST", "/api/chats", R"({"project_id": )" + std::to_string(pid) + "}")).at("id").as_int();
    const auto t = api_turn(p, chat, q, 32);
    ASSERT_EQ(last_event(t.r), "done") << t.r.body.substr(0, 1000);
    const SseEvent* st = nullptr;
    for (const auto& e : t.r.events)
      if (e.event == "status" && e.data.at("state").as_string() == "retrieved") st = &e;
    ASSERT_NE(st, nullptr);
    for (const auto& [k, v] : st->data.at("timings").as_object()) turn_t[k].add(v.as_double());
    turn_retrieval_total.add(st->data.at("ms").as_double());
    turn_ttft.add(t.ttft_client_ms);
  }
  json::Value ret = json::Object{};
  json::Value rs = json::Object{}, rt = json::Object{};
  for (const auto& [k, v] : search_t) {
    rs.set(k, v.to_json());
    std::printf("[ metric ] retrieval (search endpoint) %-10s mean %7.1f  p50 %7.1f  p95 %7.1f ms\n", k.c_str(), v.mean(),
                v.pct(0.5), v.pct(0.95));
  }
  for (const auto& [k, v] : turn_t) {
    rt.set(k, v.to_json());
    std::printf("[ metric ] retrieval (chat turn)       %-10s mean %7.1f  p50 %7.1f  p95 %7.1f ms\n", k.c_str(), v.mean(),
                v.pct(0.5), v.pct(0.95));
  }
  ret.set("questions", static_cast<std::int64_t>(questions.size()));
  ret.set("search_endpoint", rs);
  ret.set("chat_turn", rt);
  ret.set("chat_turn_ttft_client_ms", turn_ttft.to_json());
  report.set("retrieval", ret);
  std::printf("[ metric ] project turn TTFT (client, retrieval included): mean %.0f  p50 %.0f  p95 %.0f ms\n",
              turn_ttft.mean(), turn_ttft.pct(0.5), turn_ttft.pct(0.95));

  // --- 2. Queue wait ------------------------------------------------------------------------
  json::Value queue = json::Object{};
  {
    const auto chat = J(request(p, "POST", "/api/chats", "{}")).at("id").as_int();
    const auto t = api_turn(p, chat, "Say hello.", 16);
    ASSERT_EQ(last_event(t.r), "done");
    const auto run = J(request(p, "GET", "/api/runs/" + std::to_string(t.r.events.back().data.at("run_id").as_int())));
    const double alone = run.at("timings").at("server_queue_ms").as_double();
    std::printf("[ metric ] queue wait, one turn alone: %.2f ms\n", alone);
    queue.set("alone_ms", alone);

    constexpr int kN = 4;
    std::vector<std::int64_t> chats;
    for (int i = 0; i < kN; ++i) chats.push_back(J(request(p, "POST", "/api/chats", "{}")).at("id").as_int());
    std::vector<ApiTurn> turns(kN);
    std::vector<std::thread> th;
    for (int i = 0; i < kN; ++i)
      th.emplace_back([&, i] { turns[i] = api_turn(p, chats[i], "Count from 1 to 20, separated by commas.", 64); });
    for (auto& x : th) x.join();
    json::Value waits = json::Array{};
    std::vector<std::pair<double, double>> rows;  // queue wait, total
    for (int i = 0; i < kN; ++i) {
      ASSERT_EQ(last_event(turns[i].r), "done");
      const auto rid = turns[i].r.events.back().data.at("run_id").as_int();
      const auto rr = J(request(p, "GET", "/api/runs/" + std::to_string(rid)));
      rows.emplace_back(rr.at("timings").at("server_queue_ms").as_double(), turns[i].total_client_ms);
    }
    std::sort(rows.begin(), rows.end());
    for (const auto& [w, tot] : rows) {
      json::Value o = json::Object{};
      o.set("queue_ms", w);
      o.set("total_client_ms", tot);
      waits.push_back(o);
      std::printf("[ metric ] queue wait, %d at once: %8.1f ms (turn total %8.1f ms)\n", kN, w, tot);
    }
    queue.set("concurrent", waits);
  }
  report.set("queue", queue);

  // --- 3. TTFT through the API vs the engine directly -------------------------------------
  auto engine = EngineClient::connect((s.dir.path() / "doli-llm.sock").string(), "llm", 10s);
  const std::string text = filler(4000);
  std::vector<std::int64_t> ids;
  {
    json::Value tk = json::Object{};
    tk.set("type", "tokenize");
    tk.set("text", text);
    const auto tok = engine->call(tk, 60s);
    for (const auto& t : tok.at("tokens").as_array()) ids.push_back(t.as_int());
  }
  json::Value cmp = json::Array{};
  for (const std::size_t sentences : {std::size_t{0}, std::size_t{700}, std::size_t{2800}}) {
    // A fresh chat (no history), the message alone after the shared system prefix.
    const auto chat = J(request(p, "POST", "/api/chats", "{}")).at("id").as_int();
    const std::string msg = sentences == 0 ? std::string("What is a spoke key for? One sentence.")
                                           : filler(sentences) + "\nHow many sentences mention bench 3? Guess.";
    Stat api, eng, server_ttft;
    std::int64_t prompt_tokens = 0, reused = 0;
    for (int rep = 0; rep < 3; ++rep) {
      // Each repetition gets a new chat: only the system prefix can be reused.
      const auto c = rep == 0 ? chat : J(request(p, "POST", "/api/chats", "{}")).at("id").as_int();
      const auto t = api_turn(p, c, msg, 16);
      ASSERT_EQ(last_event(t.r), "done") << t.r.body.substr(0, 500);
      const SseEvent* stats = nullptr;
      for (const auto& e : t.r.events)
        if (e.event == "stats") stats = &e;
      ASSERT_NE(stats, nullptr);
      prompt_tokens = stats->data.at("prompt_tokens").as_int();
      reused = stats->data.at("reused_tokens").as_int();
      api.add(t.ttft_client_ms);
      server_ttft.add(stats->data.at("timings").at("ttft_ms").as_double());
      // The engine directly, prefilling as many tokens as this turn did.
      const auto n = static_cast<std::size_t>(std::max<std::int64_t>(prompt_tokens - reused, 1));
      ASSERT_LE(n, ids.size());
      eng.add(direct_ttft(engine, std::vector<std::int64_t>(ids.begin(), ids.begin() + static_cast<long>(n))));
    }
    json::Value row = json::Object{};
    row.set("prompt_tokens", prompt_tokens);
    row.set("reused_tokens", reused);
    row.set("prefilled_tokens", prompt_tokens - reused);
    row.set("api_client_ms", api.to_json());
    row.set("api_server_ms", server_ttft.to_json());
    row.set("engine_direct_ms", eng.to_json());
    row.set("overhead_ms", api.pct(0.5) - eng.pct(0.5));
    cmp.push_back(row);
    std::printf("[ metric ] TTFT prompt %6lld (reused %6lld): API client p50 %8.1f ms, server %8.1f ms, engine direct "
                "p50 %8.1f ms, overhead %6.1f ms\n",
                static_cast<long long>(prompt_tokens), static_cast<long long>(reused), api.pct(0.5),
                server_ttft.pct(0.5), eng.pct(0.5), api.pct(0.5) - eng.pct(0.5));
  }
  report.set("ttft", cmp);
  engine->close();

  const auto out = fs::path(DOLI_CONTRACT_OUT) / "latency.json";
  fs::create_directories(out.parent_path());
  std::ofstream(out) << json::dump(report);
  std::printf("[ metric ] written %s\n", out.c_str());
}

}  // namespace
}  // namespace doli::server
