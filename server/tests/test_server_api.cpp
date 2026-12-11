// The HTTP API of doli-server end to end (label db): the real server binary
// with fake engines and a throw-away database. Every non-RAG endpoint of
// spec 7.3 is exercised here; streams are read as a client would (chunked
// transfer, SSE framing).

#include <gtest/gtest.h>
#include <sys/socket.h>

#include <cstring>
#include <fstream>
#include <atomic>
#include <map>
#include <sstream>
#include <thread>

#include "chat/images.h"
#include "common/json.h"
#include "db/pg.h"
#include "test_support.h"

namespace doli::server {
namespace {

using namespace std::chrono_literals;
using test::Child;
using test::eventually;

// --- A small HTTP/1.1 client with SSE support -------------------------------------

struct SseEvent {
  std::string event;
  json::Value data;
};

struct Response {
  int status = 0;
  std::map<std::string, std::string> headers;  // lower-case names
  std::string body;                            // de-chunked
  std::vector<SseEvent> events;
};

class Conn {
 public:
  explicit Conn(int port) {
    fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = htons(static_cast<std::uint16_t>(port));
    if (::connect(fd_, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0) {
      ::close(fd_);
      fd_ = -1;
    }
    timeval tv{20, 0};
    if (fd_ >= 0) ::setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
  }
  ~Conn() { close(); }
  void close() {
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
  }
  bool ok() const { return fd_ >= 0; }

  void send(const std::string& method, const std::string& path, const std::string& body,
            const std::string& ctype = "application/json") {
    std::string req = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n";
    if (!body.empty() || method == "POST" || method == "PUT" || method == "PATCH") {
      req += "Content-Type: " + ctype + "\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
    }
    req += "\r\n" + body;
    ::send(fd_, req.data(), req.size(), MSG_NOSIGNAL);
  }

  // Reads the response. For SSE, on_event is called per event and may stop
  // reading (return false); reading also stops after `done` or `error`.
  Response read(const std::function<bool(const SseEvent&)>& on_event = {}) {
    Response r;
    std::string raw;
    // Headers.
    while (raw.find("\r\n\r\n") == std::string::npos) {
      if (!fill(raw)) return r;
    }
    const auto sep = raw.find("\r\n\r\n");
    std::istringstream hs(raw.substr(0, sep));
    std::string line;
    std::getline(hs, line);
    if (line.size() >= 12) r.status = std::atoi(line.substr(9, 3).c_str());
    while (std::getline(hs, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      const auto c = line.find(':');
      if (c == std::string::npos) continue;
      std::string k = line.substr(0, c);
      for (auto& ch : k) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
      r.headers[k] = line.substr(line.find_first_not_of(' ', c + 1));
    }
    raw.erase(0, sep + 4);
    if (r.status == 204 || r.status == 304) return r;  // never a body
    if (const auto cl = r.headers.find("content-length"); cl != r.headers.end()) {
      const std::size_t want = std::stoul(cl->second);
      while (raw.size() < want && fill(raw)) {
      }
      r.body = raw.substr(0, want);
      return r;
    }
    const bool chunked = r.headers["transfer-encoding"] == "chunked";
    const bool sse = r.headers["content-type"].rfind("text/event-stream", 0) == 0;
    std::string text;  // decoded body not yet parsed as SSE
    bool ended = false;
    for (;;) {
      if (chunked) {
        // Decode whole chunks from raw; the zero-length chunk ends the body.
        for (;;) {
          const auto nl = raw.find("\r\n");
          if (nl == std::string::npos) break;
          const std::size_t len = std::stoul(raw.substr(0, nl), nullptr, 16);
          if (len == 0) {
            ended = true;
            break;
          }
          if (raw.size() < nl + 2 + len + 2) break;
          text += raw.substr(nl + 2, len);
          raw.erase(0, nl + 2 + len + 2);
        }
      } else {
        text += raw;
        raw.clear();
      }
      if (sse) {
        for (;;) {
          const auto end = text.find("\n\n");
          if (end == std::string::npos) break;
          const std::string block = text.substr(0, end);
          r.body += text.substr(0, end + 2);
          text.erase(0, end + 2);
          SseEvent ev;
          std::istringstream bs(block);
          std::string l;
          bool has = false;
          while (std::getline(bs, l)) {
            if (l.rfind("event: ", 0) == 0) ev.event = l.substr(7);
            if (l.rfind("data: ", 0) == 0) {
              ev.data = json::parse(l.substr(6));
              has = true;
            }
          }
          if (!has) continue;  // a comment
          r.events.push_back(ev);
          if ((on_event && !on_event(ev)) || ev.event == "done" || ev.event == "error") return r;
        }
      }
      if (ended || !fill(raw)) {
        r.body += text;
        return r;
      }
    }
  }

 private:
  bool fill(std::string& raw) {
    char buf[8192];
    const ssize_t n = ::recv(fd_, buf, sizeof buf, 0);
    if (n <= 0) return false;
    raw.append(buf, static_cast<std::size_t>(n));
    return true;
  }
  int fd_ = -1;
};

Response request(int port, const std::string& method, const std::string& path, const std::string& body = {},
                 const std::function<bool(const SseEvent&)>& on_event = {}) {
  Conn c(port);
  if (!c.ok()) return {};
  const auto t0 = std::chrono::steady_clock::now();
  c.send(method, path, body);
  auto r = c.read(on_event);
  const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  if (ms > 2000 && !on_event) std::printf("[slow: %s %s -> %d in %.0f ms]\n", method.c_str(), path.c_str(), r.status, ms);
  return r;
}

// A request with its own content type (multipart bodies).
Response request_as(int port, const std::string& method, const std::string& path, const std::string& body,
                    const std::string& ctype) {
  Conn c(port);
  if (!c.ok()) return {};
  c.send(method, path, body, ctype);
  return c.read();
}

json::Value J(const Response& r) { return json::parse(r.body); }

std::string last_text(const Response& r, const std::string& event) {
  std::string s;
  for (const auto& e : r.events)
    if (e.event == event) s += e.data.at("text").as_string();
  return s;
}

const SseEvent* find_event(const Response& r, const std::string& name) {
  for (const auto& e : r.events)
    if (e.event == name) return &e;
  return nullptr;
}

// --- The server under test ------------------------------------------------------------

struct Server {
  test::TempDir dir;
  test::TempDatabase db;
  int port = test::free_port();
  std::unique_ptr<Child> child;

  explicit Server(int token_ms = 2, bool aux = false) {
    const auto cfg = dir.path() / "server.json";
    std::ofstream(cfg) << R"({"engines": {"ping_interval_ms": 200, "ping_timeout_ms": 100,
                              "restart": {"backoff_initial_ms": 50},
                              "llm": {"args": ["--token-ms", ")"
                       << token_ms << R"(", "--args-file", ")" << (dir.path() / "llm-args.txt").string()
                       << R"("]}}})";
    std::vector<std::string> args{test::server_bin(), "--config", cfg.string(), "--port", std::to_string(port), "--db",
                                  db.conninfo(), "--engine-bin", test::fake_engine_bin(), "--socket-dir",
                                  dir.path().string(), "--log-dir", (dir.path() / "logs").string(), "--runs-dir",
                                  (dir.path() / "runs").string()};
    if (!aux) args.push_back("--no-aux");  // the fake aux engine: embed, rerank (documents)
    child = std::make_unique<Child>(args, dir.path() / "server.log");
    const bool up = eventually(
        [&] {
          auto r = test::http_request(port, "GET", "/api/health");
          return r && r->status == 200 && json::parse(r->body).at("status").as_string() == "ok";
        },
        10s);
    EXPECT_TRUE(up) << log();
  }
  std::string log() const {
    std::ifstream f(dir.path() / "server.log");
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
  }
  std::int64_t new_chat(const std::string& body = "{}") {
    const auto r = request(port, "POST", "/api/chats", body);
    EXPECT_EQ(r.status, 201) << r.body;
    return J(r).at("id").as_int();
  }
  Response say(std::int64_t chat, const std::string& text, const std::function<bool(const SseEvent&)>& on = {}) {
    json::Value b = json::Object{};
    b.set("content", text);
    return request(port, "POST", "/api/chats/" + std::to_string(chat) + "/messages", json::dump(b), on);
  }
  json::Value get(const std::string& path) {
    const auto r = request(port, "GET", path);
    EXPECT_EQ(r.status, 200) << path << ": " << r.body;
    return r.status == 200 ? J(r) : json::Value();
  }
  std::int64_t llm_pid() { return get("/api/system").at("engines").at("llm").at("pid").as_int(); }
};

class ServerApi : public ::testing::Test {
 protected:
  void SetUp() override { DOLI_REQUIRE_DB(); }
};

TEST_F(ServerApi, ChatsCrud) {
  Server s;
  const auto id = s.new_chat(R"({"title": "first", "context_mode": "32k", "reasoning_effort": "high"})");
  auto c = s.get("/api/chats/" + std::to_string(id));
  EXPECT_EQ(c.at("title").as_string(), "first");
  EXPECT_EQ(c.at("context_mode").as_string(), "32k");
  EXPECT_EQ(c.at("reasoning_effort").as_string(), "high");
  EXPECT_EQ(c.at("message_count").as_int(), 0);
  // Default mode comes from the settings.
  EXPECT_EQ(s.get("/api/chats/" + std::to_string(s.new_chat())).at("context_mode").as_string(), "64k");

  auto p = request(s.port, "PATCH", "/api/chats/" + std::to_string(id), R"({"title": "renamed", "reasoning_effort": null})");
  ASSERT_EQ(p.status, 200) << p.body;
  EXPECT_EQ(J(p).at("title").as_string(), "renamed");
  EXPECT_TRUE(J(p).at("reasoning_effort").is_null());

  const auto list = s.get("/api/chats");
  EXPECT_EQ(list.at("total").as_int(), 2);
  EXPECT_EQ(list.at("chats").size(), 2u);

  EXPECT_EQ(request(s.port, "POST", "/api/chats", R"({"context_mode": "16k"})").status, 400);
  EXPECT_EQ(request(s.port, "POST", "/api/chats", R"({"colour": "red"})").status, 400);
  EXPECT_EQ(request(s.port, "POST", "/api/chats", R"({"project_id": 999})").status, 404);
  EXPECT_EQ(request(s.port, "POST", "/api/chats", "not json").status, 400);
  EXPECT_EQ(request(s.port, "GET", "/api/chats/abc").status, 404);
  EXPECT_EQ(request(s.port, "GET", "/api/chats/9999").status, 404);
  EXPECT_EQ(request(s.port, "GET", "/api/chats?limit=x").status, 400);

  EXPECT_EQ(request(s.port, "DELETE", "/api/chats/" + std::to_string(id)).status, 204);
  EXPECT_EQ(request(s.port, "GET", "/api/chats/" + std::to_string(id)).status, 404);
  EXPECT_EQ(request(s.port, "DELETE", "/api/chats/" + std::to_string(id)).status, 404);
}

TEST_F(ServerApi, GenerationStreamsAndIsStoredWithRunAndTelemetry) {
  Server s;
  const auto chat = s.new_chat();
  const auto r = s.say(chat, "hello there");
  ASSERT_EQ(r.status, 200) << r.body;
  EXPECT_EQ(r.headers.at("content-type").rfind("text/event-stream", 0), 0u);
  EXPECT_FALSE(r.headers.at("x-job-id").empty());
  ASSERT_FALSE(r.events.empty()) << r.body;
  EXPECT_EQ(r.events.front().event, "queue");
  EXPECT_EQ(r.events.back().event, "done") << r.body;
  EXPECT_EQ(last_text(r, "token"), "Echo: hello there");
  EXPECT_FALSE(last_text(r, "reasoning").empty());
  ASSERT_NE(find_event(r, "stats"), nullptr);
  const auto done = r.events.back().data;
  const auto run_id = done.at("run_id").as_int();

  // The chat got its title from the first message; both messages are stored.
  EXPECT_EQ(s.get("/api/chats/" + std::to_string(chat)).at("title").as_string(), "hello there");
  const auto msgs = s.get("/api/chats/" + std::to_string(chat) + "/messages").at("messages");
  ASSERT_EQ(msgs.size(), 2u);
  EXPECT_EQ(msgs.at(0).at("role").as_string(), "user");
  EXPECT_EQ(msgs.at(1).at("content").as_string(), "Echo: hello there");
  EXPECT_EQ(msgs.at(1).at("run_id").as_int(), run_id);
  EXPECT_EQ(msgs.at(1).at("status").as_string(), "complete");
  const auto after = s.get("/api/chats/" + std::to_string(chat) + "/messages?after_id=" +
                           std::to_string(msgs.at(0).at("id").as_int()));
  EXPECT_EQ(after.at("messages").size(), 1u);

  // The run, its frames and its aggregates.
  const auto runs = s.get("/api/runs?chat_id=" + std::to_string(chat)).at("runs");
  ASSERT_EQ(runs.size(), 1u);
  EXPECT_EQ(runs.at(0).at("id").as_int(), run_id);
  ASSERT_TRUE(eventually([&] { return s.get("/api/runs/" + std::to_string(run_id)).at("aggregates").is_object(); }, 5s));
  const auto run = s.get("/api/runs/" + std::to_string(run_id));
  EXPECT_EQ(run.at("message_id").as_int(), done.at("message_id").as_int());
  const auto frames_total = run.at("frame_count").as_int();
  EXPECT_GT(frames_total, 10);
  const auto fr = request(s.port, "GET", "/api/runs/" + std::to_string(run_id) + "/frames?start=2&count=5");
  ASSERT_EQ(fr.status, 200);
  EXPECT_EQ(fr.headers.at("x-frame-size"), "2000");
  EXPECT_EQ(fr.headers.at("x-frame-start"), "2");
  EXPECT_EQ(fr.headers.at("x-frame-count"), "5");
  EXPECT_EQ(fr.headers.at("x-frame-total"), std::to_string(frames_total));
  ASSERT_EQ(fr.body.size(), 5u * 2000u);
  std::uint32_t magic = 0;
  std::memcpy(&magic, fr.body.data(), 4);
  EXPECT_EQ(magic, 0x464C4F44u);
  EXPECT_EQ(request(s.port, "GET", "/api/runs/999999/frames").status, 404);

  const auto experts = s.get("/api/analytics/experts?chat_id=" + std::to_string(chat));
  EXPECT_EQ(experts.at("runs").as_int(), 1);
  EXPECT_EQ(experts.at("classes").at("all").size(), 48u * 128u);
  EXPECT_GT(experts.at("tokens").at("answer").as_int(), 0);
  const auto loop = s.get("/api/analytics/loop?run_id=" + std::to_string(run_id));
  EXPECT_EQ(loop.at("loop_delta").at("pass12").size(), 12u);
  const auto tp = s.get("/api/analytics/throughput");
  EXPECT_EQ(tp.at("tokens").as_int(), frames_total);
  EXPECT_GT(tp.at("tokens_per_s").as_double(), 0);
  const auto co = s.get("/api/analytics/coactivation?layer=8&pass=2&top=10");
  EXPECT_EQ(co.at("visit").as_int(), 20);
  EXPECT_EQ(co.at("frames").as_int(), frames_total);
  EXPECT_EQ(co.at("pairs").size(), 10u);
  EXPECT_EQ(request(s.port, "GET", "/api/analytics/coactivation").status, 400);
  EXPECT_EQ(request(s.port, "GET", "/api/analytics/loop?from=not-a-date").status, 400);

  // Replay reproduces the run.
  const auto rp = request(s.port, "POST", "/api/runs/" + std::to_string(run_id) + "/replay");
  ASSERT_EQ(rp.status, 200) << rp.body;
  EXPECT_TRUE(J(rp).at("match").as_bool());
  EXPECT_EQ(s.get("/api/runs/" + std::to_string(run_id)).at("replays").size(), 1u);
  EXPECT_EQ(request(s.port, "POST", "/api/runs/999999/replay").status, 404);
}

TEST_F(ServerApi, BusyChatCancelAndQueue) {
  Server s(20);
  const auto a = s.new_chat(), b = s.new_chat();
  Response ra;
  std::atomic<bool> streaming{false};
  std::thread t([&] {
    ra = s.say(a, "long one [long]", [&](const SseEvent& e) {
      if (e.event == "token") streaming = true;
      return true;
    });
  });
  ASSERT_TRUE(eventually([&] { return streaming.load(); }, 5s));
  // One turn per chat at a time.
  const auto busy = s.say(a, "again");
  EXPECT_EQ(busy.status, 409);
  EXPECT_EQ(request(s.port, "DELETE", "/api/chats/" + std::to_string(a)).status, 409);
  // Another chat waits in the queue.
  Response rb;
  std::thread tb([&] { rb = s.say(b, "waiting"); });
  ASSERT_TRUE(eventually([&] { return s.get("/api/queue").at("waiting").size() == 1; }, 5s));
  const auto q = s.get("/api/queue");
  EXPECT_EQ(q.at("active").at("chat_id").as_int(), a);
  EXPECT_EQ(q.at("waiting").at(0).at("chat_id").as_int(), b);
  EXPECT_EQ(q.at("waiting").at(0).at("position").as_int(), 1);

  const auto c = request(s.port, "POST", "/api/generation/cancel", "{\"chat_id\": " + std::to_string(a) + "}");
  ASSERT_EQ(c.status, 200);
  EXPECT_TRUE(J(c).at("cancelled").as_bool());
  t.join();
  tb.join();
  EXPECT_EQ(ra.events.back().data.at("stop_reason").as_string(), "cancelled");
  EXPECT_EQ(rb.events.back().event, "done");
  EXPECT_EQ(last_text(rb, "token"), "Echo: waiting");
  const auto none = request(s.port, "POST", "/api/generation/cancel", "{}");
  EXPECT_FALSE(J(none).at("cancelled").as_bool());
}

TEST_F(ServerApi, ClientDisconnectCancels) {
  Server s(20);
  const auto chat = s.new_chat();
  const auto r = s.say(chat, "go [long]", [](const SseEvent& e) { return e.event != "token"; });  // stop reading
  ASSERT_EQ(r.events.back().event, "token");
  // The connection is closed now; the server notices on its next write.
  ASSERT_TRUE(eventually(
      [&] {
        const auto m = s.get("/api/chats/" + std::to_string(chat) + "/messages").at("messages");
        return m.size() == 2 && m.at(1).at("status").as_string() == "cancelled";
      },
      5s));
  EXPECT_TRUE(s.get("/api/queue").at("active").is_null());
}

TEST_F(ServerApi, SettingsValidateAndApply) {
  Server s;
  const auto g = s.get("/api/settings");
  EXPECT_DOUBLE_EQ(g.at("sampler").at("temperature").as_double(), 1.0);
  EXPECT_FALSE(g.at("web_search").at("api_key_set").as_bool());
  EXPECT_EQ(request(s.port, "PUT", "/api/settings", R"({"sampler": {"temperature": 99}})").status, 400);
  EXPECT_EQ(request(s.port, "PUT", "/api/settings", R"({"bogus": 1})").status, 400);
  auto p = request(s.port, "PUT", "/api/settings", R"({"sampler": {"temperature": 0.3}, "web_search": {"api_key": "k"}})");
  ASSERT_EQ(p.status, 200) << p.body;
  EXPECT_TRUE(J(p).at("web_search").at("api_key_set").as_bool());
  EXPECT_EQ(p.body.find("\"k\""), std::string::npos);

  // A telemetry flag change restarts the engine (queued) with the new flag.
  const auto pid = s.llm_pid();
  p = request(s.port, "PUT", "/api/settings", R"({"telemetry": {"tier_b_every": 4}})");
  ASSERT_EQ(p.status, 200);
  EXPECT_TRUE(J(p).at("applied").at(0).find("restart_job"));
  ASSERT_TRUE(eventually([&] { return s.llm_pid() != pid && s.get("/api/health").at("status").as_string() == "ok"; }, 10s));
  std::ifstream args(s.dir.path() / "llm-args.txt");
  std::string line, last;
  while (std::getline(args, line)) last = line;
  EXPECT_NE(last.find("--tier-b 4"), std::string::npos) << last;
  EXPECT_NE(last.find("--mode 64k"), std::string::npos) << last;
  EXPECT_NE(last.find("--shm doli-"), std::string::npos) << last;

  // Settings survive a server restart (they are in the database).
  EXPECT_DOUBLE_EQ(s.get("/api/settings").at("sampler").at("temperature").as_double(), 0.3);
}

TEST_F(ServerApi, ContextModeAndRestart) {
  Server s;
  auto m = request(s.port, "POST", "/api/system/context-mode", R"({"mode": "32k"})");
  ASSERT_EQ(m.status, 200) << m.body;
  EXPECT_EQ(J(m).at("mode").as_string(), "32k");
  const auto sys = s.get("/api/system");
  EXPECT_EQ(sys.at("llm").at("mode").as_string(), "32k");
  EXPECT_EQ(sys.at("context_mode").as_string(), "32k");
  EXPECT_TRUE(sys.at("llm").at("plan").is_object());
  EXPECT_TRUE(sys.at("devices").is_array());
  EXPECT_EQ(request(s.port, "POST", "/api/system/context-mode", R"({"mode": "1k"})").status, 400);

  const auto pid = s.llm_pid();
  auto r = request(s.port, "POST", "/api/system/engine/restart", R"({"role": "llm"})");
  ASSERT_EQ(r.status, 200) << r.body;
  EXPECT_NE(J(r).at("pid").as_int(), pid);
  // The restarted engine comes back in the mode last chosen.
  EXPECT_EQ(s.get("/api/system").at("llm").at("mode").as_string(), "32k");
  r = request(s.port, "POST", "/api/system/engine/restart", R"({"role": "llm", "now": true})");
  EXPECT_EQ(r.status, 200) << r.body;
  EXPECT_EQ(request(s.port, "POST", "/api/system/engine/restart", R"({"role": "gpu"})").status, 400);
}

TEST_F(ServerApi, PromptsVersionAndActivate) {
  Server s;
  auto a = request(s.port, "POST", "/api/prompts", R"({"name": "persona", "body": "You are Doli.", "activate": true})");
  ASSERT_EQ(a.status, 201) << a.body;
  auto b = request(s.port, "POST", "/api/prompts", R"({"name": "persona", "body": "You are Doli, v2.", "note": "shorter"})");
  ASSERT_EQ(b.status, 201);
  EXPECT_FALSE(J(b).at("active").as_bool());
  const auto bid = J(b).at("id").as_int();
  auto act = request(s.port, "POST", "/api/prompts/" + std::to_string(bid) + "/activate");
  ASSERT_EQ(act.status, 200) << act.body;
  const auto list = s.get("/api/prompts?name=persona").at("prompts");
  ASSERT_EQ(list.size(), 2u);
  int active = 0;
  for (const auto& p : list.as_array()) active += p.at("active").as_bool();
  EXPECT_EQ(active, 1);
  EXPECT_EQ(request(s.port, "POST", "/api/prompts/999/activate").status, 404);
  EXPECT_EQ(request(s.port, "POST", "/api/prompts", R"({"name": ""})").status, 400);

  // A run records the active persona version.
  const auto chat = s.new_chat();
  const auto r = s.say(chat, "hi");
  ASSERT_EQ(r.events.back().event, "done");
  const auto run = s.get("/api/runs/" + std::to_string(r.events.back().data.at("run_id").as_int()));
  EXPECT_EQ(run.at("prompt_version_id").as_int(), bid);
}

TEST_F(ServerApi, ImagesUploadAndServe) {
  Server s;
  const auto chat = s.new_chat();
  const std::string png = base64_decode(
      "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAIAAAB7QOjdAAAADUlEQVR4nGP4zwAE/wEHAAH/4iOeWQAAAABJRU5ErkJggg==");
  json::Value body = json::Object{};
  body.set("content", "what is this?");
  json::Value imgs = json::Array{};
  imgs.push_back("data:image/png;base64," + base64_encode(png));
  body.set("images", imgs);
  const auto r = request(s.port, "POST", "/api/chats/" + std::to_string(chat) + "/messages", json::dump(body));
  ASSERT_EQ(r.status, 200) << r.body;
  ASSERT_EQ(r.events.back().event, "done") << r.body;
  const auto stats = find_event(r, "stats");
  ASSERT_NE(stats, nullptr);
  EXPECT_EQ(stats->data.at("images").at("count").as_int(), 1);
  const auto msgs = s.get("/api/chats/" + std::to_string(chat) + "/messages").at("messages");
  const auto& img = msgs.at(0).at("images").at(0);
  EXPECT_EQ(img.at("mime").as_string(), "image/png");
  EXPECT_EQ(img.at("tokens").as_int(), 1);
  const auto file = request(s.port, "GET", img.at("url").as_string());
  ASSERT_EQ(file.status, 200);
  EXPECT_EQ(file.headers.at("content-type"), "image/png");
  EXPECT_EQ(file.body, png);

  // Bad images are refused before anything is stored.
  json::Value bad = json::Object{};
  bad.set("content", "x");
  json::Value bi = json::Array{};
  bi.push_back(base64_encode("GIF89a not really"));
  bad.set("images", bi);
  EXPECT_EQ(request(s.port, "POST", "/api/chats/" + std::to_string(chat) + "/messages", json::dump(bad)).status, 400);
  EXPECT_EQ(s.get("/api/chats/" + std::to_string(chat) + "/messages").at("messages").size(), 2u);
}

TEST_F(ServerApi, LiveFeedStreamsFramesDuringGeneration) {
  Server s(10);
  std::atomic<int> frames{0};
  std::atomic<bool> got_stats{false};
  std::thread live([&] {
    request(s.port, "GET", "/api/live", {}, [&](const SseEvent& e) {
      if (e.event == "stats") got_stats = true;
      if (e.event == "frame") {
        EXPECT_EQ(e.data.at("experts").size(), 48u);
        ++frames;
      }
      return frames < 3;
    });
  });
  ASSERT_TRUE(eventually([&] { return got_stats.load(); }, 5s));
  const auto chat = s.new_chat();
  s.say(chat, "make some frames, please, enough of them");
  live.join();
  EXPECT_GE(frames.load(), 3);
}

TEST_F(ServerApi, EngineKilledMidTurnThenRecovers) {
  Server s(20);
  const auto chat = s.new_chat();
  const auto pid = s.llm_pid();
  const auto r = s.say(chat, "go [long]", [&](const SseEvent& e) {
    if (e.event == "token") ::kill(static_cast<pid_t>(pid), SIGKILL);
    return true;
  });
  ASSERT_EQ(r.events.back().event, "error") << r.body;
  EXPECT_EQ(r.events.back().data.at("code").as_string(), "engine_disconnected");
  // Without a server restart: the supervisor brings the engine back and the
  // chat continues from the database.
  const auto r2 = s.say(chat, "still there?");
  ASSERT_EQ(r2.events.back().event, "done") << r2.body;
  EXPECT_EQ(last_text(r2, "token"), "Echo: still there?");
  EXPECT_NE(s.llm_pid(), pid);
  const auto msgs = s.get("/api/chats/" + std::to_string(chat) + "/messages").at("messages");
  ASSERT_EQ(msgs.size(), 4u);
  EXPECT_EQ(msgs.at(1).at("status").as_string(), "error");
}

// --- M2.2: projects, tables, the agent loop over SSE -------------------------------------

// A stand-in for Ollama's web search API: answers every POST until destroyed.
class StubSearch {
 public:
  StubSearch() {
    fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    ::bind(fd_, reinterpret_cast<sockaddr*>(&a), sizeof a);
    socklen_t len = sizeof a;
    ::getsockname(fd_, reinterpret_cast<sockaddr*>(&a), &len);
    port_ = ntohs(a.sin_port);
    ::listen(fd_, 8);
    th_ = std::thread([this] {
      for (;;) {
        const int c = ::accept(fd_, nullptr, nullptr);
        if (c < 0) return;
        std::string req;
        char buf[4096];
        while (req.find("\r\n\r\n") == std::string::npos) {
          const auto n = ::recv(c, buf, sizeof buf, 0);
          if (n <= 0) break;
          req.append(buf, static_cast<std::size_t>(n));
        }
        ++requests;
        if (req.find("Authorization: Bearer stub-key") != std::string::npos) ++authorized;
        const std::string body =
            R"({"results": [{"title": "Doli docs", "url": "https://docs.test", "content": "Doli runs locally."}]})";
        const std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                                 std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
        ::send(c, resp.data(), resp.size(), MSG_NOSIGNAL);
        ::close(c);
      }
    });
  }
  ~StubSearch() {
    ::shutdown(fd_, SHUT_RDWR);
    ::close(fd_);
    th_.join();
  }
  std::string url() const { return "http://127.0.0.1:" + std::to_string(port_); }
  std::atomic<int> requests{0}, authorized{0};

 private:
  int fd_ = -1, port_ = 0;
  std::thread th_;
};

TEST_F(ServerApi, ProjectsCrudAndTables) {
  Server s;
  auto c = request(s.port, "POST", "/api/projects", R"({"name": "Accounts", "description": "Q1 numbers"})");
  ASSERT_EQ(c.status, 201) << c.body;
  const auto pid = J(c).at("id").as_int();
  const std::string base = "/api/projects/" + std::to_string(pid);
  EXPECT_EQ(J(c).at("table_count").as_int(), 0);
  EXPECT_EQ(request(s.port, "POST", "/api/projects", R"({"description": "no name"})").status, 400);
  auto p = request(s.port, "PATCH", base, R"({"name": "Accounts 2024"})");
  ASSERT_EQ(p.status, 200) << p.body;
  EXPECT_EQ(J(p).at("name").as_string(), "Accounts 2024");
  EXPECT_EQ(s.get("/api/projects").at("projects").size(), 1u);

  const bool sandbox = s.get(base + "/tables").at("sandbox").as_bool();
  const auto up = request(s.port, "POST", base + "/tables",
                          R"({"file_name": "sales.csv", "csv": "region,amount\nNorth,10\nSouth,4\n"})");
  if (sandbox) {
    ASSERT_EQ(up.status, 201) << up.body;
    EXPECT_EQ(J(up).at("tables").at(0).at("name").as_string(), "sales");
    const auto t = s.get(base + "/tables/sales");
    EXPECT_EQ(t.at("row_count").as_int(), 2);
    EXPECT_EQ(t.at("preview").size(), 2u);
    EXPECT_EQ(request(s.port, "POST", base + "/tables", R"({"file_name": "sales.csv", "csv": "a\n1\n"})").status, 409);
    EXPECT_EQ(request(s.port, "DELETE", base + "/tables/sales").status, 204);
    EXPECT_EQ(request(s.port, "GET", base + "/tables/sales").status, 404);
  } else {
    EXPECT_EQ(up.status, 503) << up.body;
  }
  EXPECT_EQ(request(s.port, "POST", base + "/tables", R"({"csv": "a\n1\n"})").status, 400);

  // A project chat; deleting the project deletes it.
  const auto chat = s.new_chat("{\"project_id\": " + std::to_string(pid) + "}");
  EXPECT_EQ(s.get(base).at("chat_count").as_int(), 1);
  EXPECT_EQ(request(s.port, "DELETE", base).status, 204);
  EXPECT_EQ(request(s.port, "GET", "/api/chats/" + std::to_string(chat)).status, 404);
  EXPECT_EQ(request(s.port, "DELETE", base).status, 404);
}

TEST_F(ServerApi, ToolRoundOverSse) {
  Server s;
  StubSearch stub;
  ASSERT_EQ(request(s.port, "PUT", "/api/settings",
                    R"({"web_search": {"api_key": "stub-key", "base_url": ")" + stub.url() + R"("}})")
                .status,
            200);
  const auto chat = s.new_chat(R"({"web_search_enabled": true})");
  const auto r = s.say(chat, R"(look it up [call web_search {"query":"doli"}])");
  ASSERT_EQ(r.events.back().event, "done") << r.body;
  const auto done = r.events.back().data;
  EXPECT_EQ(done.at("rounds").as_int(), 2);
  ASSERT_NE(find_event(r, "tool_call"), nullptr);
  const auto* res = find_event(r, "tool_result");
  ASSERT_NE(res, nullptr);
  EXPECT_TRUE(res->data.at("ok").as_bool());
  EXPECT_EQ(res->data.at("data").at("results").at(0).at("url").as_string(), "https://docs.test");
  EXPECT_EQ(stub.authorized.load(), 1);
  EXPECT_NE(last_text(r, "token").find("Doli docs"), std::string::npos);
  const auto msgs = s.get("/api/chats/" + std::to_string(chat) + "/messages").at("messages");
  ASSERT_EQ(msgs.size(), 4u);
  EXPECT_EQ(msgs.at(2).at("role").as_string(), "tool");
  EXPECT_EQ(msgs.at(2).at("tool_name").as_string(), "web_search");
  EXPECT_TRUE(msgs.at(2).at("tool_result").at("ok").as_bool());
  EXPECT_EQ(msgs.at(3).at("round").as_int(), 2);
  EXPECT_EQ(s.get("/api/runs?chat_id=" + std::to_string(chat)).at("runs").size(), 2u);

  // Think harder for one message.
  json::Value b = json::Object{};
  b.set("content", "again, carefully");
  b.set("think_harder", true);
  const auto r2 = request(s.port, "POST", "/api/chats/" + std::to_string(chat) + "/messages", json::dump(b));
  ASSERT_EQ(r2.events.back().event, "done") << r2.body;
  EXPECT_EQ(find_event(r2, "stats")->data.at("effort").at("value").as_string(), "high");
  EXPECT_EQ(request(s.port, "POST", "/api/prompts", R"({"name": "tools", "body": "not json"})").status, 400);
  EXPECT_EQ(request(s.port, "POST", "/api/prompts", R"({"name": "tools", "body": "{\"web_search\": \"Search.\"}"})").status,
            201);
}

TEST_F(ServerApi, DocumentsIndexSearchAndProjectChat) {
  Server s(2, true);
  const auto pid = J(request(s.port, "POST", "/api/projects", R"({"name": "Garden"})")).at("id").as_int();
  const std::string base = "/api/projects/" + std::to_string(pid);
  const std::string garden =
      "# Garden\n\n## Tomatoes\n\nTomatoes need full sun.\n\n## Roses\n\nRoses are pruned in late winter.\n\n"
      "## Harvest log\n\n| crop | kg |\n|---|---|\n| tomato | 12 |\n";
  json::Value docs = json::Array{};
  json::Value d1 = json::Object{};
  d1.set("path", "notes/garden.md");
  d1.set("content", garden);
  docs.push_back(d1);
  json::Value body = json::Object{};
  body.set("documents", docs);
  auto up = request(s.port, "POST", base + "/documents", json::dump(body));
  ASSERT_EQ(up.status, 202) << up.body;
  const auto gid = J(up).at("documents").at(0).at("id").as_int();
  EXPECT_EQ(J(up).at("documents").at(0).at("change").as_string(), "created");
  up = request(s.port, "POST", base + "/documents", json::dump(body));
  EXPECT_EQ(J(up).at("documents").at(0).at("change").as_string(), "unchanged");
  EXPECT_EQ(request(s.port, "POST", base + "/documents", R"({"path": "../x.md", "content": "x"})").status, 400);
  EXPECT_EQ(request(s.port, "POST", base + "/documents", R"({"path": "x.txt", "content": "x"})").status, 400);
  EXPECT_EQ(request(s.port, "POST", "/api/projects/999/documents", R"({"path": "x.md", "content": "x"})").status, 404);

  // Multipart, with the folder path in "paths".
  const std::string b = "doliboundary";
  std::string mp = "--" + b + "\r\nContent-Disposition: form-data; name=\"paths\"\r\n\r\n[\"recipes/kitchen.mdx\"]\r\n";
  mp += "--" + b + "\r\nContent-Disposition: form-data; name=\"files\"; filename=\"kitchen.mdx\"\r\n"
        "Content-Type: text/markdown\r\n\r\nimport X from 'x';\n\n# Kitchen\n\n## Bread\n\nBread dough rises overnight.\n\r\n";
  mp += "--" + b + "--\r\n";
  up = request_as(s.port, "POST", base + "/documents", mp, "multipart/form-data; boundary=" + b);
  ASSERT_EQ(up.status, 202) << up.body;
  EXPECT_EQ(J(up).at("documents").at(0).at("path").as_string(), "recipes/kitchen.mdx");

  ASSERT_TRUE(eventually([&] { return s.get(base + "/documents").at("counts").at("ready").as_int() == 2; }, 10s))
      << json::dump(s.get(base + "/documents")) << s.log();
  const auto doc = s.get("/api/documents/" + std::to_string(gid));
  EXPECT_EQ(doc.at("status").as_string(), "ready");
  EXPECT_EQ(doc.at("chunks").size(), 3u);
  EXPECT_EQ(doc.at("outline").size(), 4u);
  EXPECT_EQ(doc.at("chunks").at(1).at("heading_path").at(1).as_string(), "Roses");
  EXPECT_FALSE(doc.find("content"));
  EXPECT_EQ(s.get("/api/documents/" + std::to_string(gid) + "?content=true").at("content").as_string(), garden);
  EXPECT_EQ(request(s.port, "GET", "/api/documents/999").status, 404);

  // Search debug view.
  auto sr = request(s.port, "POST", base + "/search", R"({"query": "When are roses pruned?"})");
  ASSERT_EQ(sr.status, 200) << sr.body;
  const auto res = J(sr);
  EXPECT_TRUE(res.at("reranked").as_bool());
  EXPECT_EQ(res.at("passages").at(0).at("path").as_string(), "notes/garden.md");
  EXPECT_NE(res.at("passages").at(0).at("text").as_string().find("late winter"), std::string::npos);
  EXPECT_GE(res.at("candidates").size(), res.at("passages").size());
  EXPECT_NE(res.at("context").as_string().find("[" + std::to_string(gid) + ":1]"), std::string::npos);
  EXPECT_EQ(request(s.port, "POST", base + "/search", R"({"query": ""})").status, 400);
  EXPECT_EQ(request(s.port, "POST", base + "/search", R"({"query": "x", "k": 0})").status, 400);

  // A project chat retrieves first and cites.
  const auto chat = s.new_chat(R"({"project_id": )" + std::to_string(pid) + "}");
  const auto r = s.say(chat, "When should roses be pruned? [cite]");
  ASSERT_EQ(r.events.back().event, "done") << r.body;
  const auto* call = find_event(r, "tool_call");
  ASSERT_NE(call, nullptr);
  EXPECT_EQ(call->data.at("round").as_int(), 0);
  EXPECT_NE(find_event(r, "citation"), nullptr);
  EXPECT_EQ(r.events.back().data.at("citations").size(), 1u) << json::dump(r.events.back().data);
  const auto msgs = s.get("/api/chats/" + std::to_string(chat) + "/messages").at("messages");
  ASSERT_EQ(msgs.size(), 4u);
  EXPECT_EQ(msgs.at(2).at("tool_name").as_string(), "rag_search");
  EXPECT_EQ(msgs.at(3).at("citations").size(), 1u) << json::dump(msgs.at(3));

  // Re-index, delete.
  auto ri = request(s.port, "POST", "/api/documents/" + std::to_string(gid) + "/reindex", R"({"full": true})");
  ASSERT_EQ(ri.status, 202) << ri.body;
  ASSERT_TRUE(eventually([&] { return s.get("/api/documents/" + std::to_string(gid)).at("status").as_string() == "ready"; },
                         10s));
  EXPECT_EQ(request(s.port, "DELETE", "/api/documents/" + std::to_string(gid)).status, 204);
  EXPECT_EQ(request(s.port, "GET", "/api/documents/" + std::to_string(gid)).status, 404);
  EXPECT_EQ(s.get(base).at("document_count").as_int(), 1);
  EXPECT_EQ(request(s.port, "DELETE", base).status, 204);
  db::PgConnection c(s.db.conninfo());
  EXPECT_EQ(c.exec("SELECT count(*) FROM pg_indexes WHERE indexname = $1",
                   {std::optional<std::string>("chunks_embedding_p" + std::to_string(pid))})
                .at(0, 0),
            "0");
}

TEST_F(ServerApi, ChatPageAndEvaluationRuns) {
  Server s(2, true);
  // The minimal chat page.
  const auto page = request(s.port, "GET", "/");
  EXPECT_EQ(page.status, 200);
  EXPECT_EQ(page.headers.at("content-type").rfind("text/html", 0), 0u);
  EXPECT_NE(page.body.find("<title>Doli</title>"), std::string::npos);
  EXPECT_NE(page.headers.at("content-security-policy").find("default-src 'self'"), std::string::npos);

  // The compiled-in set.
  const auto ev = J(request(s.port, "GET", "/api/evals"));
  EXPECT_EQ(ev.at("set").at("version").as_string().size(), 16u);
  EXPECT_GE(ev.at("set").at("cases").size(), 30u);
  EXPECT_FALSE(ev.at("status").at("running").as_bool());
  EXPECT_EQ(ev.at("runs").size(), 0u);

  EXPECT_EQ(request(s.port, "POST", "/api/evals/runs", R"({"cases": ["nope"]})").status, 400);
  EXPECT_EQ(request(s.port, "POST", "/api/evals/runs/1/cancel").status, 409);
  EXPECT_EQ(request(s.port, "GET", "/api/evals/runs/99").status, 404);
  const auto started = request(s.port, "POST", "/api/evals/runs", R"({"cases": ["ref_sunday", "tool_none_arithmetic"]})");
  ASSERT_EQ(started.status, 202) << started.body;
  const auto id = std::to_string(J(started).at("id").as_int());
  json::Value run;
  ASSERT_TRUE(test::eventually(
      [&] {
        run = J(request(s.port, "GET", "/api/evals/runs/" + id));
        return run.at("run").at("status").as_string() != "running";
      },
      60s));
  EXPECT_EQ(run.at("run").at("status").as_string(), "done") << json::dump(run);
  ASSERT_EQ(run.at("results").size(), 2u);
  const auto& r0 = run.at("results").as_array()[0];
  EXPECT_EQ(r0.at("case").as_string(), "tool_none_arithmetic");  // in set order
  EXPECT_TRUE(r0.at("details").at("checks").is_array());
  // The fake engine echoes: "closed" is not in the question, 391 is not either.
  EXPECT_FALSE(r0.at("passed").as_bool());
  EXPECT_EQ(run.at("run").at("summary").at("configs").as_array()[0].at("total").as_int(), 2);
  // Evaluation chats and the reference project are not listed.
  EXPECT_EQ(J(request(s.port, "GET", "/api/chats")).at("total").as_int(), 0);
  EXPECT_EQ(J(request(s.port, "GET", "/api/projects")).at("projects").size(), 0u);
  EXPECT_EQ(J(request(s.port, "GET", "/api/evals")).at("runs").size(), 1u);
}

}  // namespace
}  // namespace doli::server
