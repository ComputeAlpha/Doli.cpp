#pragma once
// doli-server under test (label db): the real server binary with fake
// engines (tests/fake_engine.cpp) and a throw-away database.

#include <gtest/gtest.h>

#include <fstream>
#include <memory>
#include <sstream>

#include "http_client.h"
#include "test_support.h"

namespace doli::server::test {

using namespace std::chrono_literals;

// --- The server under test ------------------------------------------------------------

struct Server {
  test::TempDir dir;
  test::TempDatabase db;
  int port = test::free_port();
  std::unique_ptr<Child> child;

  explicit Server(int token_ms = 2, bool aux = false, std::string conninfo = {}) : conninfo_(std::move(conninfo)) {
    const auto cfg = dir.path() / "server.json";
    std::ofstream(cfg) << R"({"engines": {"ping_interval_ms": 200, "ping_timeout_ms": 100,
                              "restart": {"backoff_initial_ms": 50},
                              "llm": {"args": ["--token-ms", ")"
                       << token_ms << R"(", "--args-file", ")" << (dir.path() / "llm-args.txt").string()
                       << R"("]}}})";
    start(cfg, test::fake_engine_bin(), aux, 10s);
  }

  // Not started: set extra_args, then start_fake().
  struct Deferred {};
  explicit Server(Deferred) {}
  void start_fake(int token_ms = 2) {
    const auto cfg = dir.path() / "server.json";
    std::ofstream(cfg) << R"({"engines": {"ping_interval_ms": 200, "ping_timeout_ms": 100,
                              "restart": {"backoff_initial_ms": 50},
                              "llm": {"args": ["--token-ms", ")"
                       << token_ms << R"("]}}})";
    start(cfg, test::fake_engine_bin(), false, 10s);
  }

  // The real engines (label gpu): models from deploy/models.md, both roles.
  // `model` names the profile to serve (empty: the default, Inkling).
  struct Real {
    std::string model;
  };
  explicit Server(Real real) {
    const auto cfg = dir.path() / "server.json";
    std::ofstream(cfg) << "{" << (real.model.empty() ? "" : R"("model": ")" + real.model + R"(", )")
                       << R"("engines": {"llm": {"startup_timeout_ms": 300000}, "aux": {"startup_timeout_ms": 120000}}})";
    start(cfg, test::engine_bin(), true, 300s);
  }

  // A stand-in for the web app's build (web/dist), served as the app.
  std::filesystem::path web_root() const {
    const auto root = dir.path() / "web";
    if (!std::filesystem::exists(root)) {
      std::filesystem::create_directories(root / "assets");
      std::ofstream(root / "index.html") << "<!DOCTYPE html><title>Doli.cpp</title><div id=\"root\"></div>";
      std::ofstream(root / "assets" / "index-abc123.js") << "console.log('app')";
      std::ofstream(root / "favicon.svg") << "<svg xmlns=\"http://www.w3.org/2000/svg\"/>";
    }
    return root;
  }
  std::vector<std::string> extra_args;  // appended to the command line

  void start(const std::filesystem::path& cfg, const std::string& engine, bool aux, std::chrono::seconds wait) {
    std::vector<std::string> args{test::server_bin(), "--config", cfg.string(), "--port", std::to_string(port), "--db",
                                  conninfo_.empty() ? db.conninfo() : conninfo_, "--engine-bin", engine, "--socket-dir",
                                  dir.path().string(), "--log-dir", (dir.path() / "logs").string(), "--runs-dir",
                                  (dir.path() / "runs").string()};
    if (!aux) args.push_back("--no-aux");  // the fake aux engine: embed, rerank (documents)
    args.push_back("--web-root");
    args.push_back(web_root().string());
    args.insert(args.end(), extra_args.begin(), extra_args.end());
    child = std::make_unique<Child>(args, dir.path() / "server.log");
    const bool up = eventually(
        [&] {
          auto r = test::http_request(port, "GET", "/api/health");
          return r && r->status == 200 && json::parse(r->body).at("status").as_string() == "ok";
        },
        wait);
    EXPECT_TRUE(up) << log();
  }
  std::string conninfo_;  // another database than `db` (e.g. a cluster the test runs)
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
  // -1 while the engine is not running (pid null, e.g. during a restart).
  std::int64_t llm_pid() {
    const auto pid = get("/api/system").at("engines").at("llm").at("pid");
    return pid.is_int() ? pid.as_int() : -1;
  }
};

}  // namespace doli::server::test
