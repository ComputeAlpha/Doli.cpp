// doli-fake-engine: a stand-in for doli-engine in server tests. It speaks
// the same protocol (docs/contracts/ipc.md) through the same transport
// (engine/ipc) with canned behaviour, so the IPC client and the supervisor
// can be tested without models.
//
//   doli-fake-engine --role llm|aux --socket PATH
//       [--load-ms N]           sleep before listening counts as ready (default 0)
//       [--protocol N]          protocol in hello (default 1)
//       [--exit-after-ms N --exit-code C]   exit with C, N ms after ready
//       [--fail-times N --state-file F --fail-code C]
//                               exit with C at start-up for the first N runs
//                               (the count is kept in F)
//       [--hang-after-ms N]     stop answering anything N ms after ready
//       [--token-ms N]          delay between generated tokens (default 5)
//
// Ops: hello, ping, status, cancel, shutdown, sleep {ms} (control op that
// replies after ms), generate {max_tokens} (job: started, token..., done),
// embed {texts} (job). Jobs run one at a time, FIFO, as in the real engine.

#include <atomic>
#include <condition_variable>
#include <csignal>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <unistd.h>

#include "common/json.h"
#include "ipc/ipc.h"

namespace json = doli::json;
namespace ipc = doli::ipc;
using namespace std::chrono_literals;

namespace {

struct Opts {
  std::string role = "llm", socket;
  int load_ms = 0, protocol = 1, exit_after_ms = -1, exit_code = 0;
  int fail_times = 0, fail_code = 3, hang_after_ms = -1, token_ms = 5;
  std::string state_file;
};

std::atomic<bool> g_stop{false};
std::atomic<bool> g_hung{false};
ipc::Server* g_server = nullptr;

struct Job {
  std::shared_ptr<ipc::Connection> conn;
  json::Value msg;
  std::atomic<bool> cancel{false};
};

std::mutex g_mu;
std::condition_variable g_cv;
std::deque<std::shared_ptr<Job>> g_queue;
std::shared_ptr<Job> g_active;

void run_job(const std::shared_ptr<Job>& j, const Opts& o) {
  const auto& id = j->msg.at("id");
  const std::string type = j->msg.at("type").as_string();
  if (type == "embed") {
    auto r = ipc::make("result", id);
    json::Array embs;
    for (std::size_t i = 0; i < j->msg.at("texts").size(); ++i) embs.emplace_back(json::Array{1.0, 0.0});
    r.set("embeddings", std::move(embs));
    j->conn->send(r);
    return;
  }
  // generate
  const auto* mt = j->msg.find("max_tokens");
  const std::int64_t max = mt != nullptr ? mt->as_int() : 16;
  auto started = ipc::make("started", id);
  started.set("prompt_tokens", 3);
  started.set("queue_ms", 0);
  j->conn->send(started);
  std::int64_t n = 0;
  std::string reason = "length";
  for (; n < max; ++n) {
    if (j->cancel.load() || j->conn->closed()) {
      reason = "cancelled";
      break;
    }
    auto t = ipc::make("token", id);
    t.set("token", 1000 + n);
    t.set("text", "t" + std::to_string(n) + " ");
    j->conn->send(t);
    std::this_thread::sleep_for(std::chrono::milliseconds(o.token_ms));
  }
  auto d = ipc::make("done", id);
  d.set("stop_reason", reason);
  d.set("generated", n);
  j->conn->send(d);
}

void worker(const Opts& o) {
  for (;;) {
    std::shared_ptr<Job> j;
    {
      std::unique_lock lk(g_mu);
      g_cv.wait(lk, [] { return g_stop.load() || !g_queue.empty(); });
      if (g_stop.load()) return;
      j = g_queue.front();
      g_queue.pop_front();
      g_active = j;
    }
    run_job(j, o);
    std::lock_guard lk(g_mu);
    g_active.reset();
  }
}

void on_message(const Opts& o, const std::shared_ptr<ipc::Connection>& c, const json::Value& m) {
  if (g_hung.load()) return;
  const json::Value id = m.find("id") != nullptr ? m.at("id") : json::Value(nullptr);
  const std::string type = m.at("type").as_string();
  if (type == "hello") {
    auto r = ipc::make("hello", id);
    r.set("protocol", o.protocol);
    r.set("role", o.role);
    r.set("engine_build", "fake");
    r.set("models", json::Array{});
    c->send(r);
  } else if (type == "ping") {
    auto r = ipc::make("pong", id);
    std::lock_guard lk(g_mu);
    r.set("state", g_active ? "busy" : "idle");
    r.set("queued", static_cast<std::int64_t>(g_queue.size()));
    r.set("active", g_active ? g_active->msg.at("id") : json::Value(nullptr));
    r.set("uptime_s", 0.0);
    c->send(r);
  } else if (type == "status") {
    auto r = ipc::make("result", id);
    r.set("role", o.role);
    c->send(r);
  } else if (type == "sleep") {
    std::this_thread::sleep_for(std::chrono::milliseconds(m.at("ms").as_int()));
    c->send(ipc::make("result", id));
  } else if (type == "cancel") {
    const auto& target = m.at("target");
    json::Value which = nullptr;
    std::lock_guard lk(g_mu);
    if (g_active && g_active->conn == c && json::dump(g_active->msg.at("id")) == json::dump(target)) {
      g_active->cancel = true;
      which = "active";
    } else {
      for (auto it = g_queue.begin(); it != g_queue.end(); ++it) {
        if ((*it)->conn == c && json::dump((*it)->msg.at("id")) == json::dump(target)) {
          auto d = ipc::make("done", target);
          d.set("stop_reason", "cancelled");
          (*it)->conn->send(d);
          g_queue.erase(it);
          which = "queued";
          break;
        }
      }
    }
    auto r = ipc::make("result", id);
    r.set("cancelled", which);
    c->send(r);
  } else if (type == "shutdown") {
    c->send(ipc::make("result", id));
    g_stop = true;
    g_cv.notify_all();
    if (g_server != nullptr) g_server->stop();
  } else if (type == "generate" || (type == "embed" && o.role == "aux")) {
    auto j = std::make_shared<Job>();
    j->conn = c;
    j->msg = m;
    std::lock_guard lk(g_mu);
    g_queue.push_back(j);
    g_cv.notify_one();
  } else {
    c->send(ipc::error(id, "unknown_op", "unknown op " + type));
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::signal(SIGPIPE, SIG_IGN);
  Opts o;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&] {
      if (i + 1 >= argc) std::exit(2);
      return std::string(argv[++i]);
    };
    if (a == "--role") o.role = next();
    else if (a == "--socket") o.socket = next();
    else if (a == "--load-ms") o.load_ms = std::stoi(next());
    else if (a == "--protocol") o.protocol = std::stoi(next());
    else if (a == "--exit-after-ms") o.exit_after_ms = std::stoi(next());
    else if (a == "--exit-code") o.exit_code = std::stoi(next());
    else if (a == "--fail-times") o.fail_times = std::stoi(next());
    else if (a == "--fail-code") o.fail_code = std::stoi(next());
    else if (a == "--state-file") o.state_file = next();
    else if (a == "--hang-after-ms") o.hang_after_ms = std::stoi(next());
    else if (a == "--token-ms") o.token_ms = std::stoi(next());
    else if (a == "--runs") next();  // accepted like the real LLM role
    else {
      std::cerr << "doli-fake-engine: unknown argument " << a << "\n";
      return 2;
    }
  }
  if (o.socket.empty()) return 2;

  if (o.fail_times > 0 && !o.state_file.empty()) {
    int runs = 0;
    {
      std::ifstream f(o.state_file);
      f >> runs;
    }
    std::ofstream(o.state_file) << runs + 1;
    if (runs < o.fail_times) return o.fail_code;
  }

  // Block the termination signals; a thread turns them into a stop.
  sigset_t set;
  sigemptyset(&set);
  sigaddset(&set, SIGTERM);
  sigaddset(&set, SIGINT);
  pthread_sigmask(SIG_BLOCK, &set, nullptr);

  std::unique_ptr<ipc::Server> server;
  try {
    server = std::make_unique<ipc::Server>(
        o.socket, [&o](const auto& c, const auto& m) { on_message(o, c, m); },
        [](const std::shared_ptr<ipc::Connection>& c) {
          std::lock_guard lk(g_mu);
          if (g_active && g_active->conn == c) g_active->cancel = true;
        });
  } catch (const std::exception& e) {
    std::cerr << "doli-fake-engine: " << e.what() << "\n";
    return 5;
  }
  g_server = server.get();
  // Like the real engine: bound first, then "loading" (connections wait).
  std::this_thread::sleep_for(std::chrono::milliseconds(o.load_ms));

  std::thread sig([&] {
    int s = 0;
    sigwait(&set, &s);
    g_stop = true;
    g_cv.notify_all();
    server->stop();
  });
  sig.detach();

  if (o.exit_after_ms >= 0) {
    std::thread([&o] {
      std::this_thread::sleep_for(std::chrono::milliseconds(o.exit_after_ms));
      std::_Exit(o.exit_code);
    }).detach();
  }
  if (o.hang_after_ms >= 0) {
    std::thread([&o] {
      std::this_thread::sleep_for(std::chrono::milliseconds(o.hang_after_ms));
      g_hung = true;
    }).detach();
  }

  std::thread w([&o] { worker(o); });
  std::cerr << "doli-fake-engine: listening on " << o.socket << "\n";
  server->run();
  g_stop = true;
  g_cv.notify_all();
  w.join();
  return 0;
}
