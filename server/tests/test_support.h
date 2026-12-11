#pragma once

// Helpers for server tests: temporary directories, throw-away databases,
// child processes and a minimal HTTP client.

#include <arpa/inet.h>
#include <gtest/gtest.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "db/pg.h"

namespace doli::server::test {

namespace fs = std::filesystem;

inline std::string fake_engine_bin() { return DOLI_FAKE_ENGINE; }
inline std::string server_bin() { return DOLI_SERVER_BIN; }
inline std::string engine_bin() { return DOLI_ENGINE_BIN; }

// A fresh directory under /tmp (short, so Unix socket paths fit), removed on
// destruction.
class TempDir {
 public:
  TempDir() {
    std::string tmpl = "/tmp/doli-test-XXXXXX";
    if (::mkdtemp(tmpl.data()) == nullptr) throw std::runtime_error("mkdtemp failed");
    path_ = tmpl;
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path_, ec);
  }
  const fs::path& path() const { return path_; }

 private:
  fs::path path_;
};

// Admin connection for creating test databases: $DOLI_TEST_PG, or the
// `postgres` maintenance database over the local socket.
inline std::string admin_conninfo() {
  const char* env = std::getenv("DOLI_TEST_PG");
  return env != nullptr ? env : "dbname=postgres";
}

// A database created for one test and dropped afterwards. Needs a role with
// CREATEDB and pgvector installed in template1 (deploy/postgres.md).
class TempDatabase {
 public:
  TempDatabase() {
    static std::atomic<int> counter{0};
    name_ = "doli_test_" + std::to_string(::getpid()) + "_" + std::to_string(counter++);
    db::PgConnection admin(admin_conninfo());
    static std::once_flag swept;
    std::call_once(swept, [&] { drop_stale(admin); });
    admin.exec("CREATE DATABASE " + admin.quote_ident(name_));
  }
  ~TempDatabase() {
    try {
      db::PgConnection admin(admin_conninfo());
      admin.exec("DROP DATABASE IF EXISTS " + admin.quote_ident(name_) + " WITH (FORCE)");
    } catch (const std::exception& e) {
      std::fprintf(stderr, "warning: could not drop %s: %s\n", name_.c_str(), e.what());
    }
  }
  const std::string& name() const { return name_; }
  std::string conninfo() const { return "dbname=" + name_; }

 private:
  // Drops databases left behind by test processes that are gone (killed, or
  // crashed before the destructor ran): doli_test_<pid>_<n> where no process
  // <pid> exists on this machine. Errors are ignored.
  static void drop_stale(db::PgConnection& admin) {
    try {
      const auto r = admin.exec("SELECT datname FROM pg_database WHERE datname ~ '^doli_test_[0-9]+_[0-9]+$'");
      for (int i = 0; i < r.rows(); ++i) {
        const auto name = r.at(i, 0);
        const auto pid = std::stol(name.substr(10, name.find('_', 10) - 10));
        if (pid == ::getpid() || ::kill(static_cast<pid_t>(pid), 0) == 0 || errno != ESRCH) continue;
        try {
          admin.exec("DROP DATABASE IF EXISTS " + admin.quote_ident(name) + " WITH (FORCE)");
        } catch (const std::exception&) {
        }
      }
    } catch (const std::exception&) {
    }
  }

  std::string name_;
};

// Skips the test when PostgreSQL is not reachable (label `db`).
#define DOLI_REQUIRE_DB()                                                                       \
  do {                                                                                          \
    try {                                                                                       \
      ::doli::server::db::PgConnection probe(::doli::server::test::admin_conninfo());           \
    } catch (const std::exception& e) {                                                         \
      GTEST_SKIP() << "PostgreSQL not reachable (" << e.what() << "); see deploy/postgres.md"; \
    }                                                                                           \
  } while (0)

// A child process (fork/exec); killed with SIGKILL on destruction if still
// running.
class Child {
 public:
  explicit Child(std::vector<std::string> args, const fs::path& log = {}) {
    std::vector<char*> argv;
    for (auto& a : args) argv.push_back(a.data());
    argv.push_back(nullptr);
    const pid_t parent = ::getpid();
    pid_ = ::fork();
    if (pid_ == 0) {
      // When the test process dies without running the destructor (a crash,
      // a timeout kill), the server gets SIGTERM and stops its engines rather
      // than holding the GPUs. (Sent when the forking thread exits: create
      // children from the test's main thread.)
      ::prctl(PR_SET_PDEATHSIG, SIGTERM);
      if (::getppid() != parent) ::_exit(127);
      if (!log.empty()) {
        if (std::FILE* f = std::freopen(log.c_str(), "a", stderr)) ::dup2(::fileno(f), STDOUT_FILENO);
      }
      ::execv(argv[0], argv.data());
      ::_exit(127);
    }
  }
  // SIGTERM first, so a server can clean up (shared memory, engines);
  // SIGKILL after 3 s.
  ~Child() {
    if (pid_ <= 0 || status_) return;
    ::kill(pid_, SIGTERM);
    for (int i = 0; i < 300; ++i) {
      int st = 0;
      if (::waitpid(pid_, &st, WNOHANG) == pid_) {
        status_ = st;
        return;
      }
      ::usleep(10'000);
    }
    ::kill(pid_, SIGKILL);
    wait();
  }
  pid_t pid() const { return pid_; }
  void signal(int sig) const { ::kill(pid_, sig); }
  // Waits for exit; returns the raw wait status.
  int wait() {
    if (!status_) {
      int st = 0;
      while (::waitpid(pid_, &st, 0) < 0 && errno == EINTR) {
      }
      status_ = st;
    }
    return *status_;
  }
  // Waits up to `timeout`; nullopt if still running.
  std::optional<int> wait_for(std::chrono::milliseconds timeout) {
    const auto end = std::chrono::steady_clock::now() + timeout;
    while (!status_) {
      int st = 0;
      const pid_t r = ::waitpid(pid_, &st, WNOHANG);
      if (r == pid_) {
        status_ = st;
        break;
      }
      if (std::chrono::steady_clock::now() >= end) return std::nullopt;
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return status_;
  }

 private:
  pid_t pid_ = -1;
  std::optional<int> status_;
};

// Polls `pred` every 10 ms until it holds or `timeout` passes.
inline bool eventually(const std::function<bool()>& pred, std::chrono::milliseconds timeout) {
  const auto end = std::chrono::steady_clock::now() + timeout;
  while (std::chrono::steady_clock::now() < end) {
    if (pred()) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return pred();
}

inline bool process_alive(pid_t pid) { return pid > 0 && ::kill(pid, 0) == 0; }

// A free TCP port on 127.0.0.1 (bound, read back, released).
inline int free_port() {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  a.sin_port = 0;
  ::bind(fd, reinterpret_cast<sockaddr*>(&a), sizeof a);
  socklen_t len = sizeof a;
  ::getsockname(fd, reinterpret_cast<sockaddr*>(&a), &len);
  ::close(fd);
  return ntohs(a.sin_port);
}

struct HttpReply {
  int status = 0;
  std::string body;
};

// One HTTP/1.0 request to 127.0.0.1:port; nullopt when nothing listens.
inline std::optional<HttpReply> http_request(int port, const std::string& method, const std::string& path,
                                             const std::string& body = {}) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  a.sin_port = htons(static_cast<std::uint16_t>(port));
  if (::connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0) {
    ::close(fd);
    return std::nullopt;
  }
  timeval tv{10, 0};  // never hang a test on a stuck server
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
  std::string req = method + " " + path + " HTTP/1.0\r\nHost: 127.0.0.1\r\nConnection: close\r\n";
  if (!body.empty()) {
    req += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
  }
  req += "\r\n" + body;
  ::send(fd, req.data(), req.size(), MSG_NOSIGNAL);
  std::string raw;
  char buf[4096];
  for (;;) {
    ssize_t n;
    do {
      n = ::recv(fd, buf, sizeof buf, 0);
    } while (n < 0 && errno == EINTR);
    if (n <= 0) break;
    raw.append(buf, static_cast<std::size_t>(n));
  }
  ::close(fd);
  HttpReply r;
  if (raw.size() < 12) return r;
  r.status = std::atoi(raw.substr(9, 3).c_str());
  const auto sep = raw.find("\r\n\r\n");
  if (sep != std::string::npos) r.body = raw.substr(sep + 4);
  return r;
}

}  // namespace doli::server::test
