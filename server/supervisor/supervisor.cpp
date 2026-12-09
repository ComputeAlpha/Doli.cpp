#include "supervisor/supervisor.h"

#include <fcntl.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <csignal>
#include <cstring>
#include <filesystem>
#include <vector>

#include "common/log.h"

namespace doli::server {
namespace fs = std::filesystem;
using namespace std::chrono_literals;

const char* to_string(EngineState s) noexcept {
  switch (s) {
    case EngineState::kStopped: return "stopped";
    case EngineState::kStarting: return "starting";
    case EngineState::kReady: return "ready";
    case EngineState::kBackoff: return "backoff";
    case EngineState::kFailed: return "failed";
    case EngineState::kStopping: return "stopping";
  }
  return "unknown";
}

json::Value EngineStatus::to_json() const {
  json::Value o = json::Object{};
  o.set("role", role);
  o.set("enabled", enabled);
  o.set("state", to_string(state));
  o.set("pid", pid > 0 ? json::Value(static_cast<std::int64_t>(pid)) : json::Value(nullptr));
  o.set("socket", socket);
  o.set("starts", starts);
  o.set("consecutive_failures", consecutive_failures);
  o.set("last_exit", last_exit.empty() ? json::Value(nullptr) : json::Value(last_exit));
  o.set("last_error", last_error.empty() ? json::Value(nullptr) : json::Value(last_error));
  o.set("load_s", load_s);
  o.set("ready_for_s", ready_for_s);
  o.set("last_ping_ms", last_ping_ms >= 0 ? json::Value(last_ping_ms) : json::Value(nullptr));
  o.set("missed_pings", missed_pings);
  if (state == EngineState::kBackoff) o.set("next_start_in_s", next_start_in_s);
  o.set("hello", hello);
  o.set("last_pong", last_pong);
  return o;
}

namespace {

double seconds(std::chrono::steady_clock::duration d) { return std::chrono::duration<double>(d).count(); }

int pidfd_open(pid_t pid) { return static_cast<int>(::syscall(SYS_pidfd_open, pid, 0)); }

// poll() on up to two fds; returns the revents of each (0 on timeout).
std::pair<short, short> wait_fds(int a, int b, std::chrono::milliseconds timeout) {
  pollfd p[2] = {{a, POLLIN, 0}, {b, POLLIN, 0}};
  const int n = b >= 0 ? 2 : 1;
  const auto ms = static_cast<int>(std::max<std::int64_t>(0, timeout.count()));
  for (;;) {
    const int r = ::poll(p, static_cast<nfds_t>(n), ms);
    if (r >= 0) return {p[0].revents, n == 2 ? p[1].revents : short{0}};
    if (errno != EINTR) return {0, 0};
  }
}

}  // namespace

EngineProcess::EngineProcess(const EnginesConfig& engines, const EngineRoleConfig& role)
    : engines_(engines), role_(role), socket_(engines.socket_path(role.role).string()) {
  wake_fd_ = ::eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  if (wake_fd_ < 0) throw std::runtime_error(std::string("eventfd: ") + std::strerror(errno));
  status_.role = role.role;
  status_.enabled = role.enabled;
  status_.socket = socket_;
}

EngineProcess::~EngineProcess() {
  stop();
  ::close(wake_fd_);
}

void EngineProcess::notify() {
  const std::uint64_t one = 1;
  [[maybe_unused]] auto n = ::write(wake_fd_, &one, sizeof one);
}

void EngineProcess::start() {
  if (!role_.enabled || thread_.joinable()) return;
  quit_ = false;
  thread_ = std::thread([this] { monitor(); });
}

void EngineProcess::stop() {
  if (!thread_.joinable()) return;
  quit_ = true;
  notify();
  thread_.join();
}

void EngineProcess::restart() {
  if (!role_.enabled) return;
  restart_ = true;
  notify();
}

EngineStatus EngineProcess::status() const {
  std::lock_guard lk(mu_);
  EngineStatus s = status_;
  const auto now = Clock::now();
  if (s.state == EngineState::kReady) s.ready_for_s = seconds(now - ready_at_);
  if (s.state == EngineState::kBackoff) s.next_start_in_s = std::max(0.0, seconds(next_start_at_ - now));
  return s;
}

std::shared_ptr<EngineClient> EngineProcess::client() const {
  std::lock_guard lk(mu_);
  return status_.state == EngineState::kReady ? client_ : nullptr;
}

bool EngineProcess::wait_ready(std::chrono::milliseconds timeout) const {
  std::unique_lock lk(mu_);
  state_cv_.wait_for(lk, timeout, [&] {
    return status_.state == EngineState::kReady || status_.state == EngineState::kFailed;
  });
  return status_.state == EngineState::kReady;
}

void EngineProcess::set_state(EngineState s) {
  {
    std::lock_guard lk(mu_);
    status_.state = s;
  }
  state_cv_.notify_all();
}

void EngineProcess::set_error(const std::string& e) {
  std::lock_guard lk(mu_);
  status_.last_error = e;
}

bool EngineProcess::wait_command(std::chrono::milliseconds timeout) {
  const auto ev = wait_fds(wake_fd_, -1, timeout).first;
  if (ev & POLLIN) {
    std::uint64_t v;
    [[maybe_unused]] auto n = ::read(wake_fd_, &v, sizeof v);
    return true;
  }
  return quit_.load() || restart_.load();
}

void EngineProcess::monitor() {
  int failures = 0;
  const auto reset_failures = [&] {
    failures = 0;
    std::lock_guard lk(mu_);
    status_.consecutive_failures = 0;
  };
  // Waits until `deadline` or a command. True when the monitor should go on
  // to spawn (deadline reached or manual restart), false on quit.
  auto wait_until = [&](Clock::time_point deadline) {
    for (;;) {
      if (quit_.load()) return false;
      if (restart_.exchange(false)) {
        log::info("engine {}: manual restart", role_.role);
        reset_failures();
        return true;
      }
      const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now());
      if (left <= 0ms) return true;
      wait_command(std::min(left, std::chrono::milliseconds(1h)));
    }
  };

  while (!quit_.load()) {
    restart_ = false;
    const EngineExit exit = run_once();
    {
      std::lock_guard lk(mu_);
      status_.last_exit = exit.describe();
      status_.pid = -1;
      client_.reset();
      status_.hello = nullptr;
      status_.last_pong = nullptr;
    }
    if (quit_.load()) break;
    if (restart_.exchange(false)) {
      log::info("engine {}: manual restart", role_.role);
      reset_failures();
      continue;
    }

    const auto d = decide_restart(exit, failures, engines_.restart);
    failures = d.consecutive_failures;
    {
      std::lock_guard lk(mu_);
      status_.consecutive_failures = failures;
    }
    switch (d.action) {
      case RestartDecision::Action::kStop:
        set_state(EngineState::kStopped);
        if (!wait_until(Clock::time_point::max())) return set_state(EngineState::kStopped);
        break;
      case RestartDecision::Action::kFail:
        log::error("engine {}: {}", role_.role, d.reason);
        set_error(d.reason);
        set_state(EngineState::kFailed);
        if (!wait_until(Clock::time_point::max())) return set_state(EngineState::kStopped);
        break;
      case RestartDecision::Action::kRestart:
        log::warn("engine {}: {}; restarting in {} ms", role_.role, d.reason, d.delay.count());
        {
          std::lock_guard lk(mu_);
          next_start_at_ = Clock::now() + d.delay;
        }
        set_state(EngineState::kBackoff);
        if (!wait_until(next_start_at_)) return set_state(EngineState::kStopped);
        break;
    }
  }
  set_state(EngineState::kStopped);
}

void EngineProcess::set_args_provider(std::function<std::vector<std::string>()> fn) {
  std::lock_guard lock(mu_);
  args_provider_ = std::move(fn);
}

pid_t EngineProcess::spawn() {
  std::vector<std::string> args = {engines_.binary.string(), "--role", role_.role, "--socket", socket_};
  if (role_.role == "llm" && !engines_.runs_dir.empty()) {
    std::error_code ec;
    fs::create_directories(engines_.runs_dir, ec);
    args.insert(args.end(), {"--runs", engines_.runs_dir.string()});
  }
  args.insert(args.end(), role_.args.begin(), role_.args.end());
  std::function<std::vector<std::string>()> provider;
  {
    std::lock_guard lock(mu_);
    provider = args_provider_;
  }
  if (provider) {
    const auto extra = provider();
    args.insert(args.end(), extra.begin(), extra.end());
  }

  int log_fd = -1;
  if (!engines_.log_dir.empty()) {
    std::error_code ec;
    fs::create_directories(engines_.log_dir, ec);
    const auto log_path = engines_.log_dir / ("doli-engine-" + role_.role + ".log");
    log_fd = ::open(log_path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
    if (log_fd < 0) log::warn("engine {}: cannot open {}: {}", role_.role, log_path.string(), std::strerror(errno));
  }

  // Everything the child needs is prepared before fork: after fork only
  // async-signal-safe calls are allowed.
  std::vector<char*> argv;
  for (auto& a : args) argv.push_back(a.data());
  argv.push_back(nullptr);
  const pid_t parent = ::getpid();
  const int devnull = ::open("/dev/null", O_RDONLY | O_CLOEXEC);

  std::string cmdline;
  for (const auto& a : args) cmdline += (cmdline.empty() ? "" : " ") + a;
  log::info("engine {}: starting: {}", role_.role, cmdline);

  const pid_t pid = ::fork();
  if (pid == 0) {
    // The engine ends with the thread that spawned it (the monitor, which
    // lives as long as the server).
    ::prctl(PR_SET_PDEATHSIG, SIGTERM);
    if (::getppid() != parent) ::_exit(127);
    // New process group: a Ctrl-C at the terminal goes to the server, which
    // then stops the engine in order.
    ::setpgid(0, 0);
    if (devnull >= 0) ::dup2(devnull, STDIN_FILENO);
    if (log_fd >= 0) {
      ::dup2(log_fd, STDOUT_FILENO);
      ::dup2(log_fd, STDERR_FILENO);
    }
    ::close_range(3, ~0u, 0);
    sigset_t none;
    sigemptyset(&none);
    ::sigprocmask(SIG_SETMASK, &none, nullptr);
    ::execv(argv[0], argv.data());
    ::_exit(127);
  }
  if (devnull >= 0) ::close(devnull);
  if (log_fd >= 0) ::close(log_fd);
  if (pid < 0) log::error("engine {}: fork: {}", role_.role, std::strerror(errno));
  return pid;
}

EngineExit EngineProcess::reap(pid_t pid, bool requested) {
  int st = 0;
  while (::waitpid(pid, &st, 0) < 0 && errno == EINTR) {
  }
  EngineExit e;
  if (requested) {
    e.kind = EngineExit::Kind::kRequested;
  } else if (WIFSIGNALED(st)) {
    e.kind = EngineExit::Kind::kSignaled;
    e.code = WTERMSIG(st);
  } else {
    e.kind = EngineExit::Kind::kExited;
    e.code = WEXITSTATUS(st);
  }
  return e;
}

void EngineProcess::terminate(pid_t pid, int pidfd) {
  set_state(EngineState::kStopping);
  std::shared_ptr<EngineClient> c;
  {
    std::lock_guard lk(mu_);
    c = client_;
  }
  bool asked = false;
  if (c && c->connected()) {
    json::Value m = json::Object{};
    m.set("type", "shutdown");
    try {
      c->call(std::move(m), 2s);
      asked = true;
    } catch (const EngineError&) {
    }
  }
  if (!asked) ::kill(pid, SIGTERM);
  if (!(wait_fds(pidfd, -1, engines_.stop_timeout).first & POLLIN)) {
    log::warn("engine {}: did not stop within {} ms; killing", role_.role, engines_.stop_timeout.count());
    ::kill(pid, SIGKILL);
  }
}

EngineExit EngineProcess::run_once() {
  {
    std::lock_guard lk(mu_);
    status_.starts += 1;
    status_.last_error.clear();
    status_.last_ping_ms = -1;
    status_.missed_pings = 0;
    status_.load_s = 0;
  }
  set_state(EngineState::kStarting);
  spawned_at_ = Clock::now();
  const pid_t pid = spawn();
  if (pid < 0) return EngineExit{EngineExit::Kind::kExited, 127};
  const int pidfd = pidfd_open(pid);
  if (pidfd < 0) {
    log::error("engine {}: pidfd_open: {}", role_.role, std::strerror(errno));
    ::kill(pid, SIGKILL);
    return reap(pid, false);
  }
  struct CloseFd {
    int fd;
    ~CloseFd() { ::close(fd); }
  } close_pidfd{pidfd};
  {
    std::lock_guard lk(mu_);
    status_.pid = pid;
  }

  bool ready = false;
  int missed_pings = 0;
  auto next_ping = Clock::now();
  for (;;) {
    std::chrono::milliseconds timeout = 200ms;  // retry interval while starting
    if (ready) {
      timeout = std::max(0ms, std::chrono::duration_cast<std::chrono::milliseconds>(next_ping - Clock::now()));
    }
    const auto [child_ev, cmd_ev] = wait_fds(pidfd, wake_fd_, timeout);

    if (child_ev & POLLIN) {
      EngineExit e = reap(pid, false);
      e.was_ready = ready;
      if (ready) e.ready_for = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - ready_at_);
      return e;
    }
    if (cmd_ev & POLLIN) {
      std::uint64_t v;
      [[maybe_unused]] auto n = ::read(wake_fd_, &v, sizeof v);
    }
    if (quit_.load() || restart_.load()) {
      log::info("engine {}: stopping (pid {})", role_.role, pid);
      terminate(pid, pidfd);
      EngineExit e = reap(pid, true);
      e.was_ready = ready;
      return e;
    }

    const auto now = Clock::now();
    if (!ready) {
      if (now - spawned_at_ > role_.startup_timeout) {
        const std::string msg = "no hello within " + std::to_string(role_.startup_timeout.count()) + " ms";
        log::error("engine {}: {}; killing pid {}", role_.role, msg, pid);
        set_error(msg);
        ::kill(pid, SIGKILL);
        EngineExit e = reap(pid, false);
        e.kind = EngineExit::Kind::kHung;
        return e;
      }
      std::error_code ec;
      if (!fs::exists(socket_, ec)) continue;
      std::shared_ptr<EngineClient> c;
      try {
        // Connections made while the engine loads are answered once it is
        // done; keep each attempt short so stop commands stay responsive.
        c = EngineClient::connect(socket_, role_.role, 1000ms);
      } catch (const EngineError&) {
        continue;  // not listening yet, or still loading
      }
      if (c->peer_pid() != pid) {
        const std::string msg = "another process (pid " + std::to_string(c->peer_pid()) +
                                ") is serving " + socket_ + "; stop it";
        log::error("engine {}: {}", role_.role, msg);
        set_error(msg);
        c->close();
        continue;  // our child will exit with status 5
      }
      ready = true;
      ready_at_ = Clock::now();
      next_ping = ready_at_ + engines_.ping_interval;
      missed_pings = 0;
      {
        std::lock_guard lk(mu_);
        client_ = c;
        status_.hello = c->hello();
        status_.load_s = seconds(ready_at_ - spawned_at_);
        status_.last_error.clear();
      }
      log::info("engine {}: ready in {:.2f} s (pid {})", role_.role, seconds(ready_at_ - spawned_at_), pid);
      set_state(EngineState::kReady);
      continue;
    }

    if (now < next_ping) continue;
    next_ping = now + engines_.ping_interval;
    std::shared_ptr<EngineClient> c;
    {
      std::lock_guard lk(mu_);
      c = client_;
    }
    json::Value ping = json::Object{};
    ping.set("type", "ping");
    const auto t0 = Clock::now();
    try {
      auto pong = c->call(std::move(ping), engines_.ping_timeout);
      std::lock_guard lk(mu_);
      status_.last_ping_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      status_.last_pong = std::move(pong);
      status_.missed_pings = 0;
      missed_pings = 0;
      continue;
    } catch (const EngineError& e) {
      if (e.code() == kErrDisconnected) {
        // The engine closed our connection: it is exiting. Give it a
        // moment, then treat it as hung.
        if (wait_fds(pidfd, -1, engines_.stop_timeout).first & POLLIN) continue;  // reaped at the loop top
      }
      ++missed_pings;
      {
        std::lock_guard lk(mu_);
        status_.missed_pings = missed_pings;
      }
      log::warn("engine {}: ping failed ({}), {} of {}", role_.role, e.what(), missed_pings,
                engines_.ping_failures);
      if (missed_pings < engines_.ping_failures && e.code() != kErrDisconnected) continue;
    }
    const std::string msg = "not answering pings; killing pid " + std::to_string(pid);
    log::error("engine {}: {}", role_.role, msg);
    set_error(msg);
    ::kill(pid, SIGKILL);
    EngineExit e = reap(pid, false);
    e.kind = EngineExit::Kind::kHung;
    e.was_ready = true;
    e.ready_for = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - ready_at_);
    return e;
  }
}

Supervisor::Supervisor(const EnginesConfig& cfg) : llm_(cfg, cfg.llm), aux_(cfg, cfg.aux) {}

Supervisor::~Supervisor() { stop(); }

void Supervisor::start() {
  // The aux engine loads in a fraction of a second; start it first so
  // retrieval is available while the LLM loads.
  aux_.start();
  llm_.start();
}

void Supervisor::stop() {
  // In parallel: each stop waits for its own process.
  std::thread t([this] { llm_.stop(); });
  aux_.stop();
  t.join();
}

EngineProcess* Supervisor::get(const std::string& role) {
  if (role == "llm") return &llm_;
  if (role == "aux") return &aux_;
  return nullptr;
}

json::Value Supervisor::status_json() const {
  json::Value o = json::Object{};
  o.set("llm", llm_.status().to_json());
  o.set("aux", aux_.status().to_json());
  return o;
}

bool Supervisor::all_ready() const {
  for (const auto* p : {&llm_, &aux_}) {
    const auto s = p->status();
    if (s.enabled && (s.state != EngineState::kReady || s.missed_pings > 0)) return false;
  }
  return true;
}

}  // namespace doli::server
