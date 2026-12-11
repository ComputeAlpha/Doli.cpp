#pragma once

// Engine supervision (spec 4): doli-server starts each enabled engine role
// as a child process, waits for its `hello`, pings it, and restarts it when
// it ends or stops answering (policy: restart_policy.h). Chat state lives in
// the server and the database, so an engine restart loses only the engine's
// held prefix.
//
// One monitor thread per role. The child gets PR_SET_PDEATHSIG, so it does
// not outlive the server, and the supervisor checks (SO_PEERCRED) that the
// engine it connects to is its own child, not an orphan holding the socket.

#include <sys/types.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "config/config.h"
#include "common/json.h"
#include "supervisor/engine_client.h"
#include "supervisor/restart_policy.h"

namespace doli::server {

enum class EngineState {
  kStopped,   // not running and not supposed to be (disabled, or stopped)
  kStarting,  // spawned; waiting for hello
  kReady,     // answered hello; pinged regularly
  kBackoff,   // ended; waiting before the next start
  kFailed,    // gave up; needs a manual restart
  kStopping,  // being shut down
};
const char* to_string(EngineState s) noexcept;

struct EngineStatus {
  std::string role;
  bool enabled = false;
  EngineState state = EngineState::kStopped;
  pid_t pid = -1;
  std::string socket;
  int starts = 0;  // processes spawned since the server started
  int consecutive_failures = 0;
  std::string last_exit;   // how the previous run ended
  std::string last_error;  // the latest supervisor-side problem
  double load_s = 0;       // spawn to hello, latest run
  double ready_for_s = 0;  // time since hello
  double last_ping_ms = -1;
  int missed_pings = 0;  // consecutive; a ready engine with missed pings is not healthy
  double next_start_in_s = 0;  // in kBackoff
  json::Value hello;        // the engine's hello (null until ready)
  json::Value last_pong;    // the latest pong (state, queued, active, uptime_s)

  json::Value to_json() const;
};

class EngineProcess {
 public:
  EngineProcess(const EnginesConfig& engines, const EngineRoleConfig& role);
  ~EngineProcess();
  EngineProcess(const EngineProcess&) = delete;
  EngineProcess& operator=(const EngineProcess&) = delete;

  // Starts the monitor thread, which spawns the engine.
  void start();
  // Stops the engine (shutdown op, then SIGTERM, then SIGKILL) and the
  // monitor thread. Idempotent.
  void stop();
  // Stops the current process if any and starts a fresh one, also from
  // kFailed; the failure count is reset. Returns at once.
  void restart();

  EngineStatus status() const;
  // The live client while kReady, else null. Holders must expect it to
  // disconnect at any time (requests then end with engine_disconnected).
  std::shared_ptr<EngineClient> client() const;
  // Waits until kReady (true) or kFailed/timeout (false).
  bool wait_ready(std::chrono::milliseconds timeout) const;

  // Arguments added to the configured ones at each start, e.g. the context
  // mode from the settings. Called on the monitor thread just before the
  // engine is spawned; must be thread-safe.
  void set_args_provider(std::function<std::vector<std::string>()> fn);

 private:
  using Clock = std::chrono::steady_clock;

  void monitor();
  EngineExit run_once();
  pid_t spawn();
  // Requested stop of the running child; returns once it is reaped.
  void terminate(pid_t pid, int pidfd);
  EngineExit reap(pid_t pid, bool requested);
  bool wait_command(std::chrono::milliseconds timeout);  // true: a command arrived
  void notify();
  void set_state(EngineState s);
  void set_error(const std::string& e);

  const EnginesConfig engines_;
  const EngineRoleConfig role_;
  const std::string socket_;

  std::thread thread_;
  int wake_fd_ = -1;  // eventfd: commands for the monitor
  std::atomic<bool> quit_{false};
  std::atomic<bool> restart_{false};

  mutable std::mutex mu_;
  mutable std::condition_variable state_cv_;
  EngineStatus status_;
  std::shared_ptr<EngineClient> client_;
  std::function<std::vector<std::string>()> args_provider_;
  Clock::time_point spawned_at_{};
  Clock::time_point ready_at_{};
  Clock::time_point next_start_at_{};
};

// Both roles, as configured.
class Supervisor {
 public:
  explicit Supervisor(const EnginesConfig& cfg);
  ~Supervisor();

  void start();
  void stop();
  // nullptr when the role is unknown.
  EngineProcess* get(const std::string& role);
  // {"llm": status, "aux": status}
  json::Value status_json() const;
  // True when every enabled role is kReady and answering pings.
  bool all_ready() const;

 private:
  EngineProcess llm_;
  EngineProcess aux_;
};

}  // namespace doli::server
