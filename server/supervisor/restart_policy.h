#pragma once

// What the supervisor does when an engine process ends (spec 4; exit
// statuses from docs/contracts/ipc.md). Pure logic, so every case is
// unit-tested without processes.

#include <chrono>
#include <string>

#include "config/config.h"

namespace doli::server {

// How an engine run ended.
struct EngineExit {
  enum class Kind {
    kExited,     // exit status in `code`
    kSignaled,   // killed by signal `code` (a crash, the OOM killer, kill -9)
    kHung,       // the supervisor killed it: missed pings or no hello in time
    kRequested,  // the supervisor stopped it (shutdown, restart, server exit)
  };
  Kind kind = Kind::kExited;
  int code = 0;
  bool was_ready = false;                // it answered hello before ending
  std::chrono::milliseconds ready_for{0};  // time between ready and the end

  std::string describe() const;
};

struct RestartDecision {
  enum class Action {
    kRestart,  // start again after `delay`
    kStop,     // leave it stopped (requested stop)
    kFail,     // give up: retrying cannot help, or too many failures in a row
  };
  Action action = Action::kRestart;
  std::chrono::milliseconds delay{0};
  int consecutive_failures = 0;  // the count to carry into the next run
  std::string reason;
};

// `consecutive_failures` counts failed runs before this one. A run that was
// ready for at least restart.stable_after resets it.
//
//   requested stop       -> stop
//   exit 2 (usage)       -> fail at once: the command line is wrong
//   exit 0 (unrequested) -> restart (someone sent `shutdown` directly)
//   exit 4 (CUDA fault)  -> restart; the first one immediately
//   exit 3, 5, signals,
//   hangs, other codes   -> restart with exponential backoff
//
// Every case except a clean exit 0 counts as a failure; reaching
// restart.max_consecutive_failures fails the role.
RestartDecision decide_restart(const EngineExit& exit, int consecutive_failures, const RestartConfig& cfg);

}  // namespace doli::server
