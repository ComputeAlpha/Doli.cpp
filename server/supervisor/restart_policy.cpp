#include "supervisor/restart_policy.h"

#include <algorithm>
#include <csignal>
#include <cstring>

namespace doli::server {

std::string EngineExit::describe() const {
  switch (kind) {
    case Kind::kExited: {
      std::string s = "exited with status " + std::to_string(code);
      switch (code) {
        case 0: return s + " (clean shutdown)";
        case 2: return s + " (usage error)";
        case 3: return s + " (load failure)";
        case 4: return s + " (CUDA fault)";
        case 5: return s + " (socket error or another engine on the path)";
        default: return s;
      }
    }
    case Kind::kSignaled: {
      const char* name = sigabbrev_np(code);
      return std::string("killed by signal ") + (name != nullptr ? std::string("SIG") + name : std::to_string(code));
    }
    case Kind::kHung: return "killed by the supervisor: not responding";
    case Kind::kRequested: return "stopped by the supervisor";
  }
  return "ended";
}

RestartDecision decide_restart(const EngineExit& exit, int consecutive_failures, const RestartConfig& cfg) {
  RestartDecision d;
  d.reason = exit.describe();

  if (exit.kind == EngineExit::Kind::kRequested) {
    d.action = RestartDecision::Action::kStop;
    d.consecutive_failures = 0;
    return d;
  }

  // A run that stayed up long enough wipes the slate.
  int failures = consecutive_failures;
  if (exit.was_ready && exit.ready_for >= cfg.stable_after) failures = 0;

  if (exit.kind == EngineExit::Kind::kExited && exit.code == 2) {
    d.action = RestartDecision::Action::kFail;
    d.consecutive_failures = failures + 1;
    d.reason += "; fix the engine arguments in the server config";
    return d;
  }

  const bool clean = exit.kind == EngineExit::Kind::kExited && exit.code == 0;
  if (clean) {
    d.action = RestartDecision::Action::kRestart;
    d.delay = cfg.backoff_initial;
    d.consecutive_failures = failures;
    return d;
  }

  ++failures;
  d.consecutive_failures = failures;
  if (failures >= cfg.max_consecutive_failures) {
    d.action = RestartDecision::Action::kFail;
    d.reason += "; " + std::to_string(failures) + " failures in a row, giving up until a manual restart";
    return d;
  }

  d.action = RestartDecision::Action::kRestart;
  const bool cuda_fault = exit.kind == EngineExit::Kind::kExited && exit.code == 4;
  if (cuda_fault && failures == 1) {
    d.delay = std::chrono::milliseconds(0);  // the device state is gone; reload now
    return d;
  }
  // backoff_initial * 2^(failures-1), capped.
  auto delay = cfg.backoff_initial;
  for (int i = 1; i < failures && delay < cfg.backoff_max; ++i) delay *= 2;
  d.delay = std::min(delay, cfg.backoff_max);
  return d;
}

}  // namespace doli::server
