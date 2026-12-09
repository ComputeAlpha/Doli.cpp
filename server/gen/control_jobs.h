#pragma once
// Queue jobs other than chat turns. They wait their turn like generations,
// so a mode switch or restart never cuts a generation short.
//
//   ModeJob     set_mode on the LLM engine (spec 5.6; POST /api/system/context-mode)
//   RestartJob  restart the LLM engine process, e.g. after a telemetry
//               setting that is a command-line flag changed
//   ReplayJob   re-run a stored run from its engine record (spec 6.1, POST
//               /api/runs/{id}/replay): same prompt tokens, sampling and seed,
//               no prefix reuse; the output is compared token by token
//
// Each reports once through its callback, from the worker thread (or from
// the dropping thread when cancelled before it ran).

#include <cstdint>
#include <functional>
#include <optional>
#include <string>

#include "common/json.h"
#include "gen/queue.h"
#include "gen/serving.h"

namespace doli::server {

// {"ok": true, ...result} or {"ok": false, "code", "message"}.
using JobCallback = std::function<void(const json::Value& outcome)>;

class ModeJob : public Job {
 public:
  ModeJob(Serving& s, std::string mode, json::Value drafter, JobCallback cb);
  const char* kind() const override { return "set_mode"; }
  json::Value describe() const override;
  void run() override;
  void dropped() override;

 private:
  Serving& s_;
  const std::string mode_;
  const json::Value drafter_;  // bool or null (the mode's default)
  JobCallback cb_;
};

class RestartJob : public Job {
 public:
  RestartJob(Serving& s, std::string reason, JobCallback cb);
  const char* kind() const override { return "restart"; }
  json::Value describe() const override;
  void run() override;
  void dropped() override;

 private:
  Serving& s_;
  const std::string reason_;
  JobCallback cb_;
};

class ReplayJob : public Job {
 public:
  ReplayJob(Serving& s, std::int64_t run_id, JobCallback cb);
  const char* kind() const override { return "replay"; }
  json::Value describe() const override;
  void run() override;
  void dropped() override;

 private:
  void replay();
  Serving& s_;
  const std::int64_t run_id_;
  JobCallback cb_;
};

json::Value job_failure(const std::string& code, const std::string& message);

}  // namespace doli::server
