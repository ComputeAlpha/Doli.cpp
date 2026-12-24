#pragma once
// Evaluation runner (spec 8.4, M2.4). Runs the evaluation set through the
// real serving path (queue, chat turns, tools, retrieval) in a background
// thread, one case at a time, and stores a result per case and
// configuration in eval_results, grouped by eval_runs.
//
// A run:
//   1. syncs the set's cases into eval_cases (by name);
//   2. syncs the reference project (projects.eval) with the set's documents
//      and waits until they are indexed;
//   3. for each configuration (e.g. {"kv_precision": "f16"} and
//      {"kv_precision": "q8_0"} for the KV A/B, {"context_mode": "128k"}):
//      applies it (a changed KV precision restarts the LLM engine, a changed
//      mode alone switches it, both through the queue), runs every selected
//      case in a fresh chat of that mode marked with the run
//      (chats.eval_run_id), and scores the final answer; cases whose
//      min_ctx exceeds the mode are skipped and listed;
//   4. restores the settings it changed and writes the summary.
//
// Results record the engine build, the persona version (and all prompt
// versions in config), the context mode and the global KV storage the
// engine reported.

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "common/json.h"
#include "config/config.h"
#include "db/pg.h"
#include "eval/eval_set.h"
#include "eval/scoring.h"

namespace doli::server {
struct Serving;
namespace rag {
class IngestWorker;
}
}  // namespace doli::server

namespace doli::server::eval {

struct RunRequest {
  std::vector<std::string> categories;  // empty: all
  std::vector<std::string> cases;       // empty: every case of the categories
  std::vector<json::Value> configs;     // each {kv_precision?, context_mode?}; empty: one, the current settings
  json::Value to_json() const;
};

// Parses {categories?, cases?, configs?}; throws std::invalid_argument.
// Configurations are checked against the served model's modes and KV precisions.
RunRequest parse_request(const json::Value& body, const EvalSet& set,
                         const ModelProfile& model = builtin_profiles().front());

// Pass rates and means over the results of one configuration.
struct CaseResult {
  std::string category;
  bool passed = false;
  double citation_precision = -1;
  bool has_cites_check = false, cited_expected = false;
  std::int64_t tool_calls = 0, tool_errors = 0, grammar_violations = 0;
  double ttft_ms = -1, decode_tps = -1;
};
json::Value summarize(const std::vector<CaseResult>& results);

class EvalRunner {
 public:
  EvalRunner(Serving& s, std::string conninfo, rag::IngestWorker* ingest, const EvalSet* set = nullptr);
  ~EvalRunner();
  EvalRunner(const EvalRunner&) = delete;
  EvalRunner& operator=(const EvalRunner&) = delete;

  // Starts a run; returns its id. Throws std::runtime_error when one is
  // already running.
  std::int64_t start(const RunRequest& r);
  // Cancels the current run (no-op when none). The run ends as cancelled
  // after the case in progress is cancelled.
  void cancel();
  // Cancels and joins (server shutdown).
  void stop();
  // {running, run_id, config, case, done, total}
  json::Value status() const;
  // Until no run is active (tests).
  bool wait_idle(std::chrono::milliseconds timeout);

  // Runs left 'running' by a server that stopped mid-run become 'failed'.
  static void fail_stale(db::PgConnection& c);

  const EvalSet& set() const { return set_; }

 private:
  void run(std::int64_t id, RunRequest r);
  std::int64_t sync(db::PgConnection& c);  // cases and project; returns the project id
  bool wait_indexed(db::PgConnection& c, std::int64_t project, std::string& error);
  bool apply_config(const json::Value& config, std::string& error);
  struct CaseRun;
  CaseRun run_case(db::PgConnection& c, std::int64_t run_id, std::int64_t project, const EvalCase& e);
  bool cancelled() const { return cancel_.load(); }

  Serving& s_;
  const std::string conninfo_;
  rag::IngestWorker* ingest_;
  const EvalSet& set_;

  mutable std::mutex mu_;
  std::condition_variable idle_cv_;
  std::thread thread_;
  bool running_ = false;
  std::atomic<bool> cancel_{false};
  std::int64_t run_id_ = 0, current_job_ = 0;
  int config_index_ = 0, done_ = 0, total_ = 0;
  std::string current_case_;
};

}  // namespace doli::server::eval
