#pragma once
// One engine `generate` with structured events (qwen4_spec 9.2), and the
// run record it leaves in the database. Shared by chat turns and the
// OpenAI-compatible endpoint (qwen4_spec 9.3).

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>

#include "chat/structured.h"
#include "common/json.h"
#include "db/pg.h"
#include "gen/serving.h"
#include "supervisor/engine_client.h"

namespace doli::server {

std::int32_t random_seed();

struct GenOutcome {
  json::Value done, error;  // exactly one is set
  double ttft_ms = -1;
  std::int64_t prompt_tokens = 0;
};

// Runs one generate to its end, feeding the parser; checks `cancelled`
// every 20 ms. `started` gets the engine's `started` event, `first_token`
// is called on the first delta; both may be empty.
GenOutcome run_generate(const std::shared_ptr<EngineClient>& client, json::Value gen, StructuredOutput& parser,
                        const std::function<bool()>& cancelled, const std::function<void(const json::Value&)>& started,
                        const std::function<void()>& first_token, std::chrono::steady_clock::time_point t_start);

struct RunRecord {
  std::string kind = "chat";
  std::string source = "web";  // web (Doli's own interface) or api (/v1/chat/completions)
  std::int64_t turn_of = 0;
  int round = 0;
  std::optional<std::int64_t> session_of;  // api runs: the session's first run (0008)
  std::optional<std::int64_t> prompt_version_id;
  json::Value prompt_versions = json::Object{};
  std::optional<std::string> engine_run_id, trace_path;
  std::string engine_build, plan_id, mode, stop_reason;
  std::int64_t seed = 0, prompt_tokens = 0, output_tokens = 0, reused = 0;
  json::Value sampler = json::Object{}, timings = json::Object{};
  std::optional<std::string> effort, error;
  std::string model_id;  // the profile that produced it
};

// Inserts the run; `chat` is empty for API runs, which belong to no chat.
std::int64_t insert_run(db::PgConnection& db, std::optional<std::int64_t> chat, const RunRecord& r);

// The engine run record and trace of a `done`.
void engine_record(const json::Value& done, const std::string& runs_dir, RunRecord& r);

}  // namespace doli::server
