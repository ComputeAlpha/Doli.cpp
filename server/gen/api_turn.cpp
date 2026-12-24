#include "gen/api_turn.h"

#include <atomic>
#include <chrono>

#include "common/log.h"
#include "db/pg.h"
#include "gen/generate.h"
#include "gen/model_info.h"
#include "gen/worker_db.h"
#include "store/settings.h"
#include "supervisor/engine_client.h"
#include "telemetry/aggregator.h"

namespace doli::server {

namespace {

using Clock = std::chrono::steady_clock;

json::Value obj(std::initializer_list<std::pair<const char*, json::Value>> kv) {
  json::Value v = json::Object{};
  for (const auto& [k, x] : kv) v.set(k, x);
  return v;
}

// Shared by all requests of this server (see ReasoningMemo).
openai::ReasoningMemo& reasoning_memo() {
  static openai::ReasoningMemo memo;
  return memo;
}

// Agent sessions (migration 0008), shared the same way.
openai::SessionIndex& sessions() {
  static openai::SessionIndex index;
  return index;
}

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

json::Value error_body(const std::string& message, const std::string& type, const std::string& code) {
  return obj({{"error", obj({{"message", message}, {"type", type}, {"param", json::Value()}, {"code", code}})}});
}

std::string hex_id() {
  static const char* k = "0123456789abcdef";
  std::string s = "chatcmpl-";
  auto x = static_cast<std::uint64_t>(random_seed()) << 31 ^ static_cast<std::uint64_t>(random_seed());
  for (int i = 0; i < 16; ++i, x >>= 4) s += k[x & 15];
  return s;
}

}  // namespace

ApiTurnJob::ApiTurnJob(Serving& s, openai::ChatRequest req, json::Value images, std::int64_t image_tokens,
                       std::shared_ptr<ApiOutput> out)
    : s_(s), req_(std::move(req)), images_(std::move(images)), image_tokens_(image_tokens), out_(std::move(out)) {}

json::Value ApiTurnJob::describe() const {
  return obj({{"source", "api"}, {"stream", req_.stream}, {"messages", static_cast<std::int64_t>(req_.messages.size())}});
}

void ApiTurnJob::dropped() {
  out_->fail(503, error_body("the request was cancelled before it ran", "server_error", "cancelled"));
  out_->end();
}

void ApiTurnJob::run() {
  try {
    run_request();
  } catch (const EngineError& e) {
    log::warn("api: {}", e.what());
    out_->fail(503, error_body(e.what(), "server_error", e.code()));
    out_->end();
  } catch (const std::exception& e) {
    log::error("api: {}", e.what());
    out_->fail(500, error_body(e.what(), "server_error", "internal"));
    out_->end();
  }
}

void ApiTurnJob::run_request() {
  const auto t_start = Clock::now();
  const double server_queue_ms = queue_ms();
  auto st = wait_for_llm(s_, std::chrono::minutes(3), [this] { return cancelled(); }, nullptr);
  if (!st) {
    dropped();
    return;
  }
  const json::Value settings = s_.settings->get();
  const json::Value& api = settings.at("api");

  // Agent clients run the model's API mode (Q4 decision 1: Qwen4 1m). The
  // engine switches up when it holds less, never down (a chat in 256k runs
  // fine in 1m). A mode this engine lacks (1m on the CPU) falls back to its largest.
  std::string want = api.at("context_mode").as_string();
  if (!st->model->has_mode(want) && !st->model->modes.empty()) want = st->model->modes.back().name;
  if (st->model->ctx_of(want) > st->model->ctx_of(st->mode)) {
    log::info("api: switching the context mode {} -> {}", st->mode, want);
    st->client->call(obj({{"type", "set_mode"}, {"mode", want}}), std::chrono::minutes(5));
    s_.tokens.clear();
    // settings context_mode stays: it is the chats' default (Q4 decision 1:
    // chats 256k, agents 1m). An engine restart starts in it; the next agent
    // request switches up again.
    st = wait_for_llm(s_, std::chrono::seconds(30), [this] { return cancelled(); }, nullptr);
    if (!st) {
      dropped();
      return;
    }
  }

  // The request onto the engine: the model's effort, the settings' sampler
  // with the request's values over it, and an output cap.
  json::Value effort = req_.effort.is_null() ? api.at("reasoning_effort") : st->model->effort(req_.effort);
  json::Value sampling = settings.at("sampler");
  for (const auto& [k, v] : req_.sampling.as_object()) sampling.set(k, v);
  if (!sampling.find("seed")) sampling.set("seed", static_cast<std::int64_t>(random_seed()));
  std::int64_t max_tokens = req_.max_tokens ? *req_.max_tokens : api.at("max_tokens").as_int();
  if (st->max_ctx > 0) max_tokens = std::min(max_tokens, st->max_ctx);

  const auto session = sessions().find(req_.messages);
  int round = 1;
  for (const auto& m : req_.messages.as_array())
    if (const auto* r = m.find("role"); r && r->is_string() && r->as_string() == "assistant") ++round;
  if (const int n = reasoning_memo().restore(req_.messages); n > 0)
    log::debug("api: restored the reasoning of {} earlier answers", n);
  json::Value gen = obj({{"type", "generate"},
                         {"messages", req_.messages},
                         {"sampling", sampling},
                         {"max_tokens", max_tokens},
                         {"reuse_prefix", true}});
  if (!effort.is_null()) gen.set("reasoning_effort", effort);
  if (!req_.tools.is_null()) gen.set("tools", req_.tools);
  if (images_.is_array() && images_.size() > 0) gen.set("images", images_);
  if (req_.tool_choice != "auto" && req_.tool_choice != "none")
    log::info("api: tool_choice {} runs as auto (the grammar cannot force a call)", req_.tool_choice);

  const auto created = static_cast<std::int64_t>(std::time(nullptr));
  const std::string model_name = req_.model.empty() ? st->model->id : req_.model;
  openai::CompletionBuilder builder(hex_id(), created, model_name, req_.stop);
  std::atomic<bool> client_gone{false};
  auto send = [&](const std::vector<json::Value>& chunks) {
    if (!req_.stream) return;
    for (const auto& c : chunks)
      if (!out_->chunk(c)) client_gone = true;
  };
  StructuredOutput parser(
      {
          .reasoning = [&](const std::string& x) { send(builder.reasoning(x)); },
          .answer = [&](const std::string& x) { send(builder.text(x)); },
          .tool_call = [&](const ToolCall& c) { send(builder.tool_call(c)); },
      },
      "call_" + std::to_string(id()) + "_");
  const auto o = run_generate(
      st->client, gen, parser, [&] { return cancelled() || client_gone.load() || builder.stopped(); }, nullptr,
      nullptr, t_start);

  // --- Outcome ------------------------------------------------------------------------
  std::string stop_reason = "error", err_code, err_message;
  if (!o.done.is_null()) {
    stop_reason = o.done.at("stop_reason").as_string();
    // A text stop sequence cancelled the run: to the client it stopped.
    if (stop_reason == "cancelled" && builder.stopped()) stop_reason = "stop";
  } else {
    err_code = o.error.is_null() ? std::string(kErrDisconnected) : o.error.at("code").as_string();
    err_message = o.error.is_null() ? std::string("the engine stream ended") : o.error.at("message").as_string();
  }

  // The run record: source api, no chat.
  json::Value timings = o.done.is_null() ? json::Value(json::Object{}) : o.done.at("timings");
  timings.set("server_queue_ms", server_queue_ms);
  timings.set("ttft_ms", o.ttft_ms);
  timings.set("total_ms", ms_since(t_start) + server_queue_ms);
  if (!o.done.is_null()) {
    if (const auto* sp = o.done.find("speculative")) timings.set("speculative", *sp);
    if (const auto* gv = o.done.find("grammar_violations")) timings.set("grammar_violations", *gv);
    if (const auto* rf = o.done.find("reused_from")) timings.set("reused_from", *rf);
  }
  if (image_tokens_ > 0) timings.set("image_tokens", image_tokens_);
  const json::Value usage = openai::usage_json(o.done);
  timings.set("reasoning_tokens", usage.at("completion_tokens_details").at("reasoning_tokens"));
  RunRecord rr;
  rr.source = "api";
  rr.session_of = session;
  rr.round = round;
  rr.engine_build = st->engine_build;
  rr.plan_id = st->plan_id;
  rr.mode = st->mode;
  rr.stop_reason = stop_reason;
  rr.seed = sampling.at("seed").as_int();
  rr.sampler = sampling;
  rr.prompt_tokens = !o.done.is_null() ? o.done.at("prompt_tokens").as_int() : o.prompt_tokens;
  rr.output_tokens = !o.done.is_null() ? static_cast<std::int64_t>(o.done.at("output").size()) : 0;
  rr.reused = !o.done.is_null() && o.done.find("reused_tokens") ? o.done.at("reused_tokens").as_int() : 0;
  rr.timings = timings;
  if (effort.is_string()) rr.effort = effort.as_string();
  else if (effort.is_number()) rr.effort = json::format_double(effort.as_double());
  if (!err_code.empty()) rr.error = err_code + ": " + err_message;
  rr.model_id = st->model->id;
  engine_record(o.done, s_.config.engines.runs_dir, rr);
  try {
    auto& db = worker_db(s_.config.db_conninfo);
    const auto run_id = insert_run(db, std::nullopt, rr);
    sessions().remember(builder.key(), session.value_or(run_id));
    if (rr.trace_path && s_.aggregator) s_.aggregator->enqueue(run_id, *rr.trace_path, parser.classes());
  } catch (const std::exception& e) {
    log::error("api: recording the run: {}", e.what());  // the client still gets its answer
  }
  log::info("api: {} prompt tokens ({} reused), {} out, stop {}, {:.0f} ms", rr.prompt_tokens, rr.reused,
            rr.output_tokens, stop_reason, ms_since(t_start));

  if (!err_code.empty()) {
    out_->fail(503, error_body(err_message, "server_error", err_code));
    out_->end();
    return;
  }
  if (req_.stream) {
    send(builder.finish(stop_reason, usage, req_.include_usage));
  } else {
    out_->complete(builder.completion(stop_reason, usage));
  }
  reasoning_memo().remember(builder.key(), builder.reasoning_text());
  out_->end();
}

}  // namespace doli::server
