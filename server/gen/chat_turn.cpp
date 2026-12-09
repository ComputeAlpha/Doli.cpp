#include "gen/chat_turn.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <random>

#include "chat/images.h"
#include "chat/output_parser.h"
#include "common/log.h"
#include "db/pg.h"
#include "gen/worker_db.h"
#include "store/settings.h"
#include "supervisor/supervisor.h"
#include "telemetry/aggregator.h"

namespace doli::server {

namespace {

using Clock = std::chrono::steady_clock;
using Params = std::vector<std::optional<std::string>>;

constexpr const char* kCloseTurn = "<|end_message|><|content_model_end_sampling|>";
constexpr std::int64_t kMinOutputTokens = 256;  // below this, a turn is refused rather than clamped

double ms_since(Clock::time_point t) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

json::Value obj(std::initializer_list<std::pair<const char*, json::Value>> kv) {
  json::Value v = json::Object{};
  for (const auto& [k, x] : kv) v.set(k, x);
  return v;
}

std::vector<std::int32_t> ids(const json::Value& arr) {
  std::vector<std::int32_t> out;
  out.reserve(arr.size());
  for (const auto& v : arr.as_array()) out.push_back(static_cast<std::int32_t>(v.as_int()));
  return out;
}

json::Value id_array(const std::vector<std::int32_t>& v) {
  json::Array a;
  a.reserve(v.size());
  for (auto x : v) a.emplace_back(static_cast<std::int64_t>(x));
  return json::Value(std::move(a));
}

// Effort stored as text ("low", "0.5") to the template's value.
json::Value parse_effort(const std::string& s) {
  if (s.empty()) return json::Value();
  if ((s[0] >= '0' && s[0] <= '9') || s[0] == '.') {
    try {
      return std::stod(s);
    } catch (...) {
    }
  }
  return s;
}

std::string effort_key(const json::Value& e) {
  return e.is_null() ? std::string("default") : json::dump(e);
}

struct HistoryMessage {
  std::int64_t id = 0;
  std::string role, content, status;
  std::optional<std::string> reasoning;
  json::Value tool_calls;  // stored array or null
  int images = 0;          // image parts (user messages)
};

// One message in the template's input shape (chat_template.h).
json::Value template_message(const HistoryMessage& m) {
  json::Value v = json::Object{};
  v.set("role", m.role);
  if (m.images > 0) {
    json::Value parts = json::Array{};
    for (int i = 0; i < m.images; ++i) parts.push_back(obj({{"type", "image"}}));
    if (!m.content.empty()) parts.push_back(obj({{"type", "text"}, {"text", m.content}}));
    v.set("content", parts);
  } else {
    v.set("content", m.content);
  }
  if (m.role == "assistant") {
    if (m.reasoning && !m.reasoning->empty()) v.set("reasoning_content", *m.reasoning);
    if (m.tool_calls.is_array()) {
      json::Value calls = json::Array{};
      for (const auto& c : m.tool_calls.as_array()) {
        const json::Value* args = c.find("arguments");
        if (!args || !args->is_object()) continue;  // malformed calls are not replayed to the model
        json::Value fn = obj({{"name", c.at("name")}, {"arguments", *args}});
        json::Value call = obj({{"function", fn}});
        if (const auto* id = c.find("id")) call.set("id", *id);
        calls.push_back(call);
      }
      if (calls.size() > 0) v.set("tool_calls", calls);
    }
  }
  return v;
}

std::int32_t random_seed() {
  static std::mt19937 rng{std::random_device{}()};
  static std::mutex mu;
  std::lock_guard lock(mu);
  return static_cast<std::int32_t>(rng() & 0x7FFFFFFF);
}

}  // namespace

struct ChatTurnJob::Prompt {
  std::vector<std::int32_t> tokens;
  json::Value images = json::Array{};
  std::int64_t image_tokens = 0;
  int image_count = 0;
  bool from_cache = false;
  double render_ms = 0;
};

ChatTurnJob::ChatTurnJob(Serving& s, TurnRequest req, std::shared_ptr<EventStream> out)
    : s_(s), req_(std::move(req)), out_(std::move(out)) {}

ChatTurnJob::~ChatTurnJob() { release(); }

json::Value ChatTurnJob::describe() const {
  return obj({{"chat_id", req_.chat_id}, {"user_message_id", req_.user_message_id}});
}

void ChatTurnJob::release() {
  std::lock_guard lock(release_mu_);
  if (released_) return;
  released_ = true;
  s_.busy.release(req_.chat_id);
}

bool ChatTurnJob::emit(const std::string& event, const json::Value& data) {
  if (out_->send(event, data)) return true;
  if (!cancelled()) log::info("chat {}: client went away; cancelling job {}", req_.chat_id, id());
  cancel();
  return false;
}

void ChatTurnJob::queued(int position, int waiting) {
  if (position == last_position_) return;
  last_position_ = position;
  if (!out_->send("queue", obj({{"job_id", id()}, {"position", position}, {"waiting", waiting}}))) {
    cancelled_ = true;  // dropped by the worker when its turn comes
  }
}

void ChatTurnJob::dropped() {
  out_->send("done", obj({{"job_id", id()},
                          {"user_message_id", req_.user_message_id},
                          {"message_id", json::Value()},
                          {"run_id", json::Value()},
                          {"stop_reason", "cancelled"}}));
  out_->close();
  release();
}

void ChatTurnJob::fail(const std::string& code, const std::string& message, std::int64_t message_id) {
  json::Value e = obj({{"code", code}, {"message", message}, {"job_id", id()}});
  e.set("user_message_id", req_.user_message_id);
  e.set("message_id", message_id > 0 ? json::Value(message_id) : json::Value());
  out_->send("error", e);
  out_->close();
}

void ChatTurnJob::run() {
  try {
    run_turn();
  } catch (const EngineError& e) {
    log::warn("chat {}: {}", req_.chat_id, e.what());
    fail(e.code(), e.what());
  } catch (const db::PgError& e) {
    log::error("chat {}: database: {}", req_.chat_id, e.what());
    fail("database", e.what());
  } catch (const std::exception& e) {
    log::error("chat {}: {}", req_.chat_id, e.what());
    fail("internal", e.what());
  }
  release();
}

void ChatTurnJob::run_turn() {
  const auto t_start = Clock::now();
  const double server_queue_ms = queue_ms();
  auto& db = worker_db(s_.config.db_conninfo);
  const json::Value settings = s_.settings->get();

  // --- Chat and history ----------------------------------------------------------
  const auto chat = db.exec("SELECT project_id IS NOT NULL, context_mode, coalesce(reasoning_effort, '') "
                            "FROM chats WHERE id = $1",
                            Params{std::to_string(req_.chat_id)});
  if (chat.rows() == 0) {
    fail("not_found", "the chat was deleted");
    return;
  }
  const bool project_chat = chat.at(0, 0) == "t";
  const std::string chat_mode = chat.at(0, 1);
  json::Value effort = req_.reasoning_effort;
  if (effort.is_null()) effort = parse_effort(chat.at(0, 2));
  if (effort.is_null()) effort = settings.at("reasoning_effort").at(project_chat ? "project" : "adhoc");

  std::vector<HistoryMessage> history;
  {
    const auto r = db.exec(
        "SELECT m.id, m.role, m.content, m.reasoning, m.tool_calls::text, m.status, "
        "(SELECT count(*) FROM images i WHERE i.message_id = m.id) "
        "FROM messages m WHERE m.chat_id = $1 AND m.id <= $2 AND NOT m.pinned ORDER BY m.id",
        Params{std::to_string(req_.chat_id), std::to_string(req_.user_message_id)});
    for (int i = 0; i < r.rows(); ++i) {
      HistoryMessage m;
      m.id = std::stoll(r.at(i, 0));
      m.role = r.at(i, 1);
      m.content = r.at(i, 2);
      m.reasoning = r.get(i, 3);
      if (const auto tc = r.get(i, 4)) m.tool_calls = json::parse(*tc);
      m.status = r.at(i, 5);
      m.images = std::stoi(r.at(i, 6));
      history.push_back(std::move(m));
    }
  }
  if (history.empty() || history.back().id != req_.user_message_id) {
    fail("not_found", "the user message was deleted");
    return;
  }
  std::optional<std::int64_t> prompt_version;
  json::Value system;
  {
    const auto r = db.exec("SELECT id, body FROM prompt_versions WHERE name = 'persona' AND active");
    if (r.rows() > 0) {
      prompt_version = std::stoll(r.at(0, 0));
      system = obj({{"role", "system"}, {"content", r.at(0, 1)}});
    }
  }

  // --- Engine --------------------------------------------------------------------
  auto st = wait_for_llm(
      s_, s_.config.engines.llm.startup_timeout + std::chrono::seconds(10), [this] { return cancelled(); },
      [this](const json::Value& w) {
        json::Value v = w;
        v.set("state", "waiting_for_engine");
        emit("status", v);
      });
  if (!st) {
    dropped();
    return;
  }
  // A chat that needs a larger context than the engine holds switches it up
  // (32k chats run fine in 64k; switching down would only cost a reload).
  auto rank = [](const std::string& m) { return m == "32k" ? 0 : m == "64k" ? 1 : m == "128k" ? 2 : -1; };
  if (rank(chat_mode) > rank(st->mode)) {
    emit("status", obj({{"state", "switching_mode"}, {"from", st->mode}, {"to", chat_mode}}));
    st->client->call(obj({{"type", "set_mode"}, {"mode", chat_mode}}), std::chrono::minutes(5));
    s_.tokens.clear();
    s_.settings->update(obj({{"context_mode", chat_mode}}));
    st = wait_for_llm(s_, std::chrono::seconds(30), [this] { return cancelled(); }, nullptr);
    if (!st) {
      dropped();
      return;
    }
  }
  auto& client = *st->client;

  // --- Prompt ---------------------------------------------------------------------
  emit("status", obj({{"state", "prompt"}}));
  const auto t_prompt = Clock::now();
  Prompt prompt;
  json::Value msgs = json::Array{};
  if (!system.is_null()) msgs.push_back(system);
  for (std::size_t i = 0; i + 1 < history.size(); ++i) msgs.push_back(template_message(history[i]));
  const json::Value new_msg = template_message(history.back());
  const std::string prefix_key =
      std::to_string(prompt_version.value_or(0)) + "|" + effort_key(effort) + "|" + st->mode;

  auto render = [&](const json::Value& m) {
    return client.call(obj({{"type", "render"}, {"messages", m}, {"reasoning_effort", effort}}),
                       std::chrono::seconds(30));
  };
  const auto cached = s_.tokens.get(req_.chat_id);
  if (cached && cached->prefix_key == prefix_key && history.size() >= 2 &&
      cached->last_message_id == history[history.size() - 2].id &&
      cached->message_count == history.size() - 1) {
    // Prefix reuse: what the engine saw last turn, plus the new user turn.
    const std::string before = render(msgs).at("text").as_string();
    json::Value all = msgs;
    all.push_back(new_msg);
    const std::string after = render(all).at("text").as_string();
    if (after.compare(0, before.size(), before) == 0) {
      const auto suffix = ids(client
                                  .call(obj({{"type", "tokenize"}, {"text", after.substr(before.size())},
                                             {"special", true}}),
                                        std::chrono::seconds(30))
                                  .at("tokens"));
      prompt.tokens = cached->tokens;
      prompt.tokens.insert(prompt.tokens.end(), suffix.begin(), suffix.end());
      prompt.from_cache = true;
    }
  }
  if (!prompt.from_cache) {
    json::Value all = msgs;
    all.push_back(new_msg);
    prompt.tokens = ids(render(all).at("tokens"));
  }
  prompt.render_ms = ms_since(t_prompt);

  // Images of the whole chat, in order (one per placeholder).
  {
    const auto r = db.exec(
        "SELECT i.id, i.width, i.height, i.tokens FROM images i JOIN messages m ON m.id = i.message_id "
        "WHERE m.chat_id = $1 AND m.id <= $2 AND NOT m.pinned ORDER BY m.id, i.ordinal",
        Params{std::to_string(req_.chat_id), std::to_string(req_.user_message_id)});
    if (r.rows() > 0 && !st->vision) {
      fail("vision_unavailable", "the engine runs without the vision tower; images cannot be read");
      return;
    }
    for (int i = 0; i < r.rows(); ++i) {
      const std::int64_t image_id = std::stoll(r.at(i, 0));
      const int w = std::stoi(r.at(i, 1)), h = std::stoi(r.at(i, 2));
      auto img = s_.images.get(image_id);
      if (!img) {
        const auto d = db.exec("SELECT encode(data, 'base64') FROM images WHERE id = $1",
                               Params{std::to_string(image_id)});
        if (d.rows() == 0) throw std::runtime_error("image " + std::to_string(image_id) + " vanished");
        RgbImage rgb = decode_image(base64_decode(d.at(0, 0)));
        rgb = resize_image(rgb, w, h);
        auto v = std::make_shared<const json::Value>(engine_image_json(rgb));
        s_.images.put(image_id, v, rgb.rgb.size() * 4 / 3);
        img = v;
      }
      prompt.images.push_back(*img);
      prompt.image_tokens += std::stoll(r.at(i, 3));
      ++prompt.image_count;
    }
  }

  // --- Budget ---------------------------------------------------------------------
  const std::int64_t prompt_len =
      static_cast<std::int64_t>(prompt.tokens.size()) - prompt.image_count + prompt.image_tokens;
  std::int64_t max_tokens = req_.max_tokens ? *req_.max_tokens : settings.at("max_tokens").as_int();
  bool clamped = false;
  if (st->max_ctx > 0 && prompt_len + max_tokens > st->max_ctx) {
    const std::int64_t room = st->max_ctx - prompt_len;
    if (room < kMinOutputTokens) {
      fail("context_overflow", "the conversation needs " + std::to_string(prompt_len) + " tokens; the " +
                                   st->mode + " context holds " + std::to_string(st->max_ctx) +
                                   ". Start a new chat or switch the chat to a larger context mode.");
      return;
    }
    max_tokens = room;
    clamped = true;
  }

  // --- Generate -------------------------------------------------------------------
  json::Value sampling = settings::sampling(settings, req_.sampling.is_null() ? nullptr : &req_.sampling);
  if (!sampling.find("seed")) sampling.set("seed", static_cast<std::int64_t>(random_seed()));
  json::Value gen = obj({{"type", "generate"},
                         {"prompt", id_array(prompt.tokens)},
                         {"sampling", sampling},
                         {"max_tokens", max_tokens},
                         {"reuse_prefix", true}});
  if (prompt.image_count > 0) gen.set("images", prompt.images);

  OutputParser parser({
      .reasoning = [this](const std::string& t) { emit("reasoning", obj({{"text", t}})); },
      .answer = [this](const std::string& t) { emit("token", obj({{"text", t}})); },
      .tool_call = [this](const ToolCall& c) { emit("tool_call", c.to_json()); },
  });
  EngineStream es(st->client);
  es.start(gen);
  json::Value done, error;
  bool first = true;
  double ttft_ms = -1;
  std::int64_t engine_prompt_tokens = prompt_len;
  for (;;) {
    if (cancelled()) es.cancel();
    auto m = es.next(std::chrono::milliseconds(20));
    if (!m) {
      if (es.finished()) break;
      continue;
    }
    const std::string& type = m->at("type").as_string();
    if (type == "started") {
      if (const auto* p = m->find("prompt_tokens"); p && p->is_number()) engine_prompt_tokens = p->as_int();
      json::Value v = obj({{"state", "prefill"}, {"prompt_tokens", engine_prompt_tokens}});
      if (prompt.image_count > 0) v.set("image_tokens", prompt.image_tokens);
      emit("status", v);
    } else if (type == "token") {
      if (first) {
        first = false;
        ttft_ms = ms_since(t_start);
        emit("status", obj({{"state", "generating"}, {"ttft_ms", ttft_ms}}));
      }
      parser.feed(static_cast<std::int32_t>(m->at("token").as_int()), m->at("text").as_string());
    } else if (type == "done") {
      done = *m;
      break;
    } else if (type == "error") {
      error = *m;
      break;
    }
  }

  // --- Outcome --------------------------------------------------------------------
  std::string stop_reason, status = "complete", err_code, err_message;
  std::vector<std::int32_t> output;
  if (!done.is_null()) {
    parser.finish(done.at("text_tail").as_string());
    stop_reason = done.at("stop_reason").as_string();
    output = ids(done.at("output"));
    if (stop_reason == "cancelled") status = "cancelled";
  } else {
    parser.finish();
    status = "error";
    stop_reason = "error";
    err_code = error.is_null() ? std::string(kErrDisconnected) : error.at("code").as_string();
    err_message = error.is_null() ? std::string("the engine stream ended") : error.at("message").as_string();
  }
  emit("status", obj({{"state", "saving"}}));

  json::Value timings = done.is_null() ? json::Value(json::Object{}) : done.at("timings");
  timings.set("server_queue_ms", server_queue_ms);
  timings.set("render_ms", prompt.render_ms);
  timings.set("ttft_ms", ttft_ms);
  timings.set("total_ms", ms_since(t_start) + server_queue_ms);
  if (!done.is_null()) {
    if (const auto* sp = done.find("speculative")) timings.set("speculative", *sp);
    if (const auto* gv = done.find("grammar_violations")) timings.set("grammar_violations", *gv);
  }
  std::optional<std::string> engine_run_id, trace_path;
  if (const auto* rid = done.is_null() ? nullptr : done.find("run_id"); rid && rid->is_string()) {
    engine_run_id = rid->as_string();
    const auto p = std::filesystem::path(s_.config.engines.runs_dir) / rid->as_string() / "frames.trace";
    if (std::filesystem::exists(p)) trace_path = p.string();
  }
  const std::int64_t reused = done.is_null() ? 0 : done.at("reused_tokens").as_int();
  json::Value calls = json::Array{};
  for (const auto& c : parser.tool_calls()) calls.push_back(c.to_json());
  std::int64_t reasoning_tokens = 0, answer_tokens = 0, tool_tokens = 0;
  for (const auto c : parser.classes()) {
    reasoning_tokens += c == TokenClass::kReasoning;
    answer_tokens += c == TokenClass::kAnswer;
    tool_tokens += c == TokenClass::kToolCall;
  }

  std::int64_t run_id = 0, message_id = 0;
  db.exec("BEGIN");
  try {
    const auto r = db.exec(
        "INSERT INTO runs (chat_id, prompt_version_id, engine_run_id, engine_build, seed, sampler, plan_id, "
        "context_mode, stop_reason, prompt_tokens, output_tokens, timings, trace_path, kind, reused_tokens, "
        "reasoning_effort, error) VALUES ($1, $2, $3, $4, $5, $6::jsonb, $7, $8, $9, $10, $11, $12::jsonb, $13, "
        "'chat', $14, $15, $16) RETURNING id",
        Params{std::to_string(req_.chat_id),
               prompt_version ? std::optional<std::string>(std::to_string(*prompt_version)) : std::nullopt,
               engine_run_id, st->engine_build, std::to_string(sampling.at("seed").as_int()),
               json::dump(sampling), st->plan_id, st->mode, stop_reason, std::to_string(engine_prompt_tokens),
               std::to_string(output.size()), json::dump(timings), trace_path, std::to_string(reused),
               effort.is_null() ? std::nullopt : std::optional<std::string>(effort.is_string() ? effort.as_string() : json::dump(effort)),
               err_message.empty() ? std::nullopt : std::optional<std::string>(err_code + ": " + err_message)});
    run_id = std::stoll(r.at(0, 0));
    const auto m = db.exec(
        "INSERT INTO messages (chat_id, role, content, reasoning, tool_calls, status, error, run_id) "
        "VALUES ($1, 'assistant', $2, $3, $4::jsonb, $5, $6, $7) RETURNING id",
        Params{std::to_string(req_.chat_id), parser.answer(),
               parser.reasoning().empty() ? std::nullopt : std::optional<std::string>(parser.reasoning()),
               calls.size() > 0 ? std::optional<std::string>(json::dump(calls)) : std::nullopt, status,
               err_message.empty() ? std::nullopt : std::optional<std::string>(err_message),
               std::to_string(run_id)});
    message_id = std::stoll(m.at(0, 0));
    db.exec("UPDATE chats SET updated_at = now() WHERE id = $1", Params{std::to_string(req_.chat_id)});
    db.exec("COMMIT");
  } catch (const db::PgError& e) {
    try {
      db.exec("ROLLBACK");
    } catch (...) {
    }
    if (e.sqlstate() == "23503") {  // foreign key: the chat was deleted meanwhile
      fail("not_found", "the chat was deleted during generation");
      return;
    }
    throw;
  }

  // The conversation as the engine holds it, for the next turn's prefix.
  if (status == "error") {
    s_.tokens.erase(req_.chat_id);
  } else {
    CachedConversation cc;
    cc.tokens = prompt.tokens;
    cc.tokens.insert(cc.tokens.end(), output.begin(), output.end());
    if (stop_reason != "stop") {
      try {
        const auto close = ids(client.call(obj({{"type", "tokenize"}, {"text", kCloseTurn}, {"special", true}}),
                                           std::chrono::seconds(10))
                                   .at("tokens"));
        cc.tokens.insert(cc.tokens.end(), close.begin(), close.end());
      } catch (const EngineError&) {
        cc.tokens.clear();
      }
    }
    cc.last_message_id = message_id;
    cc.message_count = history.size() + 1;
    cc.prefix_key = prefix_key;
    if (cc.tokens.empty()) s_.tokens.erase(req_.chat_id);
    else s_.tokens.put(req_.chat_id, std::move(cc));
  }
  if (trace_path && s_.aggregator) s_.aggregator->enqueue(run_id, *trace_path, parser.classes());

  json::Value stats = obj({{"prompt_tokens", engine_prompt_tokens},
                           {"reused_tokens", reused},
                           {"prompt_from_cache", prompt.from_cache},
                           {"output_tokens", static_cast<std::int64_t>(output.size())},
                           {"reasoning_tokens", reasoning_tokens},
                           {"answer_tokens", answer_tokens},
                           {"tool_call_tokens", tool_tokens},
                           {"max_tokens", max_tokens},
                           {"max_tokens_clamped", clamped},
                           {"context_mode", st->mode},
                           {"max_ctx", st->max_ctx},
                           {"timings", timings}});
  if (prompt.image_count > 0) {
    stats.set("images", obj({{"count", prompt.image_count}, {"tokens", prompt.image_tokens}}));
  }
  emit("stats", stats);
  if (status == "error") {
    fail(err_code, err_message, message_id);
    return;
  }
  out_->send("done", obj({{"job_id", id()},
                          {"user_message_id", req_.user_message_id},
                          {"message_id", message_id},
                          {"run_id", run_id},
                          {"stop_reason", stop_reason}}));
  out_->close();
}

}  // namespace doli::server
