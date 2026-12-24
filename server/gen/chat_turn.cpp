#include "gen/chat_turn.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <filesystem>
#include <random>

#include "agent/policy.h"
#include "agent/schema.h"
#include "agent/tables.h"
#include "agent/tools.h"
#include "agent/web.h"
#include "chat/images.h"
#include "chat/structured.h"
#include "common/log.h"
#include "db/pg.h"
#include "gen/worker_db.h"
#include "rag/aux.h"
#include "rag/doc_tools.h"
#include "rag/retrieval.h"
#include "store/settings.h"
#include "supervisor/supervisor.h"
#include "telemetry/aggregator.h"

namespace doli::server {

namespace {

using Clock = std::chrono::steady_clock;
using Params = std::vector<std::optional<std::string>>;

constexpr std::int64_t kMinOutputTokens = 256;  // below this, a turn is refused rather than clamped
constexpr const char* kSummaryHeading = "Summary of the earlier conversation:\n";

double ms_since(Clock::time_point t) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

json::Value obj(std::initializer_list<std::pair<const char*, json::Value>> kv) {
  json::Value v = json::Object{};
  for (const auto& [k, x] : kv) v.set(k, x);
  return v;
}

std::optional<std::string> opt(const std::string& s) {
  return s.empty() ? std::nullopt : std::optional<std::string>(s);
}
std::optional<std::string> opt_id(std::int64_t id) {
  return id > 0 ? std::optional<std::string>(std::to_string(id)) : std::nullopt;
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

std::string effort_text(const json::Value& e) { return e.is_string() ? e.as_string() : json::dump(e); }

std::uint32_t fnv(const std::string& s) {
  std::uint32_t h = 2166136261u;
  for (unsigned char c : s) h = (h ^ c) * 16777619u;
  return h;
}

struct HistoryMessage {
  std::int64_t id = 0;
  std::string role, content, status;
  std::optional<std::string> reasoning;
  json::Value tool_calls;  // stored array or null
  std::string tool_name;   // tool messages
  int images = 0;          // image parts (user messages)
  std::int64_t image_tokens = 0;
};

// One message in the template's input shape (chat_template.h).
json::Value template_message(const HistoryMessage& m) {
  json::Value v = json::Object{};
  v.set("role", m.role);
  if (m.role == "tool") {
    v.set("name", m.tool_name);
    v.set("content", m.content);
    return v;
  }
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

std::vector<HistoryMessage> load_history(db::PgConnection& db, std::int64_t chat, std::int64_t after,
                                         std::int64_t upto) {
  std::vector<HistoryMessage> out;
  const auto r = db.exec(
      "SELECT m.id, m.role, m.content, m.reasoning, m.tool_calls::text, m.status, coalesce(m.tool_name, ''), "
      "(SELECT count(*) FROM images i WHERE i.message_id = m.id), "
      "(SELECT coalesce(sum(i.tokens), 0) FROM images i WHERE i.message_id = m.id) "
      "FROM messages m WHERE m.chat_id = $1 AND m.id > $2 AND m.id <= $3 AND NOT m.pinned ORDER BY m.id",
      Params{std::to_string(chat), std::to_string(after), std::to_string(upto)});
  for (int i = 0; i < r.rows(); ++i) {
    HistoryMessage m;
    m.id = std::stoll(r.at(i, 0));
    m.role = r.at(i, 1);
    m.content = r.at(i, 2);
    m.reasoning = r.get(i, 3);
    if (const auto tc = r.get(i, 4)) m.tool_calls = json::parse(*tc);
    m.status = r.at(i, 5);
    m.tool_name = r.at(i, 6);
    m.images = std::stoi(r.at(i, 7));
    m.image_tokens = std::stoll(r.at(i, 8));
    out.push_back(std::move(m));
  }
  return out;
}

std::int32_t random_seed() {
  static std::mt19937 rng{std::random_device{}()};
  static std::mutex mu;
  std::lock_guard lock(mu);
  return static_cast<std::int32_t>(rng() & 0x7FFFFFFF);
}

// One engine `generate`, streamed through a parser.
struct GenOutcome {
  json::Value done, error;  // exactly one is set
  double ttft_ms = -1;
  std::int64_t prompt_tokens = 0;
};

struct RunRecord {
  std::string kind = "chat";
  std::int64_t turn_of = 0;
  int round = 0;
  std::optional<std::int64_t> prompt_version_id;
  json::Value prompt_versions = json::Object{};
  std::optional<std::string> engine_run_id, trace_path;
  std::string engine_build, plan_id, mode, stop_reason;
  std::int64_t seed = 0, prompt_tokens = 0, output_tokens = 0, reused = 0;
  json::Value sampler = json::Object{}, timings = json::Object{};
  std::optional<std::string> effort, error;
  std::string model_id;  // the profile that produced it
};

std::int64_t insert_run(db::PgConnection& db, std::int64_t chat, const RunRecord& r) {
  const auto res = db.exec(
      "INSERT INTO runs (chat_id, prompt_version_id, engine_run_id, engine_build, seed, sampler, plan_id, "
      "context_mode, stop_reason, prompt_tokens, output_tokens, timings, trace_path, kind, reused_tokens, "
      "reasoning_effort, error, turn_of, round, prompt_versions, model_id) VALUES ($1, $2, $3, $4, $5, $6::jsonb, $7, "
      "$8, $9, $10, $11, $12::jsonb, $13, $14, $15, $16, $17, $18, $19, $20::jsonb, $21) RETURNING id",
      Params{std::to_string(chat),
             r.prompt_version_id ? std::optional<std::string>(std::to_string(*r.prompt_version_id)) : std::nullopt,
             r.engine_run_id, r.engine_build, std::to_string(r.seed), json::dump(r.sampler), r.plan_id, r.mode,
             r.stop_reason, std::to_string(r.prompt_tokens), std::to_string(r.output_tokens), json::dump(r.timings),
             r.trace_path, r.kind, std::to_string(r.reused), r.effort, r.error, opt_id(r.turn_of),
             r.round > 0 ? std::optional<std::string>(std::to_string(r.round)) : std::nullopt,
             json::dump(r.prompt_versions), opt(r.model_id)});
  return std::stoll(res.at(0, 0));
}

// The engine run record and trace of a `done`.
void engine_record(const json::Value& done, const std::string& runs_dir, RunRecord& r) {
  if (done.is_null()) return;
  if (const auto* rid = done.find("run_id"); rid && rid->is_string()) {
    r.engine_run_id = rid->as_string();
    const auto p = std::filesystem::path(runs_dir) / rid->as_string() / "frames.trace";
    if (std::filesystem::exists(p)) r.trace_path = p.string();
  }
}

}  // namespace

struct ChatTurnJob::Prompt {
  std::vector<std::int32_t> tokens;
  bool from_cache = false;
  double render_ms = 0;
  std::int64_t length = 0;  // tokens the engine counts (image rows instead of placeholders)
};

struct ChatTurnJob::Turn {
  json::Value settings;
  std::optional<std::int64_t> project_id;
  std::string chat_mode;
  bool web_enabled = false;
  EffortChoice effort;
  PromptSet prompts;
  Toolset tools;
  json::Value declarations;  // null when there are no tools
  std::string tools_key = "0";
  std::optional<LlmState> st;
  // History after the newest summary.
  std::int64_t summary_id = 0, summary_through = 0;
  std::string summary_content;
  std::vector<HistoryMessage> history;
  std::string prefix_key;
  // Images of the history, in order.
  json::Value images = json::Array{};
  std::int64_t image_tokens = 0;
  int image_count = 0;
  Budget budget;
  std::int64_t base_tokens = 0;  // system prompt, tools, effort
  json::Value run_ids = json::Array{};
  std::vector<std::int64_t> summary_runs;
};

ChatTurnJob::ChatTurnJob(Serving& s, TurnRequest req, std::shared_ptr<EventStream> out)
    : s_(s), req_(std::move(req)), out_(std::move(out)) {
  try {
    if (s_.settings && s_.settings->get().at("retrieval").at("auto").as_bool()) {
      auto& db = worker_db(s_.config.db_conninfo);
      needs_prepare_ = db.exec("SELECT 1 FROM chats c JOIN documents d ON d.project_id = c.project_id "
                               "WHERE c.id = $1 AND d.status = 'ready' AND d.chunk_count > 0 LIMIT 1",
                               Params{std::to_string(req_.chat_id)})
                           .rows() > 0;
    }
  } catch (const std::exception& e) {
    log::warn("chat {}: cannot tell whether to retrieve: {}", req_.chat_id, e.what());
  }
}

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

// The chat is released before the terminal event, so a client that sends
// the next message as soon as it sees done/error is never told chat_busy.
void ChatTurnJob::dropped() {
  release();
  out_->send("done", obj({{"job_id", id()},
                          {"user_message_id", req_.user_message_id},
                          {"message_id", json::Value()},
                          {"run_id", json::Value()},
                          {"stop_reason", "cancelled"}}));
  out_->close();
}

void ChatTurnJob::fail(const std::string& code, const std::string& message, std::int64_t message_id) {
  json::Value e = obj({{"code", code}, {"message", message}, {"job_id", id()}});
  e.set("user_message_id", req_.user_message_id);
  e.set("message_id", message_id > 0 ? json::Value(message_id) : json::Value());
  release();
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

namespace {

json::Value system_messages(const std::string& persona, const std::string& summary) {
  json::Value msgs = json::Array{};
  if (!persona.empty()) msgs.push_back(obj({{"role", "system"}, {"content", persona}}));
  if (!summary.empty()) msgs.push_back(obj({{"role", "system"}, {"content", summary}}));
  return msgs;
}

// Runs one generate to its end, feeding the parser; checks `cancelled` every 20 ms.
GenOutcome run_generate(const std::shared_ptr<EngineClient>& client, json::Value gen, StructuredOutput& parser,
                        const std::function<bool()>& cancelled, const std::function<void(const json::Value&)>& started,
                        const std::function<void()>& first_token, Clock::time_point t_start) {
  GenOutcome o;
  EngineStream es(client);
  gen.set("events", "structured");  // the engine's chat module splits the output (qwen4_spec 9.2)
  es.start(gen);
  bool first = true;
  for (;;) {
    if (cancelled()) es.cancel();
    auto m = es.next(std::chrono::milliseconds(20));
    if (!m) {
      if (es.finished()) break;
      continue;
    }
    const std::string& type = m->at("type").as_string();
    if (type == "started") {
      if (const auto* p = m->find("prompt_tokens"); p && p->is_number()) o.prompt_tokens = p->as_int();
      if (started) started(*m);
    } else if (type == "delta") {
      if (first) {
        first = false;
        o.ttft_ms = ms_since(t_start);
        if (first_token) first_token();
      }
      parser.delta(*m);
    } else if (type == "done") {
      o.done = *m;
      parser.done(*m);
      break;
    } else if (type == "error") {
      o.error = *m;
      break;
    }
  }
  return o;
}

}  // namespace

bool ChatTurnJob::prepare() {
  try {
    auto& db = worker_db(s_.config.db_conninfo);
    const json::Value settings = s_.settings->get();
    if (!settings.at("retrieval").at("auto").as_bool()) return true;
    const auto chat = db.exec("SELECT project_id, web_search_enabled FROM chats WHERE id = $1",
                              Params{std::to_string(req_.chat_id)});
    if (chat.rows() == 0 || !chat.get(0, 0)) return true;
    const std::int64_t project = std::stoll(chat.at(0, 0));
    const auto um = db.exec("SELECT content FROM messages WHERE id = $1 AND role = 'user'",
                            Params{std::to_string(req_.user_message_id)});
    if (um.rows() == 0) return true;
    std::string query = um.at(0, 0);
    while (!query.empty() && std::isspace(static_cast<unsigned char>(query.back()))) query.pop_back();
    if (query.empty() || rag::ready_documents(db, project) == 0) return true;
    if (const auto prev = db.exec("SELECT content FROM messages WHERE chat_id = $1 AND role = 'user' AND id < $2 "
                                  "ORDER BY id DESC LIMIT 1",
                                  Params{std::to_string(req_.chat_id), std::to_string(req_.user_message_id)});
        prev.rows() > 0) {
      query = rag::follow_up_query(prev.at(0, 0), query,
                                   static_cast<int>(settings.at("retrieval").at("follow_up_words").as_int()));
    }
    const bool web_offered = chat.at(0, 1) == "t" && s_.web &&
                             !settings.at("web_search").at("api_key").as_string().empty() &&
                             settings.at("agent").at("max_tool_rounds").as_int() > 0;

    const auto t0 = Clock::now();
    emit("status", obj({{"state", "retrieving"}}));
    const auto aux = rag::aux_client(
        s_.supervisor, std::min<std::chrono::milliseconds>(s_.config.engines.aux.startup_timeout, std::chrono::seconds(30)),
        [this] { return cancelled(); });
    const rag::SearchOptions opts = rag::search_options(settings);
    const auto res = rag::search(db, aux, project, query, opts, [this] { return cancelled(); });
    if (res.cancelled || cancelled()) return true;  // dropped by the queue
    std::vector<rag::Passage> used;
    const int ctx_tokens = static_cast<int>(settings.at("retrieval").at("context_tokens").as_int());
    const std::string content = rag::format_passages(res, ctx_tokens, &used, web_offered);
    // Tokens by the passages' stored counts (the LLM engine may be busy).
    std::int64_t tokens = 0;
    for (const auto& p : used) tokens += p.tokens + 24;
    tokens = std::max<std::int64_t>(tokens, static_cast<std::int64_t>(content.size() / 6));
    const double ms = ms_since(t0);

    json::Value args = obj({{"query", res.query}, {"k", opts.keep}});
    json::Value call = obj({{"id", "call_0_1"}, {"name", "rag_search"}, {"arguments", args}, {"valid", true}});
    json::Value calls = json::Array{};
    calls.push_back(call);
    json::Value data = res.to_json(false);
    json::Value ps = json::Array{};
    for (const auto& p : used) {
      ps.push_back(p.to_json(false));
      passages_.set(p.cite_id(), ps.as_array().back());
    }
    data.set("passages", ps);
    json::Value stored = obj({{"ok", true}, {"data", data}, {"error", json::Value()}, {"ms", ms}, {"tokens", tokens},
                              {"arguments", args}, {"auto", true}});
    std::int64_t call_msg = 0, tool_msg = 0;
    db.exec("BEGIN");
    try {
      call_msg = std::stoll(db.exec("INSERT INTO messages (chat_id, role, content, tool_calls, status, turn_of, round) "
                                    "VALUES ($1, 'assistant', '', $2::jsonb, 'complete', $3, 0) RETURNING id",
                                    Params{std::to_string(req_.chat_id), json::dump(calls),
                                           std::to_string(req_.user_message_id)})
                                .at(0, 0));
      tool_msg = std::stoll(db.exec("INSERT INTO messages (chat_id, role, content, tool_call_id, tool_name, tool_result, "
                                    "status, turn_of, round) VALUES ($1, 'tool', $2, 'call_0_1', 'rag_search', "
                                    "$3::jsonb, 'complete', $4, 0) RETURNING id",
                                    Params{std::to_string(req_.chat_id), content, json::dump(stored),
                                           std::to_string(req_.user_message_id)})
                                .at(0, 0));
      db.exec("COMMIT");
    } catch (...) {
      try {
        db.exec("ROLLBACK");
      } catch (...) {
      }
      throw;
    }
    retrieval_message_id_ = tool_msg;
    retrieval_tokens_ = tokens;
    retrieval_ = obj({{"ms", ms},
                      {"passages", static_cast<std::int64_t>(used.size())},
                      {"candidates", static_cast<std::int64_t>(res.candidates.size())},
                      {"best_score", res.best_score ? json::Value(*res.best_score) : json::Value()},
                      {"degraded", res.degraded.empty() ? json::Value() : json::Value(res.degraded)},
                      {"timings", res.timings}});
    json::Value tc = call;
    tc.set("round", 0);
    tc.set("message_id", call_msg);
    emit("tool_call", tc);
    emit("tool_result", obj({{"id", "call_0_1"},
                             {"name", "rag_search"},
                             {"round", 0},
                             {"ok", true},
                             {"content", content},
                             {"data", data},
                             {"error", json::Value()},
                             {"ms", ms},
                             {"tokens", tokens},
                             {"message_id", tool_msg}}));
    for (const auto& p : ps.as_array()) emit("citation", p);
    json::Value st = retrieval_;
    st.set("state", "retrieved");
    emit("status", st);
  } catch (const std::exception& e) {
    // The turn goes on without retrieved passages; the model still has the document tools.
    log::warn("chat {}: retrieval failed: {}", req_.chat_id, e.what());
    emit("status", obj({{"state", "retrieval_failed"}, {"message", e.what()}}));
  }
  return true;
}

void ChatTurnJob::build_prompt(Turn& t, Prompt& p) {
  auto& client = *t.st->client;
  const auto t0 = Clock::now();
  const json::Value sys = system_messages(t.prompts.persona, t.summary_content);
  auto render = [&](const json::Value& m, bool generation_prompt = true) {
    json::Value req = obj({{"type", "render"}, {"messages", m}, {"reasoning_effort", t.effort.effort}});
    if (!generation_prompt) req.set("add_generation_prompt", false);
    if (!t.declarations.is_null()) req.set("tools", t.declarations);
    return client.call(req, std::chrono::seconds(30));
  };
  auto messages_upto = [&](std::size_t n) {
    json::Value m = sys;
    for (std::size_t i = 0; i < n; ++i) m.push_back(template_message(t.history[i]));
    return m;
  };
  const json::Value all = messages_upto(t.history.size());
  p = Prompt{};
  const auto cached = s_.tokens.get(req_.chat_id);
  if (cached && cached->prefix_key == t.prefix_key && cached->message_count > 0 &&
      cached->message_count < t.history.size() && t.history[cached->message_count - 1].id == cached->last_message_id) {
    // Prefix reuse: what the engine holds, plus the messages added since.
    // The rendering only appends, so the new messages' tokens are what the
    // whole rendering has past the cached messages' rendering. Tokens, not
    // text: text that spells a control token stays text only when the
    // engine encodes it as content (tok::encode_chat).
    // The cached conversation rendered without a generation prompt (Qwen4
    // adds one; Inkling has none), so it is a prefix of the longer one.
    const auto before = ids(render(messages_upto(cached->message_count), false).at("tokens"));
    auto after = ids(render(all).at("tokens"));
    if (after.size() >= before.size() && std::equal(before.begin(), before.end(), after.begin())) {
      p.tokens = cached->tokens;
      // What the template puts after the token the engine's sequence ends
      // with (Qwen4: "\n" after <|im_end|>; Inkling: nothing).
      std::size_t tail = before.size();
      if (!p.tokens.empty()) {
        const auto it = std::find(before.rbegin(), before.rend(), p.tokens.back());
        if (it != before.rend()) tail = static_cast<std::size_t>(before.rend() - it);
      }
      p.tokens.insert(p.tokens.end(), before.begin() + static_cast<std::ptrdiff_t>(tail), before.end());
      p.tokens.insert(p.tokens.end(), after.begin() + static_cast<std::ptrdiff_t>(before.size()), after.end());
      p.from_cache = true;
    } else {
      p.tokens = std::move(after);
    }
  }
  if (!p.from_cache && p.tokens.empty()) p.tokens = ids(render(all).at("tokens"));
  if (t.base_tokens == 0) {
    json::Value base = sys;
    t.base_tokens = static_cast<std::int64_t>(render(base).at("tokens").size());
  }
  p.render_ms = ms_since(t0);
  p.length = static_cast<std::int64_t>(p.tokens.size()) - t.image_count + t.image_tokens;
}

bool ChatTurnJob::summarise(Turn& t) {
  auto& db = worker_db(s_.config.db_conninfo);
  auto& client = *t.st->client;
  // Each message's rendered length (alone, minus the effort message the
  // template puts before it).
  auto count = [&](const json::Value& msgs) {
    return static_cast<std::int64_t>(
        client.call(obj({{"type", "render"}, {"messages", msgs}, {"reasoning_effort", t.effort.effort}}),
                    std::chrono::seconds(30))
            .at("tokens")
            .size());
  };
  const std::int64_t effort_len = count(json::Value(json::Array{}));
  std::vector<SummaryMessage> sizes;
  for (const auto& m : t.history) {
    json::Value one = json::Array{};
    one.push_back(template_message(m));
    sizes.push_back({m.id, m.role, std::max<std::int64_t>(1, count(one) - effort_len - m.images + m.image_tokens)});
  }
  const auto split = summary_split(sizes, t.budget.history);
  if (!split) return false;

  // Chunks the summariser can read at once.
  const std::int64_t summary_tokens = t.settings.at("agent").at("summary_tokens").as_int();
  const std::int64_t chunk_limit = std::max<std::int64_t>(2048, t.st->max_ctx - summary_tokens - 4096);
  std::vector<std::pair<std::size_t, std::size_t>> chunks;
  {
    std::size_t b = 0;
    std::int64_t acc = 0;
    for (std::size_t i = 0; i < *split; ++i) {
      if (acc > 0 && acc + sizes[i].tokens > chunk_limit) {
        chunks.emplace_back(b, i);
        b = i;
        acc = 0;
      }
      acc += sizes[i].tokens;
    }
    chunks.emplace_back(b, *split);
  }
  std::int64_t summarised_tokens = 0;
  for (std::size_t i = 0; i < *split; ++i) summarised_tokens += sizes[i].tokens;
  emit("status", obj({{"state", "summarising"},
                      {"messages", static_cast<std::int64_t>(*split)},
                      {"tokens", summarised_tokens},
                      {"parts", static_cast<std::int64_t>(chunks.size())}}));

  std::string summary = t.summary_content.empty() ? std::string() : t.summary_content.substr(
      t.summary_content.rfind(kSummaryHeading, 0) == 0 ? std::string(kSummaryHeading).size() : 0);
  std::int64_t last_run = 0;
  for (std::size_t c = 0; c < chunks.size(); ++c) {
    std::vector<TranscriptMessage> part;
    for (std::size_t i = chunks[c].first; i < chunks[c].second; ++i) {
      const auto& m = t.history[i];
      part.push_back({m.role, m.content, m.tool_name, m.images});
    }
    json::Value msgs = json::Array{};
    msgs.push_back(obj({{"role", "system"}, {"content", t.prompts.summary}}));
    msgs.push_back(obj({{"role", "user"}, {"content", transcript(summary, part)}}));
    json::Value sampling = obj({{"temperature", 0.3}, {"top_p", 0.95}, {"seed", static_cast<std::int64_t>(random_seed())}});
    json::Value gen = obj({{"type", "generate"},
                           {"messages", msgs},
                           {"reasoning_effort", t.st->model->effort_off()},
                           {"sampling", sampling},
                           {"max_tokens", summary_tokens},
                           {"reuse_prefix", false}});
    const auto t0 = Clock::now();
    StructuredOutput parser;
    const auto o = run_generate(t.st->client, gen, parser, [this] { return cancelled(); }, nullptr, nullptr, t0);
    if (o.done.is_null()) {
      throw EngineError(o.error.is_null() ? std::string(kErrDisconnected) : o.error.at("code").as_string(),
                        o.error.is_null() ? "the engine stream ended while summarising"
                                          : o.error.at("message").as_string());
    }
    const std::string stop = o.done.at("stop_reason").as_string();
    if (stop == "cancelled") return false;
    RunRecord r;
    r.kind = "summary";
    r.turn_of = req_.user_message_id;
    r.prompt_version_id = t.prompts.summary_id;
    r.prompt_versions = t.prompts.ids_json();
    r.engine_build = t.st->engine_build;
    r.plan_id = t.st->plan_id;
    r.mode = t.st->mode;
    r.stop_reason = stop;
    r.seed = sampling.at("seed").as_int();
    r.sampler = sampling;
    r.prompt_tokens = o.done.at("prompt_tokens").as_int();
    r.output_tokens = static_cast<std::int64_t>(o.done.at("output").size());
    r.timings = o.done.at("timings");
    r.effort = t.st->model->effort_off();
    r.model_id = t.st->model->id;
    engine_record(o.done, s_.config.engines.runs_dir, r);
    last_run = insert_run(db, req_.chat_id, r);
    t.summary_runs.push_back(last_run);
    if (r.trace_path && s_.aggregator) s_.aggregator->enqueue(last_run, *r.trace_path, parser.classes());
    std::string text = parser.answer();
    while (!text.empty() && (text.back() == '\n' || text.back() == ' ')) text.pop_back();
    if (text.empty()) {
      log::warn("chat {}: the summariser returned no text (stop {}); keeping the history", req_.chat_id, stop);
      return false;
    }
    summary = text;
  }
  const std::int64_t through = t.history[*split - 1].id;
  const auto m = db.exec(
      "INSERT INTO messages (chat_id, role, content, pinned, summary_through, run_id, turn_of) "
      "VALUES ($1, 'system', $2, true, $3, $4, $5) RETURNING id",
      Params{std::to_string(req_.chat_id), kSummaryHeading + summary, std::to_string(through), std::to_string(last_run),
             std::to_string(req_.user_message_id)});
  t.summary_id = std::stoll(m.at(0, 0));
  t.summary_through = through;
  t.summary_content = kSummaryHeading + summary;
  s_.tokens.erase(req_.chat_id);
  emit("status", obj({{"state", "summarised"},
                      {"summary_message_id", t.summary_id},
                      {"summary_through", through},
                      {"messages", static_cast<std::int64_t>(*split)}}));
  log::info("chat {}: summarised {} messages ({} tokens) into message {}", req_.chat_id, *split, summarised_tokens,
            t.summary_id);
  return true;
}

void ChatTurnJob::run_turn() {
  const auto t_start = Clock::now();
  const double server_queue_ms = queue_ms();
  auto& db = worker_db(s_.config.db_conninfo);
  Turn t;
  t.settings = s_.settings->get();

  // --- Chat, policy, tools -----------------------------------------------------------
  const auto chat = db.exec("SELECT project_id, context_mode, coalesce(reasoning_effort, ''), web_search_enabled "
                            "FROM chats WHERE id = $1",
                            Params{std::to_string(req_.chat_id)});
  if (chat.rows() == 0) {
    fail("not_found", "the chat was deleted");
    return;
  }
  if (const auto p = chat.get(0, 0)) t.project_id = std::stoll(*p);
  t.chat_mode = chat.at(0, 1);
  t.web_enabled = chat.at(0, 3) == "t";
  t.effort = choose_effort(req_.reasoning_effort, req_.think_harder, parse_effort(chat.at(0, 2)),
                           t.project_id.has_value(), t.settings);
  t.prompts = load_prompts(db, s_.settings->profile().id);
  const int max_rounds = static_cast<int>(t.settings.at("agent").at("max_tool_rounds").as_int());
  if (max_rounds > 0) {
    if (t.web_enabled && s_.web && !t.settings.at("web_search").at("api_key").as_string().empty()) {
      t.tools.add(make_web_search_tool(s_.web));
      t.tools.add(make_web_fetch_tool(s_.web));
    }
    if (t.project_id) {
      if (rag::ready_documents(db, *t.project_id) > 0) {
        Supervisor* sup = s_.supervisor;
        const bool web = !t.tools.empty();
        t.tools.add(rag::make_rag_search_tool(
            *t.project_id, [sup] { return rag::aux_client(sup, std::chrono::seconds(5)); }, web));
        t.tools.add(rag::make_doc_outline_tool(*t.project_id));
        t.tools.add(rag::make_doc_read_tool(*t.project_id));
        t.tools.add(rag::make_doc_grep_tool(*t.project_id));
      }
      const auto tables = list_tables(db, *t.project_id);
      if (!tables.empty()) t.tools.add(make_table_query_tool(*t.project_id, tables));
    }
  }
  if (!t.tools.empty()) {
    t.declarations = t.tools.declarations(t.prompts.tool_descriptions);
    t.tools_key = std::to_string(fnv(json::dump(t.declarations)));
  }

  // --- History -------------------------------------------------------------------------
  auto load = [&] {
    const auto s = db.exec("SELECT id, content, summary_through FROM messages WHERE chat_id = $1 AND pinned AND "
                           "summary_through IS NOT NULL ORDER BY id DESC LIMIT 1",
                           Params{std::to_string(req_.chat_id)});
    if (s.rows() > 0) {
      t.summary_id = std::stoll(s.at(0, 0));
      t.summary_content = s.at(0, 1);
      t.summary_through = std::stoll(s.at(0, 2));
    }
    t.history = load_history(db, req_.chat_id, t.summary_through, std::max(req_.user_message_id, retrieval_message_id_));
  };
  load();
  if (std::none_of(t.history.begin(), t.history.end(),
                   [this](const HistoryMessage& m) { return m.id == req_.user_message_id; })) {
    fail("not_found", "the user message was deleted");
    return;
  }

  // --- Engine ------------------------------------------------------------------------
  t.st = wait_for_llm(
      s_, s_.config.engines.llm.startup_timeout + std::chrono::seconds(10), [this] { return cancelled(); },
      [this](const json::Value& w) {
        json::Value v = w;
        v.set("state", "waiting_for_engine");
        emit("status", v);
      });
  if (!t.st) {
    dropped();
    return;
  }
  // The chat's effort in this model's terms (a chat is not tied to a model:
  // Inkling's "medium" runs as Qwen4's "high", and so on).
  t.effort.effort = t.st->model->effort(t.effort.effort);
  // A chat that needs a larger context than the engine holds switches it up
  // (32k chats run fine in 64k; switching down would only cost a reload). A
  // chat's mode from another model runs in the smallest mode that holds it.
  const std::string target = t.st->model->ctx_of(t.chat_mode) > t.st->model->ctx_of(t.st->mode)
                                 ? t.st->model->mode_for(t.st->model->ctx_of(t.chat_mode))
                                 : std::string();
  if (!target.empty() && target != t.st->mode) {
    emit("status", obj({{"state", "switching_mode"}, {"from", t.st->mode}, {"to", target}}));
    t.st->client->call(obj({{"type", "set_mode"}, {"mode", target}}), std::chrono::minutes(5));
    s_.tokens.clear();
    s_.settings->update(obj({{"context_mode", target}}));
    t.st = wait_for_llm(s_, std::chrono::seconds(30), [this] { return cancelled(); }, nullptr);
    if (!t.st) {
      dropped();
      return;
    }
  }
  auto& client = *t.st->client;
  const std::int64_t requested_max = req_.max_tokens ? *req_.max_tokens : t.settings.at("max_tokens").as_int();
  t.budget = make_budget(t.st->max_ctx, requested_max, t.settings);

  auto load_images = [&] {
    t.images = json::Array{};
    t.image_tokens = 0;
    t.image_count = 0;
    const auto r = db.exec(
        "SELECT i.id, i.width, i.height, i.tokens FROM images i JOIN messages m ON m.id = i.message_id "
        "WHERE m.chat_id = $1 AND m.id > $2 AND m.id <= $3 AND NOT m.pinned ORDER BY m.id, i.ordinal",
        Params{std::to_string(req_.chat_id), std::to_string(t.summary_through),
               std::to_string(std::max(req_.user_message_id, retrieval_message_id_))});
    if (r.rows() > 0 && !t.st->vision) {
      throw EngineError("vision_unavailable", "the engine runs without the vision tower; images cannot be read");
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
      t.images.push_back(*img);
      t.image_tokens += std::stoll(r.at(i, 3));
      ++t.image_count;
    }
  };
  auto set_prefix_key = [&] {
    t.prefix_key = t.prompts.key() + "|" + effort_text(t.effort.effort) + "|" + t.st->mode + "|" + t.tools_key + "|" +
                   std::to_string(t.summary_id);
  };

  // --- Prompt and history budget ---------------------------------------------------------
  emit("status", obj({{"state", "prompt"}}));
  load_images();
  set_prefix_key();
  Prompt prompt;
  build_prompt(t, prompt);
  if (prompt.length - t.base_tokens > t.budget.history && summarise(t)) {
    load();
    load_images();
    set_prefix_key();
    build_prompt(t, prompt);
  }
  if (cancelled()) {
    dropped();
    return;
  }
  const std::int64_t history_tokens = prompt.length - t.base_tokens;

  // --- Rounds --------------------------------------------------------------------------
  json::Value sampling = settings::sampling(t.settings, req_.sampling.is_null() ? nullptr : &req_.sampling);
  if (!sampling.find("seed")) sampling.set("seed", static_cast<std::int64_t>(random_seed()));
  const std::int64_t tool_result_tokens = t.settings.at("agent").at("tool_result_tokens").as_int();
  std::int64_t retrieved_used = retrieval_tokens_, total_output = 0, tool_calls_run = 0;
  std::string final_answer;
  double tool_ms = 0;
  std::int64_t last_message_id = 0, last_run_id = 0;
  std::string final_stop;
  json::Value stats;
  int round = 0;
  for (;;) {
    ++round;
    const bool may_run_tools = round <= max_rounds;
    if (round > 1) {
      emit("status", obj({{"state", "round"}, {"round", round}}));
      build_prompt(t, prompt);
    }

    // Budget: the output gets what is left, down to kMinOutputTokens.
    std::int64_t max_tokens = requested_max;
    bool clamped = false;
    if (t.st->max_ctx > 0 && prompt.length + max_tokens > t.st->max_ctx) {
      const std::int64_t room = t.st->max_ctx - prompt.length;
      if (room < kMinOutputTokens) {
        fail("context_overflow",
             round == 1 ? "the conversation needs " + std::to_string(prompt.length) + " tokens; the " + t.st->mode +
                              " context holds " + std::to_string(t.st->max_ctx) +
                              ". Start a new chat or switch the chat to a larger context mode."
                        : "tool results filled the " + t.st->mode + " context before the model could answer",
             last_message_id);
        return;
      }
      max_tokens = room;
      clamped = true;
    }

    json::Value gen = obj({{"type", "generate"},
                           {"prompt", id_array(prompt.tokens)},
                           {"sampling", sampling},
                           {"max_tokens", max_tokens},
                           {"reuse_prefix", true}});
    if (t.image_count > 0) gen.set("images", t.images);
    if (!t.declarations.is_null()) gen.set("tools", t.declarations);  // the engine grammar's tool names

    const auto t_round = Clock::now();
    StructuredOutput parser(
        {
            .reasoning = [this](const std::string& x) { emit("reasoning", obj({{"text", x}})); },
            .answer = [this](const std::string& x) { emit("token", obj({{"text", x}})); },
            .tool_call =
                [this, round](const ToolCall& c) {
                  json::Value v = c.to_json();
                  v.set("round", round);
                  emit("tool_call", v);
                },
        },
        "call_" + std::to_string(round) + "_");
    const auto o = run_generate(
        t.st->client, gen, parser, [this] { return cancelled(); },
        [&](const json::Value& m) {
          json::Value v = obj({{"state", "prefill"}, {"prompt_tokens", m.at("prompt_tokens")}});
          if (round > 1) v.set("round", round);
          if (t.image_count > 0) v.set("image_tokens", t.image_tokens);
          emit("status", v);
        },
        [&] {
          json::Value v = obj({{"state", "generating"}, {"ttft_ms", ms_since(round == 1 ? t_start : t_round)}});
          if (round > 1) v.set("round", round);
          emit("status", v);
        },
        round == 1 ? t_start : t_round);

    // --- Outcome of the round ------------------------------------------------------------
    std::string stop_reason, status = "complete", err_code, err_message;
    std::vector<std::int32_t> output;
    const std::int64_t engine_prompt_tokens = o.prompt_tokens > 0 ? o.prompt_tokens : prompt.length;
    if (!o.done.is_null()) {
      stop_reason = o.done.at("stop_reason").as_string();
      output = ids(o.done.at("output"));
      if (stop_reason == "cancelled") status = "cancelled";
    } else {
      status = "error";
      stop_reason = "error";
      err_code = o.error.is_null() ? std::string(kErrDisconnected) : o.error.at("code").as_string();
      err_message = o.error.is_null() ? std::string("the engine stream ended") : o.error.at("message").as_string();
    }
    emit("status", obj({{"state", "saving"}}));
    total_output += static_cast<std::int64_t>(output.size());

    json::Value timings = o.done.is_null() ? json::Value(json::Object{}) : o.done.at("timings");
    if (round == 1) timings.set("server_queue_ms", server_queue_ms);
    timings.set("render_ms", prompt.render_ms);
    timings.set("ttft_ms", o.ttft_ms);
    timings.set("total_ms", ms_since(round == 1 ? t_start : t_round) + (round == 1 ? server_queue_ms : 0.0));
    if (!o.done.is_null()) {
      if (const auto* sp = o.done.find("speculative")) timings.set("speculative", *sp);
      if (const auto* gv = o.done.find("grammar_violations")) timings.set("grammar_violations", *gv);
    }
    RunRecord rr;
    rr.kind = req_.run_kind;
    rr.turn_of = req_.user_message_id;
    rr.round = round;
    rr.prompt_version_id = t.prompts.persona_id;
    rr.prompt_versions = t.prompts.ids_json();
    rr.engine_build = t.st->engine_build;
    rr.plan_id = t.st->plan_id;
    rr.mode = t.st->mode;
    rr.stop_reason = stop_reason;
    rr.seed = sampling.at("seed").as_int();
    rr.sampler = sampling;
    rr.prompt_tokens = engine_prompt_tokens;
    rr.output_tokens = static_cast<std::int64_t>(output.size());
    rr.timings = timings;
    rr.reused = o.done.is_null() ? 0 : o.done.at("reused_tokens").as_int();
    rr.effort = effort_text(t.effort.effort);
    rr.model_id = t.st->model->id;
    if (!err_message.empty()) rr.error = err_code + ": " + err_message;
    engine_record(o.done, s_.config.engines.runs_dir, rr);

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
      run_id = insert_run(db, req_.chat_id, rr);
      const auto m = db.exec(
          "INSERT INTO messages (chat_id, role, content, reasoning, tool_calls, status, error, run_id, turn_of, round, "
          "model_id) VALUES ($1, 'assistant', $2, $3, $4::jsonb, $5, $6, $7, $8, $9, $10) RETURNING id",
          Params{std::to_string(req_.chat_id), parser.answer(), opt(parser.reasoning()),
                 calls.size() > 0 ? std::optional<std::string>(json::dump(calls)) : std::nullopt, status,
                 opt(err_message), std::to_string(run_id), std::to_string(req_.user_message_id),
                 std::to_string(round), t.st->model->id});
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
    last_message_id = message_id;
    last_run_id = run_id;
    t.run_ids.push_back(run_id);
    HistoryMessage am;
    am.id = message_id;
    am.role = "assistant";
    am.content = parser.answer();
    final_answer = am.content;
    if (!parser.reasoning().empty()) am.reasoning = parser.reasoning();
    am.tool_calls = calls.size() > 0 ? calls : json::Value();
    am.status = status;
    t.history.push_back(am);

    // The conversation as the engine holds it, for the next round's or turn's prefix.
    if (status == "error") {
      s_.tokens.erase(req_.chat_id);
    } else {
      CachedConversation cc;
      cc.tokens = prompt.tokens;
      cc.tokens.insert(cc.tokens.end(), output.begin(), output.end());
      if (stop_reason != "stop") {
        // The turn the output left open, closed the model's way (hello.turn_close).
        const auto& close = t.st->model->turn_close;
        if (close.empty()) cc.tokens.clear();
        else cc.tokens.insert(cc.tokens.end(), close.begin(), close.end());
      }
      cc.last_message_id = message_id;
      cc.message_count = t.history.size();
      cc.prefix_key = t.prefix_key;
      if (cc.tokens.empty()) s_.tokens.erase(req_.chat_id);
      else s_.tokens.put(req_.chat_id, std::move(cc));
    }
    if (rr.trace_path && s_.aggregator) s_.aggregator->enqueue(run_id, *rr.trace_path, parser.classes());

    stats = obj({{"prompt_tokens", engine_prompt_tokens},
                 {"reused_tokens", rr.reused},
                 {"prompt_from_cache", prompt.from_cache},
                 {"output_tokens", static_cast<std::int64_t>(output.size())},
                 {"reasoning_tokens", reasoning_tokens},
                 {"answer_tokens", answer_tokens},
                 {"tool_call_tokens", tool_tokens},
                 {"max_tokens", max_tokens},
                 {"max_tokens_clamped", clamped},
                 {"context_mode", t.st->mode},
                 {"max_ctx", t.st->max_ctx},
                 {"timings", timings}});
    if (t.image_count > 0) stats.set("images", obj({{"count", t.image_count}, {"tokens", t.image_tokens}}));

    if (status == "error") {
      emit("stats", stats);
      fail(err_code, err_message, message_id);
      return;
    }
    const auto& round_calls = parser.tool_calls();
    if (stop_reason != "stop" || round_calls.empty()) {
      final_stop = stop_reason;
      break;
    }
    if (!may_run_tools) {
      final_stop = "tool_limit";
      break;
    }

    // --- Tools -------------------------------------------------------------------------
    ToolContext tc;
    tc.chat_id = req_.chat_id;
    tc.project_id = t.project_id;
    tc.settings = t.settings;
    tc.conninfo = s_.config.db_conninfo;
    tc.cancelled = [this] { return cancelled(); };
    for (std::size_t k = 0; k < round_calls.size(); ++k) {
      const auto& c = round_calls[k];
      const auto t_tool = Clock::now();
      const std::int64_t cap = std::min(tool_result_tokens, t.budget.retrieved - retrieved_used);
      tc.max_chars = static_cast<std::size_t>(std::max<std::int64_t>(cap, 0)) * 4;
      ToolResult res;
      Tool* tool = c.valid ? t.tools.find(c.name) : nullptr;
      if (!c.valid) {
        res = tool_error("bad_arguments", "the call was not valid JSON of the form {\"name\": ..., \"args\": {...}}");
      } else if (!tool) {
        res = tool_error("unknown_tool", "there is no tool named " + c.name);
      } else if (cap < kMinOutputTokens) {
        res = tool_error("budget", "the context budget for tool results is used up; answer with what you have");
      } else if (auto err = schema_error(c.arguments, tool->parameters()); !err.empty()) {
        res = tool_error("bad_arguments", err);
      } else {
        emit("status", obj({{"state", "tool"}, {"round", round}, {"id", c.id}, {"name", c.name}}));
        try {
          res = tool->run(c.arguments, tc);
        } catch (const std::exception& e) {
          log::error("chat {}: tool {} threw: {}", req_.chat_id, c.name, e.what());
          res = tool_error("failed", "the tool failed unexpectedly");
        }
      }
      // Exact cap in model tokens.
      std::int64_t tokens = static_cast<std::int64_t>(
          client.call(obj({{"type", "tokenize"}, {"text", res.content}, {"special", false}}), std::chrono::seconds(30))
              .at("tokens")
              .size());
      if (cap > 0 && tokens > cap) {
        const auto keep = static_cast<std::size_t>(static_cast<double>(res.content.size()) *
                                                   static_cast<double>(cap) / static_cast<double>(tokens) * 0.95);
        clip_text(res.content, keep);
        tokens = cap;
      }
      if (round == max_rounds && k + 1 == round_calls.size()) {
        res.content += "\n\n[This was the last tool round of this turn: answer now, without calling tools.]";
      }
      retrieved_used += tokens;
      json::Value new_passages = json::Array{};
      if (c.name == "rag_search" && res.ok && res.data.is_object()) {
        if (const auto* ps = res.data.find("passages"); ps && ps->is_array()) {
          for (const auto& p : ps->as_array()) {
            passages_.set(p.at("id").as_string(), p);
            new_passages.push_back(p);
          }
        }
      }
      const double ms = ms_since(t_tool);
      tool_ms += ms;
      ++tool_calls_run;
      json::Value stored = obj({{"ok", res.ok},
                                {"data", res.data},
                                {"error", res.error_code.empty() ? json::Value() : json::Value(res.error_code)},
                                {"ms", ms},
                                {"tokens", tokens},
                                {"arguments", c.arguments}});
      std::int64_t tool_msg_id = 0;
      try {
        const auto m = db.exec(
            "INSERT INTO messages (chat_id, role, content, tool_call_id, tool_name, tool_result, status, turn_of, "
            "round) VALUES ($1, 'tool', $2, $3, $4, $5::jsonb, 'complete', $6, $7) RETURNING id",
            Params{std::to_string(req_.chat_id), res.content, c.id, c.name, json::dump(stored),
                   std::to_string(req_.user_message_id), std::to_string(round)});
        tool_msg_id = std::stoll(m.at(0, 0));
      } catch (const db::PgError& e) {
        if (e.sqlstate() == "23503") {
          fail("not_found", "the chat was deleted during generation");
          return;
        }
        throw;
      }
      emit("tool_result", obj({{"id", c.id},
                               {"name", c.name},
                               {"round", round},
                               {"ok", res.ok},
                               {"content", res.content},
                               {"data", res.data},
                               {"error", res.error_code.empty() ? json::Value() : json::Value(res.error_code)},
                               {"ms", ms},
                               {"tokens", tokens},
                               {"message_id", tool_msg_id}}));
      for (const auto& p : new_passages.as_array()) emit("citation", p);
      HistoryMessage tm;
      tm.id = tool_msg_id;
      tm.role = "tool";
      tm.content = res.content;
      tm.tool_name = c.name;
      tm.status = "complete";
      t.history.push_back(tm);
      if (cancelled()) break;
    }
    if (cancelled()) {
      final_stop = "cancelled";
      break;
    }
  }

  json::Value turn = obj({{"rounds", round},
                          {"output_tokens", total_output},
                          {"tool_calls", tool_calls_run},
                          {"tool_ms", tool_ms},
                          {"tool_result_tokens", retrieved_used},
                          {"history_tokens", history_tokens},
                          {"total_ms", ms_since(t_start) + server_queue_ms}});
  if (t.summary_id > 0) turn.set("summary_message_id", t.summary_id);
  stats.set("turn", turn);
  stats.set("effort", obj({{"value", t.effort.effort}, {"source", t.effort.source}}));
  stats.set("budget", t.budget.to_json());
  json::Value tool_names = json::Array{};
  for (const auto& n : t.tools.names()) tool_names.push_back(n);
  stats.set("tools", tool_names);
  if (!retrieval_.is_null()) stats.set("retrieval", retrieval_);

  // Citations of the final answer that point at passages of this turn.
  json::Value citations = json::Array{};
  for (const auto& cid : rag::cited_ids(final_answer)) {
    if (const auto* p = passages_.find(cid)) citations.push_back(*p);
  }
  if (citations.size() > 0 && last_message_id > 0) {
    db.exec("UPDATE messages SET citations = $2::jsonb WHERE id = $1",
            Params{std::to_string(last_message_id), json::dump(citations)});
  }
  emit("stats", stats);
  release();
  out_->send("done", obj({{"job_id", id()},
                          {"citations", citations},
                          {"user_message_id", req_.user_message_id},
                          {"message_id", last_message_id},
                          {"run_id", last_run_id},
                          {"run_ids", t.run_ids},
                          {"rounds", round},
                          {"stop_reason", final_stop}}));
  out_->close();
}

}  // namespace doli::server
