#include "api/chats.h"

#include <drogon/HttpAppFramework.h>
#include <drogon/MultiPart.h>

#include <deque>

#include "chat/images.h"
#include "common/log.h"
#include "db/pg.h"
#include "gen/chat_turn.h"
#include "gen/queue.h"
#include "gen/worker_db.h"
#include "store/retention.h"
#include "store/settings.h"

namespace doli::server {

namespace {

using drogon::HttpRequestPtr;
using Params = std::vector<std::optional<std::string>>;

constexpr int kMaxImagesPerChat = 8;  // the engine takes at most 8 per request (ipc.md)

const char* const kChatJson =
    "json_build_object('id', ch.id, 'project_id', ch.project_id, 'title', ch.title, "
    "'context_mode', ch.context_mode, 'reasoning_effort', ch.reasoning_effort, "
    "'web_search_enabled', ch.web_search_enabled, 'created_at', ch.created_at, 'updated_at', ch.updated_at, "
    "'message_count', (SELECT count(*) FROM messages m WHERE m.chat_id = ch.id))";

std::optional<std::string> opt(const std::optional<std::int64_t>& v) {
  return v ? std::optional<std::string>(std::to_string(*v)) : std::nullopt;
}

std::string joined(const std::vector<std::string>& v) {
  std::string out;
  for (const auto& x : v) out += (out.empty() ? "" : ", ") + x;
  return out;
}

std::string effort_text(const json::Value& v) { return v.is_string() ? v.as_string() : json::dump(v); }

// Chat fields shared by POST and PATCH: column -> value (null = SQL NULL).
// Responds 400 and returns nullopt on a bad field.
std::optional<std::vector<std::pair<std::string, std::optional<std::string>>>> chat_fields(const json::Value& b, const ModelProfile& prof,
                                                                                         const Callback& cb) {
  std::vector<std::pair<std::string, std::optional<std::string>>> out;
  auto bad = [&](const std::string& m) {
    cb(json_error(drogon::k400BadRequest, "bad_request", m));
    return std::nullopt;
  };
  for (const auto& [k, v] : b.as_object()) {
    if (k == "title") {
      if (!v.is_string() || v.as_string().size() > 500) return bad("title: a string of at most 500 bytes");
      out.emplace_back("title", v.as_string());
    } else if (k == "project_id") {
      if (!v.is_null() && !v.is_int()) return bad("project_id: an integer or null");
      out.emplace_back("project_id", v.is_null() ? std::nullopt : std::optional<std::string>(std::to_string(v.as_int())));
    } else if (k == "context_mode") {
      if (!v.is_string() || !prof.has_mode(v.as_string()))
        return bad("context_mode: one of " + joined(prof.modes) + " (" + prof.id + ")");
      out.emplace_back("context_mode", v.as_string());
    } else if (k == "reasoning_effort") {
      if (!v.is_null() && !settings::valid_effort(v, prof))
        return bad("reasoning_effort: one of " + joined(prof.efforts) +
                   (prof.numeric_effort ? ", a number in [0, 0.99]" : "") + " or null");
      out.emplace_back("reasoning_effort", v.is_null() ? std::nullopt : std::optional<std::string>(effort_text(v)));
    } else if (k == "web_search_enabled") {
      if (!v.is_bool()) return bad("web_search_enabled: true or false");
      out.emplace_back("web_search_enabled", v.as_bool() ? "true" : "false");
    } else {
      return bad(k + ": unknown field");
    }
  }
  return out;
}

// Holds a job's events until the SSE response is open, then forwards them.
class PendingStream : public EventStream {
 public:
  bool send(const std::string& event, const json::Value& data) override {
    std::lock_guard lock(mu_);
    if (closed_ && !s_) return true;
    if (!s_) {
      buffer_.emplace_back(event, data);
      return true;
    }
    return s_->send(event, data);
  }
  void close() override {
    std::lock_guard lock(mu_);
    closed_ = true;
    if (s_) s_->close();
  }
  void attach(std::shared_ptr<SseStream> s) {
    std::lock_guard lock(mu_);
    s_ = std::move(s);
    for (const auto& [e, d] : buffer_) s_->send(e, d);
    buffer_.clear();
    if (closed_) s_->close();
  }

 private:
  std::mutex mu_;
  std::shared_ptr<SseStream> s_;
  std::deque<std::pair<std::string, json::Value>> buffer_;
  bool closed_ = false;
};

struct Upload {
  std::string bytes, mime;
  RgbImage prepared;  // only width/height used here
  int tokens = 0;
};

struct NewMessage {
  std::string content;
  std::vector<std::string> images;  // raw file bytes
  TurnRequest turn;
};

// Parses JSON or multipart. Responds 400 and returns nullopt when malformed.
std::optional<NewMessage> parse_new_message(AppContext& ctx, const HttpRequestPtr& req, const Callback& cb) {
  NewMessage m;
  json::Value body = json::Object{};
  auto bad = [&](const std::string& msg) {
    cb(json_error(drogon::k400BadRequest, "bad_request", msg));
    return std::nullopt;
  };
  const auto ctype = req->getHeader("content-type");
  if (ctype.rfind("multipart/form-data", 0) == 0) {
    drogon::MultiPartParser mp;
    if (mp.parse(req) != 0) return bad("unreadable multipart body");
    const auto& params = mp.getParameters();
    if (const auto it = params.find("content"); it != params.end()) body.set("content", it->second);
    if (const auto it = params.find("options"); it != params.end()) {
      try {
        const json::Value o = json::parse(it->second);
        if (!o.is_object()) return bad("options: a JSON object");
        for (const auto& [k, v] : o.as_object()) body.set(k, v);
      } catch (const std::exception& e) {
        return bad(std::string("options: ") + e.what());
      }
    }
    for (const auto& f : mp.getFiles()) m.images.emplace_back(f.fileData(), f.fileLength());
  } else {
    auto b = json_body(req, cb);
    if (!b) return std::nullopt;
    body = *b;
  }
  for (const auto& [k, v] : body.as_object()) {
    if (k == "content") {
      if (!v.is_string()) return bad("content: a string");
      m.content = v.as_string();
    } else if (k == "images") {
      if (!v.is_array()) return bad("images: an array of base64 strings or data URLs");
      for (const auto& i : v.as_array()) {
        const json::Value* d = i.is_object() ? i.find("data") : &i;
        if (!d || !d->is_string()) return bad("images: an array of base64 strings or data URLs");
        try {
          m.images.push_back(base64_decode(d->as_string()));
        } catch (const ImageError& e) {
          return bad(std::string("images: ") + e.what());
        }
      }
    } else if (k == "reasoning_effort") {
      if (!v.is_null() && !settings::valid_effort(v, ctx.settings->profile()))
        return bad("reasoning_effort: not a valid effort for " + ctx.settings->profile().id);
      m.turn.reasoning_effort = v;
    } else if (k == "think_harder") {
      if (!v.is_bool()) return bad("think_harder: true or false");
      m.turn.think_harder = v.as_bool();
    } else if (k == "max_tokens") {
      if (!v.is_int() || v.as_int() < 16 || v.as_int() > 131072) return bad("max_tokens: an integer in [16, 131072]");
      m.turn.max_tokens = static_cast<int>(v.as_int());
    } else if (k == "sampling") {
      try {
        settings::sampling(ctx.settings->get(), &v);
      } catch (const SettingsError& e) {
        return bad(e.what());
      }
      m.turn.sampling = v;
    } else {
      return bad(k + ": unknown field");
    }
  }
  if (m.content.empty() && m.images.empty()) return bad("content: empty message");
  if (m.content.size() > (4u << 20)) return bad("content: larger than 4 MiB");
  return m;
}

void post_message(AppContext& ctx, const HttpRequestPtr& req, Callback cb, std::int64_t chat_id) {
  auto msg = parse_new_message(ctx, req, cb);
  if (!msg) return;
  Serving& s = *ctx.serving;
  if (!s.busy.claim(chat_id)) {
    cb(json_error(drogon::k409Conflict, "chat_busy",
                  "this chat already has a turn queued or running; wait for it or cancel it"));
    return;
  }
  run_blocking(ctx, [&ctx, &s, cb = std::move(cb), chat_id, msg = std::move(*msg)]() mutable {
    try {
      // Images: decode, then size them to the token cap.
      const int cap = static_cast<int>(ctx.settings->get().at("vision").at("max_image_tokens").as_int());
      const ImageGeometry geometry = current_model(s).geometry;  // the served model's tiles
      std::vector<Upload> ups;
      for (auto& bytes : msg.images) {
        Upload u;
        u.mime = sniff_image_type(bytes);
        try {
          const RgbImage full = decode_image(bytes);
          int w = 0, h = 0;
          fit_image_size(full.width, full.height, std::min(cap, geometry.max_tokens), w, h, geometry);
          u.prepared.width = w;
          u.prepared.height = h;
          u.tokens = geometry.tokens(w, h);
        } catch (const ImageError& e) {
          s.busy.release(chat_id);
          cb(json_error(drogon::k400BadRequest, "bad_image", e.what()));
          return;
        }
        u.bytes = std::move(bytes);
        ups.push_back(std::move(u));
      }

      auto& db = worker_db(ctx.config.db_conninfo);
      const auto chat = db.exec("SELECT title, (SELECT count(*) FROM images i JOIN messages m ON m.id = i.message_id "
                                "WHERE m.chat_id = c.id) FROM chats c WHERE id = $1",
                                Params{std::to_string(chat_id)});
      if (chat.rows() == 0) {
        s.busy.release(chat_id);
        cb(json_error(drogon::k404NotFound, "not_found", "no chat " + std::to_string(chat_id)));
        return;
      }
      if (std::stoi(chat.at(0, 1)) + static_cast<int>(ups.size()) > kMaxImagesPerChat) {
        s.busy.release(chat_id);
        cb(json_error(drogon::k400BadRequest, "too_many_images",
                      "a chat holds at most " + std::to_string(kMaxImagesPerChat) +
                          " images (the engine takes 8 per request)"));
        return;
      }
      std::int64_t user_id = 0;
      db.exec("BEGIN");
      try {
        user_id = std::stoll(db.exec("INSERT INTO messages (chat_id, role, content) VALUES ($1, 'user', $2) RETURNING id",
                                     Params{std::to_string(chat_id), msg.content})
                                 .at(0, 0));
        for (std::size_t i = 0; i < ups.size(); ++i) {
          const auto& u = ups[i];
          db.exec("INSERT INTO images (message_id, ordinal, mime, width, height, tokens, bytes, data) "
                  "VALUES ($1, $2, $3, $4, $5, $6, $7, decode($8, 'base64'))",
                  Params{std::to_string(user_id), std::to_string(i), u.mime, std::to_string(u.prepared.width),
                         std::to_string(u.prepared.height), std::to_string(u.tokens), std::to_string(u.bytes.size()),
                         base64_encode(u.bytes)});
        }
        // An untitled chat is named after its first message.
        if (chat.at(0, 0).empty() && !msg.content.empty()) {
          std::string title = msg.content.substr(0, 80);
          while (!title.empty() && (static_cast<unsigned char>(title.back()) & 0xC0) == 0x80) title.pop_back();
          if (!title.empty() && static_cast<unsigned char>(title.back()) >= 0xC0) title.pop_back();
          db.exec("UPDATE chats SET title = $2 WHERE id = $1 AND title = ''", Params{std::to_string(chat_id), title});
        }
        db.exec("UPDATE chats SET updated_at = now() WHERE id = $1", Params{std::to_string(chat_id)});
        db.exec("COMMIT");
      } catch (...) {
        try {
          db.exec("ROLLBACK");
        } catch (...) {
        }
        throw;
      }

      msg.turn.chat_id = chat_id;
      msg.turn.user_message_id = user_id;
      auto pending = std::make_shared<PendingStream>();
      const auto job_id = s.queue->submit(std::make_shared<ChatTurnJob>(s, msg.turn, pending));
      auto resp = sse_response([pending](std::shared_ptr<SseStream> sse) { pending->attach(std::move(sse)); });
      resp->addHeader("X-Job-Id", std::to_string(job_id));
      resp->addHeader("X-User-Message-Id", std::to_string(user_id));
      cb(resp);
    } catch (const std::exception& e) {
      s.busy.release(chat_id);
      log::error("http: new message for chat {}: {}", chat_id, e.what());
      cb(exception_response(e));
    }
  });
}

}  // namespace

void register_chat_routes(AppContext& ctx) {
  auto& app = drogon::app();
  using drogon::Delete;
  using drogon::Get;
  using drogon::Patch;
  using drogon::Post;

  app.registerHandler(
      "/api/chats",
      [&ctx](const HttpRequestPtr& req, Callback&& cb) {
        std::optional<std::int64_t> project, limit, offset;
        try {
          project = int_param(req, "project_id");
          limit = int_param(req, "limit");
          offset = int_param(req, "offset");
        } catch (const std::invalid_argument& e) {
          cb(json_error(drogon::k400BadRequest, "bad_request", e.what()));
          return;
        }
        sql_json(ctx, std::move(cb),
                 std::string("SELECT json_build_object('chats', coalesce(json_agg(x.j ORDER BY x.u DESC, x.id DESC), "
                             "'[]'::json), 'total', (SELECT count(*) FROM chats WHERE eval_run_id IS NULL AND ($1::bigint IS "
                             "NULL OR project_id = $1::bigint)))::text FROM (SELECT ch.id, ch.updated_at AS u, ") +
                     kChatJson +
                     " AS j FROM chats ch WHERE ch.eval_run_id IS NULL AND ($1::bigint IS NULL OR ch.project_id = "
                     "$1::bigint) "
                     "ORDER BY ch.updated_at DESC, ch.id DESC LIMIT $2::int OFFSET $3::int) x",
                 {opt(project), std::to_string(std::clamp<std::int64_t>(limit.value_or(50), 1, 500)),
                  std::to_string(std::max<std::int64_t>(offset.value_or(0), 0))});
      },
      {Get});

  app.registerHandler(
      "/api/chats",
      [&ctx](const HttpRequestPtr& req, Callback&& cb) {
        auto body = json_body(req, cb);
        if (!body) return;
        auto fields = chat_fields(*body, ctx.settings->profile(), cb);
        if (!fields) return;
        std::string cols, vals;
        SqlArgs args;
        bool has_mode = false;
        for (const auto& [c, v] : *fields) {
          cols += (cols.empty() ? "" : ", ") + c;
          args.push_back(v);
          const std::string p = "$" + std::to_string(args.size());
          vals += (vals.empty() ? "" : ", ") +
                  (c == "project_id" ? p + "::bigint" : c == "web_search_enabled" ? p + "::boolean" : p);
          has_mode = has_mode || c == "context_mode";
        }
        if (!has_mode) {  // new chats start in the configured mode
          cols += std::string(cols.empty() ? "" : ", ") + "context_mode";
          args.push_back(ctx.settings->get().at("context_mode").as_string());
          vals += std::string(vals.empty() ? "" : ", ") + "$" + std::to_string(args.size());
        }
        sql_json(ctx, std::move(cb),
                 "WITH ch AS (INSERT INTO chats (" + cols + ") VALUES (" + vals + ") RETURNING *) SELECT " +
                     kChatJson + "::text FROM ch",
                 args, {}, drogon::k201Created);
      },
      {Post});

  app.registerHandler(
      "/api/chats/{id}",
      [&ctx](const HttpRequestPtr&, Callback&& cb, const std::string& sid) {
        const auto id = path_id(sid, cb);
        if (!id) return;
        sql_json(ctx, std::move(cb), std::string("SELECT ") + kChatJson + "::text FROM chats ch WHERE ch.id = $1::bigint",
                 {std::to_string(*id)}, "no chat " + sid);
      },
      {Get});

  app.registerHandler(
      "/api/chats/{id}",
      [&ctx](const HttpRequestPtr& req, Callback&& cb, const std::string& sid) {
        const auto id = path_id(sid, cb);
        if (!id) return;
        auto body = json_body(req, cb);
        if (!body) return;
        auto fields = chat_fields(*body, ctx.settings->profile(), cb);
        if (!fields) return;
        SqlArgs args{std::to_string(*id)};
        std::string sets = "updated_at = now()";
        for (const auto& [c, v] : *fields) {
          args.push_back(v);
          const std::string p = "$" + std::to_string(args.size());
          sets += ", " + c + " = " + (c == "project_id" ? p + "::bigint" : c == "web_search_enabled" ? p + "::boolean" : p);
        }
        if (ctx.serving) ctx.serving->tokens.erase(*id);  // effort or mode may have changed
        sql_json(ctx, std::move(cb),
                 "WITH ch AS (UPDATE chats SET " + sets + " WHERE id = $1::bigint RETURNING *) SELECT " + kChatJson +
                     "::text FROM ch",
                 args, "no chat " + sid);
      },
      {Patch});

  app.registerHandler(
      "/api/chats/{id}",
      [&ctx](const HttpRequestPtr&, Callback&& cb, const std::string& sid) {
        const auto id = path_id(sid, cb);
        if (!id) return;
        if (ctx.serving && ctx.serving->busy.busy(*id)) {
          cb(json_error(drogon::k409Conflict, "chat_busy", "the chat has a turn queued or running; cancel it first"));
          return;
        }
        auto scb = std::make_shared<Callback>(std::move(cb));
        // The chat's runs (and replays of them) go by ON DELETE CASCADE;
        // their directories on disk are removed here (store/retention.h).
        sql_exec(ctx, scb,
                 "WITH doomed AS (SELECT r.engine_run_id FROM runs r WHERE r.chat_id = $1::bigint OR r.replay_of IN "
                 "(SELECT id FROM runs WHERE chat_id = $1::bigint)), d AS (DELETE FROM chats WHERE id = $1::bigint "
                 "RETURNING id) SELECT d.id, doomed.engine_run_id FROM d LEFT JOIN doomed ON true",
                 {std::to_string(*id)},
                 [&ctx, scb, id = *id, sid](const drogon::orm::Result& r) {
                   if (r.empty()) {
                     (*scb)(json_error(drogon::k404NotFound, "not_found", "no chat " + sid));
                     return;
                   }
                   if (ctx.retention) {
                     std::vector<std::string> runs;
                     for (const auto& row : r)
                       if (!row[1].isNull()) runs.push_back(row[1].as<std::string>());
                     run_blocking(ctx, [&ctx, runs = std::move(runs)] { ctx.retention->remove_runs(runs); });
                   }
                   if (ctx.serving) ctx.serving->tokens.erase(id);
                   (*scb)(drogon::HttpResponse::newHttpResponse(drogon::k204NoContent, drogon::CT_NONE));
                 });
      },
      {Delete});

  app.registerHandler(
      "/api/chats/{id}/messages",
      [&ctx](const HttpRequestPtr& req, Callback&& cb, const std::string& sid) {
        const auto id = path_id(sid, cb);
        if (!id) return;
        std::optional<std::int64_t> after, limit;
        try {
          after = int_param(req, "after_id");
          limit = int_param(req, "limit");
        } catch (const std::invalid_argument& e) {
          cb(json_error(drogon::k400BadRequest, "bad_request", e.what()));
          return;
        }
        sql_json(ctx, std::move(cb),
                 "SELECT CASE WHEN EXISTS (SELECT 1 FROM chats WHERE id = $1::bigint) THEN json_build_object("
                 "'messages', coalesce((SELECT json_agg(x ORDER BY x.id) FROM (SELECT m.id, m.role, m.content, "
                 "m.reasoning, m.tool_calls, m.citations, m.status, m.error, m.pinned, m.run_id, m.created_at, "
                 "m.turn_of, m.round, m.tool_call_id, m.tool_name, m.tool_result, m.summary_through, m.model_id, "
                 "(SELECT coalesce(json_agg(json_build_object('id', i.id, 'mime', i.mime, 'width', i.width, "
                 "'height', i.height, 'tokens', i.tokens, 'bytes', i.bytes, 'url', '/api/images/' || i.id) "
                 "ORDER BY i.ordinal), '[]'::json) FROM images i WHERE i.message_id = m.id) AS images "
                 "FROM messages m WHERE m.chat_id = $1::bigint AND m.id > coalesce($2::bigint, 0) "
                 "ORDER BY m.id LIMIT $3::int) x), '[]'::json))::text END",
                 {std::to_string(*id), opt(after), std::to_string(std::clamp<std::int64_t>(limit.value_or(500), 1, 5000))},
                 "no chat " + sid);
      },
      {Get});

  app.registerHandler(
      "/api/chats/{id}/messages",
      [&ctx](const HttpRequestPtr& req, Callback&& cb, const std::string& sid) {
        const auto id = path_id(sid, cb);
        if (!id) return;
        if (!ctx.serving) {
          cb(json_error(drogon::k503ServiceUnavailable, "unavailable", "generation is not enabled"));
          return;
        }
        post_message(ctx, req, std::move(cb), *id);
      },
      {Post});

  app.registerHandler(
      "/api/images/{id}",
      [&ctx](const HttpRequestPtr&, Callback&& cb, const std::string& sid) {
        const auto id = path_id(sid, cb);
        if (!id) return;
        run_blocking(ctx, [&ctx, cb = std::move(cb), id = *id, sid] {
          try {
            const auto r = worker_db(ctx.config.db_conninfo)
                               .exec("SELECT mime, encode(data, 'base64') FROM images WHERE id = $1",
                                     Params{std::to_string(id)});
            if (r.rows() == 0) {
              cb(json_error(drogon::k404NotFound, "not_found", "no image " + sid));
              return;
            }
            auto resp = drogon::HttpResponse::newHttpResponse();
            resp->setContentTypeString(r.at(0, 0));
            resp->addHeader("Cache-Control", "private, max-age=86400, immutable");
            resp->setBody(base64_decode(r.at(0, 1)));
            cb(resp);
          } catch (const std::exception& e) {
            cb(exception_response(e));
          }
        });
      },
      {Get});

  app.registerHandler(
      "/api/generation/cancel",
      [&ctx](const HttpRequestPtr& req, Callback&& cb) {
        auto body = json_body(req, cb);
        if (!body) return;
        if (!ctx.serving) {
          cb(json_error(drogon::k503ServiceUnavailable, "unavailable", "generation is not enabled"));
          return;
        }
        auto& q = *ctx.serving->queue;
        std::int64_t job = 0;
        bool ok = false;
        if (const auto* j = body->find("job_id")) {
          if (!j->is_int()) {
            cb(json_error(drogon::k400BadRequest, "bad_request", "job_id: an integer"));
            return;
          }
          job = j->as_int();
          ok = q.cancel(job);
        } else if (const auto* c = body->find("chat_id")) {
          if (!c->is_int()) {
            cb(json_error(drogon::k400BadRequest, "bad_request", "chat_id: an integer"));
            return;
          }
          const auto snap = q.snapshot();
          auto match = [&](const json::Value& entry) {
            const auto* ch = entry.is_object() ? entry.find("chat_id") : nullptr;
            return ch && ch->is_int() && ch->as_int() == c->as_int();
          };
          if (match(snap.at("active"))) job = snap.at("active").at("job_id").as_int();
          for (const char* list : {"waiting", "preparing"})
            for (const auto& w : snap.at(list).as_array())
              if (!job && match(w)) job = w.at("job_id").as_int();
          ok = job > 0 && q.cancel(job);
        } else {
          job = q.cancel_active();
          ok = job > 0;
        }
        json::Value out = json::Object{};
        out.set("cancelled", ok);
        out.set("job_id", job > 0 ? json::Value(job) : json::Value());
        cb(json_response(out));
      },
      {Post});

  app.registerHandler(
      "/api/queue",
      [&ctx](const HttpRequestPtr&, Callback&& cb) {
        if (!ctx.serving) {
          cb(json_error(drogon::k503ServiceUnavailable, "unavailable", "generation is not enabled"));
          return;
        }
        cb(json_response(ctx.serving->queue->snapshot()));
      },
      {Get});
}

}  // namespace doli::server
