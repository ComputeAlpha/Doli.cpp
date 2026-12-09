#include "api/documents.h"

#include <drogon/HttpAppFramework.h>
#include <drogon/MultiPart.h>

#include "agent/tables.h"
#include "common/log.h"
#include "db/pg.h"
#include "gen/worker_db.h"
#include "rag/aux.h"
#include "rag/ingest.h"
#include "rag/retrieval.h"
#include "store/settings.h"

namespace doli::server {

namespace {

using drogon::HttpRequestPtr;
using Params = std::vector<std::optional<std::string>>;

constexpr std::size_t kMaxFiles = 500;
constexpr std::size_t kMaxFileBytes = 4u << 20;

constexpr const char* kDocJson =
    "json_build_object('id', d.id, 'project_id', d.project_id, 'path', d.path, 'title', d.title, 'kind', d.kind, "
    "'status', d.status, 'error', d.error, 'bytes', d.bytes, 'line_count', d.line_count, 'token_count', d.token_count, "
    "'chunk_count', d.chunk_count, 'content_hash', d.content_hash, 'created_at', d.created_at, 'updated_at', "
    "d.updated_at, 'indexed_at', d.indexed_at)";

bool valid_utf8(const std::string& s) {
  std::size_t i = 0;
  while (i < s.size()) {
    const auto c = static_cast<unsigned char>(s[i]);
    if (c == 0) return false;
    if (c < 0x80) {
      ++i;
      continue;
    }
    const std::size_t n = (c >> 5) == 0x6 ? 1 : (c >> 4) == 0xE ? 2 : (c >> 3) == 0x1E ? 3 : 0;
    if (n == 0 || i + n >= s.size()) return false;
    for (std::size_t k = 1; k <= n; ++k)
      if ((static_cast<unsigned char>(s[i + k]) & 0xC0) != 0x80) return false;
    i += n + 1;
  }
  return true;
}

struct NewDoc {
  std::string path, content, kind;
};

// The documents of an upload, or responds 400.
std::optional<std::vector<NewDoc>> parse_documents(const HttpRequestPtr& req, const Callback& cb) {
  auto bad = [&](const std::string& m) {
    cb(json_error(drogon::k400BadRequest, "bad_request", m));
    return std::nullopt;
  };
  std::vector<std::pair<std::string, std::string>> raw;  // path, content
  if (req->getHeader("content-type").rfind("multipart/form-data", 0) == 0) {
    drogon::MultiPartParser mp;
    if (mp.parse(req) != 0) return bad("unreadable multipart body");
    const auto& params = mp.getParameters();
    const auto& files = mp.getFiles();
    json::Value paths;
    std::string prefix;
    if (const auto it = params.find("paths"); it != params.end()) {
      try {
        paths = json::parse(it->second);
      } catch (const std::exception&) {
        return bad("paths: a JSON array of strings");
      }
      if (!paths.is_array() || paths.size() != files.size()) return bad("paths: one string per file");
    }
    if (const auto it = params.find("prefix"); it != params.end()) prefix = it->second;
    for (std::size_t i = 0; i < files.size(); ++i) {
      std::string p = paths.is_array() && paths.as_array()[i].is_string() ? paths.as_array()[i].as_string()
                                                                            : files[i].getFileName();
      if (!prefix.empty()) p = prefix + "/" + p;
      raw.emplace_back(p, std::string(files[i].fileData(), files[i].fileLength()));
    }
  } else {
    auto b = json_body(req, cb);
    if (!b) return std::nullopt;
    auto one = [&](const json::Value& v) -> bool {
      const auto* p = v.is_object() ? v.find("path") : nullptr;
      const auto* c = v.is_object() ? v.find("content") : nullptr;
      if (!p || !p->is_string() || !c || !c->is_string()) return false;
      for (const auto& [k, x] : v.as_object())
        if (k != "path" && k != "content") return false;
      raw.emplace_back(p->as_string(), c->as_string());
      return true;
    };
    if (const auto* ds = b->find("documents")) {
      if (!ds->is_array() || b->size() != 1) return bad("documents: an array of {path, content}");
      for (const auto& d : ds->as_array())
        if (!one(d)) return bad("documents: an array of {path, content}");
    } else if (!one(*b)) {
      return bad("expected {path, content} or {documents: [{path, content}, ...]}");
    }
  }
  if (raw.empty()) return bad("no document in the request");
  if (raw.size() > kMaxFiles) return bad("at most " + std::to_string(kMaxFiles) + " documents per request");
  std::vector<NewDoc> out;
  for (auto& [p, content] : raw) {
    NewDoc d;
    d.path = rag::clean_path(p);
    if (d.path.empty()) return bad("\"" + p + "\": not a usable relative path");
    d.kind = rag::document_kind(d.path);
    if (d.kind.empty()) return bad(d.path + ": only .md, .mdx and .markdown files are accepted");
    if (content.size() > kMaxFileBytes) return bad(d.path + ": larger than 4 MiB");
    if (content.rfind("\xEF\xBB\xBF", 0) == 0) content.erase(0, 3);
    if (!valid_utf8(content)) return bad(d.path + ": not UTF-8 text");
    d.content = std::move(content);
    out.push_back(std::move(d));
  }
  return out;
}

void internal(const Callback& cb, const std::exception& e) {
  log::error("http: documents: {}", e.what());
  cb(json_error(drogon::k500InternalServerError, "internal", e.what()));
}

}  // namespace

void register_document_routes(AppContext& ctx) {
  auto& app = drogon::app();
  using drogon::Delete;
  using drogon::Get;
  using drogon::Post;

  app.registerHandler(
      "/api/projects/{id}/documents",
      [&ctx](const HttpRequestPtr& req, Callback&& cb, const std::string& sid) {
        const auto id = path_id(sid, cb);
        if (!id) return;
        auto docs = parse_documents(req, cb);
        if (!docs) return;
        run_blocking(ctx, [&ctx, cb = std::move(cb), id = *id, sid, docs = std::move(*docs)] {
          try {
            auto& db = worker_db(ctx.config.db_conninfo);
            if (db.exec("SELECT 1 FROM projects WHERE id = $1", Params{std::to_string(id)}).rows() == 0) {
              cb(json_error(drogon::k404NotFound, "not_found", "no project " + sid));
              return;
            }
            json::Value out = json::Array{};
            bool any = false;
            db.exec("BEGIN");
            try {
              for (const auto& d : docs) {
                const auto r = db.exec(
                    "INSERT INTO documents (project_id, path, content, content_hash, kind, bytes, status) "
                    "VALUES ($1, $2, $3, encode(sha256(convert_to($3, 'UTF8')), 'hex'), $4, $5, 'pending') "
                    "ON CONFLICT (project_id, path) DO UPDATE SET content = EXCLUDED.content, "
                    "content_hash = EXCLUDED.content_hash, kind = EXCLUDED.kind, bytes = EXCLUDED.bytes, "
                    "status = CASE WHEN documents.content_hash = EXCLUDED.content_hash AND documents.status <> 'error' "
                    "THEN documents.status ELSE 'pending' END, "
                    "error = CASE WHEN documents.content_hash = EXCLUDED.content_hash AND documents.status <> 'error' "
                    "THEN documents.error END, "
                    "updated_at = CASE WHEN documents.content_hash = EXCLUDED.content_hash AND documents.status <> "
                    "'error' THEN documents.updated_at ELSE now() END "
                    "RETURNING id, status, xmax = 0, updated_at = now()",
                    Params{std::to_string(id), d.path, d.content, d.kind, std::to_string(d.content.size())});
                json::Value v = json::Object{};
                v.set("id", static_cast<std::int64_t>(std::stoll(r.at(0, 0))));
                v.set("path", d.path);
                v.set("status", r.at(0, 1));
                const bool created = r.at(0, 2) == "t", changed = r.at(0, 3) == "t";
                v.set("change", created ? "created" : changed ? "updated" : "unchanged");
                any = any || created || changed;
                out.push_back(v);
              }
              db.exec("UPDATE projects SET updated_at = now() WHERE id = $1", Params{std::to_string(id)});
              db.exec("COMMIT");
            } catch (...) {
              try {
                db.exec("ROLLBACK");
              } catch (...) {
              }
              throw;
            }
            if (any && ctx.ingest) ctx.ingest->wake();
            json::Value body = json::Object{};
            body.set("documents", out);
            cb(json_response(body, drogon::k202Accepted));
          } catch (const std::exception& e) {
            internal(cb, e);
          }
        });
      },
      {Post});

  app.registerHandler(
      "/api/projects/{id}/documents",
      [&ctx](const HttpRequestPtr&, Callback&& cb, const std::string& sid) {
        const auto id = path_id(sid, cb);
        if (!id) return;
        sql_json(ctx, std::move(cb),
                 std::string("SELECT json_build_object('documents', coalesce((SELECT json_agg(") + kDocJson +
                     " ORDER BY d.path) FROM documents d WHERE d.project_id = p.id), '[]'::json), 'counts', "
                     "(SELECT json_build_object('pending', count(*) FILTER (WHERE status = 'pending'), 'indexing', "
                     "count(*) FILTER (WHERE status = 'indexing'), 'ready', count(*) FILTER (WHERE status = 'ready'), "
                     "'error', count(*) FILTER (WHERE status = 'error')) FROM documents WHERE project_id = p.id))::text "
                     "FROM projects p WHERE p.id = $1::bigint",
                 {std::to_string(*id)}, "no project " + sid);
      },
      {Get});

  app.registerHandler(
      "/api/documents/{id}",
      [&ctx](const HttpRequestPtr& req, Callback&& cb, const std::string& sid) {
        const auto id = path_id(sid, cb);
        if (!id) return;
        const std::string c = req->getParameter("content");
        const bool with_content = c == "true" || c == "1";
        sql_json(ctx, std::move(cb),
                 std::string("SELECT (") + kDocJson +
                     "::jsonb || jsonb_build_object('front_matter', d.front_matter, 'outline', d.outline, "
                     "'index_params', d.index_params, 'chunks', coalesce((SELECT jsonb_agg(jsonb_build_object('id', "
                     "c.id, 'ordinal', c.ordinal, 'heading_path', c.heading_path, 'line_start', c.line_start, "
                     "'line_end', c.line_end, 'token_count', c.token_count) ORDER BY c.ordinal) FROM chunks c WHERE "
                     "c.document_id = d.id), '[]'::jsonb))" +
                     (with_content ? " || jsonb_build_object('content', d.content)" : "") +
                     ")::text FROM documents d WHERE d.id = $1::bigint",
                 {std::to_string(*id)}, "no document " + sid);
      },
      {Get});

  app.registerHandler(
      "/api/documents/{id}",
      [&ctx](const HttpRequestPtr&, Callback&& cb, const std::string& sid) {
        const auto id = path_id(sid, cb);
        if (!id) return;
        run_blocking(ctx, [&ctx, cb = std::move(cb), id = *id, sid] {
          try {
            auto& db = worker_db(ctx.config.db_conninfo);
            db.exec("BEGIN");
            try {
              const auto d = db.exec("SELECT project_id FROM documents WHERE id = $1 FOR UPDATE",
                                     Params{std::to_string(id)});
              if (d.rows() == 0) {
                db.exec("ROLLBACK");
                cb(json_error(drogon::k404NotFound, "not_found", "no document " + sid));
                return;
              }
              drop_document_tables(db, std::stoll(d.at(0, 0)), id);
              db.exec("DELETE FROM documents WHERE id = $1", Params{std::to_string(id)});
              db.exec("COMMIT");
            } catch (...) {
              try {
                db.exec("ROLLBACK");
              } catch (...) {
              }
              throw;
            }
            cb(drogon::HttpResponse::newHttpResponse(drogon::k204NoContent, drogon::CT_NONE));
          } catch (const std::exception& e) {
            internal(cb, e);
          }
        });
      },
      {Delete});

  app.registerHandler(
      "/api/documents/{id}/reindex",
      [&ctx](const HttpRequestPtr& req, Callback&& cb, const std::string& sid) {
        const auto id = path_id(sid, cb);
        if (!id) return;
        auto body = json_body(req, cb);
        if (!body) return;
        bool full = false;
        for (const auto& [k, v] : body->as_object()) {
          if (k == "full" && v.is_bool()) {
            full = v.as_bool();
          } else {
            cb(json_error(drogon::k400BadRequest, "bad_request", k + ": unknown or mistyped field"));
            return;
          }
        }
        run_blocking(ctx, [&ctx, cb = std::move(cb), id = *id, sid, full] {
          try {
            auto& db = worker_db(ctx.config.db_conninfo);
            const auto r = db.exec(std::string("WITH d AS (UPDATE documents SET status = 'pending', error = NULL, "
                                               "updated_at = now() WHERE id = $1 RETURNING *) SELECT ") +
                                       kDocJson + "::text FROM d",
                                   Params{std::to_string(id)});
            if (r.rows() == 0) {
              cb(json_error(drogon::k404NotFound, "not_found", "no document " + sid));
              return;
            }
            if (full) db.exec("UPDATE chunks SET embed_hash = NULL WHERE document_id = $1", Params{std::to_string(id)});
            if (ctx.ingest) ctx.ingest->wake();
            cb(raw_json_response(r.at(0, 0), drogon::k202Accepted));
          } catch (const std::exception& e) {
            internal(cb, e);
          }
        });
      },
      {Post});

  app.registerHandler(
      "/api/projects/{id}/search",
      [&ctx](const HttpRequestPtr& req, Callback&& cb, const std::string& sid) {
        const auto id = path_id(sid, cb);
        if (!id) return;
        auto body = json_body(req, cb);
        if (!body) return;
        std::string query;
        std::optional<int> k;
        bool rerank = true;
        for (const auto& [key, v] : body->as_object()) {
          if (key == "query" && v.is_string() && !v.as_string().empty() && v.as_string().size() <= 4000) {
            query = v.as_string();
          } else if (key == "k" && v.is_int() && v.as_int() >= 1 && v.as_int() <= 50) {
            k = static_cast<int>(v.as_int());
          } else if (key == "rerank" && v.is_bool()) {
            rerank = v.as_bool();
          } else {
            cb(json_error(drogon::k400BadRequest, "bad_request",
                          key + ": query (1-4000 bytes), k (1-50) and rerank (bool) are accepted"));
            return;
          }
        }
        if (query.empty()) {
          cb(json_error(drogon::k400BadRequest, "bad_request", "query: required"));
          return;
        }
        run_blocking(ctx, [&ctx, cb = std::move(cb), id = *id, sid, query, k, rerank] {
          try {
            auto& db = worker_db(ctx.config.db_conninfo);
            if (db.exec("SELECT 1 FROM projects WHERE id = $1", Params{std::to_string(id)}).rows() == 0) {
              cb(json_error(drogon::k404NotFound, "not_found", "no project " + sid));
              return;
            }
            const json::Value settings = ctx.settings->get();
            rag::SearchOptions o = rag::search_options(settings);
            if (k) o.keep = *k;
            o.rerank = rerank;
            const auto aux = rag::aux_client(ctx.supervisor, std::chrono::seconds(5));
            const auto res = rag::search(db, aux, id, query, o, nullptr);
            json::Value out = res.to_json(true);
            out.set("context", rag::format_passages(
                                   res, static_cast<int>(settings.at("retrieval").at("context_tokens").as_int()),
                                   nullptr, false));
            cb(json_response(out));
          } catch (const std::exception& e) {
            internal(cb, e);
          }
        });
      },
      {Post});
}

}  // namespace doli::server
