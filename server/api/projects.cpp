#include "api/projects.h"

#include <drogon/HttpAppFramework.h>
#include <drogon/MultiPart.h>

#include "agent/tables.h"
#include "common/log.h"
#include "db/pg.h"
#include "gen/serving.h"
#include "gen/worker_db.h"
#include "rag/retrieval.h"
#include "store/retention.h"

namespace doli::server {

namespace {

using drogon::HttpRequestPtr;
using Params = std::vector<std::optional<std::string>>;

constexpr const char* kProjectJson =
    "json_build_object('id', p.id, 'name', p.name, 'description', p.description, 'settings', p.settings, "
    "'eval', p.eval, 'created_at', p.created_at, 'updated_at', p.updated_at, "
    "'chat_count', (SELECT count(*) FROM chats c WHERE c.project_id = p.id), "
    "'document_count', (SELECT count(*) FROM documents d WHERE d.project_id = p.id), "
    "'table_count', (SELECT count(*) FROM project_tables t WHERE t.project_id = p.id))";

// Validated columns of a project body, or responds 400.
std::optional<std::vector<std::pair<std::string, std::optional<std::string>>>> project_fields(
    const json::Value& body, const Callback& cb, bool create) {
  std::vector<std::pair<std::string, std::optional<std::string>>> out;
  auto bad = [&](const std::string& m) {
    cb(json_error(drogon::k400BadRequest, "bad_request", m));
    return std::nullopt;
  };
  bool has_name = false;
  for (const auto& [k, v] : body.as_object()) {
    if (k == "name") {
      if (!v.is_string() || v.as_string().empty() || v.as_string().size() > 200) return bad("name: 1-200 characters");
      has_name = true;
      out.emplace_back("name", v.as_string());
    } else if (k == "description") {
      if (!v.is_string() || v.as_string().size() > 10000) return bad("description: a string up to 10,000 characters");
      out.emplace_back("description", v.as_string());
    } else if (k == "settings") {
      if (!v.is_object()) return bad("settings: an object");
      out.emplace_back("settings", json::dump(v));
    } else {
      return bad(k + ": unknown field");
    }
  }
  if (create && !has_name) return bad("name: required");
  if (!create && out.empty()) return bad("nothing to change");
  return out;
}

drogon::HttpStatusCode table_status(const std::string& code) {
  return code == "not_found"     ? drogon::k404NotFound
         : code == "conflict"    ? drogon::k409Conflict
         : code == "unavailable" ? drogon::k503ServiceUnavailable
                                 : drogon::k400BadRequest;
}

struct Upload {
  std::string name, file_name, csv;
};

// The CSV files of a request, or responds 400.
std::optional<std::pair<std::vector<Upload>, bool>> parse_upload(const HttpRequestPtr& req, const Callback& cb) {
  auto bad = [&](const std::string& m) {
    cb(json_error(drogon::k400BadRequest, "bad_request", m));
    return std::nullopt;
  };
  std::vector<Upload> files;
  bool replace = false;
  if (req->getHeader("content-type").rfind("multipart/form-data", 0) == 0) {
    drogon::MultiPartParser mp;
    if (mp.parse(req) != 0) return bad("unreadable multipart body");
    const auto& params = mp.getParameters();
    std::string name;
    if (const auto it = params.find("name"); it != params.end()) name = it->second;
    if (const auto it = params.find("replace"); it != params.end()) replace = it->second == "true" || it->second == "1";
    for (const auto& f : mp.getFiles()) {
      files.push_back({mp.getFiles().size() == 1 ? name : std::string(), f.getFileName(),
                       std::string(f.fileData(), f.fileLength())});
    }
  } else {
    auto b = json_body(req, cb);
    if (!b) return std::nullopt;
    Upload u;
    for (const auto& [k, v] : b->as_object()) {
      if (k == "csv" && v.is_string()) u.csv = v.as_string();
      else if (k == "file_name" && v.is_string()) u.file_name = v.as_string();
      else if (k == "name" && v.is_string()) u.name = v.as_string();
      else if (k == "replace" && v.is_bool()) replace = v.as_bool();
      else return bad(k + ": unknown or mistyped field");
    }
    if (u.csv.empty()) return bad("csv: required");
    if (u.name.empty() && u.file_name.empty()) return bad("name or file_name: required");
    files.push_back(std::move(u));
  }
  if (files.empty()) return bad("no CSV file in the request");
  for (const auto& f : files) {
    // The HTTP layer already refuses bodies over 64 MiB (413); this guards a
    // larger limit there from silently admitting bigger tables.
    if (f.csv.size() > (64u << 20)) return bad(f.file_name + ": larger than 64 MiB");
  }
  return std::make_pair(std::move(files), replace);
}

}  // namespace

void register_project_routes(AppContext& ctx) {
  auto& app = drogon::app();
  using drogon::Delete;
  using drogon::Get;
  using drogon::Patch;
  using drogon::Post;

  app.registerHandler(
      "/api/projects",
      [&ctx](const HttpRequestPtr&, Callback&& cb) {
        sql_json(ctx, std::move(cb),
                 std::string("SELECT json_build_object('projects', coalesce(json_agg(") + kProjectJson +
                     " ORDER BY p.updated_at DESC, p.id DESC), '[]'::json))::text FROM projects p WHERE NOT p.eval",
                 {});
      },
      {Get});

  app.registerHandler(
      "/api/projects",
      [&ctx](const HttpRequestPtr& req, Callback&& cb) {
        auto body = json_body(req, cb);
        if (!body) return;
        auto f = project_fields(*body, cb, true);
        if (!f) return;
        std::string cols, vals;
        SqlArgs args;
        for (const auto& [c, v] : *f) {
          cols += (cols.empty() ? "" : ", ") + c;
          args.push_back(v);
          vals += std::string(vals.empty() ? "" : ", ") + "$" + std::to_string(args.size()) +
                  (c == "settings" ? "::jsonb" : "");
        }
        sql_json(ctx, std::move(cb),
                 "WITH p AS (INSERT INTO projects (" + cols + ") VALUES (" + vals + ") RETURNING *) SELECT " +
                     kProjectJson + "::text FROM p",
                 args, {}, drogon::k201Created);
      },
      {Post});

  app.registerHandler(
      "/api/projects/{id}",
      [&ctx](const HttpRequestPtr&, Callback&& cb, const std::string& sid) {
        const auto id = path_id(sid, cb);
        if (!id) return;
        sql_json(ctx, std::move(cb),
                 std::string("SELECT ") + kProjectJson + "::text FROM projects p WHERE p.id = $1::bigint",
                 {std::to_string(*id)}, "no project " + sid);
      },
      {Get});

  app.registerHandler(
      "/api/projects/{id}",
      [&ctx](const HttpRequestPtr& req, Callback&& cb, const std::string& sid) {
        const auto id = path_id(sid, cb);
        if (!id) return;
        auto body = json_body(req, cb);
        if (!body) return;
        auto f = project_fields(*body, cb, false);
        if (!f) return;
        std::string sets = "updated_at = now()";
        SqlArgs args = {std::to_string(*id)};
        for (const auto& [c, v] : *f) {
          args.push_back(v);
          sets += ", " + c + " = $" + std::to_string(args.size()) + (c == "settings" ? "::jsonb" : "");
        }
        sql_json(ctx, std::move(cb),
                 "WITH p AS (UPDATE projects SET " + sets + " WHERE id = $1::bigint RETURNING *) SELECT " +
                     kProjectJson + "::text FROM p",
                 args, "no project " + sid);
      },
      {Patch});

  app.registerHandler(
      "/api/projects/{id}",
      [&ctx](const HttpRequestPtr&, Callback&& cb, const std::string& sid) {
        const auto id = path_id(sid, cb);
        if (!id) return;
        run_blocking(ctx, [&ctx, cb = std::move(cb), id = *id, sid] {
          try {
            auto& db = worker_db(ctx.config.db_conninfo);
            if (ctx.serving) {
              const auto chats = db.exec("SELECT id FROM chats WHERE project_id = $1", Params{std::to_string(id)});
              for (int i = 0; i < chats.rows(); ++i) {
                if (ctx.serving->busy.busy(std::stoll(chats.at(i, 0)))) {
                  cb(json_error(drogon::k409Conflict, "chat_busy",
                                "a chat of this project has a turn queued or running; wait for it or cancel it"));
                  return;
                }
              }
            }
            const auto runs = db.exec(
                "SELECT r.engine_run_id FROM runs r WHERE r.engine_run_id IS NOT NULL AND (r.chat_id IN "
                "(SELECT id FROM chats WHERE project_id = $1) OR r.replay_of IN (SELECT r2.id FROM runs r2 JOIN chats c "
                "ON c.id = r2.chat_id WHERE c.project_id = $1))",
                Params{std::to_string(id)});
            const auto r = db.exec("DELETE FROM projects WHERE id = $1 RETURNING id", Params{std::to_string(id)});
            if (r.rows() == 0) {
              cb(json_error(drogon::k404NotFound, "not_found", "no project " + sid));
              return;
            }
            if (ctx.retention) {
              std::vector<std::string> ids;
              for (int i = 0; i < runs.rows(); ++i) ids.push_back(runs.at(i, 0));
              ctx.retention->remove_runs(ids);  // the chats' runs went by ON DELETE CASCADE
            }
            try {
              gc_sandboxes(db);
              rag::drop_vector_index(db, id);
            } catch (const db::PgError& e) {
              log::warn("projects: cleanup: {}", e.what());
            }
            cb(drogon::HttpResponse::newHttpResponse(drogon::k204NoContent, drogon::CT_NONE));
          } catch (const std::exception& e) {
            cb(exception_response(e));
          }
        });
      },
      {Delete});

  app.registerHandler(
      "/api/projects/{id}/tables",
      [&ctx](const HttpRequestPtr&, Callback&& cb, const std::string& sid) {
        const auto id = path_id(sid, cb);
        if (!id) return;
        run_blocking(ctx, [&ctx, cb = std::move(cb), id = *id, sid] {
          try {
            auto& db = worker_db(ctx.config.db_conninfo);
            if (db.exec("SELECT 1 FROM projects WHERE id = $1", Params{std::to_string(id)}).rows() == 0) {
              cb(json_error(drogon::k404NotFound, "not_found", "no project " + sid));
              return;
            }
            json::Value tables = json::Array{};
            for (const auto& t : list_tables(db, id)) tables.push_back(t.to_json());
            json::Value out = json::Object{};
            out.set("tables", tables);
            out.set("sandbox", sandbox_supported(db));
            cb(json_response(out));
          } catch (const std::exception& e) {
            cb(exception_response(e));
          }
        });
      },
      {Get});

  app.registerHandler(
      "/api/projects/{id}/tables",
      [&ctx](const HttpRequestPtr& req, Callback&& cb, const std::string& sid) {
        const auto id = path_id(sid, cb);
        if (!id) return;
        auto up = parse_upload(req, cb);
        if (!up) return;
        run_blocking(ctx, [&ctx, cb = std::move(cb), id = *id, up = std::move(*up)] {
          try {
            auto& db = worker_db(ctx.config.db_conninfo);
            json::Value tables = json::Array{};
            for (const auto& f : up.first) {
              tables.push_back(import_csv(db, id, f.name, f.file_name, f.csv, up.second).to_json());
            }
            if (ctx.serving) ctx.serving->tokens.clear();  // tool declarations changed
            json::Value out = json::Object{};
            out.set("tables", tables);
            cb(json_response(out, drogon::k201Created));
          } catch (const TableError& e) {
            cb(json_error(table_status(e.code()), e.code(), e.what()));
          } catch (const std::exception& e) {
            cb(exception_response(e));
          }
        });
      },
      {Post});

  app.registerHandler(
      "/api/projects/{id}/tables/{name}",
      [&ctx](const HttpRequestPtr&, Callback&& cb, const std::string& sid, const std::string& name) {
        const auto id = path_id(sid, cb);
        if (!id) return;
        run_blocking(ctx, [&ctx, cb = std::move(cb), id = *id, name] {
          try {
            auto& db = worker_db(ctx.config.db_conninfo);
            for (const auto& t : list_tables(db, id)) {
              if (t.name != name) continue;
              const auto schema = db.exec("SELECT schema FROM table_query_roles WHERE project_id = $1",
                                          Params{std::to_string(id)});
              json::Value out = t.to_json();
              json::Value rows = json::Array{};
              if (schema.rows() > 0) {
                const auto r = db.exec("SELECT * FROM " + db.quote_ident(schema.at(0, 0)) + "." + db.quote_ident(name) +
                                       " LIMIT 20");
                for (int i = 0; i < r.rows(); ++i) {
                  json::Value row = json::Array{};
                  for (int j = 0; j < r.columns(); ++j) {
                    const auto v = r.get(i, j);
                    row.push_back(v ? json::Value(*v) : json::Value());
                  }
                  rows.push_back(row);
                }
              }
              out.set("preview", rows);
              cb(json_response(out));
              return;
            }
            cb(json_error(drogon::k404NotFound, "not_found", "no table " + name));
          } catch (const std::exception& e) {
            cb(exception_response(e));
          }
        });
      },
      {Get});

  app.registerHandler(
      "/api/projects/{id}/tables/{name}",
      [&ctx](const HttpRequestPtr&, Callback&& cb, const std::string& sid, const std::string& name) {
        const auto id = path_id(sid, cb);
        if (!id) return;
        run_blocking(ctx, [&ctx, cb = std::move(cb), id = *id, name] {
          try {
            drop_table(worker_db(ctx.config.db_conninfo), id, name);
            if (ctx.serving) ctx.serving->tokens.clear();
            cb(drogon::HttpResponse::newHttpResponse(drogon::k204NoContent, drogon::CT_NONE));
          } catch (const TableError& e) {
            cb(json_error(table_status(e.code()), e.code(), e.what()));
          } catch (const std::exception& e) {
            cb(exception_response(e));
          }
        });
      },
      {Delete});
}

}  // namespace doli::server
