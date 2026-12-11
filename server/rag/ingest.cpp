#include "rag/ingest.h"

#include <algorithm>
#include <cstdio>
#include <map>
#include <set>

#include "agent/tables.h"
#include "common/log.h"
#include "gen/worker_db.h"
#include "rag/chunker.h"
#include "rag/markdown.h"
#include "rag/retrieval.h"
#include "store/settings.h"
#include "supervisor/engine_client.h"

namespace doli::server::rag {

namespace {

using Params = std::vector<std::optional<std::string>>;
using Clock = std::chrono::steady_clock;

constexpr std::size_t kEmbedBatch = 8;

std::string hash_hex(const std::string& s) {
  std::uint64_t h = 1469598103934665603ull;
  for (unsigned char c : s) h = (h ^ c) * 1099511628211ull;
  char b[17];
  std::snprintf(b, sizeof b, "%016llx", static_cast<unsigned long long>(h));
  return b;
}

void rollback(db::PgConnection& c) {
  try {
    c.exec("ROLLBACK");
  } catch (...) {
  }
}

std::string json_strings(const std::vector<std::string>& v) {
  json::Value a = json::Array{};
  for (const auto& s : v) a.push_back(s);
  return json::dump(a);
}

std::string stem_of(const std::string& path) {
  std::string s = path;
  if (const auto slash = s.rfind('/'); slash != std::string::npos) s = s.substr(slash + 1);
  if (const auto dot = s.rfind('.'); dot != std::string::npos && dot > 0) s = s.substr(0, dot);
  return s;
}

}  // namespace

std::string document_kind(const std::string& path) {
  std::string ext;
  if (const auto dot = path.rfind('.'); dot != std::string::npos) ext = path.substr(dot + 1);
  std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
  if (ext == "md" || ext == "markdown") return "md";
  if (ext == "mdx") return "mdx";
  return "";
}

std::string clean_path(const std::string& in) {
  std::string p = in;
  std::replace(p.begin(), p.end(), '\\', '/');
  std::vector<std::string> parts;
  std::size_t a = 0;
  while (a <= p.size()) {
    const auto b = p.find('/', a);
    const std::string part = p.substr(a, b == std::string::npos ? std::string::npos : b - a);
    if (part == "..") return "";
    if (!part.empty() && part != ".") parts.push_back(part);
    if (b == std::string::npos) break;
    a = b + 1;
  }
  std::string out;
  for (const auto& part : parts) {
    for (unsigned char ch : part)
      if (ch < 0x20) return "";
    out += (out.empty() ? "" : "/") + part;
  }
  if (out.empty() || out.size() > 500) return "";
  return out;
}

IndexOutcome index_document(db::PgConnection& c, AuxModels& aux, std::int64_t document_id, const json::Value& settings,
                            const std::function<bool()>& stop) {
  const auto t0 = Clock::now();
  IndexOutcome out;
  const std::string did = std::to_string(document_id);
  const auto d = c.exec(
      "UPDATE documents SET status = 'indexing', error = NULL WHERE id = $1 AND status IN ('pending', 'indexing') "
      "RETURNING project_id, path, kind, content, content_hash",
      Params{did});
  if (d.rows() == 0) return out;
  const std::int64_t project = std::stoll(d.at(0, 0));
  const std::string pid = std::to_string(project);
  const std::string path = d.at(0, 1), kind = d.at(0, 2), content = d.at(0, 3), hash = d.at(0, 4);
  const auto& rs = settings.at("retrieval");
  const std::string ts_config = rs.at("ts_config").as_string();

  const Document doc = parse_document(content, kind == "mdx", path);
  ChunkOptions co;
  co.max_tokens = static_cast<int>(rs.at("chunk_tokens").as_int());
  co.overlap = static_cast<int>(rs.at("chunk_overlap").as_int());
  const auto chunks = chunk_document(doc, [&](const std::string& s) { return aux.count_tokens(s); }, co);
  if (stop()) return out;
  const int doc_tokens = content.empty() ? 0 : aux.count_tokens(content);

  // Vectors: reused when the embedded text is unchanged.
  std::vector<std::string> inputs, hashes;
  for (const auto& ch : chunks) {
    inputs.push_back(embedding_text(doc.title, ch));
    hashes.push_back(hash_hex(inputs.back()));
  }
  std::map<std::string, std::string> reuse;
  if (!hashes.empty()) {
    const auto r = c.exec(
        "SELECT DISTINCT ON (embed_hash) embed_hash, embedding::text FROM chunks WHERE document_id = $1 "
        "AND embed_hash IN (SELECT json_array_elements_text($2::json)) AND embedding IS NOT NULL",
        Params{did, json_strings(hashes)});
    for (int i = 0; i < r.rows(); ++i) reuse[r.at(i, 0)] = r.at(i, 1);
  }
  std::vector<std::string> vectors(chunks.size());
  std::vector<std::size_t> todo;
  for (std::size_t i = 0; i < chunks.size(); ++i) {
    if (const auto it = reuse.find(hashes[i]); it != reuse.end()) {
      vectors[i] = it->second;
      ++out.reused;
    } else {
      todo.push_back(i);
    }
  }
  for (std::size_t b = 0; b < todo.size(); b += kEmbedBatch) {
    if (stop()) return out;
    std::vector<std::string> batch;
    for (std::size_t k = b; k < std::min(todo.size(), b + kEmbedBatch); ++k) batch.push_back(inputs[todo[k]]);
    const auto e = aux.embed(batch, stop);
    if (!e) return out;
    for (std::size_t k = 0; k < e->size(); ++k) {
      if ((*e)[k].size() != 1024)
        throw IngestError("the embedding model returned " + std::to_string((*e)[k].size()) +
                          "-dim vectors; the database stores 1024");
      vectors[todo[b + k]] = vector_literal((*e)[k]);
    }
    out.embedded += static_cast<int>(e->size());
  }

  ensure_vector_index(c, project);
  const bool tables_ok = !doc.tables.empty() && sandbox_supported(c);
  c.exec("BEGIN");
  try {
    const auto cur = c.exec("SELECT content_hash FROM documents WHERE id = $1 FOR UPDATE", Params{did});
    if (cur.rows() == 0) {  // deleted meanwhile
      rollback(c);
      return out;
    }
    if (cur.at(0, 0) != hash) {  // changed meanwhile: index the new content next
      c.exec("UPDATE documents SET status = 'pending' WHERE id = $1", Params{did});
      c.exec("COMMIT");
      return out;
    }
    c.exec("DELETE FROM chunks WHERE document_id = $1", Params{did});
    for (std::size_t i = 0; i < chunks.size(); ++i) {
      const auto& ch = chunks[i];
      c.exec(
          "INSERT INTO chunks (document_id, project_id, ordinal, heading_path, line_start, line_end, token_count, text, "
          "tsv, embedding, embed_hash) VALUES ($1, $2, $3, ARRAY(SELECT json_array_elements_text($4::json)), $5, $6, $7, "
          "$8, setweight(to_tsvector($9::regconfig, $10), 'A') || to_tsvector($9::regconfig, $8), $11::vector, $12)",
          Params{did, pid, std::to_string(ch.ordinal), json_strings(ch.heading_path), std::to_string(ch.line_start),
                 std::to_string(ch.line_end), std::to_string(ch.tokens), ch.text, ts_config,
                 context_line(doc.title, ch.heading_path), vectors[i], hashes[i]});
    }
    // Markdown tables for table_query.
    if (tables_ok) {
      drop_document_tables(c, project, document_id);
      std::set<std::string> names;
      const auto ex = c.exec("SELECT name FROM project_tables WHERE project_id = $1", Params{pid});
      for (int i = 0; i < ex.rows(); ++i) names.insert(ex.at(i, 0));
      for (const auto& t : doc.tables) {
        if (t.rows.empty() || t.header.empty()) continue;
        const std::string where = t.heading_path.empty() ? std::string("table") : t.heading_path.back();
        std::string base = sanitize_identifier(stem_of(path) + "_" + where, "table");
        if (base.size() > 56) base.resize(56);
        std::string name = base;
        for (int n = 2; names.count(name); ++n) name = base + "_" + std::to_string(n);
        CsvData data;
        data.header = t.header;
        for (const auto& row : t.rows) {
          std::vector<std::optional<std::string>> r;
          for (const auto& cell : row) r.push_back(cell.empty() ? std::nullopt : std::optional<std::string>(cell));
          data.rows.push_back(std::move(r));
        }
        c.exec("SAVEPOINT md_table");
        try {
          create_table(c, project, name, "markdown",
                       path + ":" + std::to_string(t.line_start) + "-" + std::to_string(t.line_end), document_id, data,
                       false);
          c.exec("RELEASE SAVEPOINT md_table");
          names.insert(name);
          ++out.tables;
        } catch (const std::exception& e) {
          c.exec("ROLLBACK TO SAVEPOINT md_table");
          log::warn("ingest: {} lines {}-{}: table not loaded: {}", path, t.line_start, t.line_end, e.what());
        }
      }
    }
    json::Value params = json::Object{};
    params.set("chunk_tokens", co.max_tokens);
    params.set("chunk_overlap", co.overlap);
    params.set("ts_config", ts_config);
    c.exec(
        "UPDATE documents SET status = 'ready', error = NULL, title = $2, front_matter = $3::jsonb, outline = $4::jsonb, "
        "line_count = $5, token_count = $6, chunk_count = $7, index_params = $8::jsonb, indexed_at = now() WHERE id = $1",
        Params{did, doc.title, json::dump(doc.front_matter), json::dump(outline_json(doc.outline)),
               std::to_string(doc.line_count()), std::to_string(doc_tokens), std::to_string(chunks.size()),
               json::dump(params)});
    c.exec("COMMIT");
  } catch (...) {
    rollback(c);
    throw;
  }
  out.indexed = true;
  out.chunks = static_cast<int>(chunks.size());
  out.ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return out;
}

// --- Worker ----------------------------------------------------------------------------

IngestWorker::IngestWorker(std::string conninfo, Supervisor* supervisor, SettingsStore* settings)
    : conninfo_(std::move(conninfo)), supervisor_(supervisor), settings_(settings) {}

IngestWorker::~IngestWorker() { stop(); }

void IngestWorker::start() {
  {
    db::PgConnection c(conninfo_);
    c.exec("UPDATE documents SET status = 'pending' WHERE status = 'indexing'");
  }
  thread_ = std::thread([this] { loop(); });
}

void IngestWorker::stop() {
  {
    std::lock_guard lock(mu_);
    stopping_ = true;
  }
  cv_.notify_all();
  if (thread_.joinable()) thread_.join();
}

void IngestWorker::wake() {
  {
    std::lock_guard lock(mu_);
    woken_ = true;
  }
  cv_.notify_all();
}

json::Value IngestWorker::status() const {
  json::Value v = json::Object{};
  {
    std::lock_guard lock(mu_);
    v.set("running", thread_.joinable() && !stopping_);
  }
  const auto cur = current_.load();
  v.set("current", cur > 0 ? json::Value(cur) : json::Value());
  v.set("indexed", indexed_.load());
  v.set("failed", failed_.load());
  return v;
}

bool IngestWorker::wait_idle(std::chrono::milliseconds timeout) {
  db::PgConnection c(conninfo_);
  const auto deadline = Clock::now() + timeout;
  for (;;) {
    if (c.exec("SELECT 1 FROM documents WHERE status IN ('pending', 'indexing') LIMIT 1").rows() == 0 &&
        current_.load() == 0)
      return true;
    if (Clock::now() >= deadline) return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
}

void IngestWorker::loop() {
  auto stopping = [this] {
    std::lock_guard lock(mu_);
    return stopping_;
  };
  auto pause = [this](std::chrono::milliseconds d) {
    std::unique_lock lock(mu_);
    cv_.wait_for(lock, d, [this] { return stopping_ || woken_; });
    woken_ = false;
  };
  while (!stopping()) {
    std::int64_t doc = 0;
    try {
      auto& c = worker_db(conninfo_);
      const auto r = c.exec("SELECT id FROM documents WHERE status = 'pending' ORDER BY updated_at, id LIMIT 1");
      if (r.rows() == 0) {
        pause(std::chrono::seconds(5));
        continue;
      }
      doc = std::stoll(r.at(0, 0));
      auto aux = aux_client(supervisor_, std::chrono::seconds(2), stopping);
      if (!aux) {
        pause(std::chrono::seconds(3));
        continue;
      }
      current_ = doc;
      AuxModels m(aux);
      const auto out = index_document(c, m, doc, settings_->get(), stopping);
      current_ = 0;
      if (out.indexed) {
        ++indexed_;
        log::info("ingest: document {} indexed: {} chunks ({} embedded, {} reused), {} tables, {:.0f} ms", doc,
                  out.chunks, out.embedded, out.reused, out.tables, out.ms);
      } else if (stopping()) {
        c.exec("UPDATE documents SET status = 'pending' WHERE id = $1 AND status = 'indexing'",
               Params{std::to_string(doc)});
      }
    } catch (const EngineError& e) {
      current_ = 0;
      log::warn("ingest: document {}: aux engine: {}; will retry", doc, e.what());
      try {
        worker_db(conninfo_).exec("UPDATE documents SET status = 'pending' WHERE id = $1 AND status = 'indexing'",
                                  Params{std::to_string(doc)});
      } catch (...) {
      }
      pause(std::chrono::seconds(2));
    } catch (const std::exception& e) {
      current_ = 0;
      ++failed_;
      log::warn("ingest: document {} failed: {}", doc, e.what());
      try {
        if (doc > 0)
          worker_db(conninfo_).exec("UPDATE documents SET status = 'error', error = $2 WHERE id = $1",
                                    Params{std::to_string(doc), e.what()});
      } catch (...) {
      }
      if (doc == 0) pause(std::chrono::seconds(2));
    }
  }
}

Upserted upsert_document(db::PgConnection& c, std::int64_t project, const std::string& path,
                         const std::string& content, const std::string& kind) {
  const auto r = c.exec(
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
      Params{std::to_string(project), path, content, kind, std::to_string(content.size())});
  Upserted u;
  u.id = std::stoll(r.at(0, 0));
  u.status = r.at(0, 1);
  const bool created = r.at(0, 2) == "t", changed = r.at(0, 3) == "t";
  u.change = created ? "created" : changed ? "updated" : "unchanged";
  return u;
}

}  // namespace doli::server::rag
