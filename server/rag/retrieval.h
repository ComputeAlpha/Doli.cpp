#pragma once
// Query side of retrieval (spec 7.4):
//
//   1. dense: the query, with the task instruction, embedded by the aux
//      engine; top dense_k chunks of the project by cosine distance, from
//      the project's partial HNSW index (chunks_embedding_p<project>);
//   2. sparse: PostgreSQL full-text search over the same project, top
//      sparse_k by ts_rank_cd (the query's words OR-ed, so a question
//      does not need every word in one chunk);
//   3. reciprocal rank fusion (k = 60), keep fuse_keep;
//   4. rerank by the aux engine (p(yes)); keep rerank_keep with a score of
//      at least min_score;
//   5. citation ids "<document id>:<chunk ordinal>", written [3:12].
//
// Without a ready aux engine the search falls back to full-text search
// alone, unranked, and says so (degraded).
//
// Project scoping (M2.3 report, decision 1, revised 2026-12-11): with
// pgvector 0.8 or later, one HNSW index over all chunks
// (chunks_embedding), searched with hnsw.iterative_scan = strict_order so
// the project filter still yields k rows however small the project's share.
// pgvector 0.6 has no iterative scans: each project then gets its own
// partial HNSW index (chunks_embedding_p<id>, WHERE project_id = <id>),
// created with its first document and dropped with the project; the
// project id is written into the query as a literal so the planner can
// match it. The server picks the scheme from the installed extension
// version at start-up and moves between them. Full-text search uses one
// GIN index; filtering it by project is exact.

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "common/json.h"
#include "db/pg.h"

namespace doli::server {
class EngineClient;
}

namespace doli::server::rag {

struct SearchOptions {
  int dense_k = 40, sparse_k = 40, fuse_keep = 30, keep = 8, rerank_max_tokens = 512, ef_search = 100;
  double min_score = 0.1;
  bool rerank = true;
  std::string ts_config = "english";
  std::string query_instruction;
};
SearchOptions search_options(const json::Value& settings);

struct Passage {
  std::int64_t chunk_id = 0, document_id = 0;
  int ordinal = 0, line_start = 0, line_end = 0, tokens = 0;
  std::string path, title, text;
  std::vector<std::string> heading_path;
  int dense_rank = 0, sparse_rank = 0;  // 1-based; 0 = not found by that search
  double distance = -1, text_rank = 0, rrf = 0;
  std::optional<double> score;  // reranker p(yes)
  std::string cite_id() const { return std::to_string(document_id) + ":" + std::to_string(ordinal); }
  json::Value to_json(bool with_text) const;
};

struct SearchResult {
  std::string query;
  std::vector<Passage> candidates;  // fused order (rerank scores when reranked)
  std::vector<Passage> passages;    // what is kept, best first
  int dense_hits = 0, sparse_hits = 0;
  bool reranked = false;
  std::string degraded;  // why the dense search or the reranker were skipped
  std::optional<double> best_score;
  json::Value timings = json::Object{};  // embed_ms, dense_ms, sparse_ms, fetch_ms, rerank_ms, total_ms
  bool cancelled = false;
  json::Value to_json(bool debug) const;
};

// `aux` may be null (degraded). Throws db::PgError; aux failures degrade.
SearchResult search(db::PgConnection& c, const std::shared_ptr<EngineClient>& aux, std::int64_t project,
                    const std::string& query, const SearchOptions& o, const std::function<bool()>& cancelled);

// Reciprocal rank fusion of ranked id lists: (id, score) best first, ties by first appearance.
std::vector<std::pair<std::int64_t, double>> rrf(const std::vector<std::vector<std::int64_t>>& lists, int k = 60);

// The text the model reads, passages in order while they fit in
// `max_tokens` (by their stored token counts; the first always goes in,
// clipped if it must). `used` gets the passages included.
std::string format_passages(const SearchResult& r, int max_tokens, std::vector<Passage>* used, bool web_offered);

// Citation ids in an answer: "[3:12]" and "[3:12, 4:2]" give "3:12", "4:2",
// in order of first appearance.
std::vector<std::string> cited_ids(const std::string& text);

// The round-0 search query for a message. A short message (at most
// max_words words) usually leans on the one before ("and the second one?"),
// so the previous user message, clipped to 400 bytes, is searched with it.
// max_words 0: the message alone.
std::string follow_up_query(const std::string& previous, const std::string& current, int max_words);

// Ready (indexed) documents of a project.
std::int64_t ready_documents(db::PgConnection& c, std::int64_t project);

// True when the database's pgvector (extversion) has iterative index scans (0.8+).
bool iterative_index_scans(db::PgConnection& c);
// The index the project's dense search uses: the global one (pgvector 0.8+)
// or the project's partial one.
void ensure_vector_index(db::PgConnection& c, std::int64_t project);
void drop_vector_index(db::PgConnection& c, std::int64_t project);
// At start-up: with pgvector 0.8+, builds the global index if missing and
// drops the per-project ones; otherwise drops the indexes of projects that
// no longer exist.
void maintain_vector_indexes(db::PgConnection& c);

}  // namespace doli::server::rag
