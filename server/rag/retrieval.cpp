#include "rag/retrieval.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstdio>
#include <map>
#include <set>

#include "common/log.h"
#include "rag/aux.h"
#include "rag/chunker.h"
#include "supervisor/engine_client.h"

namespace doli::server::rag {

namespace {

using Params = std::vector<std::optional<std::string>>;
using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

void rollback(db::PgConnection& c) {
  try {
    c.exec("ROLLBACK");
  } catch (...) {
  }
}

std::string fmt2(double x) {
  char b[32];
  std::snprintf(b, sizeof b, "%.2f", x);
  return b;
}

// Cut at a UTF-8 boundary.
std::string clip(const std::string& s, std::size_t n) {
  if (s.size() <= n) return s;
  while (n > 0 && (static_cast<unsigned char>(s[n]) & 0xC0) == 0x80) --n;
  return s.substr(0, n);
}

}  // namespace

SearchOptions search_options(const json::Value& settings) {
  SearchOptions o;
  const auto& r = settings.at("retrieval");
  o.dense_k = static_cast<int>(r.at("dense_k").as_int());
  o.sparse_k = static_cast<int>(r.at("sparse_k").as_int());
  o.fuse_keep = static_cast<int>(r.at("fuse_keep").as_int());
  o.keep = static_cast<int>(r.at("rerank_keep").as_int());
  o.rerank_max_tokens = static_cast<int>(r.at("rerank_max_tokens").as_int());
  o.ef_search = static_cast<int>(r.at("ef_search").as_int());
  o.min_score = r.at("min_score").as_double();
  o.ts_config = r.at("ts_config").as_string();
  o.query_instruction = r.at("query_instruction").as_string();
  return o;
}

json::Value Passage::to_json(bool with_text) const {
  json::Value v = json::Object{};
  v.set("id", cite_id());
  v.set("chunk_id", chunk_id);
  v.set("document_id", document_id);
  v.set("ordinal", ordinal);
  v.set("path", path);
  v.set("title", title);
  json::Value hp = json::Array{};
  for (const auto& h : heading_path) hp.push_back(h);
  v.set("heading_path", hp);
  v.set("line_start", line_start);
  v.set("line_end", line_end);
  v.set("tokens", tokens);
  v.set("dense_rank", dense_rank > 0 ? json::Value(dense_rank) : json::Value());
  v.set("sparse_rank", sparse_rank > 0 ? json::Value(sparse_rank) : json::Value());
  v.set("distance", distance >= 0 ? json::Value(distance) : json::Value());
  v.set("text_rank", sparse_rank > 0 ? json::Value(text_rank) : json::Value());
  v.set("rrf", rrf);
  v.set("score", score ? json::Value(*score) : json::Value());
  if (with_text) v.set("text", text);
  return v;
}

json::Value SearchResult::to_json(bool debug) const {
  json::Value v = json::Object{};
  v.set("query", query);
  json::Value ps = json::Array{};
  for (const auto& p : passages) ps.push_back(p.to_json(debug));
  v.set("passages", ps);
  if (debug) {
    json::Value cs = json::Array{};
    for (const auto& p : candidates) cs.push_back(p.to_json(false));
    v.set("candidates", cs);
  }
  v.set("dense_hits", dense_hits);
  v.set("sparse_hits", sparse_hits);
  v.set("candidates_count", static_cast<std::int64_t>(candidates.size()));
  v.set("reranked", reranked);
  v.set("degraded", degraded.empty() ? json::Value() : json::Value(degraded));
  v.set("best_score", best_score ? json::Value(*best_score) : json::Value());
  v.set("timings", timings);
  return v;
}

std::vector<std::pair<std::int64_t, double>> rrf(const std::vector<std::vector<std::int64_t>>& lists, int k) {
  std::map<std::int64_t, double> score;
  std::map<std::int64_t, std::size_t> first;  // order of first appearance, for ties
  std::size_t seen = 0;
  for (const auto& l : lists) {
    for (std::size_t r = 0; r < l.size(); ++r) {
      score[l[r]] += 1.0 / (static_cast<double>(k) + static_cast<double>(r + 1));
      if (!first.count(l[r])) first[l[r]] = seen++;
    }
  }
  std::vector<std::pair<std::int64_t, double>> out(score.begin(), score.end());
  std::sort(out.begin(), out.end(), [&](const auto& a, const auto& b) {
    if (a.second != b.second) return a.second > b.second;
    return first[a.first] < first[b.first];
  });
  return out;
}

SearchResult search(db::PgConnection& c, const std::shared_ptr<EngineClient>& aux, std::int64_t project,
                    const std::string& query_in, const SearchOptions& o, const std::function<bool()>& cancelled) {
  const auto t0 = Clock::now();
  SearchResult res;
  res.query = clip(query_in, 4000);
  const std::string pid = std::to_string(project);
  auto stop = [&] { return cancelled && cancelled(); };

  // --- Dense ---------------------------------------------------------------------------
  std::vector<std::int64_t> dense;
  std::map<std::int64_t, double> distance;
  if (!aux) {
    res.degraded = "the aux engine is not running: full-text search only, not reranked";
  } else {
    try {
      AuxModels m(aux);
      const auto te = Clock::now();
      const std::string q = o.query_instruction.empty() ? res.query
                                                        : "Instruct: " + o.query_instruction + "\nQuery: " + res.query;
      const auto e = m.embed({q}, cancelled);
      res.timings.set("embed_ms", ms_since(te));
      if (!e) {
        res.cancelled = true;
        return res;
      }
      const auto td = Clock::now();
      c.exec("BEGIN");
      try {
        c.exec("SET LOCAL hnsw.ef_search = " + std::to_string(o.ef_search));
        // Global index: scan on until k rows of the project. Partial
        // indexes: the project id is a literal so the planner matches one.
        if (iterative_index_scans(c)) c.exec("SET LOCAL hnsw.iterative_scan = strict_order");
        const auto r = c.exec("SELECT id, embedding <=> $1::vector FROM chunks WHERE project_id = " + pid +
                                  " AND embedding IS NOT NULL ORDER BY embedding <=> $1::vector LIMIT $2",
                              Params{vector_literal(e->at(0)), std::to_string(o.dense_k)});
        c.exec("COMMIT");
        for (int i = 0; i < r.rows(); ++i) {
          const auto id = std::stoll(r.at(i, 0));
          dense.push_back(id);
          distance[id] = std::stod(r.at(i, 1));
        }
      } catch (...) {
        rollback(c);
        throw;
      }
      res.timings.set("dense_ms", ms_since(td));
    } catch (const EngineError& e) {
      log::warn("retrieval: dense search skipped: {}", e.what());
      res.degraded = std::string("the aux engine failed (") + e.code() + "): full-text search only, not reranked";
    }
  }
  if (stop()) {
    res.cancelled = true;
    return res;
  }

  // --- Sparse --------------------------------------------------------------------------
  std::vector<std::int64_t> sparse;
  std::map<std::int64_t, double> text_rank;
  {
    const auto ts = Clock::now();
    const auto r = c.exec(
        "WITH q0 AS (SELECT plainto_tsquery($1::regconfig, $2) AS q), "
        "q AS (SELECT replace(q::text, ' & ', ' | ')::tsquery AS q FROM q0 WHERE numnode(q) > 0) "
        "SELECT c.id, ts_rank_cd(c.tsv, q.q) AS r FROM chunks c, q WHERE c.project_id = $3 AND c.tsv @@ q.q "
        "ORDER BY r DESC, c.id LIMIT $4",
        Params{o.ts_config, res.query, pid, std::to_string(o.sparse_k)});
    for (int i = 0; i < r.rows(); ++i) {
      const auto id = std::stoll(r.at(i, 0));
      sparse.push_back(id);
      text_rank[id] = std::stod(r.at(i, 1));
    }
    res.timings.set("sparse_ms", ms_since(ts));
  }
  res.dense_hits = static_cast<int>(dense.size());
  res.sparse_hits = static_cast<int>(sparse.size());

  // --- Fusion and the candidates' text ------------------------------------------------------
  auto fused = rrf({dense, sparse});
  if (static_cast<int>(fused.size()) > o.fuse_keep) fused.resize(static_cast<std::size_t>(o.fuse_keep));
  if (fused.empty()) {
    res.timings.set("total_ms", ms_since(t0));
    return res;
  }
  {
    const auto tf = Clock::now();
    std::string ids = "{";
    for (std::size_t i = 0; i < fused.size(); ++i) ids += (i ? "," : "") + std::to_string(fused[i].first);
    ids += "}";
    const auto r = c.exec(
        "SELECT c.id, c.document_id, c.ordinal, d.path, d.title, array_to_json(c.heading_path)::text, c.line_start, "
        "c.line_end, c.text, c.token_count FROM chunks c JOIN documents d ON d.id = c.document_id "
        "WHERE c.id = ANY($1::bigint[])",
        Params{ids});
    std::map<std::int64_t, Passage> by_id;
    for (int i = 0; i < r.rows(); ++i) {
      Passage p;
      p.chunk_id = std::stoll(r.at(i, 0));
      p.document_id = std::stoll(r.at(i, 1));
      p.ordinal = std::stoi(r.at(i, 2));
      p.path = r.at(i, 3);
      p.title = r.at(i, 4);
      const json::Value path = json::parse(r.at(i, 5));  // kept alive for the loop
      for (const auto& h : path.as_array()) p.heading_path.push_back(h.as_string());
      p.line_start = std::stoi(r.at(i, 6));
      p.line_end = std::stoi(r.at(i, 7));
      p.text = r.at(i, 8);
      p.tokens = std::stoi(r.at(i, 9));
      by_id[p.chunk_id] = std::move(p);
    }
    std::map<std::int64_t, int> dr, sr;
    for (std::size_t i = 0; i < dense.size(); ++i) dr[dense[i]] = static_cast<int>(i) + 1;
    for (std::size_t i = 0; i < sparse.size(); ++i) sr[sparse[i]] = static_cast<int>(i) + 1;
    for (const auto& [id, score] : fused) {
      auto it = by_id.find(id);
      if (it == by_id.end()) continue;  // deleted meanwhile
      Passage p = it->second;
      p.rrf = score;
      if (dr.count(id)) {
        p.dense_rank = dr[id];
        p.distance = distance[id];
      }
      if (sr.count(id)) {
        p.sparse_rank = sr[id];
        p.text_rank = text_rank[id];
      }
      res.candidates.push_back(std::move(p));
    }
    res.timings.set("fetch_ms", ms_since(tf));
  }

  // --- Rerank --------------------------------------------------------------------------
  if (aux && o.rerank && res.degraded.empty()) {
    try {
      AuxModels m(aux);
      std::vector<std::string> docs;
      for (const auto& p : res.candidates) {
        std::string d = context_line(p.title, p.heading_path);
        d += d.empty() ? "" : "\n\n";
        // Long chunks are cut to about rerank_max_tokens.
        const std::size_t keep =
            p.tokens > o.rerank_max_tokens
                ? p.text.size() * static_cast<std::size_t>(o.rerank_max_tokens) / static_cast<std::size_t>(p.tokens)
                : p.text.size();
        d += clip(p.text, keep);
        docs.push_back(std::move(d));
      }
      const auto tr = Clock::now();
      const auto scores = m.rerank(res.query, docs, cancelled);
      res.timings.set("rerank_ms", ms_since(tr));
      if (!scores) {
        res.cancelled = true;
        return res;
      }
      for (std::size_t i = 0; i < scores->size(); ++i) res.candidates[i].score = (*scores)[i];
      std::stable_sort(res.candidates.begin(), res.candidates.end(),
                       [](const Passage& a, const Passage& b) { return *a.score > *b.score; });
      res.reranked = true;
      if (!res.candidates.empty()) res.best_score = res.candidates.front().score;
      for (const auto& p : res.candidates) {
        if (static_cast<int>(res.passages.size()) >= o.keep) break;
        if (*p.score >= o.min_score) res.passages.push_back(p);
      }
    } catch (const EngineError& e) {
      log::warn("retrieval: rerank skipped: {}", e.what());
      res.degraded = std::string("the reranker failed (") + e.code() + "): passages are in fused order";
    }
  }
  if (!res.reranked) {
    for (const auto& p : res.candidates) {
      if (static_cast<int>(res.passages.size()) >= o.keep) break;
      res.passages.push_back(p);
    }
  }
  res.timings.set("total_ms", ms_since(t0));
  return res;
}

std::string format_passages(const SearchResult& r, int max_tokens, std::vector<Passage>* used, bool web_offered) {
  if (used) used->clear();
  const std::string elsewhere = web_offered ? "doc_grep, doc_outline or web_search" : "doc_grep or doc_outline";
  if (r.passages.empty()) {
    std::string s = "No passage in the project's documents matches \"" + r.query + "\"";
    if (r.best_score && !r.candidates.empty()) {
      s += " (" + std::to_string(r.candidates.size()) + " candidates; best relevance " + fmt2(*r.best_score) + ")";
    }
    s += ". Tell the user the documents do not seem to cover this, and offer to look further with " + elsewhere + ".";
    if (!r.degraded.empty()) s += "\nNote: " + r.degraded + ".";
    return s;
  }
  std::string s = "Passages from the project's documents for \"" + r.query + "\", most relevant first. Cite a passage " +
                  "you use by its id in square brackets, e.g. [" + r.passages.front().cite_id() + "].";
  if (!r.degraded.empty()) s += "\nNote: " + r.degraded + ".";
  int used_tokens = 0;
  for (std::size_t i = 0; i < r.passages.size(); ++i) {
    const auto& p = r.passages[i];
    std::string head = "\n\n[" + p.cite_id() + "] " + p.path;
    const std::string ctx = context_line("", p.heading_path);
    if (!ctx.empty()) head += " \xE2\x80\x94 " + ctx;  // em dash
    head += " (lines " + std::to_string(p.line_start) + "-" + std::to_string(p.line_end);
    if (p.score) head += "; relevance " + fmt2(*p.score);
    head += ")\n";
    const int cost = p.tokens + 24;
    if (i > 0 && used_tokens + cost > max_tokens) {
      s += "\n\n(" + std::to_string(r.passages.size() - i) + " more passages did not fit; use rag_search or doc_read.)";
      break;
    }
    std::string text = p.text;
    if (cost > max_tokens) {  // the first passage alone is too long
      text = clip(text, p.text.size() * static_cast<std::size_t>(std::max(max_tokens - 24, 16)) /
                            static_cast<std::size_t>(std::max(p.tokens, 1)));
      text += " [...]";
    }
    s += head + text;
    used_tokens += cost;
    if (used) used->push_back(p);
  }
  return s;
}

std::vector<std::string> cited_ids(const std::string& text) {
  std::vector<std::string> out;
  std::set<std::string> seen;
  for (std::size_t i = 0; i < text.size(); ++i) {
    if (text[i] != '[') continue;
    const auto close = text.find(']', i);
    if (close == std::string::npos || close - i > 200) continue;
    // Items "<int>:<int>" separated by commas or semicolons.
    const std::string inner = text.substr(i + 1, close - i - 1);
    std::vector<std::string> items;
    std::string cur;
    bool ok = true;
    for (char ch : inner + ",") {
      if (ch == ',' || ch == ';') {
        std::size_t a = 0, b = cur.size();
        while (a < b && cur[a] == ' ') ++a;
        while (b > a && cur[b - 1] == ' ') --b;
        const std::string item = cur.substr(a, b - a);
        const auto colon = item.find(':');
        if (colon == std::string::npos || colon == 0 || colon + 1 == item.size() ||
            item.find_first_not_of("0123456789:") != std::string::npos || item.find(':', colon + 1) != std::string::npos) {
          ok = false;
          break;
        }
        items.push_back(item);
        cur.clear();
      } else {
        cur += ch;
      }
    }
    if (!ok) continue;
    for (const auto& it : items)
      if (seen.insert(it).second) out.push_back(it);
    i = close;
  }
  return out;
}

std::int64_t ready_documents(db::PgConnection& c, std::int64_t project) {
  return std::stoll(c.exec("SELECT count(*) FROM documents WHERE project_id = $1 AND status = 'ready' AND chunk_count > 0",
                           Params{std::to_string(project)})
                        .at(0, 0));
}

std::string follow_up_query(const std::string& previous, const std::string& current, int max_words) {
  if (max_words <= 0 || previous.empty()) return current;
  int words = 0;
  bool in = false;
  for (char ch : current) {
    const bool sp = std::isspace(static_cast<unsigned char>(ch));
    if (!sp && !in) ++words;
    in = !sp;
  }
  if (words > max_words) return current;
  std::string p = previous;
  if (p.size() > 400) {
    std::size_t k = 400;
    while (k > 0 && !std::isspace(static_cast<unsigned char>(p[k]))) --k;
    p = p.substr(0, k > 0 ? k : 400);
    while (!p.empty() && (static_cast<unsigned char>(p.back()) & 0xC0) == 0x80) p.pop_back();
    if (!p.empty() && static_cast<unsigned char>(p.back()) >= 0xC0) p.pop_back();
  }
  while (!p.empty() && std::isspace(static_cast<unsigned char>(p.back()))) p.pop_back();
  return p + "\n" + current;
}

bool iterative_index_scans(db::PgConnection& c) {
  const auto r = c.exec("SELECT extversion FROM pg_extension WHERE extname = 'vector'");
  if (r.rows() == 0) return false;
  int major = 0, minor = 0;
  if (std::sscanf(r.at(0, 0).c_str(), "%d.%d", &major, &minor) != 2) return false;
  return major > 0 || minor >= 8;
}

void ensure_vector_index(db::PgConnection& c, std::int64_t project) {
  if (iterative_index_scans(c)) {
    c.exec("CREATE INDEX IF NOT EXISTS chunks_embedding ON chunks USING hnsw (embedding vector_cosine_ops)");
    return;
  }
  const std::string name = "chunks_embedding_p" + std::to_string(project);
  c.exec("CREATE INDEX IF NOT EXISTS " + name + " ON chunks USING hnsw (embedding vector_cosine_ops) WHERE project_id = " +
         std::to_string(project));
}

void drop_vector_index(db::PgConnection& c, std::int64_t project) {
  c.exec("DROP INDEX IF EXISTS chunks_embedding_p" + std::to_string(project));
}

void maintain_vector_indexes(db::PgConnection& c) {
  const bool global = iterative_index_scans(c);
  if (global) {
    const bool any = c.exec("SELECT 1 FROM chunks WHERE embedding IS NOT NULL LIMIT 1").rows() > 0;
    const bool has = c.exec("SELECT 1 FROM pg_indexes WHERE indexname = 'chunks_embedding'").rows() > 0;
    if (any && !has) {
      log::info("retrieval: pgvector has iterative scans: building the global HNSW index");
      c.exec("CREATE INDEX IF NOT EXISTS chunks_embedding ON chunks USING hnsw (embedding vector_cosine_ops)");
    }
  }
  const auto r = c.exec(std::string(
      "SELECT i.relname FROM pg_class i JOIN pg_index x ON x.indexrelid = i.oid JOIN pg_class t ON t.oid = x.indrelid "
      "WHERE t.relname = 'chunks' AND i.relname ~ '^chunks_embedding_p[0-9]+$'") +
      (global ? "" : " AND NOT EXISTS (SELECT 1 FROM projects p WHERE p.id = substring(i.relname from 19)::bigint)"));
  for (int i = 0; i < r.rows(); ++i) c.exec("DROP INDEX IF EXISTS " + c.quote_ident(r.at(i, 0)));
}

}  // namespace doli::server::rag
