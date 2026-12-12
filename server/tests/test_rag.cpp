// Retrieval with a database and the fake aux engine (M2.3): ingest, the
// search pipeline and its project scoping, the document tools, and project
// chat turns that retrieve first and cite.

#include <gtest/gtest.h>

#include <thread>

#include "agent/tables.h"
#include "chat_test_support.h"
#include "rag/aux.h"
#include "rag/doc_tools.h"
#include "rag/ingest.h"
#include "rag/retrieval.h"

namespace doli::server {
namespace {

using Params = std::vector<std::optional<std::string>>;

const char* kGarden =
    "---\n"
    "title: Garden notes\n"
    "---\n"
    "# Garden\n"
    "\n"
    "## Tomatoes\n"
    "\n"
    "Tomatoes need full sun and deep watering twice a week.\n"
    "\n"
    "## Roses\n"
    "\n"
    "Roses are pruned in late winter, before the buds open. Feed them with compost in spring.\n"
    "\n"
    "## Harvest log\n"
    "\n"
    "| crop | kg |\n"
    "|---|---|\n"
    "| tomato | 12 |\n"
    "| bean | 4.5 |\n";

const char* kKitchen =
    "import Note from './note';\n"
    "\n"
    "# Kitchen\n"
    "\n"
    "## Bread\n"
    "\n"
    "<Note>\n"
    "Bread dough rises overnight in the fridge.\n"
    "</Note>\n"
    "\n"
    "## Soup\n"
    "\n"
    "Lentil soup simmers for forty minutes.\n";

class Rag : public ChatFixture {
 protected:
  void SetUp() override {
    ChatFixture::SetUp();
    if (IsSkipped()) return;
    cfg_.engines.aux.enabled = true;
    cfg_.engines.aux.args = {};
    cfg_.engines.aux.startup_timeout = 5s;
  }
  void TearDown() override {
    if (ingest_) ingest_->stop();
    if (conn_ && !IsSkipped() && sandbox_supported(db())) gc_sandboxes(db(), true);
    ChatFixture::TearDown();
  }
  void start_all(std::vector<std::string> aux_args = {}, std::vector<std::string> llm = {}) {
    cfg_.engines.aux.args = std::move(aux_args);
    start(std::move(llm));
    ASSERT_TRUE(supervisor_->get("aux")->wait_ready(5s));
    ingest_ = std::make_unique<rag::IngestWorker>(cfg_.db_conninfo, supervisor_.get(), settings_.get());
    ingest_->start();
  }
  std::int64_t project(const std::string& name = "p") {
    return std::stoll(db().exec("INSERT INTO projects (name) VALUES ($1) RETURNING id", Params{name}).at(0, 0));
  }
  // As POST /api/projects/{id}/documents stores it.
  std::int64_t add_doc(std::int64_t p, const std::string& path, const std::string& content) {
    const auto id = std::stoll(
        db().exec("INSERT INTO documents (project_id, path, content, content_hash, kind, bytes, status) VALUES ($1, $2, "
                  "$3, encode(sha256(convert_to($3, 'UTF8')), 'hex'), $4, $5, 'pending') RETURNING id",
                  Params{std::to_string(p), path, content, rag::document_kind(path), std::to_string(content.size())})
            .at(0, 0));
    ingest_->wake();
    return id;
  }
  void indexed() { ASSERT_TRUE(ingest_->wait_idle(10s)); }
  std::int64_t project_chat(std::int64_t p) {
    return std::stoll(db().exec("INSERT INTO chats (title, project_id) VALUES ('t', $1) RETURNING id",
                                Params{std::to_string(p)})
                          .at(0, 0));
  }
  std::shared_ptr<EngineClient> aux() { return rag::aux_client(supervisor_.get(), 5s); }
  rag::SearchResult search(std::int64_t p, const std::string& q, bool with_aux = true) {
    return rag::search(db(), with_aux ? aux() : nullptr, p, q, rag::search_options(settings_->get()), nullptr);
  }
  ToolResult tool(const ToolPtr& t, const std::string& args) {
    ToolContext c;
    c.settings = settings_->get();
    c.conninfo = cfg_.db_conninfo;
    c.max_chars = 16000;
    return t->run(json::parse(args), c);
  }
  std::string one(const std::string& sql, const Params& p = {}) { return db().exec(sql, p).at(0, 0); }

  std::unique_ptr<rag::IngestWorker> ingest_;
};

TEST_F(Rag, IndexesDocumentsIntoChunks) {
  start_all();
  const auto p = project();
  const auto g = add_doc(p, "notes/garden.md", kGarden);
  const auto k = add_doc(p, "kitchen.mdx", kKitchen);
  indexed();
  const auto d = db().exec("SELECT status, title, line_count, chunk_count, outline::text, front_matter->>'title', "
                           "token_count FROM documents WHERE id = $1",
                           Params{std::to_string(g)});
  EXPECT_EQ(d.at(0, 0), "ready");
  EXPECT_EQ(d.at(0, 1), "Garden notes");
  EXPECT_EQ(d.at(0, 2), "19");
  EXPECT_EQ(d.at(0, 3), "3");  // Tomatoes, Roses, Harvest log ("# Garden" alone makes none)
  EXPECT_EQ(d.at(0, 5), "Garden notes");
  EXPECT_GT(std::stoi(d.at(0, 6)), 100);
  const auto outline = json::parse(d.at(0, 4));
  ASSERT_EQ(outline.size(), 4u);
  EXPECT_EQ(outline.at(2).at("title").as_string(), "Roses");
  EXPECT_EQ(outline.at(2).at("line").as_int(), 10);
  EXPECT_EQ(outline.at(2).at("section_end").as_int(), 13);

  const auto c = db().exec(
      "SELECT ordinal, array_to_string(heading_path, ' > '), line_start, line_end, text, embedding IS NOT NULL, "
      "tsv IS NOT NULL, project_id FROM chunks WHERE document_id = $1 ORDER BY ordinal",
      Params{std::to_string(g)});
  ASSERT_EQ(c.rows(), 3);
  EXPECT_EQ(c.at(1, 1), "Garden > Roses");
  EXPECT_EQ(c.at(1, 2), "10");
  EXPECT_EQ(c.at(1, 3), "12");
  EXPECT_EQ(c.at(1, 4).rfind("## Roses\n\nRoses are pruned", 0), 0u);
  EXPECT_EQ(c.at(1, 5), "t");
  EXPECT_EQ(c.at(1, 6), "t");
  EXPECT_EQ(c.at(1, 7), std::to_string(p));
  // MDX: the JSX lines are gone from the chunk text; the prose stays.
  const auto bread = one("SELECT text FROM chunks WHERE document_id = $1 AND ordinal = 0", Params{std::to_string(k)});
  EXPECT_EQ(bread, "## Bread\n\nBread dough rises overnight in the fridge.");
  // The dense index exists: global with pgvector 0.8+, else the project's own.
  EXPECT_EQ(one("SELECT count(*) FROM pg_indexes WHERE indexname = $1",
                Params{rag::iterative_index_scans(db()) ? std::string("chunks_embedding")
                                                         : "chunks_embedding_p" + std::to_string(p)}),
            "1");

  // The Markdown table became a table_query table.
  if (sandbox_supported(db())) {
    const auto tables = list_tables(db(), p);
    ASSERT_EQ(tables.size(), 1u);
    EXPECT_EQ(tables[0].name, "garden_harvest_log");
    EXPECT_EQ(tables[0].source, "markdown");
    EXPECT_EQ(tables[0].source_name, "notes/garden.md:16-19");
    EXPECT_EQ(tables[0].columns[1].type, "double precision");
    ToolContext tc;
    tc.settings = settings_->get();
    tc.conninfo = cfg_.db_conninfo;
    tc.project_id = p;
    json::Value args = json::Object{};
    args.set("sql", "SELECT sum(kg) FROM garden_harvest_log");
    const auto r = make_table_query_tool(p, tables)->run(args, tc);
    ASSERT_TRUE(r.ok) << r.content;
    EXPECT_EQ(r.data.at("rows").at(0).at(0).as_string(), "16.5");
  }
}

TEST_F(Rag, ReindexEmbedsOnlyChangedChunksAndReplacesTables) {
  start_all();
  const auto p = project();
  const auto g = add_doc(p, "garden.md", kGarden);
  indexed();
  std::string changed = kGarden;
  const auto at = changed.find("twice a week");
  changed.replace(at, 12, "every morning");
  db().exec("UPDATE documents SET content = $2, content_hash = encode(sha256(convert_to($2, 'UTF8')), 'hex'), "
            "status = 'pending' WHERE id = $1",
            Params{std::to_string(g), changed});
  ingest_->stop();  // index it here, to see the outcome
  rag::AuxModels m(aux());
  const auto out = rag::index_document(db(), m, g, settings_->get(), [] { return false; });
  EXPECT_TRUE(out.indexed);
  EXPECT_EQ(out.chunks, 3);
  EXPECT_EQ(out.embedded, 1);
  EXPECT_EQ(out.reused, 2);
  EXPECT_NE(one("SELECT text FROM chunks WHERE document_id = $1 AND ordinal = 0", Params{std::to_string(g)})
                .find("every morning"),
            std::string::npos);
  if (sandbox_supported(db())) {
    EXPECT_EQ(list_tables(db(), p).size(), 1u);  // replaced, not added
  }

  // A document whose content changes while it is indexed goes back to pending.
  db().exec("UPDATE documents SET status = 'pending' WHERE id = $1", Params{std::to_string(g)});
  const auto out2 = rag::index_document(db(), m, g, settings_->get(), [&] {
    db().exec("UPDATE documents SET content_hash = 'other' WHERE id = $1", Params{std::to_string(g)});
    return false;
  });
  EXPECT_FALSE(out2.indexed);
  EXPECT_EQ(one("SELECT status FROM documents WHERE id = $1", Params{std::to_string(g)}), "pending");
}

TEST_F(Rag, SearchRanksTheRightSectionAndStaysInTheProject) {
  start_all();
  const auto p = project("a"), q = project("b");
  add_doc(p, "garden.md", kGarden);
  add_doc(p, "kitchen.mdx", kKitchen);
  add_doc(q, "other.md", "# Other\n\nRoses and tomatoes are pruned in late winter here too.\n");
  indexed();

  const auto r = search(p, "When are roses pruned?");
  EXPECT_TRUE(r.reranked);
  EXPECT_TRUE(r.degraded.empty()) << r.degraded;
  EXPECT_GT(r.dense_hits, 0);
  EXPECT_GT(r.sparse_hits, 0);
  ASSERT_FALSE(r.passages.empty());
  EXPECT_EQ(r.passages[0].path, "garden.md");
  EXPECT_EQ(r.passages[0].heading_path.back(), "Roses");
  EXPECT_GT(*r.passages[0].score, 0.6);
  for (const auto& c : r.candidates) EXPECT_NE(c.path, "other.md");  // project b's document
  for (const auto& x : r.passages) EXPECT_GE(*x.score, 0.1);         // min_score
  for (const char* k : {"embed_ms", "dense_ms", "sparse_ms", "rerank_ms", "total_ms"}) EXPECT_TRUE(r.timings.find(k)) << k;

  // Without the aux engine: full-text search alone, in fused order.
  const auto d = search(p, "bread dough fridge", false);
  EXPECT_FALSE(d.reranked);
  EXPECT_FALSE(d.degraded.empty());
  ASSERT_FALSE(d.passages.empty());
  EXPECT_EQ(d.passages[0].path, "kitchen.mdx");
  EXPECT_FALSE(d.passages[0].score.has_value());

  // Nothing relevant: no passages, but candidates with scores.
  const auto none = search(p, "quantum chromodynamics");
  EXPECT_TRUE(none.passages.empty());
  // Stop words only: the full-text side finds nothing, without errors.
  EXPECT_NO_THROW(search(p, "the and of", false));
}

TEST_F(Rag, DenseSearchUsesAnIndexAndReturnsKRowsOfASmallProject) {
  start_all();
  const auto p = project();
  add_doc(p, "garden.md", kGarden);
  indexed();
  const bool global = rag::iterative_index_scans(db());
  const std::string idx = global ? "chunks_embedding" : "chunks_embedding_p" + std::to_string(p);
  // The project is small (500 rows) next to another (3000). At this size an
  // exact scan of the project's rows is cheapest; with sorting off the
  // planner must take the ordered HNSW scan, which shows the index matches.
  const auto q = project("other");
  for (const auto& [proj, n] : std::vector<std::pair<std::int64_t, int>>{{p, 500}, {q, 3000}}) {
    const auto doc = one("INSERT INTO documents (project_id, path, content_hash, status) VALUES ($1, 'bulk.md', 'x', "
                         "'ready') RETURNING id",
                         Params{std::to_string(proj)});
    db().exec("INSERT INTO chunks (document_id, project_id, ordinal, line_start, line_end, text, embedding) "
              "SELECT $1, $2, g, 1, 1, 'x', (SELECT array_agg(random())::vector FROM generate_series(1, 1024) "
              "WHERE g > 0) FROM generate_series(1, $3) g",
              Params{doc, std::to_string(proj), std::to_string(n)});
  }
  db().exec("ANALYZE chunks");
  std::string vec = "[1";
  for (int i = 1; i < 1024; ++i) vec += ",0";
  vec += "]";
  db().exec("BEGIN");
  db().exec("SET LOCAL enable_sort = off");
  if (global) db().exec("SET LOCAL hnsw.iterative_scan = strict_order");
  const auto plan = db().exec("EXPLAIN SELECT id FROM chunks WHERE project_id = " + std::to_string(p) +
                                  " AND embedding IS NOT NULL ORDER BY embedding <=> $1::vector LIMIT 40",
                              Params{vec});
  db().exec("COMMIT");
  std::string text;
  for (int i = 0; i < plan.rows(); ++i) text += plan.at(i, 0).substr(0, 120) + "\n";
  EXPECT_NE(text.find("Index Scan using " + idx + " "), std::string::npos) << text;
  // The search returns k rows of the project however small its share of the
  // table, through the index: sorting off forces it.
  db().exec("SET enable_sort = off");
  const auto r = search(p, "roses", true);
  db().exec("RESET enable_sort");
  EXPECT_EQ(r.dense_hits, 40);

  db().exec("DELETE FROM projects WHERE id = $1", Params{std::to_string(p)});
  rag::maintain_vector_indexes(db());
  EXPECT_EQ(one("SELECT count(*) FROM pg_indexes WHERE indexname = $1", Params{"chunks_embedding_p" + std::to_string(p)}),
            "0");
}

TEST_F(Rag, DocumentTools) {
  start_all();
  const auto p = project();
  add_doc(p, "notes/garden.md", kGarden);
  add_doc(p, "kitchen.mdx", kKitchen);
  add_doc(p, "old/garden.md", "# Old garden\n\nNothing grows.\n");
  indexed();

  auto outline = rag::make_doc_outline_tool(p);
  auto r = tool(outline, R"({"document": "notes/garden.md"})");
  ASSERT_TRUE(r.ok) << r.content;
  EXPECT_NE(r.content.find("notes/garden.md \xE2\x80\x94 Garden notes (19 lines)"), std::string::npos) << r.content;
  EXPECT_NE(r.content.find("  ## Roses  (lines 10-13)"), std::string::npos) << r.content;
  r = tool(outline, "{}");
  EXPECT_NE(r.content.find("3 documents in the project"), std::string::npos) << r.content;
  r = tool(outline, R"({"document": "garden.md"})");  // two documents end with it
  EXPECT_FALSE(r.ok);
  EXPECT_NE(r.content.find("matches several documents"), std::string::npos) << r.content;
  r = tool(outline, R"({"document": "Kitchen"})");  // by title
  EXPECT_TRUE(r.ok) << r.content;
  r = tool(outline, R"({"document": "nope.md"})");
  EXPECT_EQ(r.error_code, "not_found");
  EXPECT_NE(r.content.find("- kitchen.mdx"), std::string::npos);

  auto read = rag::make_doc_read_tool(p);
  r = tool(read, R"({"document": "kitchen.mdx", "start_line": 5, "end_line": 8})");
  ASSERT_TRUE(r.ok) << r.content;
  EXPECT_EQ(r.content, "kitchen.mdx lines 5-8 of 13:\n5| ## Bread\n6| \n7| <Note>\n8| Bread dough rises overnight in the fridge.");
  r = tool(read, R"({"document": "kitchen.mdx", "start_line": 12, "end_line": 400})");
  EXPECT_EQ(r.data.at("end_line").as_int(), 13);
  EXPECT_EQ(tool(read, R"({"document": "kitchen.mdx", "start_line": 50, "end_line": 60})").error_code, "bad_arguments");

  auto grep = rag::make_doc_grep_tool(p);
  r = tool(grep, R"({"pattern": "ROSES"})");
  ASSERT_TRUE(r.ok) << r.content;
  EXPECT_NE(r.content.find("notes/garden.md:10: ## Roses"), std::string::npos) << r.content;
  EXPECT_EQ(r.data.at("matches").as_int(), 2);
  r = tool(grep, R"({"pattern": "ROSES", "case_sensitive": true})");
  EXPECT_EQ(r.data.at("matches").as_int(), 0);
  r = tool(grep, R"({"pattern": "^## (Bread|Soup)$", "regex": true, "document": "kitchen.mdx"})");
  EXPECT_EQ(r.data.at("matches").as_int(), 2) << r.content;
  r = tool(grep, R"({"pattern": "(", "regex": true})");
  EXPECT_EQ(r.error_code, "bad_arguments") << r.content;
  r = tool(grep, R"({"pattern": "a.b"})");  // literal: no regex meaning
  EXPECT_EQ(r.data.at("matches").as_int(), 0);
  // An alternation written without regex: no literal match, so it is
  // retried as a regular expression, and the result says so.
  r = tool(grep, R"({"pattern": "bread|soup"})");
  EXPECT_EQ(r.data.at("matches").as_int(), 4) << r.content;
  EXPECT_NE(r.content.find("searched as a regular expression"), std::string::npos) << r.content;
  r = tool(grep, R"({"pattern": "(unclosed|"})");  // not a valid regex either: no match, no error
  EXPECT_TRUE(r.ok) << r.content;
  EXPECT_EQ(r.data.at("matches").as_int(), 0);

  auto rs = rag::make_rag_search_tool(p, [this] { return aux(); }, false);
  r = tool(rs, R"({"query": "lentil soup", "k": 2})");
  ASSERT_TRUE(r.ok) << r.content;
  ASSERT_GE(r.data.at("passages").size(), 1u);
  EXPECT_LE(r.data.at("passages").size(), 2u);
  EXPECT_EQ(r.data.at("passages").at(0).at("path").as_string(), "kitchen.mdx");
  EXPECT_NE(r.content.find("[" + r.data.at("passages").at(0).at("id").as_string() + "] kitchen.mdx"), std::string::npos);
}

TEST_F(Rag, ProjectTurnRetrievesFirstAndCites) {
  start_all();
  const auto p = project();
  const auto g = add_doc(p, "garden.md", kGarden);
  indexed();
  const auto chat = project_chat(p);
  auto t = turn(chat, "When should roses be pruned? [cite]");
  ASSERT_TRUE(t->wait_closed(10s));
  const auto names = t->names();
  auto pos = [&](const std::string& n) { return std::find(names.begin(), names.end(), n) - names.begin(); };
  ASSERT_LT(pos("tool_call"), static_cast<long>(names.size()));
  EXPECT_LT(pos("tool_call"), pos("token"));
  EXPECT_LT(pos("citation"), pos("token"));
  const auto call = t->last("tool_call");
  EXPECT_EQ(call.at("name").as_string(), "rag_search");
  EXPECT_EQ(call.at("round").as_int(), 0);
  const auto res = t->last("tool_result");
  EXPECT_EQ(res.at("round").as_int(), 0);
  EXPECT_NE(res.at("content").as_string().find("Roses are pruned in late winter"), std::string::npos);
  const auto cite = t->last("citation");
  EXPECT_EQ(cite.at("document_id").as_int(), g);
  const std::string id = cite.at("id").as_string();
  // The model saw the passage and cited it.
  EXPECT_NE(t->text("token").find("See [" + std::to_string(g) + ":"), std::string::npos) << t->text("token");
  const auto done = t->last("done");
  ASSERT_EQ(done.at("citations").size(), 1u) << json::dump(done);
  EXPECT_EQ(done.at("citations").at(0).at("path").as_string(), "garden.md");
  EXPECT_EQ(done.at("rounds").as_int(), 1);
  EXPECT_TRUE(t->last("stats").at("retrieval").is_object());
  std::vector<std::string> tools;
  const auto stats = t->last("stats");
  for (const auto& n : stats.at("tools").as_array()) tools.push_back(n.as_string());
  tools.resize(4);  // then table_query, for the document's table, when the sandbox works
  EXPECT_EQ(tools, (std::vector<std::string>{"rag_search", "doc_outline", "doc_read", "doc_grep"}));
  // Stored: round 0 call and result, then the answer with its citations.
  const auto m = db().exec("SELECT role, round, coalesce(tool_name, ''), citations IS NOT NULL FROM messages "
                           "WHERE chat_id = $1 ORDER BY id",
                           Params{std::to_string(chat)});
  ASSERT_EQ(m.rows(), 4);
  EXPECT_EQ(m.at(1, 0), "assistant");
  EXPECT_EQ(m.at(1, 1), "0");
  EXPECT_EQ(m.at(2, 2), "rag_search");
  EXPECT_EQ(m.at(3, 1), "1");
  EXPECT_EQ(m.at(3, 3), "t");

  // The next turn reuses the prefix (retrieval stays in history).
  auto t2 = turn(chat, "And tomatoes?");
  ASSERT_TRUE(t2->wait_closed(10s));
  EXPECT_TRUE(t2->last("stats").at("prompt_from_cache").as_bool()) << json::dump(t2->last("stats"));
}

TEST_F(Rag, ModelCallsRagSearchAgain) {
  start_all();
  const auto p = project();
  add_doc(p, "kitchen.mdx", kKitchen);
  indexed();
  const auto chat = project_chat(p);
  auto t = turn(chat, R"(Anything about baking? [call rag_search {"query": "bread dough"}])");
  ASSERT_TRUE(t->wait_closed(10s));
  std::vector<json::Value> results;
  for (const auto& [n, d] : t->events())
    if (n == "tool_result") results.push_back(d);
  ASSERT_EQ(results.size(), 2u);
  EXPECT_EQ(results[1].at("round").as_int(), 1);
  EXPECT_EQ(results[1].at("data").at("passages").at(0).at("path").as_string(), "kitchen.mdx");
  int citations = 0;
  for (const auto& n : t->names()) citations += n == "citation";
  EXPECT_GE(citations, 2);
  EXPECT_EQ(t->last("done").at("rounds").as_int(), 2);
}

TEST_F(Rag, RetrievalRunsOutsideTheSlotAndCanBeCancelled) {
  // Each reranked document takes 300 ms: retrieval takes seconds.
  start_all({"--aux-ms", "300"});
  const auto p = project();
  add_doc(p, "garden.md", kGarden);
  add_doc(p, "kitchen.mdx", kKitchen);
  indexed();
  const auto chat = project_chat(p);
  auto slow = turn(chat, "roses tomatoes bread soup harvest");
  ASSERT_TRUE(slow->wait_event("status", 5s));
  // An ad hoc chat's turn goes first: retrieval does not hold the engine.
  auto quick = turn(new_chat(), "hello");
  ASSERT_TRUE(quick->wait_closed(5s));
  EXPECT_FALSE(slow->wait_closed(1ms));
  const auto prep = queue_.snapshot().at("preparing");
  ASSERT_EQ(prep.size(), 1u);
  EXPECT_EQ(prep.at(0).at("chat_id").as_int(), chat);
  const auto t0 = std::chrono::steady_clock::now();
  EXPECT_TRUE(queue_.cancel(prep.at(0).at("job_id").as_int()));
  ASSERT_TRUE(slow->wait_closed(3s));
  EXPECT_LT(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), 1.0);
  EXPECT_EQ(slow->last("done").at("stop_reason").as_string(), "cancelled");
  // The chat is released just after its stream closes.
  EXPECT_TRUE(test::eventually([&] { return !serving_->busy.busy(chat); }, 2s));
  EXPECT_TRUE(queue_.wait_idle(2s));
}

TEST_F(Rag, ChatsWithoutDocumentsDoNotRetrieve) {
  start_all();
  const auto p = project();
  const auto chat = project_chat(p);
  auto t = turn(chat, "hi");
  ASSERT_TRUE(t->wait_closed(5s));
  for (const auto& n : t->names()) EXPECT_NE(n, "tool_call");
  EXPECT_TRUE(t->last("stats").at("tools").size() == 0u);
  // Retrieval switched off in settings: documents, but no round 0.
  add_doc(p, "garden.md", kGarden);
  indexed();
  settings_->update(json::parse(R"({"retrieval": {"auto": false}})"));
  auto t2 = turn(chat, "roses?");
  ASSERT_TRUE(t2->wait_closed(5s));
  for (const auto& n : t2->names()) EXPECT_NE(n, "tool_call");
  EXPECT_GE(t2->last("stats").at("tools").size(), 4u);  // the tools stay (and table_query, for the table)
}

}  // namespace
}  // namespace doli::server
