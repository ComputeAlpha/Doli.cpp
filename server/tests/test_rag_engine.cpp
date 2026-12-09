// Retrieval with the real models (M2.3). The corpus is this repository's
// own Markdown (docs/ and deploy/, 19 files, about 230 KB).
//
//   RagAux (cpu-model): the aux engine alone: ingest throughput, retrieval
//     quality on questions whose answer section is known, and the latency
//     of each stage at several reranker settings.
//   RagEndToEnd (gpu): a project chat with the LLM and the aux engine: the
//     model answers from the retrieved passages and cites them.

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <sstream>

#include "chat_test_support.h"
#include "rag/aux.h"
#include "rag/ingest.h"
#include "rag/retrieval.h"

namespace doli::server {
namespace {

namespace fs = std::filesystem;
using Params = std::vector<std::optional<std::string>>;
using Clock = std::chrono::steady_clock;

double secs(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

std::vector<std::pair<std::string, std::string>> corpus() {
  std::vector<std::pair<std::string, std::string>> out;
  const fs::path root = DOLI_SOURCE_DIR;
  for (const char* dir : {"docs", "deploy"}) {
    for (const auto& e : fs::recursive_directory_iterator(root / dir)) {
      if (e.path().extension() != ".md") continue;
      std::ifstream f(e.path());
      std::stringstream ss;
      ss << f.rdbuf();
      out.emplace_back(fs::relative(e.path(), root).string(), ss.str());
    }
  }
  std::sort(out.begin(), out.end());
  return out;
}

class RealRag : public ::testing::Test {
 protected:
  void SetUp() override {
    DOLI_REQUIRE_DB();
    tdb_ = std::make_unique<test::TempDatabase>();
    {
      db::PgConnection c(tdb_->conninfo());
      db::migrate(c, db::builtin_migrations());
    }
    cfg_.db_conninfo = tdb_->conninfo();
    cfg_.engines.binary = test::engine_bin();
    cfg_.engines.socket_dir = dir_.path();
    cfg_.engines.log_dir = dir_.path() / "logs";
    cfg_.engines.runs_dir = dir_.path() / "runs";
    cfg_.engines.aux.startup_timeout = 120s;
    cfg_.engines.llm.startup_timeout = 180s;
    cfg_.engines.llm.enabled = with_llm();
  }
  virtual bool with_llm() const { return false; }
  void start() {
    settings_ = std::make_unique<SettingsStore>(cfg_.db_conninfo);
    settings_->load();
    supervisor_ = std::make_unique<Supervisor>(cfg_.engines);
    supervisor_->start();
    ASSERT_TRUE(supervisor_->get("aux")->wait_ready(120s)) << supervisor_->get("aux")->status().last_error;
    ingest_ = std::make_unique<rag::IngestWorker>(cfg_.db_conninfo, supervisor_.get(), settings_.get());
    ingest_->start();
  }
  void TearDown() override {
    queue_.stop();
    if (ingest_) ingest_->stop();
    if (supervisor_) supervisor_->stop();
  }
  db::PgConnection& db() {
    if (!conn_) conn_ = std::make_unique<db::PgConnection>(cfg_.db_conninfo);
    return *conn_;
  }
  std::int64_t load_corpus() {
    const auto p = std::stoll(db().exec("INSERT INTO projects (name) VALUES ('doli docs') RETURNING id").at(0, 0));
    for (const auto& [path, content] : corpus()) {
      db().exec("INSERT INTO documents (project_id, path, content, content_hash, kind, bytes) VALUES ($1, $2, $3, "
                "encode(sha256(convert_to($3, 'UTF8')), 'hex'), 'md', $4)",
                Params{std::to_string(p), path, content, std::to_string(content.size())});
    }
    const auto t0 = Clock::now();
    ingest_->wake();
    EXPECT_TRUE(ingest_->wait_idle(1200s));
    const double s = secs(t0);
    const auto r = db().exec("SELECT count(*), sum(chunk_count), sum(token_count), count(*) FILTER (WHERE status = "
                             "'ready') FROM documents WHERE project_id = $1",
                             Params{std::to_string(p)});
    const auto chunk_tokens = db().exec("SELECT sum(token_count), max(token_count) FROM chunks WHERE project_id = $1",
                                        Params{std::to_string(p)});
    std::printf("[ metric ] ingest: %s documents (%s ready), %s chunks, %s document tokens, %s chunk tokens "
                "(max %s) in %.1f s: %.0f chunk tokens/s\n",
                r.at(0, 0).c_str(), r.at(0, 3).c_str(), r.at(0, 1).c_str(), r.at(0, 2).c_str(),
                chunk_tokens.at(0, 0).c_str(), chunk_tokens.at(0, 1).c_str(), s, std::stod(chunk_tokens.at(0, 0)) / s);
    EXPECT_EQ(r.at(0, 0), r.at(0, 3));
    return p;
  }

  test::TempDir dir_;
  std::unique_ptr<test::TempDatabase> tdb_;
  Config cfg_ = default_config();
  std::unique_ptr<db::PgConnection> conn_;
  std::unique_ptr<SettingsStore> settings_;
  std::unique_ptr<Supervisor> supervisor_;
  std::unique_ptr<rag::IngestWorker> ingest_;
  GenerationQueue queue_;
};

using RagAux = RealRag;

// Questions and where their answer is: a path and a heading on the passage's path.
struct Case {
  const char* question;
  const char* path;
  const char* heading;
};
const Case kCases[] = {
    {"What chunk size and overlap does ingest use?", "docs/doli_spec.md", "Retrieval pipeline"},
    {"Which API does the web_search tool call?", "docs/doli_spec.md", "Other tools"},
    {"How does the table_query sandbox stop SQL from switching back to the server's role?", "", "table_query"},
    {"How long does the aux engine take to rerank 30 candidates?", "docs/reports/m1.6-vision-aux-ipc.md", ""},
    {"How do I give the database user the CREATEROLE attribute?", "deploy/postgres.md", ""},
    {"Which Drogon version is built from source, and why not Ubuntu's?", "", ""},
};

#ifdef DOLI_RAG_CASES_AUX
TEST_F(RagAux, IngestsTheDocsAndFindsAnswers) {
  start();
  const auto p = load_corpus();
  auto aux = rag::aux_client(supervisor_.get(), 10s);
  ASSERT_TRUE(aux);
  const json::Value settings = settings_->get();
  int found = 0, found_top = 0;
  for (const auto& c : kCases) {
    const auto o = rag::search_options(settings);
    const auto r = rag::search(db(), aux, p, c.question, o, nullptr);
    std::printf("\n[ query ] %s\n", c.question);
    std::printf("  embed %.0f ms, dense %.1f ms, sparse %.1f ms, rerank %.0f ms (%zu candidates), total %.0f ms\n",
                r.timings.at("embed_ms").as_double(), r.timings.at("dense_ms").as_double(),
                r.timings.at("sparse_ms").as_double(), r.timings.at("rerank_ms").as_double(), r.candidates.size(),
                r.timings.at("total_ms").as_double());
    int rank = 0;
    for (std::size_t i = 0; i < r.passages.size() && i < 4; ++i) {
      const auto& x = r.passages[i];
      std::string hp;
      for (const auto& h : x.heading_path) hp += (hp.empty() ? "" : " > ") + h;
      std::printf("  %zu. %.3f [%s] %s | %s (dense %d, text %d)\n", i + 1, *x.score, x.cite_id().c_str(),
                  x.path.c_str(), hp.c_str(), x.dense_rank, x.sparse_rank);
      const bool path_ok = !*c.path || x.path == c.path;
      const bool head_ok = !*c.heading || hp.find(c.heading) != std::string::npos;
      if (path_ok && head_ok && rank == 0 && (*c.path || *c.heading)) rank = static_cast<int>(i) + 1;
    }
    if (*c.path || *c.heading) {
      found += rank > 0;
      found_top += rank == 1;
      std::printf("  expected section at rank %d\n", rank);
    }
  }
  std::printf("\n[ metric ] retrieval: %d of 5 expected sections in the top 4, %d at rank 1\n", found, found_top);
  EXPECT_GE(found, 4);

  // Reranker cost at other settings (decision: candidates and passage length).
  const char* q = kCases[0].question;
  for (const auto& [keep, max_tokens] : std::vector<std::pair<int, int>>{{30, 512}, {20, 512}, {30, 256}, {15, 256}}) {
    auto o = rag::search_options(settings);
    o.fuse_keep = keep;
    o.rerank_max_tokens = max_tokens;
    const auto r = rag::search(db(), aux, p, q, o, nullptr);
    std::string top = r.passages.empty() ? "-" : r.passages[0].path + " " + r.passages[0].cite_id();
    std::printf("[ metric ] rerank %d candidates, passages cut to %d tokens: %.0f ms (total %.0f ms); top %s\n", keep,
                max_tokens, r.timings.at("rerank_ms").as_double(), r.timings.at("total_ms").as_double(), top.c_str());
  }
}

#endif

class RagEndToEnd : public RealRag {
 protected:
  bool with_llm() const override { return true; }
};

#ifdef DOLI_RAG_CASES_GPU
TEST_F(RagEndToEnd, AnswersFromTheDocumentsWithCitations) {
  start();
  ASSERT_TRUE(supervisor_->get("llm")->wait_ready(180s)) << supervisor_->get("llm")->status().last_error;
  settings_->update(json::parse(R"({"sampler": {"temperature": 0.0}, "reasoning_effort": {"project": "low"}})"));
  const auto p = load_corpus();
  Serving s;
  s.config = cfg_;
  s.supervisor = supervisor_.get();
  s.settings = settings_.get();
  s.queue = &queue_;
  queue_.start();
  const auto chat = std::stoll(db().exec("INSERT INTO chats (title, project_id) VALUES ('t', $1) RETURNING id",
                                         Params{std::to_string(p)})
                                   .at(0, 0));
  auto ask = [&](const std::string& q) {
    TurnRequest r;
    r.chat_id = chat;
    r.max_tokens = 1500;
    r.user_message_id = std::stoll(db().exec("INSERT INTO messages (chat_id, role, content) VALUES ($1, 'user', $2) "
                                             "RETURNING id",
                                             Params{std::to_string(chat), q})
                                       .at(0, 0));
    auto out = std::make_shared<Collector>();
    EXPECT_TRUE(s.busy.claim(chat));
    queue_.submit(std::make_shared<ChatTurnJob>(s, r, out));
    EXPECT_TRUE(out->wait_closed(300s));
    return out;
  };
  const auto t0 = Clock::now();
  auto t = ask("What chunk size and overlap does document ingest use? Answer in one sentence.");
  const double s1 = secs(t0);
  const std::string answer = t->text("token");
  const auto done = t->last("done");
  const auto stats = t->last("stats");
  std::printf("[ answer ] %s\n[ metric ] turn %.1f s; retrieval %.0f ms; prompt %lld tokens; citations %zu; rounds %lld\n",
              answer.c_str(), s1, stats.at("retrieval").at("ms").as_double(),
              static_cast<long long>(stats.at("prompt_tokens").as_int()), done.at("citations").size(),
              static_cast<long long>(done.at("rounds").as_int()));
  EXPECT_NE(answer.find("512"), std::string::npos);
  EXPECT_NE(answer.find("64"), std::string::npos);
  EXPECT_GE(done.at("citations").size(), 1u) << answer;
  EXPECT_EQ(stats.at("timings").at("grammar_violations").as_int(), 0);

  // A follow-up that needs a document tool or another search.
  auto t2 = ask("Now look in the M1.6 report: how long does reranking 30 candidates take on Doli? Cite it.");
  const std::string a2 = t2->text("token");
  std::vector<std::string> calls;
  for (const auto& [n, d] : t2->events())
    if (n == "tool_call") calls.push_back(d.at("name").as_string() + json::dump(d.at("arguments")));
  std::printf("[ answer ] %s\n[ tools ]", a2.c_str());
  for (const auto& c : calls) std::printf(" %s", c.c_str());
  std::printf("\n[ metric ] reused %lld of %lld prompt tokens\n",
              static_cast<long long>(t2->last("stats").at("reused_tokens").as_int()),
              static_cast<long long>(t2->last("stats").at("prompt_tokens").as_int()));
  EXPECT_NE(a2.find("8.4"), std::string::npos) << a2;  // 8.46 s
}
#endif

}  // namespace
}  // namespace doli::server
