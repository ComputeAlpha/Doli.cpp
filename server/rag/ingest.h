#pragma once
// Ingest (spec 7.4): a document stored by the API is `pending`; the ingest
// worker parses it, chunks it, embeds the chunks on the aux engine and
// stores everything in one transaction (status `ready`, or `error` with a
// reason). Chunks whose embedded text did not change since the last index
// keep their vectors. Markdown tables become table_query tables (source
// "markdown") when the database supports the sandbox. A document whose
// content changes while it is indexed is indexed again.
//
// The worker runs one document at a time and embeds in small batches, so a
// chat's query embedding waits at most one batch on the aux engine.

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>

#include "common/json.h"
#include "db/pg.h"
#include "rag/aux.h"

namespace doli::server {
class Supervisor;
class SettingsStore;
}  // namespace doli::server

namespace doli::server::rag {

class IngestError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

struct IndexOutcome {
  bool indexed = false;    // false: cancelled, or the content changed meanwhile (pending again)
  int chunks = 0, embedded = 0, reused = 0, tables = 0;
  double ms = 0;
};

// Indexes one document. Throws EngineError when the aux engine fails (the
// document goes back to pending) and IngestError for documents that cannot
// be indexed (status error).
IndexOutcome index_document(db::PgConnection& c, AuxModels& aux, std::int64_t document_id, const json::Value& settings,
                            const std::function<bool()>& stop);

// "md" or "mdx" from a path; empty when the extension is not accepted.
std::string document_kind(const std::string& path);
// A clean relative path: forward slashes, no "." or ".." parts, no leading
// slash, at most 500 bytes. Empty when unusable.
std::string clean_path(const std::string& path);

// Inserts or replaces a document by (project, path) in the caller's
// transaction. Unchanged content keeps its status (unless it is error);
// changed content goes back to pending. change: created, updated, unchanged.
struct Upserted {
  std::int64_t id = 0;
  std::string status, change;
};
Upserted upsert_document(db::PgConnection& c, std::int64_t project, const std::string& path,
                         const std::string& content, const std::string& kind);

class IngestWorker {
 public:
  IngestWorker(std::string conninfo, Supervisor* supervisor, SettingsStore* settings);
  ~IngestWorker();
  IngestWorker(const IngestWorker&) = delete;
  IngestWorker& operator=(const IngestWorker&) = delete;

  // Documents left `indexing` by a previous run go back to pending.
  void start();
  void stop();
  // New pending documents.
  void wake();
  // {"running": bool, "current": id|null, "indexed": n, "failed": n}
  json::Value status() const;
  // Until no document is pending or indexing (tests).
  bool wait_idle(std::chrono::milliseconds timeout);

 private:
  void loop();

  std::string conninfo_;
  Supervisor* supervisor_;
  SettingsStore* settings_;
  mutable std::mutex mu_;
  std::condition_variable cv_;
  bool stopping_ = false, woken_ = false;
  std::thread thread_;
  std::atomic<std::int64_t> current_{0}, indexed_{0}, failed_{0};
};

}  // namespace doli::server::rag
