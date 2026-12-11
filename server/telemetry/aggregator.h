#pragma once
// Background indexing of finished runs (spec 6.2): for each run with a
// trace file, records the trace index on the run row (frame_count,
// frames_offset) and stores its run_aggregates row. One thread with its own
// database connection, so generation never waits for it.
//
// At start it also picks up runs that have a trace but no aggregates (the
// server stopped before it got to them); those are classed as answer tokens
// throughout, since their output classes are not stored.

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "chat/output_parser.h"

namespace doli::server {

namespace db {
class Db;
}

class Aggregator {
 public:
  explicit Aggregator(std::string conninfo) : conninfo_(std::move(conninfo)) {}
  ~Aggregator();
  Aggregator(const Aggregator&) = delete;
  Aggregator& operator=(const Aggregator&) = delete;

  void start(bool backfill = true);
  void stop();

  void enqueue(std::int64_t run_id, std::string trace_path, std::vector<TokenClass> classes);
  // Waits until every queued run is done (tests).
  bool wait_idle(std::chrono::milliseconds timeout);
  std::int64_t processed() const noexcept { return processed_.load(); }

 private:
  struct Task {
    std::int64_t run_id;
    std::string trace;
    std::vector<TokenClass> classes;
  };
  void run(bool backfill);
  void process(db::Db& db, const Task& t);

  const std::string conninfo_;
  std::thread thread_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<Task> tasks_;
  bool busy_ = false;
  bool quit_ = false;
  std::atomic<std::int64_t> processed_{0};
};

}  // namespace doli::server
