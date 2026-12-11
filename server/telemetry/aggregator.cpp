#include "telemetry/aggregator.h"

#include <filesystem>

#include "common/log.h"
#include "db/pg.h"
#include "telemetry/analytics.h"

namespace doli::server {

Aggregator::~Aggregator() { stop(); }

void Aggregator::start(bool backfill) {
  if (thread_.joinable()) return;
  {
    std::lock_guard lock(mu_);
    quit_ = false;
  }
  thread_ = std::thread([this, backfill] { run(backfill); });
}

void Aggregator::stop() {
  {
    std::lock_guard lock(mu_);
    quit_ = true;
  }
  cv_.notify_all();
  if (thread_.joinable()) thread_.join();
}

void Aggregator::enqueue(std::int64_t run_id, std::string trace_path, std::vector<TokenClass> classes) {
  {
    std::lock_guard lock(mu_);
    tasks_.push_back(Task{run_id, std::move(trace_path), std::move(classes)});
  }
  cv_.notify_all();
}

bool Aggregator::wait_idle(std::chrono::milliseconds timeout) {
  std::unique_lock lock(mu_);
  return cv_.wait_for(lock, timeout, [this] { return tasks_.empty() && !busy_; });
}

void Aggregator::run(bool backfill) {
  db::Db db(conninfo_);
  if (backfill) {
    try {
      const auto r = db.conn().exec(
          "SELECT id, trace_path FROM runs r WHERE trace_path IS NOT NULL "
          "AND NOT EXISTS (SELECT 1 FROM run_aggregates a WHERE a.run_id = r.id) ORDER BY id");
      std::lock_guard lock(mu_);
      for (int i = 0; i < r.rows(); ++i) tasks_.push_back(Task{std::stoll(r.at(i, 0)), r.at(i, 1), {}});
      if (r.rows() > 0) log::info("aggregates: {} run(s) to backfill", r.rows());
    } catch (const std::exception& e) {
      log::warn("aggregates: backfill query failed: {}", e.what());
    }
  }
  for (;;) {
    Task t;
    {
      std::unique_lock lock(mu_);
      busy_ = false;
      cv_.notify_all();
      cv_.wait(lock, [this] { return quit_ || !tasks_.empty(); });
      if (quit_) return;
      t = std::move(tasks_.front());
      tasks_.pop_front();
      busy_ = true;
    }
    try {
      process(db, t);
    } catch (const std::exception& e) {
      log::warn("aggregates: run {}: {}", t.run_id, e.what());
    }
    ++processed_;
  }
}

void Aggregator::process(db::Db& db, const Task& t) {
  namespace an = analytics;
  if (!std::filesystem::exists(t.trace)) {
    log::warn("aggregates: run {}: trace {} is missing", t.run_id, t.trace);
    return;
  }
  const auto idx = an::index_trace(t.trace);
  const auto frames = an::read_frames(t.trace);
  const auto agg = an::aggregate_run(frames, t.classes);
  auto& c = db.conn();
  c.exec("BEGIN");
  try {
    c.exec("UPDATE runs SET frame_count = $2, frames_offset = $3 WHERE id = $1",
           {std::to_string(t.run_id), std::to_string(idx.frame_count), std::to_string(idx.frames_offset)});
    c.exec("INSERT INTO run_aggregates (run_id, expert_hist, loop_stats, throughput_breakdown) "
           "SELECT $1, $2::jsonb, $3::jsonb, $4::jsonb WHERE EXISTS (SELECT 1 FROM runs WHERE id = $1) "
           "ON CONFLICT (run_id) DO UPDATE SET expert_hist = EXCLUDED.expert_hist, "
           "loop_stats = EXCLUDED.loop_stats, throughput_breakdown = EXCLUDED.throughput_breakdown, "
           "computed_at = now()",
           {std::to_string(t.run_id), json::dump(agg.expert_hist), json::dump(agg.loop_stats),
            json::dump(agg.throughput_breakdown)});
    c.exec("COMMIT");
  } catch (...) {
    try {
      c.exec("ROLLBACK");
    } catch (...) {
    }
    throw;
  }
}

}  // namespace doli::server
