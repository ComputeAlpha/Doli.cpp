#pragma once
// Run records on disk (decision 2026-12-11, M3.5): the engine writes one
// directory per generation under engines.runs_dir (frames.trace, about 2 KB
// per generated token, and run.json, the replay record). Without limits
// they grow by tens of GB a year.
//
//   - Runs older than run_retention_days (default 7; 0 keeps everything)
//     lose their directory: the run row keeps its summary, timings and
//     aggregates (history and analytics stay), but frame_count and
//     trace_path become NULL (no playback), and replay answers
//     not_replayable.
//   - Directories no run refers to (deleted chats and projects, a turn that
//     failed before its run was stored) are removed once nothing has been
//     written to them for an hour, so a generation in progress is safe.
//   - Deleting a chat or a project removes its runs' directories at once
//     (remove_runs; the rows go by ON DELETE CASCADE, migration 0006).
//
// One thread with its own connection: a sweep at start and every hour, the
// disk use measured every 10 minutes and after deletes (System screen).
// Only directories named like engine run ids are ever touched.

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "common/json.h"

namespace doli::server {

namespace db {
class PgConnection;
}

class RunRetention {
 public:
  RunRetention(std::string conninfo, std::filesystem::path runs_dir, int retention_days);
  ~RunRetention();
  RunRetention(const RunRetention&) = delete;
  RunRetention& operator=(const RunRetention&) = delete;

  void start();
  void stop();

  struct Sweep {
    int expired = 0;   // directories of runs older than the retention period
    int orphans = 0;   // directories no run refers to
    std::uint64_t bytes = 0;
  };
  // One sweep now, on the caller's connection (tests, and the thread).
  // `orphan_quiet`: how long a directory nobody refers to must have been
  // left untouched before it goes.
  Sweep sweep(db::PgConnection& db, std::chrono::seconds orphan_quiet = std::chrono::hours(1));

  // Removes these engine runs' directories now (a deleted chat's runs).
  // Ids that are not plain run ids are ignored.
  void remove_runs(const std::vector<std::string>& engine_run_ids);

  // {runs_dir, runs_bytes, run_dirs, retention_days, database_bytes,
  //  measured_at, last_sweep: {at, expired, orphans, bytes}} or null before
  // the first measurement.
  json::Value storage() const;
  // Measure again soon (after a delete).
  void wake();

  static bool is_run_id(const std::string& name);

 private:
  void run();
  void measure(db::PgConnection& db);
  std::uint64_t remove_dir(const std::string& id);

  const std::string conninfo_;
  const std::filesystem::path runs_dir_;
  const int days_;
  std::thread thread_;
  mutable std::mutex mu_;
  std::condition_variable cv_;
  bool quit_ = false;
  bool woken_ = false;
  json::Value storage_;
  json::Value last_sweep_;
};

}  // namespace doli::server
