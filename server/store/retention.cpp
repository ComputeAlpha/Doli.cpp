#include "store/retention.h"

#include <ctime>
#include <memory>
#include <optional>
#include <regex>
#include <set>

#include "common/log.h"
#include "db/pg.h"

namespace doli::server {

namespace fs = std::filesystem;
namespace log = doli::log;
using Params = std::vector<std::optional<std::string>>;

namespace {

std::string iso_now() {
  char buf[32];
  const std::time_t t = std::time(nullptr);
  std::strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&t));
  return buf;
}

// Size of a directory's files, and the newest write time in it.
std::pair<std::uint64_t, fs::file_time_type> dir_stats(const fs::path& dir) {
  std::uint64_t bytes = 0;
  std::error_code ec;
  fs::file_time_type newest = fs::last_write_time(dir, ec);
  for (auto it = fs::recursive_directory_iterator(dir, ec); !ec && it != fs::recursive_directory_iterator();
       it.increment(ec)) {
    std::error_code e2;
    if (it->is_regular_file(e2)) bytes += it->file_size(e2);
    const auto t = it->last_write_time(e2);
    if (!e2 && t > newest) newest = t;
  }
  return {bytes, newest};
}

std::string pg_text_array(const std::vector<std::string>& xs) {
  std::string s = "{";
  for (std::size_t i = 0; i < xs.size(); ++i) s += (i ? ",\"" : "\"") + xs[i] + "\"";  // ids are [0-9a-z-] only
  return s + "}";
}

}  // namespace

RunRetention::RunRetention(std::string conninfo, fs::path runs_dir, int retention_days)
    : conninfo_(std::move(conninfo)), runs_dir_(std::move(runs_dir)), days_(retention_days) {}

RunRetention::~RunRetention() { stop(); }

bool RunRetention::is_run_id(const std::string& name) {
  static const std::regex re(R"(^(\d{8}-\d{6}-\d+|fake-\d+-\d+)$)");
  return std::regex_match(name, re);
}

void RunRetention::start() {
  if (thread_.joinable()) return;
  quit_ = false;
  thread_ = std::thread([this] { run(); });
}

void RunRetention::stop() {
  {
    std::lock_guard lock(mu_);
    quit_ = true;
  }
  cv_.notify_all();
  if (thread_.joinable()) thread_.join();
}

void RunRetention::wake() {
  {
    std::lock_guard lock(mu_);
    woken_ = true;
  }
  cv_.notify_all();
}

json::Value RunRetention::storage() const {
  std::lock_guard lock(mu_);
  return storage_;
}

std::uint64_t RunRetention::remove_dir(const std::string& id) {
  if (!is_run_id(id)) return 0;
  const fs::path dir = runs_dir_ / id;
  std::error_code ec;
  if (!fs::is_directory(fs::symlink_status(dir, ec))) return 0;
  const auto bytes = dir_stats(dir).first;
  fs::remove_all(dir, ec);
  if (ec) {
    log::warn("retention: cannot remove {}: {}", dir.string(), ec.message());
    return 0;
  }
  return bytes;
}

void RunRetention::remove_runs(const std::vector<std::string>& ids) {
  std::uint64_t bytes = 0;
  int n = 0;
  for (const auto& id : ids)
    if (const auto b = remove_dir(id); b > 0) {
      bytes += b;
      ++n;
    }
  if (n) log::info("retention: removed {} run record(s) of deleted chats ({} KiB)", n, bytes / 1024);
  wake();
}

RunRetention::Sweep RunRetention::sweep(db::PgConnection& db, std::chrono::seconds orphan_quiet) {
  Sweep s;
  std::error_code ec;
  if (!fs::is_directory(runs_dir_, ec)) return s;
  // Old runs first lose their trace in the database, so a reader never gets
  // a path whose file is about to go.
  std::set<std::string> expired;
  if (days_ > 0) {
    const auto r = db.exec(
        "UPDATE runs SET trace_path = NULL, frame_count = NULL, frames_offset = NULL "
        "WHERE created_at < now() - make_interval(days => $1::int) AND (trace_path IS NOT NULL OR frame_count IS NOT NULL) "
        "RETURNING engine_run_id",
        Params{std::to_string(days_)});
    for (int i = 0; i < r.rows(); ++i)
      if (auto id = r.get(i, 0)) expired.insert(*id);
  }
  std::vector<std::string> names;
  for (const auto& e : fs::directory_iterator(runs_dir_, ec))
    if (std::error_code e2; e.is_directory(e2) && is_run_id(e.path().filename().string()))
      names.push_back(e.path().filename().string());
  if (names.empty()) return s;
  // Which directories belong to a run, and whether that run is past retention.
  std::set<std::string> known, old;
  const auto r = db.exec(
      "SELECT engine_run_id, $2::int > 0 AND created_at < now() - make_interval(days => $2::int) FROM runs "
      "WHERE engine_run_id = ANY($1::text[])",
      Params{pg_text_array(names), std::to_string(days_)});
  for (int i = 0; i < r.rows(); ++i) {
    known.insert(r.at(i, 0));
    if (r.at(i, 1) == "t") old.insert(r.at(i, 0));
  }
  const auto now = fs::file_time_type::clock::now();
  for (const auto& id : names) {
    if (old.contains(id) || expired.contains(id)) {
      s.bytes += remove_dir(id);
      ++s.expired;
    } else if (!known.contains(id)) {
      if (now - dir_stats(runs_dir_ / id).second < orphan_quiet) continue;  // maybe a generation in progress
      s.bytes += remove_dir(id);
      ++s.orphans;
    }
  }
  return s;
}

void RunRetention::measure(db::PgConnection& db) {
  std::uint64_t bytes = 0;
  std::int64_t dirs = 0;
  std::error_code ec;
  if (fs::is_directory(runs_dir_, ec)) {
    for (const auto& e : fs::directory_iterator(runs_dir_, ec)) {
      std::error_code e2;
      if (!e.is_directory(e2)) continue;
      ++dirs;
      bytes += dir_stats(e.path()).first;
    }
  }
  json::Value o = json::Object{};
  o.set("runs_dir", runs_dir_.string());
  o.set("runs_bytes", static_cast<std::int64_t>(bytes));
  o.set("run_dirs", dirs);
  o.set("retention_days", days_);
  try {
    o.set("database_bytes", static_cast<std::int64_t>(std::stoll(db.exec("SELECT pg_database_size(current_database())").at(0, 0))));
  } catch (const std::exception&) {
    o.set("database_bytes", json::Value());
  }
  o.set("measured_at", iso_now());
  std::lock_guard lock(mu_);
  o.set("last_sweep", last_sweep_);
  storage_ = std::move(o);
}

void RunRetention::run() {
  using Clock = std::chrono::steady_clock;
  auto next_sweep = Clock::now();
  auto next_measure = Clock::now();
  std::unique_ptr<db::PgConnection> db;
  for (;;) {
    {
      std::unique_lock lock(mu_);
      cv_.wait_until(lock, std::min(next_sweep, next_measure), [&] { return quit_ || woken_; });
      if (quit_) return;
      if (woken_) next_measure = Clock::now();
      woken_ = false;
    }
    try {
      if (!db) db = std::make_unique<db::PgConnection>(conninfo_);
      if (Clock::now() >= next_sweep) {
        const auto s = sweep(*db);
        if (s.expired || s.orphans)
          log::info("retention: removed {} run record(s) older than {} days and {} unreferenced ({} MiB)", s.expired,
                    days_, s.orphans, s.bytes >> 20);
        json::Value ls = json::Object{};
        ls.set("at", iso_now());
        ls.set("expired", s.expired);
        ls.set("orphans", s.orphans);
        ls.set("bytes", static_cast<std::int64_t>(s.bytes));
        {
          std::lock_guard lock(mu_);
          last_sweep_ = std::move(ls);
        }
        next_sweep = Clock::now() + std::chrono::hours(1);
      }
      measure(*db);
      next_measure = Clock::now() + std::chrono::minutes(10);
    } catch (const std::exception& e) {
      log::warn("retention: {}", e.what());
      db.reset();
      next_measure = Clock::now() + std::chrono::minutes(1);
      if (next_sweep <= Clock::now()) next_sweep = Clock::now() + std::chrono::minutes(1);
    }
  }
}

}  // namespace doli::server
