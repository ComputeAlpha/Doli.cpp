#pragma once
// The generation queue (spec 7.2): one job at a time on the LLM engine, the
// rest wait first in, first out. Jobs are chat turns, context-mode switches
// and replays; all of them need the engine to themselves.
//
// While a job waits it is told its position (1 = next) whenever that
// changes. Cancelling a waiting job removes it (Job::dropped); cancelling
// the running one calls Job::cancel, which stops the engine within a token.

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "common/json.h"

namespace doli::server {

class Job {
 public:
  using Clock = std::chrono::steady_clock;
  virtual ~Job() = default;

  virtual const char* kind() const = 0;
  // Fields for GET /api/queue (chat_id, ...).
  virtual json::Value describe() const { return json::Object{}; }
  // Runs on the queue's worker thread; returns when the job is over.
  virtual void run() = 0;
  // Asks the running job to stop soon. Any thread; may be called repeatedly.
  virtual void cancel() { cancelled_ = true; }
  // The job was cancelled (or the server stopped) before it ran.
  virtual void dropped() {}
  // Position among the waiting jobs (1 = next) and how many wait.
  virtual void queued(int position, int waiting) { (void)position, (void)waiting; }

  std::int64_t id() const noexcept { return id_; }
  bool cancelled() const noexcept { return cancelled_.load(); }
  Clock::time_point submitted_at() const noexcept { return submitted_at_; }
  Clock::time_point started_at() const noexcept { return started_at_; }
  double queue_ms() const noexcept;

 protected:
  std::atomic<bool> cancelled_{false};

 private:
  friend class GenerationQueue;
  std::int64_t id_ = 0;
  Clock::time_point submitted_at_{};
  Clock::time_point started_at_{};
};

class GenerationQueue {
 public:
  GenerationQueue() = default;
  ~GenerationQueue();
  GenerationQueue(const GenerationQueue&) = delete;
  GenerationQueue& operator=(const GenerationQueue&) = delete;

  void start();
  // Drops waiting jobs, cancels the running one and joins the worker.
  void stop();

  // Queues a job and returns its id. After stop(), the job is dropped at once.
  std::int64_t submit(std::shared_ptr<Job> job);
  // Cancels a waiting or running job. False when the id is unknown.
  bool cancel(std::int64_t job_id);
  // Cancels the running job, if any; returns its id or 0.
  std::int64_t cancel_active();

  // {"active": {...} | null, "waiting": [{...}, ...]}
  json::Value snapshot() const;
  std::size_t waiting() const;
  bool busy() const;
  // Waits until nothing runs or waits (tests).
  bool wait_idle(std::chrono::milliseconds timeout) const;

 private:
  void worker();
  void notify_positions();  // with mu_ held
  static json::Value job_json(const Job& j, Job::Clock::time_point now);

  mutable std::mutex mu_;
  mutable std::condition_variable cv_;
  std::deque<std::shared_ptr<Job>> waiting_;
  std::shared_ptr<Job> active_;
  std::int64_t next_id_ = 0;
  bool stopping_ = false;
  std::thread thread_;
};

}  // namespace doli::server
