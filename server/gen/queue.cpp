#include "gen/queue.h"

#include <algorithm>

#include "common/log.h"

namespace doli::server {

namespace {
constexpr int kPreparers = 2;
double ms_between(Job::Clock::time_point a, Job::Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}
}  // namespace

double Job::queue_ms() const noexcept {
  if (started_at_ == Clock::time_point{}) return ms_between(submitted_at_, Clock::now());
  return ms_between(submitted_at_, started_at_);
}

GenerationQueue::~GenerationQueue() { stop(); }

void GenerationQueue::start() {
  std::lock_guard lock(mu_);
  if (thread_.joinable()) return;
  stopping_ = false;
  thread_ = std::thread([this] { worker(); });
  for (int i = 0; i < kPreparers; ++i) preparers_.emplace_back([this] { preparer(); });
}

void GenerationQueue::stop() {
  std::deque<std::shared_ptr<Job>> dropped;
  {
    std::lock_guard lock(mu_);
    stopping_ = true;
    dropped.swap(waiting_);
    for (auto& j : to_prepare_) dropped.push_back(j);
    to_prepare_.clear();
    for (auto& j : preparing_) j->cancel();
    if (active_) active_->cancel();
  }
  cv_.notify_all();
  for (auto& j : dropped) j->dropped();
  for (auto& t : preparers_)
    if (t.joinable()) t.join();
  preparers_.clear();
  if (thread_.joinable()) thread_.join();
}

std::int64_t GenerationQueue::submit(std::shared_ptr<Job> job) {
  {
    std::lock_guard lock(mu_);
    job->id_ = ++next_id_;
    job->submitted_at_ = Job::Clock::now();
    if (!stopping_ && job->needs_prepare()) {
      to_prepare_.push_back(job);
      cv_.notify_all();
      return job->id_;
    }
    if (!stopping_) {
      waiting_.push_back(job);
      job->queued(static_cast<int>(waiting_.size()), static_cast<int>(waiting_.size()));
      cv_.notify_all();
      return job->id_;
    }
  }
  job->dropped();
  return job->id_;
}

bool GenerationQueue::cancel(std::int64_t job_id) {
  std::shared_ptr<Job> dropped;
  {
    std::lock_guard lock(mu_);
    if (active_ && active_->id() == job_id) {
      active_->cancel();
      return true;
    }
    for (auto& j : preparing_) {
      if (j->id() == job_id) {
        j->cancel();  // dropped when its preparation returns
        return true;
      }
    }
    for (auto it = to_prepare_.begin(); it != to_prepare_.end() && !dropped; ++it) {
      if ((*it)->id() == job_id) {
        dropped = *it;
        dropped->cancelled_ = true;
        to_prepare_.erase(it);
        break;
      }
    }
    for (auto it = waiting_.begin(); it != waiting_.end() && !dropped; ++it) {
      if ((*it)->id() == job_id) {
        dropped = *it;
        dropped->cancelled_ = true;
        waiting_.erase(it);
        notify_positions();
        break;
      }
    }
  }
  cv_.notify_all();
  if (!dropped) return false;
  dropped->dropped();
  return true;
}

std::int64_t GenerationQueue::cancel_active() {
  std::lock_guard lock(mu_);
  if (!active_) return 0;
  active_->cancel();
  return active_->id();
}

void GenerationQueue::notify_positions() {
  const int n = static_cast<int>(waiting_.size());
  for (int i = 0; i < n; ++i) waiting_[static_cast<std::size_t>(i)]->queued(i + 1, n);
}

json::Value GenerationQueue::job_json(const Job& j, Job::Clock::time_point now) {
  json::Value v = j.describe();
  if (!v.is_object()) v = json::Object{};
  v.set("job_id", j.id());
  v.set("kind", j.kind());
  v.set("waited_ms", j.started_at_ == Job::Clock::time_point{} ? ms_between(j.submitted_at_, now)
                                                               : ms_between(j.submitted_at_, j.started_at_));
  if (j.started_at_ != Job::Clock::time_point{}) v.set("running_ms", ms_between(j.started_at_, now));
  if (j.cancelled()) v.set("cancelling", true);
  return v;
}

json::Value GenerationQueue::snapshot() const {
  std::lock_guard lock(mu_);
  const auto now = Job::Clock::now();
  json::Value out = json::Object{};
  out.set("active", active_ ? job_json(*active_, now) : json::Value());
  json::Value w = json::Array{};
  int pos = 0;
  for (const auto& j : waiting_) {
    json::Value v = job_json(*j, now);
    v.set("position", ++pos);
    w.push_back(v);
  }
  out.set("waiting", w);
  json::Value p = json::Array{};
  for (const auto& j : preparing_) p.push_back(job_json(*j, now));
  for (const auto& j : to_prepare_) p.push_back(job_json(*j, now));
  out.set("preparing", p);
  return out;
}

std::size_t GenerationQueue::waiting() const {
  std::lock_guard lock(mu_);
  return waiting_.size();
}

bool GenerationQueue::busy() const {
  std::lock_guard lock(mu_);
  return active_ != nullptr || !waiting_.empty() || !preparing_.empty() || !to_prepare_.empty();
}

bool GenerationQueue::wait_idle(std::chrono::milliseconds timeout) const {
  std::unique_lock lock(mu_);
  return cv_.wait_for(lock, timeout, [this] {
    return !active_ && waiting_.empty() && preparing_.empty() && to_prepare_.empty();
  });
}

void GenerationQueue::worker() {
  for (;;) {
    std::shared_ptr<Job> job;
    {
      std::unique_lock lock(mu_);
      cv_.wait(lock, [this] { return stopping_ || !waiting_.empty(); });
      if (stopping_) return;
      job = waiting_.front();
      waiting_.pop_front();
      if (job->cancelled()) {  // e.g. its client went away while it waited
        notify_positions();
        lock.unlock();
        job->dropped();
        cv_.notify_all();
        continue;
      }
      job->started_at_ = Job::Clock::now();
      active_ = job;
      notify_positions();
    }
    try {
      job->run();
    } catch (const std::exception& e) {
      log::error("queue: {} job {} failed: {}", job->kind(), job->id(), e.what());
    }
    {
      std::lock_guard lock(mu_);
      active_.reset();
    }
    cv_.notify_all();
  }
}

void GenerationQueue::preparer() {
  for (;;) {
    std::shared_ptr<Job> job;
    {
      std::unique_lock lock(mu_);
      cv_.wait(lock, [this] { return stopping_ || !to_prepare_.empty(); });
      if (stopping_) return;
      job = to_prepare_.front();
      to_prepare_.pop_front();
      preparing_.push_back(job);
    }
    bool ok = false;
    if (!job->cancelled()) {
      try {
        ok = job->prepare();
      } catch (const std::exception& e) {
        log::error("queue: {} job {}: preparation failed: {}", job->kind(), job->id(), e.what());
        ok = true;  // the job runs without what preparation would have added
      }
    }
    bool drop = false;
    {
      std::lock_guard lock(mu_);
      preparing_.erase(std::find(preparing_.begin(), preparing_.end(), job));
      if (ok) {
        if (stopping_ || job->cancelled()) {
          drop = true;
        } else {
          // In submission order: a job does not lose its place by preparing
          // longer than one submitted after it.
          job->submitted_at_ = Job::Clock::now();  // queue time counts from here
          auto at = std::find_if(waiting_.begin(), waiting_.end(),
                                 [&](const std::shared_ptr<Job>& w) { return w->id() > job->id(); });
          waiting_.insert(at, job);
          notify_positions();
        }
      }
    }
    cv_.notify_all();
    if (drop) job->dropped();
  }
}

}  // namespace doli::server
