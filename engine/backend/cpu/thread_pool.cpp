#include "backend/cpu/thread_pool.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <utility>

#include <immintrin.h>
#include <pthread.h>
#include <sched.h>

namespace doli::cpu {

void ThreadPool::pin_caller() const noexcept {
  if (opt_.cpus.empty()) return;
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(opt_.cpus[0], &set);
  pthread_setaffinity_np(pthread_self(), sizeof set, &set);
}

int ThreadPool::physical_cores() {
  // Count distinct (physical id, core id) pairs; fall back to the logical count.
  std::ifstream in("/proc/cpuinfo");
  std::set<std::pair<int, int>> cores;
  int phys = 0;
  std::string line;
  while (std::getline(in, line)) {
    const auto colon = line.find(':');
    if (colon == std::string::npos) continue;
    const std::string key = line.substr(0, line.find_last_not_of(" \t", colon - 1) + 1);
    if (key == "physical id") phys = std::stoi(line.substr(colon + 1));
    if (key == "core id") cores.emplace(phys, std::stoi(line.substr(colon + 1)));
  }
  if (!cores.empty()) return static_cast<int>(cores.size());
  return std::max(1u, std::thread::hardware_concurrency());
}

std::vector<int> core_cpus() {
  // (package, core) -> lowest logical CPU, among the CPUs this process may use.
  namespace fs = std::filesystem;
  cpu_set_t allowed;
  CPU_ZERO(&allowed);
  const bool have_mask = sched_getaffinity(0, sizeof allowed, &allowed) == 0;
  std::map<std::pair<int, int>, int> first;
  std::error_code ec;
  for (const auto& e : fs::directory_iterator("/sys/devices/system/cpu", ec)) {
    const std::string name = e.path().filename().string();
    if (name.size() < 4 || name.compare(0, 3, "cpu") != 0 ||
        name.find_first_not_of("0123456789", 3) != std::string::npos) {
      continue;
    }
    const int cpu = std::stoi(name.substr(3));
    if (have_mask && !CPU_ISSET(cpu, &allowed)) continue;
    int pkg = -1, core = -1;
    std::ifstream(e.path() / "topology/physical_package_id") >> pkg;
    std::ifstream(e.path() / "topology/core_id") >> core;
    if (pkg < 0 || core < 0) continue;
    auto [it, fresh] = first.emplace(std::make_pair(pkg, core), cpu);
    if (!fresh) it->second = std::min(it->second, cpu);
  }
  std::vector<int> out;
  out.reserve(first.size());
  for (const auto& kv : first) out.push_back(kv.second);
  std::sort(out.begin(), out.end());
  return out;
}

namespace {

using Clock = std::chrono::steady_clock;

// Spins until done() or `us` microseconds pass. Returns done().
template <typename Done>
bool spin_until(int us, const Done& done) {
  if (us <= 0) return done();
  const auto until = Clock::now() + std::chrono::microseconds(us);
  for (int i = 0;; ++i) {
    if (done()) return true;
    _mm_pause();
    if ((i & 63) == 63 && Clock::now() >= until) return done();
  }
}

}  // namespace

ThreadPool::ThreadPool(int n_threads) : ThreadPool(n_threads, Options{}) {}

ThreadPool::ThreadPool(int n_threads, Options options)
    : n_threads_(n_threads > 0 ? n_threads : physical_cores()), opt_(std::move(options)) {
  workers_.reserve(static_cast<std::size_t>(n_threads_ - 1));
  for (int i = 1; i < n_threads_; ++i) {
    workers_.emplace_back([this, i] { worker(i); });
    if (!opt_.cpus.empty()) {
      cpu_set_t set;
      CPU_ZERO(&set);
      CPU_SET(opt_.cpus[static_cast<std::size_t>(i) % opt_.cpus.size()], &set);
      // Best effort: a refused affinity leaves the worker unpinned.
      (void)pthread_setaffinity_np(workers_.back().native_handle(), sizeof set, &set);
    }
  }
}

ThreadPool::~ThreadPool() {
  {
    std::lock_guard lock(mu_);
    stop_.store(true);
    generation_.fetch_add(1);
  }
  start_cv_.notify_all();
  for (auto& t : workers_) t.join();
}

void ThreadPool::run_chunks(int thread_index) {
  for (;;) {
    const std::int64_t begin = next_.fetch_add(grain_, std::memory_order_relaxed);
    if (begin >= n_) return;
    const std::int64_t end = std::min(n_, begin + grain_);
    try {
      (*fn_)(begin, end, thread_index);
    } catch (...) {
      std::lock_guard lock(error_mu_);
      if (!error_) error_ = std::current_exception();
      next_.store(n_, std::memory_order_relaxed);  // stop handing out chunks
      return;
    }
  }
}

void ThreadPool::worker(int index) {
  std::uint64_t seen = 0;
  for (;;) {
    // A new generation publishes fn_, n_, grain_ and next_ (written before
    // the release increment) or stop_.
    auto fresh = [&] { return generation_.load() != seen; };
    if (!spin_until(opt_.spin_us, fresh)) {
      std::unique_lock lock(mu_);
      sleepers_.fetch_add(1);
      start_cv_.wait(lock, fresh);
      sleepers_.fetch_sub(1);
    }
    seen = generation_.load(std::memory_order_acquire);
    if (stop_.load()) return;
    run_chunks(index);
    if (pending_workers_.fetch_sub(1) == 1 && caller_sleeps_.load()) {
      std::lock_guard lock(mu_);  // the caller checks under mu_ before waiting
      done_cv_.notify_one();
    }
  }
}

void ThreadPool::parallel_for(std::int64_t n, std::int64_t grain, const Fn& fn) {
  if (n <= 0) return;
  grain = std::max<std::int64_t>(1, grain);
  if (n_threads_ == 1 || n <= grain) {
    fn(0, n, 0);
    return;
  }
  // Published by the generation increment (workers read them after seeing it).
  fn_ = &fn;
  n_ = n;
  grain_ = grain;
  next_.store(0, std::memory_order_relaxed);
  error_ = nullptr;
  pending_workers_.store(n_threads_ - 1, std::memory_order_relaxed);
  generation_.fetch_add(1);
  if (sleepers_.load() > 0) {
    { std::lock_guard lock(mu_); }  // a sleeper between its check and its wait holds mu_
    start_cv_.notify_all();
  }
  run_chunks(0);
  auto done = [&] { return pending_workers_.load() == 0; };
  if (!spin_until(opt_.spin_us, done)) {
    std::unique_lock lock(mu_);
    caller_sleeps_.store(true);
    done_cv_.wait(lock, done);
    caller_sleeps_.store(false);
  }
  fn_ = nullptr;
  if (error_) std::rethrow_exception(error_);
}

}  // namespace doli::cpu
