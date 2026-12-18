#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace doli::cpu {

// Logical CPUs, one per physical core (the first SMT sibling of each), in
// ascending order, from the topology the kernel reports. Empty when the
// topology cannot be read.
std::vector<int> core_cpus();

// Fixed-size pool for data-parallel loops. The calling thread takes part, so
// a pool of n threads starts n - 1 workers. One parallel_for runs at a time.
//
// Work is handed out in chunks claimed dynamically, so which thread computes
// a chunk varies between runs. Callers that need bit-identical results must
// make each chunk's output independent of the thread that computes it (no
// cross-thread reductions whose order depends on scheduling).
class ThreadPool {
 public:
  struct Options {
    // Pin worker i (1..n-1) to cpus[i % cpus.size()]; the calling thread is
    // never pinned. Empty: no pinning. core_cpus() gives one per core.
    std::vector<int> cpus;
    // Microseconds a worker spins for the next parallel_for, and the caller
    // for the workers to finish, before blocking. Spinning keeps short,
    // frequent loops (a decode step dispatches hundreds) off the futex path.
    int spin_us = 0;
  };

  // n_threads <= 0 picks the number of physical cores.
  explicit ThreadPool(int n_threads = 0);
  ThreadPool(int n_threads, Options options);
  ~ThreadPool();

  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  int size() const noexcept { return n_threads_; }
  // Pins the calling thread to cpus[0], the CPU no worker uses, for a caller
  // that is not the thread that made the pool (a CUDA host callback, whose
  // thread the scheduler would otherwise move onto a worker's core). No-op
  // without pinning.
  void pin_caller() const noexcept;

  // Calls fn(begin, end, thread_index) over [0, n) in chunks of `grain`
  // items, claimed dynamically. Returns when every chunk is done.
  // Exceptions thrown by fn are rethrown here (the first one wins).
  using Fn = std::function<void(std::int64_t, std::int64_t, int)>;
  void parallel_for(std::int64_t n, std::int64_t grain, const Fn& fn);

  static int physical_cores();

 private:
  void worker(int index);
  void run_chunks(int thread_index);

  int n_threads_;
  Options opt_;
  std::vector<std::thread> workers_;

  std::mutex mu_;
  std::condition_variable start_cv_;
  std::condition_variable done_cv_;
  std::atomic<std::uint64_t> generation_{0};
  std::atomic<int> pending_workers_{0};
  std::atomic<bool> stop_{false};
  // Workers blocked (or about to block) on start_cv_, and whether the caller
  // is blocked on done_cv_: notifications, and the mutex, only when someone
  // sleeps. Both sides use sequentially consistent operations, so a waker
  // that reads zero is seen by the sleeper's own re-check.
  std::atomic<int> sleepers_{0};
  std::atomic<bool> caller_sleeps_{false};

  const Fn* fn_ = nullptr;
  std::int64_t n_ = 0;
  std::int64_t grain_ = 1;
  std::atomic<std::int64_t> next_{0};
  std::exception_ptr error_;
  std::mutex error_mu_;
};

}  // namespace doli::cpu
