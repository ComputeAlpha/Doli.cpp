#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace doli::cpu {

// Fixed-size pool for data-parallel loops. The calling thread takes part, so
// a pool of n threads starts n - 1 workers. One parallel_for runs at a time.
class ThreadPool {
 public:
  // n_threads <= 0 picks the number of physical cores.
  explicit ThreadPool(int n_threads = 0);
  ~ThreadPool();

  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  int size() const noexcept { return n_threads_; }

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
  std::vector<std::thread> workers_;

  std::mutex mu_;
  std::condition_variable start_cv_;
  std::condition_variable done_cv_;
  std::uint64_t generation_ = 0;
  int pending_workers_ = 0;
  bool stop_ = false;

  const Fn* fn_ = nullptr;
  std::int64_t n_ = 0;
  std::int64_t grain_ = 1;
  std::atomic<std::int64_t> next_{0};
  std::exception_ptr error_;
  std::mutex error_mu_;
};

}  // namespace doli::cpu
