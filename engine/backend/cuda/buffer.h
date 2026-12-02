#pragma once

// RAII wrappers for device memory, pinned host memory, streams and events.
// All of them are move-only and remember the device they belong to.

#include <cstddef>
#include <utility>

#include <cuda_runtime.h>

namespace doli::cuda {

// Makes `device` current for the lifetime of the guard.
class DeviceGuard {
 public:
  explicit DeviceGuard(int device);
  ~DeviceGuard();
  DeviceGuard(const DeviceGuard&) = delete;
  DeviceGuard& operator=(const DeviceGuard&) = delete;

 private:
  int previous_ = 0;
};

class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  DeviceBuffer(int device, std::size_t bytes);
  ~DeviceBuffer();
  DeviceBuffer(DeviceBuffer&& o) noexcept { swap(o); }
  DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
    DeviceBuffer tmp(std::move(o));
    swap(tmp);
    return *this;
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  void* data() const noexcept { return ptr_; }
  template <class T>
  T* as() const noexcept {
    return static_cast<T*>(ptr_);
  }
  std::size_t size() const noexcept { return bytes_; }
  int device() const noexcept { return device_; }

 private:
  void swap(DeviceBuffer& o) noexcept {
    std::swap(ptr_, o.ptr_);
    std::swap(bytes_, o.bytes_);
    std::swap(device_, o.device_);
  }
  void* ptr_ = nullptr;
  std::size_t bytes_ = 0;
  int device_ = -1;
};

// Page-locked host memory, mapped into every device's address space
// (cudaHostAllocMapped | cudaHostAllocPortable). With unified addressing the
// host pointer is also valid in kernels on any device.
class PinnedBuffer {
 public:
  PinnedBuffer() = default;
  explicit PinnedBuffer(std::size_t bytes);
  ~PinnedBuffer();
  PinnedBuffer(PinnedBuffer&& o) noexcept { swap(o); }
  PinnedBuffer& operator=(PinnedBuffer&& o) noexcept {
    PinnedBuffer tmp(std::move(o));
    swap(tmp);
    return *this;
  }
  PinnedBuffer(const PinnedBuffer&) = delete;
  PinnedBuffer& operator=(const PinnedBuffer&) = delete;

  void* data() const noexcept { return ptr_; }
  template <class T>
  T* as() const noexcept {
    return static_cast<T*>(ptr_);
  }
  std::size_t size() const noexcept { return bytes_; }

 private:
  void swap(PinnedBuffer& o) noexcept {
    std::swap(ptr_, o.ptr_);
    std::swap(bytes_, o.bytes_);
  }
  void* ptr_ = nullptr;
  std::size_t bytes_ = 0;
};

class Stream {
 public:
  Stream() = default;
  explicit Stream(int device);
  ~Stream();
  Stream(Stream&& o) noexcept { swap(o); }
  Stream& operator=(Stream&& o) noexcept {
    Stream tmp(std::move(o));
    swap(tmp);
    return *this;
  }
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;

  cudaStream_t get() const noexcept { return s_; }
  int device() const noexcept { return device_; }
  void synchronize() const;

 private:
  void swap(Stream& o) noexcept {
    std::swap(s_, o.s_);
    std::swap(device_, o.device_);
  }
  cudaStream_t s_ = nullptr;
  int device_ = -1;
};

class Event {
 public:
  Event() = default;
  explicit Event(int device);
  ~Event();
  Event(Event&& o) noexcept { swap(o); }
  Event& operator=(Event&& o) noexcept {
    Event tmp(std::move(o));
    swap(tmp);
    return *this;
  }
  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;

  cudaEvent_t get() const noexcept { return e_; }
  void record(cudaStream_t s) const;
  // Inside stream capture: becomes an event-record node of the graph.
  void record_external(cudaStream_t s) const;
  // Milliseconds between two recorded events (synchronizes on `end`).
  static float elapsed_ms(const Event& start, const Event& end);

 private:
  void swap(Event& o) noexcept {
    std::swap(e_, o.e_);
    std::swap(device_, o.device_);
  }
  cudaEvent_t e_ = nullptr;
  int device_ = -1;
};

// Bump allocator over one DeviceBuffer or host region; 256-byte aligned.
class Arena {
 public:
  Arena() = default;
  Arena(void* base, std::size_t bytes) : base_(static_cast<std::byte*>(base)), size_(bytes) {}
  void* alloc(std::size_t bytes);
  template <class T>
  T* alloc_n(std::size_t n) {
    return static_cast<T*>(alloc(n * sizeof(T)));
  }
  std::size_t used() const noexcept { return used_; }
  std::size_t size() const noexcept { return size_; }
  void reset() noexcept { used_ = 0; }
  static std::size_t round_up(std::size_t n) noexcept { return (n + 255) & ~std::size_t{255}; }

 private:
  std::byte* base_ = nullptr;
  std::size_t size_ = 0;
  std::size_t used_ = 0;
};

}  // namespace doli::cuda
