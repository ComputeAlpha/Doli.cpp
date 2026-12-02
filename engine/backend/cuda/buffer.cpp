#include "backend/cuda/buffer.h"

#include <stdexcept>
#include <string>

#include "backend/cuda/cuda_check.h"

namespace doli::cuda {

DeviceGuard::DeviceGuard(int device) {
  DOLI_CUDA_CHECK(cudaGetDevice(&previous_));
  if (device != previous_) DOLI_CUDA_CHECK(cudaSetDevice(device));
}

DeviceGuard::~DeviceGuard() { (void)cudaSetDevice(previous_); }

DeviceBuffer::DeviceBuffer(int device, std::size_t bytes) : bytes_(bytes), device_(device) {
  if (bytes == 0) return;
  DeviceGuard g(device);
  DOLI_CUDA_CHECK(cudaMalloc(&ptr_, bytes));
}

DeviceBuffer::~DeviceBuffer() {
  if (ptr_) {
    DeviceGuard g(device_);
    (void)cudaFree(ptr_);
  }
}

PinnedBuffer::PinnedBuffer(std::size_t bytes) : bytes_(bytes) {
  if (bytes == 0) return;
  DOLI_CUDA_CHECK(cudaHostAlloc(&ptr_, bytes, cudaHostAllocMapped | cudaHostAllocPortable));
}

PinnedBuffer::~PinnedBuffer() {
  if (ptr_) (void)cudaFreeHost(ptr_);
}

Stream::Stream(int device) : device_(device) {
  DeviceGuard g(device);
  DOLI_CUDA_CHECK(cudaStreamCreateWithFlags(&s_, cudaStreamNonBlocking));
}

Stream::~Stream() {
  if (s_) {
    DeviceGuard g(device_);
    (void)cudaStreamDestroy(s_);
  }
}

void Stream::synchronize() const { DOLI_CUDA_CHECK(cudaStreamSynchronize(s_)); }

Event::Event(int device) : device_(device) {
  DeviceGuard g(device);
  DOLI_CUDA_CHECK(cudaEventCreate(&e_));
}

Event::~Event() {
  if (e_) {
    DeviceGuard g(device_);
    (void)cudaEventDestroy(e_);
  }
}

void Event::record(cudaStream_t s) const { DOLI_CUDA_CHECK(cudaEventRecord(e_, s)); }

void Event::record_external(cudaStream_t s) const {
  DOLI_CUDA_CHECK(cudaEventRecordWithFlags(e_, s, cudaEventRecordExternal));
}

float Event::elapsed_ms(const Event& start, const Event& end) {
  DOLI_CUDA_CHECK(cudaEventSynchronize(end.e_));
  float ms = 0;
  DOLI_CUDA_CHECK(cudaEventElapsedTime(&ms, start.e_, end.e_));
  return ms;
}

void* Arena::alloc(std::size_t bytes) {
  const std::size_t n = round_up(bytes);
  if (used_ + n > size_) {
    throw std::runtime_error("arena exhausted: need " + std::to_string(used_ + n) + " of " +
                             std::to_string(size_) + " bytes");
  }
  void* p = base_ + used_;
  used_ += n;
  return p;
}

}  // namespace doli::cuda
