#pragma once

#include <stdexcept>
#include <string>

#include <cuda_runtime.h>

namespace doli::cuda {

class CudaError : public std::runtime_error {
 public:
  CudaError(cudaError_t code, const char* expr, const char* file, int line)
      : std::runtime_error(std::string(file) + ":" + std::to_string(line) + ": " + expr +
                           " failed: " + cudaGetErrorName(code) + " (" + cudaGetErrorString(code) +
                           ")"),
        code_(code) {}

  cudaError_t code() const noexcept { return code_; }

 private:
  cudaError_t code_;
};

}  // namespace doli::cuda

#define DOLI_CUDA_CHECK(expr)                                                      \
  do {                                                                             \
    const cudaError_t doli_cuda_status_ = (expr);                                  \
    if (doli_cuda_status_ != cudaSuccess) {                                        \
      throw ::doli::cuda::CudaError(doli_cuda_status_, #expr, __FILE__, __LINE__); \
    }                                                                              \
  } while (0)
