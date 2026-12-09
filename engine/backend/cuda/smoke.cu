#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "backend/cuda/cuda_check.h"
#include "backend/cuda/smoke.h"

namespace doli::cuda {
namespace {

constexpr int kElements = 256;

__global__ void smoke_kernel(int* arch_out, __half* values) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i == 0) {
#ifdef __CUDA_ARCH__
    *arch_out = __CUDA_ARCH__;
#endif
  }
  if (i < kElements) {
    // values[i] = i * 0.5 + 1.0, exact in FP16 for this range.
    values[i] = __hfma(__int2half_rn(i), __float2half(0.5f), __float2half(1.0f));
  }
}

}  // namespace

SmokeResult run_smoke_kernel(int device) {
  int previous = 0;
  DOLI_CUDA_CHECK(cudaGetDevice(&previous));
  DOLI_CUDA_CHECK(cudaSetDevice(device));

  int* d_arch = nullptr;
  __half* d_values = nullptr;
  DOLI_CUDA_CHECK(cudaMalloc(&d_arch, sizeof(int)));
  DOLI_CUDA_CHECK(cudaMalloc(&d_values, kElements * sizeof(__half)));
  DOLI_CUDA_CHECK(cudaMemset(d_arch, 0, sizeof(int)));

  smoke_kernel<<<(kElements + 127) / 128, 128>>>(d_arch, d_values);
  DOLI_CUDA_CHECK(cudaGetLastError());
  DOLI_CUDA_CHECK(cudaDeviceSynchronize());

  SmokeResult result;
  __half h_values[kElements];
  DOLI_CUDA_CHECK(cudaMemcpy(&result.compiled_arch, d_arch, sizeof(int), cudaMemcpyDeviceToHost));
  DOLI_CUDA_CHECK(cudaMemcpy(h_values, d_values, sizeof(h_values), cudaMemcpyDeviceToHost));
  DOLI_CUDA_CHECK(cudaFree(d_arch));
  DOLI_CUDA_CHECK(cudaFree(d_values));
  DOLI_CUDA_CHECK(cudaSetDevice(previous));

  result.fp16_ok = true;
  for (int i = 0; i < kElements; ++i) {
    if (__half2float(h_values[i]) != static_cast<float>(i) * 0.5f + 1.0f) {
      result.fp16_ok = false;
      break;
    }
  }
  return result;
}

}  // namespace doli::cuda
