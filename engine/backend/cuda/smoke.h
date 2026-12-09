#pragma once

namespace doli::cuda {

struct SmokeResult {
  int compiled_arch = 0;  // __CUDA_ARCH__ of the code object that ran, e.g. 700 or 860
  bool fp16_ok = false;   // half-precision FMA produced the expected values
};

// Launches a tiny kernel on `device` and reports which SASS variant ran.
// Verifies the dual-architecture build and the driver/toolkit pairing.
SmokeResult run_smoke_kernel(int device);

}  // namespace doli::cuda
