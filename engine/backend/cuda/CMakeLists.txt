# CUDA backend: kernels for sm_70 (Titan V) and sm_86 (3080 Ti), device
# memory, streams and events. Spec 5.1, 5.2.

doli_add_module(backend_cuda
  SOURCES
    buffer.cpp
    device.cpp
    hybrid.cu
    kernels.cu
    matmul.cu
    smoke.cu
    vision_cuda.cu
  DEPS
    doli::common
    doli::gguf
    doli::tensor
    CUDA::cudart)
