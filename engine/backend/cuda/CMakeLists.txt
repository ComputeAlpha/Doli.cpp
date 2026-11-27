# CUDA backend: kernels for sm_70 (Titan V) and sm_86 (3080 Ti), stream and
# event management. Spec 5.1, 5.2.

doli_add_module(backend_cuda
  SOURCES
    device.cpp
    smoke.cu
  DEPS
    doli::common
    doli::tensor
    CUDA::cudart)
