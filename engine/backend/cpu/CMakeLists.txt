# AVX-512 reference backend: full model for validation, CPU models (aux role)
# and T3 spill execution. Spec 5.1.

doli_add_module(backend_cpu
  SOURCES
    cpu_features.cpp
    ops.cpp
    q8_gemm.cpp
    qmatmul.cpp
    quant.cpp
    thread_pool.cpp
  DEPS
    doli::common
    doli::gguf
    doli::tensor
    Threads::Threads)
