# KV cache layout: per-evaluation caches, local ring buffers, FP16 and 8-bit
# storage. Host-side arithmetic; backends allocate from it.

doli_add_module(kv
  SOURCES
    kv.cpp
  DEPS
    doli::common
    doli::tensor
)
