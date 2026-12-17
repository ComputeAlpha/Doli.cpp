# Generation loop, run records and deterministic replay (plan M1.4), over
# any DecodeSession: built with and without CUDA.

doli_add_module(runtime
  SOURCES generator.cpp
  DEPS doli::mtp doli::telemetry doli::sampler doli::common)
