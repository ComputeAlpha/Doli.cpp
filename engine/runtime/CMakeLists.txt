# Generation loop, run records and deterministic replay (plan M1.4).

if(DOLI_ENABLE_CUDA)
  doli_add_module(runtime
    SOURCES generator.cpp
    DEPS doli::mtp doli::telemetry doli::sampler doli::common)
endif()
