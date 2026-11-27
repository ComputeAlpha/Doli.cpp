# Engine tests. Every test carries a label; see doli_add_test in
# cmake/DoliModule.cmake and "Test tiers" in docs/doli_plan.md.

doli_add_test(test_common
  SOURCES test_common.cpp
  DEPS doli::common
  LABELS unit)

doli_add_test(test_cpu_features
  SOURCES test_cpu_features.cpp
  DEPS doli::backend_cpu
  LABELS unit)

if(DOLI_ENABLE_CUDA)
  doli_add_test(test_cuda_devices
    SOURCES test_cuda_devices.cpp
    DEPS doli::backend_cuda
    LABELS gpu)
endif()

doli_add_test(test_gguf
  SOURCES test_gguf.cpp
  DEPS doli::gguf
  LABELS unit)

doli_add_test(test_gguf_model
  SOURCES test_gguf_model.cpp
  DEPS doli::gguf
  LABELS cpu-model)
