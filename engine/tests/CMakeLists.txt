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
    LABELS gpu gpu1)
  doli_add_test(test_cuda_kernels
    SOURCES test_cuda_kernels.cpp
    DEPS doli::backend_cuda doli::backend_cpu
    LABELS gpu gpu1)
  doli_add_test(test_qwen4_cuda
    SOURCES test_qwen4_cuda.cpp
    DEPS doli::graph_qwen4 doli::backend_cuda doli::backend_cpu
    LABELS gpu gpu1 gpu2)
  doli_add_test(test_qwen4_sessions
    SOURCES test_qwen4_sessions.cpp
    DEPS doli::graph_qwen4 doli::mtp doli::runtime
    LABELS gpu gpu1 gpu2)
  doli_add_test(test_inkling_cuda
    SOURCES test_inkling_cuda.cpp
    DEPS doli::graph_inkling2_loop
    LABELS gpu gpu2)
  doli_add_test(test_vision_cuda
    SOURCES test_vision_cuda.cpp
    DEPS doli::graph_inkling2_loop doli::vision doli::tokenizer doli::runtime
    LABELS gpu gpu2)
  doli_add_test(test_qwen4_vision_cuda
    SOURCES test_qwen4_vision_cuda.cpp
    DEPS doli::vision doli::backend_cuda doli::backend_cpu
    LABELS gpu gpu1)
  doli_add_test(test_mtp_cuda
    SOURCES test_mtp_cuda.cpp
    DEPS doli::mtp doli::runtime
    LABELS gpu gpu2)
endif()

doli_add_test(test_gguf
  SOURCES test_gguf.cpp
  DEPS doli::gguf
  LABELS unit)

doli_add_test(test_gguf_model
  SOURCES test_gguf_model.cpp
  DEPS doli::gguf
  LABELS cpu-model cpu)

doli_add_test(test_kv
  SOURCES test_kv.cpp
  DEPS doli::kv
  LABELS unit)

doli_add_test(test_placement
  SOURCES test_placement.cpp
  DEPS doli::placement
  LABELS unit)

doli_add_test(test_json
  SOURCES test_json.cpp
  DEPS doli::common
  LABELS unit)

doli_add_test(test_quant
  SOURCES test_quant.cpp
  DEPS doli::backend_cpu
  LABELS unit)

doli_add_test(test_tokenizer
  SOURCES test_tokenizer.cpp
  DEPS doli::tokenizer
  LABELS unit)

doli_add_test(test_tokenizer_model
  SOURCES test_tokenizer_model.cpp
  DEPS doli::tokenizer doli::backend_cpu
  LABELS cpu-model cpu)

doli_add_test(test_qwen4
  SOURCES test_qwen4.cpp
  DEPS doli::graph_qwen4 doli::tokenizer
  LABELS unit)

doli_add_test(test_qwen4_model
  SOURCES test_qwen4_model.cpp
  DEPS doli::graph_qwen4 doli::tokenizer doli::backend_cpu
  LABELS cpu-model cpu)

doli_add_test(test_sampler
  SOURCES test_sampler.cpp
  DEPS doli::sampler
  LABELS unit)

doli_add_test(test_inkling_cpu
  SOURCES test_inkling_cpu.cpp
  DEPS doli::graph_inkling2_loop
  LABELS cpu-model cpu)

doli_add_test(test_inkling_fast_cpu
  SOURCES test_inkling_fast_cpu.cpp
  DEPS doli::graph_inkling2_loop
  LABELS cpu-model cpu)

doli_add_test(test_mtp
  SOURCES test_mtp.cpp
  DEPS doli::mtp
  LABELS cpu-model cpu)

doli_add_test(test_telemetry
  SOURCES test_telemetry.cpp
  DEPS doli::telemetry
  LABELS unit)

doli_add_test(test_q8_gemm
  SOURCES test_q8_gemm.cpp
  DEPS doli::backend_cpu
  LABELS unit)

doli_add_test(test_qmatmul
  SOURCES test_qmatmul.cpp
  DEPS doli::backend_cpu
  LABELS unit)

doli_add_test(test_runtime_config
  SOURCES test_runtime_config.cpp
  DEPS doli::graph_inkling2_loop
  LABELS unit)

doli_add_test(test_qwen3
  SOURCES test_qwen3.cpp
  DEPS doli::graph_qwen3
  LABELS cpu-model cpu)

doli_add_test(test_ipc
  SOURCES test_ipc.cpp
  DEPS doli::ipc doli::sampler
  LABELS unit)

doli_add_test(test_vision
  SOURCES test_vision.cpp
  DEPS doli::vision
  LABELS cpu-model cpu)

doli_add_test(test_chat
  SOURCES test_chat.cpp
  DEPS doli::chat doli::tokenizer doli::gguf
  LABELS cpu-model cpu)

# Qwen4 image prompts against llama.cpp b13415 (Q6), on the fast CPU session.
doli_add_test(test_qwen4_vision
  SOURCES test_qwen4_vision.cpp
  DEPS doli::graph_qwen4 doli::chat doli::vision doli::tokenizer doli::backend_cpu
  LABELS cpu-model cpu)
