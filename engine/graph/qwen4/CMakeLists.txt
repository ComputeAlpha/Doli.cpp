# qwen4exp graph (Qwen4-35B-A3B): weight bindings, the CPU reference forward
# pass (spec qwen4 14, Q1) and the single-device CUDA forward pass (Q2):
# Gated DeltaNet and QSA layers, hyper-connections, n-gram embeddings, MoE.

set(_q4_sources cpu_session.cpp model.cpp)
set(_q4_deps doli::common doli::gguf doli::tensor doli::backend_cpu)
if(DOLI_ENABLE_CUDA)
  list(APPEND _q4_sources cuda_session.cpp)
  list(APPEND _q4_deps doli::backend_cuda)
endif()

doli_add_module(graph_qwen4
  SOURCES ${_q4_sources}
  DEPS ${_q4_deps})
