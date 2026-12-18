# qwen4exp graph (Qwen4-35B-A3B): weight bindings, the CPU reference forward
# pass (spec qwen4 14, Q1) and the single-device CUDA forward pass (Q2):
# Gated DeltaNet and QSA layers, hyper-connections, n-gram embeddings, MoE;
# the dual-GPU engine with per-expert placement and CPU-run cold experts (Q3);
# the fast CPU session and start-up selection (Runtime, H1).

set(_q4_sources cpu_session.cpp cpu_experts.cpp fast_cpu_session.cpp model.cpp placement.cpp runtime.cpp)
set(_q4_deps doli::common doli::gguf doli::tensor doli::backend_cpu)
if(DOLI_ENABLE_CUDA)
  list(APPEND _q4_sources cuda_session.cpp engine.cpp)
  list(APPEND _q4_deps doli::backend_cuda)
endif()

doli_add_module(graph_qwen4
  SOURCES ${_q4_sources}
  DEPS ${_q4_deps})
