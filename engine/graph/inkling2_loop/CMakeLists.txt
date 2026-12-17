# inkling2_loop graph: weight bindings, the CPU reference forward pass and the
# CUDA forward pass (3-pass loop over layers 6-17, depth mixing, MoE,
# relative-bias attention).

set(_ink_sources cpu_moe.cpp cpu_session.cpp fast_cpu_session.cpp model.cpp runtime.cpp)
set(_ink_deps doli::common doli::gguf doli::tensor doli::backend_cpu doli::kv doli::telemetry)
if(DOLI_ENABLE_CUDA)
  list(APPEND _ink_sources cuda_model.cpp cuda_session.cpp engine.cpp)
  list(APPEND _ink_deps doli::backend_cuda doli::placement)
endif()

doli_add_module(graph_inkling2_loop
  SOURCES ${_ink_sources}
  DEPS ${_ink_deps})
