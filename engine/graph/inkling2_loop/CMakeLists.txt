# inkling2_loop graph: weight bindings and the CPU reference forward pass
# (3-pass loop over layers 6-17, depth mixing, MoE, relative-bias attention).

doli_add_module(graph_inkling2_loop
  SOURCES
    cpu_session.cpp
    model.cpp
  DEPS
    doli::common
    doli::gguf
    doli::tensor
    doli::backend_cpu
    doli::kv
)
