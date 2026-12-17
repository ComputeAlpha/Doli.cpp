# qwen4exp graph (Qwen4-35B-A3B): weight bindings and the CPU reference
# forward pass (spec qwen4 14, Q1): Gated DeltaNet and QSA layers,
# hyper-connections, n-gram embeddings, MoE.

doli_add_module(graph_qwen4
  SOURCES cpu_session.cpp model.cpp
  DEPS doli::common doli::gguf doli::tensor doli::backend_cpu)
