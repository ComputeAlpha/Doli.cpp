# Dense Qwen3 graph for the embedding and reranker models (aux role).
# Planned module (docs/doli_plan.md); interface-only until it has sources.

doli_add_module(graph_qwen3
  DEPS
    doli::common
    doli::gguf
    doli::tensor
    doli::backend_cpu
)
