# Dense Qwen3 graph for the embedding and reranker models (aux role).

doli_add_module(graph_qwen3
  SOURCES
    qwen3.cpp
  DEPS
    doli::common
    doli::gguf
    doli::tensor
    doli::tokenizer
    doli::backend_cpu
)
