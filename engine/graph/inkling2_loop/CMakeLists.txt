# inkling2_loop graph: layers, 3-pass loop schedule over layers 6-17, MoE routing, attention variants.
# Planned module (docs/doli_plan.md); interface-only until it has sources.

doli_add_module(graph_inkling2_loop
  DEPS
    doli::common
    doli::gguf
    doli::tensor
    doli::backend_cpu
    doli::kv
)
