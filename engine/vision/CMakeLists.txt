# ViT encoder and MLP projector for image input.
# Planned module (docs/doli_plan.md); interface-only until it has sources.

doli_add_module(vision
  DEPS
    doli::common
    doli::gguf
    doli::tensor
    doli::backend_cpu
)
