# GGUF mmap loader, tensor directory, metadata and quant type decode tables.
# Planned module (docs/doli_plan.md); interface-only until it has sources.

doli_add_module(gguf
  DEPS
    doli::common
    doli::tensor
)
