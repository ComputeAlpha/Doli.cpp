# Per-evaluation KV caches, local ring buffers, 8-bit global storage and spill blocks.
# Planned module (docs/doli_plan.md); interface-only until it has sources.

doli_add_module(kv
  DEPS
    doli::common
    doli::tensor
)
