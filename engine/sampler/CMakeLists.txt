# Temperature, top-p, min-p, repetition controls and grammar/JSON constraints for tool calls.
# Planned module (docs/doli_plan.md); interface-only until it has sources.

doli_add_module(sampler
  DEPS
    doli::common
    doli::tensor
)
