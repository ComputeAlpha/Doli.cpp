# BPE tokenizer and chat template from GGUF metadata; image placeholder handling.
# Planned module (docs/doli_plan.md); interface-only until it has sources.

doli_add_module(tokenizer
  DEPS
    doli::common
    doli::gguf
)
