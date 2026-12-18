# Per-model chat formats (spec qwen4 9.2): prompt rendering, output parser,
# tool-call grammar and turn recipe.

doli_add_module(chat
  SOURCES
    format.cpp
    inkling2.cpp
    qwen4.cpp
  DEPS
    doli::common
    doli::tokenizer
    doli::sampler
)
