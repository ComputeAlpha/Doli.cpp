# Temperature, top-k, top-p, min-p and repetition penalties; the tool-call
# grammar constraint (grammar.h).

doli_add_module(sampler
  SOURCES
    grammar.cpp
    sampler.cpp
  DEPS
    doli::common
)
