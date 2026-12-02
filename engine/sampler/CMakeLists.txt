# Temperature, top-k, top-p, min-p and repetition penalties.
# Grammar / JSON constraints for tool calls: not yet (docs/doli_plan.md, M1.1).

doli_add_module(sampler
  SOURCES
    sampler.cpp
  DEPS
    doli::common
)
