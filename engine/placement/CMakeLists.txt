# Placement planner: device budgets, static plan, spill tiers T0-T3 (spec 5.5).

doli_add_module(placement
  SOURCES
    placement.cpp
  DEPS
    doli::common
    doli::gguf
)
