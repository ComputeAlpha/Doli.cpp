# Speculative decoding with the DSpark block drafter (spec 5.7): model
# binding, CPU reference, CUDA drafter and the draft/verify loop.

set(_mtp_sources draft_model.cpp cpu_drafter.cpp)
set(_mtp_deps doli::graph_inkling2_loop doli::sampler)
if(DOLI_ENABLE_CUDA)
  list(APPEND _mtp_sources cuda_drafter.cpp speculative.cpp)
endif()

doli_add_module(mtp
  SOURCES ${_mtp_sources}
  DEPS ${_mtp_deps}
)
