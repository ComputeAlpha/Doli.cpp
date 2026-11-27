# Engine command-line tools. Planned (spec 14): bench, validate, inventory, replay.

set(_doli_info_deps doli::common doli::backend_cpu)
if(DOLI_ENABLE_CUDA)
  list(APPEND _doli_info_deps doli::backend_cuda)
endif()

doli_add_tool(doli-info
  SOURCES doli_info.cpp
  DEPS ${_doli_info_deps})

doli_add_tool(doli-inventory
  SOURCES doli_inventory.cpp
  DEPS doli::common doli::gguf)
