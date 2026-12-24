# ViT encoder and MLP projector for image input (CPU; the Qwen4 tower also on
# CUDA, backend/cuda/vision_cuda.cu, when the build has it).

set(_vision_deps doli::common doli::gguf doli::tensor doli::backend_cpu)
if(DOLI_ENABLE_CUDA)
  list(APPEND _vision_deps doli::backend_cuda)
endif()

doli_add_module(vision
  SOURCES
    vision.cpp
  DEPS
    ${_vision_deps}
)
