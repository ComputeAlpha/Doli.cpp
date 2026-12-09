# ViT encoder and MLP projector for image input (CPU).

doli_add_module(vision
  SOURCES
    vision.cpp
  DEPS
    doli::common
    doli::gguf
    doli::tensor
    doli::backend_cpu
)
