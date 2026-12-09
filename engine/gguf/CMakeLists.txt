# GGUF mmap loader, tensor directory, metadata and quant type tables. Spec 5.1.

doli_add_module(gguf
  SOURCES
    ggml_types.cpp
    gguf.cpp
    mapped_file.cpp
  DEPS
    doli::common
    doli::tensor)
