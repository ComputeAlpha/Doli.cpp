# doli-engine: inference engine for Inkling 2 Mini (llm role) and the Qwen3
# embedding/reranker models (aux role). Module map: docs/doli_spec.md 5.1.
#
# Order matters: a module must be defined before modules that depend on it.

add_subdirectory(common)
add_subdirectory(tensor)
add_subdirectory(gguf)
add_subdirectory(tokenizer)
add_subdirectory(backend/cpu)
if(DOLI_ENABLE_CUDA)
  add_subdirectory(backend/cuda)
endif()
add_subdirectory(kv)
add_subdirectory(sampler)
add_subdirectory(chat)
add_subdirectory(telemetry)
add_subdirectory(placement)
add_subdirectory(graph/inkling2_loop)
add_subdirectory(graph/qwen3)
add_subdirectory(graph/qwen4)
add_subdirectory(mtp)
add_subdirectory(vision)
add_subdirectory(runtime)
add_subdirectory(ipc)

add_subdirectory(tools)
add_subdirectory(tests)
