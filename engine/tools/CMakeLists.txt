# Engine command-line tools. Planned (spec 14): bench, validate, inventory, replay.

set(_doli_info_deps doli::common doli::backend_cpu doli::gguf doli::graph_inkling2_loop)
if(DOLI_ENABLE_CUDA)
  list(APPEND _doli_info_deps doli::backend_cuda)
endif()

doli_add_tool(doli-info
  SOURCES doli_info.cpp
  DEPS ${_doli_info_deps})

doli_add_tool(doli-inventory
  SOURCES doli_inventory.cpp
  DEPS doli::common doli::gguf)

set(_doli_validate_deps doli::common doli::gguf doli::tokenizer doli::backend_cpu doli::graph_inkling2_loop
    doli::graph_qwen4)
if(DOLI_ENABLE_CUDA)
  list(APPEND _doli_validate_deps doli::backend_cuda)
endif()
doli_add_tool(doli-validate
  SOURCES doli_validate.cpp
  DEPS ${_doli_validate_deps})
target_compile_definitions(doli-validate PRIVATE DOLI_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

if(DOLI_ENABLE_CUDA)
  doli_add_tool(doli-calibrate
    SOURCES doli_calibrate.cpp qwen4_usage.cpp
    DEPS doli::common doli::gguf doli::backend_cuda doli::graph_inkling2_loop doli::graph_qwen4
         doli::tokenizer)
  target_compile_definitions(doli-calibrate PRIVATE DOLI_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

  doli_add_tool(doli-spec
    SOURCES doli_spec.cpp
    DEPS doli::common doli::gguf doli::mtp)
  target_compile_definitions(doli-spec PRIVATE DOLI_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

  doli_add_tool(doli-run
    SOURCES doli_run.cpp
    DEPS doli::common doli::gguf doli::tokenizer doli::runtime)
  target_compile_definitions(doli-run PRIVATE DOLI_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

  doli_add_tool(doli-replay
    SOURCES doli_replay.cpp
    DEPS doli::common doli::gguf doli::runtime)
endif()

doli_add_tool(doli-bench
  SOURCES doli_bench.cpp
  DEPS doli::common doli::gguf doli::tokenizer doli::graph_inkling2_loop doli::telemetry)
if(DOLI_ENABLE_CUDA)
  target_sources(doli-bench PRIVATE qwen4_bench.cpp)
  target_link_libraries(doli-bench PRIVATE doli::graph_qwen4 doli::mtp)
endif()
target_compile_definitions(doli-bench PRIVATE DOLI_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

doli_add_tool(doli-aux-bench
  SOURCES doli_aux_bench.cpp
  DEPS doli::common doli::graph_qwen3)
target_compile_definitions(doli-aux-bench PRIVATE DOLI_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

# The engine process (both roles). Without CUDA the llm role runs on the CPU.
set(_doli_engine_deps doli::common doli::ipc doli::tokenizer doli::graph_qwen3 doli::runtime
    doli::graph_inkling2_loop doli::graph_qwen4 doli::chat doli::mtp doli::sampler doli::telemetry doli::vision)
doli_add_tool(doli-engine
  SOURCES doli_engine.cpp llm_backend.cpp
  DEPS ${_doli_engine_deps})
target_compile_definitions(doli-engine PRIVATE DOLI_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

doli_add_tool(doli-cli
  SOURCES doli_cli.cpp
  DEPS doli::common doli::ipc)

doli_add_tool(doli-vision
  SOURCES doli_vision.cpp
  DEPS doli::vision)
