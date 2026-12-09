# Server tests. Labels: see "Test tiers" in docs/doli_plan.md.
#   unit       fake engines, no database
#   db         a throw-away PostgreSQL database (deploy/postgres.md)
#   cpu-model  the real aux engine (Qwen3 GGUFs)
#   gpu        the real LLM engine on both cards

add_executable(doli-fake-engine fake_engine.cpp)
target_link_libraries(doli-fake-engine PRIVATE doli_options doli::ipc)
set_target_properties(doli-fake-engine PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/tests")

function(doli_server_test name)
  cmake_parse_arguments(T "" "" "SOURCES;LABELS;DEFINES;PROPERTIES" ${ARGN})
  doli_add_test(${name} SOURCES ${T_SOURCES} DEPS doli::server_core LABELS ${T_LABELS}
                PROPERTIES ${T_PROPERTIES})
  target_compile_definitions(${name} PRIVATE
    DOLI_FAKE_ENGINE="$<TARGET_FILE:doli-fake-engine>"
    DOLI_SERVER_BIN="$<TARGET_FILE:doli-server>"
    DOLI_ENGINE_BIN="$<TARGET_FILE:doli-engine>"
    ${T_DEFINES})
  add_dependencies(${name} doli-fake-engine doli-server doli-engine)
endfunction()

doli_server_test(test_server_config  SOURCES test_server_config.cpp  LABELS unit)
doli_server_test(test_engine_client  SOURCES test_engine_client.cpp  LABELS unit)
doli_server_test(test_db_schema      SOURCES test_db_schema.cpp      LABELS db)
doli_server_test(test_server_http    SOURCES test_server_http.cpp    LABELS db)
doli_server_test(test_contract_aux   SOURCES test_engine_contract.cpp LABELS cpu-model
                 DEFINES DOLI_CONTRACT_ROLE_AUX=1)
# Each case loads the LLM on both cards: never two at once.
doli_server_test(test_contract_llm   SOURCES test_engine_contract.cpp LABELS gpu
                 DEFINES DOLI_CONTRACT_ROLE_LLM=1
                 PROPERTIES RESOURCE_LOCK doli_gpus)
