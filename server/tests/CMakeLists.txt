# Server tests. Labels: see "Test tiers" in docs/doli_plan.md.
#   unit       fake engines, no database
#   db         a throw-away PostgreSQL database (deploy/postgres.md)
#   cpu-model  the real aux engine (Qwen3 GGUFs)
#   gpu        the real LLM engine on both cards

add_executable(doli-fake-engine fake_engine.cpp)
target_link_libraries(doli-fake-engine PRIVATE doli_options doli::ipc doli::telemetry)
set_target_properties(doli-fake-engine PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/tests")

# HTTP tests (NEEDS_HTTP) need doli-server, so Drogon; the rest link the
# Drogon-free base library.
function(doli_server_test name)
  cmake_parse_arguments(T "NEEDS_HTTP" "" "SOURCES;LABELS;DEFINES;PROPERTIES" ${ARGN})
  if(T_NEEDS_HTTP AND NOT DOLI_HAVE_DROGON)
    return()
  endif()
  set(lib doli::server_base)
  if(DOLI_HAVE_DROGON)
    set(lib doli::server_core)
  endif()
  doli_add_test(${name} SOURCES ${T_SOURCES} DEPS ${lib} LABELS ${T_LABELS}
                PROPERTIES ${T_PROPERTIES})
  target_compile_definitions(${name} PRIVATE
    DOLI_FAKE_ENGINE="$<TARGET_FILE:doli-fake-engine>"
    DOLI_SERVER_BIN="$<IF:$<TARGET_EXISTS:doli-server>,$<TARGET_FILE:doli-server>,>"
    DOLI_ENGINE_BIN="$<TARGET_FILE:doli-engine>"
    ${T_DEFINES})
  add_dependencies(${name} doli-fake-engine doli-engine)
  if(TARGET doli-server)
    add_dependencies(${name} doli-server)
  endif()
endfunction()

doli_server_test(test_server_config  SOURCES test_server_config.cpp  LABELS unit)
doli_server_test(test_engine_client  SOURCES test_engine_client.cpp  LABELS unit)
doli_server_test(test_db_schema      SOURCES test_db_schema.cpp      LABELS db)
doli_server_test(test_server_http    SOURCES test_server_http.cpp    LABELS db NEEDS_HTTP)
doli_server_test(test_contract_aux   SOURCES test_engine_contract.cpp LABELS cpu-model
                 DEFINES DOLI_CONTRACT_ROLE_AUX=1)
# Each case loads the LLM on both cards: never two at once.
doli_server_test(test_contract_llm   SOURCES test_engine_contract.cpp LABELS gpu
                 DEFINES DOLI_CONTRACT_ROLE_LLM=1
                 PROPERTIES RESOURCE_LOCK doli_gpus)
doli_server_test(test_serving_units  SOURCES test_serving_units.cpp  LABELS unit)
doli_server_test(test_chat_turn      SOURCES test_chat_turn.cpp      LABELS db)
doli_server_test(test_agent_loop     SOURCES test_agent_loop.cpp     LABELS db)
doli_server_test(test_agent_units    SOURCES test_agent_units.cpp    LABELS unit)
doli_server_test(test_rag_units      SOURCES test_rag_units.cpp      LABELS unit)
doli_server_test(test_eval           SOURCES test_eval.cpp           LABELS db)
doli_server_test(test_eval_units     SOURCES test_eval_units.cpp     LABELS unit)
doli_server_test(test_rag            SOURCES test_rag.cpp            LABELS db)
doli_server_test(test_server_api     SOURCES test_server_api.cpp     LABELS db NEEDS_HTTP)
# Each case loads the LLM on both cards: never two at once.
doli_server_test(test_rag_aux SOURCES test_rag_engine.cpp LABELS cpu-model
                 DEFINES DOLI_RAG_CASES_AUX=1)
doli_server_test(test_rag_engine SOURCES test_rag_engine.cpp LABELS gpu
                 DEFINES DOLI_RAG_CASES_GPU=1
                 PROPERTIES RESOURCE_LOCK doli_gpus)
doli_server_test(test_eval_engine SOURCES test_eval_engine.cpp LABELS gpu
                 PROPERTIES RESOURCE_LOCK doli_gpus TIMEOUT 10800)
doli_server_test(test_chat_turn_engine SOURCES test_chat_turn_engine.cpp LABELS gpu
                 PROPERTIES RESOURCE_LOCK doli_gpus)
