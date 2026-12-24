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
doli_server_test(test_contract_aux   SOURCES test_engine_contract.cpp LABELS cpu-model cpu
                 DEFINES DOLI_CONTRACT_ROLE_AUX=1)
# Each case loads the LLM on both cards: never two at once.
doli_server_test(test_contract_llm   SOURCES test_engine_contract.cpp LABELS gpu gpu1 gpu2
                 DEFINES DOLI_CONTRACT_ROLE_LLM=1
                 PROPERTIES RESOURCE_LOCK doli_gpus)
# The same LLM cases on Qwen4 35B-A3B, plus its own (Q6).
doli_server_test(test_contract_qwen4 SOURCES test_engine_contract.cpp LABELS gpu gpu1 gpu2
                 DEFINES DOLI_CONTRACT_ROLE_LLM=1 DOLI_CONTRACT_MODEL_QWEN4=1
                 PROPERTIES RESOURCE_LOCK doli_gpus)
doli_server_test(test_serving_units  SOURCES test_serving_units.cpp  LABELS unit)
doli_server_test(test_openai_units   SOURCES test_openai_units.cpp   LABELS unit)
doli_server_test(test_chat_turn      SOURCES test_chat_turn.cpp      LABELS db)
doli_server_test(test_agent_loop     SOURCES test_agent_loop.cpp     LABELS db)
doli_server_test(test_agent_units    SOURCES test_agent_units.cpp    LABELS unit)
doli_server_test(test_rag_units      SOURCES test_rag_units.cpp      LABELS unit)
doli_server_test(test_eval           SOURCES test_eval.cpp           LABELS db)
doli_server_test(test_eval_units     SOURCES test_eval_units.cpp     LABELS unit)
doli_server_test(test_rag            SOURCES test_rag.cpp            LABELS db)
doli_server_test(test_server_api     SOURCES test_server_api.cpp     LABELS db NEEDS_HTTP)
doli_server_test(test_openai_api     SOURCES test_openai_api.cpp     LABELS db NEEDS_HTTP)
doli_server_test(test_api_contract   SOURCES test_api_contract.cpp   LABELS db NEEDS_HTTP
                 DEFINES DOLI_CONTRACT_OUT="${PROJECT_BINARY_DIR}/contract")
doli_server_test(test_failures       SOURCES test_failures.cpp       LABELS db NEEDS_HTTP)
doli_server_test(test_retention      SOURCES test_retention.cpp      LABELS db)
# Records the API fixtures from the real engines (M2.5) into build/<preset>/contract/fixtures;
# DOLI_FIXTURES_DIR=docs/contracts/fixtures refreshes the committed set.
doli_server_test(test_fixtures_engine SOURCES test_fixtures_engine.cpp LABELS gpu gpu1 gpu2 NEEDS_HTTP
                 DEFINES DOLI_CONTRACT_OUT="${PROJECT_BINARY_DIR}/contract"
                 PROPERTIES RESOURCE_LOCK doli_gpus TIMEOUT 3600)
# The same for Qwen4 (fixtures/qwen4/, the mock's Qwen4 mode).
doli_server_test(test_fixtures_qwen4 SOURCES test_fixtures_engine.cpp LABELS gpu gpu1 gpu2 NEEDS_HTTP
                 DEFINES DOLI_CONTRACT_OUT="${PROJECT_BINARY_DIR}/contract" DOLI_FIXTURES_QWEN4=1
                 PROPERTIES RESOURCE_LOCK doli_gpus TIMEOUT 3600)
# The latency report of the Phase 2 gate (M2.5).
doli_server_test(test_latency_engine SOURCES test_latency_engine.cpp LABELS gpu gpu1 gpu2 NEEDS_HTTP
                 DEFINES DOLI_CONTRACT_OUT="${PROJECT_BINARY_DIR}/contract"
                 PROPERTIES RESOURCE_LOCK doli_gpus TIMEOUT 7200)
# The web app regenerates its types from the contract, type-checks and runs
# its Vitest suite, which checks the mock API against openapi.yaml (needs
# `npm ci` in web/ once; skipped without it). Replaced the M2.5 ts-client stub.
if(DOLI_BUILD_TESTS)
  add_test(NAME contract_web_client
           COMMAND sh -c "test -d node_modules || exit 77; npm run --silent check"
           WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}/web")
  set_tests_properties(contract_web_client PROPERTIES LABELS unit SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
# Each case loads the LLM on both cards: never two at once.
doli_server_test(test_rag_aux SOURCES test_rag_engine.cpp LABELS cpu-model cpu
                 DEFINES DOLI_RAG_CASES_AUX=1)
doli_server_test(test_rag_engine SOURCES test_rag_engine.cpp LABELS gpu gpu1 gpu2
                 DEFINES DOLI_RAG_CASES_GPU=1
                 PROPERTIES RESOURCE_LOCK doli_gpus)
doli_server_test(test_eval_engine SOURCES test_eval_engine.cpp LABELS gpu gpu1 gpu2
                 PROPERTIES RESOURCE_LOCK doli_gpus TIMEOUT 10800)
doli_server_test(test_chat_turn_engine SOURCES test_chat_turn_engine.cpp LABELS gpu gpu1 gpu2
                 PROPERTIES RESOURCE_LOCK doli_gpus)
doli_server_test(test_chat_turn_qwen4 SOURCES test_chat_turn_engine.cpp LABELS gpu gpu1 gpu2
                 DEFINES DOLI_CHAT_TURN_QWEN4=1 PROPERTIES RESOURCE_LOCK doli_gpus TIMEOUT 3600)
