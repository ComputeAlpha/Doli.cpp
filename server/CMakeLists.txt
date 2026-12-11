# doli-server (spec 7). Server headers are included relative to server/,
# e.g. #include "db/migrate.h"; engine headers (common/, ipc/) relative to
# engine/ through the engine modules.

# Migrations are compiled in (db/migrate.h).
file(GLOB DOLI_MIGRATION_FILES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/migrations/*.sql")
list(SORT DOLI_MIGRATION_FILES)
set(DOLI_MIGRATIONS_CPP "${CMAKE_CURRENT_BINARY_DIR}/migrations_data.cpp")
add_custom_command(
  OUTPUT "${DOLI_MIGRATIONS_CPP}"
  COMMAND ${CMAKE_COMMAND} "-DOUT=${DOLI_MIGRATIONS_CPP}" "-DFILES=${DOLI_MIGRATION_FILES}"
          -P "${PROJECT_SOURCE_DIR}/cmake/DoliEmbedSql.cmake"
  DEPENDS ${DOLI_MIGRATION_FILES} "${PROJECT_SOURCE_DIR}/cmake/DoliEmbedSql.cmake"
  COMMENT "Embedding server migrations"
  VERBATIM)

# The evaluation set (eval/doli) is compiled in too (eval/eval_set.h).
file(GLOB_RECURSE DOLI_EVAL_FILES CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/eval/doli/*.json"
     "${PROJECT_SOURCE_DIR}/eval/doli/*.md" "${PROJECT_SOURCE_DIR}/eval/doli/*.mdx")
list(SORT DOLI_EVAL_FILES)
set(DOLI_EVAL_CPP "${CMAKE_CURRENT_BINARY_DIR}/eval_data.cpp")
add_custom_command(
  OUTPUT "${DOLI_EVAL_CPP}"
  COMMAND ${CMAKE_COMMAND} "-DOUT=${DOLI_EVAL_CPP}" "-DFILES=${DOLI_EVAL_FILES}"
          "-DBASE=${PROJECT_SOURCE_DIR}/eval/doli" -DNS=doli::server::eval -DNAME=kEvalFiles
          -P "${PROJECT_SOURCE_DIR}/cmake/DoliEmbedFiles.cmake"
  DEPENDS ${DOLI_EVAL_FILES} "${PROJECT_SOURCE_DIR}/cmake/DoliEmbedFiles.cmake"
  COMMENT "Embedding the evaluation set"
  VERBATIM)

# The minimal chat page (api/web.h).
file(GLOB DOLI_WEB_FILES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/web/*.html")
set(DOLI_WEB_CPP "${CMAKE_CURRENT_BINARY_DIR}/web_data.cpp")
add_custom_command(
  OUTPUT "${DOLI_WEB_CPP}"
  COMMAND ${CMAKE_COMMAND} "-DOUT=${DOLI_WEB_CPP}" "-DFILES=${DOLI_WEB_FILES}"
          "-DBASE=${CMAKE_CURRENT_SOURCE_DIR}/web" -DNS=doli::server::web -DNAME=kWebFiles
          -P "${PROJECT_SOURCE_DIR}/cmake/DoliEmbedFiles.cmake"
  DEPENDS ${DOLI_WEB_FILES} "${PROJECT_SOURCE_DIR}/cmake/DoliEmbedFiles.cmake"
  COMMENT "Embedding the chat page"
  VERBATIM)

find_package(CURL REQUIRED)
find_package(JPEG REQUIRED)
find_package(PNG REQUIRED)
# cmark-gfm core (apt: libcmark-gfm-dev). Found directly: Ubuntu's
# libcmark-gfm.pc also asks for the extensions library, a separate package
# that Doli does not need (rag/markdown.h finds tables itself).
find_path(CMARK_GFM_INCLUDE_DIR cmark-gfm.h REQUIRED)
find_library(CMARK_GFM_LIBRARY cmark-gfm REQUIRED)

# Everything that does not touch Drogon: engines, data, generation,
# telemetry. Unit tests link this alone.
add_library(doli_server_base STATIC
  config/config.cpp
  db/pg.cpp
  db/migrate.cpp
  "${DOLI_MIGRATIONS_CPP}"
  supervisor/engine_client.cpp
  supervisor/restart_policy.cpp
  supervisor/supervisor.cpp
  chat/output_parser.cpp
  chat/images.cpp
  store/settings.cpp
  gen/queue.cpp
  gen/caches.cpp
  gen/serving.cpp
  gen/chat_turn.cpp
  gen/control_jobs.cpp
  telemetry/analytics.cpp
  telemetry/aggregator.cpp
  telemetry/devices.cpp
  telemetry/live.cpp
  agent/schema.cpp
  agent/tools.cpp
  agent/web.cpp
  agent/tables.cpp
  agent/policy.cpp
  rag/markdown.cpp
  rag/chunker.cpp
  rag/aux.cpp
  rag/retrieval.cpp
  rag/ingest.cpp
  rag/doc_tools.cpp
  eval/scoring.cpp
  eval/eval_set.cpp
  eval/runner.cpp
  "${DOLI_EVAL_CPP}")
add_library(doli::server_base ALIAS doli_server_base)
target_include_directories(doli_server_base PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_include_directories(doli_server_base SYSTEM PRIVATE "${CMARK_GFM_INCLUDE_DIR}")
target_link_libraries(doli_server_base
  PUBLIC  doli::common doli::ipc doli::telemetry PostgreSQL::PostgreSQL
  PRIVATE doli_options JPEG::JPEG PNG::PNG CURL::libcurl ${CMARK_GFM_LIBRARY} ${CMAKE_DL_LIBS})

if(NOT DOLI_HAVE_DROGON)
  if(DOLI_BUILD_TESTS)
    add_subdirectory(tests)
  endif()
  return()
endif()

# The HTTP API (Drogon).
add_library(doli_server_core STATIC
  api/http.cpp
  api/health.cpp
  api/chats.cpp
  api/system.cpp
  api/runs.cpp
  api/projects.cpp
  api/evals.cpp
  api/web.cpp
  "${DOLI_WEB_CPP}"
  api/documents.cpp)
add_library(doli::server_core ALIAS doli_server_core)
target_link_libraries(doli_server_core
  PUBLIC  doli::server_base doli::drogon
  PRIVATE doli_options)

doli_add_tool(doli-server
  SOURCES doli_server.cpp
  DEPS doli::server_core)

if(DOLI_BUILD_TESTS)
  add_subdirectory(tests)
endif()
