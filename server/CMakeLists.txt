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

find_package(CURL REQUIRED)
find_package(JPEG REQUIRED)
find_package(PNG REQUIRED)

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
  agent/policy.cpp)
add_library(doli::server_base ALIAS doli_server_base)
target_include_directories(doli_server_base PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(doli_server_base
  PUBLIC  doli::common doli::ipc doli::telemetry PostgreSQL::PostgreSQL
  PRIVATE doli_options JPEG::JPEG PNG::PNG CURL::libcurl ${CMAKE_DL_LIBS})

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
  api/projects.cpp)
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
