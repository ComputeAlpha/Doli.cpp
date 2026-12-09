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

add_library(doli_server_core STATIC
  config/config.cpp
  db/pg.cpp
  db/migrate.cpp
  "${DOLI_MIGRATIONS_CPP}"
  supervisor/engine_client.cpp
  supervisor/restart_policy.cpp
  supervisor/supervisor.cpp
  api/http.cpp
  api/health.cpp)
add_library(doli::server_core ALIAS doli_server_core)
target_include_directories(doli_server_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(doli_server_core
  PUBLIC  doli::common doli::ipc doli::drogon PostgreSQL::PostgreSQL
  PRIVATE doli_options)

doli_add_tool(doli-server
  SOURCES doli_server.cpp
  DEPS doli::server_core)

if(DOLI_BUILD_TESTS)
  add_subdirectory(tests)
endif()
