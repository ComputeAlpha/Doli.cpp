# Drogon and libpq for doli-server (spec 7.1).
#
# doli-server needs Drogon >= 1.9 for asynchronous stream responses (SSE);
# Ubuntu 24.04 ships 1.8.7, whose only stream response blocks an IO thread
# for the life of the stream. deploy/build-drogon.sh builds the pinned
# version (static, PostgreSQL only) into a private prefix [decision
# 2026-12-09]. Its own package config is used, from that prefix only, so the
# apt trantor (1.5.12) cannot be picked up by mistake.

set(DOLI_DROGON_ROOT "$ENV{HOME}/.local/opt/doli-deps" CACHE PATH
    "Prefix of the Drogon build from deploy/build-drogon.sh")

find_package(PostgreSQL REQUIRED)

list(PREPEND CMAKE_PREFIX_PATH "${DOLI_DROGON_ROOT}")
# Ubuntu's libdrogon-dev ships an older Trantor (1.5.12) whose package a
# previous configure may have cached; the Drogon build needs its own.
foreach(pkg Trantor Drogon)
  if(EXISTS "${DOLI_DROGON_ROOT}/lib/cmake/${pkg}/${pkg}Config.cmake")
    set(${pkg}_DIR "${DOLI_DROGON_ROOT}/lib/cmake/${pkg}" CACHE PATH "" FORCE)
  endif()
endforeach()
find_package(Trantor CONFIG PATHS "${DOLI_DROGON_ROOT}" NO_DEFAULT_PATH)
find_package(Drogon 1.9 CONFIG PATHS "${DOLI_DROGON_ROOT}" NO_DEFAULT_PATH)
if(NOT Drogon_FOUND OR NOT Trantor_FOUND)
  # Without Drogon only the HTTP layer is skipped: engines, data,
  # generation and telemetry (and their tests) still build.
  message(WARNING
    "Drogon >= 1.9 not found in ${DOLI_DROGON_ROOT}: doli-server and its HTTP tests are skipped.\n"
    "Build it with deploy/build-drogon.sh, or point -DDOLI_DROGON_ROOT=... at your build.")
  set(DOLI_HAVE_DROGON OFF)
  return()
endif()
set(DOLI_HAVE_DROGON ON)

add_library(doli_drogon INTERFACE)
target_link_libraries(doli_drogon INTERFACE Drogon::Drogon)
add_library(doli::drogon ALIAS doli_drogon)

message(STATUS "Drogon: ${Drogon_VERSION} (${Drogon_DIR})")
