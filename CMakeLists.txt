cmake_minimum_required(VERSION 3.28)

project(doli
  VERSION 0.1.0
  DESCRIPTION "Doli: local LLM suite"
  LANGUAGES CXX)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(DOLI_ENABLE_CUDA   "Build the CUDA backend (sm_70 + sm_86)"          ON)
option(DOLI_BUILD_TESTS   "Build engine tests"                              ON)
option(DOLI_WERROR        "Treat compiler warnings as errors"               ON)
option(DOLI_USE_CCACHE    "Use ccache when available"                       ON)
option(DOLI_BUILD_SERVER  "Build doli-server (needs Drogon, libpq; spec 7)"  ON)
set(DOLI_CPU_ARCH "znver4" CACHE STRING
    "-march value for host code (Ryzen 9600X: znver4 is the newest GCC 13 knows; Zen 5 is a superset)")
set(DOLI_CUDA_VERSION_REQUIRED "12.8" CACHE STRING
    "CUDA toolkit major.minor this tree is pinned to (see deploy/toolchain.md)")
option(DOLI_ALLOW_OTHER_CUDA "Allow a CUDA toolkit other than DOLI_CUDA_VERSION_REQUIRED" OFF)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(DOLI_USE_CCACHE)
  find_program(CCACHE_PROGRAM ccache)
  if(CCACHE_PROGRAM)
    set(CMAKE_CXX_COMPILER_LAUNCHER  "${CCACHE_PROGRAM}")
    set(CMAKE_CUDA_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
  endif()
endif()

include(GNUInstallDirs)
# Installed binaries keep the paths of libraries outside the system ones
# (libcudart from the pinned toolkit), so they run without LD_LIBRARY_PATH.
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH ON)

include(DoliToolchain)   # compiler checks, CUDA enablement and version pin
include(DoliModule)      # doli_add_module / doli_add_tool / doli_add_test

# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------
find_package(Threads REQUIRED)
find_package(spdlog REQUIRED)

if(DOLI_BUILD_TESTS)
  enable_testing()
  find_package(GTest REQUIRED)
  include(GoogleTest)
endif()

# ---------------------------------------------------------------------------
# Subprojects
# ---------------------------------------------------------------------------
add_subdirectory(engine)
if(DOLI_BUILD_SERVER)
  include(DoliDrogon)
  add_subdirectory(server)
endif()

# ---------------------------------------------------------------------------
# Install (deploy/install.md): binaries in bin/ (doli_add_tool), and
#   share/doli/web      the web app's build (web/dist; npm run build first)
#   share/doli/deploy   systemd unit and example configuration
#   share/doc/doli      specification and contracts
# ---------------------------------------------------------------------------
if(DOLI_BUILD_SERVER)
  install(DIRECTORY "${PROJECT_SOURCE_DIR}/web/dist/" DESTINATION "${CMAKE_INSTALL_DATADIR}/doli/web"
          OPTIONAL PATTERN "*.map" EXCLUDE)
  install(CODE "
    if(NOT EXISTS \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_DATADIR}/doli/web/index.html\")
      message(WARNING \"web/dist has no build: doli-server will serve no app. Run npm ci && npm run build in web/, then install again.\")
    endif()")
endif()
install(FILES deploy/doli-server.example.json deploy/systemd/doli-server@.service
        DESTINATION "${CMAKE_INSTALL_DATADIR}/doli/deploy")
install(FILES docs/doli_spec.md DESTINATION "${CMAKE_INSTALL_DOCDIR}")
install(DIRECTORY docs/contracts/ DESTINATION "${CMAKE_INSTALL_DOCDIR}/contracts")

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
message(STATUS "")
message(STATUS "Doli ${PROJECT_VERSION}")
message(STATUS "  Build type    : ${CMAKE_BUILD_TYPE}")
message(STATUS "  C++ compiler  : ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
message(STATUS "  Host -march   : ${DOLI_CPU_ARCH}")
if(DOLI_ENABLE_CUDA)
  message(STATUS "  CUDA          : ${CMAKE_CUDA_COMPILER_VERSION} (${CMAKE_CUDA_COMPILER})")
  message(STATUS "  CUDA archs    : ${CMAKE_CUDA_ARCHITECTURES}")
else()
  message(STATUS "  CUDA          : disabled")
endif()
message(STATUS "  Server        : ${DOLI_BUILD_SERVER}")
message(STATUS "  Tests         : ${DOLI_BUILD_TESTS}")
message(STATUS "")
