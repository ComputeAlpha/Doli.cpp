# Build metadata, logging and error helpers shared by every module.

find_package(Git QUIET)
set(DOLI_GIT_SHA "unknown")
if(GIT_FOUND)
  execute_process(
    COMMAND ${GIT_EXECUTABLE} describe --always --dirty --abbrev=10
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    OUTPUT_VARIABLE DOLI_GIT_SHA
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
endif()

if(DOLI_ENABLE_CUDA)
  set(DOLI_BUILD_CUDA_VERSION "${CMAKE_CUDA_COMPILER_VERSION}")
  string(REPLACE ";" "," DOLI_BUILD_CUDA_ARCHS "${CMAKE_CUDA_ARCHITECTURES}")
else()
  set(DOLI_BUILD_CUDA_VERSION "")
  set(DOLI_BUILD_CUDA_ARCHS "")
endif()

configure_file(build_info.cpp.in ${CMAKE_CURRENT_BINARY_DIR}/build_info.cpp @ONLY)

doli_add_module(common
  SOURCES
    ${CMAKE_CURRENT_BINARY_DIR}/build_info.cpp
    json.cpp
    json_writer.cpp
    log.cpp
  DEPS
    spdlog::spdlog
    Threads::Threads)
