# Helpers that keep module, tool and test definitions to a few lines each.
#
# Engine headers are included relative to engine/, e.g. #include "gguf/gguf.h".
set(DOLI_ENGINE_INCLUDE_ROOT "${PROJECT_SOURCE_DIR}/engine")

# doli_add_module(<name> [SOURCES ...] [DEPS ...] [PRIVATE_DEPS ...])
#
# Creates target doli_<name> with alias doli::<name>. A module without
# sources is an INTERFACE library, so planned modules can declare their
# place in the dependency graph before they contain code.
function(doli_add_module name)
  cmake_parse_arguments(M "" "" "SOURCES;DEPS;PRIVATE_DEPS" ${ARGN})
  set(target doli_${name})
  if(M_SOURCES)
    add_library(${target} STATIC ${M_SOURCES})
    target_include_directories(${target} PUBLIC "${DOLI_ENGINE_INCLUDE_ROOT}")
    target_link_libraries(${target}
      PUBLIC  ${M_DEPS}
      PRIVATE doli_options ${M_PRIVATE_DEPS})
  else()
    add_library(${target} INTERFACE)
    target_include_directories(${target} INTERFACE "${DOLI_ENGINE_INCLUDE_ROOT}")
    target_link_libraries(${target} INTERFACE ${M_DEPS})
  endif()
  add_library(doli::${name} ALIAS ${target})
endfunction()

# doli_add_tool(<name> SOURCES ... [DEPS ...])
function(doli_add_tool name)
  cmake_parse_arguments(T "" "" "SOURCES;DEPS" ${ARGN})
  add_executable(${name} ${T_SOURCES})
  target_link_libraries(${name} PRIVATE doli_options ${T_DEPS})
  set_target_properties(${name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/bin")
  install(TARGETS ${name} RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
endfunction()

# doli_add_test(<name> SOURCES ... [DEPS ...] LABELS ... [PROPERTIES <prop> <value> ...])
#
# PROPERTIES are extra CTest properties for every discovered case, e.g.
# RESOURCE_LOCK gpu so cases that load the LLM never run side by side.
#
# Labels (see docs/doli_plan.md, "Test tiers"):
#   unit       no hardware or model files needed
#   cpu-model  needs GGUF files on disk
#   gpu        needs one or both GPUs
#   bench      needs both GPUs on an idle machine
function(doli_add_test name)
  if(NOT DOLI_BUILD_TESTS)
    return()
  endif()
  cmake_parse_arguments(T "" "" "SOURCES;DEPS;LABELS;PROPERTIES" ${ARGN})
  if(NOT T_LABELS)
    message(FATAL_ERROR "doli_add_test(${name}): LABELS is required")
  endif()
  add_executable(${name} ${T_SOURCES})
  target_link_libraries(${name} PRIVATE doli_options GTest::gtest_main ${T_DEPS})
  # Lets tests find checked-in fixtures (eval/, docs/) without a working-directory assumption.
  target_compile_definitions(${name} PRIVATE DOLI_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
  set_target_properties(${name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/tests")
  gtest_discover_tests(${name}
    PROPERTIES ${T_PROPERTIES}
    DISCOVERY_MODE PRE_TEST)
  # Labels after discovery: CMake 3.28's GoogleTest module splits a label
  # list passed through PROPERTIES (it writes the values unquoted), so a test
  # with several labels (gpu gpu1 gpu2, qwen4 spec 17.6) would lose all but
  # the first. The module's include sets ${name}_TESTS; this one runs after it.
  set(fix "${CMAKE_CURRENT_BINARY_DIR}/${name}_labels.cmake")
  file(WRITE "${fix}" "foreach(t IN LISTS ${name}_TESTS)\n  set_tests_properties(\"\${t}\" PROPERTIES LABELS \"${T_LABELS}\")\nendforeach()\n")
  set_property(DIRECTORY APPEND PROPERTY TEST_INCLUDE_FILES "${fix}")
endfunction()
