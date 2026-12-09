# Drogon and libpq for doli-server (spec 7.1).
#
# Ubuntu 24.04's libdrogon-dev (1.8.7) ships a DrogonConfig.cmake that calls
# exec_program (an error under CMake 3.28 policies) and insists on the MySQL
# and Hiredis development headers, which Doli does not use. The library itself
# is fine, so the target is defined here from what the package installs:
# libdrogon.so plus the dependencies its public headers need (Trantor, jsoncpp).
# Everything else libdrogon.so needs is resolved by the dynamic linker.

find_package(Trantor CONFIG REQUIRED)
find_package(jsoncpp CONFIG REQUIRED)
find_package(PostgreSQL REQUIRED)

find_library(DOLI_DROGON_LIBRARY drogon)
find_path(DOLI_DROGON_INCLUDE_DIR drogon/drogon.h)
if(NOT DOLI_DROGON_LIBRARY OR NOT DOLI_DROGON_INCLUDE_DIR)
  message(FATAL_ERROR "Drogon not found: sudo apt install libdrogon-dev "
                      "(or configure with -DDOLI_BUILD_SERVER=OFF)")
endif()

add_library(doli_drogon UNKNOWN IMPORTED)
set_target_properties(doli_drogon PROPERTIES
  IMPORTED_LOCATION "${DOLI_DROGON_LIBRARY}"
  INTERFACE_INCLUDE_DIRECTORIES "${DOLI_DROGON_INCLUDE_DIR}"
  INTERFACE_LINK_LIBRARIES "Trantor::Trantor;JsonCpp::JsonCpp;Threads::Threads")
add_library(doli::drogon ALIAS doli_drogon)

message(STATUS "Drogon: ${DOLI_DROGON_LIBRARY}")
