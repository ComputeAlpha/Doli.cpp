# Compiler requirements, shared compile options and the CUDA toolkit pin.

if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_VERSION VERSION_LESS 13)
  message(FATAL_ERROR "Doli requires GCC 13 or newer (found ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION})")
endif()

# ---------------------------------------------------------------------------
# CUDA
# ---------------------------------------------------------------------------
if(DOLI_ENABLE_CUDA)
  # Every CUDA translation unit is built for the Titan V (sm_70) and the
  # 3080 Ti (sm_86). Real SASS only: no PTX JIT at load time.
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "70-real;86-real")
  endif()
  if(NOT DEFINED CMAKE_CUDA_HOST_COMPILER)
    set(CMAKE_CUDA_HOST_COMPILER "${CMAKE_CXX_COMPILER}")
  endif()

  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)

  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)

  string(REGEX MATCH "^[0-9]+\\.[0-9]+" _doli_cuda_mm "${CMAKE_CUDA_COMPILER_VERSION}")
  if(NOT _doli_cuda_mm VERSION_EQUAL DOLI_CUDA_VERSION_REQUIRED)
    set(_msg "CUDA ${CMAKE_CUDA_COMPILER_VERSION} found, but this tree is pinned to "
             "${DOLI_CUDA_VERSION_REQUIRED} (driver branch 580, last with Volta support). "
             "Set CMAKE_CUDA_COMPILER=/usr/local/cuda-${DOLI_CUDA_VERSION_REQUIRED}/bin/nvcc "
             "or pass -DDOLI_ALLOW_OTHER_CUDA=ON.")
    if(DOLI_ALLOW_OTHER_CUDA)
      message(WARNING ${_msg})
    else()
      message(FATAL_ERROR ${_msg})
    endif()
  endif()
endif()

# ---------------------------------------------------------------------------
# doli_options: compile options every Doli target links privately.
# ---------------------------------------------------------------------------
add_library(doli_options INTERFACE)

target_compile_features(doli_options INTERFACE cxx_std_20)

set(_doli_cxx_warnings -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wno-sign-conversion
                       -Wnon-virtual-dtor -Wold-style-cast -Wnull-dereference)
if(DOLI_WERROR)
  list(APPEND _doli_cxx_warnings -Werror)
endif()

target_compile_options(doli_options INTERFACE
  $<$<COMPILE_LANGUAGE:CXX>:${_doli_cxx_warnings} -march=${DOLI_CPU_ARCH}>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra -Xcompiler=-march=${DOLI_CPU_ARCH}
                             --expt-relaxed-constexpr -lineinfo
                             -Wno-deprecated-gpu-targets>  # sm_70 is deliberate (Titan V)
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<BOOL:${DOLI_WERROR}>>:-Werror=all-warnings>)

target_compile_definitions(doli_options INTERFACE
  $<$<BOOL:${DOLI_ENABLE_CUDA}>:DOLI_WITH_CUDA=1>)
