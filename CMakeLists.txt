cmake_minimum_required(VERSION 3.18...3.31)
project(mdapy LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# no modules here: without this CMake looks for them in every source before the build
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_CXX_EXTENSIONS OFF)

option(MDAPY_WERROR "Treat compiler warnings as errors" OFF)
option(MDAPY_INDEX64 "64-bit atom indices, for more than 2^31 - 1 atoms" OFF)
option(MDAPY_METAL "Pictures traced on the GPU with Metal (macOS only)" ON)
option(MDAPY_VULKAN "Pictures traced on the GPU with Vulkan (Linux only)" ON)
option(MDAPY_D3D12 "Pictures traced on the GPU with Direct3D 12 (Windows only)" ON)
option(MDAPY_CUDA "The GPU side with CUDA, mdapy._cuda (needs the CUDA toolkit)" OFF)
option(MDAPY_CUDA_ONLY "The GPU side alone, mdapy_cuda12._cuda, for the package mdapy-cuda12" OFF)
option(MDAPY_CUDA_LINEINFO "The lines of the sources in the GPU kernels, for profilers" ON)
option(MDAPY_HIP "The GPU side with HIP for AMD GPUs, mdapy._hip (needs ROCm)" OFF)
option(MDAPY_HIP_ONLY "The GPU side alone, mdapy_rocm6._hip, for the package mdapy-rocm6" OFF)
option(MDAPY_DFT "The plane-wave DFT beside the GPU side, the module _dft (needs cuBLAS, cuFFT and cuSOLVER, or hipBLAS, hipFFT and hipSOLVER); on in mdapy-cuda12 and mdapy-rocm6" OFF)
set(MDAPY_SANITIZE "" CACHE STRING
  "Sanitizer build: 'address' (AddressSanitizer + UndefinedBehaviorSanitizer) or 'thread' (ThreadSanitizer)")

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# SKBUILD_SABI_COMPONENT is set by scikit-build-core when building an abi3 wheel.
find_package(Python 3.11 REQUIRED
  COMPONENTS Interpreter Development.Module ${SKBUILD_SABI_COMPONENT})
find_package(nanobind CONFIG REQUIRED)
find_package(Threads REQUIRED)

# Host compiler options for the CUDA and DFT targets.
if(MSVC)
  set(mdapy_gpu_warnings /W4)
  set(mdapy_gpu_werror /WX)
  set(mdapy_gpu_fp /fp:precise)
else()
  set(mdapy_gpu_warnings -Wall -Wextra -Wpedantic -Wshadow)
  set(mdapy_gpu_werror -Werror)
  set(mdapy_gpu_fp -ffp-contract=off)
endif()

# MDAPY_COMMIT, the commit of the sources, for the records of the DFT.
include(cmake/commit.cmake)

# The package mdapy-cuda12 (cuda12/pyproject.toml): the GPU side alone, for the
# wheels of MDAPY, which hold none, and with MDAPY_DFT the plane-wave DFT,
# cmake/dft.cmake, in the same package.
if(MDAPY_CUDA_ONLY)
  set(MDAPY_CUDA_PACKAGE mdapy_cuda12)
  include(cmake/cuda.cmake)
  if(MDAPY_DFT)
    set(MDAPY_DFT_PACKAGE mdapy_cuda12)
    set(MDAPY_DFT_API CUDA)
    include(cmake/dft.cmake)
    include(cmake/train.cmake)
  endif()
  return()
endif()
# The package mdapy-rocm6 (rocm6/pyproject.toml): the same for AMD GPUs.
if(MDAPY_HIP_ONLY)
  set(MDAPY_HIP_PACKAGE mdapy_rocm6)
  include(cmake/hip.cmake)
  if(MDAPY_DFT)
    set(MDAPY_DFT_PACKAGE mdapy_rocm6)
    set(MDAPY_DFT_API HIP)
    include(cmake/dft.cmake)
    include(cmake/train.cmake)
  endif()
  return()
endif()

# A single extension module, mdapy._core, holds all compiled code. Each
# functional area registers its own submodule from src/cpp/bindings/.
file(GLOB_RECURSE MDAPY_CPP_SOURCES CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/*.cpp")

# NB_SUPPRESS_WARNINGS marks nanobind's headers as system headers, so the strict
# warning flags below (and -Werror) apply to mdapy's own code only. NOMINSIZE
# keeps the optimization of the build type: nanobind would otherwise compile
# the whole module, kernels included, for size with -Os.
nanobind_add_module(_core STABLE_ABI NB_STATIC NB_SUPPRESS_WARNINGS NOMINSIZE
  ${MDAPY_CPP_SOURCES})
# src for the orbital-free DFT, whose loops dft/orbital_free shares with the GPU
target_include_directories(_core PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/cpp" "${CMAKE_CURRENT_SOURCE_DIR}/src")
set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/bindings/module.cpp"
  PROPERTIES COMPILE_DEFINITIONS "MDAPY_COMMIT=\"${MDAPY_COMMIT}\"")
target_link_libraries(_core PRIVATE Threads::Threads)
if(MDAPY_INDEX64)
  target_compile_definitions(_core PRIVATE MDAPY_INDEX64)
endif()
# The rays of pictures on the GPU: Objective-C++ for Metal, whose shader is
# compiled when first used, so the build needs no Metal compiler.
if(APPLE AND MDAPY_METAL)
  enable_language(OBJCXX)
  target_sources(_core PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/visualization/render_metal.mm")
  set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/visualization/render_metal.mm"
    PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
  target_compile_definitions(_core PRIVATE MDAPY_METAL)
  target_link_libraries(_core PRIVATE "-framework Metal" "-framework Foundation")
endif()
# On Linux with Vulkan, whose loader is opened when first used, so the build
# needs its headers only and mdapy runs without it. The shader is the SPIR-V
# of render_vulkan.comp, held in the sources: the build needs no compiler.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND MDAPY_VULKAN)
  find_path(MDAPY_VULKAN_INCLUDE_DIR vulkan/vulkan_core.h)
  if(MDAPY_VULKAN_INCLUDE_DIR)
    # kSpirv, and kSpirvRayQuery for the ray tracing units
    set(spirv_arrays "")
    foreach(pair "render_vulkan:kSpirv" "render_vulkan_rt:kSpirvRayQuery")
      string(REPLACE ":" ";" pair "${pair}")
      list(GET pair 0 spirv_name)
      list(GET pair 1 spirv_array)
      set(spirv "${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/visualization/${spirv_name}.spv")
      set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${spirv}")
      file(READ "${spirv}" spirv_bytes HEX)
      string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," spirv_bytes "${spirv_bytes}")
      string(APPEND spirv_arrays "const unsigned char ${spirv_array}[] = {${spirv_bytes}};\n")
    endforeach()
    file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/generated/visualization/render_vulkan_spirv.h"
      CONTENT "// render_vulkan.spv and render_vulkan_rt.spv, written by CMake\n#pragma once\n${spirv_arrays}"
      @ONLY)
    target_include_directories(_core PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
    target_include_directories(_core SYSTEM PRIVATE "${MDAPY_VULKAN_INCLUDE_DIR}")
    target_compile_definitions(_core PRIVATE MDAPY_VULKAN)
    target_link_libraries(_core PRIVATE ${CMAKE_DL_LIBS})
  else()
    message(STATUS "No Vulkan headers: pictures are traced on the processor only")
  endif()
endif()
# On Windows with Direct3D 12, whose libraries are opened when first used, so the
# build needs the headers of the Windows SDK only and mdapy runs without them. The
# shader is the DXIL of render_d3d12.hlsl, held in the sources: the build needs
# no compiler.
if(WIN32 AND MDAPY_D3D12)
  # kDxil, and kDxilRayQuery for the ray tracing units
  set(dxil_arrays "")
  foreach(pair "render_d3d12:kDxil" "render_d3d12_rt:kDxilRayQuery")
    string(REPLACE ":" ";" pair "${pair}")
    list(GET pair 0 dxil_name)
    list(GET pair 1 dxil_array)
    set(dxil "${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/visualization/${dxil_name}.dxil")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${dxil}")
    file(READ "${dxil}" dxil_bytes HEX)
    string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," dxil_bytes "${dxil_bytes}")
    string(APPEND dxil_arrays "const unsigned char ${dxil_array}[] = {${dxil_bytes}};\n")
  endforeach()
  file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/generated/visualization/render_d3d12_dxil.h"
    CONTENT "// render_d3d12.dxil and render_d3d12_rt.dxil, written by CMake\n#pragma once\n${dxil_arrays}"
    @ONLY)
  target_include_directories(_core PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
  target_compile_definitions(_core PRIVATE MDAPY_D3D12)
endif()

if(MSVC)
  target_compile_options(_core PRIVATE /W4 /permissive- /EHsc)
  if(MDAPY_WERROR)
    target_compile_options(_core PRIVATE /WX)
  endif()
else()
  # No fused multiply-add contraction: results are the same bits with every
  # compiler and processor.
  target_compile_options(_core PRIVATE -Wall -Wextra -Wpedantic -Wshadow -ffp-contract=off)
  if(MDAPY_WERROR)
    target_compile_options(_core PRIVATE -Werror)
  endif()
  if(MDAPY_SANITIZE STREQUAL "address")
    target_compile_options(_core PRIVATE
      -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=undefined)
    target_link_options(_core PRIVATE -fsanitize=address,undefined)
  elseif(MDAPY_SANITIZE STREQUAL "thread")
    target_compile_options(_core PRIVATE -fsanitize=thread -fno-omit-frame-pointer)
    target_link_options(_core PRIVATE -fsanitize=thread)
  elseif(NOT MDAPY_SANITIZE STREQUAL "")
    message(FATAL_ERROR "MDAPY_SANITIZE must be empty, 'address' or 'thread'")
  endif()
endif()

install(TARGETS _core LIBRARY DESTINATION mdapy)

# The GPU side with CUDA, cmake/cuda.cmake, in mdapy itself.
if(MDAPY_CUDA)
  set(MDAPY_CUDA_PACKAGE mdapy)
  include(cmake/cuda.cmake)
endif()

# The GPU side with HIP for AMD GPUs, cmake/hip.cmake, in mdapy itself.
if(MDAPY_HIP)
  set(MDAPY_HIP_PACKAGE mdapy)
  include(cmake/hip.cmake)
endif()

# The plane-wave DFT beside the GPU side, cmake/dft.cmake, in mdapy itself.
if(MDAPY_DFT)
  if(MDAPY_CUDA)
    set(MDAPY_DFT_API CUDA)
  elseif(MDAPY_HIP)
    set(MDAPY_DFT_API HIP)
  else()
    message(FATAL_ERROR "MDAPY_DFT needs the GPU side: MDAPY_CUDA or MDAPY_HIP")
  endif()
  set(MDAPY_DFT_PACKAGE mdapy)
  include(cmake/dft.cmake)
  # the training of MIRAP models, with the DFT's matrix products
  include(cmake/train.cmake)
endif()
