# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

# The GPU side, the module _cuda: atoms, neighbor lists, potentials and the steps of
# molecular dynamics on an NVIDIA GPU. Off by default: it needs the CUDA
# toolkit. The kernels and the host code they share with mdapy._core form a
# static library compiled by nvcc and the host compiler; the bindings are
# compiled by the host compiler alone, so nvcc never reads nanobind. The CUDA
# runtime is linked statically: the module needs only the driver. Its random
# numbers are those of core/philox.h, the processor's.
# It is installed in the package MDAPY_CUDA_PACKAGE: mdapy, or mdapy_cuda12 for
# the package mdapy-cuda12.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()
enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
# nvcc leaves the small cubins of a fat binary uncompressed, and the many units
# of the kernels make many: all of them compressed, for the size of the wheels
string(APPEND CMAKE_CUDA_FLAGS " -Xfatbin=-compress-all")
include("${CMAKE_CURRENT_LIST_DIR}/gpu_sources.cmake")
add_library(mdapy_cuda_kernels STATIC ${MDAPY_GPU_KERNELS} ${MDAPY_GPU_HOST_SOURCES})
set_target_properties(mdapy_cuda_kernels PROPERTIES POSITION_INDEPENDENT_CODE ON
  CUDA_VISIBILITY_PRESET hidden CXX_VISIBILITY_PRESET hidden)
target_include_directories(mdapy_cuda_kernels PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cpp" "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(mdapy_cuda_kernels PUBLIC CUDA::cudart_static Threads::Threads)
# the V100 (sm_70) is built for while CUDA 12 builds it, without its warning
target_compile_options(mdapy_cuda_kernels PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Wno-deprecated-gpu-targets>
  "$<$<COMPILE_LANGUAGE:CXX>:${mdapy_gpu_warnings};${mdapy_gpu_fp}>")
if(MDAPY_INDEX64)
  target_compile_definitions(mdapy_cuda_kernels PUBLIC MDAPY_INDEX64)
endif()
# the generated readouts of the MIRAP tiers (src/cuda/mirap_readouts): large
# straight-line kernels whose coefficients travel in kernel parameters of up
# to 32 KB (CUDA 12.1)
option(MDAPY_MIRAP_READOUTS "The generated readouts of MIRAP on NVIDIA GPUs" ON)
if(MDAPY_MIRAP_READOUTS AND CUDAToolkit_VERSION VERSION_GREATER_EQUAL 12.1)
  file(GLOB MDAPY_MIRAP_READOUT_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/mirap_readouts/*.cu")
  target_sources(mdapy_cuda_kernels PRIVATE ${MDAPY_MIRAP_READOUT_SOURCES})
  target_compile_definitions(mdapy_cuda_kernels PRIVATE MDAPY_MIRAP_READOUTS)
endif()
# the lines of the sources in the kernels, for profilers and compute-sanitizer
if(MDAPY_CUDA_LINEINFO)
  target_compile_options(mdapy_cuda_kernels PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
endif()
nanobind_add_module(_cuda STABLE_ABI NB_STATIC NB_SUPPRESS_WARNINGS NOMINSIZE
  "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/bindings.cpp")
target_link_libraries(_cuda PRIVATE mdapy_cuda_kernels)
target_compile_options(_cuda PRIVATE ${mdapy_gpu_warnings})
if(MDAPY_WERROR)
  target_compile_options(_cuda PRIVATE ${mdapy_gpu_werror})
endif()
install(TARGETS _cuda LIBRARY DESTINATION ${MDAPY_CUDA_PACKAGE})
