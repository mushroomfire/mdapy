# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

# The training of MIRAP models on the GPU, the module _train, beside the module
# _dft and built with it (after dft.cmake): the target mdapy_dft brings the
# API, CUDA or HIP, its runtime and the loader of cuBLAS (hipBLAS), which the
# module loads at its first use. It is installed in MDAPY_DFT_PACKAGE.
set(MDAPY_TRAIN_KERNELS "${CMAKE_CURRENT_SOURCE_DIR}/src/train/gradient.cu"
                        "${CMAKE_CURRENT_SOURCE_DIR}/src/train/mirap_x.cu"
                        "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/memory.cu")
add_library(mdapy_train STATIC ${MDAPY_TRAIN_KERNELS})
set_target_properties(mdapy_train PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden)
target_include_directories(mdapy_train PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src/cpp")
target_link_libraries(mdapy_train PUBLIC mdapy_dft)
if(MDAPY_DFT_API STREQUAL "HIP")
  set_source_files_properties(${MDAPY_TRAIN_KERNELS} PROPERTIES LANGUAGE HIP)
  set_target_properties(mdapy_train PROPERTIES HIP_VISIBILITY_PRESET hidden)
  target_compile_options(mdapy_train PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-fgpu-default-stream=per-thread>)
else()
  set_target_properties(mdapy_train PROPERTIES CUDA_VISIBILITY_PRESET hidden)
  target_compile_options(mdapy_train PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Wno-deprecated-gpu-targets --default-stream per-thread>)
endif()
nanobind_add_module(_train STABLE_ABI NB_STATIC NB_SUPPRESS_WARNINGS NOMINSIZE
  "${CMAKE_CURRENT_SOURCE_DIR}/src/train/bindings.cpp")
target_link_libraries(_train PRIVATE mdapy_train)
target_compile_options(_train PRIVATE ${mdapy_gpu_warnings})
if(MDAPY_WERROR)
  target_compile_options(_train PRIVATE ${mdapy_gpu_werror})
endif()
install(TARGETS _train LIBRARY DESTINATION ${MDAPY_DFT_PACKAGE})
