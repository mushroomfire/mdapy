#!/bin/bash
# Builds and runs the times of MDAPY's eigensolver and Cholesky factorization of
# the DFT against cuSOLVER from the root of the sources, with the CUDA toolkit
# of the environment E:
#   E=/l/wuy33/envs/dft tests/cpp/dft_lapack_check.sh [repeats] [types] [sizes]
# or against hipSOLVER with ROCm (R, /opt/rocm by default) for the AMD GPU of
# ARCH (gfx90a by default, the MI250X):
#   HIP=1 R=/opt/rocm-6.3.4 tests/cpp/dft_lapack_check.sh [repeats] [types] [sizes]
# PROFILE=1 builds with the spans of time.
set -eu
SOURCES=(src/dft/blas/blas.cu src/dft/core/check.cpp src/dft/core/vendor.cpp src/dft/lapack/lapack.cu src/dft/lapack/host.cpp
         src/dft/lapack/divide.cpp tests/cpp/dft_lapack_check.cu)
if [ -n "${HIP:-}" ]; then
    R=${R:-/opt/rocm}
    B=build/lapack-hip${PROFILE:+_profile}
    mkdir -p $B
    FLAGS=(-x hip -O3 -DNDEBUG -std=c++17 --offload-arch=${ARCH:-gfx90a} -fgpu-default-stream=per-thread -Isrc -Itests/cpp
           -DHIPBLAS_V2 -DHIP_API_PER_THREAD_DEFAULT_STREAM=1 '-DMDAPY_SONAME_HIPBLAS="libhipblas.so.2"'
           '-DMDAPY_SONAME_HIPFFT="libhipfft.so.0"' '-DMDAPY_SONAME_HIPSOLVER="libhipsolver.so.0"'
           "-DMDAPY_VENDOR_FOLDER=\"$R/lib\"" ${PROFILE:+-DMDAPY_DFT_PROFILE})
    for f in "${SOURCES[@]}"; do
        $R/llvm/bin/clang++ "${FLAGS[@]}" -c -o $B/$(basename ${f%.*}).o $f &
    done
    wait
    $R/llvm/bin/clang++ --hip-link --offload-arch=${ARCH:-gfx90a} -o $B/dft_lapack_check $B/*.o -L$R/lib -lamdhip64 -ldl \
        -Wl,-rpath,$R/lib
    ./$B/dft_lapack_check "$@"
    exit 0
fi
E=${E:-/l/wuy33/envs/dft}
export PATH=$E/bin:$PATH
B=build/lapack${PROFILE:+_profile}
mkdir -p $B
L=${LIB:-$E/lib}
FLAGS=(-O3 -std=c++17 -arch=sm_${ARCH:-86} -Isrc -Itests/cpp --default-stream per-thread -DCUDA_API_PER_THREAD_DEFAULT_STREAM=1
       -Wno-deprecated-gpu-targets "-DMDAPY_VENDOR_FOLDER=\"$L\"" ${PROFILE:+-DMDAPY_DFT_PROFILE})
for f in "${SOURCES[@]}"; do
    o=$B/$(basename ${f%.*}).o
    if [ ! -e $o ] || [ -n "$(find src/dft tests/cpp/dft_lapack_check.cu -newer $o -print -quit)" ]; then
        nvcc "${FLAGS[@]}" -c -o $o $f &
    fi
done
wait
# the libraries of the vendor are loaded at their first use (src/dft/core/vendor.h)
nvcc -o $B/dft_lapack_check $B/*.o -ldl -Xlinker -rpath -Xlinker $L
./$B/dft_lapack_check "$@"
