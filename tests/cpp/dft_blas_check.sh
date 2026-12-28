#!/bin/bash
# Builds and runs the check of MDAPY's linear algebra of the DFT against cuBLAS
# from the root of the sources, with the CUDA toolkit of the environment E:
#   E=/l/wuy33/envs/dft tests/cpp/dft_blas_check.sh [check | bench | ...]
# or against hipBLAS with ROCm (R, /opt/rocm by default) for the AMD GPU of
# ARCH (gfx90a by default, the MI250X):
#   HIP=1 R=/opt/rocm-6.3.4 tests/cpp/dft_blas_check.sh [check | bench | ...]
set -eu
if [ -n "${HIP:-}" ]; then
    R=${R:-/opt/rocm}
    mkdir -p build/blas-hip
    FLAGS=(-x hip -O3 -DNDEBUG -std=c++17 --offload-arch=${ARCH:-gfx90a} -fgpu-default-stream=per-thread -Isrc -Itests/cpp
           -DHIPBLAS_V2 -DHIP_API_PER_THREAD_DEFAULT_STREAM=1 '-DMDAPY_SONAME_HIPBLAS="libhipblas.so.2"'
           '-DMDAPY_SONAME_HIPFFT="libhipfft.so.0"' '-DMDAPY_SONAME_HIPSOLVER="libhipsolver.so.0"'
           "-DMDAPY_VENDOR_FOLDER=\"$R/lib\"")
    for f in src/dft/blas/blas.cu src/dft/core/check.cpp src/dft/core/vendor.cpp tests/cpp/dft_blas_check.cu; do
        $R/llvm/bin/clang++ "${FLAGS[@]}" -c -o build/blas-hip/$(basename ${f%.*}).o $f
    done
    $R/llvm/bin/clang++ --hip-link --offload-arch=${ARCH:-gfx90a} -o build/blas-hip/dft_blas_check build/blas-hip/*.o \
        -L$R/lib -lamdhip64 -ldl -Wl,-rpath,$R/lib
    [ $# -gt 0 ] && ./build/blas-hip/dft_blas_check "$@"
    exit 0
fi
E=${E:-/l/wuy33/envs/dft}
export PATH=$E/bin:$PATH
mkdir -p build/blas
FLAGS=(-O3 -std=c++17 -arch=sm_${ARCH:-86} -Isrc -Itests/cpp --default-stream per-thread -DCUDA_API_PER_THREAD_DEFAULT_STREAM=1
       -Wno-deprecated-gpu-targets "-DMDAPY_VENDOR_FOLDER=\"$E/lib\"")
for f in src/dft/blas/blas.cu src/dft/core/check.cpp src/dft/core/vendor.cpp tests/cpp/dft_blas_check.cu; do
    o=build/blas/$(basename ${f%.*}).o
    if [ ! -e $o ] || [ $f -nt $o ] || [ src/dft/blas/blas.h -nt $o ] ||
        [ src/cuda/single_products.cuh -nt $o ] || [ tests/cpp/dft_blas_shapes.inc -nt $o ]; then
        nvcc "${FLAGS[@]}" -c -o $o $f
    fi
done
# the libraries of the vendor are loaded at their first use (src/dft/core/vendor.h)
nvcc -o build/blas/dft_blas_check build/blas/blas.o build/blas/check.o build/blas/vendor.o build/blas/dft_blas_check.o -ldl \
    -Xlinker -rpath -Xlinker $E/lib
echo "blas.o $(stat -c %s build/blas/blas.o) bytes"
[ $# -gt 0 ] && ./build/blas/dft_blas_check "$@"
