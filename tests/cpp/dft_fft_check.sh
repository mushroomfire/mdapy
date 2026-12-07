#!/bin/bash
# Builds and runs the check of BoxFft against cuFFT from the root of the
# sources, with the CUDA toolkit of the environment E (nvcc, cuFFT):
#   E=/l/wuy33/envs/dft tests/cpp/dft_fft_check.sh [check | bench | ...]
# or against hipFFT with ROCm (R, /opt/rocm by default) for the AMD GPU of ARCH
# (gfx90a by default, the MI250X):
#   HIP=1 R=/opt/rocm-6.3.4 tests/cpp/dft_fft_check.sh [check | bench | ...]
set -eu
if [ -n "${HIP:-}" ]; then
    R=${R:-/opt/rocm}
    mkdir -p build/fft-hip
    # the default stream of each thread, as the DFT is built: its arrays are allocated and freed on it
    FLAGS=(-x hip -O3 -DNDEBUG -std=c++17 --offload-arch=${ARCH:-gfx90a} -fgpu-default-stream=per-thread -Isrc -Itests/cpp
           -I$R/include -DHIPBLAS_V2 -DHIP_API_PER_THREAD_DEFAULT_STREAM=1 "-DMDAPY_VENDOR_FOLDER=\"$R/lib\"")
    for f in src/dft/fft/box_fft.cu src/dft/core/check.cpp src/dft/core/vendor.cpp tests/cpp/dft_fft_check.cu; do
        $R/llvm/bin/clang++ "${FLAGS[@]}" -c -o build/fft-hip/$(basename ${f%.*}).o $f
    done
    $R/llvm/bin/clang++ --hip-link --offload-arch=${ARCH:-gfx90a} -o build/fft-hip/dft_fft_check build/fft-hip/*.o \
        -L$R/lib -lhipfft -lamdhip64 -ldl -Wl,-rpath,$R/lib
    [ $# -gt 0 ] && ./build/fft-hip/dft_fft_check "$@"
    exit 0
fi
E=${E:-/l/wuy33/envs/dft}
export PATH=$E/bin:$PATH
mkdir -p build/fft
for f in src/dft/fft/box_fft.cu src/dft/core/check.cpp src/dft/core/vendor.cpp tests/cpp/dft_fft_check.cu; do
    o=build/fft/$(basename ${f%.*}).o
    if [ ! -e $o ] || [ $f -nt $o ] || [ src/dft/fft/box_fft.h -nt $o ] || [ tests/cpp/dft_fft_shapes.inc -nt $o ]; then
        nvcc -O3 -std=c++17 -arch=sm_${ARCH:-86} -Isrc -Itests/cpp --default-stream per-thread \
            -DCUDA_API_PER_THREAD_DEFAULT_STREAM=1 "-DMDAPY_VENDOR_FOLDER=\"$E/lib\"" -c -o $o $f
    fi
done
nvcc -o build/fft/dft_fft_check build/fft/box_fft.o build/fft/check.o build/fft/vendor.o build/fft/dft_fft_check.o \
    -L$E/lib -lcufft -ldl -Xlinker -rpath -Xlinker $E/lib
echo "box_fft.o $(stat -c %s build/fft/box_fft.o) bytes"
[ $# -gt 0 ] && ./build/fft/dft_fft_check "$@"
