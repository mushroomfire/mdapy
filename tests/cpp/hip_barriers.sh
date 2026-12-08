#!/bin/bash
# Checks from the root of the sources that every barrier of a block in the
# kernels of MDAPY (the DFT and the MD), as the clang of ROCm (R, /opt/rocm by
# default) compiles them for each GPU of ARCHS (gfx90a and gfx942 by default,
# those of mdapy-rocm6), waits first on every path to it for the shared memory
# operations of its thread (MDAPY_SYNC_BLOCK in src/cuda/portable.cuh; the clang
# of ROCm 6.3 left the wait out before some barriers at the head of loops), and
# that the kernels of the fast Fourier transforms keep nothing in scratch memory:
#   R=/opt/rocm-6.3.4 tests/cpp/hip_barriers.sh
set -eu
R=${R:-/opt/rocm}
OUT=build/hip-barriers
mkdir -p $OUT
FLAGS=(-x hip -O3 -DNDEBUG -std=c++17 -fgpu-default-stream=per-thread -DHIP_API_PER_THREAD_DEFAULT_STREAM=1
       -DHIPBLAS_V2 -Isrc -Isrc/cpp --cuda-device-only -S)
status=0
for arch in ${ARCHS:-gfx90a gfx942}; do
    rm -f $OUT/$arch-*.s
    pids=()
    for f in src/dft/*/*.cu src/cuda/*.cu; do
        s=$OUT/$arch-$(echo ${f#src/} | tr / _ | sed 's/\.cu$//').s
        $R/llvm/bin/clang++ "${FLAGS[@]}" --offload-arch=$arch -o $s $f &
        pids+=($!)
    done
    for p in "${pids[@]}"; do wait $p; done
    echo "== $arch"
    python3 tests/cpp/hip_barriers.py $OUT/$arch-*.s || status=1
done
exit $status
