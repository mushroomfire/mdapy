// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// What the kernels of the multislice methods share: the lines of a block, along x
// or along y, in its shared memory and their launch, and atoms summed on a grid in
// fixed point. Each file has its own (an unnamed namespace), as its kernels do.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <type_traits>
#include <vector>

#include "cuda/device.cuh"
#include "cuda/fft_passes.cuh"

namespace mdapy::cuda {

namespace {

using namespace fft;

// bytes of shared memory that a block has without asking
#if defined(MDAPY_GPU_HIP)
constexpr std::size_t kShared = 64 * 1024;
#else
constexpr std::size_t kShared = 48 * 1024;
#endif
constexpr double kTwoPi = 6.28318530717958647692528676656;

// What the atoms are summed in: fixed point, the same in any order.
template <class R>
using Fixed = std::conditional_t<std::is_same_v<R, float>, int, unsigned long long>;
template <class R>
struct Pair {
    Fixed<R> x, y;
};

struct LineArgs {
    int n, passes, log_c;  // points of a line, lines of a block as a power of two
    unsigned inv_n;        // ceil(2^32 / n)
    Pass pass[kMaxPasses];
};

// The column of the kept waves 0, ..., reach, -reach, ..., -1 of a component f
// of a line of n, or -1.
__device__ __forceinline__ int column_of(int f, int n, int reach) {
    return f <= reach ? f : f >= n - reach ? f - n + 2 * reach + 1 : -1;
}
__device__ __forceinline__ int wave_of(int column, int reach) {
    return column <= reach ? column : column - (2 * reach + 1);
}

// The lines of the block: neighbours along y of arrays of rows of a line each
// (contiguous in memory, and in shared memory an odd distance apart), or
// neighbouring columns (point j of line c at j C + c).
struct Rows {
    unsigned lines, valid, sc;
    long long first;  // row among all
    __device__ Rows(const LineArgs& a, long long rows) {
        lines = 1u << a.log_c;
        sc = static_cast<unsigned>(a.n) | 1u;
        const long long chunks = (rows + lines - 1) / lines, array = blockIdx.x / chunks;
        const long long row = (blockIdx.x - array * chunks) * lines;
        first = array * rows + row;
        valid = static_cast<unsigned>(rows - row < lines ? rows - row : lines);
    }
    __device__ Lines shape(const LineArgs& a) const {
        return {static_cast<unsigned>(a.n), lines, static_cast<unsigned>(a.log_c), 0u, 1u, sc};
    }
};
struct Columns {
    unsigned lines, valid;
    int first;        // column
    long long array;  // of the arrays one after the other
    __device__ Columns(const LineArgs& a, int columns) {
        lines = 1u << a.log_c;
        const int chunks = static_cast<int>((columns + lines - 1) / lines);
        array = blockIdx.x / chunks;
        first = static_cast<int>((blockIdx.x - array * chunks) * lines);
        valid = static_cast<unsigned>(columns - first) < lines ? columns - first : lines;
    }
    __device__ Lines shape(const LineArgs& a) const {
        return {static_cast<unsigned>(a.n), lines, static_cast<unsigned>(a.log_c), 0u, lines, 1u};
    }
};

template <class R>
__device__ __forceinline__ Cx<R>* shared_memory() {
    extern __shared__ double aligned_shared[];
    return reinterpret_cast<Cx<R>*>(aligned_shared);
}

// load(c, j), the point j of the line c of the block, into shared memory; kAhead
// loads of a thread are on their way at a time.
template <class R, class Load>
__device__ __forceinline__ void load_rows(Cx<R>* shared, const LineArgs& a, const Rows& b,
                                          Load load) {
    const unsigned n = static_cast<unsigned>(a.n), all = b.valid * n;
    for (unsigned e0 = threadIdx.x; e0 < all; e0 += kAhead * blockDim.x) {
        Ahead<R> value;
#pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            const unsigned e = e0 + i * blockDim.x;
            if (e < all) {
                const unsigned c = __umulhi(e, a.inv_n);
                value.put(i, load(c, static_cast<int>(e - c * n)));
            }
        }
#pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            const unsigned e = e0 + i * blockDim.x;
            if (e < all) {
                const unsigned c = __umulhi(e, a.inv_n);
                shared[c * b.sc + (e - c * n)] = value[i];
            }
        }
    }
}
template <class R, class Load>
__device__ __forceinline__ void load_columns(Cx<R>* shared, const LineArgs& a, const Columns& b,
                                             Load load) {
    const unsigned all = static_cast<unsigned>(a.n) << a.log_c, mask = b.lines - 1u;
    if ((threadIdx.x & mask) >= b.valid) return;
    for (unsigned e0 = threadIdx.x; e0 < all; e0 += kAhead * blockDim.x) {
        Ahead<R> value;
#pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            const unsigned e = e0 + i * blockDim.x;
            if (e < all) value.put(i, load(e & mask, static_cast<int>(e >> a.log_c)));
        }
#pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            const unsigned e = e0 + i * blockDim.x;
            if (e < all) shared[e] = value[i];
        }
    }
}

// body(c, j) for each point of each line, once among the threads.
template <class Body>
__device__ __forceinline__ void each_of_rows(const LineArgs& a, const Rows& b, Body body) {
    const unsigned n = static_cast<unsigned>(a.n);
    for (unsigned e = threadIdx.x; e < b.valid * n; e += blockDim.x) {
        const unsigned c = __umulhi(e, a.inv_n);
        body(c, static_cast<int>(e - c * n));
    }
}
template <class Body>
__device__ __forceinline__ void each_of_columns(const LineArgs& a, const Columns& b, Body body) {
    const unsigned mask = b.lines - 1u;
    if ((threadIdx.x & mask) >= b.valid) return;
    for (unsigned e = threadIdx.x; e < static_cast<unsigned>(a.n) << a.log_c; e += blockDim.x) {
        body(e & mask, static_cast<int>(e >> a.log_c));
    }
}

template <class R>
__device__ __forceinline__ Cx<R> none() {
    return {static_cast<R>(0), static_cast<R>(0)};
}
template <class R>
__device__ __forceinline__ Cx<R> scaled(R f, const Cx<R>& v) {
    return {f * v.x, f * v.y};
}
__device__ __forceinline__ void turn(float angle, float& c, float& s) { sincosf(angle, &s, &c); }
__device__ __forceinline__ void turn(double angle, double& c, double& s) { sincos(angle, &s, &c); }
__device__ __forceinline__ void add_to(int* at, double v) {
    atomicAdd(at, static_cast<int>(rint(v)));
}
__device__ __forceinline__ void add_to(unsigned long long* at, double v) {
    atomicAdd(at, static_cast<unsigned long long>(static_cast<long long>(rint(v))));
}
__device__ __forceinline__ float number(int v) { return static_cast<float>(v); }
__device__ __forceinline__ double number(unsigned long long v) {
    return static_cast<double>(static_cast<long long>(v));
}

// The bytes of shared memory that a block of the device can have when it asks.
std::size_t most_shared() {
#if defined(MDAPY_GPU_HIP)
    return kShared;
#else
    int device = 0, bytes = 0;
    MDAPY_CUDA(cudaGetDevice(&device));
    MDAPY_CUDA(cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    return std::max(static_cast<std::size_t>(bytes), kShared);
#endif
}

template <class Kernel>
void allow([[maybe_unused]] Kernel kernel, [[maybe_unused]] std::size_t bytes) {
#if !defined(MDAPY_GPU_HIP)
    if (bytes > kShared) {
        MDAPY_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(bytes)));
    }
#endif
}

// How a kernel is launched for lines of n points, arrays of them at a time.
struct Launch {
    unsigned blocks = 0, threads = 0;
    std::size_t shared = 0;
};

// The tables of lines of n points.
template <class R>
struct Plan {
    explicit Plan(int size) : n(size), passes(passes_of(size)) {
        const std::vector<Cx<R>> w = roots_of<R>(n);
        const std::vector<int> p = places_of(n);
        roots.upload(w.data(), w.size());
        places.upload(p.data(), p.size());
    }
    bool fits(int arrays, std::size_t most) const {
        return static_cast<std::size_t>(arrays) * static_cast<std::size_t>(n | 1) * sizeof(Cx<R>) <= most;
    }
    // The lines of a block, whether they are columns, and the launch of a kernel
    // over count arrays of width lines.
    LineArgs lines(bool columns, int arrays, long long count, long long width, std::size_t most,
                   Launch& launch) const {
        const std::size_t line =
            static_cast<std::size_t>(arrays) * static_cast<std::size_t>(n | 1) * sizeof(Cx<R>);
        LineArgs a{};
        a.n = n;
        a.passes = static_cast<int>(passes.size());
        a.inv_n = inverse_of(n);
        std::copy(passes.begin(), passes.end(), a.pass);
        // columns are read a few together, for the memory gives 32 bytes at least
        const int most_log = columns ? (sizeof(R) == 4 ? 4 : 3) : 3;
        const std::size_t wanted = columns ? 32 / sizeof(Cx<R>) : 1;
        while (a.log_c < most_log) {
            const std::size_t lines = std::size_t{2} << a.log_c;
            const std::size_t room = lines <= wanted ? most : kShared;
            if (lines * line > room) break;
            ++a.log_c;
        }
        const std::size_t c = std::size_t{1} << a.log_c;
        launch.shared = c * line;
        launch.threads = c * static_cast<std::size_t>(n) >= 2048 ? 256u : c * static_cast<std::size_t>(n) >= 512 ? 128u : 64u;
        launch.blocks = static_cast<unsigned>(count * ((width + static_cast<long long>(c) - 1) / static_cast<long long>(c)));
        return a;
    }

    int n;
    std::vector<Pass> passes;
    Buffer<Cx<R>> roots;
    Buffer<int> places;
};

// kernel(line, arguments...) by a launch.
template <class Kernel, class... Args>
void run(Kernel kernel, const Launch& launch, Args... arguments) {
    allow(kernel, launch.shared);
    kernel<<<launch.blocks, launch.threads, launch.shared>>>(arguments...);
    MDAPY_LAUNCHED();
}

void wait() { MDAPY_CUDA(cudaStreamSynchronize(nullptr)); }

}  // namespace

}  // namespace mdapy::cuda
