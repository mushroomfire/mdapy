// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Products of matrices whose rows are the atoms, C = A B, in the precision
// Real: the layers of fitting nets. A (rows, depth) is stored with the rows
// fastest, entry (i, k) at k * pitch + i, as the buffers of the atoms are,
// pitch a multiple of four; B (depth, columns) row-major, or with ByColumns
// column c at c * pitch_b, as the values of many edges are. Tiles of 16 tm rows
// by 16 tn columns (ProductShape), kProductDepth terms of the sums at a time
// in shared memory, in two buffers: the terms after those being summed are
// read into registers meanwhile and stored in the other. Each thread holds
// tm by tn sums of its tile, in groups of four neighboring rows (columns) 64
// apart, which it reads from shared memory four at a time. The tiles of the
// same rows are neighbors in the grid, so that their rows of A are read from
// memory once. Load maps each entry of A as it goes into shared memory (the
// padding too, past the depth multiplied by that of B, zeros). Store gives,
// for four neighboring rows from i, count of them under rows,
// store.rows(i, count): a function of four sums of a column c, (sums, c),
// that writes them.

#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "cuda/device.cuh"

namespace mdapy::cuda {

template <class Real>
struct ProductShape {
    static constexpr int tm = 8, tn = 8;
};
template <>
struct ProductShape<double> {
    static constexpr int tm = 8, tn = 4;
};
constexpr int kProductDepth = 8;
constexpr int kProductThreads = 256;

// The pitch of buffers that products read and write: n rounded up to four.
constexpr std::int64_t product_pitch(std::int64_t n) {
    return (n + 3) / 4 * 4;
}

// Four neighboring numbers of shared memory, aligned to 16 bytes.
template <class Real>
__device__ __forceinline__ void product_four(const Real* p, Real* out) {
    if constexpr (std::is_same_v<Real, float>) {
        const float4 q = *reinterpret_cast<const float4*>(p);
        out[0] = q.x;
        out[1] = q.y;
        out[2] = q.z;
        out[3] = q.w;
    } else {
        const double2 q0 = reinterpret_cast<const double2*>(p)[0];
        const double2 q1 = reinterpret_cast<const double2*>(p)[1];
        out[0] = q0.x;
        out[1] = q0.y;
        out[2] = q1.x;
        out[3] = q1.y;
    }
}

// The first count of four neighboring numbers from p, aligned to 16 bytes
// when there are four; zeros past them.
template <class Real>
__device__ __forceinline__ void get_four(const Real* p, int count, Real (&out)[4]) {
    if (count == 4) {
        product_four(p, out);
        return;
    }
#pragma unroll
    for (int x = 0; x < 4; ++x) out[x] = x < count ? p[x] : Real(0);
}

// The first count of four neighboring numbers into p, as get_four.
template <class Real>
__device__ __forceinline__ void put_four(Real* p, int count, const Real (&s)[4]) {
    if (count == 4) {
        if constexpr (std::is_same_v<Real, float>) {
            *reinterpret_cast<float4*>(p) = make_float4(s[0], s[1], s[2], s[3]);
        } else {
            reinterpret_cast<double2*>(p)[0] = make_double2(s[0], s[1]);
            reinterpret_cast<double2*>(p)[1] = make_double2(s[2], s[3]);
        }
        return;
    }
#pragma unroll
    for (int x = 0; x < 4; ++x) {
        if (x < count) p[x] = s[x];
    }
}

// The store of a product whose blocks each go through a slice of so many of the
// depth, the slice blockIdx.y: its sums at parts + blockIdx.y * columns * pitch,
// (columns, pitch).
template <class Real>
struct IntoParts {
    Real* parts;
    std::int64_t pitch;
    int columns, slice;
    struct Four {
        Real* out;
        std::int64_t pitch;
        int count;
        __device__ void operator()(const Real (&s)[4], int c) const {
            put_four(out + c * pitch, count, s);
        }
    };
    __device__ Four rows(std::int64_t i, int count) const {
        return {parts + blockIdx.y * columns * pitch + i, pitch, count};
    }
};

template <class Real, bool ByColumns, class Load, class Store>
__device__ __forceinline__ void product_tile(std::int64_t rows, std::int64_t pitch, int columns,
                                             int depth, const Real* a, const Real* b,
                                             std::int64_t pitch_b, Load load, Store store,
                                             int column_tiles) {
    // (the parameters are changed for the slices only: a product in one go is
    // compiled as without them)
    if constexpr (std::is_same_v<Store, IntoParts<Real>>) {
        static_assert(!ByColumns, "slices of B by rows");
        const int from = static_cast<int>(blockIdx.y) * store.slice;
        a += from * pitch;
        b += static_cast<std::int64_t>(from) * columns;
        depth = depth - from < store.slice ? depth - from : store.slice;
    }
    constexpr int tm = ProductShape<Real>::tm, tn = ProductShape<Real>::tn;
    constexpr int kRows = 16 * tm, kColumns = 16 * tn, kDepth = kProductDepth;
    // the entries of A and of B each thread reads of a step, those of A in
    // one row, those of B in one column, ga and gb depths apart
    constexpr int ga = kProductThreads / kRows, gb = kProductThreads / kColumns;
    constexpr int ka = kDepth / ga, kb = kDepth / gb;
    static_assert(tm % 4 == 0 && tn % 4 == 0 && ga * kRows == kProductThreads &&
                      gb * kColumns == kProductThreads && ka * ga == kDepth && kb * gb == kDepth,
                  "the shape of the tiles");
    __shared__ __align__(16) Real as[2][kDepth][kRows];
    __shared__ __align__(16) Real bs[2][kDepth][kColumns];
    const int thread = static_cast<int>(threadIdx.x);
    const int ty = thread % 16, tx = thread / 16;
    const std::int64_t row0 = static_cast<std::int64_t>(blockIdx.x / column_tiles) * kRows;
    const int column0 = static_cast<int>(blockIdx.x % column_tiles) * kColumns;
    const int u = thread % kRows, k1 = thread / kRows;
    const int v = thread % kColumns, k2 = thread / kColumns;
    const bool row_in = row0 + u < rows, column_in = column0 + v < columns;
    const Real* pa = a + k1 * pitch + (row_in ? row0 + u : 0);
    const std::int64_t column = column_in ? column0 + v : 0;
    const Real* pb = ByColumns ? b + column * pitch_b + k2
                               : b + static_cast<std::int64_t>(k2) * columns + column;
    const std::int64_t step_a = ga * pitch;
    const int step_b = ByColumns ? gb : gb * columns;
    Real ra[ka], rb[kb];
    // the entries of the step from depth k0; pa and pb then move on a step
    const auto read = [&](int k0) {
        if (k0 + kDepth <= depth) {
#pragma unroll
            for (int q = 0; q < ka; ++q) ra[q] = row_in ? pa[q * step_a] : Real(0);
#pragma unroll
            for (int q = 0; q < kb; ++q) rb[q] = column_in ? pb[q * step_b] : Real(0);
        } else {
#pragma unroll
            for (int q = 0; q < ka; ++q) {
                ra[q] = row_in && k0 + k1 + ga * q < depth ? pa[q * step_a] : Real(0);
            }
#pragma unroll
            for (int q = 0; q < kb; ++q) {
                rb[q] = column_in && k0 + k2 + gb * q < depth ? pb[q * step_b] : Real(0);
            }
        }
        pa += kDepth * pitch;
        pb += ByColumns ? kDepth : kDepth * columns;
    };
    // Load applied as the entries are kept, long after they were read
    const auto keep = [&](int buffer) {
#pragma unroll
        for (int q = 0; q < ka; ++q) as[buffer][k1 + ga * q][u] = load(ra[q]);
#pragma unroll
        for (int q = 0; q < kb; ++q) bs[buffer][k2 + gb * q][v] = rb[q];
    };
    Real sum[tm][tn];
#pragma unroll
    for (int x = 0; x < tm; ++x) {
#pragma unroll
        for (int y = 0; y < tn; ++y) sum[x][y] = 0;
    }
    read(0);
    keep(0);
    MDAPY_SYNC_BLOCK();
    int buffer = 0;
    for (int k0 = 0; k0 < depth; k0 += kDepth) {
        const bool more = k0 + kDepth < depth;
        if (more) read(k0 + kDepth);
#pragma unroll
        for (int k = 0; k < kDepth; ++k) {
            Real av[tm], bv[tn];
#pragma unroll
            for (int g = 0; g < tm / 4; ++g) {
                product_four(&as[buffer][k][64 * g + 4 * ty], av + 4 * g);
            }
#pragma unroll
            for (int g = 0; g < tn / 4; ++g) {
                product_four(&bs[buffer][k][64 * g + 4 * tx], bv + 4 * g);
            }
            // (fma by its name: clang for AMD GPUs else rounds the products of some
            // of the rows on their own, and their bits depend on their place)
#pragma unroll
            for (int x = 0; x < tm; ++x) {
#pragma unroll
                for (int y = 0; y < tn; ++y) sum[x][y] = fma(av[x], bv[y], sum[x][y]);
            }
        }
        // the other buffer was last read before the barrier of the step before
        if (more) keep(buffer ^ 1);
        MDAPY_SYNC_BLOCK();
        buffer ^= 1;
    }
    // four neighboring rows of a column at a time
#pragma unroll
    for (int g = 0; g < tm / 4; ++g) {
        const std::int64_t i = row0 + 64 * g + 4 * ty;
        if (i >= rows) continue;
        const auto four = store.rows(i, rows - i < 4 ? static_cast<int>(rows - i) : 4);
#pragma unroll
        for (int y = 0; y < tn; ++y) {
            const int c = column0 + 64 * (y / 4) + 4 * tx + y % 4;
            if (c >= columns) continue;
            const Real s[4] = {sum[4 * g][y], sum[4 * g + 1][y], sum[4 * g + 2][y],
                               sum[4 * g + 3][y]};
            four(s, c);
        }
    }
}

// The products of single precision that the tensor cores take over on every
// device that runs the code for a compute capability (tensor_products) are left
// out of it. That for 8.0 runs on the A100 and on devices without them.
template <class Real, bool ByColumns>
constexpr bool on_tensor_cores() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && __CUDA_ARCH__ < 1200 && !defined(MDAPY_GPU_HIP)
    return std::is_same_v<Real, float> && !ByColumns;
#else
    return false;
#endif
}

// Two blocks an SM at least: at most 128 registers a thread.
template <class Real, bool ByColumns, class Load, class Store>
__global__ void __launch_bounds__(kProductThreads, 2)
    product_tiles(std::int64_t rows, std::int64_t pitch, int columns, int depth, const Real* a,
                  const Real* b, std::int64_t pitch_b, Load load, Store store, int column_tiles) {
    if constexpr (!on_tensor_cores<Real, ByColumns>()) {
        product_tile<Real, ByColumns>(rows, pitch, columns, depth, a, b, pitch_b, load, store,
                                      column_tiles);
    }
}

// The entries of A as they are.
struct Unchanged {
    template <class Real>
    __device__ Real operator()(Real v) const {
        return v;
    }
};

// The sums of the slices added, to the store: a thread for four neighboring
// rows of a column.
template <class Real, class Store>
__global__ void product_parts(std::int64_t rows, std::int64_t pitch, int columns, int slices,
                              const Real* parts, Store store) {
    const std::int64_t fours = (rows + 3) / 4;
    const std::int64_t t = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= fours * columns) return;
    const std::int64_t i = t % fours * 4;
    const int c = static_cast<int>(t / fours);
    const int count = rows - i < 4 ? static_cast<int>(rows - i) : 4;
    Real sum[4] = {0, 0, 0, 0};
    for (int s = 0; s < slices; ++s) {
        Real v[4];
        get_four(parts + (static_cast<std::int64_t>(s) * columns + c) * pitch + i, count, v);
#pragma unroll
        for (int x = 0; x < 4; ++x) sum[x] += v[x];
    }
    store.rows(i, count)(sum, c);
}

// Of how many slices of the depth a product of so many tiles is made, that its
// blocks reach the multiprocessors of the device: of few rows one block a tile
// would leave most of them idle for as long as a block takes to go through the
// depth. Slices of less than kLeastSlice are not worth the sum of the parts.
constexpr int kLeastSlice = 64, kMostSlices = 16;
inline int product_slices(std::int64_t tiles, int depth) {
#if defined(MDAPY_GPU_HIP)
    static_cast<void>(tiles);
    static_cast<void>(depth);
    return 1;
#else
    const auto most = std::min(kMostSlices, depth / kLeastSlice);
    const auto wanted = multiprocessors() / tiles;
    return static_cast<int>(std::max<std::int64_t>(1, std::min<std::int64_t>(wanted, most)));
#endif
}

#if !defined(MDAPY_GPU_HIP)
// Asked for the capability its file was compiled for, never launched.
__global__ static void tensor_built() {}
#endif

// Whether products run on the tensor cores (tensor_products.cuh), which take three
// products of TF32 for one: on the GPUs for data centers of compute capability 8.0,
// 9.0 and 10.0, whose tensor cores do 8 times the TF32 operations of the others in
// single precision, or more. Those of 8.6, 8.9 and 12.0 (GeForce, RTX, L40S) do
// twice as many, and are slower so (by 9 to 21 % on an RTX A2000).
static inline bool tensor_products() {
#if defined(MDAPY_GPU_HIP)
    return false;
#else
    static const bool there = [] {
        cudaFuncAttributes built{};
        MDAPY_CUDA(cudaFuncGetAttributes(&built, tensor_built));
        int device = 0, major = 0, minor = 0;
        MDAPY_CUDA(cudaGetDevice(&device));
        MDAPY_CUDA(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
        MDAPY_CUDA(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
        return built.ptxVersion >= 80 && built.ptxVersion < 120 && (major != 8 || minor == 0);
    }();
    return there;
#endif
}

// parts: a buffer for the sums of the slices of the depth, or null for one slice.
template <class Real, class Load, class Store>
void product(std::int64_t rows, std::int64_t pitch, int columns, int depth, const Real* a,
             const Real* b, Load load, Store store, Buffer<Real>* parts = nullptr) {
    if (rows == 0 || columns == 0) return;
    if constexpr (std::is_same_v<Real, float>) {
        // its kernel may be empty there (on_tensor_cores)
        if (tensor_products()) throw std::logic_error("this product is one of the tensor cores");
    }
    constexpr int kRows = 16 * ProductShape<Real>::tm, kColumns = 16 * ProductShape<Real>::tn;
    const int column_tiles = (columns + kColumns - 1) / kColumns;
    const std::int64_t tiles = (rows + kRows - 1) / kRows * column_tiles;
    const int slices = parts == nullptr ? 1 : product_slices(tiles, depth);
    if (slices == 1) {
        product_tiles<Real, false><<<static_cast<unsigned>(tiles), kProductThreads>>>(
            rows, pitch, columns, depth, a, b, 0, load, store, column_tiles);
        MDAPY_LAUNCHED();
        return;
    }
    // whole steps of the depth in each but the last
    const int slice = ((depth + slices - 1) / slices + kProductDepth - 1) / kProductDepth *
                      kProductDepth;
    const int count = (depth + slice - 1) / slice;
    const std::int64_t pitch_parts = product_pitch(rows);
    parts->resize(static_cast<std::size_t>(count * columns * pitch_parts));
    product_tiles<Real, false>
        <<<dim3(static_cast<unsigned>(tiles), static_cast<unsigned>(count)), kProductThreads>>>(
            rows, pitch, columns, depth, a, b, 0, load,
            IntoParts<Real>{parts->data(), pitch_parts, columns, slice}, column_tiles);
    MDAPY_LAUNCHED();
    product_parts<Real><<<blocks((rows + 3) / 4 * columns), kBlock>>>(
        rows, pitch_parts, columns, count, parts->data(), store);
    MDAPY_LAUNCHED();
}

// The same with B stored by its columns, column c at b + c * pitch_b.
template <class Real, class Store>
void column_product(std::int64_t rows, std::int64_t pitch, std::int64_t columns, int depth,
                    const Real* a, const Real* b, std::int64_t pitch_b, Store store) {
    if (rows == 0 || columns == 0) return;
    constexpr int kRows = 16 * ProductShape<Real>::tm, kColumns = 16 * ProductShape<Real>::tn;
    const std::int64_t column_tiles = (columns + kColumns - 1) / kColumns;
    const std::int64_t tiles = (rows + kRows - 1) / kRows * column_tiles;
    product_tiles<Real, true><<<static_cast<unsigned>(tiles), kProductThreads>>>(
        rows, pitch, static_cast<int>(columns), depth, a, b, pitch_b, Unchanged{}, store,
        static_cast<int>(column_tiles));
    MDAPY_LAUNCHED();
}

}  // namespace mdapy::cuda
