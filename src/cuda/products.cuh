// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Products of matrices whose rows are the atoms, C = A B, in the precision
// Real: the layers of fitting nets. A (rows, depth) is stored with the rows
// fastest, entry (i, k) at k * rows + i, as the buffers of the atoms are; B
// (depth, columns) row-major. Tiles of kProductRows rows by kProductColumns
// columns, kProductDepth terms of the sums at a time in shared memory; each
// thread holds kProductRows / 16 by kProductColumns / 16 sums of its tile, at
// a stride of 16 rows and 16 columns, the threads of a group on neighboring
// rows, so that their reads of A and their writes of C with the rows fastest
// are contiguous. Load maps each entry of A as it is read; Store(sum, i, c)
// writes the sum of row i, column c.

#pragma once

#include <cstdint>

#include "cuda/device.cuh"

namespace mdapy::cuda {

constexpr int kProductRows = 128, kProductColumns = 64, kProductDepth = 8;
constexpr int kProductThreads = 256;

template <class Real, class Load, class Store>
__global__ void __launch_bounds__(kProductThreads)
    product_tiles(std::int64_t rows, int columns, int depth, const Real* a, const Real* b,
                  Load load, Store store) {
    constexpr int tm = kProductRows / 16, tn = kProductColumns / 16;
    __shared__ Real as[kProductDepth][kProductRows];
    __shared__ Real bs[kProductDepth][kProductColumns];
    const int ty = static_cast<int>(threadIdx.x % 16), tx = static_cast<int>(threadIdx.x / 16);
    const std::int64_t row0 = static_cast<std::int64_t>(blockIdx.x) * kProductRows;
    const int column0 = static_cast<int>(blockIdx.y) * kProductColumns;
    Real sum[tm][tn];
#pragma unroll
    for (int u = 0; u < tm; ++u) {
#pragma unroll
        for (int v = 0; v < tn; ++v) sum[u][v] = 0;
    }
    for (int k0 = 0; k0 < depth; k0 += kProductDepth) {
        for (int e = static_cast<int>(threadIdx.x); e < kProductRows * kProductDepth;
             e += kProductThreads) {
            const int u = e % kProductRows, k = e / kProductRows;
            const std::int64_t i = row0 + u;
            as[k][u] = i < rows && k0 + k < depth
                           ? load(a[static_cast<std::int64_t>(k0 + k) * rows + i])
                           : Real(0);
        }
        for (int e = static_cast<int>(threadIdx.x); e < kProductDepth * kProductColumns;
             e += kProductThreads) {
            const int k = e / kProductColumns, v = e % kProductColumns;
            bs[k][v] = k0 + k < depth && column0 + v < columns
                           ? b[static_cast<std::int64_t>(k0 + k) * columns + column0 + v]
                           : Real(0);
        }
        MDAPY_SYNC_BLOCK();
#pragma unroll
        for (int k = 0; k < kProductDepth; ++k) {
            Real av[tm], bv[tn];
#pragma unroll
            for (int u = 0; u < tm; ++u) av[u] = as[k][ty + 16 * u];
#pragma unroll
            for (int v = 0; v < tn; ++v) bv[v] = bs[k][tx + 16 * v];
#pragma unroll
            for (int u = 0; u < tm; ++u) {
#pragma unroll
                for (int v = 0; v < tn; ++v) sum[u][v] += av[u] * bv[v];
            }
        }
        MDAPY_SYNC_BLOCK();
    }
#pragma unroll
    for (int u = 0; u < tm; ++u) {
        const std::int64_t i = row0 + ty + 16 * u;
        if (i >= rows) continue;
#pragma unroll
        for (int v = 0; v < tn; ++v) {
            const int c = column0 + tx + 16 * v;
            if (c < columns) store(sum[u][v], i, c);
        }
    }
}

// The entries of A as they are.
struct Unchanged {
    template <class Real>
    __device__ Real operator()(Real v) const {
        return v;
    }
};

template <class Real, class Load, class Store>
void product(std::int64_t rows, int columns, int depth, const Real* a, const Real* b, Load load,
             Store store) {
    if (rows == 0 || columns == 0) return;
    const dim3 grid(static_cast<unsigned>((rows + kProductRows - 1) / kProductRows),
                    static_cast<unsigned>((columns + kProductColumns - 1) / kProductColumns));
    product_tiles<Real><<<grid, kProductThreads>>>(rows, columns, depth, a, b, load, store);
    MDAPY_LAUNCHED();
}

}  // namespace mdapy::cuda
