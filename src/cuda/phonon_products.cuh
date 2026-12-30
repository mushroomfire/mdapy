// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Many complex products C = A B^T of small matrices at once, for force
// constants contracted with the polarization vectors of phonons one leg after
// the other. A and B (n, n) are row-major, the sums
// run over their last index. C is computed in tiles, a block of threads each; a
// map says where the matrices of each product are, which tiles are wanted, and
// takes the sums:
//
//   const Complex<Real>* left(std::int64_t item) const;   // A
//   const Complex<Real>* right(std::int64_t item) const;  // B
//   bool wanted(std::int64_t item, int row, int column) const;  // by its first
//   void put(std::int64_t item, int row, int column, Complex<Real> sum) const;

#pragma once

#include <cstdint>

#include "cuda/device.cuh"

namespace mdapy::cuda {

// Aligned so that one instruction reads it.
template <class Real>
struct alignas(2 * sizeof(Real)) Complex {
    Real x, y;
};

// The sums of a thread along rows and columns, and the terms of the sums in
// shared memory at once.
constexpr int kOwn = 4, kTerms = 8;

// The tiles of an n by n matrix: of tile by tile elements, side by side threads,
// so many along each of its sides.
struct Tiles {
    int side, tile, across;
    explicit Tiles(int n)
        : side(n <= 16 ? 4 : 8), tile(side * kOwn), across((n + tile - 1) / tile) {}
};

template <class Real, class Map>
__global__ void complex_products(Tiles tiles, int n, Map map) {
    extern __shared__ __align__(16) char shared[];  // (kTerms, tile) of A and of B
    const int side = tiles.side, across = tiles.across, size = tiles.tile;
    auto* left = reinterpret_cast<Complex<Real>*>(shared);
    Complex<Real>* right = left + kTerms * size;
    const std::int64_t item = blockIdx.x / (across * across);
    const int tile = static_cast<int>(blockIdx.x % (across * across));
    const int row = tile / across * size, column = tile % across * size;
    if (!map.wanted(item, row, column)) return;
    const Complex<Real>* a = map.left(item) + static_cast<std::int64_t>(row) * n;
    const Complex<Real>* b = map.right(item) + static_cast<std::int64_t>(column) * n;
    const int u = threadIdx.x % side, v = threadIdx.x / side;
    Real re[kOwn][kOwn], im[kOwn][kOwn];
    for (int i = 0; i < kOwn; ++i) {
        for (int j = 0; j < kOwn; ++j) re[i][j] = im[i][j] = Real(0);
    }
    for (int from = 0; from < n; from += kTerms) {
        // neighboring threads read neighboring terms of a row
        for (int s = 0; s < 2 * size * kTerms; s += side * side) {
            const int at = static_cast<int>(threadIdx.x) + s;
            const int p = at % kTerms, line = at / kTerms % size;
            const bool of_b = at >= size * kTerms;
            Complex<Real> value{Real(0), Real(0)};
            if (from + p < n && line < n - (of_b ? column : row)) {
                value = (of_b ? b : a)[static_cast<std::int64_t>(line) * n + from + p];
            }
            (of_b ? right : left)[p * size + line] = value;
        }
        MDAPY_SYNC_BLOCK();
        const int terms = n - from < kTerms ? n - from : kTerms;
        for (int p = 0; p < terms; ++p) {
            Complex<Real> f[kOwn], g[kOwn];
#pragma unroll
            for (int i = 0; i < kOwn; ++i) {
                f[i] = left[p * size + u + side * i];
                g[i] = right[p * size + v + side * i];
            }
#pragma unroll
            for (int i = 0; i < kOwn; ++i) {
#pragma unroll
                for (int j = 0; j < kOwn; ++j) {
                    re[i][j] += f[i].x * g[j].x - f[i].y * g[j].y;
                    im[i][j] += f[i].x * g[j].y + f[i].y * g[j].x;
                }
            }
        }
        MDAPY_SYNC_BLOCK();
    }
    for (int i = 0; i < kOwn; ++i) {
        const int m = row + u + side * i;
        for (int j = 0; j < kOwn; ++j) {
            const int c = column + v + side * j;
            if (m < n && c < n) map.put(item, m, c, {re[i][j], im[i][j]});
        }
    }
}

// The products of n by n matrices, of the items from 0 to count - 1.
template <class Real, class Map>
void launch_products(std::int64_t count, const Tiles& tiles, int n, const Map& map) {
    const std::int64_t grid = count * tiles.across * tiles.across;
    if (grid == 0) return;
    complex_products<Real><<<static_cast<unsigned>(grid), tiles.side * tiles.side,
                             2 * kTerms * tiles.tile * sizeof(Complex<Real>)>>>(tiles, n, map);
    MDAPY_LAUNCHED();
}

}  // namespace mdapy::cuda
