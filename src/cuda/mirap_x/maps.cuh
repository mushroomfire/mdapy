// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Linear maps of many columns of numbers (edges, or rows of the features of
// the atoms), forward and in reverse, by one of
//
//   TiledMaps   MDAPY's own products: in single precision those of
//               cuda/single_products.cuh (not on AMD GPUs, where they are not
//               measured), else those of cuda/products.cuh;
//   BlasMaps    a gemm with the arguments of BLAS: that of cuBLAS, opened by its
//               name when it is there, or the training's own.
//
// Both: forward(map, inputs, columns, x, ldx, y, ldy, add), y = map x with the
// first inputs of the map alone, and reverse(map, inputs, columns, gy, ldy, gx,
// ldx, add), gx = map^T gy; column q of x at x + q ldx. With add the result is
// added to what is there.

#pragma once

#include <cstdint>
#include <type_traits>

#include "cuda/mirap_x/blas.h"
#include "cuda/products.cuh"
#include "cuda/single_products.cuh"

namespace mdapy::cuda {

template <class T>
struct LinearMap {
    int in, out;
    const T* w;    // (out, in) row-major
    const T* w_t;  // (in, out) row-major
};

// The sums of a column, four neighboring rows at a time, in their place or
// added to what is there. The columns of ldc numbers, a multiple of four.
template <class T>
struct IntoColumns {
    T* c;
    std::int64_t ldc;
    bool add;
    struct Four {
        T* c;
        std::int64_t ldc;
        int count;
        bool add;
        __device__ void operator()(const T (&s)[4], std::int64_t column) const {
            T* p = c + column * ldc;
            T v[4] = {s[0], s[1], s[2], s[3]};
            if (add) {
                T was[4];
                get_four(p, count, was);
#pragma unroll
                for (int x = 0; x < 4; ++x) v[x] += was[x];
            }
            put_four(p, count, v);
        }
    };
    __device__ Four rows(std::int64_t i, int count) const { return {c + i, ldc, count, add}; }
};

template <class T>
struct TiledMaps {
    void forward(const LinearMap<T>& map, int inputs, std::int64_t columns, const T* x,
                 std::int64_t ldx, T* y, std::int64_t ldy, bool add) {
        multiply(map.out, columns, inputs, map.w_t, map.out, x, ldx, y, ldy, add);
    }
    void reverse(const LinearMap<T>& map, int inputs, std::int64_t columns, const T* gy,
                 std::int64_t ldy, T* gx, std::int64_t ldx, bool add) {
        multiply(inputs, columns, map.out, map.w, map.in, gy, ldy, gx, ldx, add);
    }

private:
    // c = a b of matrices by columns, c (rows, columns), of depth terms, or added to c
    void multiply(int rows, std::int64_t columns, int depth, const T* a, int lda, const T* b,
                  std::int64_t ldb, T* c, std::int64_t ldc, bool add) {
#if !defined(MDAPY_GPU_HIP)
        if constexpr (std::is_same_v<T, float>) {
            if (rows == 0) return;
            int device = 0, processors = 0;
            check(cudaGetDevice(&device), "cudaGetDevice");
            check(cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device),
                  "the multiprocessors");
            constexpr std::int64_t kMost = 64 * 65535;  // the columns of a launch
            for (std::int64_t j = 0; j < columns; j += kMost) {
                const int n = static_cast<int>(columns - j < kMost ? columns - j : kMost);
                const SingleProduct g{rows, n, depth, lda, ldb, ldc, 1, 0, 0, 0, 1, depth};
                launch_single<false, false>(
                    g, choose_single(rows, n, depth, 1, processors, 1).small, 1.0f,
                    add ? 1.0f : 0.0f, a, b + j * ldb, c + j * ldc, nullptr);
                MDAPY_LAUNCHED();
            }
            return;
        } else
#endif
            column_product(rows, lda, columns, depth, a, b, ldb, IntoColumns<T>{c, ldc, add});
    }
};

template <class T>
struct BlasMaps {
    BlasLibrary& blas;

    void gemm(int ta, int tb, int m, int n, int k, const T* a, int lda, const T* b, int ldb, T* c,
              int ldc, bool add) {
        const T one = 1, beta = add ? T(1) : T(0);
        const auto op = [&](int transposed) { return transposed ? blas.transposed : blas.none; };
        int status;
        if constexpr (std::is_same_v<T, float>) {
            status = blas.sgemm(blas.handle, op(ta), op(tb), m, n, k, &one, a, lda, b, ldb, &beta, c,
                                ldc);
        } else {
            status = blas.dgemm(blas.handle, op(ta), op(tb), m, n, k, &one, a, lda, b, ldb, &beta, c,
                                ldc);
        }
        if (blas.failed == 0) blas.failed = status;
    }
    void forward(const LinearMap<T>& map, int inputs, std::int64_t columns, const T* x,
                 std::int64_t ldx, T* y, std::int64_t ldy, bool add) {
        if (columns == 0) return;
        gemm(1, 0, map.out, static_cast<int>(columns), inputs, map.w, map.in, x,
             static_cast<int>(ldx), y, static_cast<int>(ldy), add);
    }
    void reverse(const LinearMap<T>& map, int inputs, std::int64_t columns, const T* gy,
                 std::int64_t ldy, T* gx, std::int64_t ldx, bool add) {
        if (columns == 0) return;
        gemm(0, 0, inputs, static_cast<int>(columns), map.out, map.w, map.in, gy,
             static_cast<int>(ldy), gx, static_cast<int>(ldx), add);
    }
};

}  // namespace mdapy::cuda
