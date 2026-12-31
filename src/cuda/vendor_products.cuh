// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The products of cuda/products.cuh by rocBLAS (through hipBLAS), on AMD GPUs
// where it is there: two to five times as fast as product_tiles on an MI250X,
// whose units multiply two floats at once and have matrix cores for double. The
// entries of A go through load, the sums through store, by kernels of their own
// before and after, so many rows at a time that the buffers between stay small
// (kVendorBytes).

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "cuda/mirap_x/blas.h"
#include "cuda/products.cuh"

namespace mdapy::cuda {

#if defined(MDAPY_GPU_HIP)

// The memory of the buffers of a product, and the least rows at a time.
constexpr std::int64_t kVendorBytes = std::int64_t{64} << 20, kVendorRows = 4096;

// The entries (columns, rows) of a, through load, into out of its own pitch.
template <class Real, class Load>
__global__ void product_loaded(std::int64_t rows, std::int64_t pitch, int columns, const Real* a,
                               std::int64_t pitch_out, Real* out, Load load) {
    const std::int64_t fours = (rows + 3) / 4;
    const std::int64_t t = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= fours * columns) return;
    const std::int64_t i = t % fours * 4, c = t / fours;
    const int count = rows - i < 4 ? static_cast<int>(rows - i) : 4;
    Real v[4];
    get_four(a + c * pitch + i, count, v);
#pragma unroll
    for (int x = 0; x < 4; ++x) v[x] = load(v[x]);
    put_four(out + c * pitch_out + i, count, v);
}

// The sums (columns, rows), those of the rows from first on, to the store.
template <class Real, class Store>
__global__ void product_stored(std::int64_t first, std::int64_t rows, std::int64_t pitch,
                               int columns, const Real* sums, Store store) {
    const std::int64_t fours = (rows + 3) / 4;
    const std::int64_t t = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= fours * columns) return;
    const std::int64_t i = t % fours * 4;
    const int c = static_cast<int>(t / fours);
    const int count = rows - i < 4 ? static_cast<int>(rows - i) : 4;
    Real v[4];
    get_four(sums + c * pitch + i, count, v);
    store.rows(first + i, count)(v, c);
}

// product of cuda/products.cuh by the library; room: a buffer of its own. The
// last bits of a row depend on how many rows rocBLAS multiplies at once: with
// block, a multiple of four, always as many, those past the last row of what the
// buffer held, so that they do not depend on the rows beside.
template <class Real, class Load, class Store>
void vendor_product(BlasLibrary& blas, std::int64_t rows, std::int64_t pitch, int columns, int depth,
                    const Real* a, const Real* b, Load load, Store store, Buffer<Real>& room,
                    std::int64_t block = 0) {
    if (rows == 0 || columns == 0) return;
    const bool plain = std::is_same_v<Load, Unchanged> && block == 0;
    const std::int64_t width = columns + (plain ? 0 : depth);
    // a multiple of four, the pitch of the buffers
    const std::int64_t held = kVendorBytes / (width * static_cast<std::int64_t>(sizeof(Real))) / 4 * 4;
    const std::int64_t most =
        block > 0 ? block : std::min(product_pitch(rows), std::max(held, kVendorRows));
    room.resize(static_cast<std::size_t>(most * width));
    Real *sums = room.data(), *loaded = sums + most * columns;
    const Real one = 1, zero = 0;
    for (std::int64_t first = 0; first < rows; first += most) {
        const std::int64_t n = std::min(rows - first, most);
        const Real* from = a + first;
        std::int64_t step = pitch;
        if (!plain) {
            product_loaded<Real><<<blocks((n + 3) / 4 * depth), kBlock>>>(n, pitch, depth, from,
                                                                         most, loaded, load);
            MDAPY_LAUNCHED();
            from = loaded;
            step = most;
        }
        int status;
        const int m = static_cast<int>(block > 0 ? block : n), lda = static_cast<int>(step), ldc = static_cast<int>(most);
        if constexpr (std::is_same_v<Real, float>) {
            status = blas.sgemm(blas.handle, blas.none, blas.transposed, m, columns, depth, &one,
                                from, lda, b, columns, &zero, sums, ldc);
        } else {
            status = blas.dgemm(blas.handle, blas.none, blas.transposed, m, columns, depth, &one,
                                from, lda, b, columns, &zero, sums, ldc);
        }
        if (status != 0) {
            throw std::runtime_error("a matrix product of hipBLAS failed, status " +
                                     std::to_string(status));
        }
        product_stored<Real><<<blocks((n + 3) / 4 * columns), kBlock>>>(first, n, most, columns,
                                                                       sums, store);
        MDAPY_LAUNCHED();
    }
}

#endif

// The library for the products, or null: on AMD GPUs alone, and none with
// MDAPY_MIRAP_BLAS=0 in the environment.
inline std::unique_ptr<BlasLibrary> find_product_library() {
#if defined(MDAPY_GPU_HIP)
    const char* asked = std::getenv("MDAPY_MIRAP_BLAS");
    if (asked == nullptr || std::string(asked) != "0") return find_blas();
#endif
    return nullptr;
}

}  // namespace mdapy::cuda
