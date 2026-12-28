// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The products of products.cuh in single precision on the tensor cores of
// NVIDIA GPUs from compute capability 8.0 (mma.sync): C = A B with the same
// storage and the same stores.
//
// The tensor cores multiply numbers of 11 significant bits (TF32). Each entry
// is the sum of two of them, x = xb + xs, xb the nearest one to x and xs that
// to the rest, and of the product three terms are kept, as bb + ab bs + ab bb;
// the fourth is below the rounding of single precision. The cores truncate
// their sums, so that errors of a long sum would add up: the terms of kSum
// depths are summed from zero and added to the sums in registers of single
// precision, which round to nearest. Each of these partial sums has lost bits
// of one sign, 9e-8 of itself on average for 16 depths, which would show in
// the energy: they are added times 1 + 2^-23, by the same instruction.
//
// A block holds BM rows by BN columns of the result, its warps WM by WN each
// as products of 16 x 8 x 8, from BK terms at a time in shared memory in Stages
// stages, filled by asynchronous copies. The rows of both matrices in shared
// memory are eight numbers longer than the tile: the four depths that a warp
// reads at once lie in different banks. The sums go through shared memory to
// the stores, which take four neighboring rows of a column.

#pragma once

#include <cstdint>

#include "cuda/device.cuh"
#include "cuda/products.cuh"

namespace mdapy::cuda {

#if !defined(MDAPY_GPU_HIP)

// Sum: the depths between two additions to the sums of single precision; Per:
// the blocks a multiprocessor is to hold at once, which bounds the registers.
template <int BM, int BN, int BK, int Stages, int WM, int WN, int Sum, int Per>
struct TensorTiles {
    static constexpr int bm = BM, bn = BN, bk = BK, stages = Stages, wm = WM, wn = WN, sum = Sum,
                         per = Per;
    static constexpr int threads = (BM / WM) * (BN / WN) * 32;
    static constexpr int pad = 8;
    static constexpr float factor = 1.0f + 0x1p-23f;
    static_assert(WM % 16 == 0 && WN % 8 == 0 && BK % 8 == 0 && Sum % BK == 0,
                  "the warps hold whole products of 16 x 8 x 8");
    static_assert(BM * BK / 4 % threads == 0 && BN * BK / 4 % threads == 0,
                  "the copies share the threads evenly");
    // the numbers of the shared memory
    static constexpr int shared = Stages * BK * (BM + pad + BN + pad);
    static_assert(shared >= BM * BN, "the sums fit the stages");
};
using TensorShape = TensorTiles<128, 64, 16, 4, 64, 32, 16, 3>;

// From memory into shared memory, Bytes (4 or 16) or, where in is 0, zeros.
template <int Bytes>
__device__ __forceinline__ void tensor_copy(float* to, const float* from, unsigned in) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(to));
    if constexpr (Bytes == 16) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(address), "l"(from), "r"(in));
    } else {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(address), "l"(from), "r"(in));
    }
#else
    (void)to, (void)from, (void)in;
#endif
}
__device__ __forceinline__ void tensor_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
template <int Pending>
__device__ __forceinline__ void tensor_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" ::"n"(Pending) : "memory");
#endif
}

// The nearest TF32 number, ties away from zero: the bits of a single one whose
// last 13 are zeros (cvt.rna.tf32.f32, which is slower).
__device__ __forceinline__ unsigned tensor_round(float x) {
    return (__float_as_uint(x) + 0x1000u) & 0xffffe000u;
}

// d = a b + c of 16 x 8 by 8 x 8 by the warp (PTX, fragments of mma.m16n8k8):
// lane 4 g + t holds a[g, t], a[g + 8, t], a[g, t + 4], a[g + 8, t + 4],
// b[t, g], b[t + 4, g] and d[g, 2 t], d[g, 2 t + 1], d[g + 8, 2 t], d[g + 8, 2 t + 1].
__device__ __forceinline__ void tensor_mma(float (&d)[4], const unsigned (&a)[4],
                                           const unsigned (&b)[2], const float* c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
        "{%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]),
          "f"(c[2]), "f"(c[3]));
#else
    (void)d, (void)a, (void)b, (void)c;
#endif
}

template <class F, class Store>
__global__ void __launch_bounds__(F::threads, F::per)
    tensor_tiles(std::int64_t rows, std::int64_t pitch, int columns, int depth, const float* a,
                 const float* b, Store store, int column_tiles) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (std::is_same_v<Store, IntoParts<float>>) {
        const int from = static_cast<int>(blockIdx.y) * store.slice;
        a += from * pitch;
        b += static_cast<std::int64_t>(from) * columns;
        depth = depth - from < store.slice ? depth - from : store.slice;
    }
    constexpr int kBM = F::bm, kBN = F::bn, kBK = F::bk, kStages = F::stages, kThreads = F::threads;
    constexpr int kPA = kBM + F::pad, kPB = kBN + F::pad;
    constexpr int kAM = F::wm / 16, kAN = F::wn / 8;
    extern __shared__ __align__(16) float shared[];
    const auto as = [&](int stage) { return shared + stage * kBK * (kPA + kPB); };
    const auto bs = [&](int stage) { return shared + stage * kBK * (kPA + kPB) + kBK * kPA; };

    const int tid = static_cast<int>(threadIdx.x), lane = tid % 32, warp = tid / 32;
    const int gi = lane / 4, ti = lane % 4;
    const int wm = warp % (kBM / F::wm) * F::wm, wn = warp / (kBM / F::wm) * F::wn;
    const std::int64_t row0 = static_cast<std::int64_t>(blockIdx.x / column_tiles) * kBM;
    const int column0 = static_cast<int>(blockIdx.x % column_tiles) * kBN;

    // Copy q of a thread: four rows (columns) of the depth at + q * step.
    constexpr int kFoursA = kBM / 4, kFoursB = kBN / 4;
    constexpr int kCopiesA = kFoursA * kBK / kThreads, kCopiesB = kFoursB * kBK / kThreads;
    constexpr int kStepA = kThreads / kFoursA, kStepB = kThreads / kFoursB;
    const int ua = tid % kFoursA * 4, ka = tid / kFoursA, ub = tid % kFoursB * 4, kb = tid / kFoursB;
    const bool a_in = row0 + ua < rows, b_in = column0 + ub < columns;
    const float* from_a = a + (a_in ? row0 + ua : 0);
    const float* from_b = b + (b_in ? column0 + ub : 0);
    // the rows of B start on 16 bytes
    const bool aligned = columns % 4 == 0 && reinterpret_cast<std::uintptr_t>(b) % 16 == 0;
    const auto load = [&](int stage, int k0) {
#pragma unroll
        for (int q = 0; q < kCopiesA; ++q) {
            const int k = ka + q * kStepA;
            const bool in = a_in && k0 + k < depth;
            tensor_copy<16>(as(stage) + k * kPA + ua, in ? from_a + (k0 + k) * pitch : a, in ? 16 : 0);
        }
#pragma unroll
        for (int q = 0; q < kCopiesB; ++q) {
            const int k = kb + q * kStepB;
            const bool in = b_in && k0 + k < depth;
            const float* p = in ? from_b + static_cast<std::int64_t>(k0 + k) * columns : b;
            float* to = bs(stage) + k * kPB + ub;
            if (aligned) {
                tensor_copy<16>(to, p, in ? 16 : 0);
            } else {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const bool there = in && column0 + ub + e < columns;
                    tensor_copy<4>(to + e, there ? p + e : b, there ? 4 : 0);
                }
            }
        }
    };

    float total[kAM][kAN][4], sum[kAM][kAN][4];
#pragma unroll
    for (int h = 0; h < kAM; ++h) {
#pragma unroll
        for (int v = 0; v < kAN; ++v) {
#pragma unroll
            for (int e = 0; e < 4; ++e) total[h][v][e] = sum[h][v][e] = 0.0f;
        }
    }
    const float zeros[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const auto add = [&] {
#pragma unroll
        for (int h = 0; h < kAM; ++h) {
#pragma unroll
            for (int v = 0; v < kAN; ++v) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    total[h][v][e] = fmaf(sum[h][v][e], F::factor, total[h][v][e]);
                    if (F::sum != kBK) sum[h][v][e] = 0.0f;
                }
            }
        }
    };
    const int chunks = (depth + kBK - 1) / kBK;
#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
        if (s < chunks) load(s, s * kBK);
        tensor_commit();
    }
    for (int chunk = 0; chunk < chunks; ++chunk) {
        tensor_wait<kStages - 2>();
        __syncthreads();
        const int next = chunk + kStages - 1;
        if (next < chunks) load(next % kStages, next * kBK);
        tensor_commit();
        const float* sa = as(chunk % kStages) + wm + gi;
        const float* sb = bs(chunk % kStages) + wn + gi;
#pragma unroll
        for (int k = 0; k < kBK; k += 8) {
            unsigned ab[kAM][4], ar[kAM][4], bb[kAN][2], br[kAN][2];
#pragma unroll
            for (int h = 0; h < kAM; ++h) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float x = sa[(k + ti + e / 2 * 4) * kPA + 16 * h + e % 2 * 8];
                    ab[h][e] = tensor_round(x);
                    ar[h][e] = tensor_round(x - __uint_as_float(ab[h][e]));
                }
            }
#pragma unroll
            for (int v = 0; v < kAN; ++v) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const float x = sb[(k + ti + e * 4) * kPB + 8 * v];
                    bb[v][e] = tensor_round(x);
                    br[v][e] = tensor_round(x - __uint_as_float(bb[v][e]));
                }
            }
            // every sum once in each pass: a product does not wait for the one before it
#pragma unroll
            for (int pass = 0; pass < 3; ++pass) {
#pragma unroll
                for (int h = 0; h < kAM; ++h) {
#pragma unroll
                    for (int v = 0; v < kAN; ++v) {
                        const bool from_zero = k == 0 && pass == 0 && F::sum == kBK;
                        tensor_mma(sum[h][v], pass == 0 ? ar[h] : ab[h], pass == 1 ? br[v] : bb[v],
                                   from_zero ? zeros : sum[h][v]);
                    }
                }
            }
        }
        if ((chunk + 1) % (F::sum / kBK) == 0) add();
    }
    if (F::sum != kBK) add();
    tensor_wait<0>();
    __syncthreads();
#pragma unroll
    for (int h = 0; h < kAM; ++h) {
#pragma unroll
        for (int v = 0; v < kAN; ++v) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                shared[(wn + 8 * v + 2 * ti + e % 2) * kBM + wm + 16 * h + e / 2 * 8 + gi] = total[h][v][e];
            }
        }
    }
    __syncthreads();
    // four neighboring rows of a column at a time
    const std::int64_t i = row0 + ua;
    if (i >= rows) return;
    const auto four = store.rows(i, rows - i < 4 ? static_cast<int>(rows - i) : 4);
#pragma unroll
    for (int q = 0; q < kBN / kStepA; ++q) {
        const int c = ka + q * kStepA;
        if (column0 + c >= columns) break;
        float s[4];
        product_four(shared + c * kBM + ua, s);
        four(s, column0 + c);
    }
#endif
}

// Asked for the capability this file was compiled for, never launched.
__global__ static void tensor_built() {}

// Whether products run on the tensor cores: the device and the kernels of this
// build for it are of compute capability 8.0 or later. product_tiles is not
// compiled for these (products.cuh).
inline bool tensor_products() {
    static const bool there = [] {
        cudaFuncAttributes built{};
        MDAPY_CUDA(cudaFuncGetAttributes(&built, tensor_built));
        return built.ptxVersion >= 80;
    }();
    return there;
}

// The kernel for the product of slices blocks for each tile.
template <class F, class Store>
void launch_tensor(std::int64_t tiles, int slices, std::int64_t rows, std::int64_t pitch, int columns,
                   int depth, const float* a, const float* b, Store store, int column_tiles) {
    constexpr int kBytes = F::shared * static_cast<int>(sizeof(float));
    // above 48 KB a kernel has to ask for its shared memory
    if constexpr (kBytes > 49152) {
        static const bool asked = [] {
            MDAPY_CUDA(cudaFuncSetAttribute(tensor_tiles<F, Store>,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize, kBytes));
            return true;
        }();
        static_cast<void>(asked);
    }
    tensor_tiles<F>
        <<<dim3(static_cast<unsigned>(tiles), static_cast<unsigned>(slices)), F::threads, kBytes>>>(
            rows, pitch, columns, depth, a, b, store, column_tiles);
    MDAPY_LAUNCHED();
}

// A product in slices of its depth, multiples of `whole`, for few rows: launch
// (slices, store) computes them all, into parts summed by product_parts, or the
// product in one go into its store.
template <class Store, class Launch>
void in_slices(std::int64_t rows, int columns, int depth, int whole, int slices, Store store,
               Buffer<float>* parts, Launch&& launch) {
    if (slices == 1) {
        launch(1, store);
        return;
    }
    const int slice = ((depth + slices - 1) / slices + whole - 1) / whole * whole;
    const int count = (depth + slice - 1) / slice;
    const std::int64_t pitch = product_pitch(rows);
    parts->resize(static_cast<std::size_t>(count * columns * pitch));
    launch(count, IntoParts<float>{parts->data(), pitch, columns, slice});
    product_parts<float><<<blocks((rows + 3) / 4 * columns), kBlock>>>(rows, pitch, columns, count,
                                                                       parts->data(), store);
    MDAPY_LAUNCHED();
}

// product of products.cuh.
template <class Store>
void tensor_product(std::int64_t rows, std::int64_t pitch, int columns, int depth, const float* a,
                    const float* b, Store store, Buffer<float>* parts) {
    if (rows == 0 || columns == 0) return;
    using F = TensorShape;
    const int column_tiles = (columns + F::bn - 1) / F::bn;
    const std::int64_t tiles = (rows + F::bm - 1) / F::bm * column_tiles;
    in_slices(rows, columns, depth, F::sum, product_slices(tiles, depth), store, parts,
              [&](int slices, auto to) {
                  launch_tensor<F>(tiles, slices, rows, pitch, columns, depth, a, b, to, column_tiles);
              });
}

#endif  // MDAPY_GPU_HIP

}  // namespace mdapy::cuda
