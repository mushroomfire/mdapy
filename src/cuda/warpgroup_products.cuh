// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The products of tensor_products.cuh by the groups of four warps of NVIDIA
// GPUs of compute capability 9.0 (wgmma, code of sm_90a): four times the work of
// mma.sync for each instruction, the second factor read from shared memory by
// the tensor cores themselves.
//
// B is therefore given as its two TF32 matrices, split once (split_weights), in
// the order in which they lie in shared memory: for each tile of columns and
// each stage of depths four depths of a column, 16 bytes, side by side over the
// columns (PTX, matrices without swizzle), so that one bulk copy fetches a
// stage. A is read into registers and split there, the next stage while the
// cores multiply this one.

#pragma once

#include <cstdint>
#include <map>

#include "cuda/device.cuh"
#include "cuda/products.cuh"
#include "cuda/tensor_products.cuh"

namespace mdapy::cuda {

#if !defined(MDAPY_GPU_HIP)

// The blocks: 128 rows by 128 columns, two groups of four warps with 64 rows
// each, 32 depths a stage.
struct WarpgroupShape {
    static constexpr int bm = 128, bn = 128, bk = 32, stages = 4, threads = 256;
    static constexpr int pa = bm + 8;                                // the depths of A in other banks
    // for the bits lost, see TensorTiles: 1.5e-7 of the sum of a stage
    static constexpr float even = 1.0f + 0x1p-23f, odd = 1.0f + 0x1p-22f;
    static constexpr int weights = 2 * bk * bn, stage = weights + bk * pa;  // numbers
    static constexpr int sums = stages * stage * static_cast<int>(sizeof(float));
    static constexpr int bytes = sums + stages * 8;  // and a barrier for each stage
    static_assert(stages * stage >= bm * bn, "the sums fit the stages");
    // the numbers of the weights of a product
    static std::int64_t split(int columns, int depth) {
        return static_cast<std::int64_t>((columns + bn - 1) / bn) * ((depth + bk - 1) / bk) * weights;
    }
};

// b (depth, columns) as its two TF32 matrices for warpgroup_tiles, zeros past its ends.
__global__ static void split_weights(const float* b, int columns, int depth, float* out) {
    using F = WarpgroupShape;
    const int stages = (depth + F::bk - 1) / F::bk, tiles = (columns + F::bn - 1) / F::bn;
    const std::int64_t count = static_cast<std::int64_t>(tiles) * stages * F::bk * F::bn;
    for (std::int64_t e = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; e < count;
         e += gridDim.x * static_cast<std::int64_t>(blockDim.x)) {
        const int in = static_cast<int>(e % (F::bk * F::bn));
        const std::int64_t stage = e / (F::bk * F::bn);
        const int c = static_cast<int>(stage / stages) * F::bn + in / 4 % F::bn;
        const int k = static_cast<int>(stage % stages) * F::bk + in / (4 * F::bn) * 4 + in % 4;
        const float x =
            k < depth && c < columns ? b[static_cast<std::int64_t>(k) * columns + c] : 0.0f;
        const float near = __uint_as_float(tensor_round(x));
        out[stage * F::weights + in] = near;
        out[stage * F::weights + F::bk * F::bn + in] = __uint_as_float(tensor_round(x - near));
    }
}

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define MDAPY_WGMMA_SUMS                                                                         \
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, " \
    "%20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, "  \
    "%38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, "  \
    "%56, %57, %58, %59, %60, %61, %62, %63}, "
#define MDAPY_FOUR(v) "+f"(d[v][0]), "+f"(d[v][1]), "+f"(d[v][2]), "+f"(d[v][3])
// d = a b (First) or d + a b of 64 x 8 by 8 x 128 by four warps: warp w holds the
// rows 16 w on, as tensor_mma; b the matrix in shared memory of a descriptor.
template <bool First>
__device__ __forceinline__ void warpgroup_mma(float (&d)[16][4], const unsigned (&a)[4],
                                              std::uint64_t b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n128k8.f32.tf32.tf32 " MDAPY_WGMMA_SUMS
        "{%64, %65, %66, %67}, %68, %69, 1, 1;\n"
        : MDAPY_FOUR(0), MDAPY_FOUR(1), MDAPY_FOUR(2), MDAPY_FOUR(3), MDAPY_FOUR(4), MDAPY_FOUR(5),
          MDAPY_FOUR(6), MDAPY_FOUR(7), MDAPY_FOUR(8), MDAPY_FOUR(9), MDAPY_FOUR(10), MDAPY_FOUR(11),
          MDAPY_FOUR(12), MDAPY_FOUR(13), MDAPY_FOUR(14), MDAPY_FOUR(15)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "n"(First ? 0 : 1));
}
#undef MDAPY_FOUR
#undef MDAPY_WGMMA_SUMS

// Bytes (whole pieces of 16) from memory into shared memory, counted by the barrier.
__device__ __forceinline__ void bulk_copy(void* to, const void* from, int bytes, std::uint64_t* barrier) {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
        ::"r"(static_cast<unsigned>(__cvta_generic_to_shared(to))), "l"(from), "r"(bytes),
        "r"(static_cast<unsigned>(__cvta_generic_to_shared(barrier)))
        : "memory");
}
// A barrier whose phase ends when one thread and the bytes it announced have arrived.
__device__ __forceinline__ void barrier_start(std::uint64_t* barrier) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(
                     static_cast<unsigned>(__cvta_generic_to_shared(barrier)))
                 : "memory");
}
__device__ __forceinline__ void barrier_expect(std::uint64_t* barrier, int bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(
                     static_cast<unsigned>(__cvta_generic_to_shared(barrier))),
                 "r"(bytes)
                 : "memory");
}
__device__ __forceinline__ void barrier_wait(std::uint64_t* barrier, int phase) {
    const auto address = static_cast<unsigned>(__cvta_generic_to_shared(barrier));
    int done;
    do {
        asm volatile(
            "{\n.reg .pred p;\n"
            "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
            "selp.b32 %0, 1, 0, p;\n}\n"
            : "=r"(done)
            : "r"(address), "r"(phase)
            : "memory");
    } while (done == 0);
}
#endif

template <class Store>
__global__ void __launch_bounds__(WarpgroupShape::threads, 1)
    warpgroup_tiles(std::int64_t rows, std::int64_t pitch, int columns, int depth, const float* a,
                    const float* weights, Store store, int column_tiles) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    using F = WarpgroupShape;
    const int stages_b = (depth + F::bk - 1) / F::bk;  // of the weights
    int from = 0;
    if constexpr (std::is_same_v<Store, IntoParts<float>>) {
        from = static_cast<int>(blockIdx.y) * store.slice;
        a += from * pitch;
        depth = depth - from < store.slice ? depth - from : store.slice;
    }
    constexpr int kBM = F::bm, kBN = F::bn, kBK = F::bk, kStages = F::stages, kThreads = F::threads;
    extern __shared__ __align__(16) float shared[];
    const auto bs = [&](int stage) { return shared + stage * F::stage; };
    const auto as = [&](int stage) { return shared + stage * F::stage + F::weights; };
    auto* const barriers = reinterpret_cast<std::uint64_t*>(reinterpret_cast<char*>(shared) + F::sums);
    const int tid = static_cast<int>(threadIdx.x), lane = tid % 32, warp = tid / 32;
    const int gi = lane / 4, ti = lane % 4, wm = warp * 16;
    const std::int64_t row0 = static_cast<std::int64_t>(blockIdx.x / column_tiles) * kBM;
    const int column_tile = static_cast<int>(blockIdx.x % column_tiles), column0 = column_tile * kBN;
    const int chunks = (depth + kBK - 1) / kBK;

    // A stage: the weights in one bulk copy, A four rows of a depth at a time by all
    // the threads (many short bulk copies are slower), zeros past its ends.
    const float* const own =
        weights + (static_cast<std::int64_t>(column_tile) * stages_b + from / kBK) * F::weights;
    constexpr int kFours = kBM / 4, kCopies = kFours * kBK / kThreads, kStep = kThreads / kFours;
    const int ua = tid % kFours * 4, ka = tid / kFours;
    const float* const from_a = a + (row0 + ua < rows ? row0 + ua : 0);
    const auto load = [&](int chunk) {
        if (chunk < chunks) {
            const int stage = chunk % kStages;
            if (tid == 0) {
                barrier_expect(barriers + stage, F::weights * 4);
                bulk_copy(bs(stage), own + static_cast<std::int64_t>(chunk) * F::weights, F::weights * 4,
                          barriers + stage);
            }
#pragma unroll
            for (int q = 0; q < kCopies; ++q) {
                const int k = ka + q * kStep;
                const bool in = row0 + ua < rows && chunk * kBK + k < depth;
                tensor_copy<16>(as(stage) + k * F::pa + ua, in ? from_a + (chunk * kBK + k) * pitch : a,
                                in ? 16 : 0);
            }
        }
        tensor_commit();
    };
    const auto split = [&](int chunk, unsigned(&near)[kBK / 8][4], unsigned(&left)[kBK / 8][4]) {
        const float* s = as(chunk % kStages) + wm + gi;
#pragma unroll
        for (int k = 0; k < kBK / 8; ++k) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float x = s[(8 * k + ti + e / 2 * 4) * F::pa + e % 2 * 8];
                near[k][e] = tensor_round(x);
                left[k][e] = tensor_round(x - __uint_as_float(near[k][e]));
            }
        }
    };
    const auto descriptor = [&](int stage, int part, int k) {
        const auto start = static_cast<std::uint64_t>(
            __cvta_generic_to_shared(bs(stage) + (part * kBK + k * 8) * kBN));
        const auto field = [](std::uint64_t x) { return (x & 0x3FFFF) >> 4; };
        return field(start) | field(kBN * 16) << 16 | field(8 * 16) << 32;
    };

    float total[16][4], sum[16][4];
#pragma unroll
    for (int v = 0; v < 16; ++v) {
#pragma unroll
        for (int e = 0; e < 4; ++e) total[v][e] = sum[v][e] = 0.0f;
    }
    unsigned near[2][kBK / 8][4], left[2][kBK / 8][4];
    if (tid < kStages) barrier_start(barriers + tid);
    __syncthreads();
#pragma unroll
    for (int s = 0; s < kStages; ++s) load(s);
    const auto weights_in = [&](int chunk) {
        barrier_wait(barriers + chunk % kStages, chunk / kStages & 1);
    };
    tensor_wait<kStages - 1>();
    __syncthreads();
    weights_in(0);
    split(0, near[0], left[0]);
    const auto step = [&](int chunk, int here) {
        const int stage = chunk % kStages;
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
        for (int k = 0; k < kBK / 8; ++k) {
            const std::uint64_t b0 = descriptor(stage, 0, k), b1 = descriptor(stage, 1, k);
            if (k == 0) {
                warpgroup_mma<true>(sum, left[here][k], b0);
            } else {
                warpgroup_mma<false>(sum, left[here][k], b0);
            }
            warpgroup_mma<false>(sum, near[here][k], b1);
            warpgroup_mma<false>(sum, near[here][k], b0);
        }
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
        // the next stage meanwhile
        if (chunk + 1 < chunks) {
            tensor_wait<kStages - 2>();
            __syncthreads();
            weights_in(chunk + 1);
            split(chunk + 1, near[1 - here], left[1 - here]);
        }
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
#pragma unroll
        for (int v = 0; v < 16; ++v) {
#pragma unroll
            for (int e = 0; e < 4; ++e) total[v][e] = fmaf(sum[v][e], here == 0 ? F::even : F::odd, total[v][e]);
        }
        // both groups are done with the stage
        __syncthreads();
        load(chunk + kStages);
    };
    for (int chunk = 0; chunk < chunks; chunk += 2) {
        step(chunk, 0);
        if (chunk + 1 < chunks) step(chunk + 1, 1);
    }
#pragma unroll
    for (int v = 0; v < 16; ++v) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            shared[(8 * v + 2 * ti + e % 2) * kBM + wm + e / 2 * 8 + gi] = total[v][e];
        }
    }
    __syncthreads();
    // four neighboring rows of a column at a time
    const std::int64_t i = row0 + ua;
    if (i >= rows) return;
    const auto four = store.rows(i, rows - i < 4 ? static_cast<int>(rows - i) : 4);
#pragma unroll
    for (int q = 0; q < kBN / kStep; ++q) {
        const int c = ka + q * kStep;
        if (column0 + c >= columns) break;
        float s[4];
        product_four(shared + c * kBM + ua, s);
        four(s, column0 + c);
    }
#endif
}

// Its static shared memory tells code of sm_90a, asked for and never launched.
__global__ static void warpgroup_built(float* out) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    __shared__ float there[4];
    there[threadIdx.x % 4] = 1.0f;
    out[0] = there[blockIdx.x % 4];
#else
    (void)out;
#endif
}

// Whether a product of rows rows takes warpgroup_tiles: few leave most of the
// processors of the device idle, whose smaller blocks of tensor_tiles share
// them out better (on a GH200 the two are equal at 1000 atoms of L).
inline bool warpgroup_products(std::int64_t rows) {
    static const bool there = [] {
        cudaFuncAttributes built{};
        MDAPY_CUDA(cudaFuncGetAttributes(&built, warpgroup_built));
        return built.sharedSizeBytes >= 16;
    }();
    return there && rows >= 1000;
}

// The weights of products in the form of warpgroup_tiles, split when they are
// first asked for; by their place in memory, where they have to stay as they are.
class SplitWeights {
public:
    const float* of(const float* b, int columns, int depth) {
        Buffer<float>& own = split_[b];
        if (own.size() == 0) {
            const std::int64_t count = WarpgroupShape::split(columns, depth);
            own.resize(static_cast<std::size_t>(count));
            split_weights<<<blocks(count / 2), kBlock>>>(b, columns, depth, own.data());
            MDAPY_LAUNCHED();
        }
        return own.data();
    }

private:
    std::map<const float*, Buffer<float>> split_;
};

// tensor_product by warpgroup_tiles; for more than 64 columns, as the tiles of
// tensor_tiles are half as wide.
template <class Store>
void warpgroup_product(std::int64_t rows, std::int64_t pitch, int columns, int depth, const float* a,
                       const float* b, Store store, Buffer<float>* parts, SplitWeights* weights) {
    if (rows == 0 || columns == 0) return;
    using F = WarpgroupShape;
    const int column_tiles = (columns + F::bn - 1) / F::bn;
    const std::int64_t tiles = (rows + F::bm - 1) / F::bm * column_tiles;
    const float* const split = weights->of(b, columns, depth);
    in_slices(rows, columns, depth, F::bk, product_slices(tiles, depth), store, parts,
              [&](int slices, auto to) {
                  using To = decltype(to);
                  static const bool asked = [] {
                      MDAPY_CUDA(cudaFuncSetAttribute(warpgroup_tiles<To>,
                                                      cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                      F::bytes));
                      return true;
                  }();
                  static_cast<void>(asked);
                  warpgroup_tiles<<<dim3(static_cast<unsigned>(tiles), static_cast<unsigned>(slices)),
                                    F::threads, F::bytes>>>(rows, pitch, columns, depth, a, split, to,
                                                            column_tiles);
                  MDAPY_LAUNCHED();
              });
}

#endif  // MDAPY_GPU_HIP

}  // namespace mdapy::cuda
