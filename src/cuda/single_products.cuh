// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Products of matrices of single precision stored by columns, as sgemm: c =
// alpha op(a) op(b) + beta c, c (m, n), op(a) (m, k), op(b) (k, n); those of
// the training and the DFT (dft/blas/blas.cu) and of MIRAP-X (mirap_x/maps.cuh).
//
// A block of 16 x 16 threads holds 16 MM x 16 MN values of the result, each
// thread MM x MN of them in registers: four neighboring rows (columns) and, in
// the large blocks, the four 64 further on. It reads them from shared memory
// four at a time, and the block of the last rows (columns) sums only the fours
// that hold some. The terms of the sums come Depth at a time through two
// buffers in shared memory: while one is summed, the terms after it wait in
// registers and go to the other, so that the sums hide the wait for the
// matrices. Four values of a matrix are one read where its columns start on 16
// bytes, four otherwise; values outside the matrices are zeros and not read.

#pragma once

#include <cstdint>
#include <type_traits>

#include "cuda/portable.cuh"

namespace mdapy::cuda {

struct SingleProduct {
    int m, n, k;
    long long lda, ldb, ldc;
    // products of a batch: from each to the next
    int batch;
    long long stride_a, stride_b, stride_c;
    // more than one: the terms are cut into segments of length, whose sums go
    // to partial, segment z to z m n, (m, n) without gaps, for the caller to add
    int segments, length;
};

template <int MM, int MN, int Depth>
struct SingleTiles {
    static constexpr int mm = MM, mn = MN, depth = Depth, tm = 16 * MM, tn = 16 * MN;
};
using LargeSingle = SingleTiles<8, 8, 8>;
using SmallSingle = SingleTiles<4, 4, 16>;
constexpr int kSingleThreads = 256;
constexpr int kSingleBlocks = 2;  // of a multiprocessor at once: at most 128 registers a thread

__device__ __forceinline__ float4 single_four(const float* p) { return *reinterpret_cast<const float4*>(p); }

// The part of one of the matrices that a thread reads for a chunk, of a tile
// of Side rows (columns) of the result by Depth terms. Along: the terms follow
// each other in memory (op(a) transposed, op(b) not), else the rows (columns).
template <int Side, int Depth, bool Along>
struct SingleReader {
    static constexpr int loads = Side * Depth / (4 * kSingleThreads);
    static constexpr int line = (Along ? Depth : Side) / 4;  // the loads along the matrix's columns
    static constexpr int apart = kSingleThreads / line;      // the columns between two loads of a thread
    static constexpr int pitch = Side;
    static_assert(loads >= 1 && loads * 4 * kSingleThreads == Side * Depth && kSingleThreads % line == 0,
                  "the threads read whole chunks, evenly");
    const float* from;       // the thread's first load of the chunk read next
    long long next, between;  // from it to that of the chunk after, and to the thread's next load
    unsigned along, across;  // the place of the first load in the tile, in values and in columns
    unsigned base, rows;     // the first row of the tile, and the rows of the result
    bool inside;  // the loads are whole in a chunk whose terms all are in the sum
    bool aligned;

    __device__ __forceinline__ SingleReader(const float* matrix, long long ld, unsigned tid, unsigned base,
                                            unsigned rows, unsigned first, bool aligned)
        : next(Along ? Depth : Depth * ld), between(apart * ld), along(4 * (tid % line)), across(tid / line),
          base(base), rows(rows), aligned(aligned) {
        from = matrix + (Along ? first + along + (base + across) * ld : base + along + (first + across) * ld);
        inside = base + (Along ? across + (loads - 1) * apart : along + 3) < rows;
    }
    // the chunk of terms from t0 on, of those before last; whole: all of them are
    __device__ __forceinline__ void read(float4 (&out)[loads], unsigned t0, unsigned last, bool whole) {
        const float* p = from;
        from += next;
        if (inside && whole) {
#pragma unroll
            for (int q = 0; q < loads; ++q, p += between) {
                if (aligned)
                    out[q] = single_four(p);
                else
                    out[q] = make_float4(p[0], p[1], p[2], p[3]);
            }
            return;
        }
#pragma unroll
        for (int q = 0; q < loads; ++q, p += between) {
            // the values of the load that are in the matrix: its first count
            const unsigned column = across + q * apart;
            const unsigned at = Along ? t0 + along : base + along, end = Along ? last : rows;
            const bool in = Along ? base + column < rows : t0 + column < last;
            const unsigned count = !in || at >= end ? 0 : end - at;
            out[q].x = count > 0 ? p[0] : 0.0f;
            out[q].y = count > 1 ? p[1] : 0.0f;
            out[q].z = count > 2 ? p[2] : 0.0f;
            out[q].w = count > 3 ? p[3] : 0.0f;
        }
    }
    __device__ __forceinline__ void keep(float* buffer, const float4 (&value)[loads]) const {
#pragma unroll
        for (int q = 0; q < loads; ++q) {
            const unsigned column = across + q * apart;
            if constexpr (Along) {
                float* to = buffer + along * pitch + column;
                to[0] = value[q].x;
                to[pitch] = value[q].y;
                to[2 * pitch] = value[q].z;
                to[3 * pitch] = value[q].w;
            } else {
                *reinterpret_cast<float4*>(buffer + column * pitch + along) = value[q];
            }
        }
    }
};

// aligned: whether the columns of a (1), of b (2) and of the result (4) start on
// 16 bytes; swap: the tiles of the rows are the second index of the grid.
template <bool TransA, bool TransB, class F>
#if defined(MDAPY_GPU_HIP)
__global__ void __launch_bounds__(kSingleThreads)
#else
__global__ void __launch_bounds__(kSingleThreads, kSingleBlocks)
#endif
    single_kernel(const SingleProduct g, const float alpha, const float beta, const float* __restrict__ a,
                  const float* __restrict__ b, float* c, float* partial, const int aligned, const bool swap) {
    constexpr int kMM = F::mm, kMN = F::mn, kDepth = F::depth, kTM = F::tm, kTN = F::tn;
    using ReaderA = SingleReader<kTM, kDepth, TransA>;
    using ReaderB = SingleReader<kTN, kDepth, !TransB>;
    constexpr int kPM = ReaderA::pitch, kPN = ReaderB::pitch;
    __shared__ __align__(16) float as[2][kDepth * kPM];
    __shared__ __align__(16) float bs[2][kDepth * kPN];
    const unsigned tid = threadIdx.x, ty = tid % 16, tx = tid / 16, z = blockIdx.z;
    const unsigned i0 = (swap ? blockIdx.y : blockIdx.x) * kTM, j0 = (swap ? blockIdx.x : blockIdx.y) * kTN;
    const unsigned m = static_cast<unsigned>(g.m), n = static_cast<unsigned>(g.n);
    unsigned first = 0, last = static_cast<unsigned>(g.k);
    if (g.segments > 1) {
        first = z * static_cast<unsigned>(g.length);
        last = first + static_cast<unsigned>(g.length) < last ? first + static_cast<unsigned>(g.length) : last;
    } else {
        a += z * g.stride_a;
        b += z * g.stride_b;
        c += z * g.stride_c;
    }
    ReaderA reader_a(a, g.lda, tid, i0, m, first, (aligned & 1) != 0);
    ReaderB reader_b(b, g.ldb, tid, j0, n, first, (aligned & 2) != 0);
    const bool active = i0 + 4 * ty < m && j0 + 4 * tx < n;
    const bool half_m = kMM == 4 || i0 + 64 >= m, half_n = kMN == 4 || j0 + 64 >= n;

    float acc[kMN][kMM];
#pragma unroll
    for (int q = 0; q < kMN; ++q)
#pragma unroll
        for (int p = 0; p < kMM; ++p) acc[q][p] = 0.0f;
    const auto sums = [&](unsigned buffer, auto rows, auto columns) {
        constexpr int kRows = decltype(rows)::value, kColumns = decltype(columns)::value;
#pragma unroll
        for (int t = 0; t < kDepth; ++t) {
            float4 x[kRows / 4], y[kColumns / 4];
#pragma unroll
            for (int h = 0; h < kRows / 4; ++h) x[h] = single_four(&as[buffer][t * kPM + 64 * h + 4 * ty]);
#pragma unroll
            for (int h = 0; h < kColumns / 4; ++h) y[h] = single_four(&bs[buffer][t * kPN + 64 * h + 4 * tx]);
#pragma unroll
            for (int q = 0; q < kColumns; ++q) {
                const float4& four = y[q / 4];
                const float v = q % 4 == 0 ? four.x : q % 4 == 1 ? four.y : q % 4 == 2 ? four.z : four.w;
#pragma unroll
                for (int h = 0; h < kRows / 4; ++h) {
                    acc[q][4 * h] += x[h].x * v;
                    acc[q][4 * h + 1] += x[h].y * v;
                    acc[q][4 * h + 2] += x[h].z * v;
                    acc[q][4 * h + 3] += x[h].w * v;
                }
            }
        }
    };
    using Four = std::integral_constant<int, 4>;
    using Eight = std::integral_constant<int, 8>;

    float4 next_a[ReaderA::loads], next_b[ReaderB::loads];
    const auto read = [&](unsigned t0) {
        const bool whole = t0 + kDepth <= last;
        reader_a.read(next_a, t0, last, whole);
        reader_b.read(next_b, t0, last, whole);
    };
    const auto keep = [&](unsigned buffer) {
        reader_a.keep(as[buffer], next_a);
        reader_b.keep(bs[buffer], next_b);
    };
    if (first < last) {
        read(first);
        keep(0);
        if (first + kDepth < last) read(first + kDepth);
    }
    MDAPY_SYNC_BLOCK();
    unsigned buffer = 0;
    for (unsigned t0 = first; t0 < last; t0 += kDepth, buffer ^= 1) {
        if (active) {
            if constexpr (kMM == 4 && kMN == 4) {
                sums(buffer, Four{}, Four{});
            } else {
                if (!half_m && !half_n)
                    sums(buffer, Eight{}, Eight{});
                else if (!half_n)
                    sums(buffer, Four{}, Eight{});
                else if (!half_m)
                    sums(buffer, Eight{}, Four{});
                else
                    sums(buffer, Four{}, Four{});
            }
        }
        // the next chunk to the other buffer, which the sums before these read
        if (t0 + kDepth < last) keep(buffer ^ 1);
        if (t0 + 2 * kDepth < last) read(t0 + 2 * kDepth);
        MDAPY_SYNC_BLOCK();
    }
    if (!active) return;
    // four rows of a column at a time
    const bool split = g.segments > 1;
    float* to = split ? partial + static_cast<long long>(z) * n * m : c;
    const long long ldt = split ? m : g.ldc;
    const float scale = split ? 1.0f : alpha, old = split ? 0.0f : beta;
#pragma unroll
    for (int h = 0; h < kMM / 4; ++h) {
        const unsigned i = i0 + 64 * h + 4 * ty;
        if (i >= m) continue;
#pragma unroll
        for (int q = 0; q < kMN; ++q) {
            const unsigned j = j0 + 64 * (q / 4) + 4 * tx + q % 4;
            if (j >= n) continue;
            float* p = to + i + j * ldt;
            float4 v = make_float4(scale * acc[q][4 * h], scale * acc[q][4 * h + 1], scale * acc[q][4 * h + 2],
                                   scale * acc[q][4 * h + 3]);
            if (i + 4 <= m && (aligned & 4)) {
                if (old != 0.0f) {
                    const float4 w = single_four(p);
                    v = make_float4(v.x + old * w.x, v.y + old * w.y, v.z + old * w.z, v.w + old * w.w);
                }
                *reinterpret_cast<float4*>(p) = v;
            } else {
                p[0] = old != 0.0f ? v.x + old * p[0] : v.x;
                if (i + 1 < m) p[1] = old != 0.0f ? v.y + old * p[1] : v.y;
                if (i + 2 < m) p[2] = old != 0.0f ? v.z + old * p[2] : v.z;
                if (i + 3 < m) p[3] = old != 0.0f ? v.w + old * p[3] : v.w;
            }
        }
    }
}

// Where a value of op(a) or op(b) is: that of term t and row (column) r at
// r of + t next.
struct SingleSteps {
    long long of, next;
};

inline SingleSteps single_steps(bool terms_along, long long ld) {
    return terms_along ? SingleSteps{ld, 1} : SingleSteps{1, ld};
}

// Results of few values and long sums: a block sums segment blockIdx.x of value
// blockIdx.y of the result, each thread every 256th term, into partial.
constexpr int kThinTerms = 16 * kSingleThreads;  // of a block
inline __global__ void __launch_bounds__(kSingleThreads)
    single_thin_kernel(const SingleProduct g, const SingleSteps sa, const SingleSteps sb, const float* __restrict__ a,
                       const float* __restrict__ b, float* partial) {
    __shared__ float shared[kSingleThreads];
    const int tid = static_cast<int>(threadIdx.x), i = blockIdx.y % g.m, j = blockIdx.y / g.m;
    const long long first = blockIdx.x * static_cast<long long>(kThinTerms) + tid;
    a += i * sa.of + first * sa.next;
    b += j * sb.of + first * sb.next;
    float sum = 0.0f;
#pragma unroll 1
    for (int q0 = 0; q0 < 16; q0 += 8) {
        float x[8], y[8];
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const long long t = (q0 + q) * kSingleThreads;
            const bool in = first + t < g.k;
            x[q] = in ? a[t * sa.next] : 0.0f;
            y[q] = in ? b[t * sb.next] : 0.0f;
        }
#pragma unroll
        for (int q = 0; q < 8; ++q) sum += x[q] * y[q];
    }
    shared[tid] = sum;
    for (int half = kSingleThreads / 2; half > 0; half /= 2) {
        MDAPY_SYNC_BLOCK();
        if (tid < half) shared[tid] += shared[tid + half];
    }
    MDAPY_SYNC_BLOCK();
    if (tid == 0) partial[(static_cast<long long>(blockIdx.x) * g.n + j) * g.m + i] = shared[0];
}

// Narrow results of few terms: a thread sums a value from memory.
constexpr int kFewTerms = 8;
inline __global__ void single_few_kernel(const SingleProduct g, const SingleSteps sa, const SingleSteps sb,
                                         const float alpha, const float beta, const float* __restrict__ a,
                                         const float* __restrict__ b, float* c) {
    const long long e = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
    if (e >= static_cast<long long>(g.m) * g.n) return;
    const long long i = e % g.m, j = e / g.m;
    float x[kFewTerms], y[kFewTerms];
#pragma unroll
    for (int t = 0; t < kFewTerms; ++t) {
        x[t] = t < g.k ? a[i * sa.of + t * sa.next] : 0.0f;
        y[t] = t < g.k ? b[j * sb.of + t * sb.next] : 0.0f;
    }
    float sum = 0.0f;
#pragma unroll
    for (int t = 0; t < kFewTerms; ++t) sum += x[t] * y[t];
    float* to = c + i + j * g.ldc;
    *to = beta != 0.0f ? alpha * sum + beta * *to : alpha * sum;
}

// The blocks of a product and the segments of its sums, for a GPU of so many
// multiprocessors, by the time each choice would take. The small blocks fill
// more multiprocessors, the large ones read less of the matrices for a sum;
// segments, at most so many (1: none), give more blocks for a second kernel
// that adds them.
struct SingleChoice {
    bool small;
    int segments;
};

inline SingleChoice choose_single(int m, int n, int k, int batch, int processors, int most, int form = -1) {
    // The sums of a multiprocessor in a microsecond, the pace of the small
    // blocks to that of the large ones, the microseconds of a kernel more, and
    // the bytes of the partial sums written and read in one: the values whose
    // choices, of 40 shapes of the training on a V100, take 1.6 % longer than
    // the best of every shape.
    constexpr double kSums = 8e4, kPace = 0.95, kLaunch = 2.0, kBytes = 1.2e6;
    constexpr double kAlone = 1.2;  // of a pair of blocks' two: a block alone in its multiprocessor
    constexpr int kSegments[] = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256};
    constexpr int kLeast = 64;  // terms of a segment
    SingleChoice best{false, 1};
    double least = -1.0;
    for (const bool small : {false, true}) {
        if (form >= 0 && small != (form == 1)) continue;
        const int side = small ? 64 : 128;
        const double count = static_cast<double>((m + side - 1) / side) * ((n + side - 1) / side) * batch;
        // full blocks of the same sums, the large ones in quarters, and the largest of them
        const double full = small ? count : 0.25 * ((m + 63) / 64) * ((n + 63) / 64) * batch;
        const double largest = small ? 1.0 : (m > 64 ? 1.0 : 0.5) * (n > 64 ? 1.0 : 0.5);
        const double block = side * side / kSums / (small ? kPace : 1.0);
        for (const int segments : kSegments) {
            if (segments > 1 && (segments > most || batch > 1 || k / segments < kLeast)) break;
            // two blocks a multiprocessor at a time, the last of them fewer
            const double pairs = kSingleBlocks * static_cast<double>(processors);
            double turns;
            if (count * segments <= pairs) {
                turns = largest * (count * segments <= processors ? kAlone : 2.0);
            } else {
                const double whole = static_cast<double>(static_cast<long long>(full * segments / pairs));
                const double rest = full * segments - whole * pairs;
                turns = 2.0 * whole + (rest == 0.0 ? 0.0 : rest <= processors ? kAlone : 2.0);
            }
            double time = turns * block * (static_cast<double>(k) / segments);
            if (segments > 1) time += kLaunch + 8.0 * m * n * segments / kBytes;
            if (least < 0.0 || time < least) least = time, best = {small, segments};
        }
    }
    return best;
}

// Launches a product whose blocks along n are at most 65535 (n / 64), as its batch or segments.
template <bool TransA, bool TransB>
void launch_single(const SingleProduct& g, bool small, float alpha, float beta, const float* a, const float* b,
                   float* c, float* partial) {
    const auto on = [](const void* p, long long ld, long long stride) {
        return reinterpret_cast<std::uintptr_t>(p) % 16 == 0 && ld % 4 == 0 && stride % 4 == 0;
    };
    const int aligned = (on(a, g.lda, g.stride_a) ? 1 : 0) + (on(b, g.ldb, g.stride_b) ? 2 : 0) +
                        ((g.segments > 1 ? on(partial, g.m, 0) : on(c, g.ldc, g.stride_c)) ? 4 : 0);
    const int side = small ? 64 : 128;
    unsigned x = static_cast<unsigned>((g.m + side - 1) / side), y = static_cast<unsigned>((g.n + side - 1) / side);
    // The blocks run in the order of the first index of their grid: along the
    // index of fewer tiles, those at work together share the most of the two
    // matrices, which then come from the cache.
    const bool swap = y < x && x <= 65535;
    const dim3 grid(swap ? y : x, swap ? x : y, static_cast<unsigned>(g.segments > 1 ? g.segments : g.batch));
    if (small)
        single_kernel<TransA, TransB, SmallSingle><<<grid, kSingleThreads>>>(g, alpha, beta, a, b, c, partial, aligned, swap);
    else
        single_kernel<TransA, TransB, LargeSingle><<<grid, kSingleThreads>>>(g, alpha, beta, a, b, c, partial, aligned, swap);
}

}  // namespace mdapy::cuda
