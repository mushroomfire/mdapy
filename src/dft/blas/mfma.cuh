// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Products of double precision on the matrix cores of AMD GPUs of gfx90a (the
// MI210 and MI250X; the MI300 has the same instructions, not yet run there),
// for blas.cu, which includes it inside its namespace after GemmArgs: real
// numbers, and complex ones as four real products of their parts, as dmma.cuh
// does on the tensor cores of NVIDIA.
//
// A block holds BM x BN values of the result, its wavefronts of 64 lanes WM x
// WN each as products of 16 x 16 of four terms (v_mfma_f64_16x16x4f64), from
// BK terms of the sum at a time in shared memory, in two buffers (while a
// chunk is summed from one, the next comes from memory into registers and
// then into the other, one barrier a chunk) or in one (MfmaPlan, the chunk
// summed, a barrier, then the next kept in its place, a barrier: two blocks a
// compute unit, one waits on memory while the other sums). Each matrix is kept in shared
// memory as it lies in memory, the index it is contiguous along first,
// complex values as they are, its rows an odd number of values long so that
// the lanes that read along the other index meet no conflicts of banks;
// values outside the matrices are zeros.

#if defined(MDAPY_GPU_HIP)

#if defined(__gfx90a__)
#define MDAPY_MFMA_F64 1
#endif

template <int BM, int BN, int BK, int WM, int WN>
struct MfmaTiles {
    static constexpr int bm = BM, bn = BN, bk = BK, wm = WM, wn = WN;
    static constexpr int threads = (BM / WM) * (BN / WN) * 64;
    static_assert(WM % 16 == 0 && WN % 16 == 0 && BK % 4 == 0, "the wavefronts hold whole products of 16 x 16 x 4");
};
// Eight wavefronts a block, one block a compute unit (its shared memory): on an
// MI250X the products of the shapes of the DFT take 0.8 of the time they take
// with four wavefronts of twice the values each, which wait longer on memory
// (tests/cpp/dft_blas_check.sh HIP=1 bench).
template <class S>
struct MfmaForm;
template <>
struct MfmaForm<double> : MfmaTiles<128, 64, 16, 32, 32> {
    static constexpr int parts = 1;
};
template <>
struct MfmaForm<Cx<double>> : MfmaTiles<64, 64, 8, 32, 16> {
    static constexpr int parts = 2;
};
// How the chunks of a product wait in shared memory: of a and b both as they
// lie (the rotations of the bands), in one buffer, half the memory and a
// barrier more a chunk, so that a compute unit holds two blocks at once; of
// the others in two, one summed while the next is kept, one block a compute
// unit. On an MI250X the first take 0.77 to 0.97 of the time they take with
// two buffers for the shapes of the DFT (complex 17640 x 154 of 154 terms
// 0.84, real 31464 x 141 of 282 0.89), up to 1.04 for squares of 4000, and
// the others up to 1.1 with one (tests/cpp/dft_blas_check.sh HIP=1 bench).
template <class S, bool TransA, bool TransB>
struct MfmaPlan {
    static constexpr bool plain = !TransA && !TransB;
    static constexpr int buffers = plain ? 1 : 2, blocks = plain ? 2 : 1;
    // the wavefronts of each of the four SIMDs of a compute unit, for which
    // the registers of a thread are bounded
    static constexpr int waves = (MfmaForm<S>::threads / 64 * blocks + 3) / 4;
};

// the length of a row of a matrix in shared memory, in values of S: odd
template <int Length>
__host__ __device__ constexpr int mfma_pitch() {
    return Length + 1;
}

typedef double MfmaSum __attribute__((ext_vector_type(4)));

// d + a b of a wavefront, a 16 x 4 and b 4 x 16: lane l holds a[l % 16][l / 16]
// in a, b[l / 16][l % 16] in b and d[4 r + l / 16][l % 16] in d[r] (measured on
// an MI250X)
__device__ __forceinline__ MfmaSum mfma(double a, double b, MfmaSum d) {
#if defined(MDAPY_MFMA_F64)
    return __builtin_amdgcn_mfma_f64_16x16x4f64(a, b, d, 0, 0, 0);
#else
    (void)a, (void)b;
    return d;
#endif
}

// Unit: values of a copy from memory, two for real matrices whose columns all start on 16 bytes
template <class S, bool TransA, bool TransB, int Unit>
__global__ void __launch_bounds__(MfmaForm<S>::threads, (MfmaPlan<S, TransA, TransB>::waves))
    mfma_kernel(const GemmArgs g, const S alpha, const S beta, const S* __restrict__ a, const S* __restrict__ b, S* c,
                S* partial) {
    using F = MfmaForm<S>;
    using Plan = MfmaPlan<S, TransA, TransB>;
    constexpr int kBM = F::bm, kBN = F::bn, kBK = F::bk, kParts = F::parts, kThreads = F::threads;
    constexpr int kWavesM = kBM / F::wm;
    constexpr int kAM = F::wm / 16, kAN = F::wn / 16;  // the products of a wavefront along each index
    constexpr int kPA = mfma_pitch<TransA ? kBK : kBM>(), kPB = mfma_pitch<TransB ? kBN : kBK>();
    constexpr int kSizeA = (TransA ? kBM : kBK) * kPA, kSizeB = (TransB ? kBK : kBN) * kPB;
    constexpr unsigned kOther = Plan::buffers - 1;  // from a buffer to the next: 1, or 0 with one buffer
    __shared__ S as[Plan::buffers][kSizeA], bs[Plan::buffers][kSizeB];

    const unsigned tid = threadIdx.x, lane = tid % 64, wave = tid / 64;
    const unsigned r16 = lane % 16, k4 = lane / 16;
    const unsigned wm = (wave % kWavesM) * F::wm, wn = (wave / kWavesM) * F::wn;
    const unsigned i0 = (g.swap ? blockIdx.y : blockIdx.x) * kBM, j0 = (g.swap ? blockIdx.x : blockIdx.y) * kBN;
    const unsigned z = blockIdx.z;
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

    // Copy q of a thread takes Unit values along the index its matrix is
    // contiguous along, at along, of the row across + q kStep of the tile.
    constexpr int kUnit = kParts == 1 ? Unit : 1;
    static_assert(kUnit == 1 || kUnit == 2, "one or two values a copy");
    constexpr int kLineA = (TransA ? kBK : kBM) / kUnit, kLineB = (TransB ? kBN : kBK) / kUnit;
    constexpr int kCopiesA = kBM * kBK / kUnit / kThreads, kCopiesB = kBN * kBK / kUnit / kThreads;
    constexpr int kStepA = kThreads / kLineA, kStepB = kThreads / kLineB;
    static_assert(kStepA * kLineA == kThreads && kStepB * kLineB == kThreads && kCopiesA * kStepA * kLineA * kUnit ==
                      kBM * kBK && kCopiesB * kStepB * kLineB * kUnit == kBN * kBK,
                  "the threads copy whole rows, evenly");
    const unsigned along_a = (tid % kLineA) * kUnit, across_a = tid / kLineA;
    const unsigned along_b = (tid % kLineB) * kUnit, across_b = tid / kLineB;
    const bool inside = i0 + kBM <= m && j0 + kBN <= n;
    const bool active = i0 + wm < m && j0 + wn < n;  // the wavefront holds values of the result

    struct Chunk {
        S v[kUnit];
    };
    // copy q of the chunk of terms from t0, of a (q < kCopiesA) or of b
    auto fetch = [&](int q, unsigned t0, bool whole) {
        Chunk out;
        const bool of_a = q < kCopiesA;
        const unsigned along = of_a ? along_a : along_b;
        const unsigned across = (of_a ? across_a : across_b) + (of_a ? q : q - kCopiesA) * (of_a ? kStepA : kStepB);
        // the index along and across of the matrix, terms or rows (columns of op(b))
        const bool terms_along = of_a ? TransA : !TransB;
        const unsigned base = of_a ? i0 : j0, rows = of_a ? m : n;
        const long long ld = of_a ? g.lda : g.ldb;
        const S* from = of_a ? a : b;
        const unsigned t = terms_along ? t0 + along : t0 + across, r = terms_along ? base + across : base + along;
        const S* p = from + (terms_along ? t + r * ld : r + static_cast<long long>(t) * ld);
        if constexpr (kUnit == 2) {
            if (whole) {
                const double2 both = *reinterpret_cast<const double2*>(p);
                out.v[0] = both.x, out.v[1] = both.y;
                return out;
            }
        } else if (whole) {
            out.v[0] = p[0];
            return out;
        }
#pragma unroll
        for (int e = 0; e < kUnit; ++e) {
            const bool in = terms_along ? (r < rows && t + e < last) : (r + e < rows && t < last);
            out.v[e] = in ? p[e] : zero_of(S{});
        }
        return out;
    };
    auto keep = [&](int q, unsigned buffer, const Chunk& value) {
        const bool of_a = q < kCopiesA;
        const unsigned along = of_a ? along_a : along_b;
        const unsigned across = (of_a ? across_a : across_b) + (of_a ? q : q - kCopiesA) * (of_a ? kStepA : kStepB);
        S* to = (of_a ? as[buffer] : bs[buffer]) + across * (of_a ? kPA : kPB) + along;
#pragma unroll
        for (int e = 0; e < kUnit; ++e) to[e] = value.v[e];
    };
    constexpr int kCopies = kCopiesA + kCopiesB;

    MfmaSum acc[kAM][kAN][kParts];
#pragma unroll
    for (int h = 0; h < kAM; ++h)
#pragma unroll
        for (int q = 0; q < kAN; ++q)
#pragma unroll
            for (int r = 0; r < kParts; ++r) acc[h][q][r] = MfmaSum{0.0, 0.0, 0.0, 0.0};
    const double sign_a = g.conj_a ? -1.0 : 1.0, sign_b = g.conj_b ? -1.0 : 1.0;

    // the sums of a chunk in shared memory. Of complex numbers, with the
    // imaginary parts of op(a) and op(b) ai = sign_a a.y and bi = sign_b b.y:
    // the real part ar br - ai bi and the imaginary one ar bi + ai br, four
    // real products
    auto sums = [&](unsigned buffer) {
        const S* sa = as[buffer];
        const S* sb = bs[buffer];
#pragma unroll
        for (int t = 0; t < kBK; t += 4) {
            const unsigned k = t + k4;
            double fa[kAM][kParts], fb[kAN][2 * kParts - 1];
#pragma unroll
            for (int h = 0; h < kAM; ++h) {
                const unsigned i = wm + h * 16 + r16;
                const S value = sa[TransA ? i * kPA + k : k * kPA + i];
                if constexpr (kParts == 2) {
                    fa[h][0] = value.x;
                    fa[h][1] = sign_a * value.y;
                } else {
                    fa[h][0] = value;
                }
            }
#pragma unroll
            for (int q = 0; q < kAN; ++q) {
                const unsigned j = wn + q * 16 + r16;
                const S value = sb[TransB ? k * kPB + j : j * kPB + k];
                if constexpr (kParts == 2) {
                    fb[q][0] = value.x;
                    fb[q][1] = sign_b * value.y;
                    fb[q][2] = -fb[q][1];
                } else {
                    fb[q][0] = value;
                }
            }
            // every sum once in each pass: a product does not wait for the one before it
#pragma unroll
            for (int pass = 0; pass < kParts * kParts; ++pass)
#pragma unroll
                for (int h = 0; h < kAM; ++h)
#pragma unroll
                    for (int q = 0; q < kAN; ++q) {
                        if (pass == 0) acc[h][q][0] = mfma(fa[h][0], fb[q][0], acc[h][q][0]);
                        if constexpr (kParts == 2) {
                            if (pass == 1) acc[h][q][1] = mfma(fa[h][0], fb[q][1], acc[h][q][1]);
                            if (pass == 2) acc[h][q][0] = mfma(fa[h][1], fb[q][2], acc[h][q][0]);
                            if (pass == 3) acc[h][q][1] = mfma(fa[h][1], fb[q][0], acc[h][q][1]);
                        }
                    }
        }
    };

    Chunk stage[kCopies];
    if (first < last) {
#pragma unroll
        for (int q = 0; q < kCopies; ++q) keep(q, 0, fetch(q, first, inside && first + kBK <= last));
        if (first + kBK < last) {
#pragma unroll
            for (int q = 0; q < kCopies; ++q) stage[q] = fetch(q, first + kBK, inside && first + 2 * kBK <= last);
        }
    }
    MDAPY_SYNC_BLOCK();
    unsigned buffer = 0;
    for (unsigned t0 = first; t0 < last; t0 += kBK, buffer ^= kOther) {
        if (active) sums(buffer);
        // with one buffer, the sums of every wavefront end before the next chunk takes their place
        if constexpr (kOther == 0) MDAPY_SYNC_BLOCK();
        // the next chunk to the other buffer, which the sums before these read
        // (with one buffer to this one)
        if (t0 + kBK < last) {
#pragma unroll
            for (int q = 0; q < kCopies; ++q) keep(q, buffer ^ kOther, stage[q]);
        }
        if (t0 + 2 * kBK < last) {
#pragma unroll
            for (int q = 0; q < kCopies; ++q) stage[q] = fetch(q, t0 + 2 * kBK, inside && t0 + 3 * kBK <= last);
        }
        MDAPY_SYNC_BLOCK();
    }
    if (!active) return;

#pragma unroll
    for (int h = 0; h < kAM; ++h)
#pragma unroll
        for (int q = 0; q < kAN; ++q)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const unsigned i = i0 + wm + h * 16 + 4 * e + k4, j = j0 + wn + q * 16 + r16;
                if (i >= m || j >= n) continue;
                S value;
                if constexpr (kParts == 2)
                    value = {acc[h][q][0][e], acc[h][q][1][e]};
                else
                    value = acc[h][q][0][e];
                if (g.segments > 1) {
                    partial[(static_cast<long long>(z) * n + j) * m + i] = value;
                } else {
                    S* to = c + i + j * g.ldc;
                    const S scaled = product(alpha, value);
                    *to = is_zero(beta) ? scaled : plus(scaled, beta, *to);
                }
            }
}

template <class S, bool TransA, bool TransB>
void launch_mfma(const GemmArgs& g, dim3 grid, S alpha, S beta, const S* a, const S* b, S* c, S* partial, bool wide) {
    if constexpr (std::is_same_v<S, double>) {
        if (wide) {
            mfma_kernel<S, TransA, TransB, 2><<<grid, MfmaForm<S>::threads>>>(g, alpha, beta, a, b, c, partial);
            check_cuda(cudaGetLastError(), "a product");
            return;
        }
    }
    mfma_kernel<S, TransA, TransB, 1><<<grid, MfmaForm<S>::threads>>>(g, alpha, beta, a, b, c, partial);
    check_cuda(cudaGetLastError(), "a product");
}

#endif  // MDAPY_GPU_HIP
