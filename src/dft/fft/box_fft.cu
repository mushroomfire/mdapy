// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The transform of one axis, in a block: the lines are loaded into shared
// memory in their natural order, transformed in place by decimation in
// frequency (Gentleman-Sande), a pass per radix, and stored through the order
// the passes leave them in. A pass of radix r on sub-sequences of length L = r m
// replaces x[j + p m], p < r, by
//     y_q = (sum_p x[j + p m] w_r^(p q)) w_L^(j q),   w_k = exp(s 2 pi i / k),
// at j + q m, after which sub-sequence q holds the components q + r f' of the
// sequence; the last pass (m = 1) has no roots to multiply by.
//
// Shared memory of a block: for the strided axes (the first and the second)
// the lines are neighbouring columns, point j of line c at j C + c, as they
// lie in the box, so that loads and stores are coalesced; for the contiguous
// axis (the third) line c starts at c n', n' = n | 1 odd so that the threads of
// a group, which work on the same point of different lines, do not share a
// bank.
//
// Nothing here depends on the size of a warp or of a wavefront: the threads of
// a block share the work by their index, and meet at barriers of the block.

#include "dft/fft/box_fft.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "cuda/fft_passes.cuh"
#include "cuda/portable.cuh"
#include "dft/core/device.h"

namespace mdapy::dft {

namespace {

using namespace fft;

constexpr std::size_t kMaxShared = 48 * 1024;  // bytes of shared memory a block has without asking
constexpr int kStrided = 0, kContiguous = 1, kRealToComplex = 2, kComplexToReal = 3, kHalfForward = 4, kHalfInverse = 5;

struct AxisArgs {
    int n;              // points of a line in shared memory, the length of its transform
    int half;           // components of a line of a real box, its points / 2 + 1
    int passes;
    int log_c;          // lines of a block, as a power of two
    int sj, sc;         // strides in shared memory of the points of a line and of the lines
    unsigned inv_n;     // ceil(2^32 / n)
    unsigned inv_half;  // ceil(2^32 / half)
    int columns;        // strided: lines of a plane
    int chunks;         // strided: blocks of a plane
    long long stride;   // strided: between the points of a line
    long long plane;    // strided: points of a plane, n columns
    long long lines;    // contiguous: all the lines
    int window;         // strided: with window >= 0 only the points within window of 0 along the line are read, the
                        // others taken as zeros
    int kept;           // strided: with kept >= 0 only the points within kept of 0 along the line are written
    const void* field;  // strided along the first axis: with a field, the points times its value at their place in
                        // the box (the same field for every box) as they are read
    int planes;         // contiguous (complex) and strided along the second axis: with planes >= 0 only the lines of
                        // the planes of the first index within planes of 0, 2 planes + 1 of the n1 of a box
    int n1, n2;         // with planes: the planes of a box and the lines of a plane
    Pass pass[kMaxPasses];
};

// The index among those of the boxes of the plane (planes of the window) or
// line (lines of the planes of the window) v of the window: 2 window + 1 planes
// of the n1 of a box, those from 0 to window and from n1 - window on, of n2
// lines each.
__device__ __forceinline__ long long window_plane(long long v, int n1, int window) {
    const long long w = 2LL * window + 1, box = v / w, i = v - box * w;
    return box * n1 + (i <= window ? i : n1 - (w - i));
}
__device__ __forceinline__ long long window_line(long long v, int n1, int n2, int window) {
    const long long plane = v / n2;
    return window_plane(plane, n1, window) * n2 + (v - plane * n2);
}

// The transform of one axis of the lines of a block. roots: exp(-2 pi i k / n),
// k < n. source[f]: the place in a line of component f after the passes.
// Mode kStrided and kContiguous: complex lines in place (in is out).
// kRealToComplex: n reals a line to n / 2 + 1 components. kComplexToReal: back.
// kHalfForward and kHalfInverse: the same of lines of an even number 2 n of
// reals through a complex transform of n points: the reals in pairs are the
// points z_j = x_(2 j) + i x_(2 j + 1), and with Z their transform and
// w = exp(-2 pi i / 2 n), the components of the reals are
//     X_k = ((Z_k + conj Z_(n - k)) - i w^k (Z_k - conj Z_(n - k))) / 2,  k <= n,
// and back, 2 Z_k = (X_k + conj X_(n - k)) + i conj(w^k) (X_k - conj X_(n - k)).
// post: exp(-2 pi i k / 2 n), k < 2 n.
template <class R, int Sign, int Mode>
__global__ void axis_kernel(const AxisArgs a, const Cx<R>* __restrict__ roots, const int* __restrict__ source,
                            const Cx<R>* __restrict__ post, const R* in, R* out) {
    extern __shared__ double aligned_shared[];
    Cx<R>* shared = reinterpret_cast<Cx<R>*>(aligned_shared);
    const unsigned lines = 1u << a.log_c, mask = lines - 1u;
    const unsigned n = static_cast<unsigned>(a.n), half = static_cast<unsigned>(a.half);
    const unsigned sc = static_cast<unsigned>(a.sc);
    unsigned valid = 0;
    long long first = 0;  // of the block: its first point (strided) or line (contiguous)
    // with a.planes, the line c of the block (contiguous) starts at bases[c]
    long long* bases = reinterpret_cast<long long*>(shared + static_cast<std::size_t>(sc) * lines);
    if (Mode == kStrided) {
        const unsigned plane = blockIdx.x / static_cast<unsigned>(a.chunks);
        const unsigned chunk = blockIdx.x - plane * static_cast<unsigned>(a.chunks);
        const unsigned left = static_cast<unsigned>(a.columns) - chunk * lines;
        valid = left < lines ? left : lines;
        first = (a.planes < 0 ? static_cast<long long>(plane) : window_plane(plane, a.n1, a.planes)) * a.plane +
                chunk * lines;
        const Cx<R>* from = reinterpret_cast<const Cx<R>*>(in) + first;
        // kAhead loads of a thread are on their way at a time
        if ((threadIdx.x & mask) < valid)
            for (unsigned e0 = threadIdx.x; e0 < n * lines; e0 += kAhead * blockDim.x) {
                Cx<R> value[kAhead];
#pragma unroll
                for (int i = 0; i < kAhead; ++i) {
                    const unsigned e = e0 + i * blockDim.x, j = e >> a.log_c;
                    if (e < n * lines) {
                        value[i] = a.window < 0 || j <= static_cast<unsigned>(a.window) ||
                                           j + static_cast<unsigned>(a.window) >= n
                                       ? from[j * a.stride + (e & mask)]
                                       : Cx<R>{static_cast<R>(0), static_cast<R>(0)};
                        if (a.field != nullptr) {
                            const R f = static_cast<const R*>(a.field)[chunk * lines + j * a.stride + (e & mask)];
                            value[i] = Cx<R>{f * value[i].x, f * value[i].y};
                        }
                    }
                }
#pragma unroll
                for (int i = 0; i < kAhead; ++i) {
                    const unsigned e = e0 + i * blockDim.x;
                    if (e < n * lines) shared[e] = value[i];
                }
            }
    } else {
        first = static_cast<long long>(blockIdx.x) * lines;
        const long long left = a.lines - first;
        valid = left < static_cast<long long>(lines) ? static_cast<unsigned>(left) : lines;
        if (Mode == kContiguous && a.planes >= 0) {
            for (unsigned c = threadIdx.x; c < valid; c += blockDim.x)
                bases[c] = window_line(first + c, a.n1, a.n2, a.planes) * n;
            MDAPY_SYNC_BLOCK();
        }
        if (Mode == kContiguous || Mode == kHalfForward) {
            const Cx<R>* from = reinterpret_cast<const Cx<R>*>(in) + first * n;
            for (unsigned e0 = threadIdx.x; e0 < valid * n; e0 += kAhead * blockDim.x) {
                Ahead<R> value;
#pragma unroll
                for (int i = 0; i < kAhead; ++i) {
                    const unsigned e = e0 + i * blockDim.x;
                    if (e < valid * n) {
                        if (Mode == kContiguous && a.planes >= 0) {
                            const unsigned c = __umulhi(e, a.inv_n);
                            value.put(i, reinterpret_cast<const Cx<R>*>(in)[bases[c] + (e - c * n)]);
                        } else {
                            value.put(i, from[e]);
                        }
                    }
                }
#pragma unroll
                for (int i = 0; i < kAhead; ++i) {
                    const unsigned e = e0 + i * blockDim.x;
                    if (e < valid * n) {
                        const unsigned c = __umulhi(e, a.inv_n), j = e - c * n;
                        shared[c * sc + j] = value[i];
                    }
                }
            }
        } else if (Mode == kRealToComplex) {
            const R* from = in + first * n;
            for (unsigned e0 = threadIdx.x; e0 < valid * n; e0 += 2 * kAhead * blockDim.x) {
                R value[2 * kAhead];
#pragma unroll
                for (int i = 0; i < 2 * kAhead; ++i) {
                    const unsigned e = e0 + i * blockDim.x;
                    if (e < valid * n) value[i] = from[e];
                }
#pragma unroll
                for (int i = 0; i < 2 * kAhead; ++i) {
                    const unsigned e = e0 + i * blockDim.x;
                    if (e < valid * n) {
                        const unsigned c = __umulhi(e, a.inv_n), j = e - c * n;
                        shared[c * sc + j] = {value[i], static_cast<R>(0)};
                    }
                }
            }
        } else {
            // the components n - f are the conjugates of the components f
            const Cx<R>* from = reinterpret_cast<const Cx<R>*>(in) + first * half;
            for (unsigned e0 = threadIdx.x; e0 < valid * half; e0 += kAhead * blockDim.x) {
                Ahead<R> value;
#pragma unroll
                for (int i = 0; i < kAhead; ++i) {
                    const unsigned e = e0 + i * blockDim.x;
                    if (e < valid * half) value.put(i, from[e]);
                }
#pragma unroll
                for (int i = 0; i < kAhead; ++i) {
                    const unsigned e = e0 + i * blockDim.x;
                    if (e < valid * half) {
                        const unsigned c = __umulhi(e, a.inv_half), f = e - c * half;
                        shared[c * sc + f] = value[i];
                        if (Mode == kComplexToReal && f > 0 && 2 * f < n) shared[c * sc + n - f] = {value[i].x, -value[i].y};
                    }
                }
            }
            if (Mode == kHalfInverse) {
                // the components k and n - k of a line, a pair to a thread, to
                // the points of the complex transform; the imaginary parts of
                // the components 0 and n count for nothing
                MDAPY_SYNC_BLOCK();
                const unsigned pairs = (n / 2 + 1) << a.log_c;
                for (unsigned w = threadIdx.x; w < pairs; w += blockDim.x) {
                    const unsigned c = w & mask, k = w >> a.log_c, partner = n - k;
                    if (c >= valid) continue;
                    Cx<R> x = shared[c * sc + k], y = shared[c * sc + partner];
                    if (k == 0) x.y = y.y = static_cast<R>(0);
                    const Cx<R> wk = post[k];
                    Cx<R> t = mul(Cx<R>{wk.x, -wk.y}, Cx<R>{x.x - y.x, x.y + y.y});
                    shared[c * sc + k] = {x.x + y.x - t.y, x.y - y.y + t.x};
                    if (k != 0 && partner != k) {
                        const Cx<R> wp = post[partner];
                        t = mul(Cx<R>{wp.x, -wp.y}, Cx<R>{y.x - x.x, y.y + x.y});
                        shared[c * sc + partner] = {y.x + x.x - t.y, y.y - x.y + t.x};
                    }
                }
            }
        }
    }
    run_passes<R, Sign, true>(shared, Lines{n, lines, static_cast<unsigned>(a.log_c), 0u, static_cast<unsigned>(a.sj), sc},
                              a.pass, a.passes, roots, valid);
    if (Mode == kStrided) {
        Cx<R>* to = reinterpret_cast<Cx<R>*>(out) + first;
        for (unsigned e = threadIdx.x; e < n * lines; e += blockDim.x) {
            const unsigned c = e & mask, f = e >> a.log_c;
            if (c < valid && (a.kept < 0 || f <= static_cast<unsigned>(a.kept) || f + static_cast<unsigned>(a.kept) >= n))
                to[f * a.stride + c] = shared[(static_cast<unsigned>(source[f]) << a.log_c) + c];
        }
    } else if (Mode == kContiguous || Mode == kHalfInverse) {
        Cx<R>* to = reinterpret_cast<Cx<R>*>(out) + first * n;
        for (unsigned e = threadIdx.x; e < valid * n; e += blockDim.x) {
            const unsigned c = __umulhi(e, a.inv_n), f = e - c * n;
            const Cx<R> value = shared[c * sc + static_cast<unsigned>(source[f])];
            if (Mode == kContiguous && a.planes >= 0)
                reinterpret_cast<Cx<R>*>(out)[bases[c] + f] = value;
            else
                to[e] = value;
        }
    } else if (Mode == kRealToComplex) {
        Cx<R>* to = reinterpret_cast<Cx<R>*>(out) + first * half;
        for (unsigned e = threadIdx.x; e < valid * half; e += blockDim.x) {
            const unsigned c = __umulhi(e, a.inv_half), f = e - c * half;
            to[e] = shared[c * sc + static_cast<unsigned>(source[f])];
        }
    } else if (Mode == kHalfForward) {
        Cx<R>* to = reinterpret_cast<Cx<R>*>(out) + first * half;
        const R halved = static_cast<R>(0.5);
        for (unsigned e = threadIdx.x; e < valid * half; e += blockDim.x) {
            const unsigned c = __umulhi(e, a.inv_half), k = e - c * half;
            const Cx<R> z = shared[c * sc + static_cast<unsigned>(source[k == n ? 0 : k])];
            const Cx<R> y = shared[c * sc + static_cast<unsigned>(source[k == 0 ? 0 : n - k])];
            const Cx<R> t = mul(post[k], Cx<R>{z.x - y.x, z.y + y.y});
            to[e] = {halved * (z.x + y.x + t.y), halved * (z.y - y.y - t.x)};
        }
    } else {
        R* to = out + first * n;
        for (unsigned e = threadIdx.x; e < valid * n; e += blockDim.x) {
            const unsigned c = __umulhi(e, a.inv_n), j = e - c * n;
            to[e] = shared[c * sc + static_cast<unsigned>(source[j])].x;
        }
    }
}

struct PlaneArgs {
    int n1;           // planes of a box
    int window;       // with window >= 0 only the planes within window of 0, 2 window + 1 a box, else all
    int n2, n3;       // lines of a plane and their points
    int pitch;        // points between the lines in shared memory, odd
    unsigned inv_n2;  // ceil(2^32 / n2)
    unsigned inv_n3;  // ceil(2^32 / n3)
    int half;         // real planes: n3 + 1, the components of a line of 2 n3 reals
    unsigned inv_half;
    int passes2, passes3;
    Pass pass2[kMaxPasses], pass3[kMaxPasses];
};

// The transform of the third and the second axis of a plane of complex points,
// a plane to a block: one reading and one writing of the box for two axes.
// Point (i2, i3) is at i2 pitch + i3 of shared memory.
template <class R, int Sign>
__global__ void plane_kernel(const PlaneArgs a, const Cx<R>* __restrict__ roots2, const int* __restrict__ source2,
                             const Cx<R>* __restrict__ roots3, const int* __restrict__ source3, R* boxes) {
    extern __shared__ double aligned_shared[];
    Cx<R>* shared = reinterpret_cast<Cx<R>*>(aligned_shared);
    const unsigned n2 = static_cast<unsigned>(a.n2), n3 = static_cast<unsigned>(a.n3), points = n2 * n3;
    const unsigned pitch = static_cast<unsigned>(a.pitch);
    long long index = blockIdx.x;  // of the plane among those of the boxes
    if (a.window >= 0) {
        const unsigned w = 2u * static_cast<unsigned>(a.window) + 1u, box = blockIdx.x / w, i = blockIdx.x - box * w;
        index = static_cast<long long>(box) * a.n1 +
                (i <= static_cast<unsigned>(a.window) ? i : static_cast<unsigned>(a.n1) - (w - i));
    }
    Cx<R>* plane = reinterpret_cast<Cx<R>*>(boxes) + index * points;
    for (unsigned e0 = threadIdx.x; e0 < points; e0 += kAhead * blockDim.x) {
        Ahead<R> value;
#pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            const unsigned e = e0 + i * blockDim.x;
            if (e < points) value.put(i, plane[e]);
        }
#pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            const unsigned e = e0 + i * blockDim.x;
            if (e < points) {
                const unsigned i2 = __umulhi(e, a.inv_n3), i3 = e - i2 * n3;
                shared[i2 * pitch + i3] = value[i];
            }
        }
    }
    run_passes<R, Sign, false>(shared, Lines{n3, n2, 0u, a.inv_n2, 1u, pitch}, a.pass3, a.passes3, roots3, n2);
    run_passes<R, Sign, false>(shared, Lines{n2, n3, 0u, a.inv_n3, pitch, 1u}, a.pass2, a.passes2, roots2, n3);
    for (unsigned e = threadIdx.x; e < points; e += blockDim.x) {
        const unsigned f2 = __umulhi(e, a.inv_n3), f3 = e - f2 * n3;
        plane[e] = shared[static_cast<unsigned>(source2[f2]) * pitch + static_cast<unsigned>(source3[f3])];
    }
}

// The same of a plane of a real box whose lines have an even number 2 n3 of
// reals, through complex lines of n3 points (see axis_kernel): forward from the
// reals to n3 + 1 components a line, then the second axis; inverse the second
// axis, then back to the reals. Component k < n3 of a line stays where the
// passes leave point k, source3[k]; component n3 is at n3.
template <class R, int Sign>
__global__ void real_plane_kernel(const PlaneArgs a, const Cx<R>* __restrict__ roots2, const int* __restrict__ source2,
                                  const Cx<R>* __restrict__ roots3, const int* __restrict__ source3,
                                  const Cx<R>* __restrict__ post, const R* in, R* out) {
    extern __shared__ double aligned_shared[];
    Cx<R>* shared = reinterpret_cast<Cx<R>*>(aligned_shared);
    const unsigned n2 = static_cast<unsigned>(a.n2), n3 = static_cast<unsigned>(a.n3), half = static_cast<unsigned>(a.half);
    const unsigned pitch = static_cast<unsigned>(a.pitch);
    const unsigned width = Sign < 0 ? n3 : half, points = n2 * width;  // complex numbers of a line and of the plane read
    const unsigned inv_width = Sign < 0 ? a.inv_n3 : a.inv_half;
    const Cx<R>* from = reinterpret_cast<const Cx<R>*>(in) + static_cast<long long>(blockIdx.x) * points;
    for (unsigned e0 = threadIdx.x; e0 < points; e0 += kAhead * blockDim.x) {
        Ahead<R> value;
#pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            const unsigned e = e0 + i * blockDim.x;
            if (e < points) value.put(i, from[e]);
        }
#pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            const unsigned e = e0 + i * blockDim.x;
            if (e < points) {
                const unsigned i2 = __umulhi(e, inv_width), i3 = e - i2 * width;
                shared[i2 * pitch + i3] = value[i];
            }
        }
    }
    const unsigned pairs = (n3 / 2 + 1) * n2;
    if (Sign < 0) {
        run_passes<R, Sign, false>(shared, Lines{n3, n2, 0u, a.inv_n2, 1u, pitch}, a.pass3, a.passes3, roots3, n2);
        // the points k and n3 - k of a line, a pair to a thread, to its components
        const R halved = static_cast<R>(0.5);
        for (unsigned w = threadIdx.x; w < pairs; w += blockDim.x) {
            const unsigned k = __umulhi(w, a.inv_n2), c = w - k * n2, partner = n3 - k;
            Cx<R>* line = shared + c * pitch;
            const unsigned at = static_cast<unsigned>(source3[k]);
            const unsigned with = k == 0 ? n3 : static_cast<unsigned>(source3[partner]);
            const Cx<R> z = line[at], y = k == 0 ? z : line[with];
            Cx<R> t = mul(post[k], Cx<R>{z.x - y.x, z.y + y.y});
            line[at] = {halved * (z.x + y.x + t.y), halved * (z.y - y.y - t.x)};
            if (partner != k) {
                t = mul(post[partner], Cx<R>{y.x - z.x, y.y + z.y});
                line[with] = {halved * (y.x + z.x + t.y), halved * (y.y - z.y - t.x)};
            }
        }
        run_passes<R, Sign, false>(shared, Lines{n2, half, 0u, a.inv_half, pitch, 1u}, a.pass2, a.passes2, roots2, half);
        Cx<R>* to = reinterpret_cast<Cx<R>*>(out) + static_cast<long long>(blockIdx.x) * (n2 * half);
        for (unsigned e = threadIdx.x; e < n2 * half; e += blockDim.x) {
            const unsigned f2 = __umulhi(e, a.inv_half), k = e - f2 * half;
            to[e] = shared[static_cast<unsigned>(source2[f2]) * pitch + (k == n3 ? n3 : static_cast<unsigned>(source3[k]))];
        }
    } else {
        run_passes<R, Sign, false>(shared, Lines{n2, half, 0u, a.inv_half, pitch, 1u}, a.pass2, a.passes2, roots2, half);
        // the components k and n3 - k of a line to the points of its complex
        // transform; the imaginary parts of the components 0 and n3 count for
        // nothing
        for (unsigned w = threadIdx.x; w < pairs; w += blockDim.x) {
            const unsigned k = __umulhi(w, a.inv_n2), c = w - k * n2, partner = n3 - k;
            Cx<R>* line = shared + c * pitch;
            Cx<R> x = line[k], y = line[partner];
            if (k == 0) x.y = y.y = static_cast<R>(0);
            const Cx<R> wk = post[k];
            Cx<R> t = mul(Cx<R>{wk.x, -wk.y}, Cx<R>{x.x - y.x, x.y + y.y});
            line[k] = {x.x + y.x - t.y, x.y - y.y + t.x};
            if (k != 0 && partner != k) {
                const Cx<R> wp = post[partner];
                t = mul(Cx<R>{wp.x, -wp.y}, Cx<R>{y.x - x.x, y.y + x.y});
                line[partner] = {y.x + x.x - t.y, y.y - x.y + t.x};
            }
        }
        run_passes<R, Sign, false>(shared, Lines{n3, n2, 0u, a.inv_n2, 1u, pitch}, a.pass3, a.passes3, roots3, n2);
        Cx<R>* to = reinterpret_cast<Cx<R>*>(out) + static_cast<long long>(blockIdx.x) * (n2 * n3);
        for (unsigned e = threadIdx.x; e < n2 * n3; e += blockDim.x) {
            const unsigned i2 = __umulhi(e, a.inv_n3), j = e - i2 * n3;
            to[e] = shared[static_cast<unsigned>(source2[i2]) * pitch + static_cast<unsigned>(source3[j])];
        }
    }
}

// The same of a plane of a real box whose lines have an odd number n3 of reals,
// through complex lines of n3 points: forward the reals with no imaginary
// part, of which the components k <= n3 / 2 are stored; inverse the components
// (f2, k) with their conjugates at (n2 - f2, n3 - k), of which the real parts
// are stored. half: n3 / 2 + 1.
template <class R, int Sign>
__global__ void odd_plane_kernel(const PlaneArgs a, const Cx<R>* __restrict__ roots2, const int* __restrict__ source2,
                                 const Cx<R>* __restrict__ roots3, const int* __restrict__ source3,
                                 const R* in, R* out) {
    extern __shared__ double aligned_shared[];
    Cx<R>* shared = reinterpret_cast<Cx<R>*>(aligned_shared);
    const unsigned n2 = static_cast<unsigned>(a.n2), n3 = static_cast<unsigned>(a.n3), half = static_cast<unsigned>(a.half);
    const unsigned pitch = static_cast<unsigned>(a.pitch);
    if (Sign < 0) {
        const R* from = in + static_cast<long long>(blockIdx.x) * (n2 * n3);
        for (unsigned e0 = threadIdx.x; e0 < n2 * n3; e0 += 2 * kAhead * blockDim.x) {
            R value[2 * kAhead];
#pragma unroll
            for (int i = 0; i < 2 * kAhead; ++i) {
                const unsigned e = e0 + i * blockDim.x;
                if (e < n2 * n3) value[i] = from[e];
            }
#pragma unroll
            for (int i = 0; i < 2 * kAhead; ++i) {
                const unsigned e = e0 + i * blockDim.x;
                if (e < n2 * n3) {
                    const unsigned i2 = __umulhi(e, a.inv_n3), i3 = e - i2 * n3;
                    shared[i2 * pitch + i3] = {value[i], static_cast<R>(0)};
                }
            }
        }
        run_passes<R, Sign, false>(shared, Lines{n3, n2, 0u, a.inv_n2, 1u, pitch}, a.pass3, a.passes3, roots3, n2);
        // the second axis of the columns that hold the components k < half alone
        run_passes<R, Sign, false>(shared, Lines{n2, half, 0u, a.inv_half, pitch, 1u}, a.pass2, a.passes2, roots2, half,
                                   source3);
        Cx<R>* to = reinterpret_cast<Cx<R>*>(out) + static_cast<long long>(blockIdx.x) * (n2 * half);
        for (unsigned e = threadIdx.x; e < n2 * half; e += blockDim.x) {
            const unsigned f2 = __umulhi(e, a.inv_half), k = e - f2 * half;
            to[e] = shared[static_cast<unsigned>(source2[f2]) * pitch + static_cast<unsigned>(source3[k])];
        }
    } else {
        const Cx<R>* from = reinterpret_cast<const Cx<R>*>(in) + static_cast<long long>(blockIdx.x) * (n2 * half);
        for (unsigned e0 = threadIdx.x; e0 < n2 * half; e0 += kAhead * blockDim.x) {
            Ahead<R> value;
#pragma unroll
            for (int i = 0; i < kAhead; ++i) {
                const unsigned e = e0 + i * blockDim.x;
                if (e < n2 * half) value.put(i, from[e]);
            }
#pragma unroll
            for (int i = 0; i < kAhead; ++i) {
                const unsigned e = e0 + i * blockDim.x;
                if (e < n2 * half) {
                    const unsigned f2 = __umulhi(e, a.inv_half), k = e - f2 * half;
                    shared[f2 * pitch + k] = value[i];
                }
            }
        }
        // the second axis of the columns given, whose conjugates are then the
        // columns n3 - k of each line
        run_passes<R, Sign, false>(shared, Lines{n2, half, 0u, a.inv_half, pitch, 1u}, a.pass2, a.passes2, roots2, half);
        for (unsigned w = threadIdx.x; w < n2 * (half - 1); w += blockDim.x) {
            const unsigned k = __umulhi(w, a.inv_n2), c = w - k * n2;
            const Cx<R> value = shared[c * pitch + k + 1];
            shared[c * pitch + n3 - k - 1] = {value.x, -value.y};
        }
        run_passes<R, Sign, false>(shared, Lines{n3, n2, 0u, a.inv_n2, 1u, pitch}, a.pass3, a.passes3, roots3, n2);
        R* to = out + static_cast<long long>(blockIdx.x) * (n2 * n3);
        for (unsigned e = threadIdx.x; e < n2 * n3; e += blockDim.x) {
            const unsigned i2 = __umulhi(e, a.inv_n3), j = e - i2 * n3;
            to[e] = shared[static_cast<unsigned>(source2[i2]) * pitch + static_cast<unsigned>(source3[j])].x;
        }
    }
}

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

// boxes (count boxes of points complex numbers) times field (points reals)
template <class R>
__global__ void field_kernel(long long total, long long points, const R* __restrict__ field, R* boxes) {
    const long long e = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
    if (e >= total) return;
    const R f = field[e % points];
    Cx<R>* box = reinterpret_cast<Cx<R>*>(boxes);
    box[e] = Cx<R>{f * box[e].x, f * box[e].y};
}

// The bytes of shared memory a block of the GPU can have: more than
// kMaxShared when a kernel asks (allow), on the NVIDIA GPUs that have it.
std::size_t most_shared() {
#if defined(MDAPY_GPU_HIP)
    return kMaxShared;
#else
    int device = 0, bytes = 0;
    check(cudaGetDevice(&device), "cudaGetDevice");
    check(cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device), "the shared memory of a block");
    return std::max(static_cast<std::size_t>(bytes), kMaxShared);
#endif
}

// A kernel may take as much shared memory as the GPU gives, more than
// kMaxShared.
template <class Kernel>
void allow([[maybe_unused]] Kernel kernel, [[maybe_unused]] std::size_t most) {
#if !defined(MDAPY_GPU_HIP)
    if (most > kMaxShared)
        check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(most)),
              "the shared memory of a block");
#endif
}

}  // namespace

struct BoxFft::Tables {
    int n = 0;
    std::vector<Pass> passes;
    // of the stream-ordered pool, as every array of the DFT: with HIP, cudaFree
    // (hipFree) would give the memory the pool keeps back to the device
    DeviceArray<Cx<double>> roots_memory;
    DeviceArray<Cx<float>> roots_single_memory;
    DeviceArray<int> source_memory;
    Cx<double>* roots = nullptr;
    Cx<float>* roots_single = nullptr;
    int* source = nullptr;

    explicit Tables(int size) : n(size), passes(fft::passes_of(size)) {
        const std::vector<Cx<double>> w = fft::roots_of<double>(n);
        const std::vector<Cx<float>> ws = fft::roots_of<float>(n);
        const std::vector<int> src = fft::places_of(n);
        roots_memory.upload(w.data(), w.size());
        roots_single_memory.upload(ws.data(), ws.size());
        source_memory.upload(src.data(), src.size());
        roots = roots_memory.data();
        roots_single = roots_single_memory.data();
        source = source_memory.data();
    }
    Tables(const Tables&) = delete;
    Tables& operator=(const Tables&) = delete;

    const Cx<double>* roots_of(double) const { return roots; }
    const Cx<float>* roots_of(float) const { return roots_single; }

    AxisArgs args() const {
        AxisArgs a{};
        a.n = n;
        a.half = n / 2 + 1;
        a.passes = static_cast<int>(passes.size());
        a.inv_n = n > 1 ? inverse_of(n) : 0u;
        a.inv_half = a.half > 1 ? inverse_of(a.half) : 0u;
        a.window = -1;
        a.kept = -1;
        a.field = nullptr;
        a.planes = -1;
        for (std::size_t i = 0; i < passes.size(); ++i) a.pass[i] = passes[i];
        return a;
    }
};

bool BoxFft::supported(const std::array<int, 3>& grid) noexcept {
    for (const int n : grid) {
        if (n < 2) return false;
        const std::vector<int> r = radices(n);
        if (r.empty() || r.size() > static_cast<std::size_t>(kMaxPasses)) return false;
        if (static_cast<std::size_t>(n | 1) * sizeof(Cx<double>) > kMaxShared) return false;
    }
    return true;
}

BoxFft::BoxFft(const std::array<int, 3>& grid) : grid_(grid) {
    if (!supported(grid)) throw std::invalid_argument("the sizes of a box must be products of 2, 3, 5 and 7");
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < i; ++j)
            if (grid[j] == grid[i]) tables_[i] = tables_[j];
        if (tables_[i] == nullptr) tables_[i] = new Tables(grid[i]);
    }
    // real boxes of an even third size go through complex lines of half of it
    if (grid[2] % 2 == 0 && grid[2] >= 4) half_ = new Tables(grid[2] / 2);
    most_shared_ = most_shared();
    plane_bytes_ = most_shared_;
#if !defined(MDAPY_GPU_HIP)
    int device = 0, major = 0, minor = 0;
    check(cudaGetDevice(&device), "cudaGetDevice");
    check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "the capability");
    check(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device), "the capability");
    narrow_ = major == 7 && minor == 0;
#endif
}

void BoxFft::set_plane_bytes(std::size_t bytes) { plane_bytes_ = std::min(bytes, most_shared_); }

BoxFft::~BoxFft() {
    for (int i = 0; i < 3; ++i) {
        bool shared = false;
        for (int j = 0; j < i; ++j) shared = shared || tables_[j] == tables_[i];
        if (!shared) delete tables_[i];
    }
    delete half_;
}

std::size_t BoxFft::points() const noexcept {
    return static_cast<std::size_t>(grid_[0]) * grid_[1] * grid_[2];
}

std::size_t BoxFft::spectrum() const noexcept {
    return static_cast<std::size_t>(grid_[0]) * grid_[1] * (grid_[2] / 2 + 1);
}

void BoxFft::tune(int precision, int kind, int log_lines, int threads) {
    tuned_[precision][kind][0] = log_lines;
    tuned_[precision][kind][1] = threads;
}

namespace {

// Lines of a block as a power of two and its threads, for lines of n points
// that take line bytes of shared memory each. Measured on an RTX A2000 (see
// tests/cpp/dft_fft_check.cu, sweep): blocks of at most 20 kB, so that several
// run on a multiprocessor at a time and the memory always has requests of
// theirs, and a thread to four points, 256 at most. narrow: eight lines at
// most and 256 threads, for lines of 64 points or more in double precision on
// a V100, measured there (Z2Z of 72^3 from 1.01 of cuFFT to 0.93, of 80^3 from
// 1.28 to 1.13).
void geometry(int n, std::size_t line, const int* tuned, bool narrow, int& log_c, int& threads) {
    log_c = 0;
    if (tuned[0] > 0)
        log_c = tuned[0];
    else
        while (log_c < (narrow ? 3 : 6) && (line << (log_c + 1)) <= 20000) ++log_c;
    while (log_c > 0 && (line << log_c) > kMaxShared) --log_c;
    if (tuned[1] > 0) {
        threads = tuned[1];
    } else if (narrow) {
        threads = 256;
    } else {
        const long long work = (static_cast<long long>(n) << log_c) / 4;
        threads = static_cast<int>(64 * ((work + 63) / 64));
        threads = threads < 64 ? 64 : threads > 256 ? 256 : threads;
    }
}

// The threads of a block that holds a plane of points: a multiple of 64 with
// eight points or more to a thread, 640 at most, that puts the most threads on
// a multiprocessor at a time, which its shared memory and its registers limit
// (measured on a GH200: Z2Z of 72^3 at 0.95 of cuFFT with 448 threads, two
// blocks a multiprocessor, and at 1.17 with 512, one block). Where the GPU
// does not tell, a thread to ten points, 128 to 512. The kernel is first
// let take the shared memory the GPU gives. Asked once of each kernel by a
// BoxFft, which keeps the answer: the calls wait for the driver, which the
// host threads of the k-points share.
template <class Kernel>
int plane_threads(Kernel kernel, [[maybe_unused]] std::size_t bytes, int points, std::size_t shared) {
    allow(kernel, shared);
#if !defined(MDAPY_GPU_HIP)
    int best = 0, most = 0;
    for (int threads = 128; threads <= 640 && (threads == 128 || threads <= points / 8); threads += 64) {
        int blocks = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, threads, bytes) != cudaSuccess) break;
        if (blocks * threads > most) {
            most = blocks * threads;
            best = threads;
        }
    }
    if (best > 0) return best;
    static_cast<void>(cudaGetLastError());
#endif
    const int threads = 64 * ((points / 10 + 63) / 64);
    return threads < 128 ? 128 : threads > 512 ? 512 : threads;
}

}  // namespace

// The lines along an axis whose points are stride apart, columns of them side
// by side in each of the planes.
template <class R, int Sign>
void BoxFft::strided(R* boxes, int axis, long long planes, long long columns, long long stride, int window,
                     int kept, const R* field, int window_planes) {
    if (!(axes_ & (1 << axis))) return;
    const Tables& t = *tables_[axis];
    AxisArgs a = t.args();
    a.window = window;
    a.kept = kept;
    a.field = field;
    a.planes = window_planes;
    a.n1 = grid_[0];
    int threads = 0;
    const std::size_t line = static_cast<std::size_t>(t.n) * sizeof(Cx<R>);
    geometry(t.n, line, tuned_[sizeof(R) == 4][kStrided], narrow_ && sizeof(R) == 8 && t.n >= 64, a.log_c, threads);
    a.sj = 1 << a.log_c;
    a.sc = 1;
    a.columns = static_cast<int>(columns);
    a.chunks = static_cast<int>((columns + (1 << a.log_c) - 1) >> a.log_c);
    a.stride = stride;
    a.plane = stride * t.n;
    if (axes_ & 8) a.passes = 0;
    axis_kernel<R, Sign, kStrided><<<static_cast<unsigned>(planes * a.chunks), threads, line << a.log_c>>>(
        a, t.roots_of(R{}), t.source, nullptr, boxes, boxes);
    check(cudaGetLastError(), "the transform of an axis");
}

// The lines along the third axis, one after the other: complex in place, or
// between reals and their components.
template <class R, int Sign, int Mode>
void BoxFft::contiguous(const R* in, R* out, long long lines, int window_planes) {
    if (!(axes_ & 4)) return;
    const bool halved = Mode == kHalfForward || Mode == kHalfInverse;
    const Tables& t = halved ? *half_ : *tables_[2];
    AxisArgs a = t.args();
    a.half = grid_[2] / 2 + 1;
    a.inv_half = inverse_of(a.half);
    a.sj = 1;
    // an odd number of points between the lines, see the top
    a.sc = (Mode == kHalfInverse ? a.half : t.n) | 1;
    a.lines = lines;
    int threads = 0;
    const std::size_t line = static_cast<std::size_t>(a.sc) * sizeof(Cx<R>);
    geometry(t.n, line, tuned_[sizeof(R) == 4][kContiguous], narrow_ && sizeof(R) == 8 && t.n >= 64, a.log_c, threads);
    // with the planes of a window, after the lines: where each line of the block starts
    a.planes = Mode == kContiguous ? window_planes : -1;
    const std::size_t start = a.planes >= 0 ? sizeof(long long) : 0;
    while (a.log_c > 0 && ((line + start) << a.log_c) > kMaxShared) --a.log_c;
    const std::size_t bases = start << a.log_c;
    a.n1 = grid_[0];
    a.n2 = grid_[1];
    if (axes_ & 8) a.passes = 0;
    const unsigned blocks = static_cast<unsigned>((lines + (1 << a.log_c) - 1) >> a.log_c);
    axis_kernel<R, Sign, Mode><<<blocks, threads, (line << a.log_c) + bases>>>(a, t.roots_of(R{}), t.source,
                                                                               tables_[2]->roots_of(R{}), in, out);
    check(cudaGetLastError(), "the transform of an axis");
}

// The third and the second axis of the planes of complex boxes in one kernel,
// when a plane fits the shared memory of a block; false when it does not.
template <class R, int Sign>
bool BoxFft::planes(R* boxes, long long count, int window) {
    if (!plane_fits<R>()) return false;
    const Tables &t2 = *tables_[1], &t3 = *tables_[2];
    const std::size_t bytes = static_cast<std::size_t>(t2.n) * (t3.n | 1) * sizeof(Cx<R>);
    PlaneArgs a{};
    a.n1 = grid_[0];
    a.window = window;
    a.n2 = t2.n;
    a.n3 = t3.n;
    a.pitch = t3.n | 1;
    a.inv_n2 = inverse_of(t2.n);
    a.inv_n3 = inverse_of(t3.n);
    a.passes2 = (axes_ & 8) ? 0 : static_cast<int>(t2.passes.size());
    a.passes3 = (axes_ & 8) ? 0 : static_cast<int>(t3.passes.size());
    for (std::size_t i = 0; i < t2.passes.size(); ++i) a.pass2[i] = t2.passes[i];
    for (std::size_t i = 0; i < t3.passes.size(); ++i) a.pass3[i] = t3.passes[i];
    int& threads = threads_[sizeof(R) == 4][Sign > 0][0];
    if (threads == 0) threads = plane_threads(plane_kernel<R, Sign>, bytes, t2.n * t3.n, most_shared_);
    const int tuned = tuned_[sizeof(R) == 4][2][1];
    const long long per = window >= 0 ? 2LL * window + 1 : grid_[0];  // planes of a box
    plane_kernel<R, Sign><<<static_cast<unsigned>(count * per), tuned > 0 ? tuned : threads, bytes>>>(
        a, t2.roots_of(R{}), t2.source, t3.roots_of(R{}), t3.source, boxes);
    check(cudaGetLastError(), "the transform of the planes");
    return true;
}

// The same of the planes of real boxes of an even third size: from the reals
// to their components and the second axis (Sign -1), or back.
template <class R, int Sign>
bool BoxFft::real_planes(const R* in, R* out, long long count) {
    if (grid_[2] % 2 == 1) {
        const Tables &t2 = *tables_[1], &t3 = *tables_[2];
        const std::size_t bytes = static_cast<std::size_t>(t2.n) * t3.n * sizeof(Cx<R>);
        if (bytes > plane_bytes_ || (axes_ & 6) != 6 || (axes_ & 16)) return false;
        PlaneArgs a{};
        a.window = -1;
        a.n2 = t2.n;
        a.n3 = t3.n;
        a.pitch = t3.n;
        a.inv_n2 = inverse_of(t2.n);
        a.inv_n3 = inverse_of(t3.n);
        a.half = t3.n / 2 + 1;
        a.inv_half = inverse_of(a.half);
        a.passes2 = (axes_ & 8) ? 0 : static_cast<int>(t2.passes.size());
        a.passes3 = (axes_ & 8) ? 0 : static_cast<int>(t3.passes.size());
        for (std::size_t i = 0; i < t2.passes.size(); ++i) a.pass2[i] = t2.passes[i];
        for (std::size_t i = 0; i < t3.passes.size(); ++i) a.pass3[i] = t3.passes[i];
        int& threads = threads_[sizeof(R) == 4][Sign > 0][1];
        if (threads == 0) threads = plane_threads(odd_plane_kernel<R, Sign>, bytes, t2.n * t3.n, most_shared_);
        const int tuned = tuned_[sizeof(R) == 4][2][1];
        odd_plane_kernel<R, Sign><<<static_cast<unsigned>(count * grid_[0]), tuned > 0 ? tuned : threads, bytes>>>(
            a, t2.roots_of(R{}), t2.source, t3.roots_of(R{}), t3.source, in, out);
        check(cudaGetLastError(), "the transform of the planes");
        return true;
    }
    if (half_ == nullptr) return false;
    const Tables &t2 = *tables_[1], &t3 = *half_;
    const int half = t3.n + 1;
    const std::size_t bytes = static_cast<std::size_t>(t2.n) * (half | 1) * sizeof(Cx<R>);
    if (bytes > plane_bytes_ || (axes_ & 6) != 6 || (axes_ & 16)) return false;
    PlaneArgs a{};
    a.window = -1;
    a.n2 = t2.n;
    a.n3 = t3.n;
    a.pitch = half | 1;
    a.inv_n2 = inverse_of(t2.n);
    a.inv_n3 = inverse_of(t3.n);
    a.half = half;
    a.inv_half = inverse_of(half);
    a.passes2 = (axes_ & 8) ? 0 : static_cast<int>(t2.passes.size());
    a.passes3 = (axes_ & 8) ? 0 : static_cast<int>(t3.passes.size());
    for (std::size_t i = 0; i < t2.passes.size(); ++i) a.pass2[i] = t2.passes[i];
    for (std::size_t i = 0; i < t3.passes.size(); ++i) a.pass3[i] = t3.passes[i];
    int& threads = threads_[sizeof(R) == 4][Sign > 0][1];
    if (threads == 0) threads = plane_threads(real_plane_kernel<R, Sign>, bytes, t2.n * half, most_shared_);
    const int tuned = tuned_[sizeof(R) == 4][2][1];
    real_plane_kernel<R, Sign><<<static_cast<unsigned>(count * grid_[0]), tuned > 0 ? tuned : threads, bytes>>>(a, t2.roots_of(R{}), t2.source, t3.roots_of(R{}), t3.source,
                                          tables_[2]->roots_of(R{}), in, out);
    check(cudaGetLastError(), "the transform of the planes");
    return true;
}

template <class R>
void BoxFft::complex_boxes(R* boxes, int count, int sign) {
    if (count < 1) return;
    const long long n1 = grid_[0], n2 = grid_[1], n3 = grid_[2];
    if (sign < 0) {
        if (!planes<R, -1>(boxes, count)) {
            contiguous<R, -1, kContiguous>(boxes, boxes, count * n1 * n2);
            strided<R, -1>(boxes, 1, count * n1, n3, n3);
        }
        strided<R, -1>(boxes, 0, count, n2 * n3, n2 * n3);
    } else {
        if (!planes<R, 1>(boxes, count)) {
            contiguous<R, 1, kContiguous>(boxes, boxes, count * n1 * n2);
            strided<R, 1>(boxes, 1, count * n1, n3, n3);
        }
        strided<R, 1>(boxes, 0, count, n2 * n3, n2 * n3);
    }
}

// Whether a plane of complex points fits a block and its kernel may run.
template <class R>
bool BoxFft::plane_fits() const {
    const std::size_t bytes = static_cast<std::size_t>(tables_[1]->n) * (tables_[2]->n | 1) * sizeof(Cx<R>);
    return bytes <= plane_bytes_ && (axes_ & 6) == 6 && !(axes_ & 16);
}

// complex_boxes of boxes of which only the planes within window of 0 matter:
// the inverse transforms those planes along the second and the third axis and
// reads them alone along the first, the others taken as zeros; the forward
// transforms every line along the first axis, then those planes alone. Without
// a kernel of planes, the lines of those planes along the third axis and the
// second, each in a kernel of its own.
template <class R>
void BoxFft::complex_window(R* boxes, int count, int sign, int window, const R* field) {
    if (count < 1) return;
    const long long n1 = grid_[0], n2 = grid_[1], n3 = grid_[2];
    const auto multiply = [&] {  // the boxes times the field, before a transform that cannot take it on its way
        if (field == nullptr) return;
        const long long points = n1 * n2 * n3, total = points * count;
        field_kernel<R><<<static_cast<unsigned>((total + 255) / 256), 256>>>(total, points, field, boxes);
        check(cudaGetLastError(), "the field of the boxes");
    };
    if (window < 0 || 2LL * window + 1 >= n1) {
        multiply();
        return complex_boxes(boxes, count, sign);
    }
    if (!plane_fits<R>()) {
        const long long planes = count * (2LL * window + 1);  // of the window
        if (sign > 0) {
            contiguous<R, 1, kContiguous>(boxes, boxes, planes * n2, window);
            strided<R, 1>(boxes, 1, planes, n3, n3, -1, -1, nullptr, window);
            strided<R, 1>(boxes, 0, count, n2 * n3, n2 * n3, window);
        } else {
            strided<R, -1>(boxes, 0, count, n2 * n3, n2 * n3, -1, window, field);
            strided<R, -1>(boxes, 1, planes, n3, n3, -1, -1, nullptr, window);
            contiguous<R, -1, kContiguous>(boxes, boxes, planes * n2, window);
        }
        return;
    }
    if (sign > 0) {
        planes<R, 1>(boxes, count, window);
        strided<R, 1>(boxes, 0, count, n2 * n3, n2 * n3, window);
    } else {
        strided<R, -1>(boxes, 0, count, n2 * n3, n2 * n3, -1, window, field);
        planes<R, -1>(boxes, count, window);
    }
}

template <class R>
void BoxFft::real_forward(const R* values, R* spectrum, int count, int window) {
    if (count < 1) return;
    const long long n1 = grid_[0], n2 = grid_[1], half = grid_[2] / 2 + 1;
    if (!real_planes<R, -1>(values, spectrum, count)) {
        if (half_ != nullptr)
            contiguous<R, -1, kHalfForward>(values, spectrum, count * n1 * n2);
        else
            contiguous<R, -1, kRealToComplex>(values, spectrum, count * n1 * n2);
        strided<R, -1>(spectrum, 1, count * n1, half, half);
    }
    strided<R, -1>(spectrum, 0, count, n2 * half, n2 * half, -1, window);
}

template <class R>
void BoxFft::real_inverse(R* spectrum, R* values, int count, int window) {
    if (count < 1) return;
    const long long n1 = grid_[0], n2 = grid_[1], half = grid_[2] / 2 + 1;
    strided<R, 1>(spectrum, 0, count, n2 * half, n2 * half, window);
    if (real_planes<R, 1>(spectrum, values, count)) return;
    strided<R, 1>(spectrum, 1, count * n1, half, half);
    if (half_ != nullptr)
        contiguous<R, 1, kHalfInverse>(spectrum, values, count * n1 * n2);
    else
        contiguous<R, 1, kComplexToReal>(spectrum, values, count * n1 * n2);
}

void BoxFft::forward(double* boxes, int count, int window, const double* field) {
    complex_window(boxes, count, -1, window, field);
}
void BoxFft::inverse(double* boxes, int count, int window) { complex_window<double>(boxes, count, 1, window, nullptr); }
void BoxFft::forward(float* boxes, int count, int window, const float* field) {
    complex_window(boxes, count, -1, window, field);
}
void BoxFft::inverse(float* boxes, int count, int window) { complex_window<float>(boxes, count, 1, window, nullptr); }
void BoxFft::forward(const double* values, double* spectrum, int count, int window) {
    real_forward(values, spectrum, count, window);
}
void BoxFft::inverse(double* spectrum, double* values, int count, int window) {
    real_inverse(spectrum, values, count, window);
}
void BoxFft::forward(const float* values, float* spectrum, int count, int window) {
    real_forward(values, spectrum, count, window);
}
void BoxFft::inverse(float* spectrum, float* values, int count, int window) {
    real_inverse(spectrum, values, count, window);
}

}  // namespace mdapy::dft
