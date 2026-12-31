// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Transforms of lines in the shared memory of a block, for the kernels that load
// them there: decimation in frequency (Gentleman-Sande), a pass per radix, in
// place, from the natural order to one that places_of gives. A pass of radix r
// on sub-sequences of length L = r m replaces x[j + p m], p < r, by
//     y_q = (sum_p x[j + p m] w_r^(p q)) w_L^(j q),   w_k = exp(s 2 pi i / k),
// at j + q m, after which sub-sequence q holds the components q + r f' of the
// sequence; the last pass (m = 1) has no roots to multiply by.
//
// Nothing here depends on the size of a warp or of a wavefront: the threads of
// a block share the work by their index, and meet at barriers of the block.

#pragma once

#include <cmath>
#include <vector>

#include "cuda/portable.cuh"

namespace mdapy::fft {

constexpr int kMaxPasses = 12;
constexpr int kAhead = 4;  // loads of a thread on their way at a time

template <class R>
struct Cx {
    R x, y;
};

// The kAhead complex values of a thread on their way from global memory, as
// two arrays of reals: the clang of ROCm copies a Cx<double> by memcpy, and
// an array of them stayed in scratch memory instead of registers, each load
// waiting for the one before.
template <class R>
struct Ahead {
    R x[kAhead], y[kAhead];
    __device__ __forceinline__ void put(int i, const Cx<R>& v) {
        x[i] = v.x;
        y[i] = v.y;
    }
    __device__ __forceinline__ Cx<R> operator[](int i) const { return Cx<R>{x[i], y[i]}; }
};

struct Pass {
    int radix;       // r
    int m;           // L / r
    int length;      // L
    int step;        // n / L: w_L^k is root k step of the n
    unsigned inv_m;  // ceil(2^32 / m), for m > 1
};

// cos and sin of 2 pi k / p for p = 3, 5, 7
__host__ __device__ constexpr double unit_cos(int p, int k) {
    return p == 3   ? (k == 0 ? 1.0 : -0.5)
           : p == 5 ? (k == 0 ? 1.0 : (k == 1 || k == 4) ? 0.3090169943749474241022934 : -0.8090169943749474241022934)
                    : (k == 0               ? 1.0
                       : (k == 1 || k == 6) ? 0.6234898018587335305250049
                       : (k == 2 || k == 5) ? -0.2225209339563144042889026
                                            : -0.9009688679024191262361023);
}

__host__ __device__ constexpr double unit_sin(int p, int k) {
    return p == 3   ? (k == 0 ? 0.0 : k == 1 ? 0.8660254037844386467637232 : -0.8660254037844386467637232)
           : p == 5 ? (k == 0   ? 0.0
                       : k == 1 ? 0.9510565162951535721164393
                       : k == 2 ? 0.5877852522924731291687059
                       : k == 3 ? -0.5877852522924731291687059
                                : -0.9510565162951535721164393)
                    : (k == 0   ? 0.0
                       : k == 1 ? 0.7818314824680298087084445
                       : k == 2 ? 0.9749279121818236070181317
                       : k == 3 ? 0.4338837391175581204757683
                       : k == 4 ? -0.4338837391175581204757683
                       : k == 5 ? -0.9749279121818236070181317
                                : -0.7818314824680298087084445);
}

template <class R>
__device__ __forceinline__ Cx<R> add(const Cx<R> a, const Cx<R> b) {
    return {a.x + b.x, a.y + b.y};
}

template <class R>
__device__ __forceinline__ Cx<R> sub(const Cx<R> a, const Cx<R> b) {
    return {a.x - b.x, a.y - b.y};
}

template <class R>
__device__ __forceinline__ Cx<R> mul(const Cx<R> a, const Cx<R> b) {
    return {a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x};
}

// a times s i
template <class R, int Sign>
__device__ __forceinline__ Cx<R> times_i(const Cx<R> a) {
    return Sign > 0 ? Cx<R>{-a.y, a.x} : Cx<R>{a.y, -a.x};
}

// y_q = sum_p x_p w_4^(p q) of four values
template <class R, int Sign>
__device__ __forceinline__ void four(Cx<R>& x0, Cx<R>& x1, Cx<R>& x2, Cx<R>& x3) {
    const Cx<R> a = add(x0, x2), b = sub(x0, x2), c = add(x1, x3), d = times_i<R, Sign>(sub(x1, x3));
    x0 = add(a, c);
    x1 = add(b, d);
    x2 = sub(a, c);
    x3 = sub(b, d);
}

// y_q = sum_p x_p w_3^(p q) of three values
template <class R, int Sign>
__device__ __forceinline__ void three(Cx<R>& x0, Cx<R>& x1, Cx<R>& x2) {
    const Cx<R> s = add(x1, x2), d = sub(x1, x2);
    const R h = static_cast<R>(0.8660254037844386467637232);
    const Cx<R> e = {x0.x - static_cast<R>(0.5) * s.x, x0.y - static_cast<R>(0.5) * s.y};
    const Cx<R> g = times_i<R, Sign>(Cx<R>{h * d.x, h * d.y});
    x0 = add(x0, s);
    x1 = add(e, g);
    x2 = sub(e, g);
}

// y_q = sum_p x_p w_r^(p q), in place
template <class R, int Sign, int Radix>
__device__ __forceinline__ void butterfly(Cx<R>* x) {
    if (Radix == 9) {
        // two levels of three: the values j, j + 3, j + 6 to three, those of
        // q times w_9^(j q); then each three of a q to the components q + 3 f
        const R s = static_cast<R>(Sign);
        const Cx<R> w1 = {static_cast<R>(0.7660444431189780352023927), s * static_cast<R>(0.6427876096865393263226434)};
        const Cx<R> w2 = {static_cast<R>(0.1736481776669303488517166), s * static_cast<R>(0.9848077530122080593667430)};
        const Cx<R> w4 = {static_cast<R>(-0.9396926207859083840541093), s * static_cast<R>(0.3420201433256687330440996)};
        three<R, Sign>(x[0], x[3], x[6]);
        three<R, Sign>(x[1], x[4], x[7]);
        three<R, Sign>(x[2], x[5], x[8]);
        x[4] = mul(x[4], w1);
        x[5] = mul(x[5], w2);
        x[7] = mul(x[7], w2);
        x[8] = mul(x[8], w4);
        three<R, Sign>(x[0], x[1], x[2]);
        three<R, Sign>(x[3], x[4], x[5]);
        three<R, Sign>(x[6], x[7], x[8]);
        // component q + 3 f is at 3 q + f
        Cx<R> t = x[1];
        x[1] = x[3];
        x[3] = t;
        t = x[2];
        x[2] = x[6];
        x[6] = t;
        t = x[5];
        x[5] = x[7];
        x[7] = t;
    } else if (Radix == 2) {
        const Cx<R> a = x[0];
        x[0] = add(a, x[1]);
        x[1] = sub(a, x[1]);
    } else if (Radix == 4) {
        four<R, Sign>(x[0], x[1], x[2], x[3]);
    } else if (Radix == 8) {
        // the even components from x_p + x_(p + 4), the odd ones from
        // (x_p - x_(p + 4)) w_8^p
        const R h = static_cast<R>(0.7071067811865475244008444);
        Cx<R> a0 = add(x[0], x[4]), a1 = add(x[1], x[5]), a2 = add(x[2], x[6]), a3 = add(x[3], x[7]);
        Cx<R> b0 = sub(x[0], x[4]);
        const Cx<R> d1 = sub(x[1], x[5]), d3 = sub(x[3], x[7]);
        Cx<R> b2 = times_i<R, Sign>(sub(x[2], x[6]));
        const R s = static_cast<R>(Sign);
        Cx<R> b1 = {h * (d1.x - s * d1.y), h * (s * d1.x + d1.y)};
        Cx<R> b3 = {h * (-d3.x - s * d3.y), h * (s * d3.x - d3.y)};
        four<R, Sign>(a0, a1, a2, a3);
        four<R, Sign>(b0, b1, b2, b3);
        x[0] = a0;
        x[1] = b0;
        x[2] = a1;
        x[3] = b1;
        x[4] = a2;
        x[5] = b2;
        x[6] = a3;
        x[7] = b3;
    } else {
        // an odd prime: with a_p = x_p + x_(r - p) and b_p = x_p - x_(r - p),
        // y_q = x_0 + sum_p a_p cos(2 pi p q / r) + s i sum_p b_p sin(2 pi p q / r)
        // and y_(r - q) its partner with the other sign
        constexpr int half = (Radix - 1) / 2;
        Cx<R> a[half > 0 ? half : 1], b[half > 0 ? half : 1];
#pragma unroll
        for (int p = 1; p <= half; ++p) {
            a[p - 1] = add(x[p], x[Radix - p]);
            b[p - 1] = sub(x[p], x[Radix - p]);
        }
        const Cx<R> x0 = x[0];
        Cx<R> sum = x0;
#pragma unroll
        for (int p = 0; p < half; ++p) sum = add(sum, a[p]);
        x[0] = sum;
#pragma unroll
        for (int q = 1; q <= half; ++q) {
            Cx<R> even = x0, odd = {static_cast<R>(0), static_cast<R>(0)};
#pragma unroll
            for (int p = 1; p <= half; ++p) {
                const R c = static_cast<R>(unit_cos(Radix, (p * q) % Radix));
                const R s = static_cast<R>(unit_sin(Radix, (p * q) % Radix));
                even.x += c * a[p - 1].x;
                even.y += c * a[p - 1].y;
                odd.x += s * b[p - 1].x;
                odd.y += s * b[p - 1].y;
            }
            const Cx<R> turned = times_i<R, Sign>(odd);
            x[q] = add(even, turned);
            x[Radix - q] = sub(even, turned);
        }
    }
}

// The lines of a block in shared memory: count of them of n points, point j of
// line c at j sj + c sc. The count is a power of two (log) or not (inverse:
// ceil(2^32 / count), count > 1).
struct Lines {
    unsigned n, count, log, inverse, sj, sc;
};

// One pass over the lines of a block.
// place: nullptr, or where each of the lines counted is among the lines of
// shared memory, when only some of them are transformed.
template <class R, int Sign, int Radix, bool PowerOfTwo>
__device__ __forceinline__ void run_pass(Cx<R>* shared, const Lines l, const Pass ps, const Cx<R>* __restrict__ roots,
                                         unsigned valid, const int* __restrict__ place = nullptr) {
    const unsigned items = (l.n / Radix) * l.count;
    const unsigned d = static_cast<unsigned>(ps.m) * l.sj;
    for (unsigned w = threadIdx.x; w < items; w += blockDim.x) {
        const unsigned u = PowerOfTwo ? w >> l.log : __umulhi(w, l.inverse);
        const unsigned c = PowerOfTwo ? w & (l.count - 1u) : w - u * l.count;
        if (c >= valid) continue;
        unsigned k = u, j = 0;
        if (ps.m > 1) {
            k = __umulhi(u, ps.inv_m);
            j = u - k * static_cast<unsigned>(ps.m);
        }
        Cx<R>* at = shared + (k * static_cast<unsigned>(ps.length) + j) * l.sj +
                    (place == nullptr ? c : static_cast<unsigned>(place[c])) * l.sc;
        Cx<R> x[Radix];
#pragma unroll
        for (int q = 0; q < Radix; ++q) x[q] = at[q * d];
        butterfly<R, Sign, Radix>(x);
        at[0] = x[0];
        if (ps.m > 1) {
            const unsigned t = j * static_cast<unsigned>(ps.step);
#pragma unroll
            for (int q = 1; q < Radix; ++q) {
                Cx<R> root = roots[q * t];
                if (Sign > 0) root.y = -root.y;
                at[q * d] = mul(x[q], root);
            }
        } else {
#pragma unroll
            for (int q = 1; q < Radix; ++q) at[q * d] = x[q];
        }
    }
}

// Every pass of the lines of a block, each after a barrier.
template <class R, int Sign, bool PowerOfTwo>
__device__ __forceinline__ void run_passes(Cx<R>* shared, const Lines l, const Pass* pass, int passes,
                                           const Cx<R>* __restrict__ roots, unsigned valid,
                                           const int* __restrict__ place = nullptr) {
    for (int p = 0; p < passes; ++p) {
        MDAPY_SYNC_BLOCK();
        const Pass ps = pass[p];
        switch (ps.radix) {
            case 2: run_pass<R, Sign, 2, PowerOfTwo>(shared, l, ps, roots, valid, place); break;
            case 3: run_pass<R, Sign, 3, PowerOfTwo>(shared, l, ps, roots, valid, place); break;
            case 4: run_pass<R, Sign, 4, PowerOfTwo>(shared, l, ps, roots, valid, place); break;
            case 5: run_pass<R, Sign, 5, PowerOfTwo>(shared, l, ps, roots, valid, place); break;
            case 7: run_pass<R, Sign, 7, PowerOfTwo>(shared, l, ps, roots, valid, place); break;
            case 8: run_pass<R, Sign, 8, PowerOfTwo>(shared, l, ps, roots, valid, place); break;
            default: run_pass<R, Sign, 9, PowerOfTwo>(shared, l, ps, roots, valid, place); break;
        }
    }
    MDAPY_SYNC_BLOCK();
}

// The step back of a pass of the other sign, but for a factor of the radix: of
// what forward passes of -Sign left, in their order, this makes the transform of
// Sign in the natural one when the passes are undone from the last to the first
// (decimation in time).
template <class R, int Sign, int Radix, bool PowerOfTwo>
__device__ __forceinline__ void undo_pass(Cx<R>* shared, const Lines l, const Pass ps,
                                          const Cx<R>* __restrict__ roots, unsigned valid) {
    const unsigned items = (l.n / Radix) * l.count;
    const unsigned d = static_cast<unsigned>(ps.m) * l.sj;
    for (unsigned w = threadIdx.x; w < items; w += blockDim.x) {
        const unsigned u = PowerOfTwo ? w >> l.log : __umulhi(w, l.inverse);
        const unsigned c = PowerOfTwo ? w & (l.count - 1u) : w - u * l.count;
        if (c >= valid) continue;
        unsigned k = u, j = 0;
        if (ps.m > 1) {
            k = __umulhi(u, ps.inv_m);
            j = u - k * static_cast<unsigned>(ps.m);
        }
        Cx<R>* at = shared + (k * static_cast<unsigned>(ps.length) + j) * l.sj + c * l.sc;
        Cx<R> x[Radix];
        x[0] = at[0];
        const unsigned t = j * static_cast<unsigned>(ps.step);
#pragma unroll
        for (int q = 1; q < Radix; ++q) {
            x[q] = at[q * d];
            if (ps.m > 1) {
                Cx<R> root = roots[q * t];
                if (Sign > 0) root.y = -root.y;
                x[q] = mul(x[q], root);
            }
        }
        butterfly<R, Sign, Radix>(x);
#pragma unroll
        for (int q = 0; q < Radix; ++q) at[q * d] = x[q];
    }
}

// Every pass undone, the last first, each after a barrier.
template <class R, int Sign, bool PowerOfTwo>
__device__ __forceinline__ void undo_passes(Cx<R>* shared, const Lines l, const Pass* pass, int passes,
                                            const Cx<R>* __restrict__ roots, unsigned valid) {
    for (int p = passes - 1; p >= 0; --p) {
        MDAPY_SYNC_BLOCK();
        const Pass ps = pass[p];
        switch (ps.radix) {
            case 2: undo_pass<R, Sign, 2, PowerOfTwo>(shared, l, ps, roots, valid); break;
            case 3: undo_pass<R, Sign, 3, PowerOfTwo>(shared, l, ps, roots, valid); break;
            case 4: undo_pass<R, Sign, 4, PowerOfTwo>(shared, l, ps, roots, valid); break;
            case 5: undo_pass<R, Sign, 5, PowerOfTwo>(shared, l, ps, roots, valid); break;
            case 7: undo_pass<R, Sign, 7, PowerOfTwo>(shared, l, ps, roots, valid); break;
            case 8: undo_pass<R, Sign, 8, PowerOfTwo>(shared, l, ps, roots, valid); break;
            default: undo_pass<R, Sign, 9, PowerOfTwo>(shared, l, ps, roots, valid); break;
        }
    }
    MDAPY_SYNC_BLOCK();
}

// The radices of the passes of a line of n points, the largest last (the pass
// that multiplies by no root); empty if n has another prime than 2, 3, 5, 7.
inline std::vector<int> radices(int n) {
    int twos = 0, counts[3] = {0, 0, 0};
    const int primes[3] = {3, 5, 7};
    while (n % 2 == 0) n /= 2, ++twos;
    for (int i = 0; i < 3; ++i)
        while (n % primes[i] == 0) n /= primes[i], ++counts[i];
    if (n != 1) return {};
    int eights = 0, fours = 0, two = 0;
    while (twos >= 3 && twos != 4) twos -= 3, ++eights;
    fours = twos / 2;
    two = twos % 2;
    std::vector<int> out;
    out.insert(out.end(), two, 2);
    out.insert(out.end(), counts[0] % 2, 3);
    out.insert(out.end(), fours, 4);
    out.insert(out.end(), counts[1], 5);
    out.insert(out.end(), counts[2], 7);
    out.insert(out.end(), eights, 8);
    out.insert(out.end(), counts[0] / 2, 9);
    return out;
}

inline unsigned inverse_of(int n) {  // ceil(2^32 / n), n > 1
    return static_cast<unsigned>(((1ull << 32) + static_cast<unsigned long long>(n) - 1) / static_cast<unsigned long long>(n));
}

// The passes of a line of n points in their order.
inline std::vector<Pass> passes_of(int n) {
    std::vector<Pass> passes;
    int length = n;
    for (const int radix : radices(n)) {
        Pass pass{};
        pass.radix = radix;
        pass.m = length / radix;
        pass.length = length;
        pass.step = n / length;
        pass.inv_m = pass.m > 1 ? inverse_of(pass.m) : 0u;
        passes.push_back(pass);
        length = pass.m;
    }
    return passes;
}

// exp(-2 pi i k / n), k < n.
template <class R>
std::vector<Cx<R>> roots_of(int n) {
    std::vector<Cx<R>> roots(static_cast<std::size_t>(n));
    const long double two_pi = 6.283185307179586476925286766559005768L;
    for (int k = 0; k < n; ++k) {
        const long double angle = two_pi * static_cast<long double>(k) / static_cast<long double>(n);
        roots[k] = {static_cast<R>(std::cos(angle)), static_cast<R>(-std::sin(angle))};
    }
    return roots;
}

// The place of each component f of a line of n points after the passes: place
// p = d_1 n / r_1 + d_2 n / (r_1 r_2) + ... holds component
// f = d_1 + r_1 (d_2 + r_2 (...)).
inline std::vector<int> places_of(int n) {
    const std::vector<int> r = radices(n);
    std::vector<int> places(static_cast<std::size_t>(n));
    for (int p = 0; p < n; ++p) {
        int f = 0, weight = 1, rest = p, length = n;
        for (const int radix : r) {
            length /= radix;
            f += weight * (rest / length);
            rest %= length;
            weight *= radix;
        }
        places[f] = p;
    }
    return places;
}

}  // namespace mdapy::fft
