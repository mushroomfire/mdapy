// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Fourier transforms of lines, many at once: the lines of a block lie side by
// side, point j of all of them together, so that the compiler works on them in
// vectors. By the self-sorting passes of Stockham, of radix 2, 3, 4, 5 and 7.

#pragma once

#include <cmath>
#include <cstddef>
#include <vector>

#include "core/parallel.h"

// The loop after it has no dependence from one turn to the next.
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpass-failed"  // without optimization
#define MDAPY_VECTORS _Pragma("clang loop vectorize(assume_safety)")
#elif defined(__GNUC__)
#define MDAPY_VECTORS _Pragma("GCC ivdep")
#elif defined(_MSC_VER)
#define MDAPY_VECTORS __pragma(loop(ivdep))
#else
#define MDAPY_VECTORS
#endif

namespace mdapy::analysis {

template <class Real>
class Lines {
public:
    // Lines of a block.
    static constexpr int kLanes = static_cast<int>(64 / sizeof(Real));

    // Whether n is a product of 2, 3, 5 and 7.
    static bool supported(int n) {
        if (n < 1) return false;
        for (const int p : {2, 3, 5, 7}) {
            while (n % p == 0) n /= p;
        }
        return n == 1;
    }

    explicit Lines(int n) : n_(n) {
        if (!supported(n)) {
            throw InvalidInput("a grid must be a product of 2, 3, 5 and 7");
        }
        int left = n, stride = 1;
        for (const int radix : {4, 2, 3, 5, 7}) {
            while (left % radix == 0) {
                Pass pass{radix, left / radix, stride, roots_.size()};
                for (int p = 0; p < pass.m; ++p) {
                    for (int k = 1; k < radix; ++k) {
                        const double angle = -2.0 * kPi * p * k / left;
                        roots_.push_back(static_cast<Real>(std::cos(angle)));
                        roots_.push_back(static_cast<Real>(std::sin(angle)));
                    }
                }
                passes_.push_back(pass);
                left /= radix;
                stride *= radix;
            }
        }
    }

    int size() const { return n_; }
    // Numbers of a block: for each point the real parts of the lines, then the
    // imaginary ones.
    std::size_t block() const { return static_cast<std::size_t>(n_) * 2 * kLanes; }

    // sum_j x_j exp(-2 pi i j k / n) for each line of data, or with inverse the
    // sum with exp(+...), neither scaled. The result is in data; other is as
    // large and overwritten.
    void transform(Real* data, Real* other, bool inverse) const {
        // with the real and the imaginary parts exchanged a transform is the
        // inverse one
        const int re = inverse ? kLanes : 0, im = inverse ? 0 : kLanes;
        Real *from = data, *to = other;
        for (const Pass& pass : passes_) {
            switch (pass.radix) {
                case 2: run<2>(pass, from, to, re, im); break;
                case 3: run<3>(pass, from, to, re, im); break;
                case 4: run<4>(pass, from, to, re, im); break;
                case 5: run<5>(pass, from, to, re, im); break;
                default: run<7>(pass, from, to, re, im); break;
            }
            Real* t = from;
            from = to;
            to = t;
        }
        if (from != data) {
            const std::size_t count = block();
            for (std::size_t i = 0; i < count; ++i) data[i] = other[i];
        }
    }

private:
    static constexpr double kPi = 3.14159265358979323846;

    struct Pass {
        int radix, m, stride;
        std::size_t roots;
    };

    // The points of a butterfly are kept in scalars of one line, so that the
    // compiler turns the loop over the lines into vectors that stay in registers.
    template <int Radix>
    void run(const Pass& pass, const Real* __restrict from, Real* __restrict to, int re,
             int im) const {
        constexpr int W = kLanes;
        const std::size_t s = static_cast<std::size_t>(pass.stride);
        const std::size_t m = static_cast<std::size_t>(pass.m);
        const std::size_t in = s * m * 2 * W, out = s * 2 * W;
        for (std::size_t p = 0; p < m; ++p) {
            Real w[2 * Radix] = {1};
            for (int k = 1; k < Radix; ++k) {
                w[2 * k] = roots_[pass.roots + p * 2 * (Radix - 1) + 2 * static_cast<std::size_t>(k - 1)];
                w[2 * k + 1] = roots_[pass.roots + p * 2 * (Radix - 1) + 2 * static_cast<std::size_t>(k - 1) + 1];
            }
            for (std::size_t q = 0; q < s; ++q) {
                const Real* at = from + (q + s * p) * 2 * W;
                Real* put = to + (q + s * Radix * p) * 2 * W;
                MDAPY_VECTORS
                for (int l = 0; l < W; ++l) {
                    Real xr[Radix], xi[Radix];
                    for (std::size_t i = 0; i < Radix; ++i) {
                        xr[i] = at[i * in + static_cast<std::size_t>(re + l)];
                        xi[i] = at[i * in + static_cast<std::size_t>(im + l)];
                    }
                    butterfly(xr, xi);
                    put[re + l] = xr[0];
                    put[im + l] = xi[0];
                    for (std::size_t k = 1; k < Radix; ++k) {
                        const Real a = w[2 * k], b = w[2 * k + 1];
                        put[k * out + static_cast<std::size_t>(re + l)] = xr[k] * a - xi[k] * b;
                        put[k * out + static_cast<std::size_t>(im + l)] = xr[k] * b + xi[k] * a;
                    }
                }
            }
        }
    }

    // y_k = sum_i x_i exp(-2 pi i i k / Radix), in place
    static void butterfly(Real (&xr)[2], Real (&xi)[2]) {
        const Real r = xr[0] - xr[1], i = xi[0] - xi[1];
        xr[0] += xr[1];
        xi[0] += xi[1];
        xr[1] = r;
        xi[1] = i;
    }
    static void butterfly(Real (&xr)[4], Real (&xi)[4]) {
        const Real ar = xr[0] + xr[2], ai = xi[0] + xi[2];
        const Real br = xr[0] - xr[2], bi = xi[0] - xi[2];
        const Real cr = xr[1] + xr[3], ci = xi[1] + xi[3];
        const Real dr = xr[1] - xr[3], di = xi[1] - xi[3];
        xr[0] = ar + cr;
        xi[0] = ai + ci;
        xr[1] = br + di;
        xi[1] = bi - dr;
        xr[2] = ar - cr;
        xi[2] = ai - ci;
        xr[3] = br - di;
        xi[3] = bi + dr;
    }
    // Odd primes, by the sums and the differences of the points i and Radix - i,
    // written out, for compilers do not make vectors of loops over them.
    static void butterfly(Real (&xr)[3], Real (&xi)[3]) {
        constexpr Real c = Real(-0.5), s = Real(0.86602540378443864676);
        const Real sr = xr[1] + xr[2], si = xi[1] + xi[2];
        const Real dr = s * (xr[1] - xr[2]), di = s * (xi[1] - xi[2]);
        const Real er = xr[0] + c * sr, ei = xi[0] + c * si;
        xr[0] += sr;
        xi[0] += si;
        xr[1] = er + di;
        xi[1] = ei - dr;
        xr[2] = er - di;
        xi[2] = ei + dr;
    }
    static void butterfly(Real (&xr)[5], Real (&xi)[5]) {
        constexpr Real c1 = Real(0.30901699437494742410), c2 = Real(-0.80901699437494742410);
        constexpr Real s1 = Real(0.95105651629515357212), s2 = Real(0.58778525229247312917);
        const Real ar = xr[1] + xr[4], ai = xi[1] + xi[4], br = xr[2] + xr[3], bi = xi[2] + xi[3];
        const Real cr = xr[1] - xr[4], ci = xi[1] - xi[4], dr = xr[2] - xr[3], di = xi[2] - xi[3];
        const Real er = xr[0] + c1 * ar + c2 * br, ei = xi[0] + c1 * ai + c2 * bi;
        const Real fr = xr[0] + c2 * ar + c1 * br, fi = xi[0] + c2 * ai + c1 * bi;
        const Real gr = s1 * ci + s2 * di, gi = s1 * cr + s2 * dr;
        const Real hr = s2 * ci - s1 * di, hi = s2 * cr - s1 * dr;
        xr[0] += ar + br;
        xi[0] += ai + bi;
        xr[1] = er + gr;
        xi[1] = ei - gi;
        xr[2] = fr + hr;
        xi[2] = fi - hi;
        xr[3] = fr - hr;
        xi[3] = fi + hi;
        xr[4] = er - gr;
        xi[4] = ei + gi;
    }
    static void butterfly(Real (&xr)[7], Real (&xi)[7]) {
        constexpr Real c1 = Real(0.62348980185873353053), c2 = Real(-0.22252093395631440429);
        constexpr Real c3 = Real(-0.90096886790241912624), s1 = Real(0.78183148246802980871);
        constexpr Real s2 = Real(0.97492791218182360702), s3 = Real(0.43388373911755812048);
        const Real ar = xr[1] + xr[6], ai = xi[1] + xi[6], br = xr[2] + xr[5], bi = xi[2] + xi[5];
        const Real cr = xr[3] + xr[4], ci = xi[3] + xi[4], dr = xr[1] - xr[6], di = xi[1] - xi[6];
        const Real er = xr[2] - xr[5], ei = xi[2] - xi[5], fr = xr[3] - xr[4], fi = xi[3] - xi[4];
        const Real pr = xr[0] + c1 * ar + c2 * br + c3 * cr, pi = xi[0] + c1 * ai + c2 * bi + c3 * ci;
        const Real qr = xr[0] + c2 * ar + c3 * br + c1 * cr, qi = xi[0] + c2 * ai + c3 * bi + c1 * ci;
        const Real rr = xr[0] + c3 * ar + c1 * br + c2 * cr, ri = xi[0] + c3 * ai + c1 * bi + c2 * ci;
        const Real ur = s1 * di + s2 * ei + s3 * fi, ui = s1 * dr + s2 * er + s3 * fr;
        const Real vr = s2 * di - s3 * ei - s1 * fi, vi = s2 * dr - s3 * er - s1 * fr;
        const Real wr = s3 * di - s1 * ei + s2 * fi, wi = s3 * dr - s1 * er + s2 * fr;
        xr[0] += ar + br + cr;
        xi[0] += ai + bi + ci;
        xr[1] = pr + ur;
        xi[1] = pi - ui;
        xr[2] = qr + vr;
        xi[2] = qi - vi;
        xr[3] = rr + wr;
        xi[3] = ri - wi;
        xr[4] = rr - wr;
        xi[4] = ri + wi;
        xr[5] = qr - vr;
        xi[5] = qi + vi;
        xr[6] = pr - ur;
        xi[6] = pi + ui;
    }

    int n_;
    std::vector<Pass> passes_;
    std::vector<Real> roots_;
};

}  // namespace mdapy::analysis

#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#undef MDAPY_VECTORS
