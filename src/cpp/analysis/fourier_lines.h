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

    template <int Radix>
    void run(const Pass& pass, const Real* from, Real* to, int re, int im) const {
        constexpr int W = kLanes;
        const std::size_t s = static_cast<std::size_t>(pass.stride);
        const std::size_t m = static_cast<std::size_t>(pass.m);
        // cos and sin of 2 pi k / Radix
        Real c[Radix], sn[Radix];
        for (int k = 0; k < Radix; ++k) {
            c[k] = static_cast<Real>(std::cos(2.0 * kPi * k / Radix));
            sn[k] = static_cast<Real>(std::sin(2.0 * kPi * k / Radix));
        }
        for (std::size_t p = 0; p < m; ++p) {
            const Real* w = roots_.data() + pass.roots + p * 2 * (Radix - 1);
            for (std::size_t q = 0; q < s; ++q) {
                Real xr[Radix][W], xi[Radix][W];
                for (int i = 0; i < Radix; ++i) {
                    const Real* at = from + (q + s * (p + static_cast<std::size_t>(i) * m)) * 2 * W;
                    for (int l = 0; l < W; ++l) xr[i][l] = at[re + l];
                    for (int l = 0; l < W; ++l) xi[i][l] = at[im + l];
                }
                butterfly<Radix>(xr, xi, c, sn);
                for (int k = 0; k < Radix; ++k) {
                    Real* at = to + (q + s * (Radix * p + static_cast<std::size_t>(k))) * 2 * W;
                    if (k == 0 || p == 0) {
                        for (int l = 0; l < W; ++l) at[re + l] = xr[k][l];
                        for (int l = 0; l < W; ++l) at[im + l] = xi[k][l];
                    } else {
                        const Real a = w[2 * (k - 1)], b = w[2 * (k - 1) + 1];
                        for (int l = 0; l < W; ++l) at[re + l] = xr[k][l] * a - xi[k][l] * b;
                        for (int l = 0; l < W; ++l) at[im + l] = xr[k][l] * b + xi[k][l] * a;
                    }
                }
            }
        }
    }

    // y_k = sum_i x_i exp(-2 pi i i k / Radix), in place
    template <int Radix>
    static void butterfly(Real (&xr)[Radix][kLanes], Real (&xi)[Radix][kLanes],
                          const Real* c, const Real* sn) {
        constexpr int W = kLanes;
        if constexpr (Radix == 2) {
            for (int l = 0; l < W; ++l) {
                const Real r = xr[0][l] - xr[1][l], i = xi[0][l] - xi[1][l];
                xr[0][l] += xr[1][l];
                xi[0][l] += xi[1][l];
                xr[1][l] = r;
                xi[1][l] = i;
            }
        } else if constexpr (Radix == 4) {
            for (int l = 0; l < W; ++l) {
                const Real ar = xr[0][l] + xr[2][l], ai = xi[0][l] + xi[2][l];
                const Real br = xr[0][l] - xr[2][l], bi = xi[0][l] - xi[2][l];
                const Real cr = xr[1][l] + xr[3][l], ci = xi[1][l] + xi[3][l];
                const Real dr = xr[1][l] - xr[3][l], di = xi[1][l] - xi[3][l];
                xr[0][l] = ar + cr;
                xi[0][l] = ai + ci;
                xr[1][l] = br + di;
                xi[1][l] = bi - dr;
                xr[2][l] = ar - cr;
                xi[2][l] = ai - ci;
                xr[3][l] = br - di;
                xi[3][l] = bi + dr;
            }
        } else {
            // an odd prime, by the sums and the differences of i and Radix - i
            constexpr int half = (Radix - 1) / 2;
            Real sr[half][W], si[half][W], dr[half][W], di[half][W], x0r[W], x0i[W];
            for (int i = 1; i <= half; ++i) {
                for (int l = 0; l < W; ++l) {
                    sr[i - 1][l] = xr[i][l] + xr[Radix - i][l];
                    si[i - 1][l] = xi[i][l] + xi[Radix - i][l];
                    dr[i - 1][l] = xr[i][l] - xr[Radix - i][l];
                    di[i - 1][l] = xi[i][l] - xi[Radix - i][l];
                }
            }
            for (int l = 0; l < W; ++l) {
                x0r[l] = xr[0][l];
                x0i[l] = xi[0][l];
            }
            for (int i = 0; i < half; ++i) {
                for (int l = 0; l < W; ++l) {
                    xr[0][l] += sr[i][l];
                    xi[0][l] += si[i][l];
                }
            }
            for (int k = 1; k <= half; ++k) {
                Real er[W], ei[W], fr[W] = {}, fi[W] = {};
                for (int l = 0; l < W; ++l) {
                    er[l] = x0r[l];
                    ei[l] = x0i[l];
                }
                for (int i = 1; i <= half; ++i) {
                    const Real a = c[(i * k) % Radix], b = sn[(i * k) % Radix];
                    for (int l = 0; l < W; ++l) {
                        er[l] += a * sr[i - 1][l];
                        ei[l] += a * si[i - 1][l];
                        fr[l] += b * di[i - 1][l];
                        fi[l] -= b * dr[i - 1][l];
                    }
                }
                for (int l = 0; l < W; ++l) {
                    xr[k][l] = er[l] + fr[l];
                    xi[k][l] = ei[l] + fi[l];
                    xr[Radix - k][l] = er[l] - fr[l];
                    xi[Radix - k][l] = ei[l] - fi[l];
                }
            }
        }
    }

    int n_;
    std::vector<Pass> passes_;
    std::vector<Real> roots_;
};

}  // namespace mdapy::analysis
