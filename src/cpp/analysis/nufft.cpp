// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "analysis/nufft.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <vector>

namespace mdapy::analysis {
namespace {

constexpr double kTwoPi = 6.283185307179586476925;
constexpr int kMostWidth = 16;

// The index i modulo n, from 0 to n - 1, for i not below -n.
inline std::int64_t wrap(std::int64_t i, std::int64_t n) {
    i %= n;
    return i < 0 ? i + n : i;
}

// The position u of a point along one axis in steps of the grid, from 0 to
// below n, the first point first of the grid it reaches, and the kernel at
// the width points from it.
inline void footprint(double f, std::int64_t n, int width, double beta, std::int64_t& first,
                      double* kernel) {
    f -= std::floor(f);
    double u = f * static_cast<double>(n);
    if (u >= static_cast<double>(n)) {
        u -= static_cast<double>(n);
    }
    const double half = 0.5 * width;
    first = static_cast<std::int64_t>(std::ceil(u - half));
    for (int a = 0; a < width; ++a) {
        const double z = (static_cast<double>(first + a) - u) / half;
        const double s = 1.0 - z * z;
        kernel[a] = s > 0.0 ? std::exp(beta * (std::sqrt(s) - 1.0)) : 0.0;
    }
}

}  // namespace

void spread_es(const double* fractional, std::int64_t n, const double* strength,
               const std::int64_t* shift, const std::int64_t* grid, int width, double beta,
               double* values, const Control& control) {
    if (width < 2 || width > kMostWidth) {
        throw InvalidInput("the width of the kernel must be from 2 to 16 points");
    }
    const std::int64_t g0 = grid[0];
    const std::int64_t g1 = grid[1];
    const std::int64_t g2 = grid[2];
    if (g0 < width || g1 < width || g2 < width) {
        throw InvalidInput("the grid must be at least as wide as the kernel");
    }
    const std::int64_t plane = g1 * g2;
    parallel_for(
        g0, 1,
        [&](std::int64_t begin, std::int64_t end) {
            std::memset(values + 2 * begin * plane, 0,
                        static_cast<std::size_t>(2 * (end - begin) * plane) * sizeof(double));
        },
        stage(control, 0, 3));
    // slabs along the first axis, an even number of them, each at least one
    // point wider than the kernel when there are more than two: the points of
    // slabs two apart never reach the same point of the grid, so the even
    // slabs spread at once, then the odd ones
    const std::int64_t slabs = 2 * std::max<std::int64_t>(1, g0 / (2 * (width + 1)));
    std::vector<std::int64_t> slab_at(static_cast<std::size_t>(g0));
    for (std::int64_t s = 0; s < slabs; ++s) {
        const std::int64_t begin = s * g0 / slabs;
        const std::int64_t end = (s + 1) * g0 / slabs;
        for (std::int64_t x = begin; x < end; ++x) {
            slab_at[static_cast<std::size_t>(x)] = s;
        }
    }
    // the points of each slab in blocks of the other two axes, blocks in
    // order and the points of a block in theirs, so that points spread one
    // after the other reach nearby points of the grid
    constexpr std::int64_t kBlock = 8;
    const std::int64_t blocks1 = (g1 + kBlock - 1) / kBlock;
    const std::int64_t blocks2 = (g2 + kBlock - 1) / kBlock;
    const std::int64_t keys = slabs * blocks1 * blocks2;
    const auto cell = [](double f, std::int64_t g) {
        f -= std::floor(f);
        const auto i = static_cast<std::int64_t>(f * static_cast<double>(g));
        return std::min(std::max<std::int64_t>(i, 0), g - 1);
    };
    std::vector<std::int64_t> key(static_cast<std::size_t>(n));
    std::vector<std::int64_t> start(static_cast<std::size_t>(keys) + 1, 0);
    for (std::int64_t j = 0; j < n; ++j) {
        const double* f = fractional + 3 * j;
        const std::int64_t s = slab_at[static_cast<std::size_t>(cell(f[0], g0))];
        const std::int64_t k =
            (s * blocks1 + cell(f[1], g1) / kBlock) * blocks2 + cell(f[2], g2) / kBlock;
        key[static_cast<std::size_t>(j)] = k;
        ++start[static_cast<std::size_t>(k) + 1];
    }
    for (std::int64_t k = 0; k < keys; ++k) {
        start[static_cast<std::size_t>(k) + 1] += start[static_cast<std::size_t>(k)];
    }
    std::vector<std::int64_t> order(static_cast<std::size_t>(n));
    {
        std::vector<std::int64_t> next(start.begin(), start.end() - 1);
        for (std::int64_t j = 0; j < n; ++j) {
            const auto k = static_cast<std::size_t>(key[static_cast<std::size_t>(j)]);
            order[static_cast<std::size_t>(next[k]++)] = j;
        }
    }
    const std::int64_t per_slab = blocks1 * blocks2;
    for (int phase = 0; phase < 2; ++phase) {
        parallel_for(
            slabs / 2, 1,
            [&](std::int64_t begin, std::int64_t end) {
                double kx[kMostWidth], ky[kMostWidth], kz[kMostWidth];
                std::int64_t ys[kMostWidth], zs[kMostWidth];
                for (std::int64_t pair = begin; pair < end; ++pair) {
                    const std::int64_t s = 2 * pair + phase;
                    for (std::int64_t p = start[static_cast<std::size_t>(s * per_slab)];
                         p < start[static_cast<std::size_t>((s + 1) * per_slab)]; ++p) {
                        const std::int64_t j = order[static_cast<std::size_t>(p)];
                        const double* f = fractional + 3 * j;
                        std::int64_t x0, y0, z0;
                        footprint(f[0], g0, width, beta, x0, kx);
                        footprint(f[1], g1, width, beta, y0, ky);
                        footprint(f[2], g2, width, beta, z0, kz);
                        // the phase of the shift, from the fractional part of
                        // shift . f so that large shifts keep their precision
                        double turns = 0.0;
                        for (int e = 0; e < 3; ++e) {
                            const double fe = f[e] - std::floor(f[e]);
                            const double t = static_cast<double>(shift[e]) * fe;
                            turns += t - std::floor(t);
                        }
                        const double angle = -kTwoPi * (turns - std::floor(turns));
                        const double re = strength[j] * std::cos(angle);
                        const double im = strength[j] * std::sin(angle);
                        for (int a = 0; a < width; ++a) {
                            ys[a] = wrap(y0 + a, g1);
                            zs[a] = wrap(z0 + a, g2);
                        }
                        for (int a = 0; a < width; ++a) {
                            double* slice = values + 2 * wrap(x0 + a, g0) * plane;
                            for (int b = 0; b < width; ++b) {
                                double* row = slice + 2 * ys[b] * g2;
                                const double w = kx[a] * ky[b];
                                const double wre = re * w;
                                const double wim = im * w;
                                for (int c = 0; c < width; ++c) {
                                    double* point = row + 2 * zs[c];
                                    point[0] += wre * kz[c];
                                    point[1] += wim * kz[c];
                                }
                            }
                        }
                    }
                }
            },
            stage(control, 1 + phase, 3));
    }
}

}  // namespace mdapy::analysis
