// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Brownian motion inside a sphere whose surface ends it. Lengths are in units of the
// radius b and times t as tau = D t / b^2, D from <r^2> = 6 D t. A walk from the center
// is still inside with the chance
//
//   S(tau) = 2 sum_(n>0) (-1)^(n+1) exp(-n^2 pi^2 tau)
//          = 1 - 2 / sqrt(pi tau) sum_(k>=0) exp(-(2k + 1)^2 / (4 tau)),
//
// the second form for short times. The density of its place, given that it is inside, is
//
//   p(r) ~ 1/r sum_n n sin(n pi r) exp(-n^2 pi^2 tau)
//        ~ 1/r sum_k (r + 2k) exp(-(r + 2k)^2 / (4 tau)).

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>

#include "core/philox.h"

namespace mdapy::monte_carlo {

using Vector = std::array<double, 3>;

// A stream of random numbers of its own for each seed and run. What it gives next depends
// on the number of blocks drawn alone.
class Random {
public:
    Random(std::uint64_t seed, std::uint64_t stream, std::uint64_t run, std::uint64_t blocks)
        : seed_(seed), stream_(stream), run_(run), blocks_(blocks) {}
    double uniform() {
        if (used_ == 4) {
            words_ = random::philox({{blocks_++, run_, 0, 0}}, seed_, stream_);
            used_ = 0;
        }
        return random::open_uniform(words_.v[used_++]);
    }
    double exponential() { return -std::log(uniform()); }
    std::uint64_t below(std::size_t n) {
        return std::min(static_cast<std::uint64_t>(uniform() * static_cast<double>(n)), static_cast<std::uint64_t>(n) - 1);
    }
    Vector direction() {
        const double z = 2 * uniform() - 1, a = 2 * std::numbers::pi * uniform();
        const double q = std::sqrt(1 - z * z);
        return {q * std::cos(a), q * std::sin(a), z};
    }
    // Begins a new block, so that the numbers go on from blocks() alone.
    std::uint64_t blocks() {
        used_ = 4;
        return blocks_;
    }

private:
    std::uint64_t seed_, stream_, run_, blocks_;
    random::Block words_{};
    int used_ = 4;
};

inline double still_inside(double tau) {
    if (tau < 0.1) {
        double sum = 0;
        for (const int k : {5, 3, 1}) sum += std::exp(-k * k / (4 * tau));
        return 1 - 2 / std::sqrt(std::numbers::pi * tau) * sum;
    }
    double sum = 0;
    for (int n = 7; n > 0; --n) {
        sum += (n % 2 == 1 ? 2 : -2) * std::exp(-n * n * std::numbers::pi * std::numbers::pi * tau);
    }
    return sum;
}

// The time at which the walk is still inside with the chance u.
inline double time_inside(double u) {
    constexpr double kSquare = std::numbers::pi * std::numbers::pi;
    constexpr std::size_t kTable = 4096, kEdge = 16;
    const auto solve = [](double chance) {
        double low = 1e-4, high = 1;  // the chance is above 1 - 1e-300 before
        while (high - low > 1e-15 * high) {
            const double middle = (low + high) / 2;
            if (middle <= low || middle >= high) break;
            (still_inside(middle) > chance ? low : high) = middle;
        }
        return (low + high) / 2;
    };
    static const auto table = [&] {
        std::array<double, kTable + 1> t{};
        for (std::size_t i = kEdge / 2; i <= kTable - kEdge / 2; ++i) {
            t[i] = solve(static_cast<double>(i) / kTable);
        }
        return t;
    }();
    const double place = u * kTable;
    const auto i = static_cast<std::size_t>(place);
    if (i < kEdge) return -std::log(u / 2) / kSquare;  // one term is left, to 1e-10
    if (i >= kTable - kEdge) return solve(u);
    // the cubic through four values
    const double x = place - static_cast<double>(i);
    const double* const t = &table[i];
    return -x * (x - 1) * (x - 2) / 6 * t[-1] + (x + 1) * (x - 1) * (x - 2) / 2 * t[0] -
           (x + 1) * x * (x - 2) / 2 * t[1] + (x + 1) * x * (x - 1) / 6 * t[2];
}

// The distance from the center at tau, given that the walk is still inside.
inline double distance_inside(double tau, Random& random) {
    using std::numbers::pi;
    if (tau < 0.1) {  // a free walk, kept with the ratio of the densities
        for (;;) {
            const double a = -4 * tau * std::log(random.uniform()), z = std::cos(2 * pi * random.uniform());
            const double r = std::sqrt(a + -4 * tau * std::log(random.uniform()) * z * z);
            if (r >= 1) continue;
            double ratio = 1;
            for (const double k : {2.0, 4.0, 6.0}) {
                const double up = k * (k + 2 * r) / (4 * tau), down = k * (k - 2 * r) / (4 * tau);
                if (r > 1e-6) {
                    ratio += ((r + k) * std::exp(-up) + (r - k) * std::exp(-down)) / r;
                } else {
                    ratio += 2 * (1 - k * k / (2 * tau)) * std::exp(-k * k / (4 * tau));
                }
            }
            if (random.uniform() < ratio) return r;
        }
    }
    std::array<double, 7> weight;
    double most = 0;
    for (int n = 1; n < 8; ++n) {
        const double w = n * std::exp(-(n * n - 1) * pi * pi * tau);
        weight[static_cast<std::size_t>(n - 1)] = w;
        most += n * w;
    }
    for (;;) {
        const double r = random.uniform(), first = std::sin(pi * r);
        if (random.uniform() * 0.5793 > r * first) continue;  // 0.5793 is above every r sin(pi r)
        double sum = 0;
        for (int n = 1; n < 8; ++n) sum += weight[static_cast<std::size_t>(n - 1)] * std::sin(n * pi * r);
        if (random.uniform() * most * first < sum) return r;
    }
}

}  // namespace mdapy::monte_carlo
