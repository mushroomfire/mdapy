// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The move of an atom in force-bias Monte Carlo (Mees, Pourtois, Neyts, Thijsse and
// Stesmans, Phys. Rev. B 85, 134301 (2012); Bal and Neyts, J. Chem. Phys. 141,
// 204104 (2014)), the same on the processor and on the GPU. Along each axis
// the atom moves by xi D, D its largest move, xi of [-1, 1] with the density
//   p(xi) = (exp(g (2 xi + 1)) - exp(-g)) / (exp(g) - exp(-g)),  xi < 0
//           (exp(g) - exp(g (2 xi - 1))) / (exp(g) - exp(-g)),  xi > 0
// where g = F D / (2 kT). It is drawn as what it is: a window of width D is put
// over the atom, the atom at a uniform place in it, and the new place is drawn
// in the window from Boltzmann's distribution of the constant force F. Two places
// are in a window together as often from the one as from the other, so for
// a constant force the move keeps detailed balance, whatever D.

#pragma once

#include <cmath>
#include <cstdint>

#include "core/philox.h"

namespace mdapy::monte_carlo {

constexpr std::uint64_t kForceBiasStream = 12;  // of the random numbers

// xi from two numbers of (0, 1]: of the window, and of the place in it. y, from
// the end of the window the force points to, has the density exp(-2 |g| y).
// xi goes through g = 0 without a jump, so that forces that differ by their
// rounding give moves that do.
MDAPY_HOST_DEVICE inline double biased(double g, double u, double v) {
    const double a = 2.0 * std::fabs(g);
    const double w = g < 0.0 ? 1.0 - v : v;
    // w may round to 1, where a large a gives an infinite y
    const double y = a > 0.0 ? std::fmin(-std::log1p(w * std::expm1(-a)) / a, 1.0) : w;
    return (u - 0.5) + (g < 0.0 ? y - 0.5 : 0.5 - y);
}

// The largest move of an atom of a mass, that of the lightest being most. Square
// roots alone, which every processor rounds alike.
MDAPY_HOST_DEVICE inline double reach_of(double most, double lightest, double mass) {
    return most * std::sqrt(std::sqrt(lightest / mass));
}

// The move of atom index, the draw-th of a seed, along the axes of the system
// whose bits are set in axes, up to reach along each; its force f and its move d
// are in the frame of the dynamics, whose vectors are those of the system times r.
MDAPY_HOST_DEVICE inline void force_bias_move(std::uint64_t seed, std::uint64_t index,
                                              std::uint64_t draw, double kt, double reach, int axes,
                                              const double r[9], const double f[3], double d[3]) {
    const random::Block first = random::philox({{index, draw, 0, 0}}, seed, kForceBiasStream);
    const random::Block second = random::philox({{index, draw, 1, 0}}, seed, kForceBiasStream);
    const std::uint64_t words[6] = {first.v[0], first.v[1],  first.v[2],
                                    first.v[3], second.v[0], second.v[1]};
    d[0] = d[1] = d[2] = 0.0;
    for (int a = 0; a < 3; ++a) {
        if (((axes >> a) & 1) == 0) continue;
        const double along = f[0] * r[3 * a] + f[1] * r[3 * a + 1] + f[2] * r[3 * a + 2];
        const double xi = biased(along * reach / (2.0 * kt), random::open_uniform(words[2 * a]),
                                 random::open_uniform(words[2 * a + 1]));
        for (int k = 0; k < 3; ++k) d[k] += xi * reach * r[3 * a + k];
    }
}

// The sum over those axes of the square of the force along each times reach.
MDAPY_HOST_DEVICE inline double pull_square(double reach, int axes, const double r[9],
                                            const double f[3]) {
    double sum = 0.0;
    for (int a = 0; a < 3; ++a) {
        if (((axes >> a) & 1) == 0) continue;
        const double pull = reach * (f[0] * r[3 * a] + f[1] * r[3 * a + 1] + f[2] * r[3 * a + 2]);
        sum += pull * pull;
    }
    return sum;
}

}  // namespace mdapy::monte_carlo
