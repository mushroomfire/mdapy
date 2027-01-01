// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The moves of one classical spin, compiled by the host compiler, by nvcc and as HIP
// alike. The energy of spin i with the others held is
//
//     E(e) = -h . e - k (e . axis)^2 + constant,
//
// h the field of the others and of a magnet, k its easy axis. Each move leaves the
// distribution exp(-beta E) over the sphere as it is:
//
// - heat bath: e' is drawn from exp(beta h . e'), whatever e is, and taken with
//   min(1, exp(beta k [(e' . axis)^2 - (e . axis)^2])), the ratio of Metropolis and
//   Hastings for such a proposal. The cosine with h comes from inverting its
//   distribution: 1 - c = -ln(1 - w (1 - exp(-2 x))) / x, x = beta |h|, w uniform.
// - over-relaxation: half a turn about h, its own inverse, which keeps h . e; taken
//   with the same probability, always without an easy axis.
// - Metropolis: with even odds a step to a direction drawn uniformly from the cap
//   1 - e . e' < width about e, as likely as its reverse; or the mirror image in the
//   plane across the axis, its own inverse. Heat bath alone may not get to where a
//   strong axis across the field holds a spin.
//
// Spins without a bond between them, those of a color, do not change each other's h,
// so that moving them all at once is moving them in turn.

#pragma once

#include <cmath>
#include <cstdint>

#include "core/index.h"
#include "core/philox.h"

namespace mdapy::monte_carlo {

constexpr std::uint64_t kSpinStream = 11;  // of the random numbers, besides those of draw.h

// What moved, as the places of the counts of SpinChain::run: twice each, the moves
// tried and those accepted.
enum SpinMove { kHeatBath = 0, kOverRelaxation = 1, kCone = 2, kMirror = 3, kSpinMoves = 4 };

// The bonds of the spins: those of spin i are at first(i) + p stride, p < count(i).
struct SpinView {
    std::int64_t n;
    std::int64_t stride;          // 1, or that between the bonds of a spin on the device
    const std::int64_t* offsets;  // (n + 1), on the processor
    const std::int32_t* counts;   // (n), on the device
    const index_t* neighbors;
    const double* couplings;    // J, eV, every pair counted twice in the energy
    const std::int32_t* kinds;  // the tensor each bond adds to J in table, or null
    const double* table;        // (kinds, 9) eV
    const double* fields;       // (n, 3) eV, of a magnet
    const double* anisotropy;   // (n) eV, or null without any
    const double* axes;         // (n, 3) unit vectors
    const std::int64_t* ids;    // (n) by which each draws its random numbers

    MDAPY_HOST_DEVICE std::int64_t first(std::int64_t i) const {
        return offsets != nullptr ? offsets[i] : i;
    }
    MDAPY_HOST_DEVICE std::int64_t count(std::int64_t i) const {
        return offsets != nullptr ? offsets[i + 1] - offsets[i] : counts[i];
    }
};

// Adds J e of bond at to sum.
MDAPY_HOST_DEVICE inline void add_bond(const SpinView& s, std::int64_t at, const double* e,
                                       double* sum) {
    const double c = s.couplings[at];
    sum[0] += c * e[0];
    sum[1] += c * e[1];
    sum[2] += c * e[2];
    if (s.kinds != nullptr) {
        const double* t = s.table + 9 * static_cast<std::int64_t>(s.kinds[at]);
        sum[0] += t[0] * e[0] + t[1] * e[1] + t[2] * e[2];
        sum[1] += t[3] * e[0] + t[4] * e[1] + t[5] * e[2];
        sum[2] += t[6] * e[0] + t[7] * e[1] + t[8] * e[2];
    }
}

// The field h on spin i in eV: twice the exchange with its neighbors, and the magnet;
// with spin other, if there is one, pointing along instead.
MDAPY_HOST_DEVICE inline void spin_field(const SpinView& s, const double* spins, std::int64_t i,
                                         double* h, std::int64_t other = -1,
                                         const double* instead = nullptr) {
    double sum[3] = {0.0, 0.0, 0.0};
    const std::int64_t first = s.first(i), count = s.count(i);
    for (std::int64_t p = 0; p < count; ++p) {
        const std::int64_t at = first + p * s.stride;
        const auto j = static_cast<std::int64_t>(s.neighbors[at]);
        add_bond(s, at, j == other ? instead : spins + 3 * j, sum);
    }
    for (int a = 0; a < 3; ++a) {
        h[a] = 2.0 * sum[a] + s.fields[3 * i + a];
    }
}

MDAPY_HOST_DEVICE inline double dot3(const double* a, const double* b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

// The unit vector along a + b u + c v, u and v two unit vectors across the unit
// vector a and each other (Duff et al., J. Comput. Graph. Tech. 6, 1 (2017)).
MDAPY_HOST_DEVICE inline void from_frame(const double* a, double along, double b, double c,
                                         double* out) {
    const double sign = a[2] < 0.0 ? -1.0 : 1.0;
    const double d = -1.0 / (sign + a[2]);
    const double ab = a[0] * a[1] * d;
    const double u[3] = {1.0 + sign * a[0] * a[0] * d, sign * ab, -sign * a[0]};
    const double v[3] = {ab, sign + a[1] * a[1] * d, -a[1]};
    for (int k = 0; k < 3; ++k) {
        out[k] = along * a[k] + b * u[k] + c * v[k];
    }
    const double scale = 1.0 / std::sqrt(dot3(out, out));
    for (int k = 0; k < 3; ++k) {
        out[k] *= scale;
    }
}

// The direction whose cosine with the unit vector a is 1 - gap, at the azimuth of word.
MDAPY_HOST_DEVICE inline void off_axis(const double* a, double gap, std::uint64_t word,
                                       double* out) {
    constexpr double kTwoPi = 6.283185307179586476925;
    gap = gap < 2.0 ? gap : 2.0;
    gap = gap > 0.0 ? gap : 0.0;
    const double sine = std::sqrt(gap * (2.0 - gap));
    const double angle = kTwoPi * random::open_uniform(word);
    from_frame(a, 1.0 - gap, sine * std::cos(angle), sine * std::sin(angle), out);
}

// Whether a change with this logarithm of its ratio is taken.
MDAPY_HOST_DEVICE inline bool taken(double ratio, std::uint64_t word) {
    return ratio >= 0.0 || std::log(random::open_uniform(word)) < ratio;
}

// The logarithm of the ratio that the easy axis of spin i gives a change from e to next.
MDAPY_HOST_DEVICE inline double axis_ratio(const SpinView& s, std::int64_t i, double beta,
                                           const double* e, const double* next) {
    if (s.anisotropy == nullptr) {
        return 0.0;
    }
    const double* axis = s.axes + 3 * i;
    const double was = dot3(e, axis), is = dot3(next, axis);
    return beta * s.anisotropy[i] * (is - was) * (is + was);
}

// What a pass does to a spin: the move tried, and whether it was accepted, 2 move +
// accepted; -1 where there was nothing to try.
template <int Move>
MDAPY_HOST_DEVICE inline int move_spin(const SpinView& s, std::int64_t i, double beta,
                                       double width, std::uint64_t seed, std::uint64_t sweep,
                                       std::uint64_t pass, double* spins) {
    if (Move == kCone && s.anisotropy[i] == 0.0) {
        return -1;
    }
    double* e = spins + 3 * i;
    double h[3], next[3];
    spin_field(s, spins, i, h);
    const random::Block words =
        random::philox({{static_cast<std::uint64_t>(s.ids[i]), sweep, pass, 0}}, seed, kSpinStream);
    const std::uint64_t* w = words.v;
    int move = Move;
    double ratio = 0.0;
    if (Move == kHeatBath) {
        const double size = std::sqrt(dot3(h, h));
        const double x = beta * size;
        const double u = random::open_uniform(w[0]);
        if (x > 0.0) {
            const double unit[3] = {h[0] / size, h[1] / size, h[2] / size};
            off_axis(unit, -std::log1p(u * std::expm1(-2.0 * x)) / x, w[1], next);
        } else {
            const double z[3] = {0.0, 0.0, 1.0};
            off_axis(z, 2.0 * u, w[1], next);
        }
    } else if (Move == kOverRelaxation) {
        const double h2 = dot3(h, h);
        if (!(h2 > 0.0)) {
            return -1;
        }
        const double twice = 2.0 * dot3(h, e) / h2;
        for (int a = 0; a < 3; ++a) {
            next[a] = twice * h[a] - e[a];
        }
        const double scale = 1.0 / std::sqrt(dot3(next, next));
        for (int a = 0; a < 3; ++a) {
            next[a] *= scale;
        }
    } else {
        if ((w[3] >> 63) != 0) {
            move = kMirror;
            const double* axis = s.axes + 3 * i;
            const double twice = 2.0 * dot3(e, axis);
            for (int a = 0; a < 3; ++a) {
                next[a] = e[a] - twice * axis[a];
            }
        } else {
            off_axis(e, width * random::open_uniform(w[0]), w[1], next);
        }
        ratio = beta * ((next[0] - e[0]) * h[0] + (next[1] - e[1]) * h[1] + (next[2] - e[2]) * h[2]);
    }
    ratio += axis_ratio(s, i, beta, e, next);
    if (!taken(ratio, w[2])) {
        return 2 * move;
    }
    e[0] = next[0];
    e[1] = next[1];
    e[2] = next[2];
    return 2 * move + 1;
}

// The energy of spin i in eV, half that of its bonds, and its torque e x (-dE/de).
MDAPY_HOST_DEVICE inline double spin_energy(const SpinView& s, const double* spins, std::int64_t i,
                                            double* torque) {
    const double* e = spins + 3 * i;
    const double* f = s.fields + 3 * i;
    double h[3];
    spin_field(s, spins, i, h);
    double energy = -0.5 * (dot3(e, h) + dot3(e, f));
    if (s.anisotropy != nullptr) {
        const double* axis = s.axes + 3 * i;
        const double along = dot3(e, axis), pull = 2.0 * s.anisotropy[i] * along;
        energy -= s.anisotropy[i] * along * along;
        for (int a = 0; a < 3; ++a) {
            h[a] += pull * axis[a];
        }
    }
    torque[0] = e[1] * h[2] - e[2] * h[1];
    torque[1] = e[2] * h[0] - e[0] * h[2];
    torque[2] = e[0] * h[1] - e[1] * h[0];
    return energy;
}

}  // namespace mdapy::monte_carlo
