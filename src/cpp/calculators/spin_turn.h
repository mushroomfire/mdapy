// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The turn of one magnetic moment and the exchange of a pair, compiled by the
// host compiler, by nvcc and as HIP alike, so that the processor
// (calculators/spin.cpp) and the GPU (cuda/spin.cu) turn the moments the same.

#pragma once

#include <cmath>

#include "core/philox.h"

namespace mdapy::calculators {

// How a moment turns: for the time h in ps, by its rotation or, with cayley,
// by the Cayley transform of it; its rate taken at the middle of the turn by
// at most iterations passes more than the first (0: at its start); the
// damping of a bath; the easy axis, 2 anisotropy (e . axis) axis its pull.
struct SpinTurn {
    double h;
    bool cayley;
    int iterations;
    double damping;
    double anisotropy;
    double axis[3];
};

// Turns the direction e of a moment that the pull (3) in eV of the others and
// of the field turns at rate, in rad/(ps eV), with the noise (3) of a bath in
// rad/ps or null: see spin_sweep of calculators/spin.h.
MDAPY_HOST_DEVICE inline void spin_turn(const SpinTurn& t, double rate, const double* pull,
                                        const double* noise, double* e) {
    const double h = t.h;
    const double h2 = h * h;
    const double gilbert = 1.0 / (1.0 + t.damping * t.damping);
    const bool bath = t.damping != 0.0 || noise != nullptr;
    // whether the rate of the moment changes with the moment itself
    const bool implicit = t.iterations > 0 && (t.anisotropy != 0.0 || t.damping != 0.0);
    const double from[3] = {e[0], e[1], e[2]};
    double at[3] = {e[0], e[1], e[2]};  // where the rate is taken
    double to[3] = {e[0], e[1], e[2]};
    for (int pass = 0;; ++pass) {
        const double along =
            2.0 * t.anisotropy * (at[0] * t.axis[0] + at[1] * t.axis[1] + at[2] * t.axis[2]);
        double w[3];
        for (int a = 0; a < 3; ++a) {
            w[a] = rate * (pull[a] + along * t.axis[a]);
        }
        if (bath) {
            // the damping turns the moment toward its field: -alpha w x e
            const double toward[3] = {w[1] * at[2] - w[2] * at[1], w[2] * at[0] - w[0] * at[2],
                                      w[0] * at[1] - w[1] * at[0]};
            for (int a = 0; a < 3; ++a) {
                w[a] -= t.damping * toward[a];
                if (noise != nullptr) {
                    w[a] += noise[a];
                }
                w[a] *= gilbert;
            }
        }
        const double w2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
        const double dot = w[0] * from[0] + w[1] * from[1] + w[2] * from[2];
        const double cross[3] = {w[1] * from[2] - w[2] * from[1], w[2] * from[0] - w[0] * from[2],
                                 w[0] * from[1] - w[1] * from[0]};
        if (t.cayley) {
            const double scale = 1.0 / (1.0 + 0.25 * w2 * h2);
            for (int a = 0; a < 3; ++a) {
                to[a] =
                    (from[a] + h * cross[a] + 0.5 * h2 * (w[a] * dot - 0.5 * from[a] * w2)) * scale;
            }
        } else {
            // Rodrigues: e cos + (k x e) sin + k (k . e)(1 - cos), k = w / |w|,
            // with sin(x)/x and (1 - cos x)/x^2 from their series for a small angle
            const double x2 = w2 * h2;
            double sinc, cosc;
            if (x2 < 1e-8) {
                sinc = 1.0 - x2 / 6.0;
                cosc = 0.5 - x2 / 24.0;
            } else {
                const double x = std::sqrt(x2);
                sinc = std::sin(x) / x;
                const double half = std::sin(0.5 * x);
                cosc = 2.0 * half * half / x2;
            }
            const double c = 1.0 - x2 * cosc;  // cos
            for (int a = 0; a < 3; ++a) {
                to[a] = from[a] * c + h * sinc * cross[a] + h2 * cosc * dot * w[a];
            }
        }
        if (!implicit) {
            break;
        }
        // the rate at the middle of the turn, found by passes until it stays
        double change = 0.0;
        for (int a = 0; a < 3; ++a) {
            const double middle = 0.5 * (from[a] + to[a]);
            const double moved = std::fabs(middle - at[a]);
            change = moved > change ? moved : change;
            at[a] = middle;
        }
        if (change < 1e-15 || pass >= t.iterations) {
            break;
        }
    }
    e[0] = to[0];
    e[1] = to[1];
    e[2] = to[2];
}

// The exchange of a pair: the Bethe-Slater curve J = 4 a x (1 - b x) exp(-x),
// x = (r / d)², or shells, the J of the shell whose distance is nearest.
struct SpinExchange {
    double a, b, d;
    int shells;               // 0 for the curve
    const double* middles;    // (shells - 1) the distances halfway between the shells
    const double* couplings;  // (shells) eV
};

// J in eV of a pair at the squared distance r2, and (dJ/dr) / r in eV/Å².
MDAPY_HOST_DEVICE inline double spin_exchange(const SpinExchange& x, double r2, double& slope) {
    if (x.shells > 0) {
        const double r = std::sqrt(r2);
        int k = 0;
        while (k < x.shells - 1 && x.middles[k] < r) {
            ++k;
        }
        slope = 0.0;
        return x.couplings[k];
    }
    const double inverse = 1.0 / (x.d * x.d);
    const double ra = r2 * inverse;
    const double decay = std::exp(-ra);
    slope = 8.0 * x.a * inverse * decay * (1.0 - ra - x.b * ra * (2.0 - ra));
    return 4.0 * x.a * ra * (1.0 - x.b * ra) * decay;
}

}  // namespace mdapy::calculators
