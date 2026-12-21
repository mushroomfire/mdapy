// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "calculators/spin.h"

#include <algorithm>
#include <cmath>

namespace mdapy::calculators {

void spin_sweep(const SpinTerms& terms, const std::int64_t* order, std::int64_t count, double h,
                bool cayley, int iterations, double damping, const double* noise, double* spins) {
    const double gilbert = 1.0 / (1.0 + damping * damping);
    const double h2 = h * h;
    const bool bath = damping != 0.0 || noise != nullptr;
    // whether the rate of a moment changes with the moment itself
    const bool implicit = iterations > 0 && (terms.anisotropy != 0.0 || damping != 0.0);
    for (std::int64_t k = 0; k < count; ++k) {
        const std::int64_t i = order[k];
        const double rate = terms.rates[i];
        if (rate == 0.0) {
            continue;
        }
        double* e = spins + 3 * i;
        // the pull of the others and of the field, which stays while it turns
        double pull[3] = {0.0, 0.0, 0.0};
        for (std::int64_t p = terms.offsets[i]; p < terms.offsets[i + 1]; ++p) {
            const double c = terms.couplings[p];
            const double* other = spins + 3 * static_cast<std::int64_t>(terms.neighbors[p]);
            pull[0] += c * other[0];
            pull[1] += c * other[1];
            pull[2] += c * other[2];
        }
        for (int a = 0; a < 3; ++a) {
            pull[a] = 2.0 * pull[a] + terms.fields[3 * i + a];
        }
        const double from[3] = {e[0], e[1], e[2]};
        double at[3] = {e[0], e[1], e[2]};  // where the rate is taken
        double to[3];
        for (int pass = 0;; ++pass) {
            const double along = 2.0 * terms.anisotropy * (at[0] * terms.axis[0] +
                                                           at[1] * terms.axis[1] +
                                                           at[2] * terms.axis[2]);
            double w[3];
            for (int a = 0; a < 3; ++a) {
                w[a] = rate * (pull[a] + along * terms.axis[a]);
            }
            if (bath) {
                // the damping turns the moment toward its field: -alpha w x e
                const double toward[3] = {w[1] * at[2] - w[2] * at[1], w[2] * at[0] - w[0] * at[2],
                                          w[0] * at[1] - w[1] * at[0]};
                for (int a = 0; a < 3; ++a) {
                    w[a] -= damping * toward[a];
                    if (noise != nullptr) {
                        w[a] += noise[3 * i + a];
                    }
                    w[a] *= gilbert;
                }
            }
            const double w2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
            const double dot = w[0] * from[0] + w[1] * from[1] + w[2] * from[2];
            const double cross[3] = {w[1] * from[2] - w[2] * from[1],
                                     w[2] * from[0] - w[0] * from[2],
                                     w[0] * from[1] - w[1] * from[0]};
            if (cayley) {
                const double scale = 1.0 / (1.0 + 0.25 * w2 * h2);
                for (int a = 0; a < 3; ++a) {
                    to[a] = (from[a] + h * cross[a] + 0.5 * h2 * (w[a] * dot - 0.5 * from[a] * w2)) *
                            scale;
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
                change = std::max(change, std::fabs(middle - at[a]));
                at[a] = middle;
            }
            if (change < 1e-15 || pass >= iterations) {
                break;
            }
        }
        e[0] = to[0];
        e[1] = to[1];
        e[2] = to[2];
    }
}

}  // namespace mdapy::calculators
