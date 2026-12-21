// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "calculators/spin.h"

#include "calculators/spin_turn.h"

namespace mdapy::calculators {

void spin_sweep(const SpinTerms& terms, const std::int64_t* order, std::int64_t count, double h,
                bool cayley, int iterations, double damping, const double* noise, double* spins) {
    const SpinTurn turn{h, cayley, iterations, damping, terms.anisotropy,
                        {terms.axis[0], terms.axis[1], terms.axis[2]}};
    for (std::int64_t k = 0; k < count; ++k) {
        const std::int64_t i = order[k];
        const double rate = terms.rates[i];
        if (rate == 0.0) {
            continue;
        }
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
        spin_turn(turn, rate, pull, noise != nullptr ? noise + 3 * i : nullptr, spins + 3 * i);
    }
}

}  // namespace mdapy::calculators
