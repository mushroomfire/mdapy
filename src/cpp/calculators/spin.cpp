// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "calculators/spin.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <vector>

#include "calculators/spin_turn.h"
#include "core/parallel.h"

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

void match_bonds(std::int64_t n, const std::int64_t* offsets, const index_t* neighbors,
                 const double* vectors, const std::int32_t* types, std::int64_t count,
                 const double* bonds, const std::int32_t* bond_types, double near,
                 std::int32_t* found) {
    const auto length = [](const double* v) {
        return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    };
    // the bonds by their length: a pair looks at those as long as it, within near
    std::vector<std::int32_t> order(static_cast<std::size_t>(count));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](std::int32_t a, std::int32_t b) {
        return length(bonds + 3 * a) < length(bonds + 3 * b);
    });
    std::vector<double> lengths;
    for (const std::int32_t k : order) {
        lengths.push_back(length(bonds + 3 * k));
    }
    parallel_for(n, 0, [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t i = begin; i < end; ++i) {
            for (std::int64_t p = offsets[i]; p < offsets[i + 1]; ++p) {
                found[p] = -1;
                const std::int32_t a = types[i], b = types[neighbors[p]];
                if (a < 0 || b < 0) {
                    continue;
                }
                const double* v = vectors + 3 * p;
                const double r = length(v);
                double best = near * near;
                for (auto at = static_cast<std::size_t>(
                         std::lower_bound(lengths.begin(), lengths.end(), r - near) -
                         lengths.begin());
                     at < lengths.size() && lengths[at] <= r + near; ++at) {
                    const std::int32_t k = order[at];
                    const std::int32_t from = bond_types[2 * k], to = bond_types[2 * k + 1];
                    if ((from != 0 && from != a) || (to != 0 && to != b)) {
                        continue;
                    }
                    const double* w = bonds + 3 * k;
                    const double d = (v[0] - w[0]) * (v[0] - w[0]) +
                                     (v[1] - w[1]) * (v[1] - w[1]) +
                                     (v[2] - w[2]) * (v[2] - w[2]);
                    if (d < best) {
                        best = d;
                        found[p] = k;
                    }
                }
            }
        }
    });
}

}  // namespace mdapy::calculators
