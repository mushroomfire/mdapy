// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The bonds of the magnetic moments of a SpinHamiltonian and the field they make on a
// moment, of the dynamics (calculators/spin.h, cuda/spin.cu) and of the Monte Carlo
// (monte_carlo/spin_moves.h) alike, compiled by the host compiler, by nvcc and as HIP.

#pragma once

#include <cstdint>

#include "core/index.h"
#include "core/philox.h"

namespace mdapy::calculators {

// The bonds of the moments, those of moment i at first(i) + p stride, p < count(i).
struct SpinBonds {
    std::int64_t stride = 1;                // or that between the bonds of a moment on the device
    const std::int64_t* offsets = nullptr;  // (n + 1), on the processor
    const std::int32_t* counts = nullptr;   // (n), on the device
    const index_t* neighbors = nullptr;
    const double* couplings = nullptr;    // J, eV, every pair counted twice in the energy
    const std::int32_t* kinds = nullptr;  // the tensor each bond adds to J in table, or null
    const double* table = nullptr;        // (kinds, 9) eV

    MDAPY_HOST_DEVICE std::int64_t first(std::int64_t i) const {
        return offsets != nullptr ? offsets[i] : i;
    }
    MDAPY_HOST_DEVICE std::int64_t count(std::int64_t i) const {
        return offsets != nullptr ? offsets[i + 1] - offsets[i] : counts[i];
    }
};

// Adds J e of bond at to sum.
MDAPY_HOST_DEVICE inline void add_bond(const SpinBonds& s, std::int64_t at, const double* e,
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

// The field h on moment i in eV: twice the exchange with its neighbors, and its own of
// fields (n, 3), of a magnet; with moment other, if there is one, pointing along instead.
MDAPY_HOST_DEVICE inline void spin_field(const SpinBonds& s, const double* fields,
                                         const double* spins, std::int64_t i, double* h,
                                         std::int64_t other = -1,
                                         const double* instead = nullptr) {
    double sum[3] = {0.0, 0.0, 0.0};
    const std::int64_t first = s.first(i), count = s.count(i);
    for (std::int64_t p = 0; p < count; ++p) {
        const std::int64_t at = first + p * s.stride;
        const auto j = static_cast<std::int64_t>(s.neighbors[at]);
        add_bond(s, at, j == other ? instead : spins + 3 * j, sum);
    }
    for (int a = 0; a < 3; ++a) {
        h[a] = 2.0 * sum[a] + fields[3 * i + a];
    }
}

}  // namespace mdapy::calculators
