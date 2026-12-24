// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "calculators/pair.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "neighbor/frame.h"

#include "calculators/once.h"

namespace mdapy::calculators {

using neighbor::Near;
using neighbor::Rows;

namespace {

// The energy of a pair at r2 = r^2 below its cutoff, and fpair, the force on
// the first atom along del = x_i - x_j over r.
inline void lennard_jones(const double* c, double offset, double r2, double& energy,
                          double& fpair) {
    const double r2inv = 1.0 / r2;
    const double r6inv = r2inv * r2inv * r2inv;
    fpair = r6inv * (c[0] * r6inv - c[1]) * r2inv;
    energy = r6inv * (c[2] * r6inv - c[3]) - offset;
}

inline void morse(const double* c, double offset, double r2, double& energy, double& fpair) {
    const double r = std::sqrt(r2);
    const double dexp = std::exp(-c[1] * (r - c[2]));
    fpair = c[3] * (dexp * dexp - dexp) / r;
    energy = c[0] * (dexp * dexp - 2.0 * dexp) - offset;
}

inline void uhlenbeck_ford(const double* c, double offset, double r2, double& energy,
                           double& fpair) {
    // 1 - exp(-r^2 / sigma^2) by expm1, whose rounding stays relative as two
    // atoms meet: 1 - exp rounds to 0 below r ~ 1e-8 sigma, the force then
    // infinite, and zero times it NaN where a switch weighs the model by 0
    const double gap = -std::expm1(-r2 * c[1]);
    fpair = c[0] * (1.0 - gap) / gap;
    energy = -c[2] * std::log(gap) - offset;
}

// The universal screening function of Ziegler, Biersack and Littmark: the
// weights of its four terms.
constexpr double kZblWeights[4] = {0.02817, 0.28022, 0.50986, 0.18175};

// The screened repulsion, switched off from the inner cutoff c[9] to the
// cutoff by a + b t added to its derivative and a t^3 / 3 + b t^4 / 4 to
// its energy, t = r - inner; the offset takes off its energy at the cutoff.
inline void zbl(const double* c, double offset, double r2, double& energy, double& fpair) {
    const double r = std::sqrt(r2);
    const double rinv = 1.0 / r;
    double sum = 0.0, slope = 0.0;
    for (int k = 0; k < 4; ++k) {
        const double term = kZblWeights[k] * std::exp(-c[k] * r);
        sum += term;
        slope -= c[k] * term;
    }
    double e = c[4] * sum * rinv;
    double de = c[4] * (slope - sum * rinv) * rinv;
    if (r2 > c[10]) {
        const double t = r - c[9];
        de += t * t * (c[5] + c[6] * t);
        e += t * t * t * (c[7] + c[8] * t);
    }
    fpair = -de * rinv;
    energy = e - offset;
}

template <PairStyle Style>
inline void pair_term(const double* c, double offset, double r2, double& e, double& fpair) {
    if constexpr (Style == PairStyle::LennardJones) {
        lennard_jones(c, offset, r2, e, fpair);
    } else if constexpr (Style == PairStyle::Morse) {
        morse(c, offset, r2, e, fpair);
    } else if constexpr (Style == PairStyle::UhlenbeckFord) {
        uhlenbeck_ford(c, offset, r2, e, fpair);
    } else {
        zbl(c, offset, r2, e, fpair);
    }
}

// The force of each pair of a block along x_i - x_j over r, and with kEnergy
// its energy, both 0 beyond the cutoff of its species, for an atom i whose row
// of the tables starts at row: a loop of its own, which the compiler turns
// into vector instructions for Lennard-Jones.
template <PairStyle Style, bool kEnergy>
void terms(const PairPotential& potential, std::int64_t row, const std::int32_t* species,
           const Near& near, double* fpair, double* energy) {
    const double* cutsq = potential.cutsq.data() + row;
    const double* offset = potential.offset.data() + row;
    const double* coefficients = potential.coefficients.data() + pair_width(Style) * row;
    for (std::int64_t k = 0; k < near.count; ++k) {
        const std::int64_t sj = species[near.j[k]];
        double e, f;
        pair_term<Style>(coefficients + pair_width(Style) * sj, offset[sj], near.r2[k], e, f);
        const bool within = near.r2[k] < cutsq[sj];
        fpair[k] = within ? f : 0.0;
        if constexpr (kEnergy) energy[k] = within ? e : 0.0;
    }
}

// The forces and, when wanted, energies and virials of the atoms from begin
// to end. On several threads each atom gathers from its own pairs; with kOnce,
// on one thread, each pair is there once among the processes of MPI
// (calculators/once.h), and what it gives both its atoms, ghosts among them,
// is added.
template <PairStyle Style, bool kOnce, bool kEnergy, bool kVirial>
void compute(const PairPotential& potential, const std::int32_t* species, const Rows rows,
             std::int64_t begin, std::int64_t end, double* energies, double* forces,
             double* virials) {
    for (std::int64_t i = begin; i < end; ++i) {
        const std::int64_t row = static_cast<std::int64_t>(species[i]) * potential.species;
        // with kOnce the sums of i go on from what the rows before gave it; what
        // a pair of i with its own image, j = i, gives the other end is added
        // at the end
        double fi[3] = {0.0, 0.0, 0.0};
        double ei = 0.0;
        double wi[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        if constexpr (kOnce) {
            std::copy_n(forces + 3 * i, 3, fi);
            if constexpr (kEnergy) ei = energies[i];
            if constexpr (kVirial) std::copy_n(virials + 9 * i, 9, wi);
        }
        std::fill_n(forces + 3 * i, 3, 0.0);
        if constexpr (kEnergy) energies[i] = 0.0;
        if constexpr (kVirial) std::fill_n(virials + 9 * i, 9, 0.0);
        rows.blocks(i, potential.cutoff2, [&](const Near& near) {
            double fpair[Near::kBlock], energy[Near::kBlock];
            terms<Style, kEnergy>(potential, row, species, near, fpair, energy);
            for (std::int64_t k = 0; k < near.count; ++k) {
                const auto j = static_cast<std::int64_t>(near.j[k]);
                const double del[3] = {-near.x[k], -near.y[k], -near.z[k]};  // x_i - x_j
                for (int a = 0; a < 3; ++a) {
                    const double f = del[a] * fpair[k];
                    fi[a] += f;
                    if constexpr (kOnce) forces[3 * j + a] -= f;
                }
                if constexpr (kEnergy) {
                    ei += 0.5 * energy[k];
                    if constexpr (kOnce) energies[j] += 0.5 * energy[k];
                }
                if constexpr (kVirial) {
                    for (int a = 0; a < 3; ++a) {
                        for (int b = 0; b < 3; ++b) {
                            const double w = 0.5 * del[a] * del[b] * fpair[k];
                            wi[3 * a + b] += w;
                            if constexpr (kOnce) virials[9 * j + 3 * a + b] += w;
                        }
                    }
                }
            }
        });
        for (int a = 0; a < 3; ++a) forces[3 * i + a] += fi[a];
        if constexpr (kEnergy) energies[i] += ei;
        if constexpr (kVirial) {
            for (int a = 0; a < 9; ++a) virials[9 * i + a] += wi[a];
        }
    }
}

using Kernel = void (*)(const PairPotential&, const std::int32_t*, Rows, std::int64_t,
                        std::int64_t, double*, double*, double*);

template <PairStyle Style, bool kOnce>
Kernel kernel_of(bool energy, bool virial) {
    if (energy) {
        return virial ? compute<Style, kOnce, true, true> : compute<Style, kOnce, true, false>;
    }
    return virial ? compute<Style, kOnce, false, true> : compute<Style, kOnce, false, false>;
}

template <bool kOnce>
Kernel kernel_of(PairStyle style, bool energy, bool virial) {
    switch (style) {
        case PairStyle::LennardJones:
            return kernel_of<PairStyle::LennardJones, kOnce>(energy, virial);
        case PairStyle::Morse: return kernel_of<PairStyle::Morse, kOnce>(energy, virial);
        case PairStyle::UhlenbeckFord:
            return kernel_of<PairStyle::UhlenbeckFord, kOnce>(energy, virial);
        default: return kernel_of<PairStyle::ZBL, kOnce>(energy, virial);
    }
}

}  // namespace

PairPotential make_pair_potential(PairStyle style, int species, const double* cutsq,
                                  const double* offset, const double* coefficients) {
    PairPotential potential;
    potential.style = style;
    potential.species = species;
    const auto t = static_cast<std::size_t>(species);
    potential.cutsq.assign(cutsq, cutsq + t * t);
    potential.offset.assign(offset, offset + t * t);
    potential.coefficients.assign(
        coefficients, coefficients + static_cast<std::size_t>(pair_width(style)) * t * t);
    for (const double c2 : potential.cutsq) {
        if (!(c2 >= 0.0)) {
            throw std::invalid_argument("cutoffs must not be negative");
        }
        potential.cutoff2 = std::max(potential.cutoff2, c2);
    }
    potential.cutoff = std::sqrt(potential.cutoff2);
    return potential;
}

void compute_pair(const PairPotential& potential, std::int64_t n, const std::int32_t* species,
                  const double* positions, const double* matrix, const std::int64_t* offsets,
                  const index_t* neighbors, const std::int8_t* shifts, double* energies,
                  double* forces, double* virials, const Control& control, bool once) {
    if (once) {
        compute_pair_once(potential, n, n, species, positions, matrix, offsets, neighbors, shifts,
                          energies, forces, virials, control);
        return;
    }
    const Rows rows{positions, matrix, offsets, neighbors, shifts};
    const Kernel kernel = kernel_of<false>(potential.style, energies != nullptr, virials != nullptr);
    parallel_for(
        n, 0,
        [&](std::int64_t begin, std::int64_t end) {
            kernel(potential, species, rows, begin, end, energies, forces, virials);
        },
        control);
}

void compute_pair_once(const PairPotential& potential, std::int64_t n, std::int64_t centers,
                       const std::int32_t* species, const double* positions,
                       const double* matrix, const std::int64_t* offsets,
                       const index_t* neighbors, const std::int8_t* shifts,
                       double* energies, double* forces,
                       double* virials, const Control& control) {
    if (energies != nullptr) std::fill(energies, energies + n, 0.0);
    std::fill(forces, forces + 3 * n, 0.0);
    if (virials != nullptr) std::fill(virials, virials + 9 * n, 0.0);
    const Rows rows{positions, matrix, offsets, neighbors, shifts};
    const Kernel kernel = kernel_of<true>(potential.style, energies != nullptr, virials != nullptr);
    in_blocks(centers, control, [&](std::int64_t begin, std::int64_t end) {
        kernel(potential, species, rows, begin, end, energies, forces, virials);
    });
}

}  // namespace mdapy::calculators
