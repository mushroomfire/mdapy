// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "calculators/adp.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "neighbor/frame.h"

namespace mdapy::calculators {

AdpPotential make_adp_potential(const double* embedding, int elements, int nrho,
                                const double* density, const double* pair, const double* dipole,
                                const double* quadrupole, int nr, double drho, double dr,
                                double cutoff) {
    if (!(drho > 0.0) || !(dr > 0.0) || !(cutoff > 0.0)) {
        throw std::invalid_argument("ADP table spacings and cutoff must be positive");
    }
    AdpPotential potential;
    potential.elements = elements;
    potential.cutoff = cutoff;
    const auto row = static_cast<std::size_t>(nr);
    for (int e = 0; e < elements; ++e) {
        potential.embedding.emplace_back(embedding + static_cast<std::size_t>(e) * nrho, nrho,
                                         drho);
        potential.density.emplace_back(density + e * row, nr, dr);
    }
    const auto pairs = static_cast<std::size_t>(elements * (elements + 1) / 2);
    for (std::size_t k = 0; k < pairs; ++k) {
        potential.pair.emplace_back(pair + k * row, nr, dr);
        potential.dipole.emplace_back(dipole + k * row, nr, dr);
        potential.quadrupole.emplace_back(quadrupole + k * row, nr, dr);
    }
    return potential;
}

namespace {

using neighbor::Rows;

// The energy of an atom of its embedding, dipole and quadrupole, its state
// F'(rho), the dipole and the quadrupole, from its sums.
inline double adp_energy(const AdpPotential& potential, int si, const double* sum,
                         double* state) {
    double embedding;
    potential.embedding[static_cast<std::size_t>(si)].evaluate(sum[0], embedding, state[0]);
    const double* m = sum + 1;
    const double* l = sum + 4;
    for (std::size_t k = 1; k < kState; ++k) {
        state[k] = sum[k];
    }
    const double nu = l[0] + l[1] + l[2];
    return embedding + 0.5 * (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]) +
           0.5 * (l[0] * l[0] + l[1] * l[1] + l[2] * l[2]) +
           1.0 * (l[3] * l[3] + l[4] * l[4] + l[5] * l[5]) - 1.0 / 6.0 * nu * nu;
}

// What a pair adds to the dipole and the quadrupole of the atom i, v = x_j -
// x_i; of j the dipole takes the opposite, the quadrupole, even, the same.
struct Moments {
    double m[3], l[6];

    Moments(const AdpPotential& potential, const Spline::Place& at, int si, int sj,
            const double* v) {
        const double del[3] = {-v[0], -v[1], -v[2]};  // x_i - x_j
        const std::size_t k = potential.pair_index(si, sj);
        const double u = potential.dipole[k].value(at);
        const double w = potential.quadrupole[k].value(at);
        for (int a = 0; a < 3; ++a) m[a] = u * del[a];
        l[0] = w * del[0] * del[0];
        l[1] = w * del[1] * del[1];
        l[2] = w * del[2] * del[2];
        l[3] = w * del[1] * del[2];
        l[4] = w * del[0] * del[2];
        l[5] = w * del[0] * del[1];
    }
};

// The density, the dipole and the quadrupole at each atom from begin to end,
// and its energy.
void densities_of(const AdpPotential& potential, const std::int32_t* species, const Rows rows,
                  std::int64_t begin, std::int64_t end, double* energies, double* state) {
    const double cutoff2 = potential.cutoff * potential.cutoff;
    const Spline::Grid grid = potential.pair[0].grid();
    for (std::int64_t i = begin; i < end; ++i) {
        const int si = species[i];
        double sum[kState] = {};
        rows.each(i, cutoff2, [&](std::int64_t j, const double* v, double r2) {
            const int sj = species[j];
            const Spline::Place at = grid.place(std::sqrt(r2));  // in every table of r
            sum[0] += potential.density[static_cast<std::size_t>(sj)].value(at);
            const Moments add(potential, at, si, sj, v);
            for (int a = 0; a < 3; ++a) sum[1 + a] += add.m[a];
            for (int a = 0; a < 6; ++a) sum[4 + a] += add.l[a];
        });
        energies[i] =
            adp_energy(potential, si, sum, state + kState * static_cast<std::size_t>(i));
    }
}

// The force of a pair on i, from the states of the two, and its energy phi.
struct PairTerm {
    double force[3], phi;

    PairTerm(const AdpPotential& potential, const Spline::Grid& grid, int si, int sj,
             const double* v, double r2, const double* state_i, const double* state_j) {
        const double delx = -v[0], dely = -v[1], delz = -v[2];  // x_i - x_j
        const double r = std::sqrt(r2);
        const Spline::Place at = grid.place(r);  // in every table of r
        double z2, z2p, u2, u2p, w2, w2p;
        const double rhoip = potential.density[static_cast<std::size_t>(si)].derivative(at);
        const double rhojp =
            si == sj ? rhoip : potential.density[static_cast<std::size_t>(sj)].derivative(at);
        const std::size_t k = potential.pair_index(si, sj);
        potential.pair[k].evaluate(at, z2, z2p);
        potential.dipole[k].evaluate(at, u2, u2p);
        potential.quadrupole[k].evaluate(at, w2, w2p);
        const double recip = 1.0 / r;
        phi = z2 * recip;
        const double phip = z2p * recip - phi * recip;
        const double psip = state_i[0] * rhojp + state_j[0] * rhoip + phip;
        const double fpair = -psip * recip;
        const double *mi = state_i + 1, *li = state_i + 4;
        const double *mj = state_j + 1, *lj = state_j + 4;
        const double delmux = mi[0] - mj[0], delmuy = mi[1] - mj[1], delmuz = mi[2] - mj[2];
        const double trdelmu = delmux * delx + delmuy * dely + delmuz * delz;
        const double sxx = li[0] + lj[0], syy = li[1] + lj[1], szz = li[2] + lj[2];
        const double syz = li[3] + lj[3], sxz = li[4] + lj[4], sxy = li[5] + lj[5];
        const double tradellam = sxx * delx * delx + syy * dely * dely + szz * delz * delz +
                                 2.0 * sxy * delx * dely + 2.0 * sxz * delx * delz +
                                 2.0 * syz * dely * delz;
        const double nu = sxx + syy + szz;
        const double adpx = delmux * u2 + trdelmu * u2p * delx * recip +
                            2.0 * w2 * (sxx * delx + sxy * dely + sxz * delz) +
                            w2p * delx * recip * tradellam -
                            1.0 / 3.0 * nu * (w2p * r + 2.0 * w2) * delx;
        const double adpy = delmuy * u2 + trdelmu * u2p * dely * recip +
                            2.0 * w2 * (sxy * delx + syy * dely + syz * delz) +
                            w2p * dely * recip * tradellam -
                            1.0 / 3.0 * nu * (w2p * r + 2.0 * w2) * dely;
        const double adpz = delmuz * u2 + trdelmu * u2p * delz * recip +
                            2.0 * w2 * (sxz * delx + syz * dely + szz * delz) +
                            w2p * delz * recip * tradellam -
                            1.0 / 3.0 * nu * (w2p * r + 2.0 * w2) * delz;
        force[0] = delx * fpair - adpx;
        force[1] = dely * fpair - adpy;
        force[2] = delz * fpair - adpz;
    }
};

// The forces of the atoms from begin to end, with their virials when wanted,
// each gathering from its own pairs.
template <bool kVirial>
void forces_of(const AdpPotential& potential, const std::int32_t* species, const Rows rows,
               std::int64_t begin, std::int64_t end, const double* state, double* energies,
               double* forces, double* virials) {
    const double cutoff2 = potential.cutoff * potential.cutoff;
    const Spline::Grid grid = potential.pair[0].grid();
    for (std::int64_t i = begin; i < end; ++i) {
        double f[3] = {0.0, 0.0, 0.0};
        double w[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        double pair_energy = 0.0;
        rows.each(i, cutoff2, [&](std::int64_t j, const double* v, double r2) {
            const PairTerm term(potential, grid, species[i], species[j], v, r2,
                                state + kState * static_cast<std::size_t>(i),
                                state + kState * static_cast<std::size_t>(j));
            for (int a = 0; a < 3; ++a) f[a] += term.force[a];
            if constexpr (kVirial) {
                for (int a = 0; a < 3; ++a) {
                    for (int b = 0; b < 3; ++b) {
                        w[3 * a + b] += 0.5 * -v[a] * term.force[b];
                    }
                }
            }
            pair_energy += 0.5 * term.phi;
        });
        energies[i] += pair_energy;
        std::copy_n(f, 3, forces + 3 * i);
        if constexpr (kVirial) std::copy_n(w, 9, virials + 9 * i);
    }
}

// Each pair once: the sums of atom i go on from what the rows before gave it.
// What a pair of i with its own image, j = i, gives the other end stands in
// the arrays meanwhile, and is added at the end.
void densities_once_of(const AdpPotential& potential, const std::int32_t* species,
                       const Rows rows, std::int64_t centers, double* sums) {
    const double cutoff2 = potential.cutoff * potential.cutoff;
    const Spline::Grid grid = potential.pair[0].grid();
    for (std::int64_t i = 0; i < centers; ++i) {
        const int si = species[i];
        double* row = sums + kState * static_cast<std::size_t>(i);
        double own[kState];
        std::copy_n(row, kState, own);
        std::fill_n(row, kState, 0.0);
        rows.each(i, cutoff2, [&](std::int64_t j, const double* v, double r2) {
            const int sj = species[j];
            double* other = sums + kState * static_cast<std::size_t>(j);
            const Spline::Place at = grid.place(std::sqrt(r2));  // in every table of r
            // one density of a pair of one element
            const double to_i = potential.density[static_cast<std::size_t>(sj)].value(at);
            own[0] += to_i;
            other[0] +=
                si == sj ? to_i : potential.density[static_cast<std::size_t>(si)].value(at);
            const Moments add(potential, at, si, sj, v);
            for (int a = 0; a < 3; ++a) {
                own[1 + a] += add.m[a];
                other[1 + a] -= add.m[a];
            }
            for (int a = 0; a < 6; ++a) {
                own[4 + a] += add.l[a];
                other[4 + a] += add.l[a];
            }
        });
        for (std::size_t a = 0; a < kState; ++a) row[a] += own[a];
    }
}

template <bool kVirial>
void forces_once_of(const AdpPotential& potential, const std::int32_t* species, const Rows rows,
                    std::int64_t centers, const double* state, double* energies, double* forces,
                    double* virials) {
    const double cutoff2 = potential.cutoff * potential.cutoff;
    const Spline::Grid grid = potential.pair[0].grid();
    for (std::int64_t i = 0; i < centers; ++i) {
        double fi[3] = {forces[3 * i], forces[3 * i + 1], forces[3 * i + 2]};
        double ei = energies[i];
        double wi[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        if constexpr (kVirial) std::copy_n(virials + 9 * i, 9, wi);
        std::fill_n(forces + 3 * i, 3, 0.0);
        energies[i] = 0.0;
        if constexpr (kVirial) std::fill_n(virials + 9 * i, 9, 0.0);
        rows.each(i, cutoff2, [&](std::int64_t j, const double* v, double r2) {
            const PairTerm term(potential, grid, species[i], species[j], v, r2,
                                state + kState * static_cast<std::size_t>(i),
                                state + kState * static_cast<std::size_t>(j));
            // j, of the pair seen from it, takes the opposite
            for (int a = 0; a < 3; ++a) {
                fi[a] += term.force[a];
                forces[3 * j + a] -= term.force[a];
            }
            ei += 0.5 * term.phi;
            energies[j] += 0.5 * term.phi;
            if constexpr (kVirial) {
                for (int a = 0; a < 3; ++a) {
                    for (int b = 0; b < 3; ++b) {
                        const double half = 0.5 * -v[a] * term.force[b];
                        wi[3 * a + b] += half;
                        virials[9 * j + 3 * a + b] += half;
                    }
                }
            }
        });
        for (int a = 0; a < 3; ++a) forces[3 * i + a] += fi[a];
        energies[i] += ei;
        if constexpr (kVirial) {
            for (int a = 0; a < 9; ++a) virials[9 * i + a] += wi[a];
        }
    }
}

}  // namespace

void adp_densities(const AdpPotential& potential, std::int64_t centers,
                   const std::int32_t* species, const double* positions, const double* matrix,
                   const std::int64_t* offsets, const index_t* neighbors,
                   const std::int8_t* shifts, double* energies, double* state,
                   const Control& control) {
    const Rows rows{positions, matrix, offsets, neighbors, shifts};
    parallel_for(
        centers, 0,
        [&](std::int64_t begin, std::int64_t end) {
            densities_of(potential, species, rows, begin, end, energies, state);
        },
        control);
}

void adp_forces(const AdpPotential& potential, std::int64_t centers, const std::int32_t* species,
                const double* positions, const double* matrix, const std::int64_t* offsets,
                const index_t* neighbors, const std::int8_t* shifts, const double* state,
                double* energies, double* forces, double* virials, const Control& control) {
    const Rows rows{positions, matrix, offsets, neighbors, shifts};
    const auto kernel = virials != nullptr ? forces_of<true> : forces_of<false>;
    parallel_for(
        centers, 0,
        [&](std::int64_t begin, std::int64_t end) {
            kernel(potential, species, rows, begin, end, state, energies, forces, virials);
        },
        control);
}

void compute_adp(const AdpPotential& potential, std::int64_t n, const std::int32_t* species,
                 const double* positions, const double* matrix, const std::int64_t* offsets,
                 const index_t* neighbors, const std::int8_t* shifts, double* energies,
                 double* forces, double* virials, const Control& control) {
    // F'(rho), the dipole and the quadrupole (xx yy zz yz xz xy) of each atom
    std::vector<double> state(kState * static_cast<std::size_t>(n), 0.0);
    adp_densities(potential, n, species, positions, matrix, offsets, neighbors, shifts,
                  energies, state.data(), stage(control, 0, 2));
    adp_forces(potential, n, species, positions, matrix, offsets, neighbors, shifts,
               state.data(), energies, forces, virials, stage(control, 1, 2));
}

void adp_densities_once(const AdpPotential& potential, std::int64_t centers,
                        const std::int32_t* species, const double* positions,
                        const double* matrix, const std::int64_t* offsets,
                        const index_t* neighbors, const std::int8_t* shifts, double* sums) {
    densities_once_of(potential, species, {positions, matrix, offsets, neighbors, shifts},
                      centers, sums);
}

void adp_embedding(const AdpPotential& potential, std::int64_t centers,
                   const std::int32_t* species, const double* sums, double* energies,
                   double* state) {
    for (std::int64_t i = 0; i < centers; ++i) {
        const std::size_t row = kState * static_cast<std::size_t>(i);
        energies[i] = adp_energy(potential, species[i], sums + row, state + row);
    }
}

void adp_forces_once(const AdpPotential& potential, std::int64_t centers,
                     const std::int32_t* species, const double* positions, const double* matrix,
                     const std::int64_t* offsets, const index_t* neighbors,
                     const std::int8_t* shifts, const double* state, double* energies,
                     double* forces, double* virials) {
    const auto kernel = virials != nullptr ? forces_once_of<true> : forces_once_of<false>;
    kernel(potential, species, {positions, matrix, offsets, neighbors, shifts}, centers, state,
           energies, forces, virials);
}

}  // namespace mdapy::calculators
