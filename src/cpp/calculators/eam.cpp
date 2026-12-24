// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "calculators/eam.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "calculators/once.h"

namespace mdapy::calculators {

using neighbor::Rows;

Spline::Spline(const double* values, int n, double delta)
    : n_(n), inverse_delta_(1.0 / delta), coefficients_(static_cast<std::size_t>(n) + 1) {
    if (n < 5) {
        throw std::invalid_argument("a tabulated function needs at least 5 values");
    }
    auto& s = coefficients_;
    for (int m = 1; m <= n; ++m) {
        s[m][6] = values[m - 1];
    }
    s[1][5] = s[2][6] - s[1][6];
    s[2][5] = 0.5 * (s[3][6] - s[1][6]);
    s[n - 1][5] = 0.5 * (s[n][6] - s[n - 2][6]);
    s[n][5] = s[n][6] - s[n - 1][6];
    for (int m = 3; m <= n - 2; ++m) {
        s[m][5] = ((s[m - 2][6] - s[m + 2][6]) + 8.0 * (s[m + 1][6] - s[m - 1][6])) / 12.0;
    }
    for (int m = 1; m <= n - 1; ++m) {
        s[m][4] = 3.0 * (s[m + 1][6] - s[m][6]) - 2.0 * s[m][5] - s[m + 1][5];
        s[m][3] = s[m][5] + s[m + 1][5] - 2.0 * (s[m + 1][6] - s[m][6]);
    }
    s[n][4] = 0.0;
    s[n][3] = 0.0;
    for (int m = 1; m <= n; ++m) {
        s[m][2] = s[m][5] / delta;
        s[m][1] = 2.0 * s[m][4] / delta;
        s[m][0] = 3.0 * s[m][3] / delta;
    }
}

EamPotential make_eam_potential(const double* embedding, int elements, int nrho,
                                const double* density, int densities, const double* pair,
                                int pairs, int nr, double drho, double dr, double cutoff,
                                double rho_max) {
    EamPotential potential;
    // one density per element, or per element and element of the neighbour
    const bool per_pair = elements > 1 && densities == elements * elements;
    if ((densities != elements && !per_pair) || pairs != elements * (elements + 1) / 2) {
        throw std::invalid_argument("inconsistent EAM tables");
    }
    if (!(drho > 0.0) || !(dr > 0.0) || !(cutoff > 0.0)) {
        throw std::invalid_argument("EAM table spacings and cutoff must be positive");
    }
    potential.density_per_pair = per_pair;
    potential.elements = elements;
    potential.cutoff = cutoff;
    potential.rho_max = rho_max;
    for (int e = 0; e < elements; ++e) {
        potential.embedding.emplace_back(embedding + static_cast<std::size_t>(e) * nrho, nrho,
                                         drho);
    }
    for (int k = 0; k < densities; ++k) {
        potential.density.emplace_back(density + static_cast<std::size_t>(k) * nr, nr, dr);
    }
    for (int k = 0; k < pairs; ++k) {
        potential.pair.emplace_back(pair + static_cast<std::size_t>(k) * nr, nr, dr);
    }
    return potential;
}

namespace {

void densities_of(const EamPotential& potential, const std::int32_t* species,
                  const Rows rows, std::int64_t begin, std::int64_t end, double* energies,
                  double* slopes) {
    const double cutoff2 = potential.cutoff * potential.cutoff;
    const Spline::Grid grid = potential.pair[0].grid();
    for (std::int64_t i = begin; i < end; ++i) {
        const int si = species[i];
        double sum = 0.0;
        rows.each(i, cutoff2, [&](std::int64_t j, const double*, double r2) {
            sum += potential.density_of(species[j], si).value(grid.place(std::sqrt(r2)));
        });
        double embedding;
        potential.embedding[si].evaluate(sum, embedding, slopes[i]);
        if (sum > potential.rho_max) {
            embedding += slopes[i] * (sum - potential.rho_max);
        }
        energies[i] = embedding;
    }
}

}  // namespace

void eam_densities(const EamPotential& potential, std::int64_t centers,
                   const std::int32_t* species, const double* positions, const double* matrix,
                   const std::int64_t* offsets, const index_t* neighbors,
                   const std::int8_t* shifts, double* energies, double* slopes,
                   const Control& control) {
    const Rows rows{positions, matrix, offsets, neighbors, shifts};
    parallel_for(
        centers, 0,
        [&](std::int64_t begin, std::int64_t end) {
            densities_of(potential, species, rows, begin, end, energies, slopes);
        },
        control);
}

namespace {

// What a pair at the distance r gives: its energy phi, the slopes of the
// density that i gives j (rho_ip) and that j gives i (rho_jp), one function
// for both between atoms of one element, and that of phi.
struct PairTerm {
    double rho_ip, rho_jp, phi, phip, recip;

    PairTerm(const EamPotential& potential, const Spline::Grid& grid, int si, int sj, double r) {
        const Spline& gives = potential.density_of(si, sj);
        const Spline& takes = potential.density_of(sj, si);
        const Spline::Place at = grid.place(r);  // in every table of r
        rho_ip = gives.derivative(at);
        rho_jp = &takes == &gives ? rho_ip : takes.derivative(at);
        double z2, z2p;
        potential.pair_of(si, sj).evaluate(at, z2, z2p);
        recip = 1.0 / r;
        phi = z2 * recip;
        phip = z2p * recip - phi * recip;
    }

    // The force on i along x_i - x_j over r, from the slopes of the embedding
    // functions of the two.
    double force(double slope_i, double slope_j) const {
        return -(slope_i * rho_jp + slope_j * rho_ip + phip) * recip;
    }
    // The same for the heat flux r_ij (x) dU_j/dr_i of Fan et al. (2015),
    // U_j = F(rho_j) + phi / 2 over its pairs: slope, of the embedding
    // function of the atom whose energy is U; rho_p, of the density it takes.
    double flux(double slope, double rho_p) const {
        return -(slope * rho_p + 0.5 * phip) * recip;
    }
};

// The forces of the atoms from begin to end, with their virials when wanted.
template <bool kVirial>
void forces_of(const EamPotential& potential, const std::int32_t* species,
               const Rows rows, std::int64_t begin, std::int64_t end, const double* slope,
               double* energies, double* forces, double* virials, bool heat) {
    const double cutoff2 = potential.cutoff * potential.cutoff;
    const Spline::Grid grid = potential.pair[0].grid();
    for (std::int64_t i = begin; i < end; ++i) {
        const int si = species[i];
        double f[3] = {0.0, 0.0, 0.0};
        double w[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        double pair_energy = 0.0;
        rows.each(i, cutoff2, [&](std::int64_t j, const double* v, double r2) {
            const double del[3] = {-v[0], -v[1], -v[2]};  // x_i - x_j, as in LAMMPS
            const PairTerm term(potential, grid, si, species[j], std::sqrt(r2));
            const double fpair = term.force(slope[i], slope[j]);
            for (int a = 0; a < 3; ++a) {
                f[a] += del[a] * fpair;
            }
            if constexpr (kVirial) {
                // the virial: the pair force split in halves, as LAMMPS; or the
                // share of the heat flux
                const double share = heat ? term.flux(slope[j], term.rho_ip) : 0.5 * fpair;
                for (int a = 0; a < 3; ++a) {
                    for (int b = 0; b < 3; ++b) {
                        w[3 * a + b] += del[a] * del[b] * share;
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

}  // namespace

void eam_forces(const EamPotential& potential, std::int64_t centers, const std::int32_t* species,
                const double* positions, const double* matrix, const std::int64_t* offsets,
                const index_t* neighbors, const std::int8_t* shifts, const double* slopes,
                double* energies, double* forces, double* virials, const Control& control,
                bool heat) {
    const Rows rows{positions, matrix, offsets, neighbors, shifts};
    const auto kernel = virials != nullptr ? forces_of<true> : forces_of<false>;
    parallel_for(
        centers, 0,
        [&](std::int64_t begin, std::int64_t end) {
            kernel(potential, species, rows, begin, end, slopes, energies, forces, virials, heat);
        },
        control);
}

namespace {

// Each pair once: the sums of atom i go on from what the rows before gave it.
// What a pair of i with its own image, j = i, gives the other end stands in
// the arrays meanwhile, and is added at the end.
void densities_once_of(const EamPotential& potential, const std::int32_t* species,
                       const Rows rows, std::int64_t begin, std::int64_t end, double* rho) {
    const double cutoff2 = potential.cutoff * potential.cutoff;
    const Spline::Grid grid = potential.pair[0].grid();
    for (std::int64_t i = begin; i < end; ++i) {
        const int si = species[i];
        double rho_i = rho[i];
        rho[i] = 0.0;
        rows.each(i, cutoff2, [&](std::int64_t j, const double*, double r2) {
            const int sj = species[j];
            const Spline& takes = potential.density_of(sj, si);
            const Spline& gives = potential.density_of(si, sj);
            const Spline::Place at = grid.place(std::sqrt(r2));
            const double to_i = takes.value(at);
            rho_i += to_i;
            rho[j] += &gives == &takes ? to_i : gives.value(at);
        });
        rho[i] += rho_i;
    }
}

template <bool kEnergy, bool kVirial>
void forces_once_of(const EamPotential& potential, const std::int32_t* species,
                    const Rows rows, std::int64_t begin, std::int64_t end, const double* slope,
                    double* energies, double* forces, double* virials, bool heat) {
    const double cutoff2 = potential.cutoff * potential.cutoff;
    const Spline::Grid grid = potential.pair[0].grid();
    for (std::int64_t i = begin; i < end; ++i) {
        const int si = species[i];
        double fi[3] = {forces[3 * i], forces[3 * i + 1], forces[3 * i + 2]};
        double ei = 0.0;
        if constexpr (kEnergy) ei = energies[i];
        double wi[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        if constexpr (kVirial) std::copy_n(virials + 9 * i, 9, wi);
        std::fill_n(forces + 3 * i, 3, 0.0);
        if constexpr (kEnergy) energies[i] = 0.0;
        if constexpr (kVirial) std::fill_n(virials + 9 * i, 9, 0.0);
        const double slope_i = slope[i];
        rows.each(i, cutoff2, [&](std::int64_t j, const double* v, double r2) {
            const double del[3] = {-v[0], -v[1], -v[2]};  // x_i - x_j
            const PairTerm term(potential, grid, si, species[j], std::sqrt(r2));
            const double fpair = term.force(slope_i, slope[j]);
            for (int a = 0; a < 3; ++a) {
                fi[a] += del[a] * fpair;
                forces[3 * j + a] -= del[a] * fpair;
            }
            if constexpr (kEnergy) {
                ei += 0.5 * term.phi;
                energies[j] += 0.5 * term.phi;
            }
            if constexpr (kVirial) {
                // as the two rows of the pair give them: halves of the pair
                // force, or the shares of the heat flux of each end
                const double to_i = heat ? term.flux(slope[j], term.rho_ip) : 0.5 * fpair;
                const double to_j = heat ? term.flux(slope_i, term.rho_jp) : 0.5 * fpair;
                for (int a = 0; a < 3; ++a) {
                    for (int b = 0; b < 3; ++b) {
                        const double dd = del[a] * del[b];
                        wi[3 * a + b] += dd * to_i;
                        virials[9 * j + 3 * a + b] += dd * to_j;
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

}  // namespace

void eam_densities_once(const EamPotential& potential, std::int64_t centers,
                        const std::int32_t* species, const double* positions,
                        const double* matrix, const std::int64_t* offsets,
                        const index_t* neighbors, const std::int8_t* shifts,
                        double* rho, const Control& control) {
    const Rows rows{positions, matrix, offsets, neighbors, shifts};
    in_blocks(centers, control, [&](std::int64_t begin, std::int64_t end) {
        densities_once_of(potential, species, rows, begin, end, rho);
    });
}

void eam_embedding(const EamPotential& potential, std::int64_t centers,
                   const std::int32_t* species, const double* rho, double* energies,
                   double* slopes) {
    for (std::int64_t i = 0; i < centers; ++i) {
        const double sum = rho[i];
        double embedding;
        potential.embedding[species[i]].evaluate(sum, embedding, slopes[i]);
        if (sum > potential.rho_max) {
            embedding += slopes[i] * (sum - potential.rho_max);
        }
        energies[i] = embedding;
    }
}

void eam_forces_once(const EamPotential& potential, std::int64_t centers,
                     const std::int32_t* species, const double* positions, const double* matrix,
                     const std::int64_t* offsets, const index_t* neighbors,
                     const std::int8_t* shifts, const double* slope,
                     double* energies, double* forces, double* virials, bool heat,
                     const Control& control) {
    const Rows rows{positions, matrix, offsets, neighbors, shifts};
    const auto kernel =
        energies != nullptr
            ? (virials != nullptr ? forces_once_of<true, true> : forces_once_of<true, false>)
            : (virials != nullptr ? forces_once_of<false, true> : forces_once_of<false, false>);
    in_blocks(centers, control, [&](std::int64_t begin, std::int64_t end) {
        kernel(potential, species, rows, begin, end, slope, energies, forces, virials, heat);
    });
}

void compute_eam(const EamPotential& potential, std::int64_t n, const std::int32_t* species,
                 const double* positions, const double* matrix, const std::int64_t* offsets,
                 const index_t* neighbors, const std::int8_t* shifts, double* energies,
                 double* forces, double* virials, const Control& control, bool heat,
                 bool once) {
    std::vector<double> slopes(static_cast<std::size_t>(n), 0.0);  // F'(rho)
    if (once) {
        std::vector<double> values(static_cast<std::size_t>(n), 0.0);
        eam_densities_once(potential, n, species, positions, matrix, offsets, neighbors, shifts,
                           values.data(), stage(control, 0, 2));
        eam_embedding(potential, n, species, values.data(), values.data(), slopes.data());
        if (energies != nullptr) std::fill_n(energies, n, 0.0);
        std::fill_n(forces, 3 * n, 0.0);
        if (virials != nullptr) std::fill_n(virials, 9 * n, 0.0);
        eam_forces_once(potential, n, species, positions, matrix, offsets, neighbors, shifts,
                        slopes.data(), energies, forces, virials, heat, stage(control, 1, 2));
        for (std::int64_t i = 0; i < n && energies != nullptr; ++i) {
            energies[i] += values[static_cast<std::size_t>(i)];
        }
        return;
    }
    // Electron density at each atom, from the density function of each
    // neighbor; then the forces, pair energies and virials, each atom
    // gathering from its own pairs.
    eam_densities(potential, n, species, positions, matrix, offsets, neighbors, shifts,
                  energies, slopes.data(), stage(control, 0, 2));
    eam_forces(potential, n, species, positions, matrix, offsets, neighbors, shifts,
               slopes.data(), energies, forces, virials, stage(control, 1, 2), heat);
}

}  // namespace mdapy::calculators
