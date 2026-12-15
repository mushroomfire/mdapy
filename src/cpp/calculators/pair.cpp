// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "calculators/pair.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <type_traits>

#include "neighbor/frame.h"

namespace mdapy::calculators {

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
    const double expuf = std::exp(-r2 * c[1]);
    fpair = c[0] * expuf / (1.0 - expuf);
    energy = -c[2] * std::log(1.0 - expuf) - offset;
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

// The term of the pair k of species at r2, whether within its cutoff. With
// kMasked every pair is computed and weighted 1 within and 0 beyond: the pairs
// of a list with a skin lie within or beyond in an order no processor
// predicts once the atoms have moved, and a branch on it took a third of the
// time of Lennard-Jones on many processes. A pair weighted 0 adds +0 or -0 to
// every sum, which leaves it as it was, so that both give the same numbers.
template <PairStyle Style, bool kMasked>
inline bool cut_term(const double* cutsq, const double* offsets, const double* coefficients,
                     std::int64_t k, double r2, double& e, double& fpair) {
    const bool within = r2 < cutsq[k];
    if constexpr (!kMasked) {
        if (!within) return false;
    }
    pair_term<Style>(coefficients + pair_width(Style) * k, offsets[k], r2, e, fpair);
    if constexpr (kMasked) {
        // a multiplication, which the compilers keep without a branch
        const double weight = static_cast<double>(within);
        e *= weight;
        fpair *= weight;
    }
    return true;
}

template <PairStyle Style, bool kVirial, bool kMasked>
void compute(const PairPotential& potential, std::int64_t n, const std::int32_t* species,
             const double* positions, const double* matrix, const std::int64_t* offsets,
             const index_t* neighbors, const std::int8_t* shifts, double* energies,
             double* forces, double* virials, const Control& control) {
    const auto t = static_cast<std::int64_t>(potential.species);
    const double* cutsq = potential.cutsq.data();
    const double* offset = potential.offset.data();
    const double* coefficients = potential.coefficients.data();
    parallel_for(
        n, 0,
        [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t i = begin; i < end; ++i) {
                const std::int64_t si = species[i];
                double f[3] = {0.0, 0.0, 0.0};
                double w[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
                double energy = 0.0;
                for (std::int64_t p = offsets[i]; p < offsets[i + 1]; ++p) {
                    double v[3];
                    neighbor::pair_vector(positions + 3 * i,
                                          positions + 3 * static_cast<std::int64_t>(neighbors[p]),
                                          shifts + 3 * p, matrix, v);
                    const double del[3] = {-v[0], -v[1], -v[2]};  // x_i - x_j, as in LAMMPS
                    const double r2 = del[0] * del[0] + del[1] * del[1] + del[2] * del[2];
                    const std::int64_t k = si * t + species[neighbors[p]];
                    double e, fpair;
                    if (!cut_term<Style, kMasked>(cutsq, offset, coefficients, k, r2, e, fpair)) {
                        continue;
                    }
                    for (int a = 0; a < 3; ++a) {
                        f[a] += del[a] * fpair;
                        if constexpr (kVirial) {
                            for (int b = 0; b < 3; ++b) {
                                w[3 * a + b] += 0.5 * del[a] * del[b] * fpair;
                            }
                        }
                    }
                    energy += 0.5 * e;
                }
                energies[i] = energy;
                for (int a = 0; a < 3; ++a) {
                    forces[3 * i + a] = f[a];
                }
                if constexpr (kVirial) {
                    for (int k = 0; k < 9; ++k) {
                        virials[9 * i + k] = w[k];
                    }
                }
            }
        },
        control);
}

template <PairStyle Style>
void compute_style(const PairPotential& potential, std::int64_t n, const std::int32_t* species,
                   const double* positions, const double* matrix, const std::int64_t* offsets,
                   const index_t* neighbors, const std::int8_t* shifts, double* energies,
                   double* forces, double* virials, const Control& control) {
    const auto run = [&](auto virial, auto masked) {
        compute<Style, decltype(virial)::value, decltype(masked)::value>(
            potential, n, species, positions, matrix, offsets, neighbors, shifts, energies,
            forces, virials, control);
    };
    using Yes = std::true_type;
    using No = std::false_type;
    if (virials != nullptr) {
        potential.masked ? run(Yes{}, Yes{}) : run(Yes{}, No{});
    } else {
        potential.masked ? run(No{}, Yes{}) : run(No{}, No{});
    }
}

// On one thread, each pair once among the processes of MPI
// (calculators/once.h): the forces, energies and virials that the pairs give
// every atom, n of them, ghosts among them.
template <PairStyle Style, bool kVirial, bool kMasked>
void compute_once(const PairPotential& potential, std::int64_t n, std::int64_t centers,
                  const std::int32_t* species, const double* positions, const double* matrix,
                  const std::int64_t* offsets, const index_t* neighbors,
                  const std::int8_t* shifts, double* energies,
                  double* forces, double* virials) {
    const auto t = static_cast<std::int64_t>(potential.species);
    const double* cutsq = potential.cutsq.data();
    const double* offset = potential.offset.data();
    const double* coefficients = potential.coefficients.data();
    std::fill(energies, energies + n, 0.0);
    std::fill(forces, forces + 3 * n, 0.0);
    if (virials != nullptr) {
        std::fill(virials, virials + 9 * n, 0.0);
    }
    for (std::int64_t i = 0; i < centers; ++i) {
        const std::int64_t si = species[i];
        // what the pairs of i give it, summed here and added once
        double fi[3] = {0.0, 0.0, 0.0}, ei = 0.0;
        double wi[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        // a copy, not read again after each force stored, which might be it
        const double xi[3] = {positions[3 * i], positions[3 * i + 1], positions[3 * i + 2]};
        for (std::int64_t p = offsets[i]; p < offsets[i + 1]; ++p) {
            const auto j = static_cast<std::int64_t>(neighbors[p]);
            double v[3];
            neighbor::pair_vector(xi, positions + 3 * j, shifts + 3 * p, matrix, v);
            const double del[3] = {-v[0], -v[1], -v[2]};  // x_i - x_j
            const double r2 = del[0] * del[0] + del[1] * del[1] + del[2] * del[2];
            const std::int64_t k = si * t + species[j];
            double e, fpair;
            if (!cut_term<Style, kMasked>(cutsq, offset, coefficients, k, r2, e, fpair)) {
                continue;
            }
            for (int a = 0; a < 3; ++a) {
                fi[a] += del[a] * fpair;
                forces[3 * j + a] -= del[a] * fpair;
            }
            ei += 0.5 * e;
            energies[j] += 0.5 * e;
            if constexpr (kVirial) {
                for (int a = 0; a < 3; ++a) {
                    for (int b = 0; b < 3; ++b) {
                        const double w = 0.5 * del[a] * del[b] * fpair;
                        wi[3 * a + b] += w;
                        virials[9 * j + 3 * a + b] += w;
                    }
                }
            }
        }
        for (int a = 0; a < 3; ++a) forces[3 * i + a] += fi[a];
        energies[i] += ei;
        if constexpr (kVirial) {
            for (int a = 0; a < 9; ++a) virials[9 * i + a] += wi[a];
        }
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
        potential.cutoff = std::max(potential.cutoff, std::sqrt(c2));
    }
    // every term finite at any distance beyond a cutoff above 0: Morse and
    // Uhlenbeck-Ford need their exponents to fall
    potential.masked = std::all_of(potential.cutsq.begin(), potential.cutsq.end(),
                                   [](double c2) { return c2 > 0.0; });
    const int width = pair_width(style);
    for (std::size_t k = 0; k < t * t; ++k) {
        const double* c = potential.coefficients.data() + static_cast<std::size_t>(width) * k;
        if ((style == PairStyle::Morse && !(c[1] >= 0.0)) ||
            (style == PairStyle::UhlenbeckFord && !(c[1] > 0.0))) {
            potential.masked = false;
        }
    }
    return potential;
}

void compute_pair(const PairPotential& potential, std::int64_t n, const std::int32_t* species,
                  const double* positions, const double* matrix, const std::int64_t* offsets,
                  const index_t* neighbors, const std::int8_t* shifts, double* energies,
                  double* forces, double* virials, const Control& control) {
    if (potential.style == PairStyle::LennardJones) {
        compute_style<PairStyle::LennardJones>(potential, n, species, positions, matrix, offsets,
                                         neighbors, shifts, energies, forces, virials, control);
    } else if (potential.style == PairStyle::Morse) {
        compute_style<PairStyle::Morse>(potential, n, species, positions, matrix, offsets, neighbors,
                                  shifts, energies, forces, virials, control);
    } else if (potential.style == PairStyle::UhlenbeckFord) {
        compute_style<PairStyle::UhlenbeckFord>(potential, n, species, positions, matrix, offsets,
                                          neighbors, shifts, energies, forces, virials,
                                          control);
    } else {
        compute_style<PairStyle::ZBL>(potential, n, species, positions, matrix, offsets,
                                      neighbors, shifts, energies, forces, virials, control);
    }
}

void compute_pair_once(const PairPotential& potential, std::int64_t n, std::int64_t centers,
                       const std::int32_t* species, const double* positions,
                       const double* matrix, const std::int64_t* offsets,
                       const index_t* neighbors, const std::int8_t* shifts,
                       double* energies, double* forces,
                       double* virials) {
    const auto run = [&](auto style, auto virial, auto masked) {
        compute_once<decltype(style)::value, decltype(virial)::value, decltype(masked)::value>(
            potential, n, centers, species, positions, matrix, offsets, neighbors, shifts,
            energies, forces, virials);
    };
    using Yes = std::true_type;
    using No = std::false_type;
    const auto with = [&](auto style) {
        if (virials != nullptr) {
            potential.masked ? run(style, Yes{}, Yes{}) : run(style, Yes{}, No{});
        } else {
            potential.masked ? run(style, No{}, Yes{}) : run(style, No{}, No{});
        }
    };
    if (potential.style == PairStyle::LennardJones) {
        with(std::integral_constant<PairStyle, PairStyle::LennardJones>{});
    } else if (potential.style == PairStyle::Morse) {
        with(std::integral_constant<PairStyle, PairStyle::Morse>{});
    } else if (potential.style == PairStyle::UhlenbeckFord) {
        with(std::integral_constant<PairStyle, PairStyle::UhlenbeckFord>{});
    } else {
        with(std::integral_constant<PairStyle, PairStyle::ZBL>{});
    }
}

}  // namespace mdapy::calculators
