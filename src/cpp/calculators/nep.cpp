// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "calculators/nep.h"

#include "calculators/many_body.h"
#include "calculators/nep_terms.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include "neighbor/frame.h"
#include "neighbor/frames.h"

namespace mdapy::calculators {
void compute_nep(const NepModel& model, std::int64_t n, const std::int32_t* species,
                 const double* positions, const double* matrix, const std::int64_t* offsets,
                 const index_t* neighbors, const std::int8_t* shifts, double* energies,
                 double* forces, double* virials, double* descriptors, const Control& control,
                 std::int64_t centers, const std::int64_t* given) {
    // the vector of pair p of atom i, as NeighborList.vectors gives it
    const auto vector_of = [&](std::int64_t i, std::int64_t p, double* v) {
        neighbor::pair_vector(positions + 3 * i,
                              positions + 3 * static_cast<std::int64_t>(neighbors[p]),
                              shifts + 3 * p, matrix, v);
    };
    const int types = model.types, dim = model.dim, harmonics = model.harmonic_count();
    const int nr = model.n_radial + 1, na = model.n_angular + 1;
    const int kr = model.k_radial + 1, ka = model.k_angular + 1;
    const int l_max = model.l_max, neurons = model.neurons;
    const int k_size = std::max(kr, ka), n_size = std::max(nr, na);
    const bool zbl = !model.zbl.empty();
    // Without forces, only the descriptors.
    const bool derivatives = forces != nullptr;
    // Each atom in one pass: its descriptors, energy and the derivatives
    // t_p = dE_i / dr_p of its energy by the vector of each of its pairs p.
    // What a pair needs for both, its basis functions and harmonics, is kept
    // from the first loop over the pairs to the second.
    const std::int64_t count = offsets[n];
    std::vector<double> derivative(3 * static_cast<std::size_t>(count));
    // the energies of the first centers atoms alone, all atoms gathering
    // their derivatives
    const std::int64_t own = centers < 0 ? n : centers;
    if (energies != nullptr) {
        std::fill(energies + own, energies + n, 0.0);
    }
    parallel_for(
        own, 0,
        [&](std::int64_t begin, std::int64_t end) {
            std::vector<double> f(k_size), fp(k_size), g(n_size);
            std::vector<double> s(static_cast<std::size_t>(na) * harmonics), q(dim), slope(dim);
            std::vector<double> angular_slope(static_cast<std::size_t>(na) * harmonics);
            std::vector<double> input(static_cast<std::size_t>(neurons));
            std::vector<double> along(static_cast<std::size_t>(harmonics));
            std::vector<double> across(static_cast<std::size_t>(harmonics));
            // per pair of the atom: the radial gp (nr), the angular g and gp
            // (na each), the harmonics and their gradients, the ZBL slope
            std::vector<double> radial_gp, angular_g, angular_gp, y, gradient, zbl_slope;
            for (std::int64_t i = begin; i < end; ++i) {
                const int ti = species[i];
                const std::int64_t first = offsets[i];
                const auto pairs = static_cast<std::size_t>(offsets[i + 1] - first);
                radial_gp.resize(pairs * nr);
                angular_g.resize(pairs * na);
                angular_gp.resize(pairs * na);
                y.resize(pairs * harmonics);
                gradient.resize(pairs * 3 * harmonics);
                zbl_slope.resize(pairs);
                std::fill(q.begin(), q.end(), 0.0);
                std::fill(s.begin(), s.end(), 0.0);
                double repulsion = 0.0;
                for (std::size_t k = 0; k < pairs; ++k) {
                    const std::int64_t p = first + static_cast<std::int64_t>(k);
                    const int tj = species[neighbors[p]];
                    double v[3];
                    vector_of(i, p, v);
                    const double r = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
                    const double rc_r = 0.5 * (model.rc_radial[ti] + model.rc_radial[tj]);
                    if (r < rc_r) {
                        const double* c_ij =
                            &model.c_radial_swapped[static_cast<std::size_t>(ti * types + tj) * nr * kr];
                        chebyshev_basis(r, rc_r, kr - 1, f.data(), fp.data());
                        contract(c_ij, nr, kr, f.data(), fp.data(), g.data(),
                                 derivatives ? &radial_gp[k * nr] : nullptr);
                        for (int m = 0; m < nr; ++m) {
                            q[m] += g[m];
                        }
                    }
                    const double rc_a = 0.5 * (model.rc_angular[ti] + model.rc_angular[tj]);
                    if (r < rc_a) {
                        const double* c_ij =
                            &model.c_angular_swapped[static_cast<std::size_t>(ti * types + tj) * na * ka];
                        double* gk = &angular_g[k * na];
                        chebyshev_basis(r, rc_a, ka - 1, f.data(), fp.data());
                        contract(c_ij, na, ka, f.data(), fp.data(), gk,
                                 derivatives ? &angular_gp[k * na] : nullptr);
                        const double u[3] = {v[0] / r, v[1] / r, v[2] / r};
                        const double* yk = &y[k * harmonics];
                        evaluate_harmonics(model, u, r, &y[k * harmonics],
                                           derivatives ? &gradient[k * 3 * harmonics] : nullptr);
                        for (int m = 0; m < na; ++m) {
                            for (int h = 0; h < harmonics; ++h) {
                                s[m * harmonics + h] += gk[m] * yk[h];
                            }
                        }
                        if (zbl) {
                            double e;
                            zbl_pair(&model.zbl[static_cast<std::size_t>(ti * types + tj) * 12], r,
                                     e, zbl_slope[k]);
                            repulsion += 0.5 * e;
                        }
                    }
                }
                nep_invariants(model, s.data(), q.data() + nr);
                for (int d = 0; d < dim; ++d) {
                    q[d] *= model.q_scaler[d];
                }
                if (descriptors != nullptr) {
                    std::copy(q.begin(), q.end(), descriptors + i * dim);
                }
                if (!derivatives) {
                    continue;
                }

                // one hidden layer of tanh neurons, the inputs summed over the
                // descriptors in order, across the neurons at once
                double energy = -model.b1;
                std::fill(slope.begin(), slope.end(), 0.0);
                const std::size_t layer = static_cast<std::size_t>(ti) * neurons;
                for (int k = 0; k < neurons; ++k) {
                    input[k] = -model.b0[layer + k];
                }
                for (int d = 0; d < dim; ++d) {
                    const double* w = &model.w0_swapped[(static_cast<std::size_t>(ti) * dim + d) * neurons];
                    for (int k = 0; k < neurons; ++k) {
                        input[k] += w[k] * q[d];
                    }
                }
                for (int k = 0; k < neurons; ++k) {
                    const std::size_t at = layer + k;
                    const double* w = &model.w0[at * dim];
                    const double t = std::tanh(input[k]);
                    energy += model.w1[at] * t;
                    const double factor = model.w1[at] * (1.0 - t * t);
                    for (int d = 0; d < dim; ++d) {
                        slope[d] += factor * w[d];
                    }
                }
                for (int d = 0; d < dim; ++d) {
                    slope[d] *= model.q_scaler[d];
                }
                energies[i] = energy + repulsion;

                // dE_i / ds_nh of the sums of harmonics
                double* gi = angular_slope.data();
                for (int k = 0; k < na; ++k) {
                    const double* sk = &s[k * harmonics];
                    double* gk = gi + k * harmonics;
                    for (int l = 1; l <= l_max; ++l) {
                        const double e = slope[nr + (l - 1) * na + k];
                        for (int h = l * l - 1; h < (l + 1) * (l + 1) - 1; ++h) {
                            gk[h] = 2.0 * e * sk[h];
                        }
                    }
                    if (model.four_body) {
                        const double e = slope[nr + l_max * na + k];
                        const double* a = sk + 3;
                        double* ga = gk + 3;
                        ga[0] += e * kAlpha *
                                 (-6.0 * a[0] * a[0] - 3.0 * (a[1] * a[1] + a[2] * a[2]) +
                                  6.0 * (a[3] * a[3] + a[4] * a[4]));
                        ga[1] += e * (-6.0 * kAlpha * a[0] * a[1] -
                                      2.0 * kBeta * (a[3] * a[1] + a[2] * a[4]));
                        ga[2] += e * (-6.0 * kAlpha * a[0] * a[2] +
                                      2.0 * kBeta * (a[3] * a[2] - a[1] * a[4]));
                        ga[3] += e * (12.0 * kAlpha * a[0] * a[3] +
                                      kBeta * (a[2] * a[2] - a[1] * a[1]));
                        ga[4] += e * (12.0 * kAlpha * a[0] * a[4] - 2.0 * kBeta * a[1] * a[2]);
                    }
                    if (model.five_body) {
                        const double e = slope[nr + (l_max + 1) * na + k];
                        const double sum = sk[0] * sk[0] + sk[1] * sk[1] + sk[2] * sk[2];
                        for (int h = 0; h < 3; ++h) {
                            gk[h] += e * 4.0 * kFive * sum * sk[h];
                        }
                    }
                }

                // the derivatives by the pair vectors
                for (std::size_t k = 0; k < pairs; ++k) {
                    const std::int64_t p = first + static_cast<std::int64_t>(k);
                    const int tj = species[neighbors[p]];
                    double v[3];
                    vector_of(i, p, v);
                    const double r = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
                    const double u[3] = {v[0] / r, v[1] / r, v[2] / r};
                    double* t = &derivative[3 * static_cast<std::size_t>(p)];
                    t[0] = t[1] = t[2] = 0.0;
                    const double rc_r = 0.5 * (model.rc_radial[ti] + model.rc_radial[tj]);
                    if (r < rc_r) {
                        const double* gp = &radial_gp[k * nr];
                        double a = 0.0;
                        for (int m = 0; m < nr; ++m) {
                            a += slope[m] * gp[m];
                        }
                        for (int c = 0; c < 3; ++c) {
                            t[c] += a * u[c];
                        }
                    }
                    const double rc_a = 0.5 * (model.rc_angular[ti] + model.rc_angular[tj]);
                    if (r < rc_a) {
                        // sum_n (g'_n Y_h u + g_n grad Y_h) dE/ds_nh, the sums
                        // over n first, across the harmonics at once
                        const double* gk = &angular_g[k * na];
                        const double* gp = &angular_gp[k * na];
                        const double* yk = &y[k * harmonics];
                        const double* dy = &gradient[k * 3 * harmonics];
                        std::fill(along.begin(), along.end(), 0.0);
                        std::fill(across.begin(), across.end(), 0.0);
                        for (int m = 0; m < na; ++m) {
                            const double* gim = gi + m * harmonics;
                            for (int h = 0; h < harmonics; ++h) {
                                along[h] += gp[m] * gim[h];
                                across[h] += gk[m] * gim[h];
                            }
                        }
                        double a = 0.0, b[3] = {0.0, 0.0, 0.0};
                        for (int h = 0; h < harmonics; ++h) {
                            a += along[h] * yk[h];
                            for (int c = 0; c < 3; ++c) {
                                b[c] += across[h] * dy[3 * h + c];
                            }
                        }
                        for (int c = 0; c < 3; ++c) {
                            t[c] += a * u[c] + b[c];
                        }
                        if (zbl) {
                            for (int c = 0; c < 3; ++c) {
                                t[c] += 0.5 * zbl_slope[k] * u[c];
                            }
                        }
                    }
                }
            }
        },
        stage(control, 0, 2));

    if (!derivatives) {
        return;
    }
    // Forces and virials: each atom gathers the derivatives of its own energy
    // and those of its neighbors' energies by the reverse pairs, r_ji = -r_ij;
    // the virial of a derivative of a neighbor's energy goes to the atom.
    // the pairs reversed are quick: cancelled, but not in the progress
    std::vector<std::int64_t> found;
    if (given == nullptr) {
        found = reverse_pairs(n, offsets, neighbors, shifts, {control.cancel, {}});
        given = found.data();
    }
    const std::int64_t* reverse = given;
    parallel_for(
        n, 0,
        [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t i = begin; i < end; ++i) {
                double force[3] = {0.0, 0.0, 0.0};
                double w[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
                for (std::int64_t p = offsets[i]; p < offsets[i + 1]; ++p) {
                    double v[3];
                    vector_of(i, p, v);
                    const double* t_ij = &derivative[3 * static_cast<std::size_t>(p)];
                    const double* t_ji = &derivative[3 * static_cast<std::size_t>(reverse[p])];
                    for (int a = 0; a < 3; ++a) {
                        force[a] += t_ij[a] - t_ji[a];
                        for (int b = 0; b < 3; ++b) {
                            w[3 * a + b] += v[a] * t_ji[b];
                        }
                    }
                }
                for (int a = 0; a < 3; ++a) {
                    forces[3 * i + a] = force[a];
                }
                if (virials != nullptr) {
                    for (int k = 0; k < 9; ++k) {
                        virials[9 * i + k] = w[k];
                    }
                }
            }
        },
        stage(control, 1, 2));
}

void compute_nep_frames(const NepModel& model, const neighbor::Frames& frames,
                        const std::int32_t* species, double cutoff, double* energies,
                        double* forces, double* virials, double* descriptors,
                        const Control& control) {
    const auto dim = static_cast<std::size_t>(model.dim);
    neighbor::for_each_frame(
        frames,
        [&](std::int64_t k) {
            const std::int64_t n = frames.atoms(k), s = frames.starts[k];
            const auto atoms = static_cast<std::size_t>(n);
            double* sum = forces != nullptr ? virials + 9 * k : descriptors + dim * static_cast<std::size_t>(k);
            const std::size_t width = forces != nullptr ? 9 : dim;
            std::fill(sum, sum + width, 0.0);
            if (n == 0) {
                if (forces == nullptr) {
                    std::fill(sum, sum + width, std::nan(""));
                }
                return;
            }
            const neighbor::NeighborPairs pairs = frames.pairs(k, cutoff);
            std::vector<double> each(width * atoms);
            compute_nep(model, n, species + s, frames.positions + 3 * s, frames.matrices + 9 * k,
                        pairs.offsets.data(), pairs.neighbors.data(), pairs.shifts.data(),
                        forces != nullptr ? energies + s : nullptr,
                        forces != nullptr ? forces + 3 * s : nullptr,
                        forces != nullptr ? each.data() : nullptr,
                        forces != nullptr ? nullptr : each.data());
            for (std::size_t i = 0; i < atoms; ++i) {
                for (std::size_t c = 0; c < width; ++c) {
                    sum[c] += each[width * i + c];
                }
            }
            if (forces == nullptr) {
                for (std::size_t c = 0; c < width; ++c) {
                    sum[c] /= static_cast<double>(n);
                }
            }
        },
        control);
}

}  // namespace mdapy::calculators
