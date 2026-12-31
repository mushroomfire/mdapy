// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The ground state of a positron among superposed free atoms, and the rate at
// which it annihilates with their electrons. In hartree atomic units, the rate
// in electrons per bohr^3.
//
// The wave function psi is real and lives on the points of a grid over a
// periodic cell. The potential is that of the points; the kinetic energy is
// exact for the waves of the grid, by Fourier transforms. The state is found by
// conjugate gradients: each step takes the best mixture of psi, of the
// preconditioned residual w = (T + s)^-1 (H - E) psi and of the last step p. As
// T w is the residual less s w, a step needs one round of transforms. The steps
// begin on a grid of every second point.
//
// This header holds what the processor and the GPU share: the functionals, the
// sum over the atoms at a point, and the steps.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/parallel.h"
#include "core/philox.h"  // MDAPY_HOST_DEVICE

namespace mdapy::analysis {

// ----- the electrons as the positron sees them -----

// The correlation of a positron with electrons of one density, in the limit of
// no positron density.
struct PositronFunctional {
    // of the enhancement: 0 Boronski and Nieminen, 1 Arponen and Pajanne, 2
    // Drummond et al.; the energy of the first two is that of Arponen and Pajanne
    // as parametrized by Boronski and Nieminen, of the third that of Drummond
    int form;
    double gradient;   // alpha of the gradient correction, 0 without
    double screening;  // of the last term of form 0: 1 - 1 / eps, 1 in a metal
};

// The enhancement gamma of the electron density at the positron.
MDAPY_HOST_DEVICE inline double positron_enhancement(const PositronFunctional& f, double rs) {
    const double root = std::sqrt(rs), r2 = rs * rs, r3 = r2 * rs;
    if (f.form == 0) {
        return 1.0 + 1.23 * rs + 0.8295 * rs * root - 1.26 * r2 + 0.3286 * r2 * root +
               f.screening * r3 / 6.0;
    }
    if (f.form == 1) return 1.0 + 1.23 * rs - 0.0742 * r2 + r3 / 6.0;
    const double third = std::cbrt(rs);
    return 1.0 + 1.23 * rs - 3.38208 * rs * root + 8.6957 * r2 - 7.37037 * r2 * third +
           1.75648 * r2 * third * third + 0.173694 * r3;
}

// The correlation energy of the positron, its potential.
MDAPY_HOST_DEVICE inline double positron_correlation(const PositronFunctional& f, double rs) {
    if (f.form == 2) {
        return (-0.260361 / rs - 0.261762 + 0.00375534 * rs - 0.262005 * 0.0270912 * rs * rs) /
               (1.0 + 0.113718 * rs + 0.0270912 * rs * rs);
    }
    // in rydberg
    double v = 0.0;
    if (rs <= 0.302) {
        const double l = std::log(rs);
        v = -1.56 / std::sqrt(rs) + (0.051 * l - 0.081) * l + 1.14;
    } else if (rs <= 0.56) {
        v = -0.92305 - 0.05459 / (rs * rs);
    } else if (rs <= 8.0) {
        const double x = 1.0 / (rs + 2.5);
        v = (-13.15111 * x + 2.8655) * x - 0.6298;
    } else {
        const double n = 0.75 / (3.14159265358979323846 * rs * rs * rs);
        v = (-179856.2768 * n + 186.4207) * n - 0.524;
    }
    return 0.5 * v;
}

// The correlation potential at an electron density and the square of its gradient,
// and by how much the density at the positron exceeds it.
MDAPY_HOST_DEVICE inline void positron_at(const PositronFunctional& f, double density,
                                          double gradient2, double& potential,
                                          double& enhancement) {
    constexpr double kPi = 3.14159265358979323846;
    const double n = density > 1e-14 ? density : 1e-14;
    const double rs = std::cbrt(0.75 / (kPi * n));
    potential = positron_correlation(f, rs);
    enhancement = positron_enhancement(f, rs);
    if (f.gradient > 0.0) {
        // |grad n|^2 / (n q)^2, q^2 = 4 k_F / pi of Thomas and Fermi
        const double q2 = 4.0 / kPi * std::cbrt(3.0 * kPi * kPi * n);
        const double e = f.gradient * gradient2 / (n * n * q2);
        potential *= std::exp(-e / 3.0);
        enhancement = 1.0 + (enhancement - 1.0) * std::exp(-e);
    }
}

// ----- the atoms -----

struct PositronGrid {
    int n[3];          // even
    double cell[9];    // rows, bohr
    double inverse[9];  // of cell: fractional = position . inverse
    double metric[9];  // (2 pi)^2 b_i . b_j / 2 of the reciprocal vectors
    double nearest;    // the least distance to a nucleus that counts, bohr
    // a sphere outside which the positron may not go, radius 0 without
    double center[3];
    double radius;
    MDAPY_HOST_DEVICE std::int64_t points() const {
        return static_cast<std::int64_t>(n[0]) * n[1] * n[2];
    }
};

// The free atoms: for each kind the density, that of the core and r times the
// potential at r = (i step)^2, each with its derivative by i.
constexpr int kPositronColumns = 6;
struct PositronTables {
    int points;
    double step;
    const double* values;   // kinds x points x kPositronColumns
    const double* cutoffs;  // kinds, bohr
};

// The atoms and their images around the cell in bins of equal fractions of it.
struct PositronBins {
    int n[3];
    double low[3], per_fraction[3];  // bin = (fraction - low) per_fraction
    double span[3];                  // the longest cutoff in fractions
    const std::int64_t* first;       // n0 n1 n2 + 1
    const double* positions;         // 3 each, bohr
    const int* kinds;
};

struct PositronValues {
    double density = 0.0, core = 0.0, potential = 0.0;
    double slope = 0.0;  // the derivative of the density by r over r
};

// The values of an atom at a distance, 0 beyond its cutoff.
MDAPY_HOST_DEVICE inline PositronValues positron_atom(const PositronTables& t, int kind, double r) {
    PositronValues out;
    if (!(r < t.cutoffs[kind])) return out;
    const double s = std::sqrt(r), u = s / t.step;
    const int i = static_cast<int>(u);
    const double x = u - i, y = 1.0 - x;
    const double* a = t.values + (static_cast<std::int64_t>(kind) * t.points + i) * kPositronColumns;
    const double* b = a + kPositronColumns;
    const double h0 = y * y * (1.0 + 2.0 * x), h1 = x * x * (3.0 - 2.0 * x);
    const double g0 = x * y * y, g1 = -x * x * y;
    out.density = h0 * a[0] + h1 * b[0] + g0 * a[1] + g1 * b[1];
    out.core = h0 * a[2] + h1 * b[2] + g0 * a[3] + g1 * b[3];
    out.potential = (h0 * a[4] + h1 * b[4] + g0 * a[5] + g1 * b[5]) / r;
    // by i, then by r = (i step)^2
    const double d = 6.0 * x * y * (b[0] - a[0]) + y * (1.0 - 3.0 * x) * a[1] +
                     x * (3.0 * x - 2.0) * b[1];
    out.slope = d / (2.0 * s * t.step * r);
    return out;
}

// The position of a point of the grid.
MDAPY_HOST_DEVICE inline void positron_point(const PositronGrid& g, int i, int j, int k,
                                             double fraction[3], double at[3]) {
    fraction[0] = static_cast<double>(i) / g.n[0];
    fraction[1] = static_cast<double>(j) / g.n[1];
    fraction[2] = static_cast<double>(k) / g.n[2];
    for (int d = 0; d < 3; ++d) {
        at[d] = fraction[0] * g.cell[d] + fraction[1] * g.cell[3 + d] + fraction[2] * g.cell[6 + d];
    }
}

// The potential of the positron at a point and the enhancement there.
MDAPY_HOST_DEVICE inline void positron_field(const PositronFunctional& f, const PositronGrid& g,
                                             const PositronTables& t, const PositronBins& b,
                                             const double fraction[3], const double at[3],
                                             double& potential, double& enhancement) {
    double density = 0.0, coulomb = 0.0, gradient[3] = {0.0, 0.0, 0.0};
    int from[3], to[3];
    for (int d = 0; d < 3; ++d) {
        const double u = (fraction[d] - b.low[d]) * b.per_fraction[d];
        const double reach = b.span[d] * b.per_fraction[d];
        from[d] = static_cast<int>(std::floor(u - reach));
        to[d] = static_cast<int>(std::floor(u + reach));
        from[d] = from[d] < 0 ? 0 : from[d];
        to[d] = to[d] >= b.n[d] ? b.n[d] - 1 : to[d];
    }
    for (int x = from[0]; x <= to[0]; ++x) {
        for (int y = from[1]; y <= to[1]; ++y) {
            // the bins along the third direction follow one another
            const std::int64_t row = (static_cast<std::int64_t>(x) * b.n[1] + y) * b.n[2];
            const std::int64_t last = b.first[row + to[2] + 1];
            for (std::int64_t a = b.first[row + from[2]]; a < last; ++a) {
                const double dx = at[0] - b.positions[3 * a], dy = at[1] - b.positions[3 * a + 1];
                const double dz = at[2] - b.positions[3 * a + 2];
                const double r2 = dx * dx + dy * dy + dz * dz;
                const int kind = b.kinds[a];
                if (!(r2 < t.cutoffs[kind] * t.cutoffs[kind])) continue;
                const double r = std::sqrt(r2);
                const PositronValues v = positron_atom(t, kind, r > g.nearest ? r : g.nearest);
                density += v.density;
                coulomb += v.potential;
                gradient[0] += v.slope * dx;
                gradient[1] += v.slope * dy;
                gradient[2] += v.slope * dz;
            }
        }
    }
    positron_at(f, density,
                gradient[0] * gradient[0] + gradient[1] * gradient[1] + gradient[2] * gradient[2],
                potential, enhancement);
    potential += coulomb;
    if (g.radius > 0.0) {
        double r2 = 0.0;
        for (int d = 0; d < 3; ++d) r2 += (at[d] - g.center[d]) * (at[d] - g.center[d]);
        constexpr double kWall = 50.0;  // hartree
        if (r2 > g.radius * g.radius) potential = potential > kWall ? potential : kWall;
    }
}

// The kinetic energy of the wave (a, b, c) of the grid, c from 0 to n / 2. A wave
// of half the points along a direction is as much its own opposite, so that the
// products with it are left out: the energy stays the same for opposite waves.
MDAPY_HOST_DEVICE inline double positron_kinetic(const PositronGrid& g, int a, int b, int c) {
    const int half[3] = {g.n[0] / 2, g.n[1] / 2, g.n[2] / 2};
    const int at[3] = {a, b, c};
    double m[3];
    bool own[3];
    for (int d = 0; d < 3; ++d) {
        own[d] = at[d] == half[d];
        m[d] = at[d] > half[d] ? at[d] - g.n[d] : at[d];
    }
    double sum = m[0] * m[0] * g.metric[0] + m[1] * m[1] * g.metric[4] + m[2] * m[2] * g.metric[8];
    if (!own[0] && !own[1]) sum += 2.0 * m[0] * m[1] * g.metric[1];
    if (!own[0] && !own[2]) sum += 2.0 * m[0] * m[2] * g.metric[2];
    if (!own[1] && !own[2]) sum += 2.0 * m[1] * m[2] * g.metric[5];
    return sum;
}

// The products of psi, w and p, and of these with H on them: xx is 1.
struct PositronProducts {
    double xw = 0, xp = 0, ww = 0, wp = 0, pp = 0;
    double hxx = 0, hxw = 0, hxp = 0, hww = 0, hwp = 0, hpp = 0;
};
constexpr int kPositronProducts = 11;

// The mixture x' = a x + b w + c p.
struct PositronMixture {
    double a = 1, b = 0, c = 0;
};

// The mixture of the least energy, normalized.
PositronMixture best_mixture(const PositronProducts& p, bool with_last);

struct PositronResult {
    double energy = 0, residual = 0;
    int steps = 0;
    bool converged = false;
};

// The steps to the ground state on a grid, of which space holds the fields:
//   apply()               h = H x from anew; the energy, of x normalized first
//   residual(e)           w = h - e x; its norm
//   precondition(s)       w = (T + s)^-1 w
//   products(e, s, last)  those above
//   mix(e, s, m, last)    p = b w + c p, x = a x + p, and h and H p with them;
//                         returns the energy
template <class Space>
PositronResult positron_ground(Space& space, double tolerance, int most, const Control& control) {
    // hartree: near the kinetic energy of the waves that the potential of the ions mixes in
    constexpr double kShift = 0.5;
    PositronResult out;
    out.energy = space.apply();
    bool last = false, fresh = true;
    double best = 0.0;
    int since = 0;
    for (;; ++out.steps) {
        if (control.cancel != nullptr && control.cancel->cancelled()) throw Cancelled();
        out.residual = space.residual(out.energy);
        if (out.residual < tolerance) {
            // h came by the steps: once more from x itself
            if (fresh) {
                out.converged = true;
                break;
            }
            out.energy = space.apply();
            fresh = true;
            out.residual = space.residual(out.energy);
            if (out.residual < 1.5 * tolerance) {
                out.converged = true;
                break;
            }
            last = false;
        }
        if (out.steps == 0 || out.residual < 0.9 * best) {
            best = out.residual;
            since = 0;
        } else if (++since > 60) {
            break;  // at the end of the precision
        }
        if (out.steps == most) break;
        space.precondition(kShift);
        const PositronMixture m = best_mixture(space.products(out.energy, kShift, last), last);
        out.energy = space.mix(out.energy, kShift, m, last);
        last = true;
        fresh = false;
        if (control.monitor && !control.monitor(out.steps + 1, most)) throw Cancelled();
    }
    return out;
}

// The host's copy of the bins, with the images of the atoms around the cell.
struct PositronAtoms {
    // positions (3 count), bohr, anywhere; with images also those that reach the
    // cell from its copies
    PositronAtoms(const PositronGrid& grid, const PositronTables& tables, std::int64_t count,
                  const double* positions, const int* kinds, bool images);
    PositronBins view() const;

    std::vector<std::int64_t> first;
    std::vector<double> positions;
    std::vector<int> kinds;
    int n[3];
    double low[3], per_fraction[3], span[3];
};

struct PositronSample {
    PositronGrid grid;
    PositronTables tables;
    PositronFunctional functional;
    std::int64_t count;
    const double* positions;  // bohr
    const int* kinds;
    bool images;
    double tolerance;  // of the residual, hartree
    int steps;
};

// The grid of every second point.
PositronGrid coarser(const PositronGrid& grid);
bool can_coarsen(const PositronGrid& grid);

// The ground state: density (points) of the positron per bohr^3, and of each atom
// (count, 2) the electrons per bohr^3 that the positron meets of it, all and those
// of the core.
template <class Real>
PositronResult positron_state(const PositronSample& sample, double* density, double* shares,
                              const Control& control);

extern template PositronResult positron_state<float>(const PositronSample&, double*, double*,
                                                     const Control&);
extern template PositronResult positron_state<double>(const PositronSample&, double*, double*,
                                                      const Control&);

}  // namespace mdapy::analysis
