// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "calculators/meam.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

#include "calculators/many_body.h"
#include "neighbor/frame.h"

namespace mdapy::calculators {

namespace {

using M = MeamPotential;

bool is_zero(double x) { return std::fabs(x) < 1e-20; }
bool is_one(double x) { return std::fabs(x - 1.0) < 1e-20; }
double divide_or_zero(double n, double d) { return is_zero(d) ? 0.0 : n / d; }

// (1 - (1 - x)^4)^2 and its derivative, 0 below 0 and 1 above 1
double cutoff_and_slope(double x, double& slope) {
    if (x >= 1.0) {
        slope = 0.0;
        return 1.0;
    }
    if (x <= 0.0) {
        slope = 0.0;
        return 0.0;
    }
    const double a = 1.0 - x, a3 = a * a * a, a4 = a * a3, b = 1.0 - a4;
    slope = 8 * b * a3;
    return b * b;
}

// The derivative of C_ikj by r_ij^2, and by r_ik^2 and r_jk^2
double dc_by_rij(double rij2, double rik2, double rjk2) {
    const double rij4 = rij2 * rij2, a = rik2 - rjk2, b = rik2 + rjk2, asq = a * a;
    double denom = rij4 - asq;
    denom = denom * denom;
    return -4 * (-2 * rij2 * asq + rij4 * b + asq * b) / denom;
}

void dc_by_rik_rjk(double rij2, double rik2, double rjk2, double& d1, double& d2) {
    const double rij4 = rij2 * rij2, rik4 = rik2 * rik2, rjk4 = rjk2 * rjk2, a = rik2 - rjk2;
    double denom = rij4 - a * a;
    denom = denom * denom;
    d1 = 4 * rij2 * (rij4 + rik4 + 2 * rik2 * rjk2 - 3 * rjk4 - 2 * rij2 * a) / denom;
    d2 = 4 * rij2 * (rij4 - 3 * rik4 + 2 * rik2 * rjk2 + rjk4 + 2 * rij2 * a) / denom;
}

double g_of_gamma(const M& m, double gamma, int ibar) {
    switch (ibar) {
        case 0:
        case 4: {
            const double switchpoint = -m.gsmooth_factor / (m.gsmooth_factor + 1);
            if (gamma < switchpoint) {
                if (gamma == 0.0) {
                    return 0.0;
                }
                return std::sqrt(1 / (m.gsmooth_factor + 1) *
                                 std::pow(switchpoint / gamma, m.gsmooth_factor));
            }
            return std::sqrt(1.0 + gamma);
        }
        case 1:
            return std::exp(gamma / 2.0);
        case 3:
            return 2.0 / (1.0 + std::exp(-gamma));
        default:  // -5
            return 1.0 + gamma >= 0 ? std::sqrt(1.0 + gamma) : -std::sqrt(-1.0 - gamma);
    }
}

double g_and_slope(const M& m, double gamma, int ibar, double& dg) {
    double g;
    switch (ibar) {
        case 0:
        case 4: {
            const double switchpoint = -m.gsmooth_factor / (m.gsmooth_factor + 1);
            if (gamma < switchpoint) {
                g = std::sqrt(1 / (m.gsmooth_factor + 1) *
                              std::pow(switchpoint / gamma, m.gsmooth_factor));
                dg = -m.gsmooth_factor * g / (2.0 * gamma);
                return g;
            }
            g = std::sqrt(1.0 + gamma);
            dg = 1.0 / (2.0 * g);
            return g;
        }
        case 1:
            g = std::exp(gamma / 2.0);
            dg = g / 2.0;
            return g;
        case 3:
            g = 2.0 / (1.0 + std::exp(-gamma));
            dg = g * (2.0 - g) / 2;
            return g;
        default:  // -5
            if (1.0 + gamma >= 0) {
                g = std::sqrt(1.0 + gamma);
                dg = 1.0 / (2.0 * g);
            } else {
                g = -std::sqrt(-1.0 - gamma);
                dg = -1.0 / (2.0 * g);
            }
            return g;
    }
}

double embedding(const M& m, int a, double rhobar, double& df) {
    const double aec = m.of(M::A, a) * m.of(M::EC, a);
    if (rhobar > 0.0) {
        const double lrb = std::log(rhobar);
        df = aec * (1.0 + lrb);
        return aec * rhobar * lrb;
    }
    if (m.emb_lin_neg == 0) {
        df = 0.0;
        return 0.0;
    }
    df = -aec;
    return -aec * rhobar;
}

constexpr double kV2[6] = {1, 2, 2, 1, 2, 1};
constexpr double kV3[10] = {1, 3, 3, 3, 6, 3, 1, 3, 3, 1};

// The neighbors of a centre within the reach of its screening, and what its
// energy gives each: the derivative of the energy by the vector to it, and
// its share of the virial.
struct Near {
    std::vector<double> x, y, z, square, from;  // from: squares of distances from another
    std::vector<int> species;
    std::vector<std::int64_t> pair, atom;
    std::vector<double> derivative, virial;  // 3 and 9 each

    void clear() {
        for (auto* v : {&x, &y, &z, &square}) v->clear();
        species.clear();
        pair.clear();
        atom.clear();
    }
    std::size_t size() const { return x.size(); }
};

// The neighbors of atom i within reach, in the order of the list.
void find_near(std::int64_t i, double reach2, const std::int32_t* species,
               const double* positions, const double* matrix, const std::int64_t* offsets,
               const index_t* neighbors, const std::int8_t* shifts, Near& near) {
    near.clear();
    for (std::int64_t p = offsets[i]; p < offsets[i + 1]; ++p) {
        const auto j = static_cast<std::int64_t>(neighbors[p]);
        double r[3];
        const double square = neighbor::pair_vector(positions + 3 * i, positions + 3 * j,
                                                    shifts + 3 * p, matrix, r);
        if (square > reach2) {
            continue;
        }
        near.x.push_back(r[0]);
        near.y.push_back(r[1]);
        near.z.push_back(r[2]);
        near.square.push_back(square);
        near.species.push_back(species[j]);
        near.pair.push_back(p);
        near.atom.push_back(j);
    }
}

// A neighbor k that screens a pair in part: the slope of the logarithm of its
// factor by C_ikj, and the square of its distance from the other atom.
struct Screen {
    std::size_t k;
    double slope, rjk2;
};

// A pair of the centre not screened whole: its distance and direction, its
// screening times the cutoff function S, the derivative of S by the distance
// over the distance, its part of the screens, and the atomic densities of the
// neighbor with their slopes.
struct Bond {
    std::size_t j;
    int species;
    double r, inverse, u[3], s, ds;
    std::size_t first, last;
    double rho[4], slope[4];
};

struct Work {
    Near near;
    std::vector<Bond> bonds;
    std::vector<Screen> screens;
};

// The pairs of the centre of species ei: their screening by its neighbors.
void find_bonds(const M& m, int ei, Work& work) {
    Near& near = work.near;
    const std::size_t count = near.size();
    const double rc2 = m.rc * m.rc, drinv = 1.0 / m.delr;
    work.bonds.clear();
    work.screens.clear();
    near.from.resize(count);
    const double *x = near.x.data(), *y = near.y.data(), *z = near.z.data(),
                 *square = near.square.data();
    double* from = near.from.data();
    for (std::size_t j = 0; j < count; ++j) {
        const double rij2 = square[j];
        if (!(rij2 < rc2)) {
            continue;
        }
        const double xj = x[j], yj = y[j], zj = z[j];
        for (std::size_t k = 0; k < count; ++k) {
            const double dx = x[k] - xj, dy = y[k] - yj, dz = z[k] - zj;
            from[k] = dx * dx + dy * dy + dz * dz;
        }
        const int ej = near.species[j];
        const double bound = m.ebound[static_cast<std::size_t>(ei * m.elements + ej)] * rij2;
        const std::size_t first = work.screens.size();
        double s = 1.0;
        for (std::size_t k = 0; k < count; ++k) {
            const double rik2 = square[k], rjk2 = from[k];
            if (rik2 > bound || rjk2 > bound) {
                continue;
            }
            const double xik = rik2 / rij2, xjk = rjk2 / rij2;
            const double a = 1 - (xik - xjk) * (xik - xjk);
            if (a <= 0.0) {  // j itself too, its a zero
                continue;
            }
            const double cikj = (2.0 * (xik + xjk) + a - 2.0) / a;
            const std::size_t t = m.triple(ei, ej, near.species[k]);
            const double cmax = m.cmax[t], cmin = m.cmin[t];
            if (cikj >= cmax) {
                continue;
            }
            if (cikj <= cmin) {
                s = 0.0;
                break;
            }
            const double width = cmax - cmin;
            double slope;
            const double factor = cutoff_and_slope((cikj - cmin) / width, slope);
            s *= factor;
            work.screens.push_back({k, slope / (width * factor), rjk2});
        }
        if (is_zero(s)) {
            work.screens.resize(first);
            continue;
        }
        Bond b;
        b.j = j;
        b.species = ej;
        b.r = std::sqrt(rij2);
        b.inverse = 1.0 / b.r;
        b.u[0] = xj * b.inverse;
        b.u[1] = yj * b.inverse;
        b.u[2] = zj * b.inverse;
        double dfc;
        const double fc = cutoff_and_slope((m.rc - b.r) * drinv, dfc);
        b.s = s * fc;
        b.ds = 0.0;
        if (is_zero(b.s) || is_one(b.s)) {
            work.screens.resize(first);
        } else {
            for (std::size_t q = first; q < work.screens.size(); ++q) {
                const Screen& c = work.screens[q];
                b.ds += c.slope * dc_by_rij(rij2, square[c.k], c.rjk2);
            }
            b.ds = b.ds * b.s - s * dfc * drinv * b.inverse;
        }
        b.first = first;
        b.last = work.screens.size();
        const double re = m.of(M::RE, ej), a = b.r / re - 1.0, rho0 = m.of(M::RHO0, ej);
        for (int l = 0; l < 4; ++l) {
            const double beta = m.of(static_cast<M::Row>(M::BETA0 + l), ej);
            b.rho[l] = rho0 * std::exp(-beta * a);
            b.slope[l] = -beta / re * b.rho[l];
        }
        if (m.ialloy == 1) {
            for (int l = 1; l < 4; ++l) {
                const double t = m.of(static_cast<M::Row>(M::T1 + l - 1), ej);
                b.rho[l] *= t;
                b.slope[l] *= t;
            }
        }
        work.bonds.push_back(b);
    }
}

// The derivatives of the embedding energy of a centre by what its bonds add
// up to: by the sum of the spherical densities, of a neighbor of species e
// with its weights t, zero + sum of linear t + square t^2; by the moments of
// the other densities, one (3), two (6, symmetric, without the factor 2 of
// its components off the diagonal), trace, three (10, likewise) and vector
// (3).
struct Slopes {
    double zero, linear[3], square[3];
    double one[3], two[6], trace, three[10], vector[3];

    double spherical(const M& m, int e) const {
        double d = zero;
        for (int k = 0; k < 3; ++k) {
            const double t = m.of(static_cast<M::Row>(M::T1 + k), e);
            d += (linear[k] + square[k] * t) * t;
        }
        return d;
    }
};

// The embedding energy of a centre of species ei from its bonds.
double embed(const M& m, int ei, const std::vector<Bond>& bonds, Slopes& out) {
    double rho0 = 0.0, one[3] = {0, 0, 0}, two[6] = {0, 0, 0, 0, 0, 0}, trace = 0.0,
           three[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, vector[3] = {0, 0, 0};
    double t_ave[3] = {0, 0, 0}, tsq_ave[3] = {0, 0, 0};
    for (const Bond& b : bonds) {
        const double r0 = b.rho[0] * b.s, r1 = b.rho[1] * b.s, r2 = b.rho[2] * b.s,
                     r3 = b.rho[3] * b.s;
        const double ux = b.u[0], uy = b.u[1], uz = b.u[2];
        rho0 += r0;
        for (int k = 0; k < 3; ++k) {
            const double t = m.of(static_cast<M::Row>(M::T1 + k), b.species);
            t_ave[k] += t * r0;
            tsq_ave[k] += t * t * r0;
        }
        one[0] += r1 * ux;
        one[1] += r1 * uy;
        one[2] += r1 * uz;
        const double xx = ux * ux, xy = ux * uy, xz = ux * uz, yy = uy * uy, yz = uy * uz,
                     zz = uz * uz;
        two[0] += r2 * xx;
        two[1] += r2 * xy;
        two[2] += r2 * xz;
        two[3] += r2 * yy;
        two[4] += r2 * yz;
        two[5] += r2 * zz;
        trace += r2;
        three[0] += r3 * xx * ux;
        three[1] += r3 * xx * uy;
        three[2] += r3 * xx * uz;
        three[3] += r3 * xy * uy;
        three[4] += r3 * xy * uz;
        three[5] += r3 * xz * uz;
        three[6] += r3 * yy * uy;
        three[7] += r3 * yy * uz;
        three[8] += r3 * yz * uz;
        three[9] += r3 * zz * uz;
        vector[0] += r3 * ux;
        vector[1] += r3 * uy;
        vector[2] += r3 * uz;
    }
    // the squares of the three other densities
    double rho[3] = {0.0, -1.0 / 3.0 * trace * trace, 0.0};
    for (int a = 0; a < 3; ++a) {
        rho[0] += one[a] * one[a];
        rho[2] -= 3.0 / 5.0 * vector[a] * vector[a];
    }
    for (int k = 0; k < 6; ++k) rho[1] += kV2[k] * two[k] * two[k];
    for (int k = 0; k < 10; ++k) rho[2] += kV3[k] * three[k] * three[k];
    if (m.ialloy == 2) {
        for (int k = 0; k < 3; ++k) {
            t_ave[k] = rho0 > 0.0 ? m.of(static_cast<M::Row>(M::T1 + k), ei) : 0.0;
        }
    } else if (rho0 > 0.0) {
        for (int k = 0; k < 3; ++k) {
            t_ave[k] = m.ialloy == 1 ? divide_or_zero(t_ave[k], tsq_ave[k]) : t_ave[k] / rho0;
        }
    }
    double gamma = t_ave[0] * rho[0] + t_ave[1] * rho[1] + t_ave[2] * rho[2];
    if (rho0 > 0.0) {
        gamma = gamma / (rho0 * rho0);
    }
    const double z = m.of(M::Z, ei);
    const int ibar = static_cast<int>(m.of(M::IBAR, ei));
    const double shape[3] = {m.of(M::S1, ei), m.of(M::S2, ei), m.of(M::S3, ei)};
    double background, gbar = 1.0, dgbar = 0.0;
    if (m.mix_ref_t == 1) {
        if (ibar > 0) {
            const double gam =
                (t_ave[0] * shape[0] + t_ave[1] * shape[1] + t_ave[2] * shape[2]) / (z * z);
            gbar = g_and_slope(m, gam, ibar, dgbar);
        }
        background = m.of(M::RHO0, ei) * z * gbar;
    } else if (m.bkgd_dyn == 1) {
        background = m.of(M::RHO0, ei) * z;
    } else {
        background = m.of(M::RHO_REF, ei);
    }
    const double inverse = 1.0 / background;
    double dg;
    const double g = g_and_slope(m, gamma, ibar, dg);
    double slope;
    const double energy =
        embedding(m, ei, rho0 * g_of_gamma(m, gamma, ibar) / background, slope);
    // the density by rho0 at a fixed t_ave, by t_ave rho, and by t_ave alone
    // through the background
    const double by0 = slope * (g - 2 * dg * gamma) * inverse;
    const double by = is_zero(rho0) ? 0.0 : slope * (dg / rho0) * inverse;
    const double back =
        m.mix_ref_t == 1 ? slope * rho0 * g * dgbar / (gbar * z * z) * inverse : 0.0;
    out.zero = by0;
    for (int k = 0; k < 3; ++k) {
        const double by_t = by * rho[k] - back * shape[k];
        out.linear[k] = out.square[k] = 0.0;
        if (m.ialloy == 1) {
            out.linear[k] = divide_or_zero(by_t, tsq_ave[k]);
            out.square[k] = -out.linear[k] * t_ave[k];
        } else if (m.ialloy != 2 && !is_zero(rho0)) {
            out.linear[k] = by_t / rho0;
            out.zero -= out.linear[k] * t_ave[k];
        }
    }
    const double c1 = 2.0 * by * t_ave[0], c2 = 2.0 * by * t_ave[1], c3 = 2.0 * by * t_ave[2];
    for (int a = 0; a < 3; ++a) {
        out.one[a] = c1 * one[a];
        out.vector[a] = -3.0 / 5.0 * c3 * vector[a];
    }
    for (int k = 0; k < 6; ++k) out.two[k] = c2 * two[k];
    out.trace = -1.0 / 3.0 * c2 * trace;
    for (int k = 0; k < 10; ++k) out.three[k] = c3 * three[k];
    return energy;
}

// The energy of a centre of species ei, its embedding and half of its pair
// functions, and the derivatives of it by the vectors to its neighbors, in
// near; with virial, the shares of the virial of its terms, half of those of
// a pair and a third of those of a screening to each atom, as LAMMPS tallies
// them: own (9) and those of the neighbors in near.
double centre(const M& m, int ei, Work& work, bool virial, double* own) {
    Near& near = work.near;
    find_bonds(m, ei, work);
    near.derivative.assign(3 * near.size(), 0.0);
    if (virial) {
        near.virial.assign(9 * near.size(), 0.0);
        std::fill(own, own + 9, 0.0);
    }
    Slopes d;
    double energy = embed(m, ei, work.bonds, d);
    for (const Bond& b : work.bonds) {
        const double ux = b.u[0], uy = b.u[1], uz = b.u[2];
        const double at = b.r / m.dr;
        const int k = std::min(static_cast<int>(at), m.nr - 2);
        const double f = std::min(at - k, 1.0);
        const double* c = m.pair_knots(ei, b.species) + 7 * static_cast<std::size_t>(k);
        const double phi = ((c[3] * f + c[2]) * f + c[1]) * f + c[0];
        const double phip = (c[6] * f + c[5]) * f + c[4];
        energy += 0.5 * phi * b.s;

        // the moments along the bond, and the vectors they leave
        const double two[3] = {d.two[0] * ux + d.two[1] * uy + d.two[2] * uz,
                               d.two[1] * ux + d.two[3] * uy + d.two[4] * uz,
                               d.two[2] * ux + d.two[4] * uy + d.two[5] * uz};
        const double xx = ux * ux, xy = 2 * ux * uy, xz = 2 * ux * uz, yy = uy * uy,
                     yz = 2 * uy * uz, zz = uz * uz;
        const double* t = d.three;
        const double three[3] = {
            t[0] * xx + t[1] * xy + t[2] * xz + t[3] * yy + t[4] * yz + t[5] * zz,
            t[1] * xx + t[3] * xy + t[4] * xz + t[6] * yy + t[7] * yz + t[8] * zz,
            t[2] * xx + t[4] * xy + t[5] * xz + t[7] * yy + t[8] * yz + t[9] * zz};
        const double p1 = d.one[0] * ux + d.one[1] * uy + d.one[2] * uz;
        const double p2 = two[0] * ux + two[1] * uy + two[2] * uz;
        const double p3 = three[0] * ux + three[1] * uy + three[2] * uz;
        const double pv = d.vector[0] * ux + d.vector[1] * uy + d.vector[2] * uz;
        const double p0 = d.spherical(m, b.species);
        const double by_s = 0.5 * phi + p0 * b.rho[0] + p1 * b.rho[1] +
                            (p2 + d.trace) * b.rho[2] + (p3 + pv) * b.rho[3];
        const double by_r = 0.5 * phip + p0 * b.slope[0] + p1 * b.slope[1] +
                            (p2 + d.trace) * b.slope[2] + (p3 + pv) * b.slope[3];
        // the vector across the bond, over r, and all of it along the bond
        const double across = b.s * b.inverse;
        const double radial = p1 * b.rho[1] + 2 * p2 * b.rho[2] + (3 * p3 + pv) * b.rho[3];
        const double along = b.s * by_r + by_s * b.ds * b.r - across * radial;
        double g[3];
        for (int a = 0; a < 3; ++a) {
            g[a] = along * b.u[a] +
                   across * (b.rho[1] * d.one[a] + 2 * b.rho[2] * two[a] +
                             b.rho[3] * (3 * three[a] + d.vector[a]));
        }
        double* tj = &near.derivative[3 * b.j];
        for (int a = 0; a < 3; ++a) tj[a] += g[a];
        const double v[3] = {near.x[b.j], near.y[b.j], near.z[b.j]};
        double* wj = virial ? &near.virial[9 * b.j] : nullptr;
        if (virial) {
            for (int a = 0; a < 3; ++a) {
                for (int e = 0; e < 3; ++e) {
                    const double w = -0.25 * (v[a] * g[e] + v[e] * g[a]);
                    own[3 * a + e] += w;
                    wj[3 * a + e] += w;
                }
            }
        }
        // the screening by each k, of the squares of r_ik and r_jk
        const double rij2 = near.square[b.j];
        for (std::size_t q = b.first; q < b.last; ++q) {
            const Screen& screen = work.screens[q];
            const std::size_t n = screen.k;
            double d1, d2;
            dc_by_rik_rjk(rij2, near.square[n], screen.rjk2, d1, d2);
            const double scale = by_s * b.s * screen.slope;
            const double ik[3] = {near.x[n], near.y[n], near.z[n]};
            const double jk[3] = {ik[0] - v[0], ik[1] - v[1], ik[2] - v[2]};
            double fi[3], fj[3];  // of the energy by r_ik and by r_jk
            double* tk = &near.derivative[3 * n];
            for (int a = 0; a < 3; ++a) {
                fi[a] = scale * d1 * ik[a];
                fj[a] = scale * d2 * jk[a];
                tk[a] += fi[a] + fj[a];
                tj[a] -= fj[a];
            }
            if (virial) {
                double* wk = &near.virial[9 * n];
                for (int a = 0; a < 3; ++a) {
                    for (int e = 0; e < 3; ++e) {
                        const double w = -(1.0 / 6.0) * (ik[a] * fi[e] + jk[a] * fj[e] +
                                                         ik[e] * fi[a] + jk[e] * fj[a]);
                        own[3 * a + e] += w;
                        wj[3 * a + e] += w;
                        wk[3 * a + e] += w;
                    }
                }
            }
        }
    }
    return energy;
}

}  // namespace

MeamPotential make_meam_potential(int elements, const double* element, const double* ebound,
                                  const double* cmin, const double* cmax, const double* tables,
                                  int nr, const int* options, const double* numbers) {
    MeamPotential m;
    const auto e = static_cast<std::size_t>(elements);
    m.elements = elements;
    m.ialloy = options[0];
    m.mix_ref_t = options[1];
    m.emb_lin_neg = options[2];
    m.bkgd_dyn = options[3];
    m.rc = numbers[0];
    m.delr = numbers[1];
    m.gsmooth_factor = numbers[2];
    m.dr = numbers[3];
    m.cutoff = numbers[4];
    m.nr = nr;
    if (!(m.rc > 0.0) || !(m.delr > 0.0) || !(m.dr > 0.0) || !(m.cutoff >= m.rc)) {
        throw std::invalid_argument("MEAM cutoffs and spacings must be positive");
    }
    m.element.assign(element, element + 17 * e);
    m.ebound.assign(ebound, ebound + e * e);
    m.cmin.assign(cmin, cmin + e * e * e);
    m.cmax.assign(cmax, cmax + e * e * e);
    const std::size_t pairs = e * (e + 1) / 2, rows = static_cast<std::size_t>(nr);
    m.table.assign(tables, tables + pairs * 7 * rows);
    m.knots.resize(m.table.size());
    for (std::size_t p = 0; p < pairs; ++p) {
        for (std::size_t k = 0; k < rows; ++k) {
            for (std::size_t r = 0; r < 7; ++r) {
                m.knots[(p * rows + k) * 7 + r] = m.table[(p * 7 + r) * rows + k];
            }
        }
    }
    return m;
}

void compute_meam(const MeamPotential& m, std::int64_t n, const std::int32_t* species,
                  const double* positions, const double* matrix, const std::int64_t* offsets,
                  const index_t* neighbors, const std::int8_t* shifts, double* energies,
                  double* forces, double* virials, const Control& control,
                  const std::int64_t* given, std::int64_t centers) {
    const std::int64_t c = centers < 0 ? n : centers;
    std::vector<std::int64_t> found;
    if (given == nullptr) {
        found = reverse_pairs(n, offsets, neighbors, shifts, {control.cancel, {}});
        given = found.data();
    }
    const std::int64_t* reverse = given;
    const double reach2 = m.cutoff * m.cutoff;
    const bool virial = virials != nullptr;
    // what each centre gives the neighbors within its reach, at their pairs
    // of the list: the other pairs stay unwritten, their memory untouched
    const auto np = static_cast<std::size_t>(offsets[n]);
    const std::unique_ptr<double[]> derivative(new double[3 * np]);
    const std::unique_ptr<double[]> shares(virial ? new double[9 * np] : nullptr);
    parallel_for(
        c, 0,
        [&](std::int64_t begin, std::int64_t end) {
            Work work;
            for (std::int64_t i = begin; i < end; ++i) {
                find_near(i, reach2, species, positions, matrix, offsets, neighbors, shifts,
                          work.near);
                energies[i] = centre(m, species[i], work, virial,
                                     virial ? virials + 9 * i : nullptr);
                // its own sums first; the gather adds what its neighbors give
                double* f = forces + 3 * i;
                f[0] = f[1] = f[2] = 0.0;
                const Near& near = work.near;
                for (std::size_t k = 0; k < near.size(); ++k) {
                    const auto p = static_cast<std::size_t>(near.pair[k]);
                    for (std::size_t a = 0; a < 3; ++a) {
                        derivative[3 * p + a] = near.derivative[3 * k + a];
                        f[a] += near.derivative[3 * k + a];
                    }
                    if (virial) {
                        for (std::size_t a = 0; a < 9; ++a) {
                            shares[9 * p + a] = near.virial[9 * k + a];
                        }
                    }
                }
            }
        },
        stage(control, 0, 2));
    parallel_for(
        n, 0,
        [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t i = begin; i < end; ++i) {
                double* f = forces + 3 * i;
                double* w = virial ? virials + 9 * i : nullptr;
                if (i >= c) {  // the centre of no energy here
                    energies[i] = 0.0;
                    std::fill(f, f + 3, 0.0);
                    if (virial) std::fill(w, w + 9, 0.0);
                }
                for (std::int64_t p = offsets[i]; p < offsets[i + 1]; ++p) {
                    const auto j = static_cast<std::int64_t>(neighbors[p]);
                    if (j >= c) {
                        continue;
                    }
                    double r[3];
                    // the same number as for the reverse, whose vector is
                    // this one turned over
                    if (neighbor::pair_vector(positions + 3 * i, positions + 3 * j,
                                              shifts + 3 * p, matrix, r) > reach2) {
                        continue;
                    }
                    const auto q = static_cast<std::size_t>(reverse[p]);
                    for (std::size_t a = 0; a < 3; ++a) f[a] -= derivative[3 * q + a];
                    if (virial) {
                        for (std::size_t a = 0; a < 9; ++a) w[a] += shares[9 * q + a];
                    }
                }
            }
        },
        stage(control, 1, 2));
}

void compute_meam_once(const MeamPotential& m, std::int64_t n, const std::int32_t* species,
                       const double* positions, const double* matrix,
                       const std::int64_t* offsets, const index_t* neighbors,
                       const std::int8_t* shifts, std::int64_t centers, double* energies,
                       double* forces, double* virials) {
    std::fill(energies, energies + n, 0.0);
    std::fill(forces, forces + 3 * n, 0.0);
    const bool virial = virials != nullptr;
    if (virial) std::fill(virials, virials + 9 * n, 0.0);
    const double reach2 = m.cutoff * m.cutoff;
    Work work;
    for (std::int64_t i = 0; i < centers; ++i) {
        find_near(i, reach2, species, positions, matrix, offsets, neighbors, shifts, work.near);
        double own[9];
        energies[i] = centre(m, species[i], work, virial, own);
        const Near& near = work.near;
        double f[3] = {0.0, 0.0, 0.0};
        for (std::size_t k = 0; k < near.size(); ++k) {
            double* other = forces + 3 * near.atom[k];
            for (std::size_t a = 0; a < 3; ++a) {
                f[a] += near.derivative[3 * k + a];
                other[a] -= near.derivative[3 * k + a];
            }
            if (virial) {
                double* w = virials + 9 * near.atom[k];
                for (std::size_t a = 0; a < 9; ++a) w[a] += near.virial[9 * k + a];
            }
        }
        for (int a = 0; a < 3; ++a) forces[3 * i + a] += f[a];
        if (virial) {
            for (int a = 0; a < 9; ++a) virials[9 * i + a] += own[a];
        }
    }
}

}  // namespace mdapy::calculators
