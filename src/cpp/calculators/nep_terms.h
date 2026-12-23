// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

//
// The terms of NEP that its energies (nep.cpp) and its swaps
// (monte_carlo/nep_swaps.cpp) share.

#pragma once

#include <algorithm>
#include <cmath>

#include "calculators/nep.h"

namespace mdapy::calculators {

constexpr double kPi = 3.14159265358979323846;

// Four-body invariant of the l = 2 harmonics, the Wigner 3j coupling
// (2 2 2; m1 m2 m3) written for the real harmonics s0 (m = 0), s1, s2
// (m = 1, cosine and sine), s3, s4 (m = 2):
// alpha (-2 s0^3 - 3 s0 (s1^2 + s2^2) + 6 s0 (s3^2 + s4^2))
//   + beta (s3 (s2^2 - s1^2) - 2 s1 s2 s4).
inline const double kAlpha = 1.0 / std::sqrt(70.0);
inline const double kBeta = 3.0 * std::sqrt(210.0) / 70.0;
// Five-body invariant of the l = 1 harmonics, the couplings through
// l = 0, 1, 2 summed: (7 / 15) (s0^2 + s1^2 + s2^2)^2.
constexpr double kFive = 7.0 / 15.0;

// f_k(r) = (T_k(x) + 1) fc(r) / 2 with x = 2 (r / rc - 1)^2 - 1 and the
// cosine cutoff fc, and the derivatives by r, for k = 0..k_max.
inline void chebyshev_basis(double r, double rc, int k_max, double* f, double* fp) {
    const double u = r / rc - 1.0;
    const double x = 2.0 * u * u - 1.0;
    const double dx = 4.0 * u / rc;
    const double fc = 0.5 * std::cos(kPi * r / rc) + 0.5;
    const double fcp = -0.5 * kPi / rc * std::sin(kPi * r / rc);
    f[0] = fc;
    fp[0] = fcp;
    double t0 = 1.0, t1 = x;  // T_{k-2} and T_{k-1}
    double d0 = 0.0, d1 = 1.0;  // and their derivatives by x
    for (int k = 1; k <= k_max; ++k) {
        if (k >= 2) {
            const double t2 = 2.0 * x * t1 - t0;
            const double d2 = 2.0 * t1 + 2.0 * x * d1 - d0;
            t0 = t1;
            t1 = t2;
            d0 = d1;
            d1 = d2;
        }
        f[k] = 0.5 * (t1 + 1.0) * fc;
        fp[k] = 0.5 * (d1 * dx * fc + (t1 + 1.0) * fcp);
    }
}

// At most this many radial functions, or Chebyshev polynomials, of each
// kind (GPUMD allows 20).
constexpr int kMaxFunctions = 32;

// g_n = sum_k c[n][k] f_k and, unless gp is null, gp_n = sum_k c[n][k]
// fp_k for n < count, from c swapped to [k][n]: each sum runs over k in
// order, across n at once.
inline void contract(const double* c, int count, int k_count, const double* f, const double* fp,
              double* g, double* gp) {
    double sum[kMaxFunctions] = {}, sum_p[kMaxFunctions] = {};
    if (gp == nullptr) {
        for (int k = 0; k < k_count; ++k) {
            const double* row = c + k * count;
            for (int n = 0; n < count; ++n) {
                sum[n] += row[n] * f[k];
            }
        }
        std::copy(sum, sum + count, g);
        return;
    }
    for (int k = 0; k < k_count; ++k) {
        const double* row = c + k * count;
        for (int n = 0; n < count; ++n) {
            sum[n] += row[n] * f[k];
            sum_p[n] += row[n] * fp[k];
        }
    }
    std::copy(sum, sum + count, g);
    std::copy(sum_p, sum_p + count, gp);
}

// The real spherical harmonics of the unit vector u, in the order of
// NepModel::harmonics with the cosine before the sine of each m > 0, and,
// unless gradient is null, their gradients (h x 3) by the vector u * r.
inline void evaluate_harmonics(const NepModel& model, const double* u, double r, double* y,
                        double* gradient) {
    const int l_max = model.l_max;
    double re[9], im[9], zp[9];
    re[0] = 1.0;
    im[0] = 0.0;
    zp[0] = 1.0;
    for (int m = 1; m <= l_max; ++m) {
        re[m] = re[m - 1] * u[0] - im[m - 1] * u[1];
        im[m] = re[m - 1] * u[1] + im[m - 1] * u[0];
        zp[m] = zp[m - 1] * u[2];
    }
    const double* c = model.harmonics.data();
    int h = 0;
    for (int l = 1; l <= l_max; ++l) {
        for (int m = 0; m <= l; ++m) {
            double p = 0.0, dp = 0.0;
            for (int k = 0; k <= l - m; ++k) {
                p += c[k] * zp[k];
                if (k > 0) {
                    dp += k * c[k] * zp[k - 1];
                }
            }
            c += l - m + 1;
            double g[2][3];
            if (m == 0) {
                y[h] = p;
                g[0][0] = 0.0;
                g[0][1] = 0.0;
                g[0][2] = dp;
            } else {
                y[h] = p * re[m];
                y[h + 1] = p * im[m];
                g[0][0] = p * m * re[m - 1];
                g[0][1] = -p * m * im[m - 1];
                g[0][2] = dp * re[m];
                g[1][0] = p * m * im[m - 1];
                g[1][1] = p * m * re[m - 1];
                g[1][2] = dp * im[m];
            }
            const int parts = m == 0 ? 1 : 2;
            if (gradient != nullptr) {
                // the gradient of y(r / |r|) is the tangential part over |r|
                for (int s = 0; s < parts; ++s) {
                    const double radial = g[s][0] * u[0] + g[s][1] * u[1] + g[s][2] * u[2];
                    for (int a = 0; a < 3; ++a) {
                        gradient[3 * (h + s) + a] = (g[s][a] - radial * u[a]) / r;
                    }
                }
            }
            h += parts;
        }
    }
}

// The ZBL energy of a pair and its derivative by r; row from NepModel::zbl.
inline void zbl_pair(const double* row, double r, double& energy, double& derivative) {
    const double inner = row[0], outer = row[1];
    double s = 1.0, sp = 0.0;
    if (r >= outer) {
        energy = derivative = 0.0;
        return;
    }
    if (r >= inner) {
        const double w = kPi / (outer - inner);
        s = 0.5 * std::cos(w * (r - inner)) + 0.5;
        sp = -0.5 * w * std::sin(w * (r - inner));
    }
    const double x = r * row[3];
    double phi = 0.0, phip = 0.0;
    for (int k = 0; k < 4; ++k) {
        const double term = row[4 + 2 * k] * std::exp(-row[5 + 2 * k] * x);
        phi += term;
        phip -= row[5 + 2 * k] * term;
    }
    const double v = row[2] * phi / r;
    const double vp = row[2] * (phip * row[3] / r - phi / (r * r));
    energy = v * s;
    derivative = vp * s + v * sp;
}

// The angular descriptors before their scaling, from the sums s of harmonics
// (n_angular + 1, harmonics): per l, then four-body, then five-body.
inline void nep_invariants(const NepModel& model, const double* s, double* q) {
    const int na = model.n_angular + 1, harmonics = model.harmonic_count();
    const int l_max = model.l_max;
    for (int l = 1; l <= l_max; ++l) {
        for (int k = 0; k < na; ++k) {
            const double* sk = &s[k * harmonics];
            double sum = 0.0;
            for (int h = l * l - 1; h < (l + 1) * (l + 1) - 1; ++h) {
                sum += sk[h] * sk[h];
            }
            q[(l - 1) * na + k] = sum;
        }
    }
    for (int k = 0; k < na; ++k) {
        const double* sk = &s[k * harmonics];
        if (model.four_body) {
            const double* a = sk + 3;
            q[l_max * na + k] =
                kAlpha * a[0] *
                    (-2.0 * a[0] * a[0] - 3.0 * (a[1] * a[1] + a[2] * a[2]) +
                     6.0 * (a[3] * a[3] + a[4] * a[4])) +
                kBeta * (a[3] * (a[2] * a[2] - a[1] * a[1]) - 2.0 * a[1] * a[2] * a[4]);
        }
        if (model.five_body) {
            const double sum = sk[0] * sk[0] + sk[1] * sk[1] + sk[2] * sk[2];
            q[(l_max + 1) * na + k] = kFive * sum * sum;
        }
    }
}

// The energy of the network of an atom from the inputs of its neurons.
inline double nep_energy(const NepModel& model, int species, const double* input) {
    const auto neurons = static_cast<std::size_t>(model.neurons);
    const double* w1 = &model.w1[static_cast<std::size_t>(species) * neurons];
    double energy = -model.b1;
    for (std::size_t k = 0; k < neurons; ++k) {
        energy += w1[k] * std::tanh(input[k]);
    }
    return energy;
}

}  // namespace mdapy::calculators
