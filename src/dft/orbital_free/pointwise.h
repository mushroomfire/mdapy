// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The orbital-free DFT at one point, on the processor and the GPU, in hartree
// atomic units: the kinetic energy densities of Thomas and Fermi, of Luo,
// Karasiev and Trickey (LKT) and those of electrons at a temperature, with
// their derivatives by the density n and by sigma = |grad n|^2; the response
// of the uniform gas of Lindhard; the B-splines that spread the ions on the
// grid; and the local potential from its table.

#pragma once

#include <cmath>
#include <cstddef>

#include "dft/xc/dual.h"
#include "dft/xc/thermal.h"
#include "dft/xc/xc.h"

namespace mdapy::dft::orbital_free {

constexpr double kPi = 3.14159265358979323846264338327950288;
constexpr double kThomasFermi = 2.8712340001881918;   // (3/10) (3 pi^2)^(2/3)
constexpr double kThreePi2 = 29.608813203268075;      // 3 pi^2
constexpr double kReduced = 38.283120002509224;       // 4 (3 pi^2)^(2/3): s^2 = sigma / (this n^(8/3))
constexpr double kLkt = 1.3;                          // a of LKT
constexpr double kExtended = 0.8324420427740128;      // 1 / (2 (4/3)^(1/3) - 1), kappa of extended Wang-Teter
constexpr double kLeast = 1e-24;                      // the density below which a point is empty

enum class Kinetic : int { Gradient = 0, WangTeter = 1, WangGovindCarter = 2, Lkt = 3, ExtendedWangTeter = 4 };

// f of a point, its derivatives by n and sigma, and T df/dT
struct Density {
    double f = 0.0, n = 0.0, sigma = 0.0, heat = 0.0;
};

// 1/cosh(y) at y^2 and its derivative by y^2
MDAPY_HD void sech(double y2, double& value, double& slope) {
    const double y = std::fmin(std::sqrt(std::fmax(y2, 0.0)), 700.0);
    value = 1.0 / std::cosh(y);
    slope = -0.5 * value * (y > 1e-4 ? std::tanh(y) / y : 1.0 - y * y / 3.0);
}

MDAPY_HD Density thomas_fermi(double n) {
    const double third = std::cbrt(n);
    Density d;
    d.f = kThomasFermi * n * third * third;
    d.n = 5.0 / 3.0 * kThomasFermi * third * third;
    return d;
}

// C n^(5/3) / cosh(a s), the part of LKT besides the von Weizsaecker term
MDAPY_HD Density lkt(double n, double sigma) {
    const double third = std::cbrt(n), n23 = third * third, n83 = n * n * n23;
    const double s2 = sigma / (kReduced * n83);
    double e, slope;
    sech(kLkt * kLkt * s2, e, slope);
    slope *= kLkt * kLkt;
    Density d;
    d.f = kThomasFermi * n * n23 * e;
    d.n = kThomasFermi * n23 * (5.0 / 3.0 * e - 8.0 / 3.0 * slope * s2);
    d.sigma = kThomasFermi * slope / (kReduced * n);
    return d;
}

// Electrons at a temperature: as functions of L = ln t, t = kT / e_F(n),
// kappa = f_TF / (C n^(5/3)); mu / e_F; h = 72 times the coefficient of
// Perrot's gradient term (1 at t = 0, 3 for t to infinity), with derivatives
// by L. Between the ends of the table by cubic Hermite polynomials of the
// values and slopes at its points (rows of kappa, its slope, mu / e_F, its
// slope, h, h_L, h_LL and one not used); beyond them by the series of
// the degenerate and of the classical gas, exact there to rounding.
struct GasTable {
    const double* rows = nullptr;
    int count = 0;
    double first = 0.0, step = 0.0;
};

struct Gas {
    double kappa, kappa_l, kappa_ll, h, h_l, h_ll;
};

MDAPY_HD Gas gas_at(const GasTable& table, double l) {
    Gas g;
    const double last = table.first + table.step * (table.count - 1);
    double level, level_l;  // mu / e_F and its slope
    if (l <= table.first) {
        // Sommerfeld's expansion of all three in u = t^2
        constexpr double k[4] = {-4.1123351671205660912, 2.0293560632083841091, 6.543847299743722331,
                                 90.358246108542438944};
        constexpr double c[4] = {3.2898681336964528729, 26.516919225922885692, 515.85651636748974191,
                                 21592.436012077452553};
        const double u = std::exp(2.0 * l);
        g.kappa = g.h = 1.0;
        g.kappa_l = g.kappa_ll = g.h_l = g.h_ll = 0.0;
        double power = 1.0;
        for (int i = 0; i < 4; ++i) {
            const double twice = 2.0 * (i + 1);
            power *= u;
            g.kappa += k[i] * power;
            g.kappa_l += twice * k[i] * power;
            g.kappa_ll += twice * twice * k[i] * power;
            g.h += c[i] * power;
            g.h_l += twice * c[i] * power;
            g.h_ll += twice * twice * c[i] * power;
        }
        return g;
    }
    if (l >= last) {
        // the classical gas, z = 4 / (3 sqrt(pi)) t^(-3/2): mu / kT = ln z + a z + b z^2, the
        // pressure over n kT 1 + a z / 2 + c z^2
        constexpr double a = 0.35355339059327376222, b = -0.0049500897298752548364;
        constexpr double c = -0.0033000598199168365576, d = 0.14480035891950101935;
        const double t = std::exp(l), z = 4.0 / (3.0 * std::sqrt(kPi)) * std::exp(-1.5 * l);
        const double x = std::log(z) + a * z + b * z * z, x_l = -1.5 * (1.0 + a * z + 2.0 * b * z * z);
        level = x * t;
        level_l = t * (x + x_l);
        g.kappa = 5.0 / 3.0 * t * (x - (1.0 + 0.5 * a * z + c * z * z));
        g.kappa_l = 2.5 * (g.kappa - level);
        g.kappa_ll = 2.5 * (g.kappa_l - level_l);
        g.h = 3.0 * (1.0 - a * z + d * z * z);
        g.h_l = 3.0 * (1.5 * a * z - 3.0 * d * z * z);
        g.h_ll = 3.0 * (-2.25 * a * z + 9.0 * d * z * z);
        return g;
    }
    const double at = (l - table.first) / table.step;
    int i = static_cast<int>(at);
    if (i > table.count - 2) i = table.count - 2;
    const double u = at - i, v = 1.0 - u, step = table.step;
    const double *p = table.rows + 8 * i, *q = p + 8;
    auto value = [&](int k) {  // of the function k with the slope k + 1
        return v * v * ((1.0 + 2.0 * u) * p[k] + u * step * p[k + 1]) +
               u * u * ((3.0 - 2.0 * u) * q[k] - v * step * q[k + 1]);
    };
    auto slope = [&](int k) {
        return 6.0 * u * v * (q[k] - p[k]) / step + v * (1.0 - 3.0 * u) * p[k + 1] + u * (3.0 * u - 2.0) * q[k + 1];
    };
    g.kappa = value(0);
    level = value(2);
    level_l = slope(2);
    g.kappa_l = 2.5 * (g.kappa - level);
    g.kappa_ll = 2.5 * (g.kappa_l - level_l);
    g.h = value(4);
    g.h_l = value(5);
    g.h_ll = slope(5);
    return g;
}

// Both functionals of a temperature hold lambda h times the von Weizsaecker
// term sigma / (8 n). They leave lambda times it to the solver, which takes it
// in reciprocal space, and give lambda (h - 1) times it here: the derivative
// of a real array lacks the waves at the end of the box, which would be left
// without kinetic energy.

// Thomas and Fermi at a temperature kt with lambda times Perrot's gradient
// term; 1/9 is the coefficient of the expansion
MDAPY_HD Density thermal_gradient(const GasTable& table, double n, double sigma, double kt, double lambda) {
    const double third = std::cbrt(n), n23 = third * third;
    const double fermi = 0.5 * std::cbrt(kThreePi2) * std::cbrt(kThreePi2) * n23, tau = 0.6 * n * fermi;
    const Gas g = gas_at(table, std::log(kt / fermi));
    const double w = lambda * sigma / (8.0 * n), h = g.h - 1.0;
    Density d;
    d.f = tau * g.kappa + w * h;
    d.n = (tau * (5.0 / 3.0 * g.kappa - 2.0 / 3.0 * g.kappa_l) - w * (h + 2.0 / 3.0 * g.h_l)) / n;
    d.sigma = lambda * h / (8.0 * n);
    d.heat = tau * g.kappa_l + w * g.h_l;
    return d;
}

// LKTF, LKT at a temperature (Luo, Karasiev and Trickey, Phys. Rev. B 101,
// 075116, 2020): tau [xi F(s_tau) - zeta (2 - F(s_sigma)) + (5/3) s^2 h]
MDAPY_HD Density thermal_lkt(const GasTable& table, double n, double sigma, double kt) {
    const double third = std::cbrt(n), n23 = third * third, n83 = n * n * n23;
    const double fermi = 0.5 * std::cbrt(kThreePi2) * std::cbrt(kThreePi2) * n23, tau = 0.6 * n * fermi;
    const Gas g = gas_at(table, std::log(kt / fermi));
    const double s2 = sigma / (kReduced * n83), a2 = kLkt * kLkt;
    const double xi = g.kappa - g.kappa_l, zeta = -g.kappa_l, xi_l = g.kappa_l - g.kappa_ll, zeta_l = -g.kappa_ll;
    const double hs = g.h - g.h_l;
    double p, dp, q, dq;
    sech(a2 * s2 * hs / xi, p, dp);
    sech(a2 * s2 * g.h_l / zeta, q, dq);
    const double e = xi * p - zeta * (2.0 - q) + 5.0 / 3.0 * s2 * (g.h - 1.0);
    const double e_s = a2 * (dp * hs + dq * g.h_l) + 5.0 / 3.0 * (g.h - 1.0);  // by s^2
    const double p_l = a2 * s2 * ((g.h_l - g.h_ll) - hs * xi_l / xi) / xi;
    const double q_l = a2 * s2 * (g.h_ll - g.h_l * zeta_l / zeta) / zeta;
    const double e_l = xi_l * p + xi * dp * p_l - zeta_l * (2.0 - q) + zeta * dq * q_l + 5.0 / 3.0 * s2 * g.h_l;
    Density d;
    d.f = tau * e;
    d.n = tau / n * (5.0 / 3.0 * e - 2.0 / 3.0 * e_l - 8.0 / 3.0 * s2 * e_s);
    d.sigma = tau * e_s / (kReduced * n83);
    d.heat = tau * e_l;
    return d;
}

// What a point gives besides the von Weizsaecker term, the nonlocal one and
// the electrostatic energies
struct Local {
    Kinetic kinetic = Kinetic::WangTeter;
    Functional functional = Functional::LdaPw;
    double kt = 0.0, lambda = 1.0;
    GasTable table;

    MDAPY_HD bool gradient() const { return kinetic == Kinetic::Lkt || kt > 0.0 || xc::gradient(functional); }

    MDAPY_HD Density kinetic_part(double n, double sigma) const {
        if (kt > 0.0)
            return kinetic == Kinetic::Lkt ? thermal_lkt(table, n, sigma, kt)
                                           : thermal_gradient(table, n, sigma, kt, lambda);
        return kinetic == Kinetic::Lkt ? lkt(n, sigma) : thomas_fermi(n);
    }

    MDAPY_HD Density exchange_correlation(double n, double sigma) const {
        Density d;
        if (!(n > 1e-10)) return d;  // the threshold of the Kohn-Sham DFT
        if (xc::thermal_functional(functional)) {
            using D = Dual<3>;
            if (xc::gradient(functional)) {
                const D e = xc::thermal::kdt16(D::input(n, 0), D::input(sigma, 1), D::input(kt, 2));
                d.f = e.v, d.n = e.d[0], d.sigma = e.d[1], d.heat = kt * e.d[2];
            } else {
                const D e = xc::thermal::lda(D::input(0.5 * n, 0), D::input(0.5 * n, 1), D::input(kt, 2));
                d.f = e.v, d.n = 0.5 * (e.d[0] + e.d[1]), d.heat = kt * e.d[2];
            }
            return d;
        }
        const double spin[2] = {0.5 * n, 0.5 * n}, products[3] = {0.25 * sigma, 0.25 * sigma, 0.25 * sigma};
        const xc::PointEnergy e = xc::point_energy(functional, spin, products, 1e-10);
        d.f = e.f;
        d.n = 0.5 * (e.d[0] + e.d[1]);
        d.sigma = 0.25 * (e.d[2] + e.d[3] + e.d[4]);
        return d;
    }
};

// G(eta) = 1/F(eta) - 3 eta^2 - 1 of the Lindhard function F, F(0) = 1, and
// eta dG/deta: by its series below 0.5 and above 2, in closed form between
MDAPY_HD double lindhard(double eta, double* slope = nullptr) {
    if (eta < 0.5) {  // 1 - F = sum_k eta^(2k) / ((2k - 1)(2k + 1))
        const double e2 = eta * eta;
        double rest = 0.0, derivative = 0.0;
        for (int k = 27; k >= 1; --k) {
            const double c = 1.0 / ((2.0 * k - 1.0) * (2.0 * k + 1.0));
            rest = (rest + c) * e2;
            derivative = (derivative + 2.0 * k * c) * e2;
        }
        if (slope != nullptr) *slope = derivative / ((1.0 - rest) * (1.0 - rest)) - 6.0 * e2;
        return rest / (1.0 - rest) - 3.0 * e2;
    }
    if (eta <= 2.0) {
        const double off = std::fabs(1.0 - eta), log = off > 0.0 ? std::log((1.0 + eta) / off) : 0.0;
        const double f = 0.5 + (1.0 - eta * eta) / (4.0 * eta) * log;
        // infinite at 1, where a wave of the grid does not come
        if (slope != nullptr) {
            const double df = 0.5 - (1.0 + eta * eta) / (4.0 * eta) * (off > 0.0 ? log : 74.0);
            *slope = -df / (f * f) - 6.0 * eta * eta;
        }
        return 1.0 / f - 3.0 * eta * eta - 1.0;
    }
    // F = y/3 (1 + 3 y D), y = 1/eta^2, D = sum_m y^m / (4 (m + 2)^2 - 1)
    const double y = 1.0 / (eta * eta);
    double d = 0.0, yd = 0.0;
    for (int m = 26; m >= 0; --m) {
        const double c = 1.0 / (4.0 * (m + 2.0) * (m + 2.0) - 1.0);
        d = d * y + c;
        yd = yd * y + m * c;
    }
    const double q = 1.0 + 3.0 * y * d;
    if (slope != nullptr) *slope = 18.0 * yd / q - 54.0 * d * y * (d + yd) / (q * q);
    return -9.0 * d / q - 1.0;
}

// The kernel w(eta) of Wang, Govind and Carter (Phys. Rev. B 60, 16350, 1999) over C, with
// alpha, beta = (5 +- sqrt 5) / 6 and gamma = 2.7, the bounded solution of
//   eta^2 w'' + (gamma - 9) eta w' + 20 w = 20 G(eta).
// Between the ends of the table, in ln eta, by cubic Hermite polynomials (rows
// of w, its slope and its second derivative by ln eta); below it as eta^2,
// above it by the series in 1 / eta^2 whose coefficients follow the rows.
constexpr double kAlpha = 1.2060113295832983, kBeta = 0.46065533708336838, kGamma = 2.7;
constexpr int kCarterSeries = 24;

struct CarterTable {
    const double* rows = nullptr;
    int count = 0;
    double first = 0.0, step = 0.0;

    // w and eta w'
    MDAPY_HD double operator()(double eta, double& slope) const {
        slope = 0.0;
        if (!(eta > 0.0)) return 0.0;
        const double at = (std::log(eta) - first) / step;
        if (at >= count - 1) {
            const double y = 1.0 / (eta * eta), *c = rows + 3 * count;
            double w = 0.0;
            for (int k = kCarterSeries - 1; k >= 0; --k) {
                w = w * y + c[k];
                slope = slope * y - 2.0 * k * c[k];
            }
            return w;
        }
        if (at <= 0.0) {
            const double x = eta * std::exp(-first);
            slope = rows[1] * x * x;
            return rows[0] * x * x;
        }
        const int i = static_cast<int>(at);
        const double u = at - i, v = 1.0 - u, *p = rows + 3 * i, *q = p + 3;
        auto value = [&](int k) {
            return v * v * ((1.0 + 2.0 * u) * p[k] + u * step * p[k + 1]) +
                   u * u * ((3.0 - 2.0 * u) * q[k] - v * step * q[k + 1]);
        };
        slope = value(1);
        return value(0);
    }
};

// The kernels of the expansion about n* to the second order in n / n* - 1, all
// over C, from w, d = eta w' and G: of 1 and 1, of 1 and theta, of 1 and
// theta^2 / 2, and of theta and theta
struct CarterKernels {
    double k0, k1, k11, k12;

    MDAPY_HD CarterKernels(double w, double d, double g) {
        const double second = 20.0 * (g - w) + (9.0 - kGamma) * d;  // eta^2 w''
        k0 = w;
        k1 = -d / 6.0;
        k11 = (second + (7.0 - kGamma) * d) / 36.0;
        k12 = (second + (1.0 + kGamma) * d) / 36.0;
    }
    // eta times their derivatives, with that of G
    MDAPY_HD static CarterKernels slopes(double w, double d, double g, double g_slope) {
        const double second = 20.0 * (g - w) + (9.0 - kGamma) * d;
        return {d, second + d, g_slope};
    }
};

constexpr int kOrder = 10;  // of the B-splines

// The weights of the cardinal B-spline of kOrder at an atom u (in points of the
// grid) for the points first + 0 ... first + kOrder - 1, and their derivatives
// by u. Even and centered: its transform is real.
MDAPY_HD int spline(double u, double weight[kOrder], double slope[kOrder]) {
    const double low = std::floor(u), w = u - low;
    // M_2 at w, w + 1, then the recursion of the order, M_n(x) = (x M_{n-1}(x) + (n - x) M_{n-1}(x - 1)) / (n - 1);
    // m[k] = M_n(w + k)
    double m[kOrder];
    for (int k = 0; k < kOrder; ++k) m[k] = 0.0;
    m[0] = w;
    m[1] = 1.0 - w;
    for (int n = 3; n <= kOrder; ++n) {
        if (n == kOrder) {  // M_n'(x) = M_{n-1}(x) - M_{n-1}(x - 1)
            slope[kOrder - 1] = m[0];
            for (int k = 1; k < kOrder; ++k) slope[kOrder - 1 - k] = m[k] - m[k - 1];
        }
        for (int k = n - 1; k >= 1; --k) m[k] = ((w + k) * m[k] + (n - w - k) * m[k - 1]) / (n - 1.0);
        m[0] = w * m[0] / (n - 1.0);
    }
    // the point p takes M(u - p + kOrder / 2): p = low + kOrder / 2 - k
    for (int k = 0; k < kOrder; ++k) weight[kOrder - 1 - k] = m[k];
    return static_cast<int>(low) + kOrder / 2 - (kOrder - 1);
}

// V_loc(q) without the volume: the table of radial.local_table every dq,
// interpolated by polynomials of four points as in the Kohn-Sham DFT, less
// 4 pi Z exp(-q^2/4) / q^2; at q = 0 the limit without the divergence. slope:
// q dV/dq
struct LocalTable {
    const double* values = nullptr;
    int count = 0;
    double dq = 0.01, charge = 0.0, zero = 0.0;

    MDAPY_HD double operator()(double q, double* slope = nullptr) const {
        if (q < 1e-8) {
            if (slope != nullptr) *slope = 0.0;
            return zero;
        }
        const double x = q / dq;
        int i = static_cast<int>(x);
        if (i > count - 4) i = count - 4;
        const double p = x - i, u = 1.0 - p, v = 2.0 - p, w = 3.0 - p;
        const double* t = values + i;
        const double long_range = 4.0 * kPi * charge * std::exp(-0.25 * q * q) / (q * q);
        if (slope != nullptr) {
            const double d = t[0] * (-(v * w + u * w + u * v)) / 6.0 + t[1] * (v * w - p * w - p * v) / 2.0 -
                             t[2] * (u * w - p * w - p * u) / 2.0 + t[3] * (u * v - p * v - p * u) / 6.0;
            *slope = d * x + long_range * (0.5 * q * q + 2.0);
        }
        return t[0] * u * v * w / 6.0 + t[1] * p * v * w / 2.0 - t[2] * p * u * w / 2.0 + t[3] * p * u * v / 6.0 -
               long_range;
    }
};

}  // namespace mdapy::dft::orbital_free
