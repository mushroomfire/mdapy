// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The r2SCAN meta-GGA of Furness, Kaplan, Ning, Perdew and Sun (J. Phys. Chem.
// Lett. 11, 8208, 2020; erratum 11, 9248), exchange and correlation, as
// libxc's MGGA_X_R2SCAN and MGGA_C_R2SCAN (its maple sources, with their
// constants and the same algebraic forms), in hartree atomic units: the
// energy per volume of the spin densities, the products of their gradients
// and their kinetic energy densities tau_s = (1/2) sum_b f_b |grad psi_b|^2,
// written once for a scalar type, so that Dual numbers give its first
// derivatives.

#pragma once

#include <cmath>

#include "dft/xc/dual.h"
#include "dft/xc/xc.h"

namespace mdapy::dft::xc::r2scan {

MDAPY_HD double expm1_of(double x) { return std::expm1(x); }
template <int N>
MDAPY_HD Dual<N> expm1_of(const Dual<N>& x) {
    return chain(x, std::expm1(x.v), std::exp(x.v));
}
MDAPY_HD double log1p_of(double x) { return std::log1p(x); }
template <int N>
MDAPY_HD Dual<N> log1p_of(const Dual<N>& x) {
    return chain(x, std::log1p(x.v), 1.0 / (1.0 + x.v));
}

// libxc's constants
constexpr double kX2S = 0.12827824385304220645;       // 1 / (2 (6 pi^2)^(1/3))
constexpr double kXT2S = 0.16162045967399548133;      // 1 / (2 (3 pi^2)^(1/3))
constexpr double kKFactor = 4.5577998723455971926;    // 3/10 (6 pi^2)^(2/3)
constexpr double kRsFactor = 0.62035049089940001667;  // (3 / (4 pi))^(1/3)
constexpr double kMuGe = 10.0 / 81.0;
constexpr double kEta = 0.001, kDp2 = 0.361;
constexpr double kGamma = 0.031090690869654895034;  // (1 - ln 2) / pi^2

// the coefficients of the polynomial of f(alpha) of rSCAN, of exchange or of
// correlation, from alpha^0 up
MDAPY_HD double coefficient(bool exchange, int i) {
    const double x[8] = {1.0, -0.667, -0.4445555, -0.663086601049,
                         1.451297044490, -0.887998041597, 0.234528941479, -0.023185843322};
    const double c[8] = {1.0, -0.64, -0.4352, -1.535685604549,
                         3.061560252175, -1.915710236206, 0.516884468372, -0.051848879792};
    return exchange ? x[i] : c[i];
}

// f(alpha): exp(-c1 a / (1 - a)) below 0, the polynomial up to 2.5, -d exp(c2
// / (1 - a)) above
template <class T>
MDAPY_HD T switching(const T& a, bool exchange, double c1, double c2, double d) {
    using std::exp;
    const double v = value_of(a);
    if (v <= 0.0) return exp(-c1 * a / (1.0 - a));
    if (v <= 2.5) {
        T sum = T(coefficient(exchange, 7));
        for (int i = 6; i >= 0; --i) sum = sum * a + coefficient(exchange, i);
        return sum;
    }
    return -d * exp(c2 / (1.0 - a));
}

// The exchange of one spin density n_s per volume, of s = |grad n_s|^2 and
// tau_s, by spin scaling: n_s e_x^LDA(n_s) F_x(p, alpha) of the reduced
// gradient x = |grad n_s| / n_s^(4/3) and t = tau_s / n_s^(5/3)
template <class T>
MDAPY_HD T exchange_spin(const T& n, const T& s, const T& tau) {
    using std::cbrt;
    using std::exp;
    using std::sqrt;
    const double h0x = 1.174, k1 = 0.065, a1 = 4.9479;
    const T n13 = cbrt(n), n43 = n * n13, n83 = n43 * n43;
    const T x2 = s / n83;                // x^2
    const T t = tau / (n * cbrt(n * n));  // tau / n^(5/3)
    const T p = kX2S * kX2S * x2;
    const T alpha = (t - x2 / 8.0) / (kKFactor + kEta * x2 / 8.0);
    // C2 as libxc writes it: -sum_{i=1..8} i c_{i-1} (1 - h0x)
    double c2sum = 0.0;
    for (int i = 1; i <= 8; ++i) c2sum += i * coefficient(true, i - 1);
    const double c2 = -c2sum * (1.0 - h0x);
    const double cn = 20.0 / 27.0 + kEta * 5.0 / 3.0;
    const double dp4 = kDp2 * kDp2 * kDp2 * kDp2;
    const T xx = (cn * c2 * exp(-p * p / dp4) + kMuGe) * p;
    const T h1x = 1.0 + k1 * xx / (k1 + xx);
    const T f = switching(alpha, true, 0.667, 0.8, 1.24);
    // g_x = 1 - exp(-a1 / p^(1/4)), 1 where p vanishes
    T gx = T(1.0);
    if (value_of(p) > 1e-30) gx = -expm1_of(-a1 / sqrt(sqrt(p)));
    const T fx = (h1x + f * (h0x - h1x)) * gx;
    return slater_spin(n) * fx;
}

// PW92 (libxc's digits) of each kind and its derivative by rs
template <class T>
MDAPY_HD void pw_g_and_slope(const T& rs, const PwParameters& q, T& g, T& slope) {
    using std::log;
    using std::sqrt;
    const T root = sqrt(rs);
    const T big = q.beta1 * root + q.beta2 * rs + q.beta3 * rs * root + q.beta4 * rs * rs;
    const T big_slope = 0.5 * q.beta1 / root + q.beta2 + 1.5 * q.beta3 * root + 2.0 * q.beta4 * rs;
    const T lg = log1p_of(1.0 / (2.0 * q.a * big));
    g = -2.0 * q.a * (1.0 + q.alpha1 * rs) * lg;
    slope = -2.0 * q.a * q.alpha1 * lg + 2.0 * q.a * (1.0 + q.alpha1 * rs) * big_slope / (big * (2.0 * q.a * big + 1.0));
}

// epsilon_c of PW92 and its derivative by rs at polarization z
template <class T>
MDAPY_HD void pw_and_slope(const T& rs, const T& z, T& e, T& de) {
    using std::pow;
    const PwParameters para{0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294};
    const PwParameters ferro{0.01554535, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517};
    const PwParameters stiff{0.0168869, 0.11125, 10.357, 3.6231, 0.88026, 0.49671};
    const double fz20 = 1.709920934161365617563962776245;
    T g1, g2, g3, d1, d2, d3;
    pw_g_and_slope(rs, para, g1, d1);
    pw_g_and_slope(rs, ferro, g2, d2);
    pw_g_and_slope(rs, stiff, g3, d3);
    const double two43 = 2.5198420997897463295344212145565;
    const T fz = (pow(1.0 + z, 4.0 / 3.0) + pow(1.0 - z, 4.0 / 3.0) - 2.0) / (two43 - 2.0);
    const T z4 = z * z * z * z;
    e = g1 + z4 * fz * (g2 - g1 + g3 / fz20) - fz * g3 / fz20;
    de = d1 + z4 * fz * (d2 - d1 + d3 / fz20) - fz * d3 / fz20;
}

// The correlation per volume of the spin densities, the square of the
// gradient of the total density and the total tau
template <class T>
MDAPY_HD T correlation(const T& up, const T& down, const T& grad2, const T& tau) {
    using std::cbrt;
    using std::exp;
    using std::pow;
    using std::sqrt;
    const T n = up + down;
    T z = (up - down) / n;
    const double edge = 1.0 - 1e-12;
    if (value_of(z) > edge) z = T(edge);
    if (value_of(z) < -edge) z = T(-edge);
    const T n13 = cbrt(n);
    const T rs = kRsFactor / n13;
    const T n43 = n * n13;
    const T xt2 = grad2 / (n43 * n43);  // xt^2 = |grad n|^2 / n^(8/3)
    const T s2 = kXT2S * kXT2S * xt2;
    const T phi = 0.5 * (pow(1.0 + z, 2.0 / 3.0) + pow(1.0 - z, 2.0 / 3.0));
    const T phi3 = phi * phi * phi;
    const T ds = 0.5 * (pow(1.0 + z, 5.0 / 3.0) + pow(1.0 - z, 5.0 / 3.0));  // d(z)
    // alpha of the total density, regularized
    const T t_total = tau / (n * cbrt(n * n));
    const double two53 = 3.1748021039363989495;  // 2^(5/3)
    const T t_unit = (pow(1.0 + z, 5.0 / 3.0) + pow(1.0 - z, 5.0 / 3.0)) / two53;
    const T alpha = (t_total - xt2 / 8.0) / (kKFactor * t_unit + kEta * xt2 / 8.0);
    // t of PBE: xt / (4 2^(1/3) phi sqrt(rs))
    const double two13 = 1.2599210498948731648;
    const T t2 = xt2 / (16.0 * two13 * two13 * phi * phi * rs);
    // epsilon_c^1
    T e1, de1;
    pw_and_slope(rs, z, e1, de1);
    const T w1 = expm1_of(-e1 / (kGamma * phi3));
    const T beta = 0.066724550603149220 * (1.0 + 0.1 * rs) / (1.0 + 0.1778 * rs);
    const T y = beta * t2 / (kGamma * w1);
    // epsilon_c^0 of LSDA0 and its slope
    const double b1c = 0.0285764, b2c = 0.0889, b3c = 0.125541;
    const T root = sqrt(rs);
    const T den = 1.0 + b2c * root + b3c * rs;
    const T eclda0 = -b1c / den;
    const T declda0 = b1c * (0.5 * b2c / root + b3c) / (den * den);
    const double two13m1 = two13 - 1.0;
    const double two43 = 2.5198420997897463295344212145565;
    const T fzeta = (pow(1.0 + z, 4.0 / 3.0) + pow(1.0 - z, 4.0 / 3.0) - 2.0) / (two43 - 2.0);
    const T z2 = z * z, z4 = z2 * z2, z8 = z4 * z4;
    const T gc = (1.0 - 2.363 * two13m1 * fzeta) * (1.0 - z8 * z4);
    const T e0lsda = eclda0 * gc, de0lsda = declda0 * gc;
    // Delta y
    double dfc2 = 0.0;
    for (int i = 1; i <= 7; ++i) dfc2 += i * coefficient(false, i);
    const double dp4 = kDp2 * kDp2 * kDp2 * kDp2;
    const T dy = dfc2 / (27.0 * kGamma * ds * phi3 * w1) *
                 (20.0 * rs * (de0lsda - de1) - 45.0 * kEta * (e0lsda - e1)) * s2 * exp(-s2 * s2 / dp4);
    const T one_minus_g = -expm1_of(-0.25 * log1p_of(4.0 * (y - dy)));
    const T h1 = kGamma * phi3 * log1p_of(w1 * one_minus_g);
    const T ec1 = e1 + h1;
    // epsilon_c^0
    const double chi = 0.12802585262625815;
    const T one_minus_ginf = -expm1_of(-0.25 * log1p_of(4.0 * chi * s2));
    const T h0 = b1c * log1p_of(expm1_of(-eclda0 / b1c) * one_minus_ginf);
    const T ec0 = (eclda0 + h0) * gc;
    const T f = switching(alpha, false, 0.64, 1.5, 0.7);
    return n * (ec1 + f * (ec0 - ec1));
}

// Exchange and correlation per volume of n_up, n_down, the products of the
// gradients s_uu, s_ud, s_dd and tau_up, tau_down
template <class T>
MDAPY_HD T energy(const T& up, const T& down, const T& suu, const T& sud, const T& sdd, const T& tu, const T& td) {
    return exchange_spin(up, suu, tu) + exchange_spin(down, sdd, td) +
           correlation(up, down, suu + 2.0 * sud + sdd, tu + td);
}

}  // namespace mdapy::dft::xc::r2scan
