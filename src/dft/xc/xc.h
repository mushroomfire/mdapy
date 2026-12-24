// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Exchange-correlation functionals of collinear spin, in hartree atomic units:
// the energy per volume f(n_up, n_down, s_uu, s_ud, s_dd), s the products of
// the gradients of the spin densities, s_ud = grad n_up . grad n_down, and its
// first derivatives, the potentials of libxc's vrho and vsigma, from automatic
// differentiation:
//   LDA: Slater exchange and the correlation of Perdew and Wang (1992), with
//        the constants of their paper (PW) or libxc's more digits (PW_MOD);
//   PBE: the exchange and correlation of Perdew, Burke and Ernzerhof (1996),
//        on the correlation of PW_MOD, as libxc's GGA_X_PBE and GGA_C_PBE, or
//        on that of PW (PbePw), as Quantum ESPRESSO's PBE; they differ by about
//        1e-6 of the correlation energy;
//   r2SCAN: the meta-GGA of Furness et al. (2020), of the kinetic energy
//        densities too (dft/xc/r2scan.h, evaluate_meta);
//   HSE06: the semilocal part of the hybrid of Heyd, Scuseria and Ernzerhof,
//        PBE (on PW) less a quarter of its short-range exchange of screening
//        0.106 1/bohr (dft/xc/hse.h), as Quantum ESPRESSO's "hse"; the
//        quarter of exact short-range exchange comes from the bands.
// Noncollinear spins take the gradient correction of exchange of the
// multi-collinear approach where |m| is small against n and the collinear one
// along m where it is not (noncollinear_exchange, evaluate_noncollinear_gga).

#pragma once

#include <cmath>
#include <cstddef>
#include <vector>

#include "dft/xc/dual.h"
#include "dft/xc/hse.h"

namespace mdapy::dft {

enum class Functional : int {
    LdaPw = 0, LdaPwMod = 1, Pbe = 2, PbePw = 3, PbeSol = 4, PbeSolPw = 5, R2scan = 6, Hse = 7,
    LdaGdsmfb = 8, Kdt16 = 9  // free energies, of electrons at a temperature (dft/xc/thermal.h)
};

namespace xc {

constexpr double kPi = 3.14159265358979323846264338327950288;

// Whether a functional has gradient terms (PBE, PBEsol, r2SCAN, HSE06 and KDT16)
MDAPY_HD constexpr bool gradient(Functional f) {
    return f == Functional::Pbe || f == Functional::PbePw || f == Functional::PbeSol || f == Functional::PbeSolPw ||
           f == Functional::R2scan || f == Functional::Hse || f == Functional::Kdt16;
}

// Of a hybrid (HSE06), the share of exact exchange and its screening in 1/bohr
MDAPY_HD constexpr bool hybrid(Functional f) { return f == Functional::Hse; }
constexpr double kHseFraction = 0.25, kHseScreening = 0.106;

// Whether it takes the kinetic energy densities too (r2SCAN)
MDAPY_HD constexpr bool meta(Functional f) { return f == Functional::R2scan; }

// Whether it is a free energy that depends on the temperature of the
// electrons (evaluate_thermal of dft/xc/thermal.h)
MDAPY_HD constexpr bool thermal_functional(Functional f) {
    return f == Functional::LdaGdsmfb || f == Functional::Kdt16;
}

// Whether it takes the constants of PW92 correlation with libxc's digits
// (lda_c_pw_mod) rather than those of the paper, as Quantum ESPRESSO does
MDAPY_HD constexpr bool modified(Functional f) {
    return f == Functional::LdaPwMod || f == Functional::Pbe || f == Functional::PbeSol;
}

// mu of the exchange and beta of the correlation of PBE, or of PBEsol
// (Perdew et al., Phys. Rev. Lett. 100, 136406, 2008)
MDAPY_HD constexpr bool sol(Functional f) { return f == Functional::PbeSol || f == Functional::PbeSolPw; }
MDAPY_HD constexpr double exchange_mu(Functional f) { return sol(f) ? 10.0 / 81.0 : 0.2195149727645171; }
MDAPY_HD constexpr double correlation_beta(Functional f) { return sol(f) ? 0.046 : 0.06672455060314922; }

struct PwParameters {
    double a, alpha1, beta1, beta2, beta3, beta4;
};

// G(rs) of Perdew and Wang, eq. 10 of their paper, with p = 1
template <class T>
MDAPY_HD T pw_g(const T& rs, const PwParameters& p) {
    using std::log;
    using std::sqrt;
    const T root = sqrt(rs);
    const T denominator =
        2.0 * p.a * (p.beta1 * root + p.beta2 * rs + p.beta3 * rs * root + p.beta4 * rs * rs);
    return -2.0 * p.a * (1.0 + p.alpha1 * rs) * log(1.0 + 1.0 / denominator);
}

// The constants of the paramagnetic and the ferromagnetic gas and of minus the
// spin stiffness, and f''(0)
struct PwGas {
    PwParameters para, ferro, stiff;
    double fz20;
};

MDAPY_HD PwGas pw_gas(bool modified) {
    if (modified)
        return {{0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294},
                {0.01554535, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517},
                {0.0168869, 0.11125, 10.357, 3.6231, 0.88026, 0.49671},
                1.709920934161365617563962776245};
    return {{0.031091, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294},
            {0.015545, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517},
            {0.016887, 0.11125, 10.357, 3.6231, 0.88026, 0.49671},
            1.709921};
}

constexpr double kTwo43 = 2.5198420997897463295344212145565;  // 2^(4/3)

// The correlation per particle of the uniform gas at rs and polarization zeta,
// |zeta| <= 1; within 1e-12 of 1 its value and slope there continued linearly,
// as its second derivative diverges at 1. Where the spin densities have
// opposite signs: opposite_correlation
template <class T>
MDAPY_HD T pw_correlation(const T& rs, const T& zeta, bool modified) {
    using std::pow;
    const PwGas gas = pw_gas(modified);
    const double fz20 = gas.fz20, two43 = kTwo43;
    const T e0 = pw_g(rs, gas.para), e1 = pw_g(rs, gas.ferro), alpha = -pw_g(rs, gas.stiff);
    const double edge = 1.0 - 1e-12;
    // e0 + alpha a + (e1 - e0) b, a = f(zeta) (1 - zeta^4) / f''(0), b = f(zeta) zeta^4
    if (value_of(zeta) > edge || value_of(zeta) < -edge) {
        const double z3 = edge * edge * edge, z4 = z3 * edge;
        const double f = (std::pow(1.0 + edge, 4.0 / 3.0) + std::pow(1.0 - edge, 4.0 / 3.0) - 2.0) / (two43 - 2.0);
        const double df = 4.0 / 3.0 * (std::cbrt(1.0 + edge) - std::cbrt(1.0 - edge)) / (two43 - 2.0);
        const T beyond = (value_of(zeta) > 0.0 ? zeta : -zeta) - edge;
        return e0 + alpha * ((f * (1.0 - z4) + (df * (1.0 - z4) - 4.0 * z3 * f) * beyond) / fz20) +
               (e1 - e0) * (f * z4 + (df * z4 + 4.0 * z3 * f) * beyond);
    }
    const T fz = (pow(1.0 + zeta, 4.0 / 3.0) + pow(1.0 - zeta, 4.0 / 3.0) - 2.0) / (two43 - 2.0);
    const T z4 = zeta * zeta * zeta * zeta;
    return e0 + alpha * fz / fz20 * (1.0 - z4) + (e1 - e0) * fz * z4;
}

// Slater exchange per volume of one spin density n, as of the density 2n of a
// paramagnetic gas, halved: -(3/4)(3/pi)^(1/3) 2^(1/3) n^(4/3)
template <class T>
MDAPY_HD T slater_spin(const T& n) {
    using std::cbrt;
    return -0.75 * std::cbrt(3.0 / kPi) * std::cbrt(2.0) * n * cbrt(n);
}

// The gradient correction of PBE exchange (of that mu) per volume of one spin
// density n with |grad n|^2 = s, that of the paramagnetic gas of density 2n and
// gradient squared 4s, halved: slater_spin(n) (F_x - 1), F_x - 1 = mu s^2 / (1
// + mu s^2 / kappa) of the reduced gradient
template <class T>
MDAPY_HD T exchange_gradient(const T& n, const T& s, double mu) {
    using std::cbrt;
    const double kappa = 0.804;
    const T n2 = 2.0 * n;
    const T kf = std::cbrt(3.0 * kPi * kPi) * cbrt(n2);
    const T x = mu * s / (kf * kf * n2 * n2);
    return slater_spin(n) * (x / (1.0 + x / kappa));
}

// The PBE gradient correction of correlation per particle, H(rs, zeta, t),
// of that beta
template <class T>
MDAPY_HD T pbe_h(const T& n, const T& zeta, const T& grad2, const T& ec, double beta) {
    using std::cbrt;
    using std::exp;
    using std::log;
    using std::pow;
    using std::sqrt;
    const double gamma = (1.0 - 0.69314718055994530941723212145818) / (kPi * kPi);
    const T phi = 0.5 * (pow(1.0 + zeta, 2.0 / 3.0) + pow(1.0 - zeta, 2.0 / 3.0));
    const T kf = std::cbrt(3.0 * kPi * kPi) * cbrt(n);
    const T ks2 = 4.0 * kf / kPi;
    const T t2 = grad2 / (4.0 * phi * phi * ks2 * n * n);
    const T phi3 = phi * phi * phi;
    const T a = (beta / gamma) / (exp(-ec / (gamma * phi3)) - 1.0);
    const T at2 = a * t2;
    return gamma * phi3 *
           log(1.0 + (beta / gamma) * t2 * (1.0 + at2) / (1.0 + at2 + at2 * at2));
}

// The functional of densities of either sign, which a density cut at its
// Fourier cutoff has where there is little of it: odd, E(-n_up, -n_down) =
// -E(n_up, n_down), so that ringing about zero cancels in the energy, and with
// potentials that are the derivatives of this energy everywhere. The exchange
// is a sum over the spins of sign(n_s) e_x(|n_s|, |grad n_s|^2), the correlation
// sign(n) e_c(|n|, zeta, |grad n|^2) of n = n_up + n_down where the spin
// densities have one sign, and opposite_correlation where they have not, since
// zeta has no bound there. There is one cut, on the spin densities
// (point_energy), and none on the gradient.

// The gradient part of the exchange of one spin of density rho, not zero, and
// |grad rho|^2 gamma: exchange_gradient, of a hybrid less a quarter of the
// short-range exchange of 2 rho and 4 gamma by spin scaling, which does not
// vanish with the gradient
template <class T>
MDAPY_HD T spin_exchange(const T& rho, const T& gamma, double mu, bool hybrid) {
    const bool negative = value_of(rho) < 0.0;
    const T n = negative ? -rho : rho;
    T x = exchange_gradient(n, gamma, mu);
    if (hybrid) x = x - 0.5 * kHseFraction * hse::short_range_exchange(2.0 * n, 4.0 * gamma, kHseScreening);
    return negative ? -x : x;
}

// The derivative of pw_g by rs
template <class T>
MDAPY_HD T pw_slope(const T& rs, const PwParameters& p) {
    using std::log;
    using std::sqrt;
    const T root = sqrt(rs);
    const T d = 2.0 * p.a * (p.beta1 * root + p.beta2 * rs + p.beta3 * rs * root + p.beta4 * rs * rs);
    const T dd = 2.0 * p.a * (0.5 * p.beta1 / root + p.beta2 + 1.5 * p.beta3 * root + 2.0 * p.beta4 * rs);
    return -2.0 * p.a * p.alpha1 * log(1.0 + 1.0 / d) + 2.0 * p.a * (1.0 + p.alpha1 * rs) * dd / (d * (d + 1.0));
}

// The correlation of the uniform gas per volume where the two spin densities
// have opposite signs, a the positive and -b the negative one: F(a, b) = G(a) -
// G(b) - w(a + b) a b (a - b) / (a + b)^2, G(a) = a e_1(a) of full polarization
// and w the potential of an empty minority spin. At b = 0 the energy and both
// potentials of the fully polarized gas; F(b, a) = -F(a, b), so that the energy
// is odd in the densities, zero and smooth where the whole density is zero;
// of the order of n_s^(4/3) as exchange, its potentials of n_s^(1/3).
template <class T>
MDAPY_HD T opposite_correlation(const T& a, const T& b, bool modified) {
    using std::cbrt;
    const PwGas gas = pw_gas(modified);
    const double df = 4.0 / 3.0 * 0.5 * kTwo43 / (kTwo43 - 2.0);  // f'(1)
    const double unit = std::cbrt(3.0 / (4.0 * kPi));
    const T n = a + b, rs = unit / cbrt(n);
    const T e0 = pw_g(rs, gas.para), e1 = pw_g(rs, gas.ferro), alpha = -pw_g(rs, gas.stiff);
    const T by_zeta = (e1 - e0) * (df + 4.0) - 4.0 / gas.fz20 * alpha;  // d e_c / d zeta at zeta = 1
    const T w = e1 - rs * pw_slope(rs, gas.ferro) / 3.0 - 2.0 * by_zeta;
    return a * pw_g(unit / cbrt(a), gas.ferro) - b * pw_g(unit / cbrt(b), gas.ferro) - w * a * b * (a - b) / (n * n);
}

// The correlation of the densities up and down, their sum not zero, and |grad
// (up + down)|^2 grad2: that of the uniform gas with local, n H of PBE with
// gradient, H at zeta within 1 - 1e-6 (its slope diverges at 1), constant
// beyond
template <class T>
MDAPY_HD T correlation(Functional functional, const T& up, const T& down, const T& grad2, bool local, bool gradient) {
    using std::cbrt;
    const bool negative = value_of(up) + value_of(down) < 0.0;
    const T n = negative ? -(up + down) : up + down;
    const T zeta = (negative ? down - up : up - down) / n;
    const T rs = std::cbrt(3.0 / (4.0 * kPi)) / cbrt(n);
    const double edge = 1.0 - 1e-6;
    const bool within = value_of(zeta) <= edge && value_of(zeta) >= -edge;
    T ec = T(0.0), out = T(0.0);
    if (value_of(up) * value_of(down) < 0.0) {
        T e = T(0.0);
        if (local)
            e = value_of(up) > 0.0 ? opposite_correlation(up, -down, modified(functional))
                                   : opposite_correlation(down, -up, modified(functional));
        if (gradient && value_of(n) > 0.0) {
            const T z = T(value_of(zeta) > 0.0 ? edge : -edge);
            const T h = n * pbe_h(n, z, grad2, pw_correlation(rs, z, modified(functional)), correlation_beta(functional));
            e = negative ? e - h : e + h;
        }
        return e;
    }
    if (local || within) ec = pw_correlation(rs, zeta, modified(functional));
    if (local) out = ec;
    if (gradient) {
        const T z = within ? zeta : T(value_of(zeta) > 0.0 ? edge : -edge);
        if (!within) ec = pw_correlation(rs, z, modified(functional));
        out = out + pbe_h(n, z, grad2, ec, correlation_beta(functional));
    }
    return negative ? -(n * out) : n * out;
}

// The energy per volume of a functional (LDA, GGA or the semilocal part of a
// hybrid) at one point of the spin densities rho (2) and the products sigma
// (uu, ud, dd) of their gradients, and its derivatives by the five. Exchange
// of a spin where |n_s| is above half of threshold, correlation where that of
// either spin is: of two equal spins both or neither, so that E(n / 2, n / 2)
// is the energy without spin.
struct PointEnergy {
    double f = 0.0, d[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
};

MDAPY_HD PointEnergy point_energy(Functional functional, const double rho[2], const double sigma[3],
                                  double threshold) {
    PointEnergy out;
    const bool gga = gradient(functional), mix = hybrid(functional);
    const double mu = exchange_mu(functional);
    double x = 0.0, x_n = 0.0, x_g = 0.0;
    for (int s = 0; s < 2; ++s) {
        const double n = rho[s], g = sigma[2 * s];
        if (s == 0 || n != rho[0] || g != sigma[0]) {  // else as the other spin
            x = x_n = x_g = 0.0;
            if (std::fabs(n) > 0.5 * threshold) {
                using D = Dual<2>;
                const D r = D::input(n, 0);
                D e = n < 0.0 ? -slater_spin(-r) : slater_spin(r);
                if (gga) e = e + spin_exchange(r, D::input(g, 1), mu, mix);
                x = e.v;
                x_n = e.d[0];
                x_g = e.d[1];
            }
        }
        out.f += x;
        out.d[s] += x_n;
        out.d[2 + 2 * s] += x_g;
    }
    if (std::fabs(rho[0]) > 0.5 * threshold || std::fabs(rho[1]) > 0.5 * threshold) {
        using D = Dual<3>;
        const D e = correlation(functional, D::input(rho[0], 0), D::input(rho[1], 1),
                                D::input(sigma[0] + 2.0 * sigma[1] + sigma[2], 2), true, gga);
        out.f += e.v;
        out.d[0] += e.d[0];
        out.d[1] += e.d[1];
        out.d[2] += e.d[2];
        out.d[3] += 2.0 * e.d[2];
        out.d[4] += e.d[2];
    }
    return out;
}

// The second derivatives of point_energy by the five inputs, second[5 a + b]
MDAPY_HD void point_second(Functional functional, const double rho[2], const double sigma[3], double threshold,
                           double second[25]) {
    for (int k = 0; k < 25; ++k) second[k] = 0.0;
    const bool gga = gradient(functional), mix = hybrid(functional);
    const double mu = exchange_mu(functional);
    for (int s = 0; s < 2; ++s) {
        if (!(std::fabs(rho[s]) > 0.5 * threshold)) continue;
        using H = Hyper<2>;
        const H r = H::input(rho[s], 0);
        H e = rho[s] < 0.0 ? -slater_spin(-r) : slater_spin(r);
        if (gga) e = e + spin_exchange(r, H::input(sigma[2 * s], 1), mu, mix);
        const int to[2] = {s, 2 + 2 * s};
        for (int a = 0; a < 2; ++a)
            for (int b = 0; b < 2; ++b) second[5 * to[a] + to[b]] += e.h[2 * a + b];
    }
    if (!(std::fabs(rho[0]) > 0.5 * threshold || std::fabs(rho[1]) > 0.5 * threshold)) return;
    using H = Hyper<3>;
    const H e = correlation(functional, H::input(rho[0], 0), H::input(rho[1], 1),
                            H::input(sigma[0] + 2.0 * sigma[1] + sigma[2], 2), true, gga);
    // the inputs of e of each of the five, |grad n|^2 = uu + 2 ud + dd
    const int of[5] = {0, 1, 2, 2, 2};
    const double by[5] = {1.0, 1.0, 1.0, 2.0, 1.0};
    for (int a = 0; a < 5; ++a)
        for (int b = 0; b < 5; ++b) second[5 * a + b] += by[a] * by[b] * e.h[3 * of[a] + of[b]];
}

// Of noncollinear spins with spin-orbit coupling, the magnetization m along
// an axis u for the gradient correction of GGA: Quantum ESPRESSO's sign(c)
// |m|, c = m . u / |m| (its lsign), jumps by 2 |m_perp| where c changes
// sign, which spin-orbit coupling makes happen at points of finite |m|; the
// energy then has no fixed point. Instead g = |m| c P(s^2), s^2 = 1 - c^2,
// P the first terms + 1 terms of the series of 1 / sqrt(1 - s^2) = 1 / |c|,
// 1 + s^2 / 2 + 3 s^4 / 8 + ...: smooth, zero where c is, and sign(c) |m| (1 -
// O(s^(2 terms + 2))) elsewhere; terms 0 is the projection m . u. Gives g
// and its derivative dg/dm into dg (zero where |m| <= least). kSmoothTerms
// terms with spin-orbit coupling: within 2e-5 |m| of sign(c) |m| where m
// turns by up to 0.3 rad off u, and of slope 2.19 |m| where c is zero (QE's:
// a jump); the moment of iron (PAW, PBE) then changes by 1e-4 from 12 to 16
// times the cutoff of the bands on the grid, by 0.02 with QE's sign.
constexpr int kSmoothTerms = 3;
MDAPY_HD double smooth_signed_size(double x, double y, double z, double ux, double uy, double uz, int terms,
                                   double least, double dg[3]) {
    const double m = std::sqrt(x * x + y * y + z * z);
    if (!(m > least)) {
        dg[0] = dg[1] = dg[2] = 0.0;
        return 0.0;
    }
    const double c = (x * ux + y * uy + z * uz) / m, t = 1.0 - c * c;
    // P(t) and P'(t), a_j = a_(j-1) (2 j - 1) / (2 j)
    double p = 1.0, dp = 0.0, a = 1.0, power = 1.0;
    for (int j = 1; j <= terms; ++j) {
        a *= (2.0 * j - 1.0) / (2.0 * j);
        dp += j * a * power;
        power *= t;
        p += a * power;
    }
    const double h = c * p, dh = p - 2.0 * c * c * dp;
    // dg/dm = (h - c h') m / |m| + h' u
    const double along = (h - c * dh) / m;
    dg[0] = along * x + dh * ux;
    dg[1] = along * y + dh * uy;
    dg[2] = along * z + dh * uz;
    return m * h;
}

// Of noncollinear spins, the gradient correction of exchange of the
// multi-collinear approach (Pu et al., Phys. Rev. Research 5, 013036 (2023))
// at one point: the average over the directions e of the sphere of E(m . e)
// + s dE/ds + grad s . dE/d(grad s) at s = m . e, where E(s) = X((N + s) / 2,
// |grad N + grad s|^2 / 4) + X((N - s) / 2, |grad N - grad s|^2 / 4) is the
// collinear one of X = spin_exchange of each spin, N = n + core. It is
// E(sign |m|) wherever m is collinear, its sign changes included, and smooth
// in m elsewhere, with no direction of m and so no 1 / |m|; the gradients of
// the spins along m, grad |m|, give an energy with a cusp in the angle
// between nearly parallel moments where m changes sign (the walls of the
// interstitial of iron). With pairs (e, -e) of weights w summing to 1: per
// volume the energy, its derivatives by N and by m (3), and by grad N (3)
// and by grad m (9, [3 k + j] that by d_j m_k): the fluxes whose divergences
// the potentials take. gm[3 k + j] = d_j m_k. Each spin of each direction
// whose density is not zero, as noncollinear_exchange takes it where zeta = |m|
// / |N| is below 0.5: no cut then depends on the direction, and each density
// has the sign of N.
struct Multicollinear {
    double energy = 0.0, dn = 0.0, dm[3] = {0.0, 0.0, 0.0}, hn[3] = {0.0, 0.0, 0.0};
    double hm[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
};

// U = X + s X_rho / 2 + (grad s . g) X_gamma of one spin of a direction, rho =
// (N + s) / 2, g = (grad N + grad s) / 2, gamma = |g|^2, and its derivatives
// by N, s, grad N and grad s; false (and nothing) where rho is zero
MDAPY_HD bool multicollinear_spin(double n, double s, const double gn[3], const double gs[3], double mu, bool hybrid,
                                  double& u, double& du_n, double& du_s, double hu_n[3], double hu_s[3]) {
    const double rho = 0.5 * (n + s);
    double g[3], gamma = 0.0, q = 0.0;
    for (int j = 0; j < 3; ++j) {
        g[j] = 0.5 * (gn[j] + gs[j]);
        gamma += g[j] * g[j];
        q += gs[j] * g[j];
    }
    if (rho == 0.0) return false;
    using H2 = Hyper<2>;
    const H2 x = spin_exchange(H2::input(rho, 0), H2::input(gamma, 1), mu, hybrid);
    const double xr = x.d[0], xg = x.d[1], xrr = x.h[0], xrg = x.h[1], xgg = x.h[3];
    u = x.v + 0.5 * s * xr + q * xg;
    const double common = xg + 0.5 * s * xrg + q * xgg;
    du_n = 0.5 * (xr + 0.5 * s * xrr + q * xrg);
    du_s = xr + 0.25 * s * xrr + 0.5 * q * xrg;
    for (int j = 0; j < 3; ++j) {
        hu_n[j] = g[j] * common + 0.5 * gs[j] * xg;
        hu_s[j] = g[j] * (common + xg) + 0.5 * gs[j] * xg;
    }
    return true;
}

// The pairs of directions are count rows (ex, ey, ez, w) of directions
// (multicollinear_directions).
MDAPY_HD Multicollinear multicollinear_exchange(double n, const double m[3], const double gn[3], const double gm[9],
                                                double mu, bool hybrid, const double* directions, int count) {
    Multicollinear out;
    for (int p = 0; p < count; ++p) {
        const double* e = directions + 4 * p;
        const double w = e[3];
        const double s = m[0] * e[0] + m[1] * e[1] + m[2] * e[2];
        double gs[3], minus[3];
        for (int j = 0; j < 3; ++j) {
            gs[j] = gm[j] * e[0] + gm[3 + j] * e[1] + gm[6 + j] * e[2];
            minus[j] = -gs[j];
        }
        // the spin along e and along -e, E_eff(s) = U(s) + U(-s)
        double ds = 0.0, hs[3] = {0.0, 0.0, 0.0};
        for (int side = 0; side < 2; ++side) {
            double u, du_n, du_s, hu_n[3], hu_s[3];
            const double sign = side == 0 ? 1.0 : -1.0;
            if (!multicollinear_spin(n, sign * s, gn, side == 0 ? gs : minus, mu, hybrid, u, du_n, du_s, hu_n, hu_s))
                continue;
            out.energy += w * u;
            out.dn += w * du_n;
            ds += sign * w * du_s;
            for (int j = 0; j < 3; ++j) {
                out.hn[j] += w * hu_n[j];
                hs[j] += sign * w * hu_s[j];
            }
        }
        for (int k = 0; k < 3; ++k) {
            out.dm[k] += ds * e[k];
            for (int j = 0; j < 3; ++j) out.hm[3 * k + j] += e[k] * hs[j];
        }
    }
    return out;
}

// The window in zeta = |m| / N of noncollinear_exchange: the multi-collinear
// correction below its first, the locally collinear one above its second
constexpr double kMulticollinearBelow = 0.3, kCollinearAbove = 0.5;

// The gradient correction of exchange of noncollinear spins at one point:
// multicollinear_exchange where zeta = |m| / N is below 0.3; above 0.5 the
// collinear one of the densities along m, (N +- |m|) / 2, with gradients
// (grad N +- grad |m|) / 2, grad |m| = sum_k (m_k / |m|) grad m_k, as Quantum
// ESPRESSO's; between them the two weighted by a quintic in zeta^2, smooth to
// the second derivative. Toward zeta = 1 the density of the spin against
// some directions vanishes and the average over them converges slowly (of
// a fully polarized atom, B off by more than itself at 256 pairs), while |m|
// is far from zero, where grad |m| has no kink; both are the collinear
// functional wherever m is collinear. Outputs as multicollinear_exchange's;
// each spin along m where its density is above half of threshold in size, the
// multi-collinear part where |N| is above threshold.
MDAPY_HD Multicollinear noncollinear_exchange(double n, const double m[3], const double gn[3], const double gm[9],
                                              double mu, bool hybrid, const double* directions, int count,
                                              double threshold) {
    Multicollinear out;
    const double mm = m[0] * m[0] + m[1] * m[1] + m[2] * m[2];
    if (!(std::fabs(n) > threshold || mm > threshold * threshold)) return out;
    const double u = mm / (n * n);  // infinite where N is zero
    constexpr double lo = kMulticollinearBelow * kMulticollinearBelow, hi = kCollinearAbove * kCollinearAbove;
    if (u <= lo) return multicollinear_exchange(n, m, gn, gm, mu, hybrid, directions, count);
    // the weight of the multi-collinear part and its derivative by u
    double w = 0.0, dw = 0.0;
    if (u < hi) {
        const double t = (u - lo) / (hi - lo);
        w = 1.0 - t * t * t * (10.0 - 15.0 * t + 6.0 * t * t);
        dw = -30.0 * t * t * (1.0 - t) * (1.0 - t) / (hi - lo);
    }
    // the collinear part c, of a = |m| > 0.3 |N| and b = grad |m|, and its
    // derivatives by N, a, grad N and b; each spin as the collinear exchange of
    // each spin
    const double a = std::sqrt(mm);
    double unit[3], b[3];
    for (int k = 0; k < 3; ++k) unit[k] = m[k] / a;
    for (int j = 0; j < 3; ++j) b[j] = unit[0] * gm[j] + unit[1] * gm[3 + j] + unit[2] * gm[6 + j];
    double c = 0.0, c_n = 0.0, c_a = 0.0, c_gn[3] = {0.0, 0.0, 0.0}, c_b[3] = {0.0, 0.0, 0.0};
    for (int side = 0; side < 2; ++side) {
        const double sign = side == 0 ? 1.0 : -1.0, rho = 0.5 * (n + sign * a);
        double g[3], gamma = 0.0;
        for (int j = 0; j < 3; ++j) {
            g[j] = 0.5 * (gn[j] + sign * b[j]);
            gamma += g[j] * g[j];
        }
        if (!(std::fabs(rho) > 0.5 * threshold)) continue;
        using D2 = Dual<2>;
        const D2 x = spin_exchange(D2::input(rho, 0), D2::input(gamma, 1), mu, hybrid);
        c += x.v;
        c_n += 0.5 * x.d[0];
        c_a += 0.5 * sign * x.d[0];
        for (int j = 0; j < 3; ++j) {
            c_gn[j] += x.d[1] * g[j];
            c_b[j] += sign * x.d[1] * g[j];
        }
    }
    double along = 0.0;  // c_b . b
    for (int j = 0; j < 3; ++j) along += c_b[j] * b[j];
    const double v = 1.0 - w;
    out.energy = v * c;
    out.dn = v * c_n;
    for (int j = 0; j < 3; ++j) out.hn[j] = v * c_gn[j];
    for (int k = 0; k < 3; ++k) {
        // b by m_k: (grad m_k - unit_k b) / a
        double turn = 0.0;
        for (int j = 0; j < 3; ++j) turn += c_b[j] * gm[3 * k + j];
        out.dm[k] = v * (c_a * unit[k] + (turn - unit[k] * along) / a);
        for (int j = 0; j < 3; ++j) out.hm[3 * k + j] = v * unit[k] * c_b[j];
    }
    if (w > 0.0) {
        const Multicollinear mc = multicollinear_exchange(n, m, gn, gm, mu, hybrid, directions, count);
        // and the weight's derivatives, by u = m . m / N^2
        const double difference = dw * (mc.energy - c);
        out.energy += w * mc.energy;
        out.dn += w * mc.dn - 2.0 * u * difference / n;
        for (int k = 0; k < 3; ++k) {
            out.dm[k] += w * mc.dm[k] + 2.0 * difference * m[k] / (n * n);
            out.hn[k] += w * mc.hn[k];
        }
        for (int k = 0; k < 9; ++k) out.hm[k] += w * mc.hm[k];
    }
    return out;
}

}  // namespace xc

// The pairs of directions (e, -e) of the multi-collinear average over the
// sphere: Gauss-Legendre of order (even) in cos(theta) > 0 times 2 order
// angles phi, rows (ex, ey, ez, w), the weights summing to 1. Of order 16
// the collinear limit is exact to 1e-11 below zeta = 0.5, the window of
// noncollinear_exchange, and a spin rotation changes the energy of iron by
// 1e-15 of it.
std::vector<double> multicollinear_directions(int order);

// the order of the directions of the potentials, 8 x 32 pairs
constexpr int kMulticollinearOrder = 16;

// Of noncollinear spins without an axis, the functional with the
// multi-collinear gradient correction of exchange at each of count points:
// the LDA part and the gradient correction of correlation as the collinear
// functional of the densities along m, (N +- |m|) / 2, and of |grad N|^2, N =
// n + core (n_core of each point, (count) values), and the gradient
// correction of exchange xc::noncollinear_exchange. Of the fields
// (n, mx, my, mz) (4 x count), the gradients of N (3 x count) and of m (9 x
// count, [3 k + j] that by d_j m_k), the directions (count rows of 4) on the
// device: f the energy per volume, vn and vm (3 x count) its derivatives by n
// and m at each point, hn (3 x count) and hm (9 x count) the fluxes, its
// derivatives by grad N and grad m. Small and negative densities as
// evaluate_xc's, whose energy it is wherever m is collinear. Without lda the
// gradient corrections alone (of the one-center densities of PAW, whose LDA
// part is taken before them).
void evaluate_noncollinear_gga(Functional functional, std::size_t count, const double* rho, const double* core,
                               const double* grad_n, const double* grad_m, const double* directions, int pairs,
                               double threshold, double* f, double* vn, double* vm, double* hn, double* hm,
                               bool lda = true);

// The functional at each of count points, xc::point_energy: f the energy per
// volume, v (2 per point) its derivatives by n_up and n_down, vs (3 per point)
// by s_uu, s_ud and s_dd. Points of |n| and 2 |n_s| not above threshold give
// zero; negative densities the energy of |n| with their sign. Quantum ESPRESSO
// instead drops the gradient terms at small densities and gradients, at others
// with spin than without, and of negative densities with spin: energies of
// cells with vacuum differ from its by about 1e-6 hartree a molecule.
void evaluate_xc(Functional functional, std::size_t count, const double* rho, const double* sigma,
                 double threshold, double* f, double* v, double* vs);

// The second derivatives of the same energy, xc::point_second: by[d] of the
// input d of each point, 5 count values: those of v by it (2 per point), then
// those of vs (3 per point). With polarized the inputs are n_up, n_down and,
// of a functional with gradients, uu, ud and dd; without they are two, both
// densities alike and the three sigma alike (the sums of those).
void evaluate_xc_second(Functional functional, std::size_t count, const double* rho, const double* sigma,
                        double threshold, bool polarized, double* by);

// A meta-GGA (r2SCAN) at each of count points, of the spin densities rho (2
// per point), sigma (3) and the kinetic energy densities tau (2), tau_s =
// (1/2) sum_b f_b |grad psi_b|^2 of each spin (halves of the totals without
// spin, as rho and sigma): f, v and vs as above, vt (2 per point) the
// derivatives by tau_up and tau_down. Small values are taken as Quantum
// ESPRESSO passes them to libxc: with spin, |n_s|, s_uu and s_dd at least
// 1e-24, s_ud within +-(s_uu + s_dd) / 2, tau_s at least 1e-10; without
// (polarized false), |n|, |grad n|^2 at least 1e-24 and tau at least 1e-12 of
// the totals; points of n below 1e-12 give zero, n_s at least 1e-12, and the
// exchange of a spin of n_s not above 1e-12 none (libxc's density threshold
// as QE sets it).
void evaluate_meta(Functional functional, std::size_t count, const double* rho, const double* sigma, const double* tau,
                   double* f, double* v, double* vs, double* vt, bool polarized = true);

}  // namespace mdapy::dft
