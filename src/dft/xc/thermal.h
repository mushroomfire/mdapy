// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Exchange-correlation free energies of electrons at a temperature kT, in
// hartree atomic units: the free energy per volume f(n_up, n_down, kT), its
// derivatives by the densities, the potentials, and kT df/dkT, minus kT times
// the entropy of exchange and correlation per volume, from automatic
// differentiation:
//   LDA (GDSMFB): the free energy of the uniform electron gas of Groth,
//        Dornheim, Sjostrom, Malone, Foulkes and Bonitz, Phys. Rev. Lett. 119,
//        135001 (2017), of any spin polarization. Its constants are those of
//        the paper's supplement, as the authors distribute them
//        (github.com/agbonitz/xc_functional). libxc's LDA_XC_GDSMFB takes
//        them too, but the spin interpolation of KSDT (Phys. Rev. Lett. 112,
//        076403) in place of the paper's: the two agree without polarization
//        and at full polarization, and differ by up to 0.4 % between.
//   GGA (KDT16): the functional of Karasiev, Dufty and Trickey, Phys. Rev.
//        Lett. 120, 076401 (2018), without spin polarization, for which alone
//        it was made. Its LDA is KSDT with the constants corrected there; the
//        gradient corrections are those of PBE of reduced gradients that
//        depend on the temperature by the second-order gradient expansion.
//        The constants are those of the supplement of Karasiev, Mihaylov and
//        Hu, Phys. Rev. B 105, L081109 (2022), which lists them all; kappa,
//        mu, beta and gamma those of PBE with all their digits. At kT = 0 it
//        is PBE but for the correlation of the uniform gas, KSDT's.

#pragma once

#include <cmath>
#include <cstddef>

#include "dft/xc/xc.h"

namespace mdapy::dft {

template <int N>
MDAPY_HD Dual<N> tanh(const Dual<N>& a) {
    const double t = std::tanh(a.v), c = std::cosh(a.v < 300.0 ? a.v : 300.0);
    return chain(a, t, 1.0 / (c * c));
}

namespace xc::thermal {

// The constants of the free energy of the uniform gas of one polarization,
// eqs. 4 of Groth et al.; b[4] follows from b[2] by the limit of Debye and
// Hueckel
struct GasParameters {
    double omega;  // 1 without polarization, 2^(1/3) at full
    double b[4], c[3], d[5], e[5];
};

// (p0 + p1 t^2 + p2 t^4) / (1 + p3 t^2 + p4 t^4)
template <class T>
MDAPY_HD T ratio(const T& t2, double p0, double p1, double p2, double p3, double p4) {
    return (p0 + t2 * (p1 + p2 * t2)) / (1.0 + t2 * (p3 + p4 * t2));
}

// f_xc per electron of the gas of polarization 0 or 1, at rs and its reduced
// temperature t = kT / E_F, E_F of that polarization
template <class T>
MDAPY_HD T gas(const T& rs, const T& t, const GasParameters& p) {
    using std::exp;
    using std::sqrt;
    using std::tanh;
    const double lambda = 0.52106176119784808;  // (4 / (9 pi))^(1/3)
    const T t2 = t * t, inverse = 1.0 / t, root = sqrt(rs);
    const T whole = tanh(inverse), half = tanh(sqrt(inverse));
    const T a = 0.610887 * whole * (0.75 + t2 * (3.04363 - 0.09227 * t + 1.7035 * t2)) /
                (1.0 + t2 * (8.31051 + 5.1105 * t2));
    const T b = half * ratio(t2, p.b[0], p.b[1], p.b[2], p.b[3], 1.2247448713915890 * p.omega / lambda * p.b[2]);
    const T d = half * ratio(t2, p.d[0], p.d[1], p.d[2], p.d[3], p.d[4]);
    const T e = whole * ratio(t2, p.e[0], p.e[1], p.e[2], p.e[3], p.e[4]);
    const T c = (p.c[0] + p.c[1] * exp(-p.c[2] * inverse)) * e;
    return -(p.omega * a + b * root + c * rs) / (rs * (1.0 + d * root + e * rs));
}

MDAPY_HD GasParameters gdsmfb(bool polarized) {
    if (polarized)
        return {1.2599210498948732,
                {0.84987704, 3.04033012073, 0.0775730131248, 7.57703592489},
                {0.91126873, -0.0307957123308, 1.0},
                {1.48658718, 4.92684905511, 0.0849387225179, 8.3269821188, 0.218864952126},
                {0.27454097, 0.400994856555, 2.88773194962, 6.33499237092, 24.823008753}};
    return {1.0,
            {0.3436902, 7.82159531356, 0.300483986662, 15.8443467125},
            {0.8759442, -0.230130843551, 1.0},
            {0.72700876, 2.38264734144, 0.30221237251, 4.39347718395, 0.729951339845},
            {0.25388214, 0.815795138599, 0.0646844410481, 15.0984620477, 0.230761357474}};
}

// KSDT without polarization, its constants corrected
MDAPY_HD GasParameters corrected_ksdt() {
    return {1.0,
            {0.342554, 9.141315, 0.448483, 18.553096},
            {0.875130, -0.256320, 0.953988},
            {0.725917, 2.237347, 0.280748, 4.185911, 0.692183},
            {0.255415, 0.931933, 0.115398, 17.234117, 0.451437}};
}

// The exponent of the interpolation between the polarizations, t the reduced
// temperature of the gas without polarization
template <class T>
MDAPY_HD T exponent(const T& rs, const T& t) {
    using std::exp;
    const double h1 = 3.18747258, h2 = 7.74662802, lambda1 = 1.85909536;
    return 2.0 - (2.0 / 3.0 + h1 * rs) / (1.0 + h2 * rs) * exp(-lambda1 * t);
}

// The interpolation, 0 at zeta = 0 and 1 at +-1, within them
template <class T>
MDAPY_HD T interpolation(const T& alpha, const T& zeta) {
    using std::exp;
    using std::log;
    const T size = value_of(zeta) < 0.0 ? -zeta : zeta;
    const T two = exp(0.69314718055994531 * alpha);
    const T part = value_of(size) < 1.0 ? exp(alpha * log(1.0 - size)) : T(0.0);  // its slope at 1 is zero too
    return (exp(alpha * log(1.0 + size)) + part - 2.0) / (two - 2.0);
}

// rs and the reduced temperature of a density without polarization
template <class T>
MDAPY_HD void reduced(const T& n, const T& kt, T& rs, T& t) {
    using std::cbrt;
    const T third = cbrt(n);
    rs = 0.62035049089940009 / third;                   // (3 / (4 pi n))^(1/3)
    t = 2.0 * kt / (9.5707800006273049 * third * third);  // kT / E_F, (3 pi^2)^(2/3)
}

// Each polarization at the same density and temperature: E_F of the full one
// is 2^(2/3) that of none
template <class T>
MDAPY_HD T polarized_gas(const T& rs, const T& t) {
    return gas(rs, 0.62996052494743658 * t, gdsmfb(true));
}

// The free energy per volume of a density of one spin
template <class T>
MDAPY_HD T polarized(const T& n, const T& kt) {
    T rs, t;
    reduced(n, kt, rs, t);
    return n * polarized_gas(rs, t);
}

// Of a spin density a > 0 and one of the other spin -b < 0, where the
// polarization has no bound: the free energies of the two alone, that of b with
// its sign, and a term by which the potential of the spin of b is continuous at b
// = 0, as opposite_correlation of dft/xc/xc.h. w is that potential of a full
// polarization of the density a + b, the slope of polarized found by a
// difference: the energy stays smooth, and w within 1e-6 of that value.
template <class T>
MDAPY_HD T opposite(const T& a, const T& b, const T& kt) {
    using std::exp;
    const T n = a + b;
    T rs, t;
    reduced(n, kt, rs, t);
    const T alpha = exponent(rs, t), two = exp(0.69314718055994531 * alpha);
    const T by_zeta = (polarized_gas(rs, t) - gas(rs, t, gdsmfb(false))) * 0.5 * alpha * two / (two - 2.0);
    const double h = 1e-3;
    const T slope = (polarized((1.0 + h) * n, kt) - polarized((1.0 - h) * n, kt)) / (2.0 * h * n);
    const T w = slope - 2.0 * by_zeta;
    return polarized(a, kt) - polarized(b, kt) - w * a * b * (a - b) / (n * n);
}

// The free energy per volume of the densities of spin up and down, not both
// zero: odd in them
template <class T>
MDAPY_HD T lda(const T& up, const T& down, const T& kt) {
    if (value_of(up) * value_of(down) < 0.0)
        return value_of(up) > 0.0 ? opposite(up, -down, kt) : opposite(down, -up, kt);
    const bool negative = value_of(up) + value_of(down) < 0.0;
    const T n = negative ? -(up + down) : up + down, zeta = (negative ? down - up : up - down) / n;
    T rs, t;
    reduced(n, kt, rs, t);
    const T f0 = gas(rs, t, gdsmfb(false));
    const T f = n * (f0 + (polarized_gas(rs, t) - f0) * interpolation(exponent(rs, t), zeta));
    return negative ? -f : f;
}

// Of the exchange of the uniform gas at a reduced temperature t, the factor
// Ax on its energy at t = 0, and Bx, that on the coefficient of its gradient
// expansion: fits to integrals of Fermi and Dirac of Karasiev, Chakraborty
// and Trickey, Comput. Phys. Commun. 192, 114 (2015), in u = y^(2/3) with y =
// 2 / (3 t^(3/2))
template <class T>
MDAPY_HD void exchange_factors(const T& t, T& ax, T& bx) {
    using std::log;
    using std::sqrt;
    const T u = 0.76314282836888790 / t, v = u * u;
    const T ax_top = v * v * v * (1.5 * -0.0475410604245741) * log(u) - 0.1065378473507800 * v * sqrt(u) +
                     u * (0.5823869764908659 +
                          u * (-0.0068339509356661 +
                               u * (11.5469239288490009 +
                                    u * (-0.8465428870889800 +
                                         u * (-0.1212525366470300 + u * (1.9902818786101000 + v * 0.0744389046707120))))));
    ax = ax_top / (1.0 + v * (19.9256144707979992 +
                              v * (5.1663994545590004 + v * (2.0463164858237000 + v * 0.0744389046707120))));
    const T bx_top = v * (-3.4341427276599950 +
                          u * (-0.9066069544311700 +
                               u * (2.2386316137237001 +
                                    u * (2.4232553178542000 +
                                         u * (-0.1339278564306200 +
                                              u * (0.4392739633708200 +
                                                   u * (-0.0497109675177910 + v * 0.0028609701106953)))))));
    bx = bx_top / (1.0 + u * (0.7098198258073800 +
                              u * (4.6311326377185997 +
                                   u * (-2.9243190977647000 +
                                        u * (6.1688157841895004 +
                                             u * (-1.3435764191535999 +
                                                  u * (0.1576046383295400 +
                                                       u * (0.4365792821186800 +
                                                            u * (-0.0620444574606262 + v * 0.0028609701106953)))))))));
}

// Bc, the factor of the temperature on the coefficient of the gradient
// expansion of the correlation, a ratio of polynomials in t^(13/4)
template <class T>
MDAPY_HD T correlation_factor(const T& rs, const T& t) {
    using std::sqrt;
    constexpr double a[4] = {300.47773, -387.06401, 2511.2237, 522.43427};
    constexpr double b[4] = {-111.66044, -45.327975, -1450.7109, -30.665095};
    constexpr double c[4] = {32.175261, 61.853048, 335.85054, 128.74241};
    constexpr double d[5] = {110.77393, 323.55494, 455.09212, 1088.4352, 0.36112605};
    constexpr double e[5] = {1.2854960, 13.482659, 23.416018, 24.480831, 0.32161372e-8};
    constexpr double f[5] = {0.41006057e-2, 0.18933118e-1, 0.24295413e-4, 0.18369776e-7, 0.69274681e-10};
    const T root = sqrt(rs), three = rs * root, six = three * three, u = t * t * t * sqrt(sqrt(t));
    T top(0.0), bottom(0.0);
    for (int i = 3; i >= 0; --i) top = u * (a[i] + b[i] * root + c[i] * rs + top);
    for (int i = 4; i >= 0; --i) bottom = u * (d[i] + e[i] * three + f[i] * six + bottom);
    return (1.0 + top) / (1.0 + bottom);
}

// The free energy per volume of KDT16, of a positive density n without spin
// and g2 = |grad n|^2
template <class T>
MDAPY_HD T kdt16(const T& n, const T& g2, const T& kt) {
    using std::cbrt;
    using std::exp;
    using std::log;
    const double kappa = 0.804, mu = 0.2195149727645171, beta = 0.06672455060314922;
    const double gamma = (1.0 - 0.69314718055994531) / (kPi * kPi);
    const T third = cbrt(n), rs = 0.62035049089940009 / third;
    const T t = 2.0 * kt / (9.5707800006273049 * third * third);
    T ax, bx;
    exchange_factors(t, ax, bx);
    const T uniform = gas(rs, t, corrected_ksdt());
    const T exchange = -0.45816529328314287 / rs * ax, correlation = uniform - exchange;
    // of the exchange, s^2 Bx / Ax, of either sign
    const T n2 = n * n;
    const T s2 = g2 / (4.0 * 9.5707800006273049 * third * third * n2) * bx / ax;
    const T size = value_of(s2) < 0.0 ? -s2 : s2;
    // of the correlation, H of PBE at q^2 Bc
    const T q2 = g2 / (16.0 * 0.98474502184269654 * third * n2) * correlation_factor(rs, t);  // (3 / pi)^(1/3)
    const T aq = beta / gamma / (exp(-correlation / gamma) - 1.0) * q2;
    const T h = gamma * log(1.0 + beta / gamma * q2 * (1.0 + aq) / (1.0 + aq + aq * aq));
    return n * (uniform + exchange * mu * s2 / (1.0 + mu / kappa * size) + h);
}

}  // namespace xc::thermal

// A free energy (xc::thermal) at each of count points of the spin densities
// rho (2 per point) at the temperature kt: f per volume, v (2 per point) its
// derivatives by the two densities and tf = kt df/dkt. Odd in the densities,
// with the one cut of evaluate_xc: a point where neither |n_s| is above half
// of threshold gives zero; none on the gradient. KDT16 takes the total density, whatever
// its spins, and sigma (3 per point), the products uu, ud and dd of the
// gradients of the two halves, and gives vs (3 per point), its derivatives by
// them; the LDA uses neither.
void evaluate_thermal(Functional functional, std::size_t count, const double* rho, const double* sigma, double kt,
                      double threshold, double* f, double* v, double* vs, double* tf);

}  // namespace mdapy::dft
