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

// The interpolation between the polarizations, 0 at zeta = 0 and 1 at 1, t
// the reduced temperature of the gas without polarization; beyond zeta of 1,
// where a density of one spin is negative, on along its slope there
template <class T>
MDAPY_HD T interpolation(const T& rs, const T& t, const T& zeta) {
    using std::exp;
    using std::log;
    const double h1 = 3.18747258, h2 = 7.74662802, lambda1 = 1.85909536;
    const T alpha = 2.0 - (2.0 / 3.0 + h1 * rs) / (1.0 + h2 * rs) * exp(-lambda1 * t);
    const T size = value_of(zeta) < 0.0 ? -zeta : zeta;
    const double ln2 = 0.69314718055994531;
    const T two = exp(ln2 * alpha);
    if (value_of(size) >= 1.0) return 1.0 + 0.5 * alpha * two / (two - 2.0) * (size - 1.0);
    return (exp(alpha * log(1.0 + size)) + exp(alpha * log(1.0 - size)) - 2.0) / (two - 2.0);
}

// The free energy per volume of the densities of spin up and down, their sum
// positive
template <class T>
MDAPY_HD T lda(const T& up, const T& down, const T& kt) {
    using std::cbrt;
    const T n = up + down, third = cbrt(n);
    const T rs = 0.62035049089940009 / third;                 // (3 / (4 pi n))^(1/3)
    const T t = 2.0 * kt / (9.5707800006273049 * third * third);  // kT / E_F, (3 pi^2)^(2/3)
    const T f0 = gas(rs, t, gdsmfb(false));
    const T zeta = (up - down) / n;
    // each polarization at the same density and temperature: E_F of the full
    // one is 2^(2/3) that of none
    const T f1 = gas(rs, 0.62996052494743658 * t, gdsmfb(true));
    return n * (f0 + (f1 - f0) * interpolation(rs, t, zeta));
}

}  // namespace xc::thermal

// A free energy (xc::thermal) at each of count points of the spin densities
// rho (2 per point) at the temperature kt: f per volume, v (2 per point) its
// derivatives by the two densities and tf = kt df/dkt. Odd in the density:
// a point of negative total density gives minus the energy of its opposite,
// one of |n| not above threshold zero.
void evaluate_thermal(Functional functional, std::size_t count, const double* rho, double kt, double threshold,
                      double* f, double* v, double* tf);

}  // namespace mdapy::dft
