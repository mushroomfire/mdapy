// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The short-range part of PBE exchange of the HSE hybrids (Heyd, Scuseria and
// Ernzerhof, J. Chem. Phys. 118, 8207 (2003); 124, 219906 (2006)): the
// enhancement factor of the exchange hole of Ernzerhof and Perdew screened by
// erfc(omega r) / r, in the analytic form with the erfc approximated, as
// Quantum ESPRESSO's pbexsr and wpbe_analy_erfc_approx_grad compute it (the
// same constants, branches and exponential integral), written once for a
// scalar type so that Dual numbers give its derivatives and Hyper numbers its
// second ones, in hartree atomic units.

#pragma once

#include <cmath>

#include "dft/xc/dual.h"

namespace mdapy::dft::xc::hse {

// E1(x) of x > 0 as Quantum ESPRESSO's expint (Numerical Recipes, a relative
// error of 1e-12): the continued fraction above 1, the series below
MDAPY_HD double exponential_integral(double x) {
    const double euler = 0.577215664901532860606512, eps = 1e-12;
    if (x > 1.0) {
        double b = x + 1.0, c = 1.0e300, d = 1.0 / b, h = d;
        for (int i = 1; i <= 200; ++i) {
            const double a = -static_cast<double>(i) * i;
            b += 2.0;
            d = 1.0 / (a * d + b);
            c = b + a / c;
            const double del = c * d;
            h *= del;
            if (std::fabs(del - 1.0) <= eps) break;
        }
        return h * std::exp(-x);
    }
    double out = -std::log(x) - euler, fact = 1.0;
    for (int i = 1; i <= 200; ++i) {
        fact = -fact * x / i;
        const double del = -fact / i;
        out += del;
        if (std::fabs(del) < std::fabs(out) * eps) break;
    }
    return out;
}
// exp(x) E1(x) and exp(x) erfc(sqrt(x)), each as one function: its derivatives
// h' = h - 1 / x and g' = g - 1 / sqrt(pi x) are of its own size, where those
// of exp(x), up to exp(700), overflow
MDAPY_HD double scaled_e1(double x) { return std::exp(x) * exponential_integral(x); }
template <int N>
MDAPY_HD Dual<N> scaled_e1(const Dual<N>& x) {
    const double h = scaled_e1(x.v);
    return chain(x, h, h - 1.0 / x.v);
}
template <int N>
MDAPY_HD Hyper<N> scaled_e1(const Hyper<N>& x) {
    const double h = scaled_e1(x.v), slope = h - 1.0 / x.v;
    return chain(x, h, slope, slope + 1.0 / (x.v * x.v));
}
MDAPY_HD double scaled_erfc(double x) { return std::exp(x) * std::erfc(std::sqrt(x)); }
template <int N>
MDAPY_HD Dual<N> scaled_erfc(const Dual<N>& x) {
    const double g = scaled_erfc(x.v);
    return chain(x, g, g - 0.56418958354775628695 / std::sqrt(x.v));
}
template <int N>
MDAPY_HD Hyper<N> scaled_erfc(const Hyper<N>& x) {
    const double g = scaled_erfc(x.v), root = 0.56418958354775628695 / std::sqrt(x.v), slope = g - root;
    return chain(x, g, slope, slope + 0.5 * root / x.v);
}

MDAPY_HD double erf_of(double x) { return std::erf(x); }
template <int N>
MDAPY_HD Dual<N> erf_of(const Dual<N>& x) {
    return chain(x, std::erf(x.v), 1.1283791670955125739 * std::exp(-x.v * x.v));
}
template <int N>
MDAPY_HD Hyper<N> erf_of(const Hyper<N>& x) {
    const double slope = 1.1283791670955125739 * std::exp(-x.v * x.v);
    return chain(x, std::erf(x.v), slope, -2.0 * x.v * slope);
}
// The enhancement factor F_x(rho, s) of the short-range exchange of the
// screening omega, of s2 = s^2 > 0: s alone enters only as s^5 = s^4 s and
// beyond 0.08, so that the second derivatives by s2 hold where s is small
template <class T>
MDAPY_HD T enhancement(const T& rho, const T& s2, double omega) {
    using std::cbrt;
    using std::exp;
    using std::log;
    using std::sqrt;
    const double pi = 3.14159265358979323846, srpi = std::sqrt(pi);
    const double ea1 = -1.128223946706117, ea2 = 1.452736265762971, ea3 = -1.243162299390327,
                 ea4 = 0.971824836115601, ea5 = -0.568861079687373, ea6 = 0.246880514820192,
                 ea7 = -0.065032363850763, ea8 = 0.008401793031216;
    double eb1 = 1.455915450052607;
    const double A = 1.0161144, B = -3.7170836e-1, C = -7.7215461e-2, D = 5.7786348e-1, E = -5.1955731e-2;
    const double Ha1 = 9.79681e-3, Ha2 = 4.10834e-2, Ha3 = 1.87440e-1, Ha4 = 1.20824e-3, Ha5 = 3.47188e-2;
    const double Fc1 = 6.4753871, Fc2 = 4.7965830e-1;
    const double EGa1 = -2.628417880e-2, EGa2 = -7.117647788e-2, EGa3 = 8.534541323e-2;
    const double expei1 = 4.03640, expei2 = 1.15198, expei3 = 5.03627, expei4 = 4.19160;
    const double EGscut = 8.0e-2, wcutoff = 1.4e1, expfcutoff = 7.0e2;
    const double X = -8.0 / 9.0;
    const double A2 = A * A, A3 = A2 * A, A12 = std::sqrt(A), A32 = A12 * A, A52 = A32 * A;
    const T xkf = cbrt(3.0 * pi * pi * rho);
    const T w = omega / xkf;
    const T w2 = w * w, w3 = w2 * w, w4 = w2 * w2, w5 = w3 * w2, w6 = w5 * w, w7 = w6 * w, w8 = w7 * w;
    const T s = sqrt(s2), s4 = s2 * s2, s5 = s4 * s, s6 = s4 * s2;
    const T H = (Ha1 * s2 + Ha2 * s4) / (1.0 + Ha3 * s4 + Ha4 * s5 + Ha5 * s6);
    const T F = Fc1 * H + Fc2;
    if (value_of(w) > wcutoff) eb1 = 2.0;
    const T Hsbw = s2 * H + eb1 * w2;
    const T Hsbw2 = Hsbw * Hsbw, Hsbw12 = sqrt(Hsbw), Hsbw32 = Hsbw12 * Hsbw, Hsbw52 = Hsbw32 * Hsbw;
    const T DHsbw = D + s2 * H + eb1 * w2;
    const T DHsbw2 = DHsbw * DHsbw, DHsbw3 = DHsbw2 * DHsbw, DHsbw4 = DHsbw3 * DHsbw;
    const T DHsbw12 = sqrt(DHsbw), DHsbw32 = DHsbw12 * DHsbw, DHsbw52 = DHsbw32 * DHsbw, DHsbw72 = DHsbw52 * DHsbw;
    const T HsbwA94 = 2.25 * Hsbw / A;
    const T HsbwA942 = HsbwA94 * HsbwA94, HsbwA943 = HsbwA942 * HsbwA94, HsbwA945 = HsbwA943 * HsbwA942;
    const T HsbwA9412 = sqrt(HsbwA94);
    const T DHs = D + s2 * H;
    const T DHs2 = DHs * DHs, DHs3 = DHs2 * DHs, DHs72 = DHs3 * sqrt(DHs);
    const T DHsw = DHs + w2;
    const T DHsw2 = DHsw * DHsw, DHsw52 = sqrt(DHsw) * DHsw2;
    T EG;
    if (value_of(s) > EGscut) {
        const T G_a = srpi * (15.0 * E + 6.0 * C * (1.0 + F * s2) * DHs + 4.0 * B * DHs2 + 8.0 * A * DHs3) *
                          (1.0 / (16.0 * DHs72)) -
                      0.75 * pi * std::sqrt(A) * exp(2.25 * H * s2 / A) * (1.0 - erf_of(1.5 * s * sqrt(H / A)));
        const T G_b = (15.0 / 16.0) * srpi * s2 / DHs72;
        EG = -(0.75 * pi + G_a) / G_b;
    } else {
        EG = EGa1 + EGa2 * s2 + EGa3 * s4;
    }
    const T term2 = (DHs2 * B + DHs * C + 2.0 * E + DHs * s2 * C * F + 2.0 * s2 * EG) / (2.0 * DHs3);
    const T term3 = -w * (4.0 * DHsw2 * B + 6.0 * DHsw * C + 15.0 * E + 6.0 * DHsw * s2 * C * F + 15.0 * s2 * EG) /
                    (8.0 * DHs * DHsw52);
    const T term4 = -w3 * (DHsw * C + 5.0 * E + DHsw * s2 * C * F + 5.0 * s2 * EG) / (2.0 * DHs2 * DHsw52);
    const T term5 = -w5 * (E + s2 * EG) / (DHs3 * DHsw52);
    T t10 = T(0.0);
    if (value_of(s) > 0.0 || value_of(w) > 0.0) t10 = 0.5 * A * log(Hsbw / DHsbw);
    T piexperf, expei;
    if (value_of(HsbwA94) < expfcutoff) {
        piexperf = pi * scaled_erfc(HsbwA94);
        expei = -scaled_e1(HsbwA94);
    } else {
        piexperf = pi * (1.0 / (srpi * HsbwA9412) - 1.0 / (2.0 * sqrt(pi * HsbwA943)) +
                         3.0 / (4.0 * sqrt(pi * HsbwA945)));
        expei = -(1.0 / HsbwA94) * (HsbwA942 + expei1 * HsbwA94 + expei2) /
                (HsbwA942 + expei3 * HsbwA94 + expei4);
    }
    if (value_of(w) == 0.0) {
        if (value_of(s) > 0.0) return X * (-0.5 * A * expei + t10 + term2);
        return T(1.0);
    }
    if (value_of(w) > wcutoff) {
        const T term1 = -0.5 * A * (expei + log(DHsbw) - log(Hsbw));
        return X * (term1 + term2 + term3 + term4 + term5);
    }
    const T np1 = -1.5 * ea1 * A12 * w + 27.0 * ea3 * w3 / (8.0 * A12) - 243.0 * ea5 * w5 / (32.0 * A32) +
                  2187.0 * ea7 * w7 / (128.0 * A52);
    const T np2 = -A + 2.25 * ea2 * w2 - 81.0 * ea4 * w4 / (16.0 * A) + 729.0 * ea6 * w6 / (64.0 * A2) -
                  6561.0 * ea8 * w8 / (256.0 * A3);
    const T t1 = 0.5 * (np1 * piexperf + np2 * expei);
    const T f2 = 0.5 * ea1 * srpi * A / DHsbw12;
    const T f3 = 0.5 * ea2 * A / DHsbw;
    const T f4 = ea3 * srpi * (-1.125 / Hsbw12 + 0.25 * A / DHsbw32);
    const T f5 = ea4 * (1.0 / 128.0) * (-144.0 * (1.0 / Hsbw) + 64.0 * (1.0 / DHsbw2) * A);
    const T f6 = ea5 * (3.0 * srpi * (3.0 * DHsbw52 * (9.0 * Hsbw - 2.0 * A) + 4.0 * Hsbw32 * A2)) /
                 (32.0 * DHsbw52 * Hsbw32 * A);
    const T f7 = ea6 * (((32.0 * A) / DHsbw3 + (-36.0 + (81.0 * s2 * H) / A) / Hsbw2)) / 32.0;
    const T f8 = ea7 * (-3.0 * srpi * (-40.0 * Hsbw52 * A3 + 9.0 * DHsbw72 * (27.0 * Hsbw2 - 6.0 * Hsbw * A + 4.0 * A2))) /
                 (128.0 * DHsbw72 * Hsbw52 * A2);
    const T f9 = (324.0 * ea6 * eb1 * DHsbw4 * Hsbw * A +
                  ea8 * (384.0 * Hsbw2 * Hsbw * A3 + DHsbw4 * (-729.0 * Hsbw2 + 324.0 * Hsbw * A - 288.0 * A2))) /
                 (128.0 * DHsbw4 * Hsbw2 * Hsbw * A2);
    const T t2t9 = f2 * w + f3 * w2 + f4 * w3 + f5 * w4 + f6 * w5 + f7 * w6 + f8 * w7 + f9 * w8;
    return X * (t1 + t2t9 + t10 + term2 + term3 + term4 + term5);
}

// The short-range exchange per volume of a density rho with |grad rho|^2 =
// grho, as pbexsr: Slater's of rho times F_x at s, which beyond 8.3 is held
// near 8.57 as Quantum ESPRESSO holds it; s^2 lifted by 1e-20, for the
// derivatives of its square root at no gradient
template <class T>
MDAPY_HD T short_range_exchange(const T& rho, const T& grho, double omega) {
    using std::cbrt;
    using std::sqrt;
    const double us = 0.161620459673995492, ax = -0.738558766382022406;
    const T rs = cbrt(rho);
    const T rr = 1.0 / (rho * rs);
    const T ex = ax / rr;
    const T s2 = grho * rr * rr * us * us + 1e-20;
    if (value_of(s2) > 8.3 * 8.3) {
        const T s = 8.572844 - 18.796223 / s2;
        return ex * enhancement(rho, s * s, omega);
    }
    return ex * enhancement(rho, s2, omega);
}

}  // namespace mdapy::dft::xc::hse
