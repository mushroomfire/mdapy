// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// A Kleinman-Bylander projector at a plane wave and its derivative along the
// wave vector, for the kernels of one k-point (hamiltonian.cu) and of many
// (many_k.cu).

#pragma once

#include <cmath>
#include <cstddef>

#include "dft/core/portable.h"
#include "dft/hamiltonian/hamiltonian.h"
#include "dft/xc/dual.h"

namespace mdapy::dft {

namespace detail {
constexpr double kTwoPi = 2.0 * 3.14159265358979323846264338327950288;
}

// The real spherical harmonics Y_lm of the direction of (x, y, z), l up to 3
// and m from -l to l: the sines of m < 0 and the cosines of m > 0; at the
// origin Y_00 and zero for l > 0.
__device__ inline double ylm(int l, int m, double x, double y, double z) {
    const double r2 = x * x + y * y + z * z;
    if (l == 0) return 0.28209479177387814347;  // 1 / (2 sqrt(pi))
    if (r2 < 1e-24) return 0.0;
    const double r = ::sqrt(r2);
    x /= r;
    y /= r;
    z /= r;
    if (l == 1) {
        const double c = 0.48860251190291992159;  // sqrt(3 / 4 pi)
        return c * (m == -1 ? y : (m == 0 ? z : x));
    }
    if (l == 2) {
        switch (m) {
            case -2: return 1.0925484305920790705 * x * y;
            case -1: return 1.0925484305920790705 * y * z;
            case 0: return 0.31539156525252000603 * (3.0 * z * z - 1.0);
            case 1: return 1.0925484305920790705 * x * z;
            default: return 0.54627421529603953527 * (x * x - y * y);
        }
    }
    switch (m) {
        case -3: return 0.59004358992664351035 * y * (3.0 * x * x - y * y);
        case -2: return 2.8906114426405540554 * x * y * z;
        case -1: return 0.45704579946446573616 * y * (5.0 * z * z - 1.0);
        case 0: return 0.37317633259011539141 * z * (5.0 * z * z - 3.0);
        case 1: return 0.45704579946446573616 * x * (5.0 * z * z - 1.0);
        case 2: return 1.4453057213202770277 * z * (x * x - y * y);
        default: return 0.59004358992664351035 * x * (x * x - 3.0 * y * y);
    }
}

// ylm of any number type (the duals of the stress), as ylm
template <class T>
__device__ T ylm_of(int l, int m, T x, T y, T z) {
    if (l == 0) return T(0.28209479177387814347);
    const T r = sqrt(x * x + y * y + z * z);
    x = x / r;
    y = y / r;
    z = z / r;
    if (l == 1) return 0.48860251190291992159 * (m == -1 ? y : (m == 0 ? z : x));
    if (l == 2) {
        switch (m) {
            case -2: return 1.0925484305920790705 * x * y;
            case -1: return 1.0925484305920790705 * y * z;
            case 0: return 0.31539156525252000603 * (3.0 * z * z - 1.0);
            case 1: return 1.0925484305920790705 * x * z;
            default: return 0.54627421529603953527 * (x * x - y * y);
        }
    }
    switch (m) {
        case -3: return 0.59004358992664351035 * y * (3.0 * x * x - y * y);
        case -2: return 2.8906114426405540554 * x * y * z;
        case -1: return 0.45704579946446573616 * y * (5.0 * z * z - 1.0);
        case 0: return 0.37317633259011539141 * z * (5.0 * z * z - 3.0);
        case 1: return 0.45704579946446573616 * x * (5.0 * z * z - 1.0);
        case 2: return 1.4453057213202770277 * z * (x * x - y * y);
        default: return 0.59004358992664351035 * x * (x * x - 3.0 * y * y);
    }
}

// The projector col at the plane wave miller of the k-point of rc: its form
// factor and Y_lm at k+G less the velocity of the column, times
// (-i)^l exp(-i (k+G).tau).
__device__ inline Complex projector_of(const int* miller, const detail::ReciprocalCell& rc,
                                       const detail::ProjectorColumn& col, const double* tables) {
    const double f0 = rc.k[0] + miller[0], f1 = rc.k[1] + miller[1],
                 f2 = rc.k[2] + miller[2];
    const double x = f0 * rc.b[0] + f1 * rc.b[3] + f2 * rc.b[6] - col.velocity[0];
    const double y = f0 * rc.b[1] + f1 * rc.b[4] + f2 * rc.b[7] - col.velocity[1];
    const double z = f0 * rc.b[2] + f1 * rc.b[5] + f2 * rc.b[8] - col.velocity[2];
    const double q = ::sqrt(x * x + y * y + z * z);
    // Lagrange polynomials of four points from the one at or below q
    const double s = q / rc.dq;
    int i0 = static_cast<int>(floor(s));
    if (i0 > rc.points - 4) i0 = rc.points - 4;
    const double p = s - i0, u = 1.0 - p, v = 2.0 - p, w = 3.0 - p;
    const double* t = tables + col.table + i0;
    const double radial = t[0] * u * v * w / 6.0 + t[1] * p * v * w / 2.0 -
                          t[2] * p * u * w / 2.0 + t[3] * p * u * v / 6.0;
    const double amplitude = radial * ylm(col.l, col.m, x, y, z);
    // exp(-i (k+G).tau) times (-i)^l
    const double phase = -detail::kTwoPi * (f0 * col.tau[0] + f1 * col.tau[1] + f2 * col.tau[2]);
    double re = cos(phase), im = sin(phase);
    for (int k = 0; k < col.l; ++k) {  // times -i
        const double old = re;
        re = im;
        im = -old;
    }
    return make_cuDoubleComplex(amplitude * re, amplitude * im);
}

// Its derivatives along k at a fixed phase, du/dq_d (-i)^l exp(-i q.tau), u = t(|q|)
// Y_lm(q) by duals: the derivative of the phase cancels between the projector
// and its conjugate in V_nl. At q = 0 those of the interpolated u along each d.
// The factors du and the phase, which is returned.
__device__ inline Complex projector_gradient_of(const int* miller, const detail::ReciprocalCell& rc,
                                                const detail::ProjectorColumn& col, const double* tables,
                                                double (&du)[3]) {
    const double f0 = rc.k[0] + miller[0], f1 = rc.k[1] + miller[1],
                 f2 = rc.k[2] + miller[2];
    const double q[3] = {f0 * rc.b[0] + f1 * rc.b[3] + f2 * rc.b[6] - col.velocity[0],
                         f0 * rc.b[1] + f1 * rc.b[4] + f2 * rc.b[7] - col.velocity[1],
                         f0 * rc.b[2] + f1 * rc.b[5] + f2 * rc.b[8] - col.velocity[2]};
    const double modulus = ::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]);
    const double* t = tables + col.table;
    du[0] = du[1] = du[2] = 0.0;
    if (modulus < 1e-12) {
        // u of odd l is odd along each line through q = 0, of even l even:
        // the derivative of the interpolation along d is its slope at the
        // first point times Y_lm(e_d), or zero
        if (col.l % 2 == 1) {
            const double slope = (-11.0 * t[0] + 18.0 * t[1] - 9.0 * t[2] + 2.0 * t[3]) / (6.0 * rc.dq);
            for (int d = 0; d < 3; ++d)
                du[d] = slope * ylm(col.l, col.m, d == 0 ? 1.0 : 0.0, d == 1 ? 1.0 : 0.0, d == 2 ? 1.0 : 0.0);
        }
    } else {
        using D = Dual<3>;
        const D x = D::input(q[0], 0), y = D::input(q[1], 1), z = D::input(q[2], 2);
        const D s = sqrt(x * x + y * y + z * z) / rc.dq;
        int i0 = static_cast<int>(floor(s.v));
        if (i0 > rc.points - 4) i0 = rc.points - 4;
        const D p = s - static_cast<double>(i0), uu = 1.0 - p, v = 2.0 - p, w = 3.0 - p;
        const D radial = t[i0] * uu * v * w / 6.0 + t[i0 + 1] * p * v * w / 2.0 -
                         t[i0 + 2] * p * uu * w / 2.0 + t[i0 + 3] * p * uu * v / 6.0;
        const D value = radial * ylm_of(col.l, col.m, x, y, z);
        for (int d = 0; d < 3; ++d) du[d] = value.d[d];
    }
    const double phase = -detail::kTwoPi * (f0 * col.tau[0] + f1 * col.tau[1] + f2 * col.tau[2]);
    double re = cos(phase), im = sin(phase);
    for (int k = 0; k < col.l; ++k) {
        const double old = re;
        re = im;
        im = -old;
    }
    return make_cuDoubleComplex(re, im);
}

}  // namespace mdapy::dft
