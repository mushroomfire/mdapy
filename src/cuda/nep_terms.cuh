// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The terms of NEP on the device that its energies and forces (nep.cu) and its
// swaps (nep_swaps.cu) share, as calculators/nep_terms.h on the processor.

#pragma once

#include "cuda/device.cuh"

namespace mdapy::cuda::nep {

// A distance r on the scale of the Chebyshev polynomials,
// x = 2 (r / rc - 1)^2 - 1, and the cosine cutoff fc, with their derivatives.
template <class Real>
struct Radial {
    Real x, dx, fc, fcp;

    __device__ __forceinline__ Radial(Real r, Real rc, Real inverse_rc) {
        const Real pi = Real(3.14159265358979323846);
        const Real part = r / rc;  // the inverse alone would shift every pair one way
        const Real u = part - Real(1);
        x = Real(2) * u * u - Real(1);
        dx = Real(4) * u * inverse_rc;
        Real sine, cosine;
        if constexpr (sizeof(Real) == 4) {
            sincospif(part, &sine, &cosine);
        } else {
            sincospi(part, &sine, &cosine);
        }
        fc = Real(0.5) * cosine + Real(0.5);
        fcp = Real(-0.5) * pi * inverse_rc * sine;
    }
};

// use(k, T_k(x), T'_k(x)) for k < count, from T_-1 = x and T'_-1 = 1 on.
template <class Real, class Use>
__device__ __forceinline__ void for_chebyshev(Real x, int count, Use&& use) {
    Real t0 = x, t1 = 1, d0 = 1, d1 = 0;
    for (int k = 0; k < count; ++k) {
        use(k, t1, d1);
        const Real t2 = Real(2) * x * t1 - t0;
        const Real d2 = Real(2) * t1 + Real(2) * x * d1 - d0;
        t0 = t1;
        t1 = t2;
        d0 = d1;
        d1 = d2;
    }
}

constexpr double factorial(int n) {
    double value = 1.0;
    for (int k = 2; k <= n; ++k) value *= k;
    return value;
}

constexpr double square_root(double x) {
    double value = 1.0;
    for (int k = 0; k < 100; ++k) value = 0.5 * (value + x / value);
    return value;
}

// NepModel::harmonics when compiled: the coefficient of z^k in the m-th
// derivative of the Legendre polynomial of degree l, scaled to the orthonormal
// real harmonics; zero where l - m - k is odd.
constexpr double harmonic_coefficient(int l, int m, int k) {
    const int power = k + m, i = (l - power) / 2;
    double value = factorial(2 * l - 2 * i) / (factorial(i) * factorial(l - i) * factorial(k));
    for (int b = 0; b < l; ++b) value *= 0.5;
    if (i % 2 == 1) value = -value;
    const double pi = 3.14159265358979323846;
    return value * square_root((m == 0 ? 1.0 : 2.0) * (2 * l + 1) / (4.0 * pi) *
                               factorial(l - m) / factorial(l + m));
}

// The powers of a unit vector u in its harmonics: the real and the imaginary
// part of (u_x + i u_y)^m, and u_z^k.
template <class Real, int L>
struct Powers {
    Real re[L + 1], im[L + 1], z[L + 1];

    __device__ __forceinline__ explicit Powers(const Real* u) {
        re[0] = 1;
        im[0] = 0;
        z[0] = 1;
#pragma unroll
        for (int m = 1; m <= L; ++m) {
            re[m] = re[m - 1] * u[0] - im[m - 1] * u[1];
            im[m] = re[m - 1] * u[1] + im[m - 1] * u[0];
            z[m] = z[m - 1] * u[2];
        }
    }
};

// The polynomial in u_z of the harmonics l, m, and its derivative with Slope.
template <class Real, int l, int m, bool Slope, int k = (l - m) % 2>
__device__ __forceinline__ void polynomial(const Real* z, Real& p, Real& dp) {
    if constexpr (k <= l - m) {
        constexpr Real c = static_cast<Real>(harmonic_coefficient(l, m, k));
        p += c * z[k];
        if constexpr (Slope && k > 0) {
            constexpr Real d = static_cast<Real>(k * harmonic_coefficient(l, m, k));
            dp += d * z[k - 1];
        }
        polynomial<Real, l, m, Slope, k + 2>(z, p, dp);
    }
}

// use(h, y_h) for the real spherical harmonics of the unit vector of the
// powers up to l_max <= L, as calculators/nep.cpp orders them, h known when
// compiled.
template <class Real, int L, int l = 1, int m = 0, class Use>
__device__ __forceinline__ void for_harmonics(int l_max, const Powers<Real, L>& u, Use&& use) {
    if constexpr (l <= L) {
        if (m == 0 && l > l_max) return;
        Real p = 0, none = 0;
        polynomial<Real, l, m, false>(u.z, p, none);
        if constexpr (m == 0) {
            use(l * l - 1, p);
        } else {
            use(l * l + 2 * m - 2, p * u.re[m]);
            use(l * l + 2 * m - 1, p * u.im[m]);
        }
        if constexpr (m < l) {
            for_harmonics<Real, L, l, m + 1>(l_max, u, use);
        } else {
            for_harmonics<Real, L, l + 1, 0>(l_max, u, use);
        }
    }
}

// The angular descriptors of one angular function from its sums of harmonics up
// to l_max <= L: keep(b, value) for those of each l, then the four-body and the
// five-body one, b from 0 on.
template <class Real, int L, class Keep>
__device__ __forceinline__ void for_invariants(int l_max, bool four_body, bool five_body,
                                               const Real* s, Keep&& keep) {
    const Real alpha = Real(0.11952286093343936);  // 1 / sqrt(70)
    const Real beta = Real(0.6210590034081188);    // 3 sqrt(210) / 70
    const Real five = Real(7.0 / 15.0);
    int first = 0;
#pragma unroll
    for (int l = 1; l <= L; ++l) {
        if (l <= l_max) {
            Real sum = 0;
#pragma unroll
            for (int h = 0; h < 2 * l + 1; ++h) sum += s[first + h] * s[first + h];
            keep(l - 1, sum);
        }
        first += 2 * l + 1;
    }
    if (four_body) {
        const Real* b = s + 3;
        keep(l_max, alpha * b[0] *
                            (Real(-2) * b[0] * b[0] - Real(3) * (b[1] * b[1] + b[2] * b[2]) +
                             Real(6) * (b[3] * b[3] + b[4] * b[4])) +
                        beta * (b[3] * (b[2] * b[2] - b[1] * b[1]) -
                                Real(2) * b[1] * b[2] * b[4]));
    }
    if (five_body) {
        const Real sum = s[0] * s[0] + s[1] * s[1] + s[2] * s[2];
        keep(l_max + 1, five * sum * sum);
    }
}

template <class Real>
__device__ inline void zbl_pair(const Real* row, Real r, Real& energy, Real& derivative) {
    const Real pi = Real(3.14159265358979323846);
    const Real inner = row[0], outer = row[1];
    Real s = 1, sp = 0;
    if (r >= outer) {
        energy = derivative = 0;
        return;
    }
    if (r >= inner) {
        const Real w = pi / (outer - inner);
        s = Real(0.5) * cos(w * (r - inner)) + Real(0.5);
        sp = Real(-0.5) * w * sin(w * (r - inner));
    }
    const Real x = r * row[3];
    Real phi = 0, phip = 0;
    for (int k = 0; k < 4; ++k) {
        const Real term = row[4 + 2 * k] * exp(-row[5 + 2 * k] * x);
        phi += term;
        phip -= row[5 + 2 * k] * term;
    }
    const Real v = row[2] * phi / r;
    const Real vp = row[2] * (phip * row[3] / r - phi / (r * r));
    energy = v * s;
    derivative = vp * s + v * sp;
}

template <class Real>
__device__ inline Real mean(const Real* a, int ti, int tj) {
    return Real(0.5) * (a[ti] + a[tj]);
}

// The coefficients c_k of f_0 = fc and f_k = (T_k + 1) fc / 2 as those of T_k fc:
// put(k, value) for k < polynomials.
template <class Put>
void chebyshev_series(const double* c, int stride, int polynomials, Put&& put) {
    double first = c[0];
    for (int k = 1; k < polynomials; ++k) {
        const double half = 0.5 * c[k * stride];
        first += half;
        put(k, half);
    }
    put(0, first);
}

}  // namespace mdapy::cuda::nep
