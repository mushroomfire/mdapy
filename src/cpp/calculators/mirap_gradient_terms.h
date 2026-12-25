// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The terms of a local MIRAP model for its training, over a number type Num:
// Real, or Jet<Real, N>, a number with its derivatives by N variables. One
// source for the processor and the GPU. The energy and its reverse pass are
// written once; run on Jet<Real, 1>, along a direction of the atoms, the
// reverse pass gives the second derivatives that the gradient of a loss of
// forces needs (mirap_gradient.h).

#pragma once

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define MDAPY_HD __host__ __device__
#else
#define MDAPY_HD
#endif

namespace mdapy::calculators::training {

constexpr double kPi = 3.14159265358979323846;
constexpr int kMaxL = 6;
constexpr int kMaxBasis = 16;
constexpr int kMaxLayers = 4;

// value v and derivatives d
template <class Real, int N>
struct Jet {
    Real v, d[N];
    Jet() = default;
    MDAPY_HD Jet(Real value) : v(value) {  // NOLINT: a constant
        for (int k = 0; k < N; ++k) d[k] = 0;
    }
};

template <class Num>
struct Scalar {
    using type = Num;
};
template <class R, int N>
struct Scalar<Jet<R, N>> {
    using type = R;
};
template <class Num>
using real_of = typename Scalar<Num>::type;

template <class R, int N>
MDAPY_HD inline Jet<R, N> chain(R value, R slope, const Jet<R, N>& x) {
    Jet<R, N> y;
    y.v = value;
    for (int k = 0; k < N; ++k) y.d[k] = slope * x.d[k];
    return y;
}

template <class R, int N>
MDAPY_HD inline Jet<R, N> operator+(Jet<R, N> a, const Jet<R, N>& b) {
    a.v += b.v;
    for (int k = 0; k < N; ++k) a.d[k] += b.d[k];
    return a;
}
template <class R, int N>
MDAPY_HD inline Jet<R, N> operator-(Jet<R, N> a, const Jet<R, N>& b) {
    a.v -= b.v;
    for (int k = 0; k < N; ++k) a.d[k] -= b.d[k];
    return a;
}
template <class R, int N>
MDAPY_HD inline Jet<R, N> operator*(const Jet<R, N>& a, const Jet<R, N>& b) {
    Jet<R, N> y;
    y.v = a.v * b.v;
    for (int k = 0; k < N; ++k) y.d[k] = a.d[k] * b.v + a.v * b.d[k];
    return y;
}
template <class R, int N>
MDAPY_HD inline Jet<R, N> operator+(Jet<R, N> a, real_of<Jet<R, N>> b) {
    a.v += b;
    return a;
}
template <class R, int N>
MDAPY_HD inline Jet<R, N> operator-(Jet<R, N> a, real_of<Jet<R, N>> b) {
    a.v -= b;
    return a;
}
template <class R, int N>
MDAPY_HD inline Jet<R, N> operator*(const Jet<R, N>& a, real_of<Jet<R, N>> b) {
    return chain(a.v * b, b, a);
}

template <class R, int N>
MDAPY_HD inline R value_of(const Jet<R, N>& x) {
    return x.v;
}
MDAPY_HD inline double value_of(double x) { return x; }
MDAPY_HD inline float value_of(float x) { return x; }

MDAPY_HD inline double root(double x) { return ::sqrt(x); }
MDAPY_HD inline float root(float x) { return ::sqrtf(x); }
MDAPY_HD inline double exponential(double x) { return ::exp(x); }
MDAPY_HD inline float exponential(float x) { return ::expf(x); }
MDAPY_HD inline double sine(double x) { return ::sin(x); }
MDAPY_HD inline float sine(float x) { return ::sinf(x); }
MDAPY_HD inline double cosine(double x) { return ::cos(x); }
MDAPY_HD inline float cosine(float x) { return ::cosf(x); }
MDAPY_HD inline double inverse(double x) { return 1.0 / x; }
MDAPY_HD inline float inverse(float x) { return 1.0f / x; }
// the logistic function, its derivative s (1 - s) finite for every x
MDAPY_HD inline double sigmoid(double x) { return 1.0 / (1.0 + ::exp(-x)); }
MDAPY_HD inline float sigmoid(float x) { return 1.0f / (1.0f + ::expf(-x)); }

template <class R, int N>
MDAPY_HD inline Jet<R, N> root(const Jet<R, N>& x) {
    const R s = root(x.v);
    return chain(s, R(0.5) / s, x);
}
template <class R, int N>
MDAPY_HD inline Jet<R, N> exponential(const Jet<R, N>& x) {
    const R e = exponential(x.v);
    return chain(e, e, x);
}
template <class R, int N>
MDAPY_HD inline Jet<R, N> cosine(const Jet<R, N>& x) {
    return chain(cosine(x.v), -sine(x.v), x);
}
template <class R, int N>
MDAPY_HD inline Jet<R, N> inverse(const Jet<R, N>& x) {
    const R y = R(1) / x.v;
    return chain(y, -y * y, x);
}
template <class R, int N>
MDAPY_HD inline Jet<R, N> sigmoid(const Jet<R, N>& x) {
    const R s = sigmoid(x.v);
    return chain(s, s * (R(1) - s), x);
}

template <class Num>
MDAPY_HD inline Num silu(const Num& x) {
    return x * sigmoid(x);
}
template <class Num>
MDAPY_HD inline Num silu_slope(const Num& x) {
    const Num s = sigmoid(x);
    return s + x * s * (s * real_of<Num>(-1) + real_of<Num>(1));
}

// chi = (cos(pi r / rc) + 1) / 2, r < rc
template <class Num>
MDAPY_HD inline Num envelope(const Num& r, real_of<Num> rc) {
    using R = real_of<Num>;
    return cosine(r * (R(kPi) / rc)) * R(0.5) + R(0.5);
}

// a function of x by its value and its slope
MDAPY_HD inline double chained(double value, double, double) { return value; }
MDAPY_HD inline float chained(float value, float, float) { return value; }
template <class R, int N>
MDAPY_HD inline Jet<R, N> chained(R value, R slope, const Jet<R, N>& x) {
    return chain(value, slope, x);
}

// The ZBL takeover: the distance that the radial functions of a pair see, r from
// r_out of its window (r_in, r_out) on, and below it r_out - w q(t), q = t - t^3 +
// t^4 / 2, t = min((r_out - r) / w, 1), w = (r_out - r_in) / 2. It is never below r.
template <class Num>
MDAPY_HD inline Num effective(const Num& r, const real_of<Num>* window) {
    using R = real_of<Num>;
    const R x = value_of(r), high = window[1];
    if (x >= high) return r;
    const R w = R(0.5) * (high - window[0]), t = (high - x) / w;
    if (t >= R(1)) return Num(high - R(0.5) * w);
    const R t2 = t * t;
    return chained(high - w * (t - t2 * (t - R(0.5) * t2)), R(1) - t2 * (R(3) - R(2) * t), r);
}

// f_k = (T_k(2 (r / rc - 1)^2 - 1) + 1) / 2, k < count
template <class Num>
MDAPY_HD inline void radial_functions(const Num& r, real_of<Num> rc, int count, Num* f) {
    using R = real_of<Num>;
    const Num t = r * (R(1) / rc) - R(1);
    const Num y = t * t * R(2) - R(1);
    Num previous(R(1)), current = y;
    f[0] = Num(R(1));
    if (count > 1) f[1] = (y + R(1)) * R(0.5);
    for (int k = 2; k < count; ++k) {
        const Num next = y * current * R(2) - previous;
        f[k] = (next + R(1)) * R(0.5);
        previous = current;
        current = next;
    }
}

// The real harmonics of a unit vector, Schmidt semi-normalized, Y_lm at
// l^2 + l + m, l <= l_max.
template <class Num>
MDAPY_HD inline void harmonics(const Num& x, const Num& y, const Num& z, int l_max, Num* out) {
    using R = real_of<Num>;
    Num c(R(1)), s(R(0));  // of (x + i y)^m
    R first = 1;           // (2m - 1)!!
    for (int m = 0; m <= l_max; ++m) {
        if (m > 0) {
            const Num next = x * c - y * s;
            s = x * s + y * c;
            c = next;
            first *= R(2 * m - 1);
        }
        Num before(R(0)), last(first);
        R ratio = m == 0 ? R(1) : R(2);  // (2 - delta_m0) (l - m)! / (l + m)!
        for (int k = 1; k <= 2 * m; ++k) ratio /= R(k);
        for (int l = m; l <= l_max; ++l) {
            if (l > m) {
                const Num q =
                    (z * last * R(2 * l - 1) - before * R(l + m - 1)) * (R(1) / R(l - m));
                before = last;
                last = q;
                ratio *= R(l - m) / R(l + m);
            }
            const Num q = last * root(ratio);
            out[l * l + l + m] = q * c;
            if (m > 0) out[l * l + l - m] = q * s;
        }
    }
}

// The ZBL energy of a pair at r under its outer radius; z the constants of
// the pair: k_e Z_a Z_b, 1 / screening length, inner and outer radius.
template <class Num>
MDAPY_HD inline Num zbl_energy(const Num& r, const real_of<Num>* z) {
    using R = real_of<Num>;
    const Num x = r * z[1];
    const Num phi = exponential(x * R(-3.1998)) * R(0.18175) +
                    exponential(x * R(-0.94229)) * R(0.50986) +
                    exponential(x * R(-0.4029)) * R(0.28022) +
                    exponential(x * R(-0.20162)) * R(0.02817);
    const Num e = phi * inverse(r) * z[0];
    if (value_of(r) <= z[2]) return e;
    return e * (cosine((r - z[2]) * (R(kPi) / (z[3] - z[2]))) * R(0.5) + R(0.5));
}

}  // namespace mdapy::calculators::training
