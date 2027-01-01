// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The loops of the orbital-free DFT as function objects of one point, wave or
// atom, i, that add what they give to sums: the backends run them, on the GPU
// (dft/orbital_free/orbital_free.cu) or on the processor. Spectra are those of
// a real transform, unnormalized, pairs (real, imaginary) of the half with
// m3 >= 0.

#pragma once

#include <cstddef>
#include <cstdint>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

#include "dft/orbital_free/pointwise.h"

namespace mdapy::dft::orbital_free {

struct Wave {
    double g[3], g2, weight;  // weight 2 of a wave that stands for itself and its opposite
    int index[3];             // on the box
    bool derivative;          // not a Nyquist wave
};

struct Grid {
    int n[3] = {0, 0, 0}, half = 0;  // half = n3 / 2 + 1
    double b[9] = {};                // the reciprocal vectors, rows, 2 pi included
    double volume = 0.0;
    std::size_t points = 0, spectrum = 0;

    MDAPY_HD Wave wave(std::size_t i) const {
        Wave w;
        const std::size_t j = i / static_cast<std::size_t>(half);
        w.index[2] = static_cast<int>(i % static_cast<std::size_t>(half));
        w.index[1] = static_cast<int>(j % static_cast<std::size_t>(n[1]));
        w.index[0] = static_cast<int>(j / static_cast<std::size_t>(n[1]));
        double m[3];
        w.derivative = true;
        for (int k = 0; k < 3; ++k) {
            m[k] = w.index[k] > n[k] / 2 ? w.index[k] - n[k] : w.index[k];
            if (2 * w.index[k] == n[k]) w.derivative = false;
        }
        // the half of Nyquist waves counts once: exp(i pi n1) is its own opposite
        w.weight = w.index[2] == 0 || 2 * w.index[2] == n[2] ? 1.0 : 2.0;
        w.g2 = 0.0;
        for (int k = 0; k < 3; ++k) {
            w.g[k] = m[0] * b[k] + m[1] * b[3 + k] + m[2] * b[6 + k];
            w.g2 += w.g[k] * w.g[k];
        }
        return w;
    }
};

constexpr int kFirst[6] = {0, 1, 2, 1, 0, 0}, kSecond[6] = {0, 1, 2, 2, 2, 1};  // xx, yy, zz, yz, xz, xy

// adds isotropic to the diagonal and factor g_a g_b to the six components
MDAPY_HD void add_strain(double* sum, const double g[3], double isotropic, double factor) {
    sum[0] += isotropic + factor * g[0] * g[0];
    sum[1] += isotropic + factor * g[1] * g[1];
    sum[2] += isotropic + factor * g[2] * g[2];
    sum[3] += factor * g[1] * g[2];
    sum[4] += factor * g[0] * g[2];
    sum[5] += factor * g[0] * g[1];
}

// ------------------------------------------------------------ the electrons

struct Square {  // out = phi^2
    const double* phi;
    double* out;
    MDAPY_HD void operator()(std::size_t i, double*) const { out[i] = phi[i] * phi[i]; }
};

struct HartreeStep {  // n(G) to the Hartree potential; sums the energy
    Grid grid;
    double* c;
    MDAPY_HD void operator()(std::size_t i, double* sum) const {
        const Wave w = grid.wave(i);
        const double scale = 1.0 / static_cast<double>(grid.points);
        const double k = i == 0 ? 0.0 : 4.0 * kPi / w.g2 * scale;
        sum[0] += w.weight * 0.5 * grid.volume * k * scale * (c[2 * i] * c[2 * i] + c[2 * i + 1] * c[2 * i + 1]);
        c[2 * i] *= k;
        c[2 * i + 1] *= k;
    }
};

struct GradientWave {  // i g_axis phi(G)
    Grid grid;
    const double* phi;
    double* out;
    int axis;
    MDAPY_HD void operator()(std::size_t i, double*) const {
        const Wave w = grid.wave(i);
        const double k = w.derivative ? w.g[axis] / static_cast<double>(grid.points) : 0.0;
        out[2 * i] = -k * phi[2 * i + 1];
        out[2 * i + 1] = k * phi[2 * i];
    }
};

// v += v_ext + the derivatives of the local terms by n at fixed grad phi,
// with sigma = 4 n |grad phi|^2; grad becomes 4 n f_sigma grad phi. Sums of a
// point: v_ext n, the kinetic energy, exchange and correlation, T df/dT
struct LocalStep {
    Local local;
    const double *phi, *external;
    double* v;
    double* grad[3];  // null without gradient terms
    MDAPY_HD void operator()(std::size_t i, double* sum) const {
        const double n = std::fmax(phi[i] * phi[i], kLeast);
        double g2 = 0.0;
        if (grad[0] != nullptr)
            for (int k = 0; k < 3; ++k) g2 += grad[k][i] * grad[k][i];
        const Density a = local.kinetic_part(n, 4.0 * n * g2), b = local.exchange_correlation(n, 4.0 * n * g2);
        const double by = 4.0 * (a.sigma + b.sigma);
        sum[0] += external[i] * phi[i] * phi[i];
        sum[1] += a.f;
        sum[2] += b.f;
        sum[3] += a.heat + b.heat;
        v[i] += external[i] + a.n + b.n + by * g2;
        if (grad[0] != nullptr)
            for (int k = 0; k < 3; ++k) grad[k][i] *= by * n;
    }
};

struct KineticStep {  // phi(G) to (weight / 2) g^2 phi(G); sums the energy
    Grid grid;
    double* c;
    double weight;
    MDAPY_HD void operator()(std::size_t i, double* sum) const {
        const Wave w = grid.wave(i);
        const double scale = 1.0 / static_cast<double>(grid.points), k = 0.5 * weight * w.g2 * scale;
        sum[0] += w.weight * grid.volume * k * scale * (c[2 * i] * c[2 * i] + c[2 * i + 1] * c[2 * i + 1]);
        c[2 * i] *= k;
        c[2 * i + 1] *= k;
    }
};

struct FluxStep {  // c -= i g_axis flux(G), minus the divergence
    Grid grid;
    const double* flux;
    double* c;
    int axis;
    MDAPY_HD void operator()(std::size_t i, double*) const {
        const Wave w = grid.wave(i);
        const double k = w.derivative ? w.g[axis] / static_cast<double>(grid.points) : 0.0;
        c[2 * i] += k * flux[2 * i + 1];
        c[2 * i + 1] -= k * flux[2 * i];
    }
};

struct PotentialStep {  // h += v phi; for the nonlocal term v becomes |phi|^(5/3); sums phi h
    const double* phi;
    double *v, *h;
    bool nonlocal;
    MDAPY_HD void operator()(std::size_t i, double* sum) const {
        h[i] += v[i] * phi[i];
        sum[0] += phi[i] * h[i];
        if (nonlocal) {
            const double third = std::cbrt(std::fabs(phi[i]));
            v[i] = third * third * third * third * third;
        }
    }
};

struct KernelStep {  // n^(5/6)(G) times the kernel of Wang and Teter; sums the energy
    Grid grid;
    const double* lindhard;
    double* c;
    MDAPY_HD void operator()(std::size_t i, double* sum) const {
        const double scale = 1.0 / static_cast<double>(grid.points), k = 0.8 * kThomasFermi * lindhard[i] * scale;
        const int m3 = static_cast<int>(i % static_cast<std::size_t>(grid.half));
        const double weight = m3 == 0 || 2 * m3 == grid.n[2] ? 1.0 : 2.0;
        sum[0] += weight * grid.volume * k * scale * (c[2 * i] * c[2 * i] + c[2 * i + 1] * c[2 * i + 1]);
        c[2 * i] *= k;
        c[2 * i + 1] *= k;
    }
};

struct NonlocalStep {  // h += (5/3) n^(-1/6) v phi; sums phi h
    const double *phi, *v;
    double* h;
    MDAPY_HD void operator()(std::size_t i, double* sum) const {
        const double third = std::cbrt(std::fabs(phi[i]));
        h[i] += (phi[i] < 0.0 ? -5.0 : 5.0) / 3.0 * third * third * v[i];
        sum[0] += phi[i] * h[i];
    }
};

// Extended Wang and Teter (Sun and Chen, arXiv:2507.08442): their kernel at the
// reference density n* = int n^(kappa + 1) / int n^kappa of the density itself,
// so that the potential has a term dE/dn* dn*/dn more
struct ExtendedMoments {  // sums n^(kappa + 1) and n^kappa
    const double* phi;
    MDAPY_HD void operator()(std::size_t i, double* sum) const {
        const double n = phi[i] * phi[i], power = std::pow(n, kExtended);
        sum[0] += n * power;
        sum[1] += power;
    }
};

struct ExtendedKernelStep {  // KernelStep at 2 kF; sums the energy and dE/d ln n*
    Grid grid;
    double diameter;
    double* c;
    MDAPY_HD void operator()(std::size_t i, double* sum) const {
        const Wave w = grid.wave(i);
        const double scale = 1.0 / static_cast<double>(grid.points), a = 0.8 * kThomasFermi * scale;
        double slope;
        const double k = a * lindhard(std::sqrt(w.g2) / diameter, &slope);
        const double square =
            w.weight * grid.volume * scale * (c[2 * i] * c[2 * i] + c[2 * i + 1] * c[2 * i + 1]);
        sum[0] += k * square;
        sum[1] -= a * slope / 3.0 * square;
        c[2 * i] *= k;
        c[2 * i + 1] *= k;
    }
};

struct ExtendedStep {  // NonlocalStep, and h += by ((kappa + 1) n - kappa n*) n^(kappa - 1) phi
    const double *phi, *v;
    double* h;
    double by, reference;
    MDAPY_HD void operator()(std::size_t i, double* sum) const {
        double unused = 0.0;  // phi h comes with the second term
        NonlocalStep{phi, v, h}(i, &unused);
        const double n = phi[i] * phi[i];
        if (n > 0.0)
            h[i] += by * ((kExtended + 1.0) * n - kExtended * reference) * std::pow(n, kExtended - 1.0) * phi[i];
        sum[0] += phi[i] * h[i];
    }
};

// The nonlocal term of Wang, Govind and Carter, expanded about n* in
// theta = n / n* - 1: the fields a (1, theta, theta^2 / 2) with a = n^alpha, and
// with b = n^beta, and the kernels between them. n is phi^2 with kEmpty n* added:
// the derivative of phi^(2 beta) has no bound at 0, and in a wide vacuum the
// minimization would stop short of its minimum. A slab of 9 layers changes by
// less than 1e-6 eV an atom.
constexpr double kEmpty = 1e-8;

struct CarterField {
    const double* phi;
    double* out;
    double reference, exponent;
    int order;
    MDAPY_HD void operator()(std::size_t i, double*) const {
        const double n = phi[i] * phi[i] + kEmpty * reference, theta = n / reference - 1.0;
        out[i] = std::pow(n, exponent) * (order == 0 ? 1.0 : order == 1 ? theta : 0.5 * theta * theta);
    }
};

struct CarterStep {  // the three spectra of one side times the kernels, for the other side
    Grid grid;
    const double *lindhard, *kernel;  // G; w and eta w' of each wave
    double* c[3];
    MDAPY_HD void operator()(std::size_t i, double*) const {
        const CarterKernels k(kernel[2 * i], kernel[2 * i + 1], lindhard[i]);
        const double scale = kThomasFermi / static_cast<double>(grid.points);
        for (int j = 0; j < 2; ++j) {
            const std::size_t at = 2 * i + static_cast<std::size_t>(j);
            const double x = scale * c[0][at], y = scale * c[1][at], z = scale * c[2][at];
            c[0][at] = k.k0 * x + k.k1 * y + k.k11 * z;
            c[1][at] = k.k1 * x + k.k12 * y;
            c[2][at] = k.k11 * x;
        }
    }
};

// h += phi v times the derivative of the field of an order by n; sums phi h and
// the energy, the field times v
struct CarterPotential {
    const double *phi, *v;
    double* h;
    double reference, exponent;
    int order;
    MDAPY_HD void operator()(std::size_t i, double* sum) const {
        const double n = phi[i] * phi[i] + kEmpty * reference, x = n / reference, theta = x - 1.0;
        const double power = std::pow(n, exponent);
        const double field = order == 0 ? 1.0 : order == 1 ? theta : 0.5 * theta * theta;
        const double slope = exponent * field + (order == 0 ? 0.0 : order == 1 ? x : theta * x);
        h[i] += phi[i] * power / n * slope * v[i];
        sum[0] += phi[i] * h[i];
        sum[1] += power * field * v[i];
    }
};

struct CarterWaves {  // w and eta w' of each wave
    Grid grid;
    CarterTable table;
    double diameter;  // 2 kF
    double* out;
    MDAPY_HD void operator()(std::size_t i, double*) const {
        out[2 * i] = table(i == 0 ? 0.0 : std::sqrt(grid.wave(i).g2) / diameter, out[2 * i + 1]);
    }
};

struct LindhardWaves {  // G(eta) of each wave
    Grid grid;
    double diameter;  // 2 kF
    double* out;
    MDAPY_HD void operator()(std::size_t i, double*) const {
        out[i] = i == 0 ? 0.0 : lindhard(std::sqrt(grid.wave(i).g2) / diameter);
    }
};

// ------------------------------------------------------------ the minimizer

struct Subtract {  // y -= a x
    const double* x;
    double* y;
    double a;
    MDAPY_HD void operator()(std::size_t i, double*) const { y[i] -= a * x[i]; }
};

// The inverse of the linear response of the uniform gas, 1 / (2 n0 (dmu/dn(q)
// + 4 pi / q^2)) with dmu/dn = pi^2 / kF / F(eta)
struct Response {
    Grid grid;
    const double* lindhard;
    double density, fermi, hot;
    MDAPY_HD double operator()(std::size_t i, double g2) const {
        if (i == 0) return 0.0;
        const double eta2 = g2 / (4.0 * fermi * fermi);
        return 0.5 / (density * (kPi * kPi / fermi * (lindhard[i] + 3.0 * eta2 + 1.0) + hot + 4.0 * kPi / g2));
    }
};

struct Precondition {
    Response response;
    double* c;
    MDAPY_HD void operator()(std::size_t i, double*) const {
        const double k = response(i, response.grid.wave(i).g2) / static_cast<double>(response.grid.points);
        c[2 * i] *= k;
        c[2 * i + 1] *= k;
    }
};

// The preconditioner that follows the density, for cells with vacuum: the inverse
// of D + 2 phi C phi, D the kinetic response of the uniform gas and C the Coulomb
// potential, by Woodbury's formula with the inverse M of g^2 / (8 pi) + n0 / D in
// place of the inverse of 1 / (2 C) + phi 1/D phi, in the form
//   (1 - S) 1/D (1 - S)^T + 1/D phi M (g^2 / 8 pi) M phi 1/D,  S = 1/D phi M phi,
// which is positive for any positive M
struct Screen {
    Response response;
    MDAPY_HD double kinetic(std::size_t i, double g2) const {  // 1 / D
        const double eta2 = g2 / (4.0 * response.fermi * response.fermi);
        return 0.5 / (response.density *
                      (kPi * kPi / response.fermi * (response.lindhard[i] + 3.0 * eta2 + 1.0) + response.hot));
    }
    MDAPY_HD double inner(std::size_t i, double g2) const {  // M
        return 1.0 / (g2 / (8.0 * kPi) + response.density * kinetic(i, g2));
    }
};

struct ScreenWaves {  // out = c / D
    Screen screen;
    const double* c;
    double* out;
    MDAPY_HD void operator()(std::size_t i, double*) const {
        const double k = screen.kinetic(i, screen.response.grid.wave(i).g2);
        out[2 * i] = k * c[2 * i];
        out[2 * i + 1] = k * c[2 * i + 1];
    }
};

struct ScreenInner {  // u and out: M u
    Screen screen;
    double *u, *out;
    MDAPY_HD void operator()(std::size_t i, double*) const {
        const double m = screen.inner(i, screen.response.grid.wave(i).g2);
        for (std::size_t k = 2 * i; k < 2 * i + 2; ++k) out[k] = u[k] = m * u[k];
    }
};

struct ScreenOuter {  // z = M (g^2 / (8 pi) u - z)
    Screen screen;
    const double* u;
    double* z;
    MDAPY_HD void operator()(std::size_t i, double*) const {
        const double g2 = screen.response.grid.wave(i).g2, m = screen.inner(i, g2);
        for (std::size_t k = 2 * i; k < 2 * i + 2; ++k) z[k] = m * (g2 / (8.0 * kPi) * u[k] - z[k]);
    }
};

struct Times {  // x = a phi x
    const double* phi;
    double* x;
    double a;
    MDAPY_HD void operator()(std::size_t i, double*) const { x[i] *= a * phi[i]; }
};

struct Estimate {  // sums <r|P|r>
    Response response;
    const double* c;
    MDAPY_HD void operator()(std::size_t i, double* sum) const {
        const Wave w = response.grid.wave(i);
        const double scale = 1.0 / static_cast<double>(response.grid.points);
        sum[0] += w.weight * response.grid.volume * scale * scale * response(i, w.g2) *
                  (c[2 * i] * c[2 * i] + c[2 * i + 1] * c[2 * i + 1]);
    }
};

struct Copy {
    const double* x;
    double* y;
    MDAPY_HD void operator()(std::size_t i, double*) const { y[i] = x[i]; }
};

struct AddHistory {  // q += a h; sums q next, the vector of the following step
    double* q;
    const float *h, *next;
    double a;
    MDAPY_HD void operator()(std::size_t i, double* sum) const {
        if (h != nullptr) q[i] += a * h[i];
        if (next != nullptr) sum[0] += q[i] * next[i];
    }
};

struct Direction {  // d = -(q - a phi); sums r d and d^2
    const double *phi, *r;
    double* d;
    double a;
    MDAPY_HD void operator()(std::size_t i, double* sum) const {
        d[i] = a * phi[i] - d[i];
        sum[0] += r[i] * d[i];
        sum[1] += d[i] * d[i];
    }
};

struct Rotate {  // (phi, u) by an angle, u first scaled; sums phi^2
    double *phi, *u;
    double scale, cosine, sine;
    MDAPY_HD void operator()(std::size_t i, double* sum) const {
        const double p = phi[i], q = scale * u[i];
        phi[i] = cosine * p + sine * q;
        u[i] = cosine * q - sine * p;
        sum[0] += phi[i] * phi[i];
    }
};

struct Product {  // sums x y
    const double *x, *y;
    MDAPY_HD void operator()(std::size_t i, double* sum) const { sum[0] += x[i] * y[i]; }
};

struct Negative {  // y = -x in single precision
    const double* x;
    float* y;
    MDAPY_HD void operator()(std::size_t i, double*) const { y[i] = static_cast<float>(-x[i]); }
};

// s = sine u, the step on the sphere at its end, and y, minus the residual at
// its start, becomes the change of the residual there; sums s y, s^2, y^2
struct Remember {
    const double *phi, *u, *r;
    float *s, *y;
    double sine, along;
    MDAPY_HD void operator()(std::size_t i, double* sum) const {
        const double a = sine * u[i], b = r[i] + y[i] + along * phi[i];
        s[i] = static_cast<float>(a);
        y[i] = static_cast<float>(b);
        sum[0] += static_cast<double>(s[i]) * y[i];
        sum[1] += static_cast<double>(s[i]) * s[i];
        sum[2] += static_cast<double>(y[i]) * y[i];
    }
};

struct Keep {  // the kept phi one place older
    const double* phi;
    float *last, *second, *third;
    MDAPY_HD void operator()(std::size_t i, double*) const {
        third[i] = second[i];
        second[i] = last[i];
        last[i] = static_cast<float>(phi[i]);
    }
};

struct Extrapolate {  // sums phi^2
    const float *last, *second, *third;
    double* phi;
    int order;
    MDAPY_HD void operator()(std::size_t i, double* sum) const {
        const double a = last[i], b = second[i], c = third[i];
        phi[i] = order == 3 ? 3.0 * (a - b) + c : order == 2 ? 2.0 * a - b : a;
        sum[0] += phi[i] * phi[i];
    }
};

struct Scale {
    double* x;
    double a;
    MDAPY_HD void operator()(std::size_t i, double*) const { x[i] *= a; }
};

struct Root {  // the square root of a density, at least that of floor; sums phi^2
    double* x;
    double floor;
    MDAPY_HD void operator()(std::size_t i, double* sum) const {
        const double n = std::fmax(x[i], floor);
        x[i] = std::sqrt(n);
        sum[0] += n;
    }
};

// ------------------------------------------------------------ the ions

// adds to a number that others add to at the same time; whole numbers, whose
// sum does not depend on the order
MDAPY_HD void add_to(std::int64_t* place, std::int64_t value) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    atomicAdd(reinterpret_cast<unsigned long long*>(place), static_cast<unsigned long long>(value));
#elif defined(_MSC_VER)
    _InterlockedExchangeAdd64(reinterpret_cast<volatile long long*>(place), value);
#else
    __atomic_fetch_add(place, value, __ATOMIC_RELAXED);
#endif
}

constexpr double kFixed = 36028797018963968.0;  // 2^55, of the charges as whole numbers

struct Spread {  // the ions of a species (-1 all), charges on the grid
    Grid grid;
    const double* fractional;
    const int* kinds;
    const double* charges;  // null: one each
    int species;
    std::int64_t* out;
    MDAPY_HD void operator()(std::size_t i, double*) const {
        if (species >= 0 && kinds[i] != species) return;
        double w[3][kOrder], slope[kOrder];
        int first[3];
        for (int k = 0; k < 3; ++k) {
            const double x = fractional[3 * i + k];
            first[k] = spline((x - std::floor(x)) * grid.n[k], w[k], slope) + grid.n[k] * kOrder;
        }
        const double charge = (charges == nullptr ? 1.0 : charges[i]) * kFixed;
        for (int a = 0; a < kOrder; ++a) {
            const std::size_t p = static_cast<std::size_t>((first[0] + a) % grid.n[0]) * grid.n[1];
            for (int b = 0; b < kOrder; ++b) {
                const std::size_t q = (p + (first[1] + b) % grid.n[1]) * grid.n[2];
                const double wab = charge * w[0][a] * w[1][b];
                for (int c = 0; c < kOrder; ++c)
                    add_to(out + q + (first[2] + c) % grid.n[2], static_cast<std::int64_t>(wab * w[2][c]));
            }
        }
    }
};

struct Whole {  // whole numbers to reals in their place
    std::int64_t* x;
    MDAPY_HD void operator()(std::size_t i, double*) const {
        const double value = static_cast<double>(x[i]) / kFixed;
        reinterpret_cast<double*>(x)[i] = value;
    }
};

struct Zero {
    double* x;
    MDAPY_HD void operator()(std::size_t i, double*) const { x[i] = 0.0; }
};

struct Splines {  // 1 over the transform of the B-spline, of the three axes in a row
    const double* inverse;
    int offset[3];
    MDAPY_HD double operator()(const Wave& w) const {
        return inverse[offset[0] + w.index[0]] * inverse[offset[1] + w.index[1]] * inverse[offset[2] + w.index[2]];
    }
};

struct StartWaves {  // the ions' charges to their electrons in Gaussians exp(-r^2 / 4)
    Grid grid;
    Splines splines;
    double* c;
    MDAPY_HD void operator()(std::size_t i, double*) const {
        const Wave w = grid.wave(i);
        const double k = splines(w) * std::exp(-w.g2) / grid.volume;
        c[2 * i] *= k;
        c[2 * i + 1] *= k;
    }
};

struct ExternalWaves {  // the ions of a species to their potential
    Grid grid;
    Splines splines;
    LocalTable table;
    double* c;
    MDAPY_HD void operator()(std::size_t i, double*) const {
        const Wave w = grid.wave(i);
        const double k = splines(w) * table(std::sqrt(w.g2)) / grid.volume;
        c[2 * i] *= k;
        c[2 * i + 1] *= k;
    }
};

struct Add {
    const double* x;
    double* y;
    MDAPY_HD void operator()(std::size_t i, double*) const { y[i] += x[i]; }
};

// The reciprocal part of Ewald's sum of the charges c: the energy and, by a
// homogeneous strain, its six derivatives
struct EwaldWaves {
    Grid grid;
    Splines splines;
    double split;  // eta
    const double* c;
    MDAPY_HD void operator()(std::size_t i, double* sum) const {
        if (i == 0) return;
        const Wave w = grid.wave(i);
        const double s = splines(w);
        const double e = w.weight * 2.0 * kPi / grid.volume * std::exp(-w.g2 / (4.0 * split)) / w.g2 * s * s *
                         (c[2 * i] * c[2 * i] + c[2 * i + 1] * c[2 * i + 1]);
        sum[0] += e;
        add_strain(sum + 1, w.g, -e, 2.0 * e * (0.25 / split + 1.0 / w.g2));
    }
};

// The potential on the ions of a species: of the electrons n(G) by its local
// potential and of the other ions by the reciprocal part of Ewald's sum
struct IonField {
    Grid grid;
    Splines splines;
    LocalTable table;
    double split;
    const double *density, *charges;
    double* out;
    MDAPY_HD void operator()(std::size_t i, double*) const {
        const Wave w = grid.wave(i);
        const double s = splines(w), a = s * table(std::sqrt(w.g2)) / static_cast<double>(grid.points);
        const double b = i == 0 ? 0.0
                                : table.charge * s * s * 4.0 * kPi / grid.volume *
                                      std::exp(-w.g2 / (4.0 * split)) / w.g2;
        for (int k = 0; k < 2; ++k) out[2 * i + k] = a * density[2 * i + k] + b * charges[2 * i + k];
    }
};

struct Gather {  // the forces of the field on the ions of a species
    Grid grid;
    const double* fractional;
    const int* kinds;
    int species;
    const double* field;
    double* forces;
    MDAPY_HD void operator()(std::size_t i, double*) const {
        if (kinds[i] != species) return;
        double w[3][kOrder], d[3][kOrder];
        int first[3];
        for (int k = 0; k < 3; ++k) {
            const double x = fractional[3 * i + k];
            first[k] = spline((x - std::floor(x)) * grid.n[k], w[k], d[k]) + grid.n[k] * kOrder;
        }
        double by[3] = {0.0, 0.0, 0.0};  // by the three grid coordinates
        for (int a = 0; a < kOrder; ++a) {
            const std::size_t p = static_cast<std::size_t>((first[0] + a) % grid.n[0]) * grid.n[1];
            for (int b = 0; b < kOrder; ++b) {
                const std::size_t q = (p + (first[1] + b) % grid.n[1]) * grid.n[2];
                double line = 0.0, along = 0.0;
                for (int c = 0; c < kOrder; ++c) {
                    const double f = field[q + (first[2] + c) % grid.n[2]];
                    line += w[2][c] * f;
                    along += d[2][c] * f;
                }
                by[0] += d[0][a] * w[1][b] * line;
                by[1] += w[0][a] * d[1][b] * line;
                by[2] += w[0][a] * w[1][b] * along;
            }
        }
        for (int k = 0; k < 3; ++k)
            for (int a = 0; a < 3; ++a) forces[3 * i + k] -= by[a] * grid.n[a] * grid.b[3 * a + k] / (2.0 * kPi);
    }
};

// Ewald's sum over the pairs within a radius, from cells of the atoms sorted
// by them: the force on each atom; sums the energy and its six derivatives
struct Pairs {
    double cell[9];
    int cells[3], reach[3];
    const int* starts;         // of each cell among the sorted atoms
    const double* fractional;  // sorted, in [0, 1)
    const double* charges;     // sorted
    const int* order;          // the atom of each
    double split, radius;
    double* forces;
    MDAPY_HD void operator()(std::size_t at, double* sum) const {
        const double* x = fractional + 3 * at;
        int own[3];
        for (int k = 0; k < 3; ++k) {
            own[k] = static_cast<int>(x[k] * cells[k]);
            if (own[k] >= cells[k]) own[k] = cells[k] - 1;
        }
        const double root = std::sqrt(split);
        double force[3] = {0.0, 0.0, 0.0};
        for (int a = own[0] - reach[0]; a <= own[0] + reach[0]; ++a)
            for (int b = own[1] - reach[1]; b <= own[1] + reach[1]; ++b)
                for (int c = own[2] - reach[2]; c <= own[2] + reach[2]; ++c) {
                    const int i[3] = {a, b, c};
                    int in[3], image[3];
                    for (int k = 0; k < 3; ++k) {
                        image[k] = i[k] >= 0 ? i[k] / cells[k] : -((cells[k] - 1 - i[k]) / cells[k]);
                        in[k] = i[k] - image[k] * cells[k];
                    }
                    const std::size_t box = (static_cast<std::size_t>(in[0]) * cells[1] + in[1]) * cells[2] + in[2];
                    for (int j = starts[box]; j < starts[box + 1]; ++j) {
                        double s[3], d[3];
                        for (int k = 0; k < 3; ++k) s[k] = x[k] - fractional[3 * j + k] - image[k];
                        for (int k = 0; k < 3; ++k) d[k] = s[0] * cell[k] + s[1] * cell[3 + k] + s[2] * cell[6 + k];
                        const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                        if (r2 >= radius * radius || r2 < 1e-16) continue;
                        const double r = std::sqrt(r2), z = charges[at] * charges[j];
                        const double e = z * std::erfc(root * r) / r;
                        const double k = (e + z * 2.0 * root / std::sqrt(kPi) * std::exp(-split * r2)) / r2;
                        sum[0] += 0.5 * e;
                        add_strain(sum + 1, d, 0.0, -0.5 * k);
                        for (int m = 0; m < 3; ++m) force[m] += k * d[m];
                    }
                }
        for (int m = 0; m < 3; ++m) forces[3 * static_cast<std::size_t>(order[at]) + m] += force[m];
    }
};

// ------------------------------------------------------------ the strain

struct GradientStrain {  // of the von Weizsaecker term
    Grid grid;
    const double* c;
    double weight;
    MDAPY_HD void operator()(std::size_t i, double* sum) const {
        const Wave w = grid.wave(i);
        const double scale = 1.0 / static_cast<double>(grid.points);
        add_strain(sum, w.g, 0.0, -weight * w.weight * grid.volume * scale * scale *
                                      (c[2 * i] * c[2 * i] + c[2 * i + 1] * c[2 * i + 1]));
    }
};

struct HartreeStrain {
    Grid grid;
    const double* c;
    MDAPY_HD void operator()(std::size_t i, double* sum) const {
        if (i == 0) return;
        const Wave w = grid.wave(i);
        const double scale = 1.0 / static_cast<double>(grid.points);
        const double e = w.weight * 2.0 * kPi / w.g2 * grid.volume * scale * scale *
                         (c[2 * i] * c[2 * i] + c[2 * i + 1] * c[2 * i + 1]);
        add_strain(sum, w.g, -e, 2.0 * e / w.g2);
    }
};

struct ExternalStrain {
    Grid grid;
    Splines splines;
    LocalTable table;
    const double *density, *ions;
    MDAPY_HD void operator()(std::size_t i, double* sum) const {
        const Wave w = grid.wave(i);
        double slope;
        const double v = table(std::sqrt(w.g2), &slope);
        const double x = w.weight * splines(w) / static_cast<double>(grid.points) *
                         (density[2 * i] * ions[2 * i] + density[2 * i + 1] * ions[2 * i + 1]);
        add_strain(sum, w.g, -x * v, i == 0 ? 0.0 : -x * slope / w.g2);
    }
};

struct KernelStrain {  // of Wang and Teter; follows: n0 goes as 1 / V, as N / V and the extended one do
    Grid grid;
    const double* c;
    double diameter;
    bool follows;
    MDAPY_HD void operator()(std::size_t i, double* sum) const {
        if (i == 0) return;
        const Wave w = grid.wave(i);
        double slope;
        const double scale = 1.0 / static_cast<double>(grid.points);
        const double k = lindhard(std::sqrt(w.g2) / diameter, &slope);
        const double x = 0.8 * kThomasFermi * w.weight * grid.volume * scale * scale *
                         (c[2 * i] * c[2 * i] + c[2 * i + 1] * c[2 * i + 1]);
        add_strain(sum, w.g, x * (-2.0 / 3.0 * k + (follows ? slope / 3.0 : 0.0)), -x * slope / w.g2);
    }
};

struct CarterStrain {  // of Wang, Govind and Carter; the spectra of both sides
    Grid grid;
    CarterTable table;
    const double *a[3], *b[3];
    double diameter;
    bool follows;
    MDAPY_HD void operator()(std::size_t i, double* sum) const {
        if (i == 0) return;
        const Wave w = grid.wave(i);
        const double eta = std::sqrt(w.g2) / diameter;
        double d, g_slope;
        const double value = table(eta, d), g = lindhard(eta, &g_slope);
        const CarterKernels k(value, d, g), s = CarterKernels::slopes(value, d, g, g_slope);
        double p[3][3];  // the products of the fields
        for (int m = 0; m < 3; ++m)
            for (int n = 0; n < 3; ++n) p[m][n] = a[m][2 * i] * b[n][2 * i] + a[m][2 * i + 1] * b[n][2 * i + 1];
        const double scale = 1.0 / static_cast<double>(grid.points);
        const double x = kThomasFermi * w.weight * grid.volume * scale * scale;
        const double one = p[0][1] + p[1][0], two = p[0][2] + p[2][0];
        const double total = k.k0 * p[0][0] + k.k1 * one + k.k11 * two + k.k12 * p[1][1];
        const double slope = s.k0 * p[0][0] + s.k1 * one + s.k11 * two + s.k12 * p[1][1];
        double whole = -2.0 / 3.0 * total;
        if (follows) {
            whole += slope / 3.0;
        } else {
            // n* does not go with the cell, so that theta changes: d theta = -(1 + theta) d ln V, of
            // the fields -(f0 + f1) and -(f1 + 2 f2)
            const double by_one = 2.0 * p[0][0] + one, by_two = one + 2.0 * two;
            const double cross = one + 2.0 * p[1][1];
            whole -= k.k1 * by_one + k.k11 * by_two + k.k12 * cross;
        }
        add_strain(sum, w.g, x * whole, -x * slope / w.g2);
    }
};

struct LocalStrain {  // of the local and semilocal terms
    Local local;
    const double* phi;
    const double* grad[3];
    MDAPY_HD void operator()(std::size_t i, double* sum) const {
        const double n = std::fmax(phi[i] * phi[i], kLeast);
        double g[3] = {0.0, 0.0, 0.0};
        if (grad[0] != nullptr)
            for (int k = 0; k < 3; ++k) g[k] = grad[k][i];
        const double sigma = 4.0 * n * (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
        const Density a = local.kinetic_part(n, sigma), b = local.exchange_correlation(n, sigma);
        const double by = a.sigma + b.sigma;
        add_strain(sum, g, a.f + b.f - n * (a.n + b.n) - 2.0 * sigma * by, -8.0 * n * by);
    }
};

struct FiveSixths {  // |phi|^(5/3)
    const double* phi;
    double* out;
    MDAPY_HD void operator()(std::size_t i, double*) const {
        const double third = std::cbrt(std::fabs(phi[i]));
        out[i] = third * third * third * third * third;
    }
};

}  // namespace mdapy::dft::orbital_free
