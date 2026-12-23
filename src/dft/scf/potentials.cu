// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "dft/scf/potentials.h"

#include "dft/core/sums.cuh"

#include <algorithm>

#include <cmath>
#include <stdexcept>

namespace mdapy::dft {

namespace {

constexpr int kThreads = 256;
constexpr double kPi = 3.14159265358979323846264338327950288;

unsigned blocks(std::size_t work) {
    return static_cast<unsigned>((work + kThreads - 1) / kThreads);
}

void launched(const char* what) { check_cuda(cudaGetLastError(), what); }

__global__ void to_complex(std::size_t n, const double* in, Complex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i < n) out[i] = make_cuDoubleComplex(in[i], 0.0);
}

__global__ void real_part(std::size_t n, const Complex* in, double* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i < n) out[i] = in[i].x;
}

// i G_j c(G) of count functions on the sphere
__global__ void times_ig(std::size_t n, int j, const double* g, const Complex* in, Complex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    const double gj = g[3 * i + j];
    out[i] = make_cuDoubleComplex(-gj * in[i].y, gj * in[i].x);
}

// the sum over j of i G_j h_j(G), the components of the three h_j one after the other
__global__ void divergence_kernel(std::size_t n, const double* g, const Complex* h, Complex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    double re = 0.0, im = 0.0;
    for (int j = 0; j < 3; ++j) {
        const Complex c = h[static_cast<std::size_t>(j) * n + i];
        re -= g[3 * i + j] * c.y;
        im += g[3 * i + j] * c.x;
    }
    out[i] = make_cuDoubleComplex(re, im);
}

// V_H(G) = 4 pi rho(G) / G^2, zero at G = 0, and the sum of 4 pi |rho(G)|^2 / G^2
// of each block (energy[block], added by ordered_sums)
__global__ void hartree_kernel(std::size_t n, const double* g, const Complex* rho, Complex* v,
                               double* energy) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    double e = 0.0;
    if (i < n) {
        const double g2 = g[3 * i] * g[3 * i] + g[3 * i + 1] * g[3 * i + 1] + g[3 * i + 2] * g[3 * i + 2];
        if (g2 > 1e-12) {
            const double f = 4.0 * kPi / g2;
            v[i] = make_cuDoubleComplex(f * rho[i].x, f * rho[i].y);
            e = f * (rho[i].x * rho[i].x + rho[i].y * rho[i].y);
        } else {
            v[i] = make_cuDoubleComplex(0.0, 0.0);
        }
    }
    // the sum of the block
    __shared__ double partial[kThreads];
    partial[threadIdx.x] = e;
    MDAPY_SYNC_BLOCK();
    for (int s = kThreads / 2; s > 0; s >>= 1) {
        if (static_cast<int>(threadIdx.x) < s) partial[threadIdx.x] += partial[threadIdx.x + s];
        MDAPY_SYNC_BLOCK();
    }
    if (threadIdx.x == 0) energy[blockIdx.x] = partial[0];
}

// i (q + G)_j c(G) on the sphere
__global__ void times_iqg(std::size_t n, int j, double qj, const double* g, const Complex* in, Complex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    const double gj = g[3 * i + j] + qj;
    out[i] = make_cuDoubleComplex(-gj * in[i].y, gj * in[i].x);
}

// v(G) = 4 pi rho(G) / |q+G|^2, zero where q + G = 0
__global__ void hartree_q_kernel(std::size_t n, double qx, double qy, double qz, const double* g, const Complex* rho,
                                 Complex* v) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    const double x = g[3 * i] + qx, y = g[3 * i + 1] + qy, z = g[3 * i + 2] + qz;
    const double g2 = x * x + y * y + z * z;
    const double f = g2 > 1e-12 ? 4.0 * kPi / g2 : 0.0;
    v[i] = make_cuDoubleComplex(f * rho[i].x, f * rho[i].y);
}

// v(G) -= sum_j i (q + G)_j h_j(G), the components of the three h_j one after the other
__global__ void subtract_divergence_q(std::size_t n, double qx, double qy, double qz, const double* g,
                                      const Complex* h, Complex* v) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    const double k[3] = {g[3 * i] + qx, g[3 * i + 1] + qy, g[3 * i + 2] + qz};
    double re = 0.0, im = 0.0;
    for (int j = 0; j < 3; ++j) {
        const Complex c = h[static_cast<std::size_t>(j) * n + i];
        re -= k[j] * c.y;
        im += k[j] * c.x;
    }
    v[i] = make_cuDoubleComplex(v[i].x - re, v[i].y - im);
}

// out = a + b (b null: a) of complex values
__global__ void complex_sum(std::size_t n, const Complex* a, const Complex* b, Complex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    out[i] = b == nullptr ? a[i] : make_cuDoubleComplex(a[i].x + b[i].x, a[i].y + b[i].y);
}

// the real (part 0) or imaginary (1) part of a change of the density and of
// its gradients (3, points; null without) as the changes of two equal spins:
// drho (2 a point) and dgrads (spin, component, point)
__global__ void part_changes(std::size_t points, int part, const Complex* total, const Complex* grads, double* drho,
                             double* dgrads) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= points) return;
    const double t = 0.5 * (part == 0 ? total[i].x : total[i].y);
    drho[2 * i] = drho[2 * i + 1] = t;
    if (grads == nullptr) return;
    for (int j = 0; j < 3; ++j) {
        const Complex c = grads[static_cast<std::size_t>(j) * points + i];
        const double x = 0.5 * (part == 0 ? c.x : c.y);
        dgrads[static_cast<std::size_t>(j) * points + i] = x;
        dgrads[static_cast<std::size_t>(3 + j) * points + i] = x;
    }
}

// the real (part 0) or imaginary (1) part of out from count reals a point,
// in[stride i + offset] of point i with stride > 0, in[i] of value i without
__global__ void set_part(std::size_t n, int part, int stride, int offset, const double* in, Complex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    const double x = stride > 0 ? in[static_cast<std::size_t>(stride) * i + static_cast<std::size_t>(offset)] : in[i];
    if (part == 0)
        out[i].x = x;
    else
        out[i].y = x;
}

// the sum of a[i] b[i], or of a[i] when b is null, of each block (sum[block])
__global__ void dot_kernel(std::size_t n, const double* a, const double* b, double* sum) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    double value = 0.0;
    if (i < n) value = b == nullptr ? a[i] : a[i] * b[i];
    __shared__ double partial[kThreads];
    partial[threadIdx.x] = value;
    MDAPY_SYNC_BLOCK();
    for (int s = kThreads / 2; s > 0; s >>= 1) {
        if (static_cast<int>(threadIdx.x) < s) partial[threadIdx.x] += partial[threadIdx.x + s];
        MDAPY_SYNC_BLOCK();
    }
    if (threadIdx.x == 0) sum[blockIdx.x] = partial[0];
}

// the spin densities with half the core each, interleaved as the functionals take them
__global__ void spin_densities(std::size_t points, int spins, const double* rho, const double* core,
                               double* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= points) return;
    const double c = core == nullptr ? 0.0 : 0.5 * core[i];
    if (spins == 1) {
        out[2 * i] = out[2 * i + 1] = 0.5 * rho[i] + c;
    } else {
        out[2 * i] = rho[i] + c;
        out[2 * i + 1] = rho[points + i] + c;
    }
}

// the kinetic energy densities of the spins with half the core's each,
// interleaved: halves of tau without spin
__global__ void spin_taus(std::size_t points, int spins, const double* tau, const double* core, double* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= points) return;
    const double c = core == nullptr ? 0.0 : 0.5 * core[i];
    if (spins == 1) {
        out[2 * i] = out[2 * i + 1] = 0.5 * tau[i] + c;
    } else {
        out[2 * i] = tau[i] + c;
        out[2 * i + 1] = tau[points + i] + c;
    }
}

// V_tau of a spin from the interleaved derivatives
__global__ void tau_potential(std::size_t points, int spin, const double* vt, double* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= points) return;
    out[i] = vt[2 * i + spin];
}

// out = a + b, count components
__global__ void add_components(std::size_t count, const Complex* a, const Complex* b, Complex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i < count) out[i] = make_cuDoubleComplex(a[i].x + b[i].x, a[i].y + b[i].y);
}

// the spin densities interleaved (2 per point) apart, (spin, point)
__global__ void apart_kernel(std::size_t points, const double* interleaved, double* apart) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= points) return;
    apart[i] = interleaved[2 * i];
    apart[points + i] = interleaved[2 * i + 1];
}

// sigma of the gradients, grads (spin, component, point)
__global__ void sigma_kernel(std::size_t points, const double* grads, double* sigma) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= points) return;
    double uu = 0.0, ud = 0.0, dd = 0.0;
    for (int j = 0; j < 3; ++j) {
        const double a = grads[static_cast<std::size_t>(j) * points + i];
        const double b = grads[static_cast<std::size_t>(3 + j) * points + i];
        uu += a * a;
        ud += a * b;
        dd += b * b;
    }
    sigma[3 * i] = uu;
    sigma[3 * i + 1] = ud;
    sigma[3 * i + 2] = dd;
}

// h_s = 2 vs_ss grad n_s + vs_ud grad n_other, (component, point) of spin s
__global__ void flux_kernel(std::size_t points, int spin, const double* grads, const double* vs,
                            double* h) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= points) return;
    const double same = vs[3 * i + (spin == 0 ? 0 : 2)], cross = vs[3 * i + 1];
    const int other = 1 - spin;
    for (int j = 0; j < 3; ++j)
        h[static_cast<std::size_t>(j) * points + i] =
            2.0 * same * grads[static_cast<std::size_t>(3 * spin + j) * points + i] +
            cross * grads[static_cast<std::size_t>(3 * other + j) * points + i];
}

// hxc_s = V_H + vrho_s - div h_s (div null for LDA)
__global__ void combine_kernel(std::size_t points, int spin, const double* hartree, const double* v,
                               const double* divergence, double* hxc) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= points) return;
    hxc[i] = hartree[i] + v[2 * i + spin] - (divergence == nullptr ? 0.0 : divergence[i]);
}

// the changes of the spin densities interleaved: halves of the change without spin
__global__ void change_densities(std::size_t points, int spins, const double* drho, double* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= points) return;
    if (spins == 1) {
        out[2 * i] = out[2 * i + 1] = 0.5 * drho[i];
    } else {
        out[2 * i] = drho[i];
        out[2 * i + 1] = drho[points + i];
    }
}

// the change of sigma (uu ud dd) by changes dgrads of the gradients grads
__global__ void sigma_change(std::size_t points, const double* grads, const double* dgrads, double* dsigma) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= points) return;
    double uu = 0.0, ud = 0.0, dd = 0.0;
    for (int j = 0; j < 3; ++j) {
        const std::size_t u = static_cast<std::size_t>(j) * points + i, d = static_cast<std::size_t>(3 + j) * points + i;
        uu += 2.0 * grads[u] * dgrads[u];
        ud += grads[u] * dgrads[d] + dgrads[u] * grads[d];
        dd += 2.0 * grads[d] * dgrads[d];
    }
    dsigma[3 * i] = uu;
    dsigma[3 * i + 1] = ud;
    dsigma[3 * i + 2] = dd;
}

// Whether the density n is flat where the functionals drop a gradient
// correction: with two spins where sigma uu or dd <= 1e-20 or that of the
// whole density, uu + 2 ud + dd, <= 2e-12 (twice the threshold); without spin
// where that of the whole density <= 1e-10. Only where that threshold is
// below 1e-3 n^(8/3), the scale of sigma: not in a vacuum, where a small
// sigma is no flat density. whole tells whether the whole density is flat
__device__ inline bool flat_point(bool polarized, double n, double uu, double ud, double dd, bool* whole) {
    *whole = false;
    if ((polarized ? 1e-12 : 1e-10) > 1e-3 * ::pow(n, 8.0 / 3.0)) return false;
    *whole = uu + 2.0 * ud + dd <= (polarized ? 2e-12 : 1e-10);
    return *whole || (polarized && (uu <= 1e-20 || dd <= 1e-20));
}

// the step of each point, 1e-4 of the smallest ratio of an input to its
// change (1 where nothing changes), and the inputs moved by sign times it;
// sigma stays where the density is flat (flat_point: it and its change may
// be zero but for the rounding, and their ratio nothing)
__global__ void shift_inputs(std::size_t points, bool polarized, const double* rho, const double* sigma,
                             const double* drho, const double* dsigma, double sign, double* steps, double* rho_out,
                             double* sigma_out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= points) return;
    bool whole = false;
    const bool flat = flat_point(polarized, ::fabs(rho[2 * i]) + ::fabs(rho[2 * i + 1]), sigma[3 * i],
                                 sigma[3 * i + 1], sigma[3 * i + 2], &whole);
    double ratio = 1e300;
    for (int s = 0; s < 2; ++s) {
        const double d = ::fabs(drho[2 * i + s]);
        if (d > 0.0) ratio = ::fmin(ratio, ::fabs(rho[2 * i + s]) / d);
    }
    // sigma_ud may change sign: its scale that of the two others
    const double scale = ::sqrt(::fabs(sigma[3 * i]) * ::fabs(sigma[3 * i + 2]));
    for (int c = 0; c < 3 && !flat; ++c) {
        const double d = ::fabs(dsigma[3 * i + c]);
        if (d > 0.0) ratio = ::fmin(ratio, (c == 1 ? scale + ::fabs(sigma[3 * i + 1]) : ::fabs(sigma[3 * i + c])) / d);
    }
    const double t = ratio < 1e299 ? 1e-4 * ratio : 1.0;
    steps[i] = t;
    for (int s = 0; s < 2; ++s) rho_out[2 * i + s] = rho[2 * i + s] + sign * t * drho[2 * i + s];
    for (int c = 0; c < 3; ++c) sigma_out[3 * i + c] = sigma[3 * i + c] + (flat ? 0.0 : sign * t * dsigma[3 * i + c]);
}

// Without spin, the inputs moved for the derivatives of v and vs by the
// density (direction 0: each spin density by sign h, h = 1e-5 of it) or by
// sigma (direction 1: each of its three by h = 1e-5 of sigma and of n^(8/3),
// its scale where the gradient is small, and no more than half of what sigma
// of the whole density leaves above 1e-10, below which the functionals drop
// their gradient corrections and vs jumps; not at all where it is <= 2e-10);
// the same step to both sides; steps is half the distance between them
__global__ void move_inputs(std::size_t points, int direction, double sign, const double* rho, const double* sigma,
                            double* steps, double* rho_out, double* sigma_out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= points) return;
    const double least = ::fmin(::fabs(rho[2 * i]), ::fabs(rho[2 * i + 1]));
    double up = 0.0, down = 0.0;  // of the densities, or of sigma
    if (direction == 0) {
        up = down = 1e-5 * least;
    } else {
        const double whole = sigma[3 * i] + 2.0 * sigma[3 * i + 1] + sigma[3 * i + 2];
        if (whole > 2e-10) {
            const double scale = ::sqrt(::fabs(sigma[3 * i]) * ::fabs(sigma[3 * i + 2])) + ::pow(least, 8.0 / 3.0);
            up = down = ::fmin(1e-5 * scale, 0.125 * (whole - 1e-10));
        }
    }
    steps[i] = 0.5 * (up + down);
    const double moved = sign > 0.0 ? up : -down;
    for (int s = 0; s < 2; ++s) rho_out[2 * i + s] = rho[2 * i + s] + (direction == 0 ? moved : 0.0);
    for (int c = 0; c < 3; ++c) sigma_out[3 * i + c] = sigma[3 * i + c] + (direction == 1 ? moved : 0.0);
}

// With two spins, the inputs moved along one of the five: direction 0 or 1 the
// density of that spin by sign h, h = 1e-5 of it; 2, 3 or 4 sigma uu, ud or
// dd by h = 1e-5 of the larger of sigma uu and dd and of n^(8/3), and no more
// than half of what sigma uu, dd and that of the whole density, uu + 2 ud +
// dd, leave (at zero the functionals drop their gradient corrections, and vs
// jumps), the same step to both sides, and not at all where the whole
// density is that flat already (sigma <= 2e-12); steps is half the distance
// between the two sides
__global__ void move_spin_inputs(std::size_t points, int direction, double sign, const double* rho,
                                 const double* sigma, double* steps, double* rho_out, double* sigma_out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= points) return;
    double up = 0.0, down = 0.0;
    if (direction < 2) {
        up = down = 1e-5 * ::fabs(rho[2 * i + direction]);
    } else {
        const double uu = sigma[3 * i], ud = sigma[3 * i + 1], dd = sigma[3 * i + 2], whole = uu + 2.0 * ud + dd;
        const double n = ::fabs(rho[2 * i]) + ::fabs(rho[2 * i + 1]);
        const double room = direction == 3 ? 0.5 * whole : ::fmin(direction == 2 ? uu : dd, whole);
        if (whole > 2e-12 && room > 0.0) {
            up = down = ::fmin(1e-5 * (::fmax(uu, dd) + ::pow(n, 8.0 / 3.0)), 0.5 * room);
        }
    }
    steps[i] = 0.5 * (up + down);
    const double moved = sign > 0.0 ? up : -down;
    for (int s = 0; s < 2; ++s) rho_out[2 * i + s] = rho[2 * i + s] + (direction == s ? moved : 0.0);
    for (int c = 0; c < 3; ++c) sigma_out[3 * i + c] = sigma[3 * i + c] + (direction == 2 + c ? moved : 0.0);
}

// sigma lifted where the functionals drop a gradient correction
// (flat_point): uu and dd to no less than factor times 1e-5 n^(8/3) and the
// threshold of the whole density, ud that of parallel gradients where the
// whole density is flat; flat 1 at those points, else 0
__global__ void lift_flat_sigma(std::size_t points, bool polarized, double factor, const double* rho,
                                const double* sigma, double* flat, double* sigma_out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= points) return;
    const double uu = sigma[3 * i], ud = sigma[3 * i + 1], dd = sigma[3 * i + 2];
    bool whole = false;
    const double n = ::fabs(rho[2 * i]) + ::fabs(rho[2 * i + 1]);
    const bool lifted = flat_point(polarized, n, uu, ud, dd, &whole);
    const double least = factor * ::fmax(1e-5 * ::pow(n, 8.0 / 3.0), polarized ? 1e-12 : 1e-10);
    const double a = lifted ? ::fmax(uu, least) : uu, b = lifted ? ::fmax(dd, least) : dd;
    flat[i] = lifted ? 1.0 : 0.0;
    sigma_out[3 * i] = a;
    sigma_out[3 * i + 1] = whole ? ::sqrt(a * b) : ud;
    sigma_out[3 * i + 2] = b;
}

// out = 2 once - twice where flat, the values at sigma lifted once and twice
// as far taken to no sigma, else vs (3 a point)
__global__ void choose_flat(std::size_t points, const double* flat, const double* vs, const double* once,
                            const double* twice, double* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= 3 * points) return;
    out[i] = flat[i / 3] > 0.0 ? 2.0 * once[i] - twice[i] : vs[i];
}

// With two spins: dv (2 a point) and dvs (3) of the changes drho (2 a point)
// and dsigma (3) by the derivatives by, of each of the five inputs in turn
// (5 points values each: v, 2 a point, then vs, 3 a point); the first two
// alone without gradients
__global__ void linear_spin_change(std::size_t points, int inputs, const double* by, const double* drho,
                                   const double* dsigma, double* dv, double* dvs) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= points) return;
    const double change[5] = {drho[2 * i], drho[2 * i + 1], dsigma[3 * i], dsigma[3 * i + 1], dsigma[3 * i + 2]};
    double v[2] = {0.0, 0.0}, vs[3] = {0.0, 0.0, 0.0};
    for (int d = 0; d < inputs; ++d) {
        const double* of = by + static_cast<std::size_t>(d) * 5 * points;
        for (int s = 0; s < 2; ++s) v[s] += of[2 * i + s] * change[d];
        for (int c = 0; c < 3; ++c) vs[c] += of[2 * points + 3 * i + c] * change[d];
    }
    for (int s = 0; s < 2; ++s) dv[2 * i + s] = v[s];
    for (int c = 0; c < 3; ++c) dvs[3 * i + c] = vs[c];
}

// With two spins, the real (part 0) or imaginary (1) part of the changes of
// the two densities, total (2, points), and of their gradients (spin,
// component, point; null without): drho (2 a point) and dgrads likewise
__global__ void spin_part_changes(std::size_t points, int part, const Complex* total, const Complex* grads,
                                  double* drho, double* dgrads) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= points) return;
    for (int s = 0; s < 2; ++s) {
        const Complex t = total[static_cast<std::size_t>(s) * points + i];
        drho[2 * i + s] = part == 0 ? t.x : t.y;
    }
    if (grads == nullptr) return;
    for (int j = 0; j < 6; ++j) {
        const Complex c = grads[static_cast<std::size_t>(j) * points + i];
        dgrads[static_cast<std::size_t>(j) * points + i] = part == 0 ? c.x : c.y;
    }
}

// out = a + s b of complex values, b null for none
__global__ void complex_axpy(std::size_t n, const Complex* a, double s, const Complex* b, Complex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    out[i] = b == nullptr ? a[i] : make_cuDoubleComplex(a[i].x + s * b[i].x, a[i].y + s * b[i].y);
}

// Without spin: dv (2 a point) and dvs (3) of the change drho of each spin
// density and dsigma of each sigma, by the derivatives by_rho and by_sigma
// (each v then vs: 2 points values, then 3 points; by_sigma null without
// gradients)
__global__ void linear_change(std::size_t points, const double* by_rho, const double* by_sigma, const double* drho,
                              const double* dsigma, double* dv, double* dvs) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= points) return;
    const double a = drho[2 * i], b = by_sigma != nullptr ? dsigma[3 * i] : 0.0;
    for (int s = 0; s < 2; ++s)
        dv[2 * i + s] = by_rho[2 * i + s] * a + (by_sigma != nullptr ? by_sigma[2 * i + s] * b : 0.0);
    for (int c = 0; c < 3; ++c)
        dvs[3 * i + c] = by_rho[2 * points + 3 * i + c] * a +
                         (by_sigma != nullptr ? by_sigma[2 * points + 3 * i + c] * b : 0.0);
}

// out = (plus - minus) / 2 t of width values a point
__global__ void central_change(std::size_t points, int width, const double* plus, const double* minus,
                               const double* steps, double* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= points * static_cast<std::size_t>(width)) return;
    const std::size_t p = i / static_cast<std::size_t>(width);
    out[i] = steps[p] > 0.0 ? (plus[i] - minus[i]) / (2.0 * steps[p]) : 0.0;
}

// dh_s = 2 dvs_ss grad n_s + 2 vs_ss grad dn_s + dvs_ud grad n_o + vs_ud grad dn_o
__global__ void flux_change(std::size_t points, int spin, const double* grads, const double* dgrads, const double* vs,
                            const double* dvs, double* h) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= points) return;
    const int same = spin == 0 ? 0 : 2, other = 1 - spin;
    for (int j = 0; j < 3; ++j) {
        const std::size_t a = static_cast<std::size_t>(3 * spin + j) * points + i,
                          b = static_cast<std::size_t>(3 * other + j) * points + i;
        h[static_cast<std::size_t>(j) * points + i] = 2.0 * dvs[3 * i + same] * grads[a] +
                                                      2.0 * vs[3 * i + same] * dgrads[a] +
                                                      dvs[3 * i + 1] * grads[b] + vs[3 * i + 1] * dgrads[b];
    }
}

// out[a] = sum over the points of the sphere of atom a of w (up - down), a
// block an atom, in an order that is always the same
__global__ void sphere_moments(const std::int64_t* offsets, const std::int64_t* points, const double* weights,
                               const double* up, const double* down, double* out) {
    const int a = static_cast<int>(blockIdx.x);
    double value = 0.0;
    for (std::int64_t e = offsets[a] + threadIdx.x; e < offsets[a + 1]; e += blockDim.x) {
        const std::int64_t p = points[e];
        value += weights[e] * (up[p] - down[p]);
    }
    __shared__ double partial[kThreads];
    partial[threadIdx.x] = value;
    MDAPY_SYNC_BLOCK();
    for (int s = kThreads / 2; s > 0; s >>= 1) {
        if (static_cast<int>(threadIdx.x) < s) partial[threadIdx.x] += partial[threadIdx.x + s];
        MDAPY_SYNC_BLOCK();
    }
    if (threadIdx.x == 0) out[a] = partial[0];
}

// v[p] += sign mu_a w at the points p of the spheres
// out[a] = sum of w f over the points of the sphere of atom a
__global__ void sphere_sums(const std::int64_t* offsets, const std::int64_t* points, const double* weights,
                            const double* f, double* out) {
    const int a = static_cast<int>(blockIdx.x);
    double value = 0.0;
    for (std::int64_t e = offsets[a] + threadIdx.x; e < offsets[a + 1]; e += blockDim.x) value += weights[e] * f[points[e]];
    __shared__ double partial[kThreads];
    partial[threadIdx.x] = value;
    MDAPY_SYNC_BLOCK();
    for (int s = kThreads / 2; s > 0; s >>= 1) {
        if (static_cast<int>(threadIdx.x) < s) partial[threadIdx.x] += partial[threadIdx.x + s];
        MDAPY_SYNC_BLOCK();
    }
    if (threadIdx.x == 0) out[a] = partial[0];
}

__global__ void sphere_fields(std::size_t count, const std::int64_t* points, const int* atoms,
                              const double* weights, const double* fields, double sign, double* v) {
    const std::size_t e = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (e < count) v[points[e]] += sign * fields[atoms[e]] * weights[e];
}

// y += a x
__global__ void add_scaled(std::size_t n, double a, const double* x, double* y) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i < n) y[i] += a * x[i];
}

// Quantum ESPRESSO's saw: rising with slope 1 from -(1 - width) / 2 to (1 -
// width) / 2 but in [start, start + width) of the period 1, where it falls
// back
double saw(double start, double width, double x) {
    const double z = x - start;
    const double y = z - std::floor(z);
    if (y <= width) return (0.5 - y / width) * (1.0 - width);
    return (-0.5 + (y - width) / (1.0 - width)) * (1.0 - width);
}

// sums (6 a block, sums[6 block + d]) = sum over the points of the block of
// sum_s h_s,a grad n_s,b, h_s the flux of GGA, for the pairs xx yy zz yz xz xy
__global__ void gga_stress_kernel(std::size_t points, const double* grads, const double* vs, double* sums) {
    double local[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    const int pairs[6][2] = {{0, 0}, {1, 1}, {2, 2}, {1, 2}, {0, 2}, {0, 1}};
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < points;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        for (int spin = 0; spin < 2; ++spin) {
            const double same = vs[3 * i + (spin == 0 ? 0 : 2)], cross = vs[3 * i + 1];
            const int other = 1 - spin;
            for (int d = 0; d < 6; ++d) {
                const int a = pairs[d][0], b = pairs[d][1];
                const double h = 2.0 * same * grads[static_cast<std::size_t>(3 * spin + a) * points + i] +
                                 cross * grads[static_cast<std::size_t>(3 * other + a) * points + i];
                local[d] += h * grads[static_cast<std::size_t>(3 * spin + b) * points + i];
            }
        }
    }
    __shared__ double partial[6][kThreads];
    for (int d = 0; d < 6; ++d) partial[d][threadIdx.x] = local[d];
    MDAPY_SYNC_BLOCK();
    for (int k = kThreads / 2; k > 0; k >>= 1) {
        if (static_cast<int>(threadIdx.x) < k)
            for (int d = 0; d < 6; ++d) partial[d][threadIdx.x] += partial[d][threadIdx.x + k];
        MDAPY_SYNC_BLOCK();
    }
    if (threadIdx.x == 0)
        for (int d = 0; d < 6; ++d) sums[6 * blockIdx.x + d] = partial[d][0];
}

// the same of the multi-collinear GGA: sum over the fields N, mx, my and mz
// of h_a d_b of each, their gradients and fluxes (12 x points each, d_j of
// field c at 3 c + j)
__global__ void multicollinear_stress_kernel(std::size_t points, const double* grads, const double* fluxes,
                                             double* sums) {
    double local[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    const int pairs[6][2] = {{0, 0}, {1, 1}, {2, 2}, {1, 2}, {0, 2}, {0, 1}};
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < points;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x)
        for (int c = 0; c < 4; ++c)
            for (int d = 0; d < 6; ++d)
                local[d] += fluxes[static_cast<std::size_t>(3 * c + pairs[d][0]) * points + i] *
                            grads[static_cast<std::size_t>(3 * c + pairs[d][1]) * points + i];
    __shared__ double partial[6][kThreads];
    for (int d = 0; d < 6; ++d) partial[d][threadIdx.x] = local[d];
    MDAPY_SYNC_BLOCK();
    for (int k = kThreads / 2; k > 0; k >>= 1) {
        if (static_cast<int>(threadIdx.x) < k)
            for (int d = 0; d < 6; ++d) partial[d][threadIdx.x] += partial[d][threadIdx.x + k];
        MDAPY_SYNC_BLOCK();
    }
    if (threadIdx.x == 0)
        for (int d = 0; d < 6; ++d) sums[6 * blockIdx.x + d] = partial[d][0];
}

// the sum of the partial sums of count blocks in sum, in their order
double total(DeviceArray<double>& sum, unsigned count) {
    double host = 0.0;
    ordered_sums<1>(static_cast<int>(count), sum.data(), &host);
    return host;
}

}  // namespace

Potentials::Potentials(const Lattice& lattice, const Int3& grid, double cutoff, Functional functional,
                       int spins, double threshold, const Lattice* basis, Kernels kernels)
    : lattice_(lattice),
      grid_(grid),
      functional_(functional),
      spins_(spins),
      threshold_(threshold),
      fft_(grid, kernels) {
    if (spins != 1 && spins != 2) throw std::invalid_argument("one or two spins");
    sphere_ = make_sphere(lattice, basis, Vec3{0.0, 0.0, 0.0}, cutoff, grid, false);
    box_.upload(sphere_.box.data(), sphere_.size());
    std::vector<double> g(3 * sphere_.size());
    for (std::size_t i = 0; i < sphere_.size(); ++i) {
        const Vec3 q = lattice.cartesian(Vec3{0.0, 0.0, 0.0}, sphere_.miller[i]);
        for (int j = 0; j < 3; ++j) g[3 * i + j] = q[static_cast<std::size_t>(j)];
    }
    g_.upload(g.data(), g.size());
}

void Potentials::set_core(const double* core) {
    if (core == nullptr) {
        core_.resize(0);
        return;
    }
    core_.upload(core, fft_.points());
}

void Potentials::set_core_tau(const double* tau) { core_tau_.upload(tau, fft_.points()); }

void Potentials::set_dipole(int axis, double start, double width, double ions) {
    if (axis < 0) {
        dipole_axis_ = -1;
        saw_.resize(0);
        return;
    }
    if (axis > 2) throw std::invalid_argument("the axis of the dipole correction is 0, 1 or 2");
    if (!(width > 0.0 && width < 1.0)) throw std::invalid_argument("the width of the sawtooth is in (0, 1)");
    const auto& b = lattice_.b[static_cast<std::size_t>(axis)];
    plane_distance_ = 2.0 * kPi / std::sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
    const std::size_t n1 = static_cast<std::size_t>(grid_[0]), n2 = static_cast<std::size_t>(grid_[1]),
                      n3 = static_cast<std::size_t>(grid_[2]);
    const std::size_t along = static_cast<std::size_t>(grid_[static_cast<std::size_t>(axis)]);
    std::vector<double> line(along), values(n1 * n2 * n3);
    for (std::size_t i = 0; i < along; ++i)
        line[i] = saw(start, width, static_cast<double>(i) / static_cast<double>(along));
    for (std::size_t i = 0; i < n1; ++i)
        for (std::size_t j = 0; j < n2; ++j)
            for (std::size_t k = 0; k < n3; ++k)
                values[(i * n2 + j) * n3 + k] = line[axis == 0 ? i : axis == 1 ? j : k];
    saw_.upload(values.data(), values.size());
    dipole_axis_ = axis;
    dipole_ions_ = ions;
}

void Potentials::set_constraint(const std::vector<std::int64_t>& offsets, const std::vector<std::int64_t>& points,
                                const std::vector<double>& weights, const std::vector<double>& targets,
                                const std::vector<double>& multipliers, double strength) {
    if (targets.empty()) {
        targets_.clear();
        return;
    }
    if (spins_ != 2) throw std::invalid_argument("the constraint of the moments needs spin");
    // one target an atom (collinear) or three (the vectors of noncollinear spin)
    const std::size_t atoms = offsets.size() > 1 ? offsets.size() - 1 : 0;
    const std::size_t components = atoms > 0 ? targets.size() / atoms : 0;
    if (atoms == 0 || (components != 1 && components != 3) || targets.size() != components * atoms ||
        multipliers.size() != targets.size() || offsets.front() != 0 ||
        static_cast<std::size_t>(offsets.back()) != points.size() || weights.size() != points.size())
        throw std::invalid_argument("the spheres of the constraint: offsets, points, weights, targets");
    if (!(strength >= 0.0)) throw std::invalid_argument("the strength of the constraint is not negative");
    std::vector<int> owner(points.size());
    for (std::size_t a = 0; a < atoms; ++a)
        for (std::int64_t e = offsets[a]; e < offsets[a + 1]; ++e) owner[static_cast<std::size_t>(e)] = static_cast<int>(a);
    for (const std::int64_t p : points)
        if (p < 0 || static_cast<std::size_t>(p) >= fft_.points()) throw std::invalid_argument("a point of a sphere off the grid");
    sphere_offsets_.upload(offsets.data(), offsets.size());
    sphere_points_.upload(points.data(), points.size());
    sphere_atoms_.upload(owner.data(), owner.size());
    sphere_weights_.upload(weights.data(), weights.size());
    moments_.resize(targets.size());
    fields_.resize(targets.size());
    constraint_components_ = static_cast<int>(components);
    targets_ = targets;
    multipliers_ = multipliers;
    strength_ = strength;
}

void Potentials::add_dipole(double* values, int count, double field) {
    if (dipole_axis_ < 0) return;
    const std::size_t points = fft_.points();
    for (int c = 0; c < count; ++c) {
        add_scaled<<<blocks(points), kThreads>>>(points, -field * plane_distance_, saw_.data(),
                                                 values + static_cast<std::size_t>(c) * points);
        launched("the dipole correction");
    }
}

void Potentials::to_sphere(const double* values, Complex* components, int count) {
    const std::size_t points = fft_.points(), n = sphere_.size();
    boxes_.reserve(points * static_cast<std::size_t>(count));
    to_complex<<<blocks(points * count), kThreads>>>(points * count, values, boxes_.data());
    launched("to_complex");
    fft_.to_reciprocal(boxes_.data(), count);
    gather(boxes_.data(), points, box_.data(), n, count, 1.0 / static_cast<double>(points), components);
}

void Potentials::from_sphere(const Complex* components, double* values, int count) {
    const std::size_t points = fft_.points(), n = sphere_.size();
    boxes_.reserve(points * static_cast<std::size_t>(count));
    scatter(components, n, box_.data(), nullptr, count, boxes_.data(), points);
    fft_.to_real(boxes_.data(), count);
    real_part<<<blocks(points * count), kThreads>>>(points * count, boxes_.data(), values);
    launched("real_part");
}

void Potentials::restrict(double* values, int count) {
    components_.resize(sphere_.size() * static_cast<std::size_t>(count));
    to_sphere(values, components_.data(), count);
    from_sphere(components_.data(), values, count);
}

namespace {

// (n, mx, my, mz) to the densities of spin up and down along m, (n +- s) / 2
// with s = |m|; with terms >= 0 s = g, xc::smooth_signed_size about (ux, uy,
// uz)
__global__ void along_kernel(std::size_t points, const double* rho, int terms, double ux, double uy, double uz,
                             double* along) {
    const std::size_t r = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (r >= points) return;
    const double n = rho[r], x = rho[points + r], y = rho[2 * points + r], z = rho[3 * points + r];
    double dg[3];
    const double s = terms >= 0 ? xc::smooth_signed_size(x, y, z, ux, uy, uz, terms, 1e-20, dg)
                                : ::sqrt(x * x + y * y + z * z);
    along[r] = 0.5 * (n + s);
    along[points + r] = 0.5 * (n - s);
}

// the potentials of up and down to V and B along m; with terms >= 0 along
// dg/dm
__global__ void from_along_kernel(std::size_t points, const double* rho, const double* h, int terms, double ux,
                                  double uy, double uz, double* hxc) {
    const std::size_t r = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (r >= points) return;
    const double x = rho[points + r], y = rho[2 * points + r], z = rho[3 * points + r];
    const double up = h[r], down = h[points + r], m = ::sqrt(x * x + y * y + z * z);
    hxc[r] = 0.5 * (up + down);
    double b[3];
    if (terms >= 0) {
        xc::smooth_signed_size(x, y, z, ux, uy, uz, terms, 1e-20, b);
        for (double& c : b) c *= 0.5 * (up - down);
    } else {
        const double along = m > 1e-20 ? 0.5 * (up - down) / m : 0.0;
        b[0] = along * x;
        b[1] = along * y;
        b[2] = along * z;
    }
    hxc[points + r] = b[0];
    hxc[2 * points + r] = b[1];
    hxc[3 * points + r] = b[2];
}

// of terms >= 0: the spin densities with the core, interleaved, without
// gradients, (n +- |m|) / 2 into at and (n +- |g|) / 2 into along
__global__ void local_densities_kernel(std::size_t points, const double* rho, const double* core, int terms,
                                       double ux, double uy, double uz, double* at, double* along) {
    const std::size_t r = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (r >= points) return;
    const double n = rho[r], x = rho[points + r], y = rho[2 * points + r], z = rho[3 * points + r];
    const double c = core == nullptr ? 0.0 : 0.5 * core[r];
    double dg[3];
    const double m = ::sqrt(x * x + y * y + z * z);
    const double g = ::fabs(xc::smooth_signed_size(x, y, z, ux, uy, uz, terms, 1e-20, dg));
    at[2 * r] = 0.5 * (n + m) + c;
    at[2 * r + 1] = 0.5 * (n - m) + c;
    along[2 * r] = 0.5 * (n + g) + c;
    along[2 * r + 1] = 0.5 * (n - g) + c;
}

// of terms >= 0: the LDA part at |m| less that at |g| added to the
// potentials, V and B (along m at |m|, along sign(g) dg/dm at |g|); its
// energy per volume into f, int (dV n + dB . m) per volume into density
__global__ void local_difference_kernel(std::size_t points, const double* rho, int terms, double ux, double uy,
                                        double uz, const double* f_at, const double* v_at, const double* f_along,
                                        const double* v_along, double* hxc, double* f, double* density) {
    const std::size_t r = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (r >= points) return;
    const double n = rho[r], x = rho[points + r], y = rho[2 * points + r], z = rho[3 * points + r];
    double dg[3];
    const double m = ::sqrt(x * x + y * y + z * z);
    const double g = xc::smooth_signed_size(x, y, z, ux, uy, uz, terms, 1e-20, dg);
    const double dv = 0.5 * (v_at[2 * r] + v_at[2 * r + 1]) - 0.5 * (v_along[2 * r] + v_along[2 * r + 1]);
    const double b_at = m > 1e-20 ? 0.5 * (v_at[2 * r] - v_at[2 * r + 1]) / m : 0.0;
    const double b_along = (g >= 0.0 ? 1.0 : -1.0) * 0.5 * (v_along[2 * r] - v_along[2 * r + 1]);
    const double db[3] = {b_at * x - b_along * dg[0], b_at * y - b_along * dg[1], b_at * z - b_along * dg[2]};
    hxc[r] += dv;
    hxc[points + r] += db[0];
    hxc[2 * points + r] += db[1];
    hxc[3 * points + r] += db[2];
    f[r] = f_at[r] - f_along[r];
    density[r] = dv * n + db[0] * x + db[1] * y + db[2] * z;
}

// N = n + core
__global__ void total_density_kernel(std::size_t points, const double* rho, const double* core, double* out) {
    const std::size_t r = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (r >= points) return;
    out[r] = rho[r] + (core == nullptr ? 0.0 : core[r]);
}

// one component of the potential of the multi-collinear GGA, v - div, added
// to hxc, and (v - div) rho added to density (set with first)
__global__ void add_xc_kernel(std::size_t points, const double* v, const double* div, const double* rho, bool first,
                              double* hxc, double* density) {
    const std::size_t r = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (r >= points) return;
    const double x = v[r] - div[r];
    hxc[r] += x;
    density[r] = (first ? 0.0 : density[r]) + x * rho[r];
}

// of a spin spiral, the gradients of m (d_j m_k at 3 + 3 k + j of grads)
// made covariant: (D_j m)_x = d_j m_x - q_j m_y, (D_j m)_y = d_j m_y + q_j m_x
__global__ void covariant_kernel(std::size_t points, double qx, double qy, double qz, const double* rho,
                                 double* grads) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= points) return;
    const double q[3] = {qx, qy, qz}, mx = rho[points + i], my = rho[2 * points + i];
    for (int j = 0; j < 3; ++j) {
        grads[static_cast<std::size_t>(3 + j) * points + i] -= q[j] * my;
        grads[static_cast<std::size_t>(6 + j) * points + i] += q[j] * mx;
    }
}

// and the part of B of the q in D: B_x += sum_j q_j h_y,j, B_y -= sum_j q_j
// h_x,j with h the fluxes in the order of the gradients; int B . m of it
// added to density
__global__ void covariant_field_kernel(std::size_t points, double qx, double qy, double qz, const double* fluxes,
                                       const double* rho, double* hxc, double* density) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= points) return;
    const double q[3] = {qx, qy, qz};
    double bx = 0.0, by = 0.0;
    for (int j = 0; j < 3; ++j) {
        bx += q[j] * fluxes[static_cast<std::size_t>(6 + j) * points + i];
        by -= q[j] * fluxes[static_cast<std::size_t>(3 + j) * points + i];
    }
    hxc[points + i] += bx;
    hxc[2 * points + i] += by;
    density[i] += bx * rho[points + i] + by * rho[2 * points + i];
}

}  // namespace

void Potentials::multicollinear(const double* rho, double* hxc, PotentialEnergies& out) {
    const std::size_t points = fft_.points(), n = sphere_.size();
    const double dv = lattice_.volume / static_cast<double>(points);
    if (pairs_ == 0) {
        const std::vector<double> d = multicollinear_directions(kMulticollinearOrder);
        directions_.upload(d.data(), d.size());
        pairs_ = static_cast<int>(d.size() / 4);
    }
    mc_.resize(31 * points);
    double* grads = mc_.data();          // 12: grad N, then d_j m_k at 3 + 3 k + j
    double* f = grads + 12 * points;     // 1; N until the energy
    double* vn = f + points;             // 1
    double* vm = vn + points;            // 3
    double* fluxes = vm + 3 * points;    // 12, in the order of grads
    double* divergence = fluxes + 12 * points;
    double* density = divergence + points;
    const double* core = core_.size() ? core_.data() : nullptr;
    total_density_kernel<<<blocks(points), kThreads>>>(points, rho, core, f);
    launched("N");
    // the gradients of N and of each component of m
    spare_.reserve(2 * n);
    Complex* dens = spare_.data();
    Complex* comp = spare_.data() + n;
    for (std::size_t c = 0; c < 4; ++c) {
        to_sphere(c == 0 ? f : rho + c * points, dens, 1);
        for (int j = 0; j < 3; ++j) {
            times_ig<<<blocks(n), kThreads>>>(n, j, g_.data(), dens, comp);
            launched("a gradient");
            from_sphere(comp, grads + (3 * c + static_cast<std::size_t>(j)) * points, 1);
        }
    }
    const bool spiral = spiral_[0] != 0.0 || spiral_[1] != 0.0 || spiral_[2] != 0.0;
    if (spiral) {
        covariant_kernel<<<blocks(points), kThreads>>>(points, spiral_[0], spiral_[1], spiral_[2], rho, grads);
        launched("the covariant gradients of m");
    }
    evaluate_noncollinear_gga(functional_, points, rho, core, grads, grads + 3 * points, directions_.data(), pairs_,
                              threshold_, f, vn, vm, fluxes, fluxes + 3 * points);
    DeviceArray<double>& sum = sum_;
    sum.reserve(std::max(blocks(n), blocks(points)) + 1);
    dot_kernel<<<blocks(points), kThreads>>>(points, f, nullptr, sum.data());
    launched("the XC energy");
    out.xc += dv * total(sum, blocks(points));
    // V = dE/dn - div h_N and B_k = dE/dm_k - div h_m_k
    flux_g_.reserve(3 * n);
    div_.reserve(n);
    for (std::size_t c = 0; c < 4; ++c) {
        to_sphere(fluxes + 3 * c * points, flux_g_.data(), 3);
        divergence_kernel<<<blocks(n), kThreads>>>(n, g_.data(), flux_g_.data(), div_.data());
        launched("the divergence");
        from_sphere(div_.data(), divergence, 1);
        add_xc_kernel<<<blocks(points), kThreads>>>(points, c == 0 ? vn : vm + (c - 1) * points, divergence,
                                                    rho + c * points, c == 0, hxc + c * points, density);
        launched("the potential of the multi-collinear GGA");
    }
    if (spiral) {
        covariant_field_kernel<<<blocks(points), kThreads>>>(points, spiral_[0], spiral_[1], spiral_[2], fluxes, rho,
                                                             hxc, density);
        launched("the field of the covariant gradients");
    }
    dot_kernel<<<blocks(points), kThreads>>>(points, density, nullptr, sum.data());
    launched("int V n + B . m");
    out.hxc_density += dv * total(sum, blocks(points));
}

PotentialEnergies Potentials::compute_noncollinear(const double* rho, double* hxc, const double* axis, int terms) {
    if (spins_ != 2) throw std::logic_error("noncollinear densities take the potentials of two spins");
    const std::size_t points = fft_.points();
    along_.resize(2 * points);
    along_hxc_.resize(2 * points);
    const bool gga = xc::gradient(functional_);
    if (axis == nullptr || !gga) terms = -1;
    // the axis matters only to the smooth signed size of spin-orbit coupling
    const bool smooth = terms >= 0;
    const double ux = smooth ? axis[0] : 0.0, uy = smooth ? axis[1] : 0.0, uz = smooth ? axis[2] : 0.0;
    along_kernel<<<blocks(points), kThreads>>>(points, rho, terms, ux, uy, uz, along_.data());
    launched("the densities along m");
    const bool mc = gga && terms < 0;  // the multi-collinear GGA
    PotentialEnergies out = compute_parts(along_.data(), along_hxc_.data(), nullptr, nullptr, !mc);
    from_along_kernel<<<blocks(points), kThreads>>>(points, rho, along_hxc_.data(), terms, ux, uy, uz, hxc);
    launched("the noncollinear potentials");
    if (mc) {
        // its hxc_density is int V_H n (and of the dipole), up and down alike
        multicollinear(rho, hxc, out);
        multicollinear_ = true;
    }
    if (terms >= 0) {
        // the LDA part of the functional, PW or PW_MOD as its correlation, at
        // |m| rather than |g|
        const Functional local = xc::modified(functional_) ? Functional::LdaPwMod : Functional::LdaPw;
        local_.resize(16 * points);
        double* at = local_.data();                   // 2 per point
        double* along = at + 2 * points;              // 2
        double* sigma = along + 2 * points;           // 3, zero
        double* vs = sigma + 3 * points;              // 3
        double* f_at = vs + 3 * points;               // 1
        double* f_along = f_at + points;              // 1
        double* v_at = f_along + points;              // 2
        double* v_along = v_at + 2 * points;          // 2, then the energy and the density per volume
        check_cuda(cudaMemset(sigma, 0, 3 * points * sizeof(double)), "cudaMemset");
        local_densities_kernel<<<blocks(points), kThreads>>>(points, rho, core_.size() ? core_.data() : nullptr,
                                                             terms, ux, uy, uz, at, along);
        launched("the LDA densities at |m| and |g|");
        evaluate_xc(local, points, at, sigma, threshold_, f_at, v_at, vs, true);
        evaluate_xc(local, points, along, sigma, threshold_, f_along, v_along, vs, true);
        double* f = at;  // the densities are spent
        double* density = along;
        local_difference_kernel<<<blocks(points), kThreads>>>(points, rho, terms, ux, uy, uz, f_at, v_at, f_along,
                                                              v_along, hxc, f, density);
        launched("the LDA part at |m|");
        const double dv = lattice_.volume / static_cast<double>(points);
        DeviceArray<double>& sum = sum_;
        dot_kernel<<<blocks(points), kThreads>>>(points, f, nullptr, sum.data());
        launched("its energy");
        out.xc += dv * total(sum, blocks(points));
        dot_kernel<<<blocks(points), kThreads>>>(points, density, nullptr, sum.data());
        launched("its int V n + B . m");
        out.hxc_density += dv * total(sum, blocks(points));
    }
    if (!targets_.empty() && constraint_components_ == 3) {
        // the vector moments of the spheres, their fields added to B
        const std::size_t atoms = targets_.size() / 3, entries = sphere_points_.size();
        const double dv = lattice_.volume / static_cast<double>(points);
        for (std::size_t c = 0; c < 3; ++c)
            sphere_sums<<<static_cast<unsigned>(atoms), kThreads>>>(sphere_offsets_.data(), sphere_points_.data(),
                                                                    sphere_weights_.data(), rho + (c + 1) * points,
                                                                    moments_.data() + c * atoms);
        launched("the vector moments of the spheres");
        out.moments.resize(3 * atoms);
        moments_.download(out.moments.data(), 3 * atoms);
        out.fields.resize(3 * atoms);
        double density = 0.0;
        for (std::size_t i = 0; i < 3 * atoms; ++i) {
            out.moments[i] *= dv;
            const double off = out.moments[i] - targets_[i];
            out.fields[i] = multipliers_[i] + 2.0 * strength_ * off;
            out.constraint_energy += multipliers_[i] * off + strength_ * off * off;
            density += out.fields[i] * out.moments[i];
        }
        out.constraint_density += density;
        out.hxc_density += density;  // int B . m of the fields added
        fields_.upload(out.fields.data(), 3 * atoms);
        for (std::size_t c = 0; c < 3; ++c)
            sphere_fields<<<blocks(entries), kThreads>>>(entries, sphere_points_.data(), sphere_atoms_.data(),
                                                         sphere_weights_.data(), fields_.data() + c * atoms, 1.0,
                                                         hxc + (c + 1) * points);
        launched("the vector fields of the constraint");
    }
    return out;
}

PotentialEnergies Potentials::compute(const double* rho, double* hxc, const double* tau, double* vtau) {
    return compute_parts(rho, hxc, tau, vtau, true);
}

PotentialEnergies Potentials::compute_parts(const double* rho, double* hxc, const double* tau, double* vtau,
                                            bool xc) {
    multicollinear_ = false;
    const std::size_t points = fft_.points(), n = sphere_.size();
    const double dv = lattice_.volume / static_cast<double>(points);
    PotentialEnergies out;
    // the partial sums of the blocks of a kernel, one more for their sum
    DeviceArray<double>& sum = sum_;
    sum.reserve(std::max(blocks(n), blocks(points)) + 1);
    // the total density on the sphere, and the Hartree potential
    work_.resize(points * 4);
    components_.reserve(2 * n);
    if (spins_ == 2) {
        // rho_up + rho_down
        spare_.reserve(2 * n);
        to_sphere(rho, spare_.data(), 2);
        add_components<<<blocks(n), kThreads>>>(n, spare_.data(), spare_.data() + n, components_.data());
        launched("the total density");
    } else {
        to_sphere(rho, components_.data(), 1);
    }
    DeviceArray<Complex>& vh = vh_;
    vh.reserve(n);
    hartree_kernel<<<blocks(n), kThreads>>>(n, g_.data(), components_.data(), vh.data(), sum.data());
    launched("the Hartree potential");
    out.hartree = 0.5 * lattice_.volume * total(sum, blocks(n));
    double* hartree = work_.data();
    from_sphere(vh.data(), hartree, 1);
    // the spin densities with the core, their gradients and sigma
    rho_.resize(2 * points);
    kernel_ready_ = false;  // the derivatives of respond_q are those of another density
    spin_densities<<<blocks(points), kThreads>>>(points, spins_, rho, core_.size() ? core_.data() : nullptr,
                                                 rho_.data());
    launched("the spin densities");
    sigma_.resize(3 * points);
    sigma_.zero();
    const bool gga = xc && xc::gradient(functional_);
    if (gga) {
        // n_up and n_down apart, on the sphere, and the 3 components of each gradient
        apart_.reserve(2 * points);
        apart_kernel<<<blocks(points), kThreads>>>(points, rho_.data(), apart_.data());
        launched("the spin densities apart");
        spare_.reserve(3 * n);
        Complex* dens = spare_.data();
        Complex* comp = spare_.data() + 2 * n;
        to_sphere(apart_.data(), dens, 2);
        grads_.resize(6 * points);
        for (int s = 0; s < 2; ++s)
            for (int j = 0; j < 3; ++j) {
                times_ig<<<blocks(n), kThreads>>>(n, j, g_.data(), dens + static_cast<std::size_t>(s) * n, comp);
                launched("a gradient");
                from_sphere(comp, grads_.data() + static_cast<std::size_t>(3 * s + j) * points, 1);
            }
        sigma_kernel<<<blocks(points), kThreads>>>(points, grads_.data(), sigma_.data());
        launched("sigma");
    }
    f_.resize(points);
    v_.resize(2 * points);
    vs_.resize(3 * points);
    const bool meta = xc::meta(functional_);
    if (!xc) {
        f_.zero();
        v_.zero();
    } else if (meta) {  // of the kinetic energy densities too
        if (tau == nullptr || vtau == nullptr) throw std::invalid_argument("a meta-GGA takes tau and gives V_tau");
        taus_.resize(2 * points);
        vt_.resize(2 * points);
        spin_taus<<<blocks(points), kThreads>>>(points, spins_, tau, core_tau_.size() ? core_tau_.data() : nullptr,
                                                taus_.data());
        launched("the kinetic energy densities");
        evaluate_meta(functional_, points, rho_.data(), sigma_.data(), taus_.data(), f_.data(), v_.data(), vs_.data(),
                      vt_.data(), spins_ == 2);
        for (int s = 0; s < spins_; ++s) {
            double* out_s = vtau + static_cast<std::size_t>(s) * points;
            tau_potential<<<blocks(points), kThreads>>>(points, s, vt_.data(), out_s);
            launched("V_tau");
            dot_kernel<<<blocks(points), kThreads>>>(points, out_s, tau + static_cast<std::size_t>(s) * points,
                                                     sum.data());
            launched("int V_tau tau");
            out.tau_density += dv * total(sum, blocks(points));
        }
    } else {
        evaluate_xc(functional_, points, rho_.data(), sigma_.data(), threshold_, f_.data(), v_.data(), vs_.data(),
                    spins_ == 2);
    }
    dot_kernel<<<blocks(points), kThreads>>>(points, f_.data(), nullptr, sum.data());
    launched("the XC energy");
    out.xc = dv * total(sum, blocks(points));
    // the dipole correction: the dipole of the density with the ions, its
    // field and energy; V_dip = -E d saw
    double amplitude = 0.0;
    if (dipole_axis_ >= 0) {
        double electrons = 0.0;  // int rho saw
        for (int s = 0; s < spins_; ++s) {
            dot_kernel<<<blocks(points), kThreads>>>(points, rho + static_cast<std::size_t>(s) * points, saw_.data(),
                                                     sum.data());
            launched("the dipole of the electrons");
            electrons += dv * total(sum, blocks(points));
        }
        out.dipole = (dipole_ions_ - electrons) * plane_distance_;
        out.field = 4.0 * kPi * out.dipole / lattice_.volume;
        out.dipole_energy = lattice_.volume * out.field * out.field / (8.0 * kPi);
        amplitude = -out.field * plane_distance_;
        out.dipole_density = amplitude * electrons;
    }
    // the constraint of the moments: those of the spheres, their fields and
    // energy
    // of collinear spins; the vectors of noncollinear ones in compute_noncollinear
    const std::size_t constrained = constraint_components_ == 1 ? targets_.size() : 0;
    if (constrained > 0) {
        sphere_moments<<<static_cast<unsigned>(constrained), kThreads>>>(
            sphere_offsets_.data(), sphere_points_.data(), sphere_weights_.data(), rho, rho + points, moments_.data());
        launched("the moments of the spheres");
        out.moments.resize(constrained);
        moments_.download(out.moments.data(), constrained);
        out.fields.resize(constrained);
        for (std::size_t a = 0; a < constrained; ++a) {
            out.moments[a] *= dv;
            const double off = out.moments[a] - targets_[a];
            out.fields[a] = multipliers_[a] + 2.0 * strength_ * off;
            out.constraint_energy += multipliers_[a] * off + strength_ * off * off;
            out.constraint_density += out.fields[a] * out.moments[a];
        }
        fields_.upload(out.fields.data(), constrained);
    }
    // the potential of each spin
    double* divergence = work_.data() + points;
    DeviceArray<double>& h = flux_;
    DeviceArray<Complex>& hcomp = flux_g_;
    DeviceArray<Complex>& div = div_;
    for (int s = 0; s < spins_; ++s) {
        const double* div_ptr = nullptr;
        if (gga) {
            h.reserve(3 * points);
            flux_kernel<<<blocks(points), kThreads>>>(points, s, grads_.data(), vs_.data(), h.data());
            launched("the flux of GGA");
            hcomp.reserve(3 * n);
            div.reserve(n);
            to_sphere(h.data(), hcomp.data(), 3);
            divergence_kernel<<<blocks(n), kThreads>>>(n, g_.data(), hcomp.data(), div.data());
            launched("the divergence");
            from_sphere(div.data(), divergence, 1);
            div_ptr = divergence;
        }
        combine_kernel<<<blocks(points), kThreads>>>(points, s, hartree, v_.data(), div_ptr,
                                                    hxc + static_cast<std::size_t>(s) * points);
        launched("the potential");
        if (dipole_axis_ >= 0) {
            add_scaled<<<blocks(points), kThreads>>>(points, amplitude, saw_.data(),
                                                     hxc + static_cast<std::size_t>(s) * points);
            launched("the dipole correction");
        }
        if (constrained > 0) {
            const std::size_t entries = sphere_points_.size();
            sphere_fields<<<blocks(entries), kThreads>>>(entries, sphere_points_.data(), sphere_atoms_.data(),
                                                         sphere_weights_.data(), fields_.data(), s == 0 ? 1.0 : -1.0,
                                                         hxc + static_cast<std::size_t>(s) * points);
            launched("the fields of the constraint");
        }
        dot_kernel<<<blocks(points), kThreads>>>(points, hxc + static_cast<std::size_t>(s) * points,
                                                 rho + static_cast<std::size_t>(s) * points, sum.data());
        launched("int V rho");
        out.hxc_density += dv * total(sum, blocks(points));
    }
    out.hxc_density += out.tau_density;
    return out;
}

// The potential does not feel a gradient correction dropped where the
// gradient vanishes; its change does, through the gradient of the change of
// the density. So vs there is its limit of no gradient, from two sigma
// lifted off zero (the limits of exchange and correlation nearly cancel for
// PBE without polarization, which one sigma alone would leave open)
void Potentials::limit_vs() {
    const std::size_t points = fft_.points();
    steps_.resize(points);
    shifted_sigma_.resize(3 * points);
    plus_v_.resize(2 * points);
    plus_vs_.resize(3 * points);
    minus_vs_.resize(3 * points);
    vs_limit_.resize(3 * points);
    DeviceArray<double> energy(points);
    for (int side = 0; side < 2; ++side) {
        lift_flat_sigma<<<blocks(points), kThreads>>>(points, spins_ == 2, side == 0 ? 1.0 : 2.0, rho_.data(),
                                                      sigma_.data(), steps_.data(), shifted_sigma_.data());
        launched("sigma lifted where the density is flat");
        evaluate_xc(functional_, points, rho_.data(), shifted_sigma_.data(), threshold_, energy.data(),
                    plus_v_.data(), side == 0 ? plus_vs_.data() : minus_vs_.data(), spins_ == 2);
    }
    choose_flat<<<blocks(3 * points), kThreads>>>(points, steps_.data(), vs_.data(), plus_vs_.data(),
                                                  minus_vs_.data(), vs_limit_.data());
    launched("vs where the density is flat");
}

void Potentials::respond(const double* rho, const double* drho, double* dhxc) {
    if (xc::meta(functional_)) throw std::invalid_argument("the response of a meta-GGA is not yet");
    const std::size_t points = fft_.points(), n = sphere_.size();
    DeviceArray<double> base(static_cast<std::size_t>(spins_) * points);
    compute(rho, base.data());  // the state at rho: its densities, gradients, sigma, v and vs
    // V_H of the change of the whole density
    components_.reserve(2 * n);
    if (spins_ == 2) {
        spare_.reserve(2 * n);
        to_sphere(drho, spare_.data(), 2);
        add_components<<<blocks(n), kThreads>>>(n, spare_.data(), spare_.data() + n, components_.data());
        launched("the total change of the density");
    } else {
        to_sphere(drho, components_.data(), 1);
    }
    DeviceArray<double>& sum = sum_;
    sum.reserve(std::max(blocks(n), blocks(points)) + 1);
    vh_.reserve(n);
    hartree_kernel<<<blocks(n), kThreads>>>(n, g_.data(), components_.data(), vh_.data(), sum.data());
    launched("the change of the Hartree potential");
    double* hartree = work_.data();
    from_sphere(vh_.data(), hartree, 1);
    // the changes of the inputs of each point
    drho_.resize(2 * points);
    change_densities<<<blocks(points), kThreads>>>(points, spins_, drho, drho_.data());
    launched("the changes of the spin densities");
    dsigma_.resize(3 * points);
    dsigma_.zero();
    const bool gga = xc::gradient(functional_);
    if (gga) {
        apart_.reserve(2 * points);
        apart_kernel<<<blocks(points), kThreads>>>(points, drho_.data(), apart_.data());
        launched("the changes apart");
        spare_.reserve(3 * n);
        Complex* dens = spare_.data();
        Complex* comp = spare_.data() + 2 * n;
        to_sphere(apart_.data(), dens, 2);
        dgrads_.resize(6 * points);
        for (int s = 0; s < 2; ++s)
            for (int j = 0; j < 3; ++j) {
                times_ig<<<blocks(n), kThreads>>>(n, j, g_.data(), dens + static_cast<std::size_t>(s) * n, comp);
                launched("the gradient of a change");
                from_sphere(comp, dgrads_.data() + static_cast<std::size_t>(3 * s + j) * points, 1);
            }
        sigma_change<<<blocks(points), kThreads>>>(points, grads_.data(), dgrads_.data(), dsigma_.data());
        launched("the change of sigma");
    }
    // dv and dvs, each point's central difference along its changes
    steps_.resize(points);
    shifted_.resize(2 * points);
    shifted_sigma_.resize(3 * points);
    plus_v_.resize(2 * points);
    plus_vs_.resize(3 * points);
    minus_v_.resize(2 * points);
    minus_vs_.resize(3 * points);
    DeviceArray<double> energy(points);
    for (int side = 0; side < 2; ++side) {
        const double sign = side == 0 ? 1.0 : -1.0;
        shift_inputs<<<blocks(points), kThreads>>>(points, spins_ == 2, rho_.data(), sigma_.data(), drho_.data(),
                                                   dsigma_.data(), sign, steps_.data(), shifted_.data(),
                                                   shifted_sigma_.data());
        launched("the inputs moved");
        evaluate_xc(functional_, points, shifted_.data(), shifted_sigma_.data(), threshold_, energy.data(),
                    side == 0 ? plus_v_.data() : minus_v_.data(), side == 0 ? plus_vs_.data() : minus_vs_.data(),
                    spins_ == 2);
    }
    DeviceArray<double> dv(2 * points), dvs(3 * points);
    central_change<<<blocks(2 * points), kThreads>>>(points, 2, plus_v_.data(), minus_v_.data(), steps_.data(),
                                                     dv.data());
    central_change<<<blocks(3 * points), kThreads>>>(points, 3, plus_vs_.data(), minus_vs_.data(), steps_.data(),
                                                     dvs.data());
    launched("the changes of v and vs");
    if (gga) limit_vs();
    // the change of the potential of each spin
    double* divergence = work_.data() + points;
    for (int s = 0; s < spins_; ++s) {
        const double* div_ptr = nullptr;
        if (gga) {
            flux_.reserve(3 * points);
            flux_change<<<blocks(points), kThreads>>>(points, s, grads_.data(), dgrads_.data(), vs_limit_.data(),
                                                      dvs.data(), flux_.data());
            launched("the change of the flux");
            flux_g_.reserve(3 * n);
            div_.reserve(n);
            to_sphere(flux_.data(), flux_g_.data(), 3);
            divergence_kernel<<<blocks(n), kThreads>>>(n, g_.data(), flux_g_.data(), div_.data());
            launched("the divergence of the change");
            from_sphere(div_.data(), divergence, 1);
            div_ptr = divergence;
        }
        combine_kernel<<<blocks(points), kThreads>>>(points, s, hartree, dv.data(), div_ptr,
                                                    dhxc + static_cast<std::size_t>(s) * points);
        launched("the change of the potential");
    }
}

void Potentials::respond_q(const double* rho, const Vec3& q, const Complex* drho, const Complex* dcore,
                           Complex* dhxc, Complex* dxc, bool prepared, std::size_t stride) {
    if (xc::meta(functional_)) throw std::invalid_argument("the response of a meta-GGA is not yet");
    if (spins_ == 2) {
        respond_q_spins(rho, q, drho, dcore, dhxc, dxc, prepared, stride);
        return;
    }
    const std::size_t points = fft_.points(), n = sphere_.size();
    if (!prepared) {  // the state at rho: its densities, gradients, sigma, v and vs
        DeviceArray<double> base(points);
        compute(rho, base.data());
    }
    const double scale = 1.0 / static_cast<double>(points);
    // V_H of the change of the density of the electrons
    boxes_.reserve(3 * points);
    check_cuda(cudaMemcpy(boxes_.data(), drho, points * sizeof(Complex), cudaMemcpyDeviceToDevice), "cudaMemcpy");
    fft_.to_reciprocal(boxes_.data(), 1);
    q_g_.reserve(4 * n);
    Complex* components = q_g_.data();
    gather(boxes_.data(), points, box_.data(), n, 1, scale, components);
    vh_.reserve(n);
    hartree_q_kernel<<<blocks(n), kThreads>>>(n, q[0], q[1], q[2], g_.data(), components, vh_.data());
    launched("the Hartree potential of a wave vector");
    // the change exchange and correlation see, with the core's
    q_total_.reserve(points);
    complex_sum<<<blocks(points), kThreads>>>(points, drho, dcore, q_total_.data());
    launched("the change of the density with the core");
    const bool gga = xc::gradient(functional_);
    dsigma_.resize(3 * points);
    dsigma_.zero();
    if (gga) {  // (grad + iq) of the periodic part
        check_cuda(cudaMemcpy(boxes_.data(), q_total_.data(), points * sizeof(Complex), cudaMemcpyDeviceToDevice),
                   "cudaMemcpy");
        fft_.to_reciprocal(boxes_.data(), 1);
        gather(boxes_.data(), points, box_.data(), n, 1, scale, components);
        for (int j = 0; j < 3; ++j)
            times_iqg<<<blocks(n), kThreads>>>(n, j, q[static_cast<std::size_t>(j)], g_.data(), components,
                                               components + static_cast<std::size_t>(1 + j) * n);
        launched("the gradient of a change");
        q_grads_.reserve(3 * points);
        scatter(components + n, n, box_.data(), nullptr, 3, q_grads_.data(), points);
        fft_.to_real(q_grads_.data(), 3);
        dgrads_.resize(6 * points);
        q_flux_.reserve(3 * points);
    }
    drho_.resize(2 * points);
    q_v_.reserve(points);
    if (!kernel_ready_) {
        // the derivatives of v and vs by the density and by sigma at rho,
        // central differences along each alone: the change of the potential
        // is then linear in that of the density, whatever its phase
        steps_.resize(points);
        shifted_.resize(2 * points);
        shifted_sigma_.resize(3 * points);
        plus_v_.resize(2 * points);
        plus_vs_.resize(3 * points);
        minus_v_.resize(2 * points);
        minus_vs_.resize(3 * points);
        DeviceArray<double> energy(points);
        for (int direction = 0; direction < (gga ? 2 : 1); ++direction) {
            DeviceArray<double>& out = direction == 0 ? by_rho_ : by_sigma_;
            out.resize(5 * points);
            for (int side = 0; side < 2; ++side) {
                move_inputs<<<blocks(points), kThreads>>>(points, direction, side == 0 ? 1.0 : -1.0, rho_.data(),
                                                          sigma_.data(), steps_.data(), shifted_.data(),
                                                          shifted_sigma_.data());
                launched("the inputs moved");
                evaluate_xc(functional_, points, shifted_.data(), shifted_sigma_.data(), threshold_, energy.data(),
                            side == 0 ? plus_v_.data() : minus_v_.data(),
                            side == 0 ? plus_vs_.data() : minus_vs_.data(), false);
            }
            central_change<<<blocks(2 * points), kThreads>>>(points, 2, plus_v_.data(), minus_v_.data(),
                                                             steps_.data(), out.data());
            central_change<<<blocks(3 * points), kThreads>>>(points, 3, plus_vs_.data(), minus_vs_.data(),
                                                             steps_.data(), out.data() + 2 * points);
            launched("the derivatives of v and vs");
        }
        if (gga) limit_vs();
        kernel_ready_ = true;
    }
    DeviceArray<double>& dv = q_dv_;
    DeviceArray<double>& dvs = q_dvs_;
    dv.resize(2 * points);
    dvs.resize(3 * points);
    for (int part = 0; part < 2; ++part) {
        part_changes<<<blocks(points), kThreads>>>(points, part, q_total_.data(), gga ? q_grads_.data() : nullptr,
                                                   drho_.data(), gga ? dgrads_.data() : nullptr);
        launched("a part of the change");
        if (gga) {
            sigma_change<<<blocks(points), kThreads>>>(points, grads_.data(), dgrads_.data(), dsigma_.data());
            launched("the change of sigma");
        }
        linear_change<<<blocks(points), kThreads>>>(points, by_rho_.data(), gga ? by_sigma_.data() : nullptr,
                                                    drho_.data(), dsigma_.data(), dv.data(), dvs.data());
        set_part<<<blocks(points), kThreads>>>(points, part, 2, 0, dv.data(), q_v_.data());
        launched("the changes of v and vs");
        if (gga) {
            flux_.reserve(3 * points);
            flux_change<<<blocks(points), kThreads>>>(points, 0, grads_.data(), dgrads_.data(), vs_limit_.data(),
                                                      dvs.data(), flux_.data());
            set_part<<<blocks(3 * points), kThreads>>>(3 * points, part, 0, 0, flux_.data(), q_flux_.data());
            launched("the change of the flux");
        }
    }
    // the part of exchange and correlation: dv - (grad + iq) . dh
    Complex* xc_g = components;  // the components of -div dh
    check_cuda(cudaMemset(xc_g, 0, n * sizeof(Complex)), "cudaMemset");
    if (gga) {
        fft_.to_reciprocal(q_flux_.data(), 3);
        gather(q_flux_.data(), points, box_.data(), n, 3, scale, components + n);
        subtract_divergence_q<<<blocks(n), kThreads>>>(n, q[0], q[1], q[2], g_.data(), components + n, xc_g);
        launched("the divergence of the change");
    }
    if (dxc != nullptr) {
        scatter(xc_g, n, box_.data(), nullptr, 1, boxes_.data(), points);
        fft_.to_real(boxes_.data(), 1);
        complex_sum<<<blocks(points), kThreads>>>(points, boxes_.data(), q_v_.data(), dxc);
        launched("the change of the potential of exchange and correlation");
    }
    add_components<<<blocks(n), kThreads>>>(n, xc_g, vh_.data(), xc_g);
    scatter(xc_g, n, box_.data(), nullptr, 1, boxes_.data(), points);
    fft_.to_real(boxes_.data(), 1);
    complex_sum<<<blocks(points), kThreads>>>(points, boxes_.data(), q_v_.data(), dhxc);
    launched("the change of the potential");
}

void Potentials::respond_q_spins(const double* rho, const Vec3& q, const Complex* drho, const Complex* dcore,
                                 Complex* dhxc, Complex* dxc, bool prepared, std::size_t stride) {
    const std::size_t points = fft_.points(), n = sphere_.size();
    if (stride == 0) stride = points;
    if (!prepared) {  // the state at rho: its densities, gradients, sigma, v and vs
        DeviceArray<double> base(2 * points);
        compute(rho, base.data());
    }
    const double scale = 1.0 / static_cast<double>(points);
    // V_H of the change of the density of the electrons of both spins
    boxes_.reserve(6 * points);
    complex_sum<<<blocks(points), kThreads>>>(points, drho, drho + stride, boxes_.data());
    launched("the change of the whole density");
    fft_.to_reciprocal(boxes_.data(), 1);
    q_g_.reserve(8 * n);
    Complex* components = q_g_.data();
    gather(boxes_.data(), points, box_.data(), n, 1, scale, components);
    vh_.reserve(n);
    hartree_q_kernel<<<blocks(n), kThreads>>>(n, q[0], q[1], q[2], g_.data(), components, vh_.data());
    launched("the Hartree potential of a wave vector");
    // the change exchange and correlation see of each spin, with half the core's
    q_total_.reserve(2 * points);
    for (std::size_t s = 0; s < 2; ++s)
        complex_axpy<<<blocks(points), kThreads>>>(points, drho + s * stride, 0.5, dcore,
                                                   q_total_.data() + s * points);
    launched("the changes of the densities with the core");
    const bool gga = xc::gradient(functional_);
    dsigma_.resize(3 * points);
    dsigma_.zero();
    if (gga) {  // (grad + iq) of the periodic parts
        check_cuda(cudaMemcpy(boxes_.data(), q_total_.data(), 2 * points * sizeof(Complex), cudaMemcpyDeviceToDevice),
                   "cudaMemcpy");
        fft_.to_reciprocal(boxes_.data(), 2);
        gather(boxes_.data(), points, box_.data(), n, 2, scale, components);
        for (std::size_t s = 0; s < 2; ++s)
            for (int j = 0; j < 3; ++j)
                times_iqg<<<blocks(n), kThreads>>>(n, j, q[static_cast<std::size_t>(j)], g_.data(),
                                                   components + s * n,
                                                   components + (2 + 3 * s + static_cast<std::size_t>(j)) * n);
        launched("the gradients of a change");
        q_grads_.reserve(6 * points);
        scatter(components + 2 * n, n, box_.data(), nullptr, 6, q_grads_.data(), points);
        fft_.to_real(q_grads_.data(), 6);
        dgrads_.resize(6 * points);
        q_flux_.reserve(6 * points);
    }
    drho_.resize(2 * points);
    q_v_.reserve(2 * points);
    const int inputs = gga ? 5 : 2;
    if (!kernel_ready_) {
        // the derivatives of v and vs by each density and each sigma at rho,
        // central differences along each alone: the change of the potential
        // is then linear in that of the densities, whatever its phase
        steps_.resize(points);
        shifted_.resize(2 * points);
        shifted_sigma_.resize(3 * points);
        plus_v_.resize(2 * points);
        plus_vs_.resize(3 * points);
        minus_v_.resize(2 * points);
        minus_vs_.resize(3 * points);
        by_spin_.resize(25 * points);
        DeviceArray<double> energy(points);
        for (int direction = 0; direction < inputs; ++direction) {
            double* out = by_spin_.data() + static_cast<std::size_t>(direction) * 5 * points;
            for (int side = 0; side < 2; ++side) {
                move_spin_inputs<<<blocks(points), kThreads>>>(points, direction, side == 0 ? 1.0 : -1.0, rho_.data(),
                                                               sigma_.data(), steps_.data(), shifted_.data(),
                                                               shifted_sigma_.data());
                launched("the inputs moved");
                evaluate_xc(functional_, points, shifted_.data(), shifted_sigma_.data(), threshold_, energy.data(),
                            side == 0 ? plus_v_.data() : minus_v_.data(),
                            side == 0 ? plus_vs_.data() : minus_vs_.data(), true);
            }
            central_change<<<blocks(2 * points), kThreads>>>(points, 2, plus_v_.data(), minus_v_.data(),
                                                             steps_.data(), out);
            central_change<<<blocks(3 * points), kThreads>>>(points, 3, plus_vs_.data(), minus_vs_.data(),
                                                             steps_.data(), out + 2 * points);
            launched("the derivatives of v and vs");
        }
        if (gga) limit_vs();
        kernel_ready_ = true;
    }
    DeviceArray<double>& dv = q_dv_;
    DeviceArray<double>& dvs = q_dvs_;
    dv.resize(2 * points);
    dvs.resize(3 * points);
    for (int part = 0; part < 2; ++part) {
        spin_part_changes<<<blocks(points), kThreads>>>(points, part, q_total_.data(),
                                                        gga ? q_grads_.data() : nullptr, drho_.data(),
                                                        gga ? dgrads_.data() : nullptr);
        launched("a part of the changes");
        if (gga) {
            sigma_change<<<blocks(points), kThreads>>>(points, grads_.data(), dgrads_.data(), dsigma_.data());
            launched("the change of sigma");
        }
        linear_spin_change<<<blocks(points), kThreads>>>(points, inputs, by_spin_.data(), drho_.data(),
                                                         dsigma_.data(), dv.data(), dvs.data());
        launched("the changes of v and vs");
        for (int s = 0; s < 2; ++s) {
            set_part<<<blocks(points), kThreads>>>(points, part, 2, s, dv.data(),
                                                   q_v_.data() + static_cast<std::size_t>(s) * points);
            if (gga) {
                flux_.reserve(3 * points);
                flux_change<<<blocks(points), kThreads>>>(points, s, grads_.data(), dgrads_.data(), vs_limit_.data(),
                                                          dvs.data(), flux_.data());
                set_part<<<blocks(3 * points), kThreads>>>(3 * points, part, 0, 0, flux_.data(),
                                                           q_flux_.data() + static_cast<std::size_t>(3 * s) * points);
            }
            launched("the change of the flux");
        }
    }
    // the part of exchange and correlation of each spin: dv - (grad + iq) . dh
    Complex* xc_g = components;  // the components of -div dh
    if (gga) {
        fft_.to_reciprocal(q_flux_.data(), 6);
        gather(q_flux_.data(), points, box_.data(), n, 6, scale, components + n);
    }
    for (std::size_t s = 0; s < 2; ++s) {
        check_cuda(cudaMemset(xc_g, 0, n * sizeof(Complex)), "cudaMemset");
        if (gga) {
            subtract_divergence_q<<<blocks(n), kThreads>>>(n, q[0], q[1], q[2], g_.data(),
                                                           components + (1 + 3 * s) * n, xc_g);
            launched("the divergence of the change");
        }
        if (dxc != nullptr) {
            scatter(xc_g, n, box_.data(), nullptr, 1, boxes_.data(), points);
            fft_.to_real(boxes_.data(), 1);
            complex_sum<<<blocks(points), kThreads>>>(points, boxes_.data(), q_v_.data() + s * points,
                                                      dxc + s * stride);
            launched("the change of the potential of exchange and correlation");
        }
        add_components<<<blocks(n), kThreads>>>(n, xc_g, vh_.data(), xc_g);
        scatter(xc_g, n, box_.data(), nullptr, 1, boxes_.data(), points);
        fft_.to_real(boxes_.data(), 1);
        complex_sum<<<blocks(points), kThreads>>>(points, boxes_.data(), q_v_.data() + s * points, dhxc + s * stride);
        launched("the change of the potential");
    }
}

double Potentials::integral(const double* a, const double* b, int count) {
    const std::size_t points = fft_.points();
    const std::size_t n = points * static_cast<std::size_t>(count);
    DeviceArray<double>& sum = sum_;
    sum.reserve(blocks(n) + 1);
    dot_kernel<<<blocks(n), kThreads>>>(n, a, b, sum.data());  // b null: the integral of a
    launched("an integral");
    return lattice_.volume / static_cast<double>(points) * total(sum, blocks(n));
}

std::array<double, 6> Potentials::gga_strain() const {
    std::array<double, 6> out{};
    if (!xc::gradient(functional_)) return out;
    const std::size_t points = fft_.points();
    const unsigned grid = std::min<unsigned>(blocks(points), 1024u);
    DeviceArray<double> sums(6 * (static_cast<std::size_t>(grid) + 1));
    if (multicollinear_) {
        // the gradients, then the fluxes after the energy and dE/dn, dE/dm
        const double* grads = mc_.data();
        multicollinear_stress_kernel<<<grid, kThreads>>>(points, grads, grads + 17 * points, sums.data());
    } else {
        if (grads_.size() < 6 * points || vs_.size() < 3 * points) throw std::logic_error("no potential computed");
        gga_stress_kernel<<<grid, kThreads>>>(points, grads_.data(), vs_.data(), sums.data());
    }
    launched("the stress of GGA");
    ordered_sums<6>(static_cast<int>(grid), sums.data(), out.data());
    const double dv = lattice_.volume / static_cast<double>(points);
    for (double& x : out) x *= -dv;
    return out;
}

}  // namespace mdapy::dft
