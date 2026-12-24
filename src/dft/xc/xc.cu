// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "dft/core/check.h"
#include "dft/xc/hse.h"
#include "dft/xc/r2scan.h"
#include "dft/xc/xc.h"

#include <stdexcept>

namespace mdapy::dft {

namespace {

constexpr unsigned kXcThreads = 128;  // of a block of the kernels below

__global__ void MDAPY_BOUNDS(kXcThreads) xc_kernel(Functional functional, std::size_t count, const double* rho,
                                                   const double* sigma, double threshold, double* f, double* v,
                                                   double* vs) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= count) return;
    const double n[2] = {rho[2 * i], rho[2 * i + 1]}, g[3] = {sigma[3 * i], sigma[3 * i + 1], sigma[3 * i + 2]};
    const xc::PointEnergy e = xc::point_energy(functional, n, g, threshold);
    f[i] = e.f;
    for (int s = 0; s < 2; ++s) v[2 * i + s] = e.d[s];
    for (int c = 0; c < 3; ++c) vs[3 * i + c] = e.d[2 + c];
}

__global__ void MDAPY_BOUNDS(kXcThreads) second_kernel(Functional functional, std::size_t count, const double* rho,
                                                       const double* sigma, double threshold, bool polarized,
                                                       double* by) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= count) return;
    const double n[2] = {rho[2 * i], rho[2 * i + 1]}, g[3] = {sigma[3 * i], sigma[3 * i + 1], sigma[3 * i + 2]};
    double h[25];
    xc::point_second(functional, n, g, threshold, h);
    const int inputs = xc::gradient(functional) ? 5 : 2;
    auto put = [&](int direction, int out, double value) {
        const std::size_t at = static_cast<std::size_t>(5 * direction) * count;
        by[at + (out < 2 ? 2 * i + out : 2 * count + 3 * i + out - 2)] = value;
    };
    for (int out = 0; out < 5; ++out) {
        if (polarized) {
            for (int d = 0; d < inputs; ++d) put(d, out, h[5 * out + d]);
        } else {
            put(0, out, h[5 * out] + h[5 * out + 1]);
            if (inputs == 5) put(1, out, h[5 * out + 2] + h[5 * out + 3] + h[5 * out + 4]);
        }
    }
}

__global__ void MDAPY_BOUNDS(kXcThreads) meta_kernel(std::size_t count, const double* rho, const double* sigma,
                                                     const double* tau, bool polarized, double* f, double* v,
                                                     double* vs, double* vt) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= count) return;
    f[i] = 0.0;
    for (int k = 0; k < 2; ++k) v[2 * i + k] = vt[2 * i + k] = 0.0;
    for (int k = 0; k < 3; ++k) vs[3 * i + k] = 0.0;
    const double floor = 1e-12;  // libxc's density threshold as QE sets it
    double in[7];
    // the energy is that of |n|: its derivative by n takes the sign of n
    double sign_u = 1.0, sign_d = 1.0;
    if (polarized) {
        const double u = fabs(rho[2 * i]), d = fabs(rho[2 * i + 1]);
        if (u + d < floor) return;
        if (rho[2 * i] < 0.0) sign_u = -1.0;
        if (rho[2 * i + 1] < 0.0) sign_d = -1.0;
        in[0] = fmax(u, floor);
        in[1] = fmax(d, floor);
        in[2] = fmax(sigma[3 * i], 1e-24);
        in[4] = fmax(sigma[3 * i + 2], 1e-24);
        const double half = 0.5 * (in[2] + in[4]);
        in[3] = fmin(fmax(sigma[3 * i + 1], -half), half);
        in[5] = fmax(tau[2 * i], 1e-10);
        in[6] = fmax(tau[2 * i + 1], 1e-10);
    } else {
        const double n = fabs(rho[2 * i] + rho[2 * i + 1]);
        if (n < floor) return;
        if (rho[2 * i] + rho[2 * i + 1] < 0.0) sign_u = sign_d = -1.0;
        const double g2 = fmax(sigma[3 * i] + 2.0 * sigma[3 * i + 1] + sigma[3 * i + 2], 1e-24);
        const double t = fmax(tau[2 * i] + tau[2 * i + 1], 1e-12);
        in[0] = in[1] = 0.5 * fmax(n, floor);
        in[2] = in[3] = in[4] = 0.25 * g2;
        in[5] = in[6] = 0.5 * t;
    }
    using D7 = Dual<7>;
    D7 x[7];
    for (int k = 0; k < 7; ++k) x[k] = D7::input(in[k], k);
    D7 e = xc::r2scan::correlation(x[0], x[1], x[2] + 2.0 * x[3] + x[4], x[5] + x[6]);
    if (in[0] > floor) e = e + xc::r2scan::exchange_spin(x[0], x[2], x[5]);
    if (in[1] > floor) e = e + xc::r2scan::exchange_spin(x[1], x[4], x[6]);
    f[i] = e.v;
    v[2 * i] = sign_u * e.d[0];
    v[2 * i + 1] = sign_d * e.d[1];
    vs[3 * i] = e.d[2];
    vs[3 * i + 1] = e.d[3];
    vs[3 * i + 2] = e.d[4];
    // nor does it change with tau below its floor, as beside a core whose tau
    // the grid does not resolve
    const double both = tau[2 * i] + tau[2 * i + 1];
    vt[2 * i] = (polarized ? tau[2 * i] < 1e-10 : both < 1e-12) ? 0.0 : e.d[5];
    vt[2 * i + 1] = (polarized ? tau[2 * i + 1] < 1e-10 : both < 1e-12) ? 0.0 : e.d[6];
}

__global__ void MDAPY_BOUNDS(kXcThreads)
    noncollinear_gga_kernel(Functional functional, std::size_t count, const double* rho, const double* core,
                            const double* grad_n, const double* grad_m, const double* directions, int pairs,
                            double threshold, bool lda, double* f, double* vn, double* vm, double* hn, double* hm) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= count) return;
    const double n = rho[i] + (core == nullptr ? 0.0 : core[i]);
    double m[3], gn[3], gm[9];
    for (int k = 0; k < 3; ++k) {
        m[k] = rho[static_cast<std::size_t>(k + 1) * count + i];
        gn[k] = grad_n[static_cast<std::size_t>(k) * count + i];
    }
    for (int k = 0; k < 9; ++k) gm[k] = grad_m[static_cast<std::size_t>(k) * count + i];
    const double mag = ::sqrt(m[0] * m[0] + m[1] * m[1] + m[2] * m[2]);
    // the LDA part and the correlation of the densities along m, as
    // xc::point_energy's of n_up and n_down
    const double spin[2] = {0.5 * (n + mag), 0.5 * (n - mag)};
    double out = 0.0, vs[2] = {0.0, 0.0}, flux = 0.0;  // flux: the derivative by |grad N|^2
    for (int s = 0; s < 2 && lda; ++s) {
        if (!(fabs(spin[s]) > 0.5 * threshold)) continue;
        using D1 = Dual<1>;
        const D1 r = D1::input(spin[s], 0), e = spin[s] < 0.0 ? -xc::slater_spin(-r) : xc::slater_spin(r);
        out += e.v;
        vs[s] += e.d[0];
    }
    if (fabs(spin[0]) > 0.5 * threshold || fabs(spin[1]) > 0.5 * threshold) {
        using D3 = Dual<3>;
        const double grad2 = gn[0] * gn[0] + gn[1] * gn[1] + gn[2] * gn[2];
        const D3 e = xc::correlation(functional, D3::input(spin[0], 0), D3::input(spin[1], 1), D3::input(grad2, 2),
                                     lda, true);
        out += e.v;
        vs[0] += e.d[0];
        vs[1] += e.d[1];
        flux = e.d[2];
    }
    const xc::Multicollinear x = xc::noncollinear_exchange(n, m, gn, gm, xc::exchange_mu(functional),
                                                           xc::hybrid(functional), directions, pairs, threshold);
    // up and down along m to n and m: (v_up + v_dn) / 2 and (v_up - v_dn) / 2 m / |m|
    const double along = mag > 1e-20 ? 0.5 * (vs[0] - vs[1]) / mag : 0.0;
    f[i] = out + x.energy;
    vn[i] = 0.5 * (vs[0] + vs[1]) + x.dn;
    for (int k = 0; k < 3; ++k) {
        vm[static_cast<std::size_t>(k) * count + i] = along * m[k] + x.dm[k];
        hn[static_cast<std::size_t>(k) * count + i] = 2.0 * flux * gn[k] + x.hn[k];
    }
    for (int k = 0; k < 9; ++k) hm[static_cast<std::size_t>(k) * count + i] = x.hm[k];
}

}  // namespace

std::vector<double> multicollinear_directions(int order) {
    if (order < 2 || order % 2 != 0) throw std::invalid_argument("the order of the directions is even");
    // the nodes of Gauss-Legendre in (0, 1), by Newton's method from
    // cos(pi (i + 3/4) / (order + 1/2))
    std::vector<double> t, w;
    for (int i = 0; i < order / 2; ++i) {
        double x = std::cos(xc::kPi * (i + 0.75) / (order + 0.5)), derivative = 1.0;
        for (int step = 0; step < 100; ++step) {
            double p0 = 1.0, p1 = x;  // P_0, P_1, ..., P_order at x
            for (int l = 2; l <= order; ++l) {
                const double p2 = ((2.0 * l - 1.0) * x * p1 - (l - 1.0) * p0) / l;
                p0 = p1;
                p1 = p2;
            }
            derivative = order * (x * p1 - p0) / (x * x - 1.0);
            const double dx = p1 / derivative;
            x -= dx;
            if (std::fabs(dx) < 1e-16) break;
        }
        t.push_back(x);
        w.push_back(2.0 / ((1.0 - x * x) * derivative * derivative));
    }
    // weights over the half: w / 2 of t times 1 / angles; pairs count both
    // halves, 2 of that
    const int angles = 2 * order;
    std::vector<double> out;
    for (std::size_t i = 0; i < t.size(); ++i)
        for (int j = 0; j < angles; ++j) {
            const double phi = 2.0 * xc::kPi * (j + 0.5) / angles, sine = std::sqrt(1.0 - t[i] * t[i]);
            out.insert(out.end(), {sine * std::cos(phi), sine * std::sin(phi), t[i], w[i] / angles});
        }
    return out;
}

void evaluate_noncollinear_gga(Functional functional, std::size_t count, const double* rho, const double* core,
                               const double* grad_n, const double* grad_m, const double* directions, int pairs,
                               double threshold, double* f, double* vn, double* vm, double* hn, double* hm,
                               bool lda) {
    if (!xc::gradient(functional) || xc::meta(functional))
        throw std::invalid_argument("the multi-collinear gradient correction takes PBE, PBEsol and HSE06");
    if (count == 0) return;
    const unsigned threads = kXcThreads;
    const unsigned blocks = static_cast<unsigned>((count + threads - 1) / threads);
    noncollinear_gga_kernel<<<blocks, threads>>>(functional, count, rho, core, grad_n, grad_m, directions, pairs,
                                                 threshold, lda, f, vn, vm, hn, hm);
    check_cuda(cudaGetLastError(), "the noncollinear GGA kernel");
}

void evaluate_meta(Functional functional, std::size_t count, const double* rho, const double* sigma, const double* tau,
                   double* f, double* v, double* vs, double* vt, bool polarized) {
    if (!xc::meta(functional)) throw std::invalid_argument("not a meta-GGA");
    if (count == 0) return;
    const unsigned threads = kXcThreads;
    const unsigned blocks = static_cast<unsigned>((count + threads - 1) / threads);
    meta_kernel<<<blocks, threads>>>(count, rho, sigma, tau, polarized, f, v, vs, vt);
    check_cuda(cudaGetLastError(), "the meta-GGA kernel");
}

void evaluate_xc(Functional functional, std::size_t count, const double* rho, const double* sigma,
                 double threshold, double* f, double* v, double* vs) {
    if (xc::meta(functional)) throw std::invalid_argument("a meta-GGA takes the kinetic energy density: evaluate_meta");
    if (xc::thermal_functional(functional))
        throw std::invalid_argument("a functional of the electron temperature takes it: evaluate_thermal");
    if (count == 0) return;
    const unsigned threads = kXcThreads;
    const unsigned blocks = static_cast<unsigned>((count + threads - 1) / threads);
    xc_kernel<<<blocks, threads>>>(functional, count, rho, sigma, threshold, f, v, vs);
    check_cuda(cudaGetLastError(), "the exchange-correlation kernel");
}

void evaluate_xc_second(Functional functional, std::size_t count, const double* rho, const double* sigma,
                        double threshold, bool polarized, double* by) {
    if (xc::meta(functional)) throw std::invalid_argument("the second derivatives of a meta-GGA are not yet");
    if (xc::thermal_functional(functional))
        throw std::invalid_argument("the second derivatives of a functional of the electron temperature are not yet");
    if (count == 0) return;
    const unsigned threads = kXcThreads;
    const unsigned blocks = static_cast<unsigned>((count + threads - 1) / threads);
    second_kernel<<<blocks, threads>>>(functional, count, rho, sigma, threshold, polarized, by);
    check_cuda(cudaGetLastError(), "the kernel of the second derivatives");
}

}  // namespace mdapy::dft
