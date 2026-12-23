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
                                                   const double* sigma, double threshold, bool polarized,
                                                   bool signed_gradient, double* f, double* v, double* vs) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= count) return;
    const double up0 = rho[2 * i], down0 = rho[2 * i + 1];
    double out = 0.0, vu = 0.0, vd = 0.0, suu = 0.0, sud = 0.0, sdd = 0.0;
    const double n = up0 + down0, an = fabs(n), sign = n < 0.0 ? -1.0 : 1.0;
    if (an > threshold) {
        // LDA at |n| and zeta within [-1, 1]
        const double edge = 1.0 - 1e-12;
        double zeta = (up0 - down0) / an;
        zeta = zeta > edge ? edge : (zeta < -edge ? -edge : zeta);
        using D2 = Dual<2>;
        const D2 lda = xc::lda_energy(functional, D2::input(0.5 * an * (1.0 + zeta), 0),
                                      D2::input(0.5 * an * (1.0 - zeta), 1));
        out = sign * lda.v;
        vu = lda.d[0];
        vd = lda.d[1];
        if (xc::gradient(functional)) {
            const double mu = xc::exchange_mu(functional);
            const double s_uu = sigma[3 * i], s_ud = sigma[3 * i + 1], s_dd = sigma[3 * i + 2];
            const double grad2 = s_uu + 2.0 * s_ud + s_dd;
            using D3 = Dual<3>;
            if (!polarized) {
                // the gradient corrections where |grad n|^2 > 1e-10; the
                // short-range exchange of a hybrid, which does not vanish
                // with the gradient, everywhere (at 1e-10 below that)
                const bool steep = grad2 > 1e-10;
                if (an > 1e-6 && (steep || xc::hybrid(functional))) {
                    // of n and |grad n|^2, the exchange of each half by spin scaling
                    const D3 nn = D3::input(an, 0), g2 = steep ? D3::input(grad2, 1) : D3(1e-10);
                    D3 e = steep ? 2.0 * xc::exchange_gradient(0.5 * nn, 0.25 * g2, mu) +
                                       xc::correlation_gradient(functional, nn, D3(0.0), g2)
                                 : D3(0.0);
                    if (xc::hybrid(functional))  // less a share of the short-range PBE exchange
                        e = e - xc::kHseFraction * xc::hse::short_range_exchange(nn, g2, xc::kHseScreening);
                    // the derivatives of that energy: of sign e(|n|) by sigma
                    // with the sign, of e(|n|) by n with the sign (where n < 0)
                    const double by_n = signed_gradient ? 1.0 : sign, by_sigma = signed_gradient ? sign : 1.0;
                    out += (signed_gradient ? sign : 1.0) * e.v;
                    vu += by_n * e.d[0];
                    vd += by_n * e.d[0];
                    suu += by_sigma * e.d[1];
                    sud += 2.0 * by_sigma * e.d[1];
                    sdd += by_sigma * e.d[1];
                }
            } else {
                // exchange where n > 1e-10, of each spin above 1e-10: its
                // gradient correction where |grad n_s|^2 > 1e-20, the
                // short-range exchange of a hybrid everywhere
                if (n > 1e-10 && up0 > 1e-10 && (s_uu > 1e-20 || xc::hybrid(functional))) {
                    const D3 e = xc::spin_exchange(D3::input(up0, 0), D3::input(s_uu, 1), mu, xc::hybrid(functional));
                    out += e.v;
                    vu += e.d[0];
                    suu += e.d[1];
                }
                if (n > 1e-10 && down0 > 1e-10 && (s_dd > 1e-20 || xc::hybrid(functional))) {
                    const D3 e = xc::spin_exchange(D3::input(down0, 0), D3::input(s_dd, 1), mu, xc::hybrid(functional));
                    out += e.v;
                    vd += e.d[0];
                    sdd += e.d[1];
                }
                // correlation where n (not |n|) > 1e-6
                if (n > 1e-6 && grad2 > 1e-12) {
                    const double zc = 1.0 - 1e-6;
                    using D5 = Dual<5>;
                    const D5 u = D5::input(up0, 0), d = D5::input(down0, 1);
                    const D5 nn = u + d;
                    D5 z = (u - d) / nn;
                    if (z.v > zc) z = D5(zc);
                    if (z.v < -zc) z = D5(-zc);
                    const D5 g2 = D5::input(s_uu, 2) + 2.0 * D5::input(s_ud, 3) + D5::input(s_dd, 4);
                    const D5 e = xc::correlation_gradient(functional, nn, z, g2);
                    out += e.v;
                    vu += e.d[0];
                    vd += e.d[1];
                    suu += e.d[2];
                    sud += e.d[3];
                    sdd += e.d[4];
                }
            }
        }
    }
    f[i] = out;
    v[2 * i] = vu;
    v[2 * i + 1] = vd;
    vs[3 * i] = suu;
    vs[3 * i + 1] = sud;
    vs[3 * i + 2] = sdd;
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
    // the LDA part and the gradient correction of correlation of the
    // densities along m, as xc_kernel's of n_up and n_down
    const double up0 = 0.5 * (n + mag), down0 = 0.5 * (n - mag);
    double out = 0.0, vu = 0.0, vd = 0.0, flux = 0.0;  // flux: the derivative by |grad N|^2
    const double an = fabs(n), sign = n < 0.0 ? -1.0 : 1.0;
    xc::Multicollinear x;
    if (an > threshold) {
        if (lda) {
            const double edge = 1.0 - 1e-12;
            double zeta = (up0 - down0) / an;
            zeta = zeta > edge ? edge : (zeta < -edge ? -edge : zeta);
            using D2 = Dual<2>;
            const D2 local = xc::lda_energy(functional, D2::input(0.5 * an * (1.0 + zeta), 0),
                                            D2::input(0.5 * an * (1.0 - zeta), 1));
            out = sign * local.v;
            vu = local.d[0];
            vd = local.d[1];
        }
        const double grad2 = gn[0] * gn[0] + gn[1] * gn[1] + gn[2] * gn[2];
        if (n > 1e-6 && grad2 > 1e-12) {
            const double zc = 1.0 - 1e-6;
            using D3 = Dual<3>;
            const D3 u = D3::input(up0, 0), d = D3::input(down0, 1);
            const D3 nn = u + d;
            D3 z = (u - d) / nn;
            if (z.v > zc) z = D3(zc);
            if (z.v < -zc) z = D3(-zc);
            const D3 e = xc::correlation_gradient(functional, nn, z, D3::input(grad2, 2));
            out += e.v;
            vu += e.d[0];
            vd += e.d[1];
            flux = e.d[2];
        }
        x = xc::noncollinear_exchange(n, m, gn, gm, xc::exchange_mu(functional), xc::hybrid(functional), directions,
                                      pairs);
    }
    // up and down along m to n and m: (vu + vd) / 2 and (vu - vd) / 2 m / |m|
    const double along = mag > 1e-20 ? 0.5 * (vu - vd) / mag : 0.0;
    f[i] = out + x.energy;
    vn[i] = 0.5 * (vu + vd) + x.dn;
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
                 double threshold, double* f, double* v, double* vs, bool polarized, bool signed_gradient) {
    if (xc::meta(functional)) throw std::invalid_argument("a meta-GGA takes the kinetic energy density: evaluate_meta");
    if (count == 0) return;
    const unsigned threads = kXcThreads;
    const unsigned blocks = static_cast<unsigned>((count + threads - 1) / threads);
    xc_kernel<<<blocks, threads>>>(functional, count, rho, sigma, threshold, polarized, signed_gradient, f, v,
                                   vs);
    check_cuda(cudaGetLastError(), "the exchange-correlation kernel");
}

}  // namespace mdapy::dft
