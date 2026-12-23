// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The one-center terms of PAW on the GPU, as Quantum ESPRESSO 7.6 takes them
// (PAW_potential). From the occupations becsum_ab of the pairs a <= b of the
// projector functions of an atom (2 Re off the diagonal), its densities on its
// radial mesh,
//   n_LM(r) = sum_ab becsum_ab G(LM, a, b) phi_a(r) phi_b(r)              (AE)
//   n~_LM(r) = sum_ab becsum_ab G(LM, a, b) (phi~_a phi~_b + r^2 Q^L_ab)(r)  (PS)
// (r^2 times the density, G the Gaunt coefficients of the real harmonics), and
// for each of the two:
//   - the Hartree potential of each LM by Numerov's method on the logarithmic
//     mesh, and E_H = 1/2 sum_LM int v_LM n_LM dr;
//   - XC on the directions of the quadrature (with the core charge), the
//     gradients of GGA from the radial derivative of three points and the
//     angular derivatives of the harmonics, the potential of GGA by the
//     divergence of its flux expanded to two more l;
//     of a meta-GGA (or weak) without a divergence, D as the exact derivative
//     of E_xc as it is summed on the points,
//       dE = sum w (v dn + dE/d(grad n) . grad(dn) + V_tau dtau),
//     the kinetic energy densities tau_LM of the pairs as the densities;
//   - D_ab = sum_LM G(LM, a, b) int (v_H + v_xc,s)_LM F_ab,L dr up to kkbeta.
// E^1 = E_H + E_xc of AE less PS, and D^1 - D~^1 likewise. Integrals by
// Simpson's rule of the weights given. The atoms of a species go in chunks
// that keep the work arrays near half a gigabyte.
//
// Of noncollinear spins (four sets: n and the magnetization mx, my, mz, as
// Quantum ESPRESSO's nspin_mag = 4), the Hartree term of n alone, the core
// with n; LDA of (n +- |m|) / 2 on the directions, its potential V and
// B = (v_up - v_down) / 2 along m (none, nor energy, where |m| <= 1e-12);
// the gradient correction of GGA that of the multi-collinear approach
// (evaluate_noncollinear_gga), of n and m expanded again in the harmonics of
// the density, its potentials dE/dn - div dE/d(grad N) and dE/dm_k - div
// dE/d(grad m_k) as the grid's (Potentials::compute_noncollinear); or, with
// spin-orbit coupling (set_axis), as QE's PAW_gcxc_potential of the up and
// down densities (n +- g) / 2 expanded again in those harmonics, g =
// xc::smooth_signed_size, the field (v_up - v_down) / 2 along dg/dm.

#pragma once

#include "dft/core/portable.h"

#include <vector>

#include "dft/blas/blas.h"
#include "dft/core/device.h"
#include "dft/xc/xc.h"

namespace mdapy::dft {

// The one-center data of a species (mdapy.calculators._dft.paw.onecenter);
// mesh 0 for a species without PAW.
struct SpeciesOneCenter {
    int mesh = 0, kkbeta = 0, lmax_rho = 0;
    int l2 = 0, lh = 0, nx = 0;  // (lmax_rho + 1)^2, with the extra l of GGA, directions
    int functions = 0;           // the projector functions w; their pairs w (w + 1) / 2
    int radial = 0;              // the radial pairs Q
    double dx = 0.0;             // of the logarithmic mesh
    std::vector<double> r, whole, inner;          // (mesh): the mesh, Simpson's weights over it and to kkbeta
    std::vector<double> ww, sin_theta, cos_theta;  // (nx)
    std::vector<double> ylm, dylmt, dylmp;        // (nx, lh): Y, dY/dtheta, dY/dphi / sin(theta)
    std::vector<double> ae;                       // (Q, mesh) phi_p phi_q
    std::vector<double> ps;                       // (Q, lmax_rho + 1, mesh) phi~_p phi~_q + r^2 Q^L_pq
    std::vector<double> coef;                     // (pairs, l2) G(LM, a, b)
    std::vector<int> pair;                        // (pairs) the radial pair of each
    std::vector<double> ae_core, ps_core;         // (mesh)
    // of a fully relativistic dataset, (Q, mesh) the products of the small
    // components of the AE partial waves, which ae holds too, and the angle
    // phi (nx) of each direction: of noncollinear spins the magnetization of
    // the small components m_s turns to m_s - 2 (m_s . r^) r^, as Quantum
    // ESPRESSO's add_small_mag and compute_g (PRB 82, 075116); empty for none
    std::vector<double> small, phi;
    // of a meta-GGA, r^2 times the kinetic energy densities of the pairs, (Q,
    // lmax_rho + 1, mesh), and those of the cores (mesh); else empty
    std::vector<double> ae_tau, ps_tau, ae_core_tau, ps_core_tau;
    // of a hybrid functional, (pairs, pairs) the one-center Fock kernel of the
    // pairs a <= b (paw.fock_kernel); empty for none
    std::vector<double> fock;
    int pairs() const { return functions * (functions + 1) / 2; }
};

struct OneCenterEnergies {
    double hartree_ae = 0.0, xc_ae = 0.0, hartree_ps = 0.0, xc_ps = 0.0;
    double total() const { return hartree_ae + xc_ae - hartree_ps - xc_ps; }
};

class OneCenter {
public:
    // species by index, mesh 0 without PAW; the species of each atom and the
    // projector functions of each atom, whose pairs pack becsum and D; weak: D
    // of LDA and GGA too as the derivative of the sum over the points, for the
    // tests
    OneCenter(std::vector<SpeciesOneCenter> species, std::vector<int> atom_species, std::vector<int> widths,
              int spins, Functional functional, double threshold, Kernels kernels = Kernels::Mdapy, bool weak = false);
    ~OneCenter();
    OneCenter(const OneCenter&) = delete;
    OneCenter& operator=(const OneCenter&) = delete;

    // E^1 of all atoms and D (each spin, the pairs of all atoms, zero for
    // those without PAW) of the occupations becsum (each spin, likewise). Of
    // ranks processes that share the work, rank takes a part of the atoms of
    // each species alone, the others zero in D: the sums over the processes
    // make the whole.
    double compute(const std::vector<std::vector<double>>& becsum, std::vector<std::vector<double>>& d,
                   OneCenterEnergies* parts = nullptr, int rank = 0, int ranks = 1);
    // of noncollinear spins with spin-orbit coupling, the axis u and terms >=
    // 0: the gradient correction of (n +- g) / 2 and its field along dg/dm,
    // g the smooth signed size of xc::smooth_signed_size about u; null or
    // terms < 0 (the default) for the multi-collinear gradient correction
    void set_axis(const double* axis, int terms = -1);

private:
    struct Device {
        DeviceArray<double> r, sqr, whole, inner, ww, sin_theta, ylm, wwylm, dylmt, dylmp, angular, ae, ps, coef;
        DeviceArray<int> pair, ell;
        DeviceArray<double> ae_core, ps_core;
        DeviceArray<double> small, hat;  // of SpeciesOneCenter::small, and r^ (nx, 3)
        // of the weak form: w dY/dphi / sin(theta) and w dY/dtheta (nx, lh), r^2 d(F / r^2)/dr of ae and ps,
        // and of a meta-GGA the kinetic energy densities
        DeviceArray<double> wdylmp, wdylmt, ae_slope, ps_slope, ae_tau, ps_tau, ae_core_tau, ps_core_tau;
    };
    void chunk(int species, const std::vector<int>& atoms, const std::vector<std::vector<double>>& becsum,
               std::vector<std::vector<double>>& d, OneCenterEnergies& energies);
    void noncollinear_chunk(int species, const std::vector<int>& atoms,
                            const std::vector<std::vector<double>>& becsum, std::vector<std::vector<double>>& d,
                            OneCenterEnergies& energies);
    void gemm(bool trans_b, int m, int n, int k, const double* a, int lda, long long stride_a, const double* b,
              int ldb, double beta, double* c, int ldc, long long stride_c, int batch);

    std::vector<SpeciesOneCenter> species_;
    std::vector<int> atom_species_;
    std::vector<std::size_t> offsets_;  // where the pairs of each atom start
    int spins_;  // 1, 2 or 4 (noncollinear)
    double axis_[3] = {0.0, 0.0, 0.0};
    int terms_ = -1;
    Functional functional_;
    double threshold_;
    bool gga_, meta_, weak_;
    Blas blas_;
    std::vector<Device> device_;
    DeviceArray<double> bec_, cq_, rho_lm_, vh_, scratch_, eh_, n_rad_, gr_, gp_, gt_, rho_xc_, sigma_, f_, v_,
        vs_, exc_, v_rad_, v_lm_, h_, hlm_, div_, div_lm_, integral_, d_, tau_, vt_;
    // of noncollinear spins: the four densities on the directions; of
    // spin-orbit coupling up and down on the directions and in harmonics, the
    // LDA part of the gradient correction, the potentials of up and down
    DeviceArray<double> n4_, ud_, ud_lm_, f_lda_, v_lda_, vs_lda_, vout_lm_, vout_rad_, v4_rad_;
    // of the multi-collinear gradient correction (without spin-orbit
    // coupling): the pairs of directions, n and m in harmonics, and per point
    // the inputs and outputs of evaluate_noncollinear_gga
    DeviceArray<double> directions_, fields_lm_, mc_;
    int pairs_ = 0;
    // of the small components: their densities in harmonics and on the
    // directions, and G of their strengths on the directions and in harmonics
    DeviceArray<double> small_lm_, small4_, g4_, g_lm_;
};

}  // namespace mdapy::dft
