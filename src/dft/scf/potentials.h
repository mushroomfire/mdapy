// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The potentials of a density on the dense grid, in hartree atomic units: the
// Hartree potential and energy from the Fourier components of the density on
// the sphere of the density cutoff, as QE keeps them; the exchange-correlation
// energy and potential of the spin densities with the core charge of the
// nonlinear core correction, half on each spin, the gradients and the
// divergence of GGA taken on the same sphere so that the potential is the
// exact derivative of the energy on the grid (the form of White and Bird).
// Densities are electrons per bohr^3 on the n1 n2 n3 points, one array per
// spin (one or two).

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "dft/core/device.h"
#include "dft/fft/fft.h"
#include "dft/lattice/lattice.h"
#include "dft/xc/xc.h"

namespace mdapy::dft {

struct PotentialEnergies {
    double hartree = 0.0;     // E_H
    double xc = 0.0;          // E_xc of the density with the core charge
    // of a functional of the temperature (Potentials::set_temperature), whose
    // xc is a free energy: kT dF_xc/dkT, minus kT times its entropy
    double xc_entropy = 0.0;
    // sum over spins of int (V_H + V_xc,s + V_dip) rho_s, and of a meta-GGA int
    // V_tau,s tau_s too (tau_density)
    double hxc_density = 0.0;
    double tau_density = 0.0;
    // with the dipole correction (Potentials::set_dipole): the energy of its
    // field, int V_dip rho (a part of hxc_density), the dipole of the cell
    // along the axis (e bohr, the ions positive) and the field E = 4 pi p /
    // Omega of the periodic images that the sawtooth cancels
    double dipole_energy = 0.0, dipole_density = 0.0, dipole = 0.0, field = 0.0;
    // with the constraint of the moments (Potentials::set_constraint): its
    // energy, int V_c (rho_up - rho_down) (a part of hxc_density), and of each
    // atom the moment M_I in its sphere and the field mu_I on it
    double constraint_energy = 0.0, constraint_density = 0.0;
    std::vector<double> moments, fields;
};

class Potentials {
public:
    // basis: the cell that chooses the sphere, for a fixed set of G as the cell
    // strains; the lattice itself by default
    Potentials(const Lattice& lattice, const Int3& grid, double cutoff, Functional functional,
               int spins, double threshold = 1e-10, const Lattice* basis = nullptr,
               Kernels kernels = Kernels::Mdapy);

    // The core charge on the grid, n1 n2 n3 values on the host; none by default.
    void set_core(const double* core);
    // The kinetic energy density of the core for a meta-GGA, likewise; half to
    // each spin. int V_tau tau of the energies is without it, as int V rho is
    // without the core charge.
    void set_core_tau(const double* tau);

    // kT of the electrons in hartree, for the functionals that depend on it
    // (xc::thermal_functional), which compute refuses without one; not used by
    // the others.
    void set_temperature(double kt) noexcept { kt_ = kt; }

    // The dipole correction of a slab (Bengtsson), as Quantum ESPRESSO's
    // dipfield: with x the fraction of the cell along the vector axis (0, 1
    // or 2) and d the distance between the lattice planes of the other two,
    // the sawtooth saw(x) rises with slope 1 but in [start, start + width),
    // where it falls back. Each density then has the dipole p = (ions - int
    // rho saw) d along the normal of those planes, ions = sum_I Z_I saw(x_I),
    // the field E = 4 pi p / Omega of the periodic images, the potential
    // V_dip = -E d saw(x) that compute adds to that of each spin, and the
    // energy E_dip = Omega E^2 / (8 pi) = 2 pi p^2 / Omega. axis -1 for none
    // (the default).
    void set_dipole(int axis, double start, double width, double ions);

    // The constraint of the moments of the atoms, an augmented Lagrangian: the
    // moment of atom I is M_I = sum of w m dV over the points of its sphere,
    // points[offsets[I] .. offsets[I + 1]) of the grid with their weights w
    // (each point in one sphere at most), m = rho_up - rho_down. compute then
    // adds +-mu_I w to the potentials of spin up and down, mu_I = multipliers_I
    // + 2 strength (M_I - targets_I), and the energy sum_I multipliers_I (M_I -
    // targets_I) + strength (M_I - targets_I)^2. With spin only; no atoms for
    // none (the default). Three targets and multipliers an atom, component
    // after component ((3, N)), constrain the vector moments of noncollinear
    // spin in compute_noncollinear, M_I of mx, my and mz, the fields mu_I
    // added to B; the moments and fields of PotentialEnergies then (3, N).
    void set_constraint(const std::vector<std::int64_t>& offsets, const std::vector<std::int64_t>& points,
                        const std::vector<double>& weights, const std::vector<double>& targets,
                        const std::vector<double>& multipliers, double strength);

    // Adds V_dip = -field d saw(x) of a density of that field (its
    // PotentialEnergies::field) to count functions on the grid, on the
    // device: -field takes it out again. Nothing without the dipole correction.
    void add_dipole(double* values, int count, double field);

    // The Hartree and exchange-correlation potential of each spin, V_H + V_xc,s,
    // from the densities rho (spins x points on the device) into hxc (the same
    // shape on the device), and the energies. Of a meta-GGA, the kinetic
    // energy densities tau of each spin (the same shape, tau_s = (1/2) sum_b
    // f_b |grad psi_b|^2, the total without spin) and V_tau,s = dE_xc/d tau_s
    // into vtau.
    PotentialEnergies compute(const double* rho, double* hxc, const double* tau = nullptr, double* vtau = nullptr);

    // The change of the Hartree and exchange-correlation potential of each
    // spin by a change drho of the densities rho (spins x points each, on the
    // device), the derivative of compute along drho, into dhxc: V_H of drho
    // without G = 0, and the derivatives of v_s and of the flux of GGA by the
    // second derivatives of the functional at each point (evaluate_xc_second),
    // through the gradients and the divergence of compute. Not of a meta-GGA
    // or a functional of the temperature, nor of noncollinear spins; the state
    // of compute is that of rho after it.
    void respond(const double* rho, const double* drho, double* dhxc);

    // The same of a change of wave vector q (Cartesian, 1/bohr), exp(iq.r)
    // times the periodic complex function drho on the grid (points values on
    // the device), without spin: V_H of 4 pi drho(G) / |q+G|^2 on the sphere,
    // and the derivative of v and of the flux of GGA along drho + dcore, the
    // change of the core charge (null for none), with the gradients (grad +
    // iq) of the periodic parts: linear in the change, by the second
    // derivatives of the functional at rho, found once for a density and kept;
    // into dhxc, and the part of exchange and correlation alone into dxc when
    // given. With prepared, the state of compute is already that of rho.
    // With two spins rho is that of each (2 points), drho, dhxc and dxc those
    // of spin up and, stride values after it (points when 0), of spin down,
    // and half of dcore goes to each, with V_H of the sum of both.
    void respond_q(const double* rho, const Vec3& q, const Complex* drho, const Complex* dcore, Complex* dhxc,
                   Complex* dxc = nullptr, bool prepared = false, std::size_t stride = 0);

    // The components of the changes of respond_q from here on, those of
    // wave_sphere of its q; null for those of the density, |G| within the cutoff.
    void set_wave(const Sphere* sphere);

    // The part of a change of respond_q, with the density of the last compute,
    // that a linear response does not describe: int sum_s |f_x| |drho_s +
    // dcore / 2|^2 of the second derivative f_x ~ |n_s|^(-2/3) of exchange, over
    // the points where the density of the spin is negative or that change
    // times reach takes it through zero (hartree / bohr^2 for a displacement)
    double crossing(const Complex* drho, const Complex* dcore, double reach, std::size_t stride = 0);

    // The same of a noncollinear density, rho (n, mx, my, mz) on the device,
    // into hxc (V, Bx, By, Bz). Of LDA as Quantum ESPRESSO with nspin = 4:
    // the densities of spin up and down along m, (n +- |m|) / 2, through
    // compute, then V = (h_up + h_dn) / 2 and B = (h_up - h_dn) / 2 m / |m|,
    // 0 where |m| < 1e-20. Of GGA with terms < 0 the gradient correction of
    // exchange of the multi-collinear approach, the rest of the functional
    // along m (evaluate_noncollinear_gga, on directions_ of order
    // kMulticollinearOrder), whatever the axis: V = dE/dN - div dE/d(grad N)
    // and B_k = dE/dm_k - div dE/d(grad m_k), N = n + core. With terms >= 0,
    // an axis u (3 values on the host) and GGA (spin-orbit coupling): compute
    // on (n +- g) / 2 with g the smooth signed size of
    // xc::smooth_signed_size, B = (h_up - h_dn) / 2 dg/dm, and the LDA part
    // of the functional moved from |g| to |m| point by point, its field along
    // m. The potentials of two spins only.
    PotentialEnergies compute_noncollinear(const double* rho, double* hxc, const double* axis, int terms = -1);
    // Of a spin spiral of the Cartesian wave vector q (1/bohr), whose density
    // and fields are those of the frame that turns with it about z: the
    // gradients of m of the multi-collinear GGA taken covariant, D_j m = d_j m
    // + q_j z x m, as the lab's turned into that frame, and B their adjoint.
    // Zero q: none.
    void set_spiral(const Vec3& q) noexcept { spiral_ = q; }


    // sum over count functions of int a b (of a when b is null), on the device,
    // count x points each
    double integral(const double* a, const double* b, int count);

    // The part of GGA in dE_xc/d epsilon of the last density computed,
    // -int sum_s h_s,a grad n_s,b with h_s the flux of the spin (xx yy zz yz xz
    // xy), hartree; zero for LDA. Of the multi-collinear gradient correction
    // (compute_noncollinear) the sum over N, mx, my and mz of their fluxes
    // and gradients.
    std::array<double, 6> gga_strain() const;

    // A density on the grid restricted to the sphere: its components beyond
    // the cutoff removed, in place, count functions.
    void restrict(double* values, int count);

    // Fourier components on the sphere (coefficients of exp(iGr)) of count
    // functions on the grid, and back; on the device.
    void to_sphere(const double* values, Complex* components, int count);
    void from_sphere(const Complex* components, double* values, int count);

    const Sphere& sphere() const noexcept { return sphere_; }
    std::size_t points() const noexcept { return fft_.points(); }
    int spins() const noexcept { return spins_; }
    double volume() const noexcept { return lattice_.volume; }
    Fft& fft() noexcept { return fft_; }

private:
    // compute, with the exchange and correlation or without it (the Hartree
    // potential, the dipole correction and the constraint alone, E_xc 0)
    PotentialEnergies compute_parts(const double* rho, double* hxc, const double* tau, double* vtau, bool xc);
    // by_ of the state compute left, once for each
    void second_derivatives();
    // respond_q of two spins
    void respond_q_spins(const double* rho, const Vec3& q, const Complex* drho, const Complex* dcore, Complex* dhxc,
                         Complex* dxc, bool prepared, std::size_t stride);
    // the exchange and correlation of the multi-collinear GGA added to hxc
    // (V, B) of rho, its energy and int V n + B . m into out
    void multicollinear(const double* rho, double* hxc, PotentialEnergies& out);

    Lattice lattice_;
    Int3 grid_;
    Functional functional_;
    int spins_;
    double threshold_;
    double kt_ = 0.0;  // set_temperature
    Fft fft_;
    Sphere sphere_;
    DeviceArray<std::int64_t> box_;
    DeviceArray<double> g_;   // (n, 3) the Cartesian G of the sphere
    DeviceArray<double> core_, core_tau_;
    DeviceArray<Complex> boxes_, components_;
    DeviceArray<double> work_, rho_, sigma_, f_, v_, vs_, grads_, apart_, taus_, vt_, tf_;
    DeviceArray<Complex> spare_;  // components of the spins and of the gradients
    DeviceArray<double> along_, along_hxc_;  // noncollinear: up and down along m, their potentials
    DeviceArray<double> local_;  // noncollinear with terms: the LDA part at |m| and at |g|
    // the multi-collinear GGA: the pairs of directions (4 values each), and
    // per point the gradients of N and m (12), the energy, dE/dn, dE/dm (3)
    // and the fluxes of N and m (12) in the order of the gradients; whether
    // the last potentials were of it (gga_strain)
    DeviceArray<double> directions_, mc_;
    int pairs_ = 0;
    bool multicollinear_ = false;
    Vec3 spiral_{};  // set_spiral
    DeviceArray<double> sum_, flux_;
    DeviceArray<double> dgrads_, dsigma_, drho_;  // of respond
    DeviceArray<Complex> vh_, flux_g_, div_;
    std::size_t wave_size_ = 0;  // of set_wave: the places and Cartesian G
    DeviceArray<std::int64_t> wave_box_;
    DeviceArray<double> wave_g_;
    DeviceArray<Complex> q_total_, q_grads_, q_flux_, q_v_, q_g_;  // of respond_q
    // the second derivatives of the functional at the density of the last
    // compute (evaluate_xc_second), and the changes of v and vs of respond_q
    DeviceArray<double> by_, q_dv_, q_dvs_;
    bool kernel_ready_ = false;
    // the dipole correction: saw(x) on the grid, the axis (-1 for none), the
    // sum over the ions and the distance between the planes (bohr)
    DeviceArray<double> saw_;
    int dipole_axis_ = -1;
    double dipole_ions_ = 0.0, plane_distance_ = 0.0;
    // the constraint: the points of the spheres, their atoms and weights, and
    // of each atom its target, multiplier and field
    DeviceArray<std::int64_t> sphere_offsets_, sphere_points_;
    DeviceArray<int> sphere_atoms_;
    DeviceArray<double> sphere_weights_, moments_, fields_;
    std::vector<double> targets_, multipliers_;
    double strength_ = 0.0;
    int constraint_components_ = 1;  // 3: the vectors of noncollinear spin
};

}  // namespace mdapy::dft
