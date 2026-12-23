// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The response of an insulator to a homogeneous electric field by
// density-functional perturbation theory (Baroni, de Gironcoli, Dal Corso and
// Giannozzi, Rev. Mod. Phys. 73, 515 (2001)), as Quantum ESPRESSO's ph.x with
// epsil: without spin or with collinear spins, the complex bands of every
// k-point of a mesh, in hartree atomic units; f the occupation of a full band, 2 without
// spin and 1 with, the sums over the bands also over the spins.
//   x_v^a = P_c r_a psi_v from (H - e_v + alpha P_v) x = P_c [H, r_a] psi_v,
//     [H, r_a] = -i dH_k/dk_a;
//   for a unit field E_b, V = E.r on the electrons:
//     (H - e_v + alpha P_v) dpsi_v^b = -(x_v^b + P_c dV^b psi_v),
//     dn^b = sum_k w_k sum_v f 2 Re(conj(psi_v) dpsi_v^b),
//     dV^b = dV_Hxc[dn^b], the Hartree potential without G = 0 and the
//     kernel of exchange and correlation (Potentials::respond), until dV^b is
//     the same in and out (Anderson's mixing of the three);
//   epsilon_ab = delta_ab - (8 pi / Omega) sum_k w_k sum_v f Re <x_v^a|dpsi_v^b>;
//   dF_{I,g}/dE_a of the electrons, -int dn^a dV_loc/du_Ig - sum_k w_k sum_v
//     f 2 Re <dpsi_v^a|dV_nl/du_Ig|psi_v> - int dV_xc^a dn_core/du_Ig, to
//     which the charges of the ions add Z_I delta_ag (the Born effective
//     charges).
// That is of norm-conserving pseudopotentials. Of ultrasoft ones and PAW
// datasets, with S = 1 + sum beta_i q_ij beta_j^H, the bands orthonormal in S,
// P_c^H = 1 - S sum_w |w><w| and C_a what the augmentation adds to the
// position (Hamiltonian::apply_dipole; Tobik and Dal Corso, J. Chem. Phys.
// 120, 9934 (2004)):
//   (H - e_v S + alpha S P_v S) x_v^a = -i P_c^H (dH/dk_a - e_v dS/dk_a) psi_v,
//   b_v^a = P_c^H (S x_v^a + C_a psi_v), which takes the place of x in the
//     equations of dpsi and in epsilon;
//   dV^b gains sum_ij beta_i dD^b_ij beta_j^H, dD^b_ij = int dV^b Q_ij and, of
//     PAW, the change of the one-center strengths, dn^b the augmentation of
//     the change of the occupations of the projectors (dbecsum);
//   dF_{I,g}/dE_a, d_g the displacement of the atom with its projectors, their
//     derivatives and its charges:
//     - sum f 2 Re <dpsi^a|(d_g H - e d_g S) v>  (V fixed in H)
//     - sum f {Re <v|d_g S|x^a> + Re <v|d_g C_a|v>
//              - Re sum_w <v|d_g S|w><w|C_a + dV^a + dD^a|v>}
//     - int dV^a d_g n_aug - dD1^a . d_g becsum  (the bands fixed)
//     - int dV_xc^a dn_core/du_Ig.
// The field does not enter S, so the changes of the bands need no part that
// keeps them orthonormal.
#pragma once

#include <array>
#include <functional>
#include <vector>

#include "dft/core/device.h"
#include "dft/hamiltonian/hamiltonian.h"
#include "dft/lattice/lattice.h"
#include "dft/scf/augmentation.h"
#include "dft/scf/ions.h"
#include "dft/scf/potentials.h"

namespace mdapy::dft {

struct DielectricOptions {
    // of the root mean square of dV_out - dV_in on the grid, hartree, and of
    // PAW of that of the one-center strengths, divided by their own over 1e-3
    // hartree where that is above 1: central differences leave the strengths
    // of heavy elements a few 1e-9 of their size
    double tolerance = 1e-10;
    int max_iterations = 100;
    double mixing = 0.7;  // the share of the residual
    int history = 8;      // of Anderson's mixing
};

struct DielectricResult {
    std::array<double, 9> epsilon{};  // (polarization, field), row by row
    // the electrons' dF_{I,g}/dE_a, (atoms, field a, force g), hartree/bohr
    // per hartree/bohr
    std::vector<double> force_derivatives;
    int iterations = 0;         // of the field
    double residual = 0.0;      // the last of these root mean squares
    int solver_iterations = 0;  // of conjugate gradients, all
    bool converged = false;
};

struct DielectricInput {
    Hamiltonian* h = nullptr;  // its potential is set here
    Potentials* pot = nullptr;
    const Ions* ions = nullptr;
    // the bands of each spin and k-point, (plane waves, bands), at s nk + k
    std::vector<DeviceArray<Complex>>* psi = nullptr;
    std::vector<Vec3> kpoints;
    std::vector<double> weights;      // of the k-points, summing to 1
    std::vector<double> eigenvalues;  // (spins, k-points, bands)
    int bands = 0;
    std::vector<int> occupied;        // the full bands of each spin, the lowest
    const double* density = nullptr;  // that of H of each spin on the grid, on the device
    const double* local = nullptr;    // V_loc on the grid, on the device
    Lattice lattice;
    std::vector<Atom> atoms;
    // With the bands on a smooth grid of their own (that of h), the potentials
    // of that grid, whose sphere is the start of the sphere of pot; null with
    // one grid
    Potentials* smooth = nullptr;
    // Ultrasoft and PAW, as PhononInput (dft/response/phonon.h): the
    // augmentation of each species with its dipoles, where the pairs of each
    // atom start, the blocks of D0 and of q, and of PAW the one-center
    // energy and strengths of the occupations of the pairs, and those of the
    // bands given; null and empty without
    const std::vector<SpeciesAugmentation>* augmentation = nullptr;
    std::vector<std::size_t> pair_offsets;
    std::vector<double> bare, overlaps;
    std::function<double(const std::vector<std::vector<double>>&, std::vector<std::vector<double>>&)> one_center;
    std::vector<std::vector<double>> one_center_strengths;
    // of pools: the pairs (s, k) of this process, whose bands it holds, and
    // the sum over the pools of values on the host, the same bits on every
    // process; all its own and no sum without them
    std::function<bool(std::size_t, std::size_t)> mine;
    std::function<void(double*, std::size_t)> sum;
};

DielectricResult dielectric(const DielectricInput& input, const DielectricOptions& options);

}  // namespace mdapy::dft
