// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The response of an insulator to a homogeneous electric field by
// density-functional perturbation theory (Baroni, de Gironcoli, Dal Corso and
// Giannozzi, Rev. Mod. Phys. 73, 515 (2001)), as Quantum ESPRESSO's ph.x with
// epsil: without spin or with collinear spins, norm-conserving
// pseudopotentials, the complex bands of every k-point of a mesh on one
// process, in hartree atomic units; f the occupation of a full band, 2 without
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
#pragma once

#include <array>
#include <functional>
#include <vector>

#include "dft/core/device.h"
#include "dft/hamiltonian/hamiltonian.h"
#include "dft/lattice/lattice.h"
#include "dft/scf/ions.h"
#include "dft/scf/potentials.h"

namespace mdapy::dft {

struct DielectricOptions {
    double tolerance = 1e-10;  // of the root mean square of dV_out - dV_in on the grid, hartree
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
    double residual = 0.0;      // the last root mean square of dV_out - dV_in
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
    int atoms = 0;
    // of pools: the pairs (s, k) of this process, whose bands it holds, and
    // the sum over the pools of values on the host, the same bits on every
    // process; all its own and no sum without them
    std::function<bool(std::size_t, std::size_t)> mine;
    std::function<void(double*, std::size_t)> sum;
};

DielectricResult dielectric(const DielectricInput& input, const DielectricOptions& options);

}  // namespace mdapy::dft
