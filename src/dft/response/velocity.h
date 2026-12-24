// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The velocity dr/dt between the bands psi_n of energies e_n at one k-point,
// in hartree atomic units, also of ultrasoft pseudopotentials and PAW
// datasets, whose bands are orthonormal in S = 1 + sum beta_i q_ij beta_j^H
// (Tobik and Dal Corso, J. Chem. Phys. 120, 9934 (2004), eq. 10, there
// between full and empty bands):
//   v_nm = <n| dH/dk - e_m dS/dk + i (e_n - e_m) C |m>,
//   C = sum_ij beta_i (i q_ij dbeta_j^H + d_ij beta_j^H),
// d_ij the dipole of the augmentation charge about its atom. Hermitian; its
// diagonal is the slope of the band, and between bands of different energies
// the position is r_nm = -i v_nm / (e_n - e_m).
#pragma once

#include <vector>

#include "dft/blas/blas.h"
#include "dft/hamiltonian/hamiltonian.h"
#include "dft/scf/augmentation.h"

namespace mdapy::dft {

// v of count whole complex bands of one component (plane waves, count) at the
// k-point set in h, e (count) on the host: (3, count, count) on the host,
// the direction, n and m.
std::vector<Complex> velocity_matrices(Hamiltonian& h, Blas& blas, const Complex* psi, const double* energies,
                                       int count);

// The dipoles of the augmentation charges of the species into h, for the
// blocks of the projectors of its atoms.
void set_atom_dipoles(Hamiltonian& h, const std::vector<SpeciesAugmentation>& species, const std::vector<Atom>& atoms);

}  // namespace mdapy::dft
