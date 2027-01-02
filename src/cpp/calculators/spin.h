// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The sweep of spin dynamics: the direction e of the magnetic moment of each
// atom turned, one after the other, about the field it feels from the others
// as they are at that moment, the splitting of Omelyan, Mryglod and Folk,
// Phys. Rev. Lett. 86, 898 (2001), as LAMMPS's fix nve/spin sweeps (Tranchida
// et al., J. Comput. Phys. 372, 406 (2018)). A sweep and the same sweep in
// the opposite order make a step that can be run backward.

#pragma once

#include <cstdint>
#include <span>

#include "calculators/spin_bonds.h"
#include "core/index.h"

namespace mdapy::calculators {

// The terms of the moments of atoms. The pull on moment i, -dE/de_i in eV, is
// 2 sum_j J_ij e_j over its bonds, those of a full list, plus fields[i], plus
// 2 K (e_i . axis) axis; it turns e_i at rates[i] times the pull, in rad/ps.
// rates[i] is 0 for an atom without a moment, which stays. A bond of an atom
// to its own image, in a box that thin, does not turn it: its J must be a
// number or change its sign when transposed, which make a constant energy.
struct SpinTerms {
    SpinBonds bonds;
    const double* rates;       // (n) rad/(ps eV)
    const double* fields;      // (n, 3) eV
    const double* anisotropy;  // K of each atom in eV, (n), or of all, (1)
    const double* axes;        // unit vectors, (n, 3) or (1, 3)
    bool of_atoms;             // whether each atom has its own K and axis
};

// Turns the moments of the atoms of order, one after the other for the time h in
// ps: e_i about its rate w by the angle |w| h, or, with cayley, by the Cayley
// transform of that rotation, as LAMMPS. With damping alpha, the rate is
// (w - alpha w x e + noise[i]) / (1 + alpha^2), noise (n, 3) in rad/ps or null.
// Where the rate changes with the moment itself, with an easy axis or damping,
// it is taken at the middle of the turn, (e + e') / 2, found by passes over the
// turn, at most iterations more than the first, until it stays to 1e-15: the
// turn then runs backward as forward, and with cayley it is the implicit
// midpoint rule, which keeps the energy of the moment. With iterations 0 the
// rate is taken at the start of the turn, as LAMMPS takes it, which loses
// energy in proportion to h. spins (n, 3) are the directions, changed in place.
void spin_sweep(const SpinTerms& terms, std::span<const std::int64_t> order, double h, bool cayley,
                int iterations, double damping, const double* noise, double* spins);

// The bond of each pair of a full list of n atoms: that of the types of the two
// atoms whose vector is nearest to the vector of the pair, within near of it, or
// -1. types (n): those of the atoms, negative for one without bonds; bonds: their
// vectors (count, 3) and types (count, 2), 0 for any.
void match_bonds(std::int64_t n, const std::int64_t* offsets, const index_t* neighbors,
                 const double* vectors, const std::int32_t* types, std::int64_t count,
                 const double* bonds, const std::int32_t* bond_types, double near,
                 std::int32_t* found);

}  // namespace mdapy::calculators
