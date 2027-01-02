// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#pragma once

#include <memory>
#include <vector>

#include "calculators/spin_bonds.h"
#include "cuda/device.cuh"

namespace mdapy::cuda {

// The bonds of the moments of atoms at rest (calculators/spin_bonds.h), of the
// processor in the caller's order.
struct SpinBondList {
    std::vector<std::int64_t> offsets;
    std::vector<index_t> neighbors;
    std::vector<double> couplings;
    std::vector<std::int32_t> kinds;
    std::vector<double> table;
};

struct Atoms::Impl {
    std::int64_t n = 0;
    // Under MPI the atoms of this process come first, then its ghosts: the
    // steps of the integrator and the sums over the atoms go through the
    // first owned, none in an empty brick; -1 while every atom is this process's.
    std::int64_t owned = -1;
    std::int64_t active() const { return owned >= 0 ? owned : n; }
    // The index among all the atoms of the atom at each place, by which it
    // draws its noise; empty while that is its index in the caller's order.
    Buffer<std::int64_t> ids;
    // Room for the rows kept at a build under MPI (simulation/_domain_device.py).
    Buffer<unsigned char> spare;
    // positions in double precision, the species of each atom as w
    Buffer<double4a> x;
    // the same in single precision for mixed precision, made from x when
    // read after x changed
    Buffer<float4> x_single;
    std::uint64_t version = 0;         // of x
    std::uint64_t single_version = 0;  // of x_single, 0 for none
    Buffer<std::int32_t> species;
    std::uint64_t species_version = 0;  // of the species
    std::uint64_t layout = 0;           // of the atoms, as they come and go (arrivals.cu)
    Buffer<double> forces;    // (n, 3)
    Buffer<double> energies;  // (n,)
    Buffer<double> virials;   // 9 columns of n, xx xy xz yx yy yz zx zy zz
    bool has_energies = false;
    bool has_virials = false;  // their sum is the virial
    // Whether each is the virial of its atom, as the processor shares them out
    // or as the heat flux takes them, not only their sum the total.
    bool has_atomic_virials = false;
    Buffer<double> velocities;  // (n, 3)
    Buffer<double> masses;      // (n,)
    Buffer<double> scratch;     // 6 columns of n, for the kinetic tensor
    // The magnetic moments, empty for none: directions (n, 3), sizes (n,) in
    // Bohr magnetons, rates (n,) in rad/(ps eV).
    Buffer<double> spins;
    Buffer<double> spin_sizes;
    Buffer<double> spin_rates;
    // The terms of each atom (Atoms::set_spin_terms): K and the axis, (n, 4),
    // and the bonds, empty or null for none, those of copies of the atoms one
    // after the other if there are more atoms than rows; on the device by the
    // places of the atoms now, when placed.
    Buffer<double> spin_axes;
    std::shared_ptr<const SpinBondList> bond_list;
    Buffer<std::int32_t> bond_counts, bond_kinds;
    Buffer<index_t> bond_neighbors;
    Buffer<double> bond_couplings, bond_table;
    bool bonds_placed = false;
    // The bonds on the device, without neighbors if there are none.
    calculators::SpinBonds bonds();
    // Of moments that move all together (Potential::fields, turn_moments): the
    // field -dE/dm on each, (n, 3) eV per Bohr magneton, the moments at the
    // start of the turn, (n, 3), and the last middles found of the turn and
    // their rests, (n, 3) each, the newest first, spin_tried of them. A turn
    // ends before the atoms are sorted again.
    Buffer<double> spin_fields;
    Buffer<double> spin_from;
    Buffer<double> spin_found[3], spin_rests[3];
    Buffer<double> spin_sums;  // 7 columns of n
    int spin_tried = 0;
    Buffer<int3> images;        // (n,), the boxes the wrapping moved each atom by
    // The directions in which each atom may move, bit a for axis a of the
    // system, whose vectors are rotation times those of the atoms; empty when
    // every atom moves freely.
    Buffer<std::int32_t> movable;
    double rotation[9] = {};
    // Of the controls of a run, empty for none: the velocities the movable
    // mask sets (zero where atoms move freely) and the forces added to the
    // atoms, (n, 3) in the frame of the atoms; the groups of each atom, bit k
    // for group k.
    Buffer<double> prescribed;
    Buffer<double> added;
    Buffer<std::int32_t> groups;
    // Of a Switch: the forces of the potential while the other computes, and
    // the sites (n, 3) and constants (n,) of springs, empty for none.
    Buffer<double> stash;
    Buffer<double> sites;
    Buffer<double> spring_constants;
    // The atoms are sorted by the cells of the neighbor list when it is built,
    // so that neighbors are near in memory: original holds the atom of the
    // caller at each place; what comes in and goes out is in the caller's
    // order. Empty while the order is the caller's.
    Buffer<std::int32_t> original;
    mutable std::vector<std::int32_t> host_original;  // its copy, when not stale
    mutable bool stale = false;

    // Of the atoms that come and go: the places chosen last, and their number.
    Buffer<std::int32_t> chosen;
    Buffer<int> found;

    // The order explicit in original, also while it is the caller's.
    void ordered();
    // The places of the caller's atoms, empty for the caller's own order.
    const std::vector<std::int32_t>& order() const;
    // out[p] = in[original[p]] and out[original[p]] = in[p], width values each.
    template <class T>
    void to_places(const T* in, T* out, int width) const;
    template <class T>
    void to_caller(const T* in, T* out, int width) const;
    // The atoms at their new places: the one at place order[p] goes to p.
    void permute(const std::int32_t* order);

    // The positions in a precision, the species as w.
    template <class Real>
    const Real4<Real>* positions();
};

// The values (n,) of the first n atoms summed by the cells of grid, of the
// positions of the atoms, into out (cells,) on the host: in fixed point of
// 2^-32, so that the sums do not depend on the order of the additions.
void sum_by_cells(const Atoms::Impl& atoms, std::int64_t n, const ElectronGrid& grid,
                  const double* values, double* out);

}  // namespace mdapy::cuda
