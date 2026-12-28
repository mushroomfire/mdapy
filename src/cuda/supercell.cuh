// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#pragma once

#include "cuda/atoms.cuh"
#include "cuda/neighbors.cuh"

namespace mdapy::cuda {

struct Supercell::Impl {
    Impl(std::int64_t n, const int* copies, double cutoff, double skin);

    std::int64_t n;      // atoms of the box
    std::int64_t count;  // of copies
    int copies[3];
    Atoms atoms;
    Neighbors neighbors;
    // The place in the supercell of copy c of the atom at place i of the box,
    // at c n + i, since the last build.
    Buffer<std::int32_t> places;
    std::uint64_t species_version = ~std::uint64_t{0};  // of the atoms, when copied

    // What Atoms::Impl::original is of the supercell, null for the caller's order.
    const std::int32_t* original() const;
    // Throws unless the atoms are as many as those of the box, of one process.
    void check(const Atoms::Impl& atoms) const;
};

}  // namespace mdapy::cuda
