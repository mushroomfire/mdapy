// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The equivariant message layers of MIRAP-X on the device
// (calculators/mirap.h, MirapEquivariant), between the local descriptor and the
// fitting net of cuda/mirap.cu, whose pairs and forces they share.

#pragma once

#include <cstdint>
#include <functional>
#include <memory>

#include "calculators/mirap.h"
#include "cuda/cuda.h"
#include "cuda/device.cuh"

namespace mdapy::cuda {

// The atoms and their packed pairs, as Run of cuda/mirap_detail.cuh: entry k of atom i
// at k * n + i. The first atoms of the n have energies, the others are ghosts.
template <class Real>
struct EquivariantPairs {
    std::int64_t n, atoms, pitch;
    const std::int32_t* species;
    int types;
    int cap;                      // the pairs of an atom held at most
    const Real* takeover;         // the table of the pairs of species, or null
    const Real4<Real>* pairs;     // the vector of each pair; w: the neighbor's species
    const std::int32_t* reverse;  // the place in where of the reverse, place * n + neighbor
    const std::int32_t* count;    // the pairs of each atom
    const std::int16_t* where;
    Real4<Real>* to_reverse;      // written: dE / d r_ij, at the place of the reverse of (i, j)
    double* sums;                 // written: (3, n), sum_j dE / d r_ij
};

template <class Real>
class EquivariantNet {
public:
    virtual ~EquivariantNet() = default;
    // The message layers. forward and backward are done in parts, 0 .. layers() of
    // each, one after the other with the same arguments; between two of them the
    // ghosts' part of a layer is due (cuda/mirap_x/layers.cuh): move(k, false) after
    // part k of forward, move(k, true) after the part of backward that ends with layer k.
    virtual int layers() const = 0;
    virtual Move move(int layer, bool back) = 0;
    // Before a computation of n atoms, and the rooms it cannot do without: where the
    // memory is short, what is kept to save time goes. make may be called twice.
    virtual void begin(std::int64_t n) = 0;
    virtual void necessary(const std::function<void()>& make) = 0;
    // For a process that has ghosts alone, in place of forward and of each part of
    // backward but the last: room for what moves, and zeros.
    virtual void ghosts_alone(std::int64_t ghosts) = 0;
    virtual void nothing_back() = 0;
    // Room for the features h^0 of n atoms, (n, C), which forward reads.
    virtual Real* inputs(std::int64_t n, std::int64_t pitch) = 0;
    // The features (C, pitch) of the atoms for the fitting net, after the last part.
    // Part 0 makes the room of all parts, of backward too, after inputs: none of the
    // others allocates.
    virtual void forward(int part, const EquivariantPairs<Real>& p, Real* out) = 0;
    // From dE / d out, after forward: after the last part dE / d h^0, (C, pitch),
    // at the address returned, and the derivatives by the vectors of the pairs.
    virtual const Real* backward(int part, const EquivariantPairs<Real>& p, const Real* out_bar) = 0;
    // Gives back what is kept to save time and the rooms of the chunks, whose size
    // the next forward chooses anew.
    virtual void release() = 0;
    // The chunks of edges of the last forward.
    virtual std::int64_t chunks() const = 0;
};

// Throws std::invalid_argument for layers of sizes without kernels.
template <class Real>
std::unique_ptr<EquivariantNet<Real>> make_equivariant(const calculators::MirapEquivariant& x);

}  // namespace mdapy::cuda
