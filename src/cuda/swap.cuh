// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// What the swaps on the device (swap.cu) share with the energies of each
// potential (eam_swaps.cu, nep_swaps.cu, mirap_swaps.cu): the atoms and their pairs, and the
// class that decides the swaps of a batch, as SwapEnergy of monte_carlo/swap.h.

#pragma once

#include <functional>
#include <memory>
#include <vector>

#include "cuda/atoms.cuh"
#include "cuda/neighbors.cuh"
#include "monte_carlo/draw.h"

namespace mdapy::cuda {

constexpr int kNoOwner = 0x7f7f7f7f;  // above every pair of a swap, bytes alike
using Word = unsigned long long;      // of the atomics, 64 bits as std::uint64_t

struct SwapView {
    std::int64_t n;
    int nothing;  // the species that is no atom (monte_carlo/nothing.h), -1 for none
    // The pairs of each atom: of the host, those within the cutoff by offsets,
    // with their distances or, for a potential that needs their directions, the
    // images of the box they reach through, three each; or of the list of the
    // dynamics, whose rows are most long and hold its skin and the images of the
    // pairs, from the positions of the atoms as the list has them
    // (Neighbors::Impl::local).
    const std::int64_t* offsets;  // null for the list of the dynamics
    const std::int32_t* neighbors;
    const double* distances;    // null for those of the positions
    const std::int8_t* shifts;  // of a list of the host without distances
    const std::int32_t* counts;
    const double4a* x;
    Images<double> images;  // of the host the vectors of the box
    std::int64_t most;
    double cutsq;
    int elements;
    // the pairs of species that trade places, and the atoms of each species
    // that may move: species s from members[starts[s]], atom i at place[i]
    int kinds;
    const int* kind;
    const std::int32_t* starts;
    std::int32_t* members;
    std::int32_t* place;
    // or the pairs of places near enough, near of them, 0 for any distance;
    // trade: whether two species do, at a * elements + b
    std::int64_t near;
    const std::int32_t* near_first;
    const std::int32_t* near_second;
    const std::uint8_t* trade;
    std::int32_t* species;
    std::int32_t* origin;  // the atom of the caller now at each place
    Word* claims;
    // of each swap of a batch
    std::int32_t* first;
    std::int32_t* second;
    double* uniform;
    // of all the batches of a run, by the index of the swap in its batch, so
    // that no sum depends on which swap ends first
    // For changes of single atoms: first the place of each, second the species it
    // becomes and changes the energies, each written once.
    std::int64_t* kept;
    std::int64_t* attempted;
    std::int64_t* accepted;
    double* changes;
};

// The pairs of atom i, from begin to end among those of all.
struct SwapRow {
    std::int64_t begin, end;
    double4a at;
};

__device__ inline SwapRow row_of(const SwapView& v, std::int64_t i) {
    const double4a at = v.x != nullptr ? v.x[i] : double4a{};
    if (v.offsets != nullptr) return SwapRow{v.offsets[i], v.offsets[i + 1], at};
    return SwapRow{i * v.most, i * v.most + v.counts[i], at};
}

// Pair p of the row, its atom, its vector d and its distance, from the
// positions; false beyond the cutoff.
__device__ inline bool vector_at(const SwapView& v, const SwapRow& row, std::int64_t p,
                                 std::int32_t& j, double* d, double& r) {
    int d0, d1, d2;
    if (v.offsets != nullptr) {
        j = v.neighbors[p];
        d0 = v.shifts[3 * p];
        d1 = v.shifts[3 * p + 1];
        d2 = v.shifts[3 * p + 2];
    } else {
        const auto packed = static_cast<std::uint32_t>(v.neighbors[p]);
        const int code = static_cast<int>(packed >> kIndexBits);
        d0 = code % 3 - 1;
        d1 = (code / 3) % 3 - 1;
        d2 = code / 9 - 1;
        j = static_cast<std::int32_t>(packed & kIndexMask);
    }
    const double4a xj = v.x[j];
    const double* h = v.images.h;
    d[0] = xj.x - row.at.x + (d0 * h[0] + d1 * h[3] + d2 * h[6]);
    d[1] = xj.y - row.at.y + (d0 * h[1] + d1 * h[4] + d2 * h[7]);
    d[2] = xj.z - row.at.z + (d0 * h[2] + d1 * h[5] + d2 * h[8]);
    const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    r = sqrt(r2);
    return v.offsets != nullptr || r2 < v.cutsq;
}

// The same without the vector.
__device__ inline bool pair_at(const SwapView& v, const SwapRow& row, std::int64_t p,
                               std::int32_t& j, double& r) {
    if (v.distances != nullptr) {
        j = v.neighbors[p];
        r = v.distances[p];
        return true;
    }
    double d[3];
    return vector_at(v, row, p, j, d, r);
}

// Whether atom i feels its neighbor j: what is no atom feels nothing and is not
// felt, whatever its distance, which may be zero.
__device__ inline bool felt(const SwapView& v, std::int64_t i, std::int32_t j) {
    return v.species[i] != v.nothing && v.species[j] != v.nothing;
}

// The same of an atom i that alone changes its species, as it is before or after:
// what it is itself is for the tables. What is kept of a place without an atom is
// not changed with those around, and all computed when an atom comes there.
__device__ inline bool felt_by_changing(const SwapView& v, std::int64_t i, std::int32_t j) {
    return j == i || v.species[j] != v.nothing;
}

// What the threads of a block wrote, to shared memory and to the device, is
// there for all of them.
__device__ inline void together() {
    __threadfence_block();
    MDAPY_SYNC_BLOCK();
}

// The sum of the values of the Threads of a block, for each of them.
template <int Threads>
__device__ inline double block_sum(double* parts, double value) {
    const int t = static_cast<int>(threadIdx.x);
    parts[t] = value;
    for (int half = Threads / 2; half > 0; half /= 2) {
        MDAPY_SYNC_BLOCK();
        if (t < half) parts[t] += parts[t + half];
    }
    MDAPY_SYNC_BLOCK();
    const double sum = parts[0];
    MDAPY_SYNC_BLOCK();
    return sum;
}

// The next pair of the same atom after pair e of count, -1 for none.
__device__ inline std::int32_t next_of(const std::int32_t* atoms, int e, int count) {
    for (int f = e + 1; f < count; ++f) {
        if (atoms[f] == atoms[e]) return f;
    }
    return -1;
}

// Whether no pair before pair e has its atom.
__device__ inline bool first_of(const std::int32_t* atoms, int e) {
    for (int f = 0; f < e; ++f) {
        if (atoms[f] == atoms[e]) return false;
    }
    return true;
}

// The place in a list of each thread of a block whose flag is set, in their
// order, after the count there; the count with them. For all threads at once;
// masks a word of shared memory for each group of lanes.
template <int Threads>
__device__ inline int listed(bool flag, unsigned* masks, int& count) {
    const int lane = static_cast<int>(threadIdx.x) % kLanes;
    const int warp = static_cast<int>(threadIdx.x) / kLanes;
    const unsigned mine = MDAPY_BALLOT(flag);
    if (lane == 0) masks[warp] = mine;
    MDAPY_SYNC_BLOCK();
    int place = count + __popc(mine & ((1u << lane) - 1u));
    for (int w = 0; w < Threads / kLanes; ++w) {
        const int more = __popc(masks[w]);
        if (w < warp) place += more;
        count += more;
    }
    MDAPY_SYNC_BLOCK();
    return place;
}

// Metropolis; also false for a change that is not a number.
__device__ inline bool accepts(const SwapView& v, int index, double beta, double energy) {
    return energy <= 0.0 || v.uniform[index] < exp(-beta * energy);
}

// Counts swap index of a batch and, when accepted, makes it: one thread.
__device__ inline void settle(const SwapView& v, int index, bool accept, double energy) {
    ++v.attempted[index];
    if (!accept) return;
    ++v.accepted[index];
    v.changes[index] += energy;
    const std::int32_t a = v.first[index], b = v.second[index];
    const std::int32_t at = v.place[a], of = v.place[b];
    v.members[at] = b;
    v.members[of] = a;
    v.place[a] = of;
    v.place[b] = at;
    const std::int32_t kind = v.species[a], from = v.origin[a];
    v.species[a] = v.species[b];
    v.species[b] = kind;
    v.origin[a] = v.origin[b];
    v.origin[b] = from;
}

// Given the changes of single atoms first to last - 1 of a batch, whose energy
// changes are written: decides them, and returns whether each is made, for all of
// the batch, on the device; null when none of these is.
using Decisions = std::function<const std::uint8_t*(unsigned first, unsigned last)>;

// The energies that the swaps of a potential need.
class DeviceSwapEnergy {
public:
    virtual ~DeviceSwapEnergy() = default;
    // Whether it needs the directions of the pairs.
    virtual bool directions() const { return false; }
    // New atoms; room (n,) to work in.
    virtual void start(const SwapView& v, double* room) = 0;
    // What is kept of each atom, and its energy (n,), from the species.
    virtual void refresh(const SwapView& v, double* energies) = 0;
    // The swaps of a batch that hold all they claimed in a round: the energy
    // change of each, its decision and, when accepted, the swap. What one
    // writes is of atoms it claimed or in the places of its two atoms in the
    // lists.
    virtual void decide(const SwapView& v, unsigned swaps, double beta, std::uint64_t round,
                        bool claimed) = 0;
    // The energy changes when each of count atoms alone changes its species, all
    // at once whatever atoms they share: nothing kept is written. With decided,
    // for changes of which no two touch an atom, and the first -1 of one to leave
    // out: some of them at a time, and for those made what is kept as it is
    // after them, but the species, which the caller changes after all.
    virtual void single(const SwapView& v, unsigned count, const Decisions& decided = {}) = 0;
};

std::unique_ptr<DeviceSwapEnergy> make_eam_swaps(const calculators::EamPotential& potential);
std::unique_ptr<DeviceSwapEnergy> make_nep_swaps(const calculators::NepModel& model);
// In mixed precision the readout and the net are in single. at_once: the atoms whose energies are computed together, about; team: the most
// atoms whose readouts are computed by one block, 32, 16 or 0 for a thread each.
std::unique_ptr<DeviceSwapEnergy> make_mirap_swaps(const calculators::MirapModel& model,
                                                   Precision precision, std::int64_t at_once,
                                                   int team);

}  // namespace mdapy::cuda
