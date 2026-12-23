// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Metropolis Monte Carlo of swaps: two atoms of different elements trade
// places, many pairs at once. The swaps of a batch are drawn together; each
// claims both of its atoms and all their neighbors, the lowest index winning,
// and is kept when it holds every atom it claimed. A term of the energy that
// two kept swaps both change would need an atom claimed by both, so their
// energy changes add and each is accepted or rejected on its own.
//
// Detailed balance: let t be the permutation of the atoms that the accepted
// swaps make. The draw with every atom replaced by its image under t is as
// probable after the swaps as the draw was before, since only the numbers of
// atoms of each element enter; it keeps the same swaps, since a swap that
// shares an atom with a kept one comes after it and is dropped in both, and
// what it claims around that atom the kept one claims before it; and each
// decision has the opposite energy change, or the same for a rejected swap.
//
// Swaps of neighbors are drawn as pairs of places, alike among those closer
// than a distance, whatever the elements there. Each draw claims, also one
// with nothing to swap, equal elements or a pair of elements left out. So the
// swaps kept depend on the draws and the places only, the same before and
// after the batch, and the same draws undo what was accepted. If a draw with
// nothing to swap claimed nothing, the swaps kept would change with the
// elements, and the balance would be lost.

#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

#include "calculators/eam.h"
#include "core/index.h"
#include "core/parallel.h"

namespace mdapy::monte_carlo {

// The pairs of each atom within the cutoff in CSR form, both directions of
// each, an atom as often as its periodic images are within reach.
struct Rows {
    std::vector<std::int64_t> offsets;
    std::vector<index_t> neighbors;
    std::vector<double> distances;
};

// The rows of n atoms from a list that holds every pair within the cutoff.
Rows rows_within(double cutoff, std::int64_t n, const double* positions, const double* matrix,
                 const std::int64_t* offsets, const index_t* neighbors, const std::int8_t* shifts);

// The unit vectors from each atom to the neighbors of its row nearer than near,
// in the order of the row: of atom i from offsets[i] on.
struct Directions {
    std::vector<std::int64_t> offsets;
    std::vector<double> units;
};

// The directions of rows made of the same list.
Directions directions_within(double near, const Rows& rows, const double* positions,
                             const double* matrix, const std::int64_t* offsets,
                             const index_t* neighbors, const std::int8_t* shifts);

// The number of swaps drawn in a batch, for movable atoms that may move among
// n of so many pairs in their rows: of these numbers only, never of the species.
std::int64_t batch_size(std::int64_t movable, std::int64_t pairs, std::int64_t n);

// Two atoms that trade places.
using Pair = std::pair<std::int64_t, std::int64_t>;

// What a swap changes, kept from the energy change until the decision: of some
// of the atoms it claimed, what the potential keeps of them.
struct Trial {
    std::vector<std::int64_t> atoms;
    std::vector<double> values;       // as many for each as the potential needs
    std::vector<std::uint8_t> whole;  // whether all of them changed, where it matters
    double energy = 0.0;              // the change of the energy, eV
};

// The energy of the species on fixed positions and its change by a swap: what
// each potential brings.
class SwapEnergy {
public:
    virtual ~SwapEnergy() = default;
    // The energy in eV, everything kept computed again from the species.
    virtual double refresh(const std::int32_t* species, const Control& control) = 0;
    // The changes of the energy when the two atoms of each of count pairs, of
    // different species, trade places, into the trials. It reads and writes
    // what is kept of the atoms of the rows of the two only, so that swaps whose
    // rows share no atom may run at once; and the change of one is the same
    // number whatever others come with it.
    virtual void changes(const std::int32_t* species, const Pair* pairs, std::int64_t count,
                         Trial* trials) = 0;
    // The swap of the trial is made: before the species change.
    virtual void accept(const Trial& trial) = 0;
    // The swaps that a thread takes at a time: worth waking it for. 0: one swap
    // takes so long that the threads share the work of each, inside changes().
    virtual std::int64_t grain() const = 0;
};

// The embedded atom method: the density at each atom is kept.
class EamSwaps final : public SwapEnergy {
public:
    EamSwaps(const calculators::EamPotential& potential, const Rows& rows);
    double refresh(const std::int32_t* species, const Control& control) override;
    void changes(const std::int32_t* species, const Pair* pairs, std::int64_t count,
                 Trial* trials) override {
        for (std::int64_t k = 0; k < count; ++k) {
            trials[k].energy = change(species, pairs[k].first, pairs[k].second, trials[k]);
        }
    }
    void accept(const Trial& trial) override;
    std::int64_t grain() const override { return 8; }

private:
    double change(const std::int32_t* species, std::int64_t a, std::int64_t b, Trial& trial);
    double embedding(int species, double rho) const;

    const calculators::EamPotential& potential_;
    const Rows& rows_;
    std::vector<double> rho_;
    std::vector<double> added_;  // the change of the density in a trial, else 0
};

struct SwapCounts {
    std::int64_t drawn = 0;
    std::int64_t kept = 0;       // holding all they claimed
    std::int64_t attempted = 0;  // of these, with something to swap: decided
    std::int64_t accepted = 0;
    double energy = 0.0;  // the sum of the changes accepted, eV
};

// The Markov chain of the swaps of atoms at fixed positions.
class SwapChain {
public:
    // A potential of so many elements and a cutoff that no pair of them
    // exceeds; make gives its energy on the rows within that cutoff, which it
    // may keep. What it refers to must outlive the chain. pairs: the species that trade
    // places, each pair drawn as often as any other. mask: the atoms that may
    // move, or null for all. Every species of pairs needs an atom among them.
    // max_distance, at most the cutoff of the potential: only atoms closer
    // than this trade places, each such pair of places drawn as often as any
    // other; 0 for any distance.
    using Make = std::function<std::unique_ptr<SwapEnergy>(const Rows&)>;
    SwapChain(int elements, double cutoff, const Make& make, std::int64_t n,
              const std::int32_t* species, const double* positions, const double* matrix,
              const std::int64_t* offsets, const index_t* neighbors, const std::int8_t* shifts,
              std::vector<std::pair<int, int>> pairs, const std::uint8_t* mask,
              std::uint64_t seed, double max_distance = 0.0);
    SwapChain(const calculators::EamPotential& potential, std::int64_t n,
              const std::int32_t* species, const double* positions, const double* matrix,
              const std::int64_t* offsets, const index_t* neighbors, const std::int8_t* shifts,
              std::vector<std::pair<int, int>> pairs, const std::uint8_t* mask,
              std::uint64_t seed, double max_distance = 0.0);

    // The number of pairs of places closer than max_distance, a pair as often as
    // its periodic images are; 0 for any distance.
    std::int64_t near() const { return static_cast<std::int64_t>(near_.size()); }
    // The number of swaps drawn in a batch, at first that of batch_size.
    std::int64_t size() const { return size_; }
    void set_size(std::int64_t size);
    // Batches of swaps at kt in eV, numbered from first: the random numbers of
    // a batch depend on the seed and its number only.
    SwapCounts run(std::int64_t batches, std::int64_t first, double kt,
                   const Control& control = {});
    // The energy in eV, from the species as they are.
    double energy(const Control& control = {});
    const std::vector<std::int32_t>& species() const { return species_; }
    // The atom now at each place, by the place it had at the start.
    const std::vector<std::int64_t>& origin() const { return origin_; }

private:
    struct Swap {
        std::int64_t a, b;
        double uniform;
        double change;
        bool kept, attempted, accepted;
    };
    template <class Body>
    void each_claimed(const Swap& swap, Body&& body) const;
    void draw(std::int64_t index, std::int64_t batch);
    bool keep(std::int64_t index);
    void settle(std::int64_t index, double beta, const Trial& trial);
    void decide(std::int64_t index, double beta);
    void decide_together(double beta);

    std::uint64_t seed_;
    std::int64_t size_ = 1;
    Rows rows_;
    std::unique_ptr<SwapEnergy> energy_;
    bool fresh_ = false;  // whether what it keeps was computed from the species
    std::vector<std::int32_t> species_;
    std::vector<std::int64_t> origin_;
    std::vector<std::pair<int, int>> pairs_;
    std::vector<std::uint8_t> trade_;  // whether species a and b do, at a * elements + b
    bool neighbors_only_;
    std::vector<Pair> near_;  // by the first, then the second
    // the atoms of each species that may move, and the place of each in its list
    std::vector<std::vector<std::int64_t>> lists_;
    std::vector<std::int64_t> place_;
    std::vector<Swap> swaps_;
    // of decide_together: the swaps attempted, their atoms and their trials
    std::vector<std::int64_t> attempts_;
    std::vector<Pair> partners_;
    std::vector<Trial> trials_;
    // The lowest claim on each atom: the batches count down in the upper half,
    // so that a claim of a later batch wins and none is ever cleared.
    std::unique_ptr<std::atomic<std::uint64_t>[]> claims_;
    std::uint64_t round_;
};

}  // namespace mdapy::monte_carlo
