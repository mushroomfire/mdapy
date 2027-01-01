// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Metropolis Monte Carlo of changes of element: an atom becomes one of another
// element of a set, at fixed places and at given gains of energy by the element
// (the semi-grand canonical ensemble), with or without a parabola in the number
// of atoms of an element that holds it near a target (the variance-constrained
// ensemble). The states have the weight exp(-W / kT) with
//
//   W = U - sum over the atoms of gain[element] + sum of k (n - target)^2.
//
// The changes of a batch are drawn together, each a place, alike among those
// whose atom is of the set and may change, and one of the other elements, alike.
// Each claims its atom and all neighbors, the lowest index winning, and is kept
// when it holds all it claimed. A term of the energy that two kept changes both
// touch would need an atom claimed by both, so the change of U by each is the
// same number whether the others are made or not: these are computed together.
// The decisions are made one after the other in the order of the index, with
// the numbers n as they are then.
//
// Why this keeps the distribution: a change leaves the set of places as it is,
// so how many are drawn, which places and which of them are kept depend on the
// random numbers alone, never on the elements. At a given place, drawing one of
// the other elements and accepting by Metropolis is reversible for the weight
// above; the batch is a product of such steps, each with its true change of W;
// and a product of steps that leave a distribution as it is, the places given,
// leaves it so in the mean over the places too. Every draw claims, and has
// something to change: nothing drawn is passed over for what the elements are.

#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "core/parallel.h"
#include "monte_carlo/swap.h"

namespace mdapy::monte_carlo {

// The number of changes drawn in a batch, for so many places among n atoms of so
// many pairs in their rows: of these numbers only.
std::int64_t change_batch_size(std::int64_t places, std::int64_t pairs, std::int64_t n);

// What the elements of the set weigh, each in the order of the set.
struct Weights {
    std::vector<double> gains;      // eV, only differences matter
    std::vector<double> stiffness;  // k in eV, 0 for none
    std::vector<double> targets;    // of n, not a whole number in general
};

// The rise of W when an atom of species a of the set becomes one of species b
// and U rises by energy, with so many atoms of each now.
inline double rise_of(double energy, std::size_t a, std::size_t b, const Weights& weights,
                      const std::vector<std::int64_t>& numbers) {
    return energy - (weights.gains[b] - weights.gains[a]) +
           weights.stiffness[b] *
               (2.0 * (static_cast<double>(numbers[b]) - weights.targets[b]) + 1.0) -
           weights.stiffness[a] *
               (2.0 * (static_cast<double>(numbers[a]) - weights.targets[a]) - 1.0);
}

struct ChangeCounts {
    std::int64_t drawn = 0;
    std::int64_t attempted = 0;  // holding all they claimed
    std::int64_t accepted = 0;
    double energy = 0.0;  // the sum of the changes of U accepted, eV
};

// The Markov chain of the elements of atoms at fixed positions.
class ChangeChain {
public:
    // elements, cutoff, make and the list as of SwapChain. set: the species that
    // atoms change between, each once, at least two. mask: the atoms that may
    // change, or null for all; those of a species outside the set never do.
    ChangeChain(int elements, double cutoff, const MakeEnergy& make, std::int64_t n,
                const std::int32_t* species, const double* positions, const double* matrix,
                const std::int64_t* offsets, const index_t* neighbors, const std::int8_t* shifts,
                std::vector<int> set, const std::uint8_t* mask, std::uint64_t seed);

    // The number of changes drawn in a batch, at first that of
    // change_batch_size.
    std::int64_t size() const { return size_; }
    void set_size(std::int64_t size);
    // Batches of changes at kt in eV, numbered from first: the random numbers of a
    // batch depend on the seed and its number only.
    ChangeCounts run(std::int64_t batches, std::int64_t first, double kt, const Weights& weights,
                     const Control& control = {});
    // The energy U in eV, from the species as they are.
    double energy(const Control& control = {});
    // The number in the set of the species of each atom, -1 outside it.
    std::vector<std::int32_t> members() const;
    // The atoms of each species of the set among the places.
    const std::vector<std::int64_t>& numbers() const { return numbers_; }
    std::int64_t places() const { return static_cast<std::int64_t>(places_.size()); }

private:
    struct Change {
        std::int64_t atom;
        std::uint64_t other;  // the random word of the new element
        double uniform;
        bool kept;
    };
    void draw(std::int64_t index, std::int64_t batch);
    void decide(double kt, const Weights& weights, ChangeCounts& counts);

    std::uint64_t seed_;
    std::int64_t size_ = 1;
    Rows rows_;
    std::unique_ptr<SwapEnergy> energy_;
    bool fresh_ = false;  // whether what it keeps was computed from the species
    std::vector<std::int32_t> species_;
    std::vector<int> set_;
    std::vector<int> member_;  // the number in the set of each species, else -1
    std::vector<std::int64_t> places_, numbers_;
    std::vector<Change> changes_;
    std::vector<std::int64_t> kept_;  // the indices of a batch that are
    std::vector<Move> moves_;
    std::vector<Trial> trials_;
    std::vector<std::uint8_t> accepted_;
    Claims claims_;
};

}  // namespace mdapy::monte_carlo
