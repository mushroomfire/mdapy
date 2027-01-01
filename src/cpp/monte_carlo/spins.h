// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Monte Carlo of classical spins on places that stay (spin_moves.h has the moves and
// why they are right). No CUDA syntax.

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/index.h"
#include "monte_carlo/spin_moves.h"
#include "monte_carlo/spin_pairs.h"

namespace mdapy::monte_carlo {

// Gives each of n spins the lowest color, from 0, that no neighbor has yet, taking them
// in the order of order; the number of colors. At most one more than the most
// neighbors of a spin, whatever the cell.
int color_spins(std::int64_t n, const std::int64_t* offsets, const index_t* neighbors,
                const std::int64_t* order, std::int32_t* colors);

// The spins as Python gives them: by color, and then a list of both ends of every bond,
// none of a spin with itself.
struct SpinSample {
    std::vector<std::int64_t> colors;  // where each color starts, and n
    const std::int64_t* offsets;       // (n + 1)
    const index_t* neighbors;          // (pairs)
    const double* couplings;           // (pairs)
    const std::int32_t* kinds;         // (pairs), or null
    const double* table;               // (rows, 9)
    std::int64_t rows;
    const double* fields;       // (n, 3)
    const double* anisotropy;   // (n), or null
    const double* axes;         // (n, 3)
    const double* sizes;        // (n) Bohr magnetons
    const std::int32_t* groups;  // (n) from 0 to group_count - 1
    int group_count;
    const std::int64_t* ids;  // (n)
    const double* spins;      // (n, 3) unit vectors
    std::uint64_t seed;
};

// The moves of a sweep: heat bath of every spin, over-relaxation so many times, and
// Metropolis where an axis holds any spin.
struct SpinSweep {
    double beta;       // 1/eV
    int over_relaxation;
    double width;      // of the steps of Metropolis, at most 2
};

struct PairSweep {
    double beta;   // 1/eV
    double width;  // of the steps, at most 2
    int rounds;
};

// The chain on the processor. The same random numbers, and the same spins, for any
// number of threads.
class SpinChain {
public:
    explicit SpinChain(const SpinSample& sample);

    // So many sweeps from the one of this number; counts (2 kSpinMoves): added to.
    void run(std::int64_t sweeps, std::int64_t first, const SpinSweep& sweep, std::int64_t* counts);
    // The same with the moment of all the spins across z held (spin_pairs.h): a sweep
    // has a pass in each color and then rounds in which every color meets another.
    // counts (2): the pairs that moved or might have, and those that did.
    void hold(std::int64_t sweeps, std::int64_t first, const PairSweep& sweep, std::int64_t* counts);
    // (4 + 3 groups): the energy in eV, the torque in eV, and the moment of each
    // group in Bohr magnetons.
    void measure(double* out) const;
    int measures() const { return 4 + 3 * groups_; }
    std::int64_t size() const { return static_cast<std::int64_t>(ids_.size()); }
    void spins(double* out) const;

private:
    template <int Move>
    void pass(const SpinSweep& sweep, std::uint64_t number, std::uint64_t pass, std::int64_t* counts);
    SpinView view() const;

    std::vector<std::int64_t> colors_, offsets_, ids_;
    std::vector<index_t> neighbors_;
    std::vector<std::int32_t> kinds_, group_;
    std::vector<double> couplings_, table_, fields_, anisotropy_, axes_, sizes_, spins_;
    int groups_;
    std::uint64_t seed_;
};

}  // namespace mdapy::monte_carlo
