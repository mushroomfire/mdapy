// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Grand canonical Monte Carlo: atoms of one element, the gas, come and go at a
// given chemical potential mu, all other atoms at their places. The states have
// the weight zeta^n exp(-U / kT) / n!, n the atoms of the gas and zeta =
// exp(mu / kT) over the cube of the thermal wavelength.
//
// A round: the caller draws trial points, a Poisson number of them, uniform in
// the box with a mean density rho. The points are these and the atoms of the gas;
// each is there or not. In an order that depends on the places of the points and
// on random numbers, one after the other each may change that:
//
//   not there -> there   with the probability min(1, zeta / rho exp(-dU / kT))
//   there -> not there   with the probability min(1, rho / zeta exp(-dU / kT))
//
// A point closer than min_distance to another atom that is there is passed over.
// Then the points that are not there are forgotten.
//
// Why this keeps the distribution: together, the gas and a cloud of points that
// nothing feels, of the density rho, have the weight zeta^n rho^m exp(-U / kT) by
// their places without labels, n there and m not; drawing the cloud anew keeps it.
// A round changes only which points are there, never the points. Given these, one
// change is a step of Metropolis for that weight, and whether a point is passed
// over depends on the others alone, so the step back is as likely. A product of
// such steps in an order that does not know which points are there keeps the
// weight, and so does forgetting the cloud. No number of atoms enters, so nothing
// has to be known of what happens far away: points that share no atom within
// their cutoffs are decided together, as the claims of swap.h tell.

#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "core/parallel.h"
#include "monte_carlo/swap.h"

namespace mdapy::monte_carlo {

constexpr std::uint64_t kExchangeStream = 13;  // of the random numbers

struct ExchangeCounts {
    std::int64_t trials = 0;    // points that were not there
    std::int64_t inserted = 0;
    std::int64_t present = 0;   // points that were there
    std::int64_t removed = 0;
    std::int64_t energies = 0;  // energy changes computed
    std::int64_t steps = 0;     // times that some were computed together
    double energy = 0.0;        // the sum of the changes of U accepted, eV
};

// What a round asks of a potential: the energy changes in eV of moves of single
// atoms, each alone from the state now; and some moves made, of which no two
// share an atom that they claim.
struct ExchangeEnergies {
    std::function<void(const std::vector<Move>&, std::vector<double>&)> changes;
    std::function<void(const std::vector<Move>&)> make;
};

// The points of a round and the order of their decisions.
class ExchangePoints {
public:
    // The atoms and trial points at positions (n, 3) in a box; points: which of
    // them may come and go, null for none to leave out. cutoff: of the rows.
    ExchangePoints(std::int64_t n, const double* positions, const double* matrix,
                   const double* origin, const bool* pbc, double cutoff,
                   const std::uint8_t* points);
    struct Decision {
        std::int64_t atom;
        double uniform;
        std::uint8_t color;
    };
    // The points in the order of their decisions of a round.
    std::vector<Decision> order(std::uint64_t seed, std::uint64_t number) const;
    // A round, whose random numbers are those of the seed and its number: species
    // (n,) gas where there and nothing where not, changed as the decisions are.
    // log_ratio: ln(zeta / rho). min_distance: at most the cutoff, beyond which the
    // rows have no pair.
    ExchangeCounts round(const Rows& rows, std::int32_t* species, int gas, int nothing,
                         std::uint64_t seed, std::uint64_t number, double kt, double log_ratio,
                         double min_distance, const ExchangeEnergies& energies) const;

private:
    double cutoff_;
    std::vector<std::int64_t> points_;
    // Cells at least two cutoffs wide, an even number along a side or one: points
    // of two cells of a color share no atom, so that few wait for each other.
    std::vector<std::uint8_t> color_;
    std::vector<double> x_;  // of the points, for a tie of their random keys
};

// The number of trial points of a round, a Poisson number with this mean: the sum
// of those of equal parts of the box with a mean of 16 at most, each from the
// inverse of its distribution, with no approximation at any mean but the 53 bits of
// the uniform numbers.
std::int64_t trial_number(double mean, std::uint64_t seed, std::uint64_t number);

// The places of so many trial points: three fractions of the box for each, uniform
// in (0, 1).
void trial_places(std::int64_t count, std::uint64_t seed, std::uint64_t number, double* out);

// Atoms and trial points at fixed places on the processor.
class ExchangeChain {
public:
    // elements, cutoff, make and the list as of SwapChain, of a potential whose
    // last species is nothing (nothing.h); points as of ExchangePoints.
    ExchangeChain(int elements, double cutoff, const MakeEnergy& make, std::int64_t n,
                  const std::int32_t* species, const double* positions, const double* matrix,
                  const double* origin, const bool* pbc, const std::int64_t* offsets,
                  const index_t* neighbors, const std::int8_t* shifts, int gas,
                  const std::uint8_t* points, std::uint64_t seed);
    ExchangeCounts round(std::uint64_t number, double kt, double log_ratio, double min_distance);
    double energy();
    const std::vector<std::int32_t>& species() const { return species_; }

private:
    std::uint64_t seed_;
    int gas_, nothing_;
    Rows rows_;
    std::unique_ptr<SwapEnergy> energy_;
    bool fresh_ = false;  // whether what it keeps was computed from the species
    std::vector<std::int32_t> species_;
    ExchangePoints points_;
    std::vector<Trial> trials_;
};

}  // namespace mdapy::monte_carlo
