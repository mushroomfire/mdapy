// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Cluster dynamics: the rate equations of clusters of vacancies and
// interstitials in time. Sizes carry a sign, +n for n interstitials and -n for
// n vacancies, 0 is the perfect crystal with the concentration 1. Every reaction
// of a mobile cluster m with a cluster x follows one rule,
//
//     R = A D_m [c_m c_x - c_(m+x) exp(-(F_m + F_x - F_(m+x)) / kT)],
//
// with the absorption A of x for m. Large sizes form classes, whose
// concentrations are linear in the size and described by two unknowns, the
// number N = sum c and the moment P = sum (x - middle) c / s, where s^2 is the
// mean of (x - middle)^2. The reactions of a class are summed at the nodes of
// reaction_nodes, which keep the number and the content exactly.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "core/parallel.h"

namespace mdapy::rate_theory {

// What a cluster becomes, if it is no class: the perfect crystal, or a cluster
// beyond the largest size of vacancies or of interstitials.
inline constexpr std::int32_t kNothing = -1;
inline constexpr std::int32_t kBelow = -2;
inline constexpr std::int32_t kAbove = -3;

// The reactions of immobile clusters with mobile ones: clusters of the size
// `size` of the class `from` become clusters of the class `to` with the mobile
// one. `weight` is the number of sizes that a node stands for. The nodes of one
// (mobile, from, to) follow each other.
struct Nodes {
    std::vector<std::int32_t> mobile, from, to;
    std::vector<double> size, weight;
};

// low, high: the first and the last size of each class, rising, without 0.
// mobile: the sizes of the mobile clusters, each a class of one size.
Nodes reaction_nodes(std::span<const std::int64_t> low, std::span<const std::int64_t> high,
                     std::span<const std::int64_t> mobile);

// Lengths in Angstrom, energies in eV, times in s, concentrations per atom.
struct Sample {
    std::span<const std::int64_t> low, high, mobile;
    // of each mobile size
    std::span<const double> prefactor;  // of its diffusion, A^2/s
    std::span<const double> barrier;
    std::span<const double> energy;  // of formation
    std::span<const double> line;    // efficiency times density of dislocations, 1/A^2
    // of each node: 4 pi times the capacity per atomic volume, 1/A^2, and
    // F_m + F_x - F_(m+x)
    std::span<const std::int32_t> node_mobile, node_from, node_to;
    std::span<const double> node_size, node_weight, node_absorption, node_energy;
    // of each pair of mobile clusters, first <= second, the class they become or kNothing
    std::span<const std::int32_t> pair_first, pair_second, pair_to;
    std::span<const double> pair_first_absorption, pair_second_absorption, pair_energy;
    std::span<const double> production;  // of each class, per displaced atom
    double thickness = 0.0;              // of a foil, 0 for none
    double radius = 0.0;                 // of a grain, 0 for none
};

struct Stage {
    double duration;
    double first_temperature, last_temperature;
    double dose_rate;
};

enum class Outcome { finished, too_many_steps, step_too_small };

struct Report {
    Outcome outcome;
    double time;  // reached, from the start of the stage
    std::int64_t steps, rejected;
};

// Defects of vacancies and of interstitials: produced, absorbed by the sinks,
// outgrown the largest size.
inline constexpr std::size_t kAccounts = 6;
using Accounts = std::array<double, kAccounts>;

class RateEquations {
public:
    explicit RateEquations(const Sample& sample);
    ~RateEquations();
    RateEquations(const RateEquations&) = delete;
    RateEquations& operator=(const RateEquations&) = delete;

    std::size_t classes() const;

    // state: (classes, 2) the number and the moment of each class.
    // changes: theirs in a second at a temperature and a dose rate.
    Accounts change(std::span<const double> state, double temperature, double dose_rate,
                    std::span<double> changes);

    // Goes through a stage and changes the state and the accounts. saved receives
    // them at each of the times, rising up to the duration: (times, 2 classes + 6).
    Report run(const Stage& stage, double tolerance, std::int64_t max_steps,
               std::span<double> state, Accounts& accounts, std::span<const double> times,
               std::span<double> saved, const Control& control);

private:
    class System;
    std::unique_ptr<System> system_;
};

}  // namespace mdapy::rate_theory
