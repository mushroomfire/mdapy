// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The pairs of a periodic system up to a long distance, as an energy of its
// structure factor needs them: how many there are at each distance, shared
// between the knots of cubic B-splines, and the forces of pair potentials
// given on the same knots. The structure factor made of the shared numbers and
// the forces made of the splines belong to one energy exactly.
//
// Everything that many pairs add to is a whole number of a small unit, so that
// it has the same bits whatever the number of threads and the order of the
// pairs, each of which is there once.

#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/parallel.h"
#include "neighbor/frame.h"

namespace mdapy::calculators {

// The numbers of pairs shared between knots, counts[channel * knots + k] of
// unit each.
struct PairCounts {
    std::vector<std::int64_t> counts;
    double unit;
};

// The number of binary digits after the point that terms up to largest, count
// of them at most, may have in sums of whole numbers, which then stay below
// 2^62.
int scattering_digits(double largest, std::int64_t count);

// The atoms sorted into cells, which find each pair closer than the cutoff
// once. A pair of the species a and b belongs to the channel of (a, b), 0 to
// types (types + 1) / 2 - 1 in the order (0, 0), (0, 1), ..., (1, 1), ...
class ScatteringPairs {
public:
    // positions: n x 3; matrix: 3 x 3, rows a, b, c; origin: 3; species: n,
    // from 0 to types - 1. Knot k of each channel lies at (k - 1) cutoff /
    // intervals, k from 0 to intervals + 2. The box is periodic along every
    // direction; throws NotScattering for one thinner than twice the
    // cutoff.
    ScatteringPairs(std::span<const double> positions, std::span<const std::int32_t> species,
                    int types, const double* matrix, const double* origin, double cutoff,
                    int intervals, const Control& control = {});

    int channels() const { return types_ * (types_ + 1) / 2; }
    int knots() const { return intervals_ + 3; }

    // A number that the pairs closer than the cutoff do not exceed.
    std::int64_t most_pairs() const { return most_pairs_; }

    // The weights of the four knots around each pair, added up by channel.
    PairCounts histogram(const Control& control = {}) const;

    // The forces (n x 3) of the energy sum over pairs of sum over k of
    // splines[channel * knots + k] times the B-spline of knot k, and its
    // virial (3 x 3), positive under compression.
    void forces(std::span<const double> splines, std::span<double> forces,
                std::span<double, 9> virial, const Control& control = {}) const;

private:
    // a row of cells along the first direction beside a cell: its steps along
    // the other two, and the first and the last step along the first
    struct Row {
        std::int64_t y, z, first, last;
    };
    struct Block;

    template <class Visit>
    void visit(std::int64_t cell, const Visit& visit) const;

    int types_, intervals_;
    std::int64_t atoms_;
    neighbor::Frame frame_;
    double cutoff_;
    std::array<std::int64_t, 3> cells_;
    std::vector<Row> rows_;              // those that hold each pair of cells once
    std::vector<std::int64_t> starts_;   // the first slot of each cell, and the end
    std::vector<std::int64_t> order_;    // the atom of each slot
    std::vector<double> x_, y_, z_;      // its image in the box
    std::vector<std::int32_t> species_;
    std::int64_t most_pairs_ = 0;
};

// out[i] = sum over c of weights[i, c] sum over k of kernel[i, k] values[c, k],
// kernel: rows x columns; weights: rows x channels; values: channels x columns.
void project(std::span<const double> kernel, std::span<const double> weights,
             std::span<const double> values, std::int64_t rows, std::int64_t columns,
             std::int64_t channels, std::span<double> out, const Control& control = {});

// The transpose: out[c, k] = sum over i of row[i] weights[i, c] kernel[i, k].
void project_back(std::span<const double> kernel, std::span<const double> weights,
                  std::span<const double> row, std::int64_t rows, std::int64_t columns,
                  std::int64_t channels, std::span<double> out, const Control& control = {});

// A structure that has nothing in common with the measurement: a fitted factor
// that is not positive.
class NothingInCommon : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// A system whose scattering cannot be compared: a box thinner than twice the
// cutoff, or an element without a weight.
class NotScattering : public std::invalid_argument {
public:
    using std::invalid_argument::invalid_argument;
};

// The factor and the constant that bring a model nearest to what it is
// compared with, each point in units of its error; those not fitted 1 and 0.
struct ScatteringFit {
    double scale = 1.0;
    double offset = 0.0;
};

// A measured curve made ready for a cutoff (calculators/_scattering.py), M of
// its points compared with the model.
struct ScatteringCurve {
    std::string name;              // for messages
    std::vector<double> uniform;   // (Q,): what a uniform density of 1 adds to S at each q
    std::vector<std::int64_t> used;  // (M,): of an S(q), the q compared
    std::vector<double> transform;   // (M, Q): of a G(r), its transform of S(q) - 1; else empty
    std::vector<double> target;    // (M,)
    std::vector<double> error;     // (M,), positive
    bool scale = false, offset = false;  // whether each is fitted

    std::int64_t points() const { return static_cast<std::int64_t>(target.size()); }
};

// Throws NothingInCommon for a fitted factor that is not positive.
ScatteringFit fit_scattering(const ScatteringCurve& curve, std::span<const double> model);

// The energy of the curves, and its part of the pressure times the volume that
// comes with the uniform density.
struct ScatteringEnergy {
    double energy = 0.0;
    double uniform = 0.0;
};

// pairs: what the pairs add to S at each q, curve after curve; by_q: the
// derivative of the energy with each of them. each: the weight times the
// number of atoms, over that of the points of all curves.
ScatteringEnergy scattering_energy(std::span<const ScatteringCurve> curves,
                                   std::span<const double> pairs, double density, double each,
                                   std::span<double> by_q);

// What a pair of each two elements weighs in S at each q, both its orders
// counted: out[i, c] (rows x channels) of the weights of the elements
// (rows x elements) and the numbers of their atoms. Throws
// NotScattering where the mean weight of the atoms is zero.
void scattering_pair_weights(std::span<const double> elements,
                             std::span<const std::int64_t> numbers, std::span<double> out);

}  // namespace mdapy::calculators
