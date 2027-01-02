// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The flights of ions into a target of layers, each ion on its own. A layer is
// a cell of atoms repeated along its first two vectors, which lie in the
// surface, and along the third as well unless it is a film. The depth is z,
// from 0 at the surface. The flight itself is in flight.h.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "core/parallel.h"
#include "ions/flight.h"

namespace mdapy::ions {

inline constexpr int kMostAtoms = 384;  // near an ion

// The cell of a layer with atoms at fractional places from 0 to 1.
struct Frame {
    std::vector<double> places;  // (N, 3)
    std::vector<std::int32_t> kinds;
};

struct Layer {
    std::array<double, 9> cell;       // rows; the third components of the first two are 0
    std::vector<Frame> frames;        // an ion meets one of them
    std::vector<double> roots;        // (kinds, 3, 3) R of the mean products R R^T
    double thickness;                 // Angstrom, may be infinite
    bool repeated;                    // along the third vector
    bool shifted;                     // each image along it moved sideways at random
    std::vector<double> energies, stopping;
    double norm;  // the mean of the local factor, which divides it
};

// The coefficients of the repulsion of the ion and each kind, as Repulsion has them.
struct Pairs {
    std::vector<double> coefficients;  // (kinds, count, 4)
    int count;
    std::vector<double> charges, shifts, slopes, cutoffs, inverse_masses;
};

struct LocalStopping {
    bool on = false;
    double power = 0.0;
    std::vector<double> densities, factors;  // empty for a power
    std::vector<double> electrons;           // (kinds, points + 1) up to kDensityReach
    int points = 0;
};

// The energy given along the depth is kept in bins of this width in Angstrom, which
// doubles until this number of them reaches the depth.
inline constexpr double kFirstWidth = 0.5;
inline constexpr std::size_t kMostBins = 4096;

// Energy given to electrons and to atoms along the depth by one ion.
struct Losses {
    double width;
    std::vector<double> electronic, nuclear;
};

// The sums of the losses of ions in groups, for the errors of their means.
struct GroupLosses {
    double width;
    std::size_t bins;
    std::vector<double> sums;  // (groups, bins, 2)
};

struct Flights {
    std::vector<Ion> ions;
    std::vector<Recoil> recoils;  // in the order of the ions
    GroupLosses losses;           // ion i in group i % kGroups
};

inline constexpr std::size_t kGroups = 32;

class Target {
public:
    Target(std::vector<Layer> layers, Pairs pairs, LocalStopping local, double ion_mass);

    // positions, directions: (count, 3), the directions of length 1. The ions
    // have the numbers first, first + 1, ... for the random numbers.
    Flights run(std::uint64_t seed, std::int64_t first, std::span<const double> positions,
                std::span<const double> directions, std::span<const double> energies,
                double threshold, const Control& control) const;

    // The part of a layer, seen alone, in which an atom is within kMatterReach,
    // and the mean of the local factor over it (1 if there is none), from
    // `samples` even points.
    std::array<double, 2> mean_factor(int layer, std::int64_t samples, std::uint64_t seed,
                                      const Control& control) const;

    // The target as flight.h takes it, each table where `put` puts it: put(span)
    // returns the pointer to its copy of the values.
    template <class Put>
    TargetView view(Put&& put) const;

    // The most atoms within a radius, for a target of even density.
    double atoms_within(double radius) const;
    double radius() const { return radius_; }

private:
    struct Cells {  // the atoms of a frame sorted into bins of its cell
        std::vector<std::int32_t> first, atoms;
    };

    std::vector<Layer> layers_;  // the atoms in the order of the bins
    std::vector<double> tops_;  // of each layer and the bottom of the last
    std::vector<std::vector<Cells>> cells_;
    std::vector<std::array<double, 9>> inverses_;
    std::vector<std::array<int, 3>> shapes_;
    Pairs pairs_;
    LocalStopping local_;
    double ion_mass_;
    double cutoff_;  // of the repulsion
    double radius_;  // of the list of an ion
    double margin_;  // of the displacements
};

template <class Put>
TargetView Target::view(Put&& put) const {
    const auto all = [&](const auto& values) { return put(std::span(values)); };
    const double* coefficients = all(pairs_.coefficients);
    std::vector<Repulsion> pairs;
    for (std::size_t k = 0; k < pairs_.charges.size(); ++k) {
        pairs.push_back(
            {.coefficients = coefficients + 4 * k * static_cast<std::size_t>(pairs_.count),
             .count = pairs_.count,
             .inverse_step = pairs_.count / pairs_.cutoffs[k],
             .charge = pairs_.charges[k],
             .shift = pairs_.shifts[k],
             .slope = pairs_.slopes[k],
             .cutoff = pairs_.cutoffs[k]});
    }
    std::vector<LayerView> layers;
    for (std::size_t n = 0; n < layers_.size(); ++n) {
        const Layer& layer = layers_[n];
        std::vector<FrameView> frames;
        for (std::size_t k = 0; k < layer.frames.size(); ++k) {
            frames.push_back({.places = all(layer.frames[k].places),
                              .kinds = all(layer.frames[k].kinds),
                              .first = all(cells_[n][k].first),
                              .atoms = all(cells_[n][k].atoms)});
        }
        LayerView& to = layers.emplace_back();
        const auto& inverse = inverses_[n];
        std::ranges::copy(layer.cell, to.cell);
        std::ranges::copy(inverse, to.inverse);
        std::ranges::copy(shapes_[n], to.shape);
        for (std::size_t d = 0; d < 3; ++d) {
            to.slopes[d] = std::hypot(inverse[d], inverse[3 + d], inverse[6 + d]);
        }
        to.frame_count = static_cast<int>(frames.size());
        to.frames = all(frames);
        to.roots = all(layer.roots);
        to.top = tops_[n];
        to.bottom = tops_[n + 1];
        to.repeated = layer.repeated;
        to.shifted = layer.shifted;
        to.stopping = {.energies = all(layer.energies),
                       .values = all(layer.stopping),
                       .count = static_cast<int>(layer.energies.size())};
        to.norm = layer.norm;
    }
    TargetView out{};
    out.layer_count = static_cast<int>(layers.size());
    out.layers = all(layers);
    out.pairs = all(pairs);
    out.inverse_masses = all(pairs_.inverse_masses);
    out.ion_mass = ion_mass_;
    out.inverse_ion_mass = 1.0 / ion_mass_;
    out.radius = radius_;
    out.kept = radius_ - margin_;
    out.margin = margin_;
    out.end = tops_.back() + cutoff_ + margin_;
    out.local_on = local_.on;
    out.local = {.densities = all(local_.densities),
                 .factors = all(local_.factors),
                 .count = static_cast<int>(local_.densities.size()),
                 .power = local_.power};
    out.electrons = all(local_.electrons);
    out.points = local_.points;
    return out;
}

}  // namespace mdapy::ions
