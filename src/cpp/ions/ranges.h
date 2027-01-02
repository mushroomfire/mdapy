// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The flights of ions into a target of layers, each ion on its own. A layer is
// a cell of atoms repeated along its first two vectors, which lie in the
// surface, and along the third as well unless it is a film. The depth is z,
// from 0 at the surface. Each image of an atom has a thermal displacement of
// its own, computed from the seed, the ion, the image and the atom when the ion
// comes near, so that no crystal is stored and no thread matters.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "core/parallel.h"
#include "ions/flight.h"

namespace mdapy::ions {

inline constexpr std::size_t kMostLayers = 16;
// An ion with no atom this near loses nothing to electrons.
inline constexpr double kMatterReach = 4.0;

// The cell of a layer with atoms at fractional places from 0 to 1.
struct Frame {
    std::vector<double> places;  // (N, 3)
    std::vector<std::int32_t> kinds;
};

struct Layer {
    std::array<double, 9> cell;       // rows; the third components of the first two are 0
    std::vector<Frame> frames;        // an ion meets one of them
    std::vector<double> roots;        // (kinds, 3, 3) R of the mean products R R^T of the displacements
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

enum Fate : std::int32_t { kStopped = 0, kReflected = 1, kTransmitted = 2, kUnfinished = 3 };

struct Ion {
    double position[3];
    double direction[3];
    double energy;      // kinetic and potential
    double electronic;  // given to electrons and to atoms
    double nuclear;
    double path;
    double violation;  // of the balance of the energy, relative
    std::int32_t fate;
    std::int32_t reserved;
};

struct Recoil {
    std::int64_t ion;
    double position[3];  // of the site
    double direction[3];
    double energy;
    std::int32_t atom;
    std::int32_t kind;
    std::int32_t layer;
    std::int32_t reserved;
};

// Energy given to electrons and to atoms along the depth by one ion, on bins of
// `width`, which doubles when they get many.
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
    std::array<double, 2> mean_factor(std::size_t layer, std::int64_t samples,
                                      std::uint64_t seed, const Control& control) const;

private:
    struct Cells {  // the atoms of a frame sorted into bins of its cell
        std::array<int, 3> shape;
        std::vector<std::int32_t> first, atoms;
    };
    struct Site {
        double position[3];
        std::uint64_t image;
        std::int32_t atom;
        std::int32_t kind;
    };

    template <class Found>
    void sites(std::size_t layer, double top, double bottom, const double* center, double radius,
               std::uint64_t seed, std::uint64_t ion, Found&& found) const;
    template <class Found>
    void sites(const double* center, double radius, std::uint64_t seed, std::uint64_t ion,
               Found&& found) const;
    void displace(const Site& site, std::uint64_t seed, std::uint64_t ion, double* out) const;
    std::size_t layer_at(double depth) const;
    void fly(std::uint64_t seed, std::uint64_t number, double threshold, Ion& ion,
             std::vector<Recoil>& recoils, Losses& losses) const;

    std::vector<Layer> layers_;
    std::vector<double> tops_;  // of each layer and the bottom of the last
    std::vector<std::vector<Cells>> cells_;
    std::vector<std::array<double, 9>> inverses_;
    Pairs pairs_;
    LocalStopping local_;
    std::vector<Repulsion> repulsions_;
    double ion_mass_;
    double cutoff_;  // of the repulsion
    double reach_;   // of everything
    double margin_;  // of the displacements
};

}  // namespace mdapy::ions
