// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// What the fine structure of X-ray absorption (EXAFS) needs: the self energy of an
// electron in an electron gas, the scattering of an electron by a muffin tin, and
// the paths of the electron over two and three atoms. In hartree atomic units.
//
// An amplitude of scattering is t_l = exp(i delta_l) sin(delta_l); the momentum p
// between the atoms is complex, its imaginary part the inverse mean free path.

#pragma once

#include <array>
#include <complex>
#include <cstdint>
#include <span>
#include <vector>

#include "core/parallel.h"

namespace mdapy::analysis {

// ----- the self energy -----

// The self energy of an electron of momentum k > fermi in an electron gas of this
// Fermi momentum, on the energy shell, in the approximation of Hedin and Lundqvist:
// exchange, and one plasmon of frequency w(q), w^2 = wp^2 + fermi^2 q^2 / 3 + q^4 / 4.
double self_energy_real(double k, double fermi);
double self_energy_imaginary(double k, double fermi);

// Their sum less the real part at the Fermi momentum, the real part from a table.
std::complex<double> self_energy_excess(double k, double fermi);

// ----- a muffin tin -----

struct MuffinTin {
    std::span<const double> radius;  // 2 n + 1 points, the last the edge of the muffin tin
    std::span<const double> stretch;  // dr / ds there, s the even mesh
    double step = 0.0;                // of s between two points
    double charge = 0.0;              // of the nucleus
    std::span<const std::complex<double>> kinetic;  // (momenta, 2 n + 1): E - V(r)
    std::span<const std::complex<double>> outside;  // (momenta): E - V between the atoms
    std::span<const std::complex<double>> momentum;
};

// The amplitudes t (momenta, kappas) of the waves of the Dirac equation with the
// quantum numbers kappa. With weight (2 n + 1), overlap (momenta, kappas) becomes the
// integral of weight times the large component, normalized between the atoms.
void scatter_muffin_tin(const MuffinTin& tin, std::span<const int> kappas,
                        std::span<std::complex<double>> t, std::span<const double> weight,
                        std::span<std::complex<double>> overlap, const Control& control);

// z j_l(z), z h_l(z) (outgoing) and their derivatives, l = 0 to those of the spans.
void riccati_bessel(std::complex<double> z, std::span<std::complex<double>> j,
                    std::span<std::complex<double>> h, std::span<std::complex<double>> dj,
                    std::span<std::complex<double>> dh);

// ----- distances -----

// Counts of the distances in bins, and the exact sums of their places in the bin
// (from 0 to 1) as multiples of 2^-32, both (types, types, bins).
struct DistanceBins {
    std::vector<std::int64_t> counts, places;
};

inline constexpr double kPlaceUnit = 4294967296.0;

// The distances of the pairs of a neighbor list; those beyond the bins are left out.
template <class Index>
DistanceBins bin_distances(std::span<const std::int64_t> offsets, std::span<const Index> neighbors,
                           std::span<const double> distances, std::span<const std::int32_t> type,
                           int types, double width, int bins, const Control& control);

// ----- paths -----

using Vector3 = std::array<double, 3>;

// The atoms around each absorber, one absorber after another.
struct Neighborhoods {
    std::span<const std::int64_t> starts;  // absorbers + 1
    std::span<const Vector3> positions;    // from the absorber
    std::span<const std::int32_t> kinds;
};

struct PathOptions {
    int kinds = 0;  // of scatterers; the last is the absorber itself
    int momenta = 0;
    int waves = 0;      // l from 0
    std::span<const int> final_waves;  // l of the electron at the absorber, at most 2
    std::span<const std::complex<double>> finals;  // (final waves, momenta): their factors
    std::span<const std::complex<double>> t;      // (kinds, momenta, waves)
    std::span<const std::complex<double>> momentum;  // (momenta)
    std::span<const int> probes;  // momenta at which the strength of a path is estimated
    double longest = 0.0;         // half the length of a path
    double fade = 0.0;            // length over which the longest paths fade out
    double weakest = 0.0;         // estimated strength of a path that is left out
    double bin = 0.0;             // of half the length
    int blocks = 1;               // parts of the absorbers with a result each
    // the momenta of the result, and its amplitudes as weights of those at momentum
    std::span<const std::complex<double>> fine;   // (fine)
    std::span<const double> interpolation;        // (fine, momenta)
};

struct PathSums {
    std::vector<std::complex<double>> values;  // (blocks, fine), the mean over the absorbers
    std::array<std::int64_t, 2> paths{};       // over two and three atoms
};

// The sum of all paths over two and three atoms. The fine structure is its imaginary
// part, where the factor of a final wave is exp(2 i delta) of the absorber.
PathSums scattering_paths(const Neighborhoods& around, const PathOptions& options,
                          const Control& control);

}  // namespace mdapy::analysis
