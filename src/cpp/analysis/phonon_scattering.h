// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Three-phonon scattering: the rates at which the modes of one wave vector q
// scatter with the pairs of modes of the wave vectors q' of a mesh and
// q'' = q - q', for the thermal conductivity in the relaxation-time
// approximation.
//
// Wave vectors are points g of the mesh, q = g / counts in units of the
// reciprocal lattice vectors, numbered with the third component fastest.
// Polarization vectors carry the phase exp(i q r) of the place r of their atom
// in the cell, and phases of cells go by lattice vectors, so that everything
// here is periodic in q and q'' needs no moving back into the mesh. b = 3n is
// the number of modes.

#pragma once

#include <complex>
#include <cstdint>
#include <vector>

#include "core/parallel.h"

namespace mdapy::analysis {

// The pairs q', q'' of one wave vector q, by their points of the mesh.
struct PhononTriplets {
    const double* frequencies;  // (N x b) of every point, ascending in each
    std::int64_t modes;         // b
    const double* levels;       // (b) those of q
    std::int64_t count;
    const std::int64_t* second;  // (count) q'
    const std::int64_t* third;   // (count) q''
    double live;                 // modes at or below this frequency do not scatter
};

// The weights of the two deltas of the conservation of energy, each
// (count x b x b x b) by the mode of q', of q'' and of q: joined of
// w - w' - w'' and parted of (w + w' - w'') - (w - w' + w''), per unit of the
// frequencies; zero for the modes of q that do not scatter. whole, only where
// it is asked for, is the sum of all three deltas, which the coupling of q to
// q' and q'' takes.
struct TripletWeights {
    std::vector<double> joined;
    std::vector<double> parted;
    std::vector<double> whole;
};

// The tetrahedra that share a point of the mesh: steps (points x 3) to the
// points around it, corners (count x 4) of each tetrahedron among them, the
// point itself first, and how many times each one counts.
struct TetrahedronStar {
    std::int64_t counts[3];
    const std::int64_t* steps;
    std::int64_t points;
    const std::int64_t* corners;
    const double* times;
    std::int64_t count;
};

// The weights by linear tetrahedra, q'' stepping back as q' steps, negative
// frequencies taken as zero. Corners closer than same are one value.
TripletWeights tetrahedron_triplet_weights(const PhononTriplets& triplets,
                                           const TetrahedronStar& star, double same, bool whole,
                                           const Control& control = {});

// The weights by Gaussians of width sigma.
TripletWeights gaussian_triplet_weights(const PhononTriplets& triplets, double sigma, bool whole,
                                        const Control& control = {});

// The weights by linear tetrahedra of the delta of w - w' for elastic
// scattering from q to each wave vector q' of the triplets, whose third is not
// used: (count x b x b) by the mode of q' and of q.
std::vector<double> tetrahedron_weights(const PhononTriplets& triplets,
                                        const TetrahedronStar& star, double same,
                                        const Control& control = {});

// The bonds of the third order force constants of an atom a, an atom b and an
// atom c: each is the step from the cell of c to that of b, of one pair (c, b)
// of atoms of the cell, in the order of the pairs, c first.
struct CubicBonds {
    std::int64_t atoms;                // n of the cell
    std::int64_t counts[3];            // of the mesh
    const std::int64_t* pair_offsets;  // (n n + 1) the bonds of each pair
    const std::int64_t* steps;         // (bonds x 3) cells
};

// The force constants themselves, those of each bond together, in the order
// of the atom a.
struct CubicTerms {
    const std::int64_t* offsets;  // (bonds + 1) the terms of each bond
    const std::int64_t* atoms;    // (terms) a
    const std::int64_t* cells;    // (terms x 3) cell of c less that of a
    const double* values;         // (terms x 27) by the axes of a, b and c
};

// The force constants contracted with the modes of the point q, of vectors
// (b x b, mode first) over the square roots of the masses, conjugate, and
// with the phases of q: what three_phonon_rates takes.
std::vector<double> fold_constants(const CubicBonds& bonds, const CubicTerms& terms, std::int64_t q,
                                   const std::complex<double>* vectors,
                                   const Control& control = {});

// The same for any q, in units of the reciprocal lattice vectors.
std::vector<double> fold_constants_at(const CubicBonds& bonds, const CubicTerms& terms,
                                      const double* q, const std::complex<double>* vectors,
                                      const Control& control = {});

// The rates (temperatures x b) of the modes of q: the sum over the pairs q',
// q'', times (count) each, and over their modes, of |Phi|^2 / (w w' w'') times
// the deltas weighted by the occupations.
// And, where the weights hold the whole of the deltas, the coupling of the
// modes of q to those of q' and of q'' in the symmetrized Boltzmann equation,
// of which the rates are the diagonal, each (count x temperatures x b x b) by
// the mode of q first: the sum over the third modes of |Phi|^2 / (w w' w'')
// times the whole of the deltas times sqrt(n (n + 1)) of the third mode, for
// one pair of the times.
struct ScatteringRates {
    std::vector<double> rates;
    std::vector<double> second;
    std::vector<double> third;
};

// vectors (N x b x b) the polarization vectors of every point, mode first,
//   over the square roots of the masses;
// folded, of fold_constants for q; joined, parted and whole, the weights of
//   the triplets, whole null without the coupling; occupations (temperatures
//   x N x b) those of Bose and Einstein.
// Weights are averaged over the modes of q' and of q'' whose frequencies
// follow each other closer than degenerate.
ScatteringRates three_phonon_rates(const PhononTriplets& triplets, const CubicBonds& bonds,
                                   const double* folded, const double* joined, const double* parted,
                                   const double* whole, const double* times,
                                   const std::complex<double>* vectors, const double* occupations,
                                   std::int64_t temperatures, double degenerate,
                                   const Control& control = {});

// The pairs q', q'' of a wave vector q that need not be a point of the mesh.
// q' is a point of the mesh; the frequencies of q'' are those of a mesh of the
// same steps through another point, (N x b) as well.
struct SpectrumPairs {
    const double* second_frequencies;  // (N x b) ascending in each
    const double* third_frequencies;   // (N x b)
    std::int64_t modes;                // b
    std::int64_t count;
    const std::int64_t* second;  // (count) q'
    const std::int64_t* third;   // (count) q'' in its own mesh
    const double* times;         // (count) how many times each pair counts
    // (count x b x b) of the modes of q' and of q'', over the square roots of
    // the masses
    const std::complex<double>* second_vectors;
    const std::complex<double>* third_vectors;
    double live;  // modes at or below this frequency do not scatter
};

// The rates of three_phonon_rates, not divided by the frequencies of the modes
// of q, as functions of the frequency: (temperatures x b x (count + own)). The
// first count values are at the frequencies 0, step, 2 step, ..., each the mean
// over the frequencies around it, weighed by the triangle that falls to zero at
// the next, so that the straight lines between them keep the integral of the
// rate and its first moment however narrow a peak is; the others at the levels,
// ascending, themselves. The deltas are integrated by linear tetrahedra,
// corners closer than same one value, or without a star replaced by Gaussians
// of the width, cut at ten times it and wide against the step, whose rates are
// those at the frequencies. thermal is, of each temperature, what times a
// frequency is the energy over kT.
std::vector<double> three_phonon_spectrum(const SpectrumPairs& pairs, const CubicBonds& bonds,
                                          const double* folded, const TetrahedronStar* star,
                                          double same, double width, double step,
                                          std::int64_t count, const double* levels,
                                          std::int64_t own, const double* thermal,
                                          std::int64_t temperatures, double degenerate,
                                          const Control& control = {});

}  // namespace mdapy::analysis
