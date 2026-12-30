// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Four-phonon scattering: the rates at which the modes of one wave vector q
// scatter with the modes of three others, q = q1 + q2 + q3, all points of a
// mesh as in analysis/phonon_scattering.h. A phonon that is absorbed is taken
// as an emitted one of the opposite wave vector, which has the same frequency
// and the conjugate vector, so that every process has one form.

#pragma once

#include <complex>
#include <cstdint>
#include <vector>

#include "analysis/phonon_scattering.h"
#include "core/parallel.h"

namespace mdapy::analysis {

// The wave vectors q1, q2, q3 whose sum is q, one of each set of those that
// scatter alike: in any order, and turned by the operations that keep q.
struct PhononQuadruplets {
    std::vector<std::int32_t> points;  // (count x 3), those of one q1 together
    std::vector<std::int32_t> times;   // (count) how many ordered ones each stands for
};

// images (operations x points) the index of the image of each point by each
// operation that keeps the point q, the identity among them; those of the
// points firsts, each the least of its images, as q1.
PhononQuadruplets phonon_quadruplets(const std::int64_t* counts, std::int64_t q,
                                     const std::int64_t* images, std::int64_t operations,
                                     const std::int64_t* firsts, std::int64_t count,
                                     const Control& control = {});

// The fourth order force constants of atoms a, b, c and d, those of q, q1, q2
// and q3. Their bonds are those of CubicBonds, from the cell of d to that of c,
// the atom d first; of each bond the triples of b, c and d; and of each triple
// the sets, by the atom a.
struct QuarticTerms {
    const std::int64_t* bond_offsets;  // (bonds + 1) the triples of each bond
    const std::int64_t* seconds;       // (triples) the atom b
    const std::int64_t* steps;         // (triples x 3) cell of b less that of d
    const std::int64_t* set_offsets;   // (triples + 1) the sets of each triple
    const std::int64_t* atoms;         // (sets) a
    const std::int64_t* cells;         // (sets x 3) cell of d less that of a
    const double* values;              // (sets x 81) by the axes of a, b, c and d
};

// The constants contracted with the modes of q, of vectors (b x b, mode first)
// over the square roots of the masses, conjugate, and with the phases of q:
// (b x triples x 27) by the axes of d, c and b, the last fastest, complex
// numbers as pairs.
std::vector<double> fold_quartic(const CubicBonds& bonds, const QuarticTerms& terms,
                                 std::int64_t q, const std::complex<double>* vectors,
                                 const Control& control = {});

// The modes of the mesh and the widths of the Gaussians that stand for the
// conservation of energy.
struct QuarticMesh {
    const double* frequencies;            // (N x b)
    const std::complex<double>* vectors;  // (N x b x b), as of three_phonon_rates
    const double* occupations;            // (temperatures x N x b)
    std::int64_t temperatures;
    // (N x b x 4) how the frequency of a mode changes from one point of the
    // mesh to the next, a vector and the square of its length; null where all
    // widths are sigma
    const double* changes;
    double sigma;  // the width, or with changes what is added to it in quadrature
    double live;   // modes at or below this frequency do not scatter
    double same;   // frequencies closer than this are one
};

// Gaussians end at this many widths.
constexpr double kReach = 5.0;

// The rates (temperatures x b) of the modes of q: the sum over the quadruplets
// (count x 3), times each, over their modes and over the seven ways to absorb
// or emit them, of |V|^2 / (w w1 w2 w3) times the Gaussian and the occupations.
// Without forward scattering, after which the modes are those of before.
std::vector<double> four_phonon_rates(const QuarticMesh& mesh, const CubicBonds& bonds,
                                      const QuarticTerms& terms, std::int64_t q,
                                      const std::complex<double>* folded,
                                      const std::int32_t* quadruplets, const std::int32_t* times,
                                      std::int64_t count, const Control& control = {});

}  // namespace mdapy::analysis
