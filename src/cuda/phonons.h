// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The scattering of phonons on the device, as analysis/phonon_scattering.h and
// properties/_boltzmann.py compute it on the processor: the rates by three
// phonons and by the masses of the atoms, and the collision matrix of the
// linearized Boltzmann equation. No CUDA syntax.

#pragma once

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "analysis/four_phonon.h"
#include "analysis/phonon_scattering.h"

namespace mdapy::cuda {

// The fourth order force constants, and the widths of QuarticMesh.
struct PhononQuartic {
    analysis::CubicBonds bonds;
    analysis::QuarticTerms terms;
    const double* changes;
    double sigma;
};

// What a calculation takes, on the host, read by the constructor alone.
struct PhononMesh {
    std::int64_t points;                  // N
    std::int64_t modes;                   // b
    const double* frequencies;            // (N x b), ascending in each
    const std::complex<double>* vectors;  // (N x b x b), mode first, over the
                                          // square roots of the masses
    double live;                          // as of PhononTriplets
    double degenerate;                    // as of three_phonon_rates
    analysis::CubicBonds bonds;
    analysis::CubicTerms terms;
    const analysis::TetrahedronStar* star;  // null for Gaussians
    double same;                            // of the tetrahedra
    double sigma;                           // of the Gaussians
    std::int64_t temperatures;              // T
    const double* occupations;              // (T x N x b)
    std::int64_t slots;                     // Q, the irreducible points
    const std::int64_t* irreducible;        // (Q) ascending
    const double* variances;                // (n) of the masses, null for none
    const PhononQuartic* quartic;           // null for three phonons alone
};

// What the collision matrix takes beside: the slot of the irreducible point of
// each point (N), the rotation from that to it (N x 3 x 3), and the square
// roots of the numbers of points that the irreducible ones stand for (Q).
struct CollisionLayout {
    const std::int64_t* slots;
    const double* turns;
    const double* roots;
};

class PhononScattering {
public:
    // scale: of the elements of the collision matrix by three phonons;
    // layout null without the matrix; most, the bytes for the matrix and for
    // the triplets at once, 0 for what suits the device; single: the
    // contractions of the force constants in single precision.
    PhononScattering(const PhononMesh& mesh, const CollisionLayout* layout, double scale,
                     std::int64_t most, bool single);
    ~PhononScattering();

    std::int64_t points() const;
    // T, Q and b.
    std::array<std::int64_t, 3> shape() const;
    // The most triplets that scatter takes at once.
    std::int64_t at_once() const;
    // Adds the scattering of the irreducible point of a slot with the pairs of
    // points q' and q'', times each. Returns before the device has finished.
    void scatter(std::int64_t slot, std::int64_t count, const std::int64_t* second,
                 const std::int64_t* third, const double* times);
    // Adds that with the quadruplets (count x 3), those of one q1 together, times
    // each, as four_phonon_rates.
    void scatter_four(std::int64_t slot, std::int64_t count, const std::int32_t* quadruplets,
                      const std::int32_t* times);
    // Adds the elastic scattering to points by the variances of the masses,
    // by tetrahedra the mean of the levels beside below and above.
    void scatter_masses(std::int64_t slot, std::int64_t count, const std::int64_t* points,
                        const double* times, double beside);
    // The sums so far: by three phonons (T x Q x b), as three_phonon_rates, by
    // four (T x Q x b), as four_phonon_rates, and by masses (Q x b).
    void rates(double* phonons, double* four, double* masses) const;

    // The matrix (T x S x S), S = 3 b Q, is kept on the device where it fits.
    // Where it does not, the rows of a slot (T x 3 b x S) are to be taken
    // after its scattering, before that of the next.
    bool keeps_matrix() const;
    void rows(double* out);
    // Once after all: the mean of the matrix and of its transpose; then its
    // products with vectors (S), without the diagonal of the rates.
    void symmetrize();
    void multiply(std::int64_t temperature, const double* x, double* y);

private:
    struct Impl;
    template <class Real>
    struct Kernels;
    std::unique_ptr<Impl> impl_;
};

}  // namespace mdapy::cuda
