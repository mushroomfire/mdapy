// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// What the kernels of three and of four phonons share: the phases of the
// cells, and sums over blocks of modes.

#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

#include "analysis/phonon_scattering.h"

namespace mdapy::analysis::phonon_blocks {

using Complex = std::complex<double>;
using std::size_t;

constexpr double kPi = 3.14159265358979323846;

// The modes of q are taken in blocks of this many: every sum runs over a
// block at once, real parts first, then imaginary parts.
constexpr size_t kWide = 8;
constexpr size_t kBlock = 2 * kWide;

inline size_t blocks_of(size_t modes) { return (modes + kWide - 1) / kWide; }

// Tasks per chunk of a parallel loop: enough chunks to share the work, few
// enough to cost nothing.
inline std::int64_t grain_of(size_t tasks) {
    return static_cast<std::int64_t>(std::max<size_t>(1, tasks / 256));
}

// out = sum over j of factors[j] times the block at values + j kBlock, all
// complex, factors as pairs.
inline void add_blocks(size_t n, const double* factors, const double* values, double* out) {
    double re[kWide] = {}, im[kWide] = {};
    for (size_t j = 0; j < n; ++j) {
        const double fr = factors[2 * j], fi = factors[2 * j + 1];
        const double* v = values + j * kBlock;
        for (size_t s = 0; s < kWide; ++s) {
            re[s] += fr * v[s] - fi * v[kWide + s];
            im[s] += fr * v[kWide + s] + fi * v[s];
        }
    }
    for (size_t s = 0; s < kWide; ++s) {
        out[s] = re[s];
        out[kWide + s] = im[s];
    }
}

// exp(2 pi i g R / counts) of points g of a mesh and cells R, looked up by
// integers: exact whatever cell a wave vector is in.
class Phases {
public:
    explicit Phases(const std::int64_t* counts) {
        period_ = std::lcm(std::lcm(counts[0], counts[1]), counts[2]);
        for (int d = 0; d < 3; ++d) {
            counts_[d] = counts[d];
            unit_[d] = period_ / counts[d];
        }
        roots_.resize(static_cast<size_t>(period_));
        for (std::int64_t k = 0; k < period_; ++k) {
            const double angle = 2.0 * kPi * static_cast<double>(k) / static_cast<double>(period_);
            roots_[static_cast<size_t>(k)] = {std::cos(angle), std::sin(angle)};
        }
    }

    // The step of the phase of a cell along each component of g.
    void steps(const std::int64_t* cell, std::int64_t* out) const {
        for (int d = 0; d < 3; ++d) {
            const std::int64_t r = cell[d] % counts_[d];
            out[d] = (r < 0 ? r + counts_[d] : r) * unit_[d];
        }
    }

    const Complex& at(const std::int64_t* g, const std::int64_t* steps) const {
        const std::int64_t k = g[0] * steps[0] + g[1] * steps[1] + g[2] * steps[2];
        return roots_[static_cast<size_t>(k % period_)];
    }

private:
    std::int64_t period_ = 1;
    std::int64_t counts_[3] = {1, 1, 1};
    std::int64_t unit_[3] = {1, 1, 1};
    std::vector<Complex> roots_;
};

inline void point_of(std::int64_t index, const std::int64_t* counts, std::int64_t* g) {
    g[2] = index % counts[2];
    g[1] = index / counts[2] % counts[1];
    g[0] = index / counts[2] / counts[1];
}

// The Fourier sum over the bonds: tensor (C, B, kBlock) by the components C and
// B of the atoms c and b, from the phase of each bond and one block of the
// folded constants, for each pair of atoms (c, b) 9 pairs of axes with the
// kBlock values of every bond.
inline void sum_bonds(const CubicBonds& bonds, const Complex* phase, const double* folded,
                      double* tensor) {
    const auto n = static_cast<size_t>(bonds.atoms);
    const size_t b = 3 * n;
    for (size_t c = 0; c < n; ++c) {
        for (size_t a = 0; a < n; ++a) {
            const auto from = static_cast<size_t>(bonds.pair_offsets[c * n + a]);
            const auto to = static_cast<size_t>(bonds.pair_offsets[c * n + a + 1]);
            const auto* factors = reinterpret_cast<const double*>(phase + from);
            for (size_t gamma = 0; gamma < 3; ++gamma) {
                for (size_t beta = 0; beta < 3; ++beta) {
                    add_blocks(to - from, factors,
                               folded + (from * 9 + (gamma * 3 + beta) * (to - from)) * kBlock,
                               tensor + ((3 * c + gamma) * b + 3 * a + beta) * kBlock);
                }
            }
        }
    }
}

}  // namespace mdapy::analysis::phonon_blocks
