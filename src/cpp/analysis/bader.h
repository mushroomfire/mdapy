// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The basins of the maxima of a field on a periodic grid, by the weight
// method of Yu and Trinkle (J. Chem. Phys. 134, 064111, 2011): each point
// shares itself among its neighbors of higher value in proportion to the
// flux a_k (rho_k - rho) / l_k through the faces of its Voronoi cell, so that
// the points near a surface between basins go to both in part. One sweep from
// the lowest point to the highest carries the values of each point up to the
// maxima, which then hold the integrals of their basins.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "core/parallel.h"

namespace mdapy::analysis {

struct Basins {
    std::vector<std::int64_t> maxima;  // grid index of each maximum, highest first
    // (maxima, count + 1): the sums over each basin of the count integrands,
    // weighed by the share of each point, and last the number of points
    std::vector<double> sums;
    // (count + 1) the sums over the points below the vacuum, and their number
    std::vector<double> vacuum;
};

// reference (n0 n1 n2) gives the basins; integrands (count, n0 n1 n2) are
// summed over them; the K neighbors of a point are at the grid offsets
// (K, 3) with the weights a_k / l_k of their faces. Points of reference below
// vacuum belong to none. Ties go to the point of lower index.
Basins basins(const double* reference, const double* integrands, int count,
              const std::array<std::int64_t, 3>& n, const std::int32_t* offsets,
              const double* weights, int neighbors, double vacuum, const Control& control = {});

}  // namespace mdapy::analysis
