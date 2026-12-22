// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The lattice correspondence of each atom with a perfect crystal and its
// gradient, whose curl is the Nye tensor (Hartley and Mishin 2005).

#pragma once

#include <cstdint>
#include <vector>

#include "core/index.h"
#include "core/parallel.h"

namespace mdapy::analysis {

// The atoms and the pairs of each within a cutoff, both ways.
struct NyeInput {
    std::int64_t n = 0;
    const double* positions = nullptr;  // n x 3
    const double* matrix = nullptr;     // rows a, b, c of the box
    const std::int64_t* offsets = nullptr;
    const index_t* neighbors = nullptr;
    const std::int8_t* shifts = nullptr;
    // the neighbor vectors of the sites of the perfect crystal, those of
    // site s being ideal[3 * ideal_offsets[s]] to 3 * ideal_offsets[s + 1]
    std::int64_t sites = 0;
    const std::int64_t* ideal_offsets = nullptr;
    const double* ideal = nullptr;
    // neighbors match ideal vectors at angles of a cosine above this
    double cosine = 0.0;
};

struct NyeOutput {
    // of each atom, H (3 x 3) that takes its neighbor vectors to the ideal
    // ones by least squares; NaN where the matches do not span space
    std::vector<double> correspondence;
    // dH_ij / dx_k (3 x 3 x 3) by least squares over the neighbors that
    // have H; NaN where they do not span space
    std::vector<double> gradient;
    std::vector<std::int32_t> matched;  // the neighbors matched
};

NyeOutput nye_tensor(const NyeInput& input, const Control& control = {});

}  // namespace mdapy::analysis
