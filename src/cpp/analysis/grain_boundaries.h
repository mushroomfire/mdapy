// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The area of the boundaries between grains from the Voronoi faces between
// their atoms. The faces follow the atoms up and down, so their plain sum is
// too large; each face is projected instead on the mean normal of the faces
// of the same pair of grains around it.

#pragma once

#include <cstdint>
#include <span>

#include "core/parallel.h"

namespace mdapy::analysis {

// The faces between atoms of two grains.
struct BoundaryFaces {
    std::span<const double> midpoints;  // 3 each
    std::span<const double> vectors;    // 3 each: area times the normal, all of one pair alike
    std::span<const std::int64_t> pairs;  // which two grains
};

struct BoundaryBox {
    std::span<const double, 9> matrix;  // rows a, b, c
    std::span<const double, 3> origin;
    std::span<const bool, 3> pbc;
};

// Writes for each face the dot product of its vector with the unit vector
// along the mean of the vectors of the faces of the same pair whose midpoints
// are within radius, itself included, weighted by 1 - (distance / radius)^2: its
// area on the surface smoothed over that radius. Throws std::invalid_argument for a radius that is not
// positive or a singular box. The results do not depend on the number of
// threads.
void projected_areas(const BoundaryFaces& faces, const BoundaryBox& box, double radius,
                     std::span<double> areas, const Control& control = {});

}  // namespace mdapy::analysis
