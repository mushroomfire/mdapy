// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The displacements of closed dislocation loops in isotropic elasticity, and
// the points inside a closed surface.

#pragma once

#include <cstdint>
#include <span>

#include "core/parallel.h"

namespace mdapy::build {

// Flat polygons in an infinite isotropic crystal. The crystal on the side of a
// polygon from which its corners run counterclockwise moves by burgers against
// the other side.
struct DislocationLoops {
    std::span<const double> corners;        // (corners, 3) of all polygons, one after the other
    std::span<const std::int64_t> offsets;  // (polygons + 1) the corners of each polygon
    std::span<const double> burgers;        // (polygons, 3)
    std::span<const double> shifts;         // (images, 3) copies of all polygons
    double poisson = 1.0 / 3.0;
    double far = 4.0;  // a polygon this many of its radii away is an infinitesimal loop
};

// Adds the displacements at the points (n, 3) to out (n, 3).
void add_loop_displacements(const DislocationLoops& loops, std::span<const double> points,
                            std::span<double> out, const Control& control = {});

// Sets inside (n) to 1 where a point (n, 3) is enclosed by the closed surface
// of the triangles (m, 3 corners, 3), of either orientation.
void points_inside(std::span<const double> triangles, std::span<const double> points,
                   std::span<std::uint8_t> inside, const Control& control = {});

}  // namespace mdapy::build
