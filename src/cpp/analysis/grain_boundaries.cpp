// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "analysis/grain_boundaries.h"

#include <array>
#include <cmath>
#include <numeric>

#include "neighbor/cell_list.h"

namespace mdapy::analysis {

void projected_areas(const BoundaryFaces& faces, const BoundaryBox& box, double radius,
                     std::span<double> areas, const Control& control) {
    const auto n = static_cast<std::int64_t>(areas.size());
    if (n == 0) {
        return;
    }
    const neighbor::CellGrid grid(faces.midpoints.data(), n, box.matrix.data(), box.origin.data(),
                                  box.pbc.data(), radius);
    const auto vector_of = [&](std::int64_t face) {
        return faces.vectors.subspan(static_cast<std::size_t>(3 * face)).first<3>();
    };
    parallel_for(
        n, 0,
        [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t t = begin; t < end; ++t) {
                const std::int64_t i = grid.atom(t);
                const auto own = vector_of(i);
                std::array<double, 3> mean{own[0], own[1], own[2]};
                grid.visit(t, [&](index_t j, const std::int32_t*, double r2) {
                    if (faces.pairs[static_cast<std::size_t>(j)] !=
                        faces.pairs[static_cast<std::size_t>(i)]) {
                        return;
                    }
                    // a weight that falls to zero at the radius: faces of a crystal
                    // sit at a few distances, which a sharp edge would cut unevenly
                    const double weight = 1.0 - r2 / (radius * radius);
                    const auto other = vector_of(j);
                    for (std::size_t d = 0; d < 3; ++d) {
                        mean[d] += weight * other[d];
                    }
                });
                const double length = std::hypot(mean[0], mean[1], mean[2]);
                areas[static_cast<std::size_t>(i)] =
                    length > 0.0 ? std::inner_product(own.begin(), own.end(), mean.begin(), 0.0) / length
                                 : 0.0;
            }
        },
        control);
}

}  // namespace mdapy::analysis
