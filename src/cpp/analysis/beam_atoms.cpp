// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The order of the atoms for the calculations of a few beams on the processor and
// on the GPU.

#include <algorithm>
#include <limits>
#include <stdexcept>

#include "analysis/diffraction_contrast.h"
#include "analysis/line_blocks.h"

namespace mdapy::analysis {

AtomOrder atom_order(const BeamSample& s, int stripes, int across, const Control& control) {
    if (s.atoms > static_cast<std::int64_t>(std::numeric_limits<std::uint32_t>::max())) {
        throw std::invalid_argument("diffraction contrast: more than 4e9 atoms");
    }
    const std::int64_t tiles = static_cast<std::int64_t>(stripes) * across, bins = s.slabs * tiles;
    const auto bin = [&](std::int64_t i) {
        const PlacedAtom a = placed(s, s.positions + 3 * i);
        if (tiles == 1) return a.slab * tiles;
        const std::int64_t y = wrapped(first_point(a.y, s.width), s.ny), x = wrapped(first_point(a.x, s.width), s.nx);
        return a.slab * tiles + y * stripes / s.ny * across + x * across / s.nx;
    };
    // the atoms of a chunk that come into each bin; the order does not depend on
    // the number of chunks
    const std::int64_t chunks = std::clamp<std::int64_t>(s.atoms / std::max<std::int64_t>(bins, 4096), 1, 64);
    const std::int64_t grain = std::max<std::int64_t>(1, (s.atoms + chunks - 1) / chunks);
    std::vector<std::int64_t> counts(size(chunks * bins), 0);
    const auto counted = [&](std::int64_t begin, std::int64_t end) {
        std::int64_t* mine = counts.data() + begin / grain * bins;
        for (std::int64_t i = begin; i < end; ++i) ++mine[bin(i)];
    };
    parallel_for(s.atoms, grain, counted, control);
    AtomOrder order{stripes, across, std::vector<std::int64_t>(size(bins + 1), 0), {}};
    std::int64_t sum = 0;
    for (std::int64_t b = 0; b < bins; ++b) {
        for (std::int64_t c = 0; c < chunks; ++c) {
            const std::int64_t here = counts[size(c * bins + b)];
            counts[size(c * bins + b)] = sum;
            sum += here;
        }
        order.offsets[size(b + 1)] = sum;
    }
    order.atoms.resize(size(s.atoms));
    const auto put = [&](std::int64_t begin, std::int64_t end) {
        std::int64_t* mine = counts.data() + begin / grain * bins;
        for (std::int64_t i = begin; i < end; ++i) {
            order.atoms[size(mine[bin(i)]++)] = static_cast<std::uint32_t>(i);
        }
    };
    parallel_for(s.atoms, grain, put, control);
    return order;
}

}  // namespace mdapy::analysis
