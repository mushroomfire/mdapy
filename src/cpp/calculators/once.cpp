// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "calculators/once.h"

#include <algorithm>
#include <cmath>

#include "neighbor/cell_list.h"
#include "neighbor/frame.h"

namespace mdapy::calculators {

OncePairs once_pairs(std::int64_t n, std::int64_t centers, const std::int64_t* offsets,
                     const index_t* neighbors, const std::int8_t* shifts,
                     const std::int64_t* ids, const double* positions, const double* matrix) {
    OncePairs out;
    out.offsets.assign(static_cast<std::size_t>(n) + 1, 0);
    out.neighbors.reserve(static_cast<std::size_t>(offsets[centers] / 2 + 1));
    out.shifts.reserve(3 * static_cast<std::size_t>(offsets[centers] / 2 + 1));
    for (std::int64_t i = 0; i < centers; ++i) {
        for (std::int64_t p = offsets[i]; p < offsets[i + 1]; ++p) {
            const auto j = static_cast<std::int64_t>(neighbors[p]);
            const std::int8_t* shift = shifts + 3 * p;
            if (!once_first(i, j, shift, centers, ids)) {
                continue;
            }
            double v[3];
            neighbor::pair_vector(positions + 3 * i, positions + 3 * j, shift, matrix, v);
            if (!once_then(i, j, v, centers, ids)) {
                continue;
            }
            out.neighbors.push_back(neighbors[p]);
            out.shifts.insert(out.shifts.end(), shift, shift + 3);
        }
        out.offsets[static_cast<std::size_t>(i) + 1] =
            static_cast<std::int64_t>(out.neighbors.size());
    }
    for (std::int64_t i = centers; i < n; ++i) {
        out.offsets[static_cast<std::size_t>(i) + 1] = out.offsets[static_cast<std::size_t>(i)];
    }
    return out;
}

OncePairs build_once(const double* positions, std::int64_t n, const double* matrix,
                     const double* origin, const bool* pbc, double cutoff, std::int64_t centers,
                     const std::int64_t* ids, OncePairs* full) {
    const neighbor::CellGrid grid(positions, n, matrix, origin, pbc, cutoff);
    std::vector<std::int64_t> slot(static_cast<std::size_t>(n));
    for (std::int64_t t = 0; t < n; ++t) slot[static_cast<std::size_t>(grid.atom(t))] = t;
    // the pairs of one atom, every one, as the search finds them
    Buffer<index_t> atoms(256);
    Buffer<std::int8_t> images(3 * 256);
    Buffer<double> squares(256);
    const auto more = [&](std::size_t size) {
        atoms.resize(size);
        images.resize(3 * size);
        squares.resize(size);
    };
    // room in a list for count pairs more, of those of i centers so far
    const auto room = [&](OncePairs& list, std::size_t size, std::size_t count, std::int64_t i) {
        if (list.neighbors.size() >= size + count) return;
        const std::size_t atom = static_cast<std::size_t>(i) + 1;
        const std::size_t expected = (size + count) / atom * static_cast<std::size_t>(centers);
        const std::size_t to =
            std::max(2 * (size + count), i < 256 ? std::size_t{0} : expected + expected / 16);
        list.neighbors.resize(to);
        list.shifts.resize(3 * to);
        list.distances.resize(to);
    };
    const auto close = [&](OncePairs& list, std::size_t size) {
        list.neighbors.resize(size);
        list.shifts.resize(3 * size);
        list.distances.resize(size);
        for (std::int64_t i = centers; i < n; ++i) {
            list.offsets[static_cast<std::size_t>(i) + 1] = static_cast<std::int64_t>(size);
        }
    };
    OncePairs out;
    out.offsets.assign(static_cast<std::size_t>(n) + 1, 0);
    if (full != nullptr) full->offsets.assign(static_cast<std::size_t>(n) + 1, 0);
    std::size_t size = 0, every = 0;
    for (std::int64_t i = 0; i < centers; ++i) {
        std::size_t count = 0;
        const auto found = [&](index_t neighbor, const std::int32_t* shift, double r2) {
            neighbor::check_shift(shift);
            if (count == atoms.size()) more(2 * count);
            atoms[count] = neighbor;
            for (std::size_t e = 0; e < 3; ++e) {
                images[3 * count + e] = static_cast<std::int8_t>(shift[e]);
            }
            squares[count] = r2;
            ++count;
        };
        const std::int64_t t = slot[static_cast<std::size_t>(i)];
        if (full != nullptr) {
            grid.visit(t, found);
        } else {  // no pair with an atom before i is kept
            grid.visit_from(t, static_cast<index_t>(i), found);
        }
        if (full != nullptr) {
            room(*full, every, count, i);
            std::copy_n(atoms.data(), count, full->neighbors.data() + every);
            std::copy_n(images.data(), 3 * count, full->shifts.data() + 3 * every);
            double* distances = full->distances.data() + every;
            for (std::size_t k = 0; k < count; ++k) distances[k] = std::sqrt(squares[k]);
            every += count;
            full->offsets[static_cast<std::size_t>(i) + 1] = static_cast<std::int64_t>(every);
        }
        // those this process computes: every pair written, the next over it
        // where it is not kept, without a branch on the order of two centers
        room(out, size, count, i);
        const std::size_t first = size;
        for (std::size_t k = 0; k < count; ++k) {
            const auto j = static_cast<std::int64_t>(atoms[k]);
            const std::int8_t* shift = images.data() + 3 * k;
            bool kept = i < j;
            if (j >= centers || j == i) {
                kept = once_first(i, j, shift, centers, ids);
                if (kept && j >= centers && ids[i] == ids[j]) {
                    double v[3];
                    neighbor::pair_vector(positions + 3 * i, positions + 3 * j, shift, matrix, v);
                    kept = once_then(i, j, v, centers, ids);
                }
            }
            out.neighbors[size] = atoms[k];
            for (std::size_t e = 0; e < 3; ++e) out.shifts[3 * size + e] = shift[e];
            out.distances[size] = squares[k];
            size += kept ? 1 : 0;
        }
        for (std::size_t k = first; k < size; ++k) out.distances[k] = std::sqrt(out.distances[k]);
        out.offsets[static_cast<std::size_t>(i) + 1] = static_cast<std::int64_t>(size);
    }
    close(out, size);
    if (full != nullptr) close(*full, every);
    return out;
}

OncePairs rows_in_order(std::int64_t n, const std::int64_t* offsets, const index_t* neighbors,
                        const std::int8_t* shifts, const Control& control) {
    OncePairs out;
    const auto count = static_cast<std::size_t>(offsets[n]);
    out.offsets.assign(offsets, offsets + n + 1);
    out.neighbors.resize(count);
    out.shifts.resize(3 * count);
    parallel_for(
        n, 0,
        [&](std::int64_t begin, std::int64_t end) {
            std::vector<std::pair<index_t, std::int64_t>> before;
            for (std::int64_t i = begin; i < end; ++i) {
                before.clear();
                for (std::int64_t p = offsets[i]; p < offsets[i + 1]; ++p) {
                    if (neighbors[p] < i) before.emplace_back(neighbors[p], p);
                }
                std::sort(before.begin(), before.end());
                auto to = static_cast<std::size_t>(offsets[i]);
                const auto put = [&](std::int64_t p) {
                    out.neighbors[to] = neighbors[p];
                    std::copy_n(shifts + 3 * p, 3, out.shifts.data() + 3 * to);
                    ++to;
                };
                for (const auto& pair : before) put(pair.second);
                for (std::int64_t p = offsets[i]; p < offsets[i + 1]; ++p) {
                    if (!(neighbors[p] < i)) put(p);
                }
            }
        },
        control);
    return out;
}

OncePairs later_halves(std::int64_t n, const std::int64_t* offsets, const index_t* neighbors,
                       const std::int8_t* shifts) {
    OncePairs out;
    out.offsets.assign(static_cast<std::size_t>(n) + 1, 0);
    std::int64_t kept = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        for (std::int64_t p = offsets[i]; p < offsets[i + 1]; ++p) kept += neighbors[p] > i ? 1 : 0;
        out.offsets[static_cast<std::size_t>(i) + 1] = kept;
    }
    // each pair written, the next over it where it is not kept: one place
    // more for the last
    const auto count = static_cast<std::size_t>(kept);
    out.neighbors.resize(count + 1);
    out.shifts.resize(3 * (count + 1));
    std::size_t size = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        for (std::int64_t p = offsets[i]; p < offsets[i + 1]; ++p) {
            out.neighbors[size] = neighbors[p];
            std::copy_n(shifts + 3 * p, 3, out.shifts.data() + 3 * size);
            size += neighbors[p] > i ? 1 : 0;
        }
    }
    out.neighbors.resize(count);
    out.shifts.resize(3 * count);
    return out;
}

}  // namespace mdapy::calculators
