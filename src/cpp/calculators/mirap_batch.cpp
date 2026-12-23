// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "calculators/mirap_batch.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "neighbor/cell_list.h"

namespace mdapy::calculators::training {

template <class Real>
FramePairs<Real> frame_pairs(const neighbor::Frames& frames, double cutoff, const Control& control) {
    const std::int64_t n = frames.starts[frames.count];
    FramePairs<Real> out;
    out.offsets.resize(static_cast<std::size_t>(n) + 1);
    out.offsets[0] = 0;
    // the pairs are counted, then searched again and written to their places
    const auto grid = [&](std::int64_t k) {
        return neighbor::CellGrid(frames.positions + 3 * frames.starts[k], frames.atoms(k), frames.matrices + 9 * k,
                                  frames.origins + 3 * k, frames.pbc + 3 * k, cutoff);
    };
    neighbor::for_each_frame(
        frames,
        [&](std::int64_t k) {
            if (frames.atoms(k) == 0) return;
            const neighbor::CellGrid cells = grid(k);
            for (std::int64_t t = 0; t < frames.atoms(k); ++t) {
                out.offsets[frames.starts[k] + static_cast<std::int64_t>(cells.atom(t)) + 1] = cells.count(t);
            }
        },
        stage(control, 0, 2));
    prefix_sum(out.offsets.data(), n + 1);
    const auto pairs = static_cast<std::size_t>(out.offsets[n]);
    out.neighbors.resize(pairs);
    out.vectors.resize(3 * pairs);
    neighbor::for_each_frame(
        frames,
        [&](std::int64_t k) {
            if (frames.atoms(k) == 0) return;
            const neighbor::CellGrid cells = grid(k);
            const double* x = frames.positions + 3 * frames.starts[k];
            for (std::int64_t t = 0; t < frames.atoms(k); ++t) {
                const auto i = static_cast<std::int64_t>(cells.atom(t));
                auto at = static_cast<std::size_t>(out.offsets[frames.starts[k] + i]);
                cells.visit(t, [&](index_t j, const std::int32_t* shift, double) {
                    double r[3];
                    neighbor::pair_vector(x + 3 * i, x + 3 * static_cast<std::int64_t>(j), shift,
                                          frames.matrices + 9 * k, r);
                    out.neighbors[at] = static_cast<std::int32_t>(j);
                    for (int e = 0; e < 3; ++e) out.vectors[3 * at + e] = static_cast<Real>(r[e]);
                    ++at;
                });
            }
        },
        stage(control, 1, 2));
    return out;
}

template <class Real>
FrameBatch<Real> frame_batch(const FrameSet<Real>& set, const std::vector<std::int64_t>& chosen, int types,
                             double cutoff_angular, const Control& control) {
    FrameBatch<Real> out;
    out.frames.push_back(0);
    std::vector<std::int32_t> slot, start;  // of each atom: the slot of its element, the first atom of its frame
    std::vector<std::int64_t> pairs{0};
    std::vector<int> place(static_cast<std::size_t>(types));
    for (const std::int64_t f : chosen) {
        if (f < 0 || f >= set.count) throw std::invalid_argument("a frame the set does not have");
        const std::int64_t first = set.frames[f], last = set.frames[f + 1];
        if (last <= first) throw std::invalid_argument("a frame without atoms");
        std::fill(place.begin(), place.end(), 0);
        for (std::int64_t i = first; i < last; ++i) {
            if (set.species[i] < 0 || set.species[i] >= types) {
                throw std::invalid_argument("an element the model does not have");
            }
            place[set.species[i]] = 1;
        }
        int slots = 0;
        for (int& p : place) p = p != 0 ? slots++ : -1;
        out.slots = std::max(out.slots, slots);
        const std::int64_t begin = out.frames.back();
        if (begin + last - first > std::numeric_limits<std::int32_t>::max()) {
            throw std::invalid_argument("a batch beyond 2^31 - 1 atoms");
        }
        for (std::int64_t i = first; i < last; ++i) {
            out.atoms.push_back(i);
            out.species.push_back(set.species[i]);
            slot.push_back(place[set.species[i]]);
            start.push_back(static_cast<std::int32_t>(begin));
            pairs.push_back(pairs.back() + set.offsets[i + 1] - set.offsets[i]);
        }
        out.frames.push_back(begin + last - first);
    }
    const auto n = static_cast<std::int64_t>(out.atoms.size());
    const int slots = out.slots;
    out.first.resize(static_cast<std::size_t>(n * slots + 1));
    out.near.resize(static_cast<std::size_t>(n * slots));
    out.neighbors.resize(static_cast<std::size_t>(pairs.back()));
    out.vectors.resize(3 * static_cast<std::size_t>(pairs.back()));
    out.first[n * slots] = pairs.back();
    const Real cutoff = static_cast<Real>(cutoff_angular);
    using Most = std::pair<std::int64_t, std::int64_t>;
    const Most most = parallel_reduce(
        n, 0, Most{0, 0},
        [&](std::int64_t begin, std::int64_t end) {
            Most found{0, 0};
            std::vector<int> bin;
            std::vector<std::int64_t> at(2 * static_cast<std::size_t>(slots) + 1);
            for (std::int64_t i = begin; i < end; ++i) {
                const std::int64_t from = set.offsets[out.atoms[i]], count = pairs[i + 1] - pairs[i];
                const std::int64_t frame = std::upper_bound(out.frames.begin(), out.frames.end(), i) - out.frames.begin();
                const std::int64_t size = out.frames[frame] - start[i];
                bin.resize(static_cast<std::size_t>(count));
                std::fill(at.begin(), at.end(), 0);
                for (std::int64_t p = 0; p < count; ++p) {
                    const std::int32_t j = set.neighbors[from + p];
                    if (j < 0 || j >= size) throw std::invalid_argument("a neighbor of another frame");
                    // as the kernels compute the distance, in Real
                    const Real* d = set.vectors + 3 * (from + p);
                    const bool close = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) < cutoff;
                    bin[p] = 2 * slot[start[i] + j] + (close ? 0 : 1);
                    ++at[bin[p] + 1];
                }
                at[0] = pairs[i];
                for (int k = 0; k < 2 * slots; ++k) at[k + 1] += at[k];
                for (int k = 0; k < slots; ++k) {
                    out.first[i * slots + k] = at[2 * k];
                    out.near[i * slots + k] = at[2 * k + 1];
                    found.second = std::max(found.second, at[2 * k + 1] - at[2 * k]);
                }
                found.first = std::max(found.first, count);
                for (std::int64_t p = 0; p < count; ++p) {
                    const std::int64_t to = at[bin[p]]++;
                    out.neighbors[to] = start[i] + set.neighbors[from + p];
                    std::copy_n(set.vectors + 3 * (from + p), 3, out.vectors.data() + 3 * to);
                }
            }
            return found;
        },
        [](const Most& a, const Most& b) { return Most{std::max(a.first, b.first), std::max(a.second, b.second)}; },
        control);
    out.most = most.first;
    out.most_near = most.second;
    return out;
}

template FramePairs<float> frame_pairs(const neighbor::Frames&, double, const Control&);
template FramePairs<double> frame_pairs(const neighbor::Frames&, double, const Control&);
template FrameBatch<float> frame_batch(const FrameSet<float>&, const std::vector<std::int64_t>&, int, double,
                                       const Control&);
template FrameBatch<double> frame_batch(const FrameSet<double>&, const std::vector<std::int64_t>&, int, double,
                                        const Control&);

}  // namespace mdapy::calculators::training
