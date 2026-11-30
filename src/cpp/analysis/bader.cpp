// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "analysis/bader.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace mdapy::analysis {

namespace {

// how often the sweep looks for a cancellation and reports progress
constexpr std::int64_t kStride = 1 << 18;

std::int64_t wrap(std::int64_t i, std::int64_t n) {
    i %= n;
    return i < 0 ? i + n : i;
}

}  // namespace

Basins basins(const double* reference, const double* integrands, int count,
              const std::array<std::int64_t, 3>& n, const std::int32_t* offsets,
              const double* weights, int neighbors, double vacuum, const Control& control) {
    if (n[0] < 1 || n[1] < 1 || n[2] < 1) throw std::invalid_argument("a grid of at least one point");
    if (count < 0 || neighbors < 1) throw std::invalid_argument("integrands and neighbors");
    const std::int64_t total = n[0] * n[1] * n[2];
    const std::size_t width = static_cast<std::size_t>(count) + 1;
    // the points from the highest to the lowest, ties by index
    std::vector<std::int64_t> order(static_cast<std::size_t>(total));
    std::iota(order.begin(), order.end(), std::int64_t{0});
    std::sort(order.begin(), order.end(), [&](std::int64_t a, std::int64_t b) {
        return reference[a] > reference[b] || (reference[a] == reference[b] && a < b);
    });
    std::vector<std::int64_t> rank(static_cast<std::size_t>(total));
    for (std::int64_t r = 0; r < total; ++r) rank[static_cast<std::size_t>(order[static_cast<std::size_t>(r)])] = r;
    // each point's values, and what the points below gave it
    std::vector<double> carried(static_cast<std::size_t>(total) * width, 0.0);
    Basins out;
    out.vacuum.assign(width, 0.0);
    std::vector<std::int64_t> higher;
    std::vector<double> flux;
    higher.reserve(static_cast<std::size_t>(neighbors));
    flux.reserve(static_cast<std::size_t>(neighbors));
    const std::int64_t plane = n[1] * n[2];
    for (std::int64_t r = total - 1; r >= 0; --r) {
        if (((total - 1 - r) % kStride) == 0) {
            if (control.cancel != nullptr && control.cancel->cancelled()) throw Cancelled();
            if (control.monitor && !control.monitor(total - 1 - r, total)) throw Cancelled();
        }
        const std::int64_t p = order[static_cast<std::size_t>(r)];
        double* mine = carried.data() + static_cast<std::size_t>(p) * width;
        for (int c = 0; c < count; ++c) mine[c] += integrands[static_cast<std::size_t>(c) * total + p];
        mine[count] += 1.0;
        if (reference[p] < vacuum) {
            for (std::size_t c = 0; c < width; ++c) out.vacuum[c] += mine[c];
            continue;
        }
        const std::int64_t i = p / plane, j = (p / n[2]) % n[1], k = p % n[2];
        higher.clear();
        flux.clear();
        double sum = 0.0;
        std::int64_t best = -1;  // the highest of the higher neighbors, for ties
        for (int m = 0; m < neighbors; ++m) {
            const std::int32_t* d = offsets + 3 * m;
            const std::int64_t q = (wrap(i + d[0], n[0]) * n[1] + wrap(j + d[1], n[1])) * n[2] + wrap(k + d[2], n[2]);
            if (q == p || rank[static_cast<std::size_t>(q)] > r) continue;
            const double f = weights[m] * (reference[q] - reference[p]);
            higher.push_back(q);
            flux.push_back(f);
            sum += f;
            if (best < 0 || rank[static_cast<std::size_t>(q)] < rank[static_cast<std::size_t>(best)]) best = q;
        }
        if (higher.empty()) {  // a maximum keeps what it holds
            out.maxima.push_back(p);
            continue;
        }
        if (!(sum > 0.0)) {  // a plateau: all to its highest point
            double* up = carried.data() + static_cast<std::size_t>(best) * width;
            for (std::size_t c = 0; c < width; ++c) up[c] += mine[c];
            continue;
        }
        for (std::size_t h = 0; h < higher.size(); ++h) {
            const double share = flux[h] / sum;
            double* up = carried.data() + static_cast<std::size_t>(higher[h]) * width;
            for (std::size_t c = 0; c < width; ++c) up[c] += share * mine[c];
        }
    }
    // the maxima from the highest
    std::reverse(out.maxima.begin(), out.maxima.end());
    out.sums.reserve(out.maxima.size() * width);
    for (const std::int64_t m : out.maxima) {
        const double* held = carried.data() + static_cast<std::size_t>(m) * width;
        out.sums.insert(out.sums.end(), held, held + width);
    }
    return out;
}

}  // namespace mdapy::analysis
