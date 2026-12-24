// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "analysis/level_surfaces.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace mdapy::analysis {
namespace {

double inverse(double width) { return width > 0.0 ? 1.0 / width : 0.0; }

// The density of states of a tetrahedron with the ascending energies e at x
// between e[0] and e[3], integrating to 1, times the weights with which a
// linear function given at its corners averages over the section there: that of
// the three points of a triangle, or of the four of a quadrangle, on its edges.
std::array<double, 4> section(const std::array<double, 4>& e, double x) {
    // of the upper corner j at the point of the edge from i
    const auto share = [&](std::size_t j, std::size_t i) {
        return (x - e[i]) * inverse(e[j] - e[i]);
    };
    const double s30 = share(3, 0);
    if (x < e[1]) {
        const double s10 = share(1, 0);
        const double s20 = share(2, 0);
        const double area = s10 * s20 * inverse(e[3] - e[0]);  // a third of the density
        return {area * (3.0 - s10 - s20 - s30), area * s10, area * s20, area * s30};
    }
    if (x < e[2]) {
        const double s20 = share(2, 0);
        const double s21 = share(2, 1);
        const double s31 = share(3, 1);
        // two triangles with the edge between the points on 0-3 and 1-2
        const double first = (1.0 - s21) * s20 * inverse(e[3] - e[0]);
        const double second = s21 * (1.0 - s31) * inverse(e[3] - e[0]);
        const double both = first + second;
        return {both * (1.0 - s30) + first * (1.0 - s20),
                both * (1.0 - s21) + second * (1.0 - s31), both * s21 + first * s20,
                both * s30 + second * s31};
    }
    const double s31 = share(3, 1);
    const double s32 = share(3, 2);
    const double area = (1.0 - s31) * (1.0 - s32) * inverse(e[3] - e[0]);
    return {area * (1.0 - s30), area * (1.0 - s31), area * (1.0 - s32),
            area * (s30 + s31 + s32)};
}

}  // namespace

std::vector<double> level_surfaces(const double* values, const double* parts,
                                   std::int64_t channels, const std::int64_t* tetrahedra,
                                   std::int64_t tetrahedra_count, double start, double step,
                                   std::int64_t count, const Control& control) {
    using Sums = std::vector<double>;
    const std::size_t size = static_cast<std::size_t>(count * channels);
    Sums out = parallel_reduce(
        tetrahedra_count, std::max(default_grain(tetrahedra_count), (tetrahedra_count + 31) / 32),
        Sums(size, 0.0),
        [&](std::int64_t begin, std::int64_t end) {
            Sums local(size, 0.0);
            for (std::int64_t t = begin; t < end; ++t) {
                std::array<std::int64_t, 4> at{};
                std::copy_n(tetrahedra + 4 * t, 4, at.begin());
                std::sort(at.begin(), at.end(), [&](std::int64_t a, std::int64_t b) {
                    return values[a] < values[b] || (values[a] == values[b] && a < b);
                });
                std::array<double, 4> e{};
                bool empty = true;
                for (std::size_t j = 0; j < 4; ++j) {
                    e[j] = values[at[j]];
                    for (std::int64_t c = 0; c < channels; ++c) {
                        empty = empty && parts[at[j] * channels + c] == 0.0;
                    }
                }
                if (empty) {
                    continue;
                }
                // the points of the grid between the lowest and the highest
                const double from = std::max(0.0, std::floor((e[0] - start) / step));
                if (!(from < static_cast<double>(count))) {
                    continue;
                }
                for (std::int64_t i = static_cast<std::int64_t>(from); i < count; ++i) {
                    const double x = start + static_cast<double>(i) * step;
                    if (x <= e[0]) {
                        continue;
                    }
                    if (x >= e[3]) {
                        break;
                    }
                    const std::array<double, 4> weights = section(e, x);
                    double* sums = local.data() + i * channels;
                    for (std::size_t j = 0; j < 4; ++j) {
                        const double* given = parts + at[j] * channels;
                        for (std::int64_t c = 0; c < channels; ++c) {
                            sums[c] += weights[j] * given[c];
                        }
                    }
                }
            }
            return local;
        },
        [](Sums a, const Sums& b) {
            for (std::size_t k = 0; k < a.size(); ++k) {
                a[k] += b[k];
            }
            return a;
        },
        control);
    for (double& value : out) {
        value /= static_cast<double>(tetrahedra_count);
    }
    return out;
}

}  // namespace mdapy::analysis
