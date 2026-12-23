// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "analysis/nye_tensor.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>

#include "analysis/dxa_math.h"

namespace mdapy::analysis {

namespace {

using dxa::Mat;
using dxa::Vec;

// the inverse of a sum of outer products q q^T, none when the vectors
// hardly leave a plane
std::optional<Mat> spread(const Mat& sum) {
    const double mean = (sum[0] + sum[4] + sum[8]) / 3;
    if (!(mean > 0) || dxa::determinant(sum) < 1e-6 * mean * mean * mean) {
        return std::nullopt;
    }
    Mat unit = sum;
    for (double& x : unit) {
        x /= mean;
    }
    auto inverse = dxa::inverse(unit);
    if (inverse) {
        for (double& x : *inverse) {
            x /= mean;
        }
    }
    return inverse;
}

void add_outer(Mat& sum, const Vec& a, const Vec& b) {
    for (std::size_t i = 0; i < 3; ++i) {
        for (std::size_t j = 0; j < 3; ++j) {
            sum[3 * i + j] += a[i] * b[j];
        }
    }
}

// the vectors from atom a to its neighbors
void vectors_of(const NyeInput& in, std::int64_t a, std::vector<Vec>& out) {
    out.clear();
    const double* at = &in.positions[3 * a];
    for (std::int64_t p = in.offsets[a]; p < in.offsets[a + 1]; ++p) {
        const double* to = &in.positions[3 * static_cast<std::int64_t>(in.neighbors[p])];
        Vec d = {to[0] - at[0], to[1] - at[1], to[2] - at[2]};
        for (int e = 0; e < 3; ++e) {
            const double s = in.shifts[3 * p + e];
            for (int k = 0; k < 3; ++k) {
                d[static_cast<std::size_t>(k)] += s * in.matrix[3 * e + k];
            }
        }
        out.push_back(d);
    }
}

}  // namespace

NyeOutput nye_tensor(const NyeInput& in, const Control& control) {
    constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
    const auto n = static_cast<std::size_t>(in.n);
    NyeOutput out;
    out.correspondence.assign(9 * n, kNaN);
    out.gradient.assign(27 * n, kNaN);
    out.matched.assign(n, 0);
    parallel_for(
        in.n, 0,
        [&](std::int64_t begin, std::int64_t end) {
            std::vector<Vec> around;
            std::vector<std::ptrdiff_t> taken;  // the neighbor of each ideal vector
            std::vector<double> apart;          // and its squared distance from it
            for (std::int64_t a = begin; a < end; ++a) {
                vectors_of(in, a, around);
                // of the sites, that of most matches, then of the least misfit
                int most = 0;
                double least = 0.0;
                Mat across{}, own{};
                for (std::int64_t s = 0; s < in.sites; ++s) {
                    const std::int64_t first = in.ideal_offsets[s];
                    const auto m = static_cast<std::size_t>(in.ideal_offsets[s + 1] - first);
                    taken.assign(m, -1);
                    apart.assign(m, 0.0);
                    for (std::size_t q = 0; q < around.size(); ++q) {
                        const Vec& d = around[q];
                        const double length = std::sqrt(dxa::dot(d, d));
                        // the vectors within the angle: one, or several of
                        // one direction, of which the closest
                        double best = std::numeric_limits<double>::infinity();
                        std::ptrdiff_t match = -1;
                        for (std::size_t k = 0; k < m; ++k) {
                            const double* v = &in.ideal[3 * (first + static_cast<std::int64_t>(k))];
                            const double c = (d[0] * v[0] + d[1] * v[1] + d[2] * v[2]) /
                                             (length * std::hypot(v[0], v[1], v[2]));
                            const Vec off = dxa::minus(d, {v[0], v[1], v[2]});
                            const double distance = dxa::dot(off, off);
                            if (c > in.cosine && distance < best) {
                                best = distance;
                                match = static_cast<std::ptrdiff_t>(k);
                            }
                        }
                        if (match < 0) {
                            continue;
                        }
                        const auto k = static_cast<std::size_t>(match);
                        // two neighbors along one ideal vector: the closer
                        if (taken[k] < 0 || best < apart[k]) {
                            taken[k] = static_cast<std::ptrdiff_t>(q);
                            apart[k] = best;
                        }
                    }
                    int count = 0;
                    double misfit = 0.0;
                    for (std::size_t k = 0; k < m; ++k) {
                        count += taken[k] >= 0 ? 1 : 0;
                        misfit += apart[k];
                    }
                    if (count < most || count == 0 || (count == most && !(misfit < least))) {
                        continue;
                    }
                    most = count;
                    least = misfit;
                    across = Mat{};
                    own = Mat{};
                    for (std::size_t k = 0; k < m; ++k) {
                        if (taken[k] >= 0) {
                            const double* v = &in.ideal[3 * (first + static_cast<std::int64_t>(k))];
                            const Vec& d = around[static_cast<std::size_t>(taken[k])];
                            add_outer(across, {v[0], v[1], v[2]}, d);
                            add_outer(own, d, d);
                        }
                    }
                }
                out.matched[static_cast<std::size_t>(a)] = most;
                if (const auto inverse = spread(own)) {
                    const Mat h = dxa::multiply(across, *inverse);
                    std::copy(h.begin(), h.end(),
                              &out.correspondence[9 * static_cast<std::size_t>(a)]);
                }
            }
        },
        stage(control, 0, 2));
    parallel_for(
        in.n, 0,
        [&](std::int64_t begin, std::int64_t end) {
            std::vector<Vec> around;
            for (std::int64_t a = begin; a < end; ++a) {
                const double* h = &out.correspondence[9 * static_cast<std::size_t>(a)];
                if (std::isnan(h[0])) {
                    continue;
                }
                vectors_of(in, a, around);
                Mat own{};
                double across[9][3] = {};
                for (std::size_t q = 0; q < around.size(); ++q) {
                    const auto b = static_cast<std::size_t>(
                        in.neighbors[in.offsets[a] + static_cast<std::int64_t>(q)]);
                    const double* g = &out.correspondence[9 * b];
                    if (std::isnan(g[0])) {
                        continue;
                    }
                    add_outer(own, around[q], around[q]);
                    for (int i = 0; i < 9; ++i) {
                        for (int k = 0; k < 3; ++k) {
                            across[i][k] += (g[i] - h[i]) * around[q][static_cast<std::size_t>(k)];
                        }
                    }
                }
                if (const auto inverse = spread(own)) {
                    double* gradient = &out.gradient[27 * static_cast<std::size_t>(a)];
                    for (int i = 0; i < 9; ++i) {
                        const Vec row = dxa::turn(*inverse,  // symmetric
                                                  {across[i][0], across[i][1], across[i][2]});
                        std::copy(row.begin(), row.end(), &gradient[3 * i]);
                    }
                }
            }
        },
        stage(control, 1, 2));
    return out;
}

}  // namespace mdapy::analysis
