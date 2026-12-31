// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// What the host does for the state of a positron, on the processor and on the
// GPU: the mixture of a step, and the atoms in bins.

#include <array>

#include "analysis/positron.h"

namespace mdapy::analysis {

namespace {

inline std::size_t size(std::int64_t n) { return static_cast<std::size_t>(n); }

}  // namespace

// ----- the steps -----

PositronMixture best_mixture(const PositronProducts& p, bool with_last) {
    const double s[3][3] = {{1.0, p.xw, p.xp}, {p.xw, p.ww, p.wp}, {p.xp, p.wp, p.pp}};
    const double h[3][3] = {{p.hxx, p.hxw, p.hxp}, {p.hxw, p.hww, p.hwp}, {p.hxp, p.hwp, p.hpp}};
    // columns of t: orthonormal mixtures of the vectors, one after the other; a
    // vector that lies in the space of those before it is left out
    double t[3][3] = {};
    int kept = 0;
    for (int v = 0; v < (with_last ? 3 : 2); ++v) {
        double c[3] = {};
        c[v] = 1.0;
        const double own = s[v][v];
        for (int again = 0; again < 2; ++again) {
            for (int k = 0; k < kept; ++k) {
                double overlap = 0.0;
                for (int i = 0; i < 3; ++i) {
                    for (int j = 0; j < 3; ++j) overlap += t[i][k] * s[i][j] * c[j];
                }
                for (int i = 0; i < 3; ++i) c[i] -= overlap * t[i][k];
            }
        }
        double norm = 0.0;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) norm += c[i] * s[i][j] * c[j];
        }
        if (!(norm > 1e-12 * own) || !(own > 0.0)) continue;
        for (int i = 0; i < 3; ++i) t[i][kept] = c[i] / std::sqrt(norm);
        ++kept;
    }
    // H among them, made diagonal by the rotations of Jacobi
    double m[3][3] = {}, u[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (int a = 0; a < kept; ++a) {
        for (int b = 0; b < kept; ++b) {
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) m[a][b] += t[i][a] * h[i][j] * t[j][b];
            }
        }
    }
    for (int sweep = 0; sweep < 30; ++sweep) {
        for (int a = 0; a < kept; ++a) {
            for (int b = a + 1; b < kept; ++b) {
                if (m[a][b] == 0.0) continue;
                const double angle = 0.5 * std::atan2(2.0 * m[a][b], m[b][b] - m[a][a]);
                const double c = std::cos(angle), d = std::sin(angle);
                for (int k = 0; k < kept; ++k) {
                    const double x = m[k][a], y = m[k][b];
                    m[k][a] = c * x - d * y;
                    m[k][b] = d * x + c * y;
                }
                for (int k = 0; k < kept; ++k) {
                    const double x = m[a][k], y = m[b][k];
                    m[a][k] = c * x - d * y;
                    m[b][k] = d * x + c * y;
                }
                for (int k = 0; k < kept; ++k) {
                    const double x = u[k][a], y = u[k][b];
                    u[k][a] = c * x - d * y;
                    u[k][b] = d * x + c * y;
                }
            }
        }
    }
    int lowest = 0;
    for (int a = 1; a < kept; ++a) {
        if (m[a][a] < m[lowest][lowest]) lowest = a;
    }
    double mixed[3] = {};
    for (int i = 0; i < 3; ++i) {
        for (int a = 0; a < kept; ++a) mixed[i] += t[i][a] * u[a][lowest];
    }
    const double sign = mixed[0] < 0.0 ? -1.0 : 1.0;
    return {sign * mixed[0], sign * mixed[1], sign * mixed[2]};
}

PositronGrid coarser(const PositronGrid& grid) {
    PositronGrid out = grid;
    for (int& n : out.n) n /= 2;
    out.nearest *= 2.0;
    return out;
}

bool can_coarsen(const PositronGrid& grid) {
    return std::all_of(grid.n, grid.n + 3, [](int n) { return n % 4 == 0 && n >= 16; });
}

// ----- the atoms -----

PositronAtoms::PositronAtoms(const PositronGrid& grid, const PositronTables& tables,
                             std::int64_t count, const double* at, const int* kind, bool images) {
    double longest = 0.0;
    for (std::int64_t a = 0; a < count; ++a) longest = std::max(longest, tables.cutoffs[kind[a]]);
    for (int d = 0; d < 3; ++d) {
        double across = 0.0;
        for (int c = 0; c < 3; ++c) across += grid.inverse[3 * c + d] * grid.inverse[3 * c + d];
        span[d] = longest * std::sqrt(across);
    }
    std::vector<std::array<double, 3>> fractions;
    std::vector<int> of;
    for (std::int64_t a = 0; a < count; ++a) {
        double f[3];
        int from[3] = {0, 0, 0}, to[3] = {0, 0, 0};
        for (int d = 0; d < 3; ++d) {
            f[d] = 0.0;
            for (int c = 0; c < 3; ++c) f[d] += at[3 * a + c] * grid.inverse[3 * c + d];
            if (!images) continue;
            f[d] -= std::floor(f[d]);
            from[d] = -static_cast<int>(std::floor(f[d] + span[d]));
            to[d] = static_cast<int>(std::floor(1.0 + span[d] - f[d]));
        }
        for (int i = from[0]; i <= to[0]; ++i) {
            for (int j = from[1]; j <= to[1]; ++j) {
                for (int k = from[2]; k <= to[2]; ++k) {
                    const std::array<double, 3> place = {f[0] + i, f[1] + j, f[2] + k};
                    if (!images && std::any_of(place.begin(), place.end(), [&](const double& p) {
                            const double reach = span[&p - place.data()];
                            return p < -reach || p > 1.0 + reach;
                        })) {
                        continue;
                    }
                    fractions.push_back(place);
                    of.push_back(kind[a]);
                }
            }
        }
    }
    // bins of half the cutoff
    for (int d = 0; d < 3; ++d) {
        low[d] = -span[d];
        const double wide = 1.0 + 2.0 * span[d];
        n[d] = static_cast<int>(std::min(1000.0, std::max(1.0, std::floor(2.0 * wide / std::max(span[d], 1e-6)))));
        per_fraction[d] = n[d] / wide;
    }
    const auto bin = [&](const std::array<double, 3>& f) {
        std::int64_t b = 0;
        for (int d = 0; d < 3; ++d) {
            const int i = static_cast<int>(std::floor((f[size(d)] - low[d]) * per_fraction[d]));
            b = b * n[d] + std::min(std::max(i, 0), n[d] - 1);
        }
        return size(b);
    };
    first.assign(size(static_cast<std::int64_t>(n[0]) * n[1] * n[2]) + 1, 0);
    for (const auto& f : fractions) ++first[bin(f) + 1];
    for (std::size_t b = 1; b < first.size(); ++b) first[b] += first[b - 1];
    std::vector<std::int64_t> next(first.begin(), first.end() - 1);
    positions.resize(3 * fractions.size());
    kinds.resize(fractions.size());
    for (std::size_t a = 0; a < fractions.size(); ++a) {
        const std::size_t to = size(next[bin(fractions[a])]++);
        for (std::size_t c = 0; c < 3; ++c) {
            positions[3 * to + c] = fractions[a][0] * grid.cell[c] + fractions[a][1] * grid.cell[3 + c] +
                                    fractions[a][2] * grid.cell[6 + c];
        }
        kinds[to] = of[a];
    }
}

PositronBins PositronAtoms::view() const {
    PositronBins b{};
    for (int d = 0; d < 3; ++d) {
        b.n[d] = n[d];
        b.low[d] = low[d];
        b.per_fraction[d] = per_fraction[d];
        b.span[d] = span[d];
    }
    b.first = first.data();
    b.positions = positions.data();
    b.kinds = kinds.data();
    return b;
}

}  // namespace mdapy::analysis
