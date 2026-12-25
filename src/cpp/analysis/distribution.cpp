// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "analysis/distribution.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <utility>

#include "core/parallel.h"
#include "neighbor/cell_list.h"

namespace mdapy::analysis {

std::vector<std::int64_t> pair_histogram(const double* positions, std::int64_t n,
                                         const double* matrix, const double* origin,
                                         const bool* pbc, double r_max, int bins,
                                         const std::int32_t* type, int types,
                                         const Control& control) {
    const neighbor::CellGrid grid(positions, n, matrix, origin, pbc, r_max);
    using Histogram = std::vector<std::int64_t>;
    const std::size_t size = static_cast<std::size_t>(types) * types * bins;
    // at most 64 histograms in flight, whatever the number of types
    return parallel_reduce(
        n, std::max(default_grain(n), (n + 63) / 64), Histogram(size, 0),
        [&](std::int64_t begin, std::int64_t end) {
            Histogram local(size, 0);
            for (std::int64_t t = begin; t < end; ++t) {
                const std::int64_t i = grid.atom(t);  // in cell order: integer counts add up the same
                const std::size_t row = static_cast<std::size_t>(type[i]) * types;
                grid.visit(t, [&](index_t j, const std::int32_t*, double r2) {
                    const int bin =
                        std::min(static_cast<int>(std::sqrt(r2) / r_max * bins), bins - 1);
                    ++local[(row + type[j]) * bins + bin];
                });
            }
            return local;
        },
        [](Histogram a, const Histogram& b) {
            for (std::size_t k = 0; k < a.size(); ++k) {
                a[k] += b[k];
            }
            return a;
        },
        control);
}

std::vector<std::int64_t> pair_histogram_list(std::int64_t n, const std::int64_t* offsets,
                                              const index_t* neighbors, const double* distances,
                                              double r_max, int bins, const std::int32_t* type,
                                              int types, const Control& control) {
    using Histogram = std::vector<std::int64_t>;
    const std::size_t size = static_cast<std::size_t>(types) * types * bins;
    // at most 64 histograms in flight, whatever the number of types
    return parallel_reduce(
        n, std::max(default_grain(n), (n + 63) / 64), Histogram(size, 0),
        [&](std::int64_t begin, std::int64_t end) {
            Histogram local(size, 0);
            for (std::int64_t i = begin; i < end; ++i) {
                const std::size_t row = static_cast<std::size_t>(type[i]) * types;
                for (std::int64_t p = offsets[i]; p < offsets[i + 1]; ++p) {
                    if (distances[p] < r_max) {
                        // as NumPy bins the distances: (d / r_max * bins) truncated
                        const auto bin = std::min(
                            static_cast<std::int64_t>(distances[p] / r_max * bins),
                            static_cast<std::int64_t>(bins) - 1);
                        ++local[(row + static_cast<std::size_t>(type[neighbors[p]])) * bins +
                                static_cast<std::size_t>(bin)];
                    }
                }
            }
            return local;
        },
        [](Histogram a, const Histogram& b) {
            for (std::size_t k = 0; k < a.size(); ++k) {
                a[k] += b[k];
            }
            return a;
        },
        control);
}

void count_neighbors_list(std::int64_t n, const std::int64_t* offsets, const index_t* neighbors,
                          const double* distances, const std::int32_t* type, int types,
                          const double* limits, std::int64_t* counts, const Control& control) {
    parallel_for(
        n, 0,
        [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t i = begin; i < end; ++i) {
                const double* row = limits + static_cast<std::size_t>(type[i]) * types;
                std::int64_t* own = counts + i * types;
                std::fill(own, own + types, 0);
                for (std::int64_t p = offsets[i]; p < offsets[i + 1]; ++p) {
                    const std::int32_t other = type[neighbors[p]];
                    own[other] += static_cast<std::int64_t>(distances[p] < row[other]);
                }
            }
        },
        control);
}

void count_neighbors(const double* positions, std::int64_t n, const double* matrix,
                     const double* origin, const bool* pbc, const std::int32_t* type, int types,
                     const double* limits, bool per_pair, std::int64_t* counts,
                     const Control& control) {
    const auto pairs = static_cast<std::size_t>(types) * types;
    const double reach = *std::max_element(limits, limits + pairs);
    std::fill(counts, counts + n * types, 0);
    if (!(reach > 0.0) || n == 0) {
        return;
    }
    const neighbor::CellGrid grid(positions, n, matrix, origin, pbc, reach);
    const double reach2 = reach * reach;
    parallel_for(
        n, 0,
        [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t t = begin; t < end; ++t) {
                const std::int64_t i = grid.atom(t);  // in cell order
                const double* row = limits + static_cast<std::size_t>(type[i]) * types;
                std::int64_t* own = counts + i * types;
                grid.visit(t, [&](index_t j, const std::int32_t*, double r2) {
                    const bool bonded =
                        per_pair ? std::sqrt(r2) < row[type[j]] : r2 < reach2;
                    own[type[j]] += static_cast<std::int64_t>(bonded);
                });
            }
        },
        control);
}

namespace {

constexpr double kTwoPi = 6.283185307179586476925;

// the reciprocal vectors b_i of the rows of matrix, rows of 2 pi (H^-1)^T,
// and the determinant of H
double reciprocal_rows(const double* m, double (&b)[3][3]) {
    const double det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) +
                       m[2] * (m[3] * m[7] - m[4] * m[6]);
    for (int i = 0; i < 3; ++i) {
        const double* u = m + 3 * ((i + 1) % 3);
        const double* w = m + 3 * ((i + 2) % 3);
        b[i][0] = kTwoPi * (u[1] * w[2] - u[2] * w[1]) / det;
        b[i][1] = kTwoPi * (u[2] * w[0] - u[0] * w[2]) / det;
        b[i][2] = kTwoPi * (u[0] * w[1] - u[1] * w[0]) / det;
    }
    return det;
}

}  // namespace

void wave_densities(const double* positions, std::int64_t n, const double* matrix,
                    const std::int32_t* type, const double* weight, int types, double q_max,
                    std::vector<double>& lengths, std::vector<double>& rho_re,
                    std::vector<double>& rho_im, std::int64_t block, const Control& control) {
    const double* m = matrix;
    double b[3][3];
    const double det = reciprocal_rows(m, b);
    // the vectors of a half sphere, and the indices that reach them: at most 1e8,
    // which with their lengths and densities take several GB and hours of sums
    // over atoms
    constexpr double kMostVectors = 1e8;
    const char* const too_many =
        "q_max gives too many wave vectors in this box: use a smaller q_max or the method debye";
    if (q_max * q_max * q_max * std::fabs(det) / (3.0 * kTwoPi * kTwoPi) > kMostVectors) {
        throw InvalidInput(too_many);
    }
    int reach[3];
    for (int i = 0; i < 3; ++i) {
        const double length = std::sqrt(m[3 * i] * m[3 * i] + m[3 * i + 1] * m[3 * i + 1] +
                                        m[3 * i + 2] * m[3 * i + 2]);
        const double indices = std::ceil(q_max * length / kTwoPi);
        if (indices > kMostVectors) {
            throw InvalidInput(too_many);
        }
        reach[i] = static_cast<int>(indices);
    }
    // the vectors of the half space: h > 0, or h = 0 and k > 0, or h = k = 0, l > 0
    std::vector<std::int32_t> found;
    lengths.clear();
    for (int h = 0; h <= reach[0]; ++h) {
        for (int k = (h == 0 ? 0 : -reach[1]); k <= reach[1]; ++k) {
            for (int l = (h == 0 && k == 0 ? 1 : -reach[2]); l <= reach[2]; ++l) {
                double q[3];
                for (int e = 0; e < 3; ++e) {
                    q[e] = h * b[0][e] + k * b[1][e] + l * b[2][e];
                }
                const double length = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]);
                if (length <= q_max) {
                    found.insert(found.end(), {h, k, l});
                    lengths.push_back(length);
                }
            }
        }
    }
    wave_densities_at(positions, n, matrix, type, weight, types, found.data(),
                      static_cast<std::int64_t>(lengths.size()), rho_re, rho_im, block, control);
}

void wave_densities_at(const double* positions, std::int64_t n, const double* matrix,
                       const std::int32_t* type, const double* weight, int types,
                       const std::int32_t* hkl, std::int64_t count,
                       std::vector<double>& rho_re, std::vector<double>& rho_im,
                       std::int64_t block, const Control& control) {
    double b[3][3];
    reciprocal_rows(matrix, b);
    // the largest index along each direction
    int reach[3] = {0, 0, 0};
    for (std::int64_t v = 0; v < count; ++v) {
        for (int d = 0; d < 3; ++d) {
            reach[d] = std::max(reach[d], std::abs(hkl[3 * v + d]));
        }
    }
    // rho_t(q) for every vector and type, summed over blocks of atoms whose
    // phases exp(i h f_d) along each direction are tabulated, so that a vector
    // costs two complex products per atom. The atoms go by type, and the
    // tables of a block hold, for each h, the phases of its atoms side by side,
    // so that a vector reads them in sequence; the complex products are written
    // out, as std::complex calls a library function for each.
    const int width[3] = {2 * reach[0] + 1, 2 * reach[1] + 1, 2 * reach[2] + 1};
    const std::int64_t row = width[0] + width[1] + width[2];
    if (block <= 0) {
        block = std::max<std::int64_t>(1, std::min<std::int64_t>(n, (std::int64_t{1} << 18) / row));
    }
    std::vector<std::int64_t> order(static_cast<std::size_t>(n));
    {
        std::vector<std::int64_t> next(static_cast<std::size_t>(types) + 1, 0);
        for (std::int64_t i = 0; i < n; ++i) {
            ++next[type[i] + 1];
        }
        for (int t = 0; t < types; ++t) {
            next[t + 1] += next[t];
        }
        for (std::int64_t i = 0; i < n; ++i) {
            order[static_cast<std::size_t>(next[type[i]]++)] = i;
        }
    }
    rho_re.assign(static_cast<std::size_t>(count) * types, 0.0);
    rho_im.assign(static_cast<std::size_t>(count) * types, 0.0);
    std::vector<double> re[3], im[3];
    for (int d = 0; d < 3; ++d) {
        re[d].resize(static_cast<std::size_t>(block) * width[d]);
        im[d].resize(static_cast<std::size_t>(block) * width[d]);
    }
    for (std::int64_t first = 0; first < n; first += block) {
        const std::int64_t size = std::min(block, n - first);
        parallel_for(
            size, 0,
            [&](std::int64_t begin, std::int64_t end) {
                for (std::int64_t a = begin; a < end; ++a) {
                    const std::int64_t atom = order[static_cast<std::size_t>(first + a)];
                    const double* x = positions + 3 * atom;
                    for (int d = 0; d < 3; ++d) {
                        // q . r = h f_1 + k f_2 + l f_3 with f_d = r . b_d; the
                        // weight of the atom on the phases of the first direction
                        const double f = x[0] * b[d][0] + x[1] * b[d][1] + x[2] * b[d][2];
                        const double w = (d == 0 && weight != nullptr) ? weight[atom] : 1.0;
                        for (int h = -reach[d]; h <= reach[d]; ++h) {
                            const auto at = static_cast<std::size_t>((h + reach[d]) * size + a);
                            re[d][at] = w * std::cos(h * f);
                            im[d][at] = w * std::sin(h * f);
                        }
                    }
                }
            },
            control);
        // the runs of atoms of one type in the block
        std::vector<std::pair<int, std::int64_t>> runs;  // type and first atom
        for (std::int64_t a = 0; a < size; ++a) {
            const int t = type[order[static_cast<std::size_t>(first + a)]];
            if (runs.empty() || runs.back().first != t) {
                runs.emplace_back(t, a);
            }
        }
        runs.emplace_back(-1, size);
        parallel_for(
            count, 0,
            [&](std::int64_t begin, std::int64_t end) {
                for (std::int64_t v = begin; v < end; ++v) {
                    const std::int32_t* q = hkl + 3 * v;
                    const double* r0 = &re[0][static_cast<std::size_t>((q[0] + reach[0]) * size)];
                    const double* i0 = &im[0][static_cast<std::size_t>((q[0] + reach[0]) * size)];
                    const double* r1 = &re[1][static_cast<std::size_t>((q[1] + reach[1]) * size)];
                    const double* i1 = &im[1][static_cast<std::size_t>((q[1] + reach[1]) * size)];
                    const double* r2 = &re[2][static_cast<std::size_t>((q[2] + reach[2]) * size)];
                    const double* i2 = &im[2][static_cast<std::size_t>((q[2] + reach[2]) * size)];
                    for (std::size_t run = 0; run + 1 < runs.size(); ++run) {
                        // four partial sums, which the processor can add at once
                        double sr[4] = {0.0, 0.0, 0.0, 0.0}, si[4] = {0.0, 0.0, 0.0, 0.0};
                        const std::int64_t stop = runs[run + 1].second;
                        std::int64_t a = runs[run].second;
                        for (; a + 4 <= stop; a += 4) {
                            for (int u = 0; u < 4; ++u) {
                                const std::int64_t c = a + u;
                                const double pr = r0[c] * r1[c] - i0[c] * i1[c];
                                const double pi = r0[c] * i1[c] + i0[c] * r1[c];
                                sr[u] += pr * r2[c] - pi * i2[c];
                                si[u] += pr * i2[c] + pi * r2[c];
                            }
                        }
                        for (; a < stop; ++a) {
                            const double pr = r0[a] * r1[a] - i0[a] * i1[a];
                            const double pi = r0[a] * i1[a] + i0[a] * r1[a];
                            sr[0] += pr * r2[a] - pi * i2[a];
                            si[0] += pr * i2[a] + pi * r2[a];
                        }
                        const auto at = static_cast<std::size_t>(v) * types + runs[run].first;
                        rho_re[at] += (sr[0] + sr[1]) + (sr[2] + sr[3]);
                        rho_im[at] += (si[0] + si[1]) + (si[2] + si[3]);
                    }
                }
            },
            control);
    }
}

void structure_factor(const double* positions, std::int64_t n, const double* matrix,
                      const std::int32_t* type, const double* weight, int types, double q_max,
                      int bins, std::vector<double>& sums, std::vector<std::int64_t>& vectors,
                      std::int64_t block, const Control& control) {
    std::vector<double> lengths, rho_re, rho_im;
    wave_densities(positions, n, matrix, type, weight, types, q_max, lengths, rho_re, rho_im,
                   block, control);
    const auto count = static_cast<std::int64_t>(lengths.size());
    // the products by pair of types, summed in bins
    const std::size_t pairs = static_cast<std::size_t>(types) * types;
    using Partial = std::pair<std::vector<double>, std::vector<std::int64_t>>;
    // at most 64 sums in flight, whatever the number of types
    Partial total = parallel_reduce(
        count, std::max(default_grain(count), (count + 63) / 64),
        Partial(std::vector<double>(pairs * bins, 0.0), std::vector<std::int64_t>(bins, 0)),
        [&](std::int64_t begin, std::int64_t end) {
            Partial local(std::vector<double>(pairs * bins, 0.0), std::vector<std::int64_t>(bins, 0));
            for (std::int64_t v = begin; v < end; ++v) {
                const int bin = std::min(
                    static_cast<int>(lengths[static_cast<std::size_t>(v)] / q_max * bins), bins - 1);
                const double* sr = &rho_re[static_cast<std::size_t>(v) * types];
                const double* si = &rho_im[static_cast<std::size_t>(v) * types];
                for (int a = 0; a < types; ++a) {
                    for (int c = 0; c < types; ++c) {
                        // Re(rho_a conj(rho_c))
                        local.first[(static_cast<std::size_t>(a) * types + c) * bins + bin] +=
                            sr[a] * sr[c] + si[a] * si[c];
                    }
                }
                ++local.second[bin];
            }
            return local;
        },
        [](Partial a, const Partial& c) {
            for (std::size_t k = 0; k < a.first.size(); ++k) {
                a.first[k] += c.first[k];
            }
            for (std::size_t k = 0; k < a.second.size(); ++k) {
                a.second[k] += c.second[k];
            }
            return a;
        },
        control);
    sums = std::move(total.first);
    vectors = std::move(total.second);
}

}  // namespace mdapy::analysis
