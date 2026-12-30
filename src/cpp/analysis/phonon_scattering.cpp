// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "analysis/phonon_scattering.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>

#include "analysis/tetrahedron_weight.h"

namespace mdapy::analysis {

namespace {

using Complex = std::complex<double>;
using std::size_t;

constexpr double kPi = 3.14159265358979323846;

// The modes of q are taken in blocks of this many: every sum runs over a
// block at once, real parts first, then imaginary parts.
constexpr size_t kWide = 8;
constexpr size_t kBlock = 2 * kWide;
// The modes of q' taken at once, so that what they share stays in the cache.
constexpr size_t kRows = 8;
// The rows of modes of q' in one task of the weights, for many modes.
constexpr size_t kTaskRows = 8;

size_t blocks_of(size_t modes) { return (modes + kWide - 1) / kWide; }

// Tasks per chunk of a parallel loop: enough chunks to share the work, few
// enough to cost nothing.
std::int64_t grain_of(size_t tasks) {
    return static_cast<std::int64_t>(std::max<size_t>(1, tasks / 256));
}

// out = sum over j of factors[j] times the block at values + j kBlock, all
// complex, factors as pairs.
inline void add_blocks(size_t n, const double* factors, const double* values, double* out) {
    double re[kWide] = {}, im[kWide] = {};
    for (size_t j = 0; j < n; ++j) {
        const double fr = factors[2 * j], fi = factors[2 * j + 1];
        const double* v = values + j * kBlock;
        for (size_t s = 0; s < kWide; ++s) {
            re[s] += fr * v[s] - fi * v[kWide + s];
            im[s] += fr * v[kWide + s] + fi * v[s];
        }
    }
    for (size_t s = 0; s < kWide; ++s) {
        out[s] = re[s];
        out[kWide + s] = im[s];
    }
}

// exp(2 pi i g R / counts) of points g of a mesh and cells R, looked up by
// integers: exact whatever cell a wave vector is in.
class Phases {
public:
    explicit Phases(const std::int64_t* counts) {
        period_ = std::lcm(std::lcm(counts[0], counts[1]), counts[2]);
        for (int d = 0; d < 3; ++d) {
            counts_[d] = counts[d];
            unit_[d] = period_ / counts[d];
        }
        roots_.resize(static_cast<size_t>(period_));
        for (std::int64_t k = 0; k < period_; ++k) {
            const double angle = 2.0 * kPi * static_cast<double>(k) / static_cast<double>(period_);
            roots_[static_cast<size_t>(k)] = {std::cos(angle), std::sin(angle)};
        }
    }

    // The step of the phase of a cell along each component of g.
    void steps(const std::int64_t* cell, std::int64_t* out) const {
        for (int d = 0; d < 3; ++d) {
            const std::int64_t r = cell[d] % counts_[d];
            out[d] = (r < 0 ? r + counts_[d] : r) * unit_[d];
        }
    }

    const Complex& at(const std::int64_t* g, const std::int64_t* steps) const {
        const std::int64_t k = g[0] * steps[0] + g[1] * steps[1] + g[2] * steps[2];
        return roots_[static_cast<size_t>(k % period_)];
    }

private:
    std::int64_t period_ = 1;
    std::int64_t counts_[3] = {1, 1, 1};
    std::int64_t unit_[3] = {1, 1, 1};
    std::vector<Complex> roots_;
};

void point_of(std::int64_t index, const std::int64_t* counts, std::int64_t* g) {
    g[2] = index % counts[2];
    g[1] = index / counts[2] % counts[1];
    g[0] = index / counts[2] / counts[1];
}

// The least and the most of the values n of four rows.
inline double least(const double* const* rows, size_t n) {
    return std::min(std::min(rows[0][n], rows[1][n]), std::min(rows[2][n], rows[3][n]));
}

inline double most(const double* const* rows, size_t n) {
    return std::max(std::max(rows[0][n], rows[1][n]), std::max(rows[2][n], rows[3][n]));
}

// The first mode of q that scatters.
size_t first_live(const PhononTriplets& in) {
    return static_cast<size_t>(std::upper_bound(in.levels, in.levels + in.modes, in.live) -
                               in.levels);
}

TripletWeights empty_weights(const PhononTriplets& in, bool whole) {
    const auto b = static_cast<size_t>(in.modes);
    const size_t size = static_cast<size_t>(in.count) * b * b * b;
    return {std::vector<double>(size), std::vector<double>(size),
            std::vector<double>(whole ? size : 0)};
}

// The frequencies at the corners around points of a mesh.
class StarFrequencies {
public:
    StarFrequencies(const PhononTriplets& in, const TetrahedronStar& star)
        : in_(in), counts_(star.counts), ahead_(3 * static_cast<size_t>(star.points)) {
        for (size_t p = 0; p < ahead_.size(); ++p) {
            const std::int64_t c = counts_[p % 3];
            ahead_[p] = ((star.steps[p] % c) + c) % c;
        }
    }

    // Those (points x b) around a point, a negative one zero, stepping back
    // instead where back is set.
    void around(std::int64_t index, bool back, double* out) const {
        std::int64_t start[3];
        point_of(index, counts_, start);
        const auto b = static_cast<size_t>(in_.modes);
        for (size_t p = 0; p < ahead_.size() / 3; ++p) {
            std::int64_t g[3];
            for (size_t d = 0; d < 3; ++d) {
                const std::int64_t step = ahead_[3 * p + d];
                g[d] = start[d] + (back ? counts_[d] - step : step);
                g[d] -= g[d] >= counts_[d] ? counts_[d] : 0;
            }
            const double* f =
                in_.frequencies + ((g[0] * counts_[1] + g[1]) * counts_[2] + g[2]) * in_.modes;
            for (size_t n = 0; n < b; ++n) {
                out[p * b + n] = std::max(f[n], 0.0);
            }
        }
    }

private:
    const PhononTriplets& in_;
    const std::int64_t* counts_;
    std::vector<std::int64_t> ahead_;
};

// Adds to the modes of q from start on (into) factor times the weight of the
// point, corner 0 of the tetrahedron of values v, at their levels.
inline void add_corner_weights(const double* levels, size_t start, size_t b, const double* v,
                               double factor, double same, double* into) {
    const double from = std::min(std::min(v[0], v[1]), std::min(v[2], v[3]));
    const double to = std::max(std::max(v[0], v[1]), std::max(v[2], v[3]));
    size_t l = start;
    while (l < b && levels[l] < from) {
        ++l;
    }
    if (l == b || !(levels[l] < to)) {
        return;
    }
    const Corners corners = sorted_corners(v[0], v[1], v[2], v[3]);
    for (; l < b && levels[l] < to; ++l) {
        into[l] += factor * corner_weight(corners, levels[l], same);
    }
}

// Adds to the frequencies 0, step, 2 step, ... (count of them, into) factor
// times the weight of add_corner_weights as a function of the level, integrated
// with the triangle around each over the step.
inline void add_corner_averages(double step, size_t count, const double* v, double factor,
                                double same, double* into) {
    const Corners corners = sorted_corners(v[0], v[1], v[2], v[3]);
    const double from = corners.s[0];
    const double to = std::min(corners.s[3], static_cast<double>(count - 1) * step);
    if (!(to > 0.0) || from > to) {
        return;
    }
    const auto first = static_cast<size_t>(std::max(from, 0.0) / step);
    if (from >= 0.0 && first + 1 < count &&
        (to <= static_cast<double>(first + 1) * step || to - from < 1e-6 * step)) {
        // the whole within one step: by its integral and its mean
        const double mean = (v[0] + v[1] + v[2] + v[3] + v[0]) / 5.0;
        const double part = mean / step - static_cast<double>(first);
        into[first] += 0.25 * factor / step * (1.0 - part);
        into[first + 1] += 0.25 * factor / step * part;
        return;
    }
    for (int piece = 0; piece < 3; ++piece) {
        const double start = corners.s[piece], length = corners.s[piece + 1] - start;
        const double x0 = std::max(start, 0.0), x1 = std::min(corners.s[piece + 1], to);
        if (!(x1 > x0) || length < 1e-12 * (corners.s[3] - from)) {
            continue;
        }
        // between two corners the weight is a cubic polynomial of
        // t = -4 ... 4, by its values at -3, -1, 1 and 3
        double y[4];
        for (int k = 0; k < 4; ++k) {
            y[k] = corner_weight(corners, start + 0.125 * (2 * k + 1) * length, same);
        }
        const double c0 = (9.0 * (y[1] + y[2]) - y[0] - y[3]) / 16.0;
        const double c1 = (y[0] - y[3] + 27.0 * (y[2] - y[1])) / 48.0;
        const double c2 = (y[0] + y[3] - y[1] - y[2]) / 16.0;
        const double c3 = (y[3] - y[0] + 3.0 * (y[1] - y[2])) / 48.0;
        const double turn = 8.0 / length;
        // from x to z, within the step behind a frequency: with the falling
        // side of the triangle around it, or the rising one of the next;
        // three points of Gauss and Legendre are exact
        const auto side = [&](double x, double z, size_t cell, bool rising) {
            constexpr double kAt[3] = {0.1127016653792583, 0.5, 0.8872983346207417};
            constexpr double kTimes[3] = {5.0 / 18.0, 4.0 / 9.0, 5.0 / 18.0};
            double sum = 0.0;
            for (int g = 0; g < 3; ++g) {
                const double at = x + kAt[g] * (z - x);
                const double t = (at - start) * turn - 4.0;
                const double part = at / step - static_cast<double>(cell);
                sum += kTimes[g] * (rising ? part : 1.0 - part) *
                       (c0 + t * (c1 + t * (c2 + t * c3)));
            }
            into[rising ? cell + 1 : cell] += factor * (z - x) / step * sum;
        };
        const auto n0 = static_cast<size_t>(x0 / step), n1 = static_cast<size_t>(x1 / step);
        if (n0 == n1) {
            side(x0, x1, n0, false);
            side(x0, x1, n0, true);
            continue;
        }
        const auto frequency = [&](size_t n) { return static_cast<double>(n) * step; };
        side(x0, frequency(n0 + 1), n0, false);
        side(x0, frequency(n0 + 1), n0, true);
        if (n1 > n0 + 1) {
            side(frequency(n0 + 1), frequency(n0 + 2), n0 + 1, false);
            side(frequency(n1 - 1), frequency(n1), n1 - 1, true);
            // whole triangles between: the mean of a cubic polynomial is its
            // value and a twelfth of its second derivative
            const double wide = step * turn;
            const double a0 = c0 + wide * wide * c2 / 6.0, a1 = c1 + wide * wide * c3 / 2.0;
            const double origin = -start * turn - 4.0;
            for (size_t n = n0 + 2; n < n1; ++n) {
                const double t = origin + static_cast<double>(n) * wide;
                into[n] += factor * (a0 + t * (a1 + t * (c2 + t * c3)));
            }
        }
        if (n1 + 1 < count) {
            side(frequency(n1), x1, n1, false);
            side(frequency(n1), x1, n1, true);
        }
    }
}

// The ends of the runs of modes whose frequencies follow each other closer
// than degenerate.
void runs_of(const double* frequencies, size_t b, double degenerate, std::vector<size_t>& ends) {
    ends.clear();
    for (size_t m = 1; m <= b; ++m) {
        if (m == b || frequencies[m] - frequencies[m - 1] >= degenerate) {
            ends.push_back(m);
        }
    }
}

// Replaces the blocks of the pairs of modes (b x b x kWide) by their means
// over the runs of modes of each side.
void average(const std::vector<size_t>& rows, const std::vector<size_t>& columns, size_t b,
             double* blocks) {
    size_t r0 = 0;
    for (const size_t r1 : rows) {
        size_t c0 = 0;
        for (const size_t c1 : columns) {
            const size_t members = (r1 - r0) * (c1 - c0);
            if (members > 1) {
                double sum[kWide] = {};
                for (size_t r = r0; r < r1; ++r) {
                    for (size_t c = c0; c < c1; ++c) {
                        for (size_t s = 0; s < kWide; ++s) {
                            sum[s] += blocks[(r * b + c) * kWide + s];
                        }
                    }
                }
                for (double& s : sum) {
                    s /= static_cast<double>(members);
                }
                for (size_t r = r0; r < r1; ++r) {
                    for (size_t c = c0; c < c1; ++c) {
                        std::copy(sum, sum + kWide, blocks + (r * b + c) * kWide);
                    }
                }
            }
            c0 = c1;
        }
        r0 = r1;
    }
}

}  // namespace

TripletWeights tetrahedron_triplet_weights(const PhononTriplets& in, const TetrahedronStar& star,
                                           double same, bool whole, const Control& control) {
    TripletWeights out = empty_weights(in, whole);
    const auto b = static_cast<size_t>(in.modes);
    const auto points = static_cast<size_t>(star.points);
    const auto tetrahedra = static_cast<size_t>(star.count);
    const double* levels = in.levels;
    const size_t start = first_live(in);
    const double scale = 4.0 / std::accumulate(star.times, star.times + star.count, 0.0);
    const StarFrequencies frequencies(in, star);
    const size_t rows = b <= 4 * kTaskRows ? b : kTaskRows;
    const size_t parts = (b + rows - 1) / rows;
    const size_t tasks = static_cast<size_t>(in.count) * parts;
    if (start == b) {
        return out;
    }
    // whether a level of q lies in [from, to]
    const auto reached = [&](double from, double to) {
        const double* next = std::lower_bound(levels + start, levels + b, from);
        return next != levels + b && *next <= to;
    };
    parallel_for(
        static_cast<std::int64_t>(tasks), grain_of(tasks),
        [&](std::int64_t begin, std::int64_t end) {
            // of each point around: frequencies of q' and q'', sums and
            // differences for one mode of q'
            std::vector<double> one(points * b), two(points * b);
            std::vector<double> sum(points * b), apart(points * b);
            std::vector<double> low(b), high(b), below(b), above(b);
            std::vector<double> rising(b * b), falling(b * b);
            std::vector<size_t> summed, parting;
            for (std::int64_t task = begin; task < end; ++task) {
                const size_t k = static_cast<size_t>(task) / parts;
                const size_t m0 = static_cast<size_t>(task) % parts * rows;
                frequencies.around(in.second[k], false, one.data());
                frequencies.around(in.third[k], true, two.data());
                for (size_t m = m0; m < std::min(b, m0 + rows); ++m) {
                    for (size_t p = 0; p < points; ++p) {
                        const double a = one[p * b + m];
                        for (size_t n = 0; n < b; ++n) {
                            sum[p * b + n] = two[p * b + n] + a;
                            apart[p * b + n] = two[p * b + n] - a;
                        }
                    }
                    // the modes of q'' whose sums or differences reach a level
                    // of q anywhere around
                    summed.clear();
                    parting.clear();
                    for (size_t n = 0; n < b; ++n) {
                        double s0 = sum[n], s1 = sum[n], d0 = std::abs(apart[n]), d1 = d0;
                        bool sign = false;
                        for (size_t p = 1; p < points; ++p) {
                            const double s = sum[p * b + n], d = apart[p * b + n];
                            s0 = std::min(s0, s);
                            s1 = std::max(s1, s);
                            d0 = std::min(d0, std::abs(d));
                            d1 = std::max(d1, std::abs(d));
                            sign |= d * apart[n] <= 0.0;
                        }
                        // differences of both signs cross zero
                        d0 = sign ? 0.0 : d0;
                        if (reached(s0, s1)) {
                            summed.push_back(n);
                        }
                        if (reached(d0, d1)) {
                            parting.push_back(n);
                        }
                    }
                    if (summed.empty() && parting.empty()) {
                        continue;
                    }
                    std::fill(rising.begin(), rising.end(), 0.0);
                    std::fill(falling.begin(), falling.end(), 0.0);
                    double* joined = &out.joined[(k * b + m) * b * b];
                    double* parted = &out.parted[(k * b + m) * b * b];
                    for (size_t t = 0; t < tetrahedra; ++t) {
                        const double* s[4];
                        const double* d[4];
                        for (size_t c = 0; c < 4; ++c) {
                            const size_t at = static_cast<size_t>(star.corners[4 * t + c]) * b;
                            s[c] = &sum[at];
                            d[c] = &apart[at];
                        }
                        for (size_t n = 0; n < b; ++n) {
                            low[n] = least(s, n);
                            high[n] = most(s, n);
                            below[n] = least(d, n);
                            above[n] = most(d, n);
                        }
                        const auto near = [&](double from, double to) {
                            return to > levels[start] && from <= levels[b - 1];
                        };
                        const double times = star.times[t] * scale;
                        for (const size_t n : summed) {
                            if (near(low[n], high[n])) {
                                const double v[4] = {s[0][n], s[1][n], s[2][n], s[3][n]};
                                add_corner_weights(levels, start, b, v, times, same,
                                                   joined + n * b);
                            }
                        }
                        for (const size_t n : parting) {
                            if (near(below[n], above[n])) {
                                const double v[4] = {d[0][n], d[1][n], d[2][n], d[3][n]};
                                add_corner_weights(levels, start, b, v, times, same,
                                                   &rising[n * b]);
                            }
                            if (near(-above[n], -below[n])) {
                                const double v[4] = {-d[0][n], -d[1][n], -d[2][n], -d[3][n]};
                                add_corner_weights(levels, start, b, v, times, same,
                                                   &falling[n * b]);
                            }
                        }
                    }
                    for (const size_t n : parting) {
                        for (size_t l = n * b + start; l < (n + 1) * b; ++l) {
                            parted[l] = rising[l] - falling[l];
                        }
                    }
                    if (whole) {
                        double* every = &out.whole[(k * b + m) * b * b];
                        for (const size_t n : parting) {
                            for (size_t l = n * b + start; l < (n + 1) * b; ++l) {
                                every[l] = rising[l] + falling[l];
                            }
                        }
                        for (const size_t n : summed) {
                            for (size_t l = n * b + start; l < (n + 1) * b; ++l) {
                                every[l] += joined[l];
                            }
                        }
                    }
                }
            }
        },
        control);
    return out;
}

std::vector<double> tetrahedron_weights(const PhononTriplets& in, const TetrahedronStar& star,
                                        double same, const Control& control) {
    const auto b = static_cast<size_t>(in.modes);
    const auto points = static_cast<size_t>(star.points);
    const size_t start = first_live(in);
    const double scale = 4.0 / std::accumulate(star.times, star.times + star.count, 0.0);
    const StarFrequencies frequencies(in, star);
    std::vector<double> out(static_cast<size_t>(in.count) * b * b);
    parallel_for(
        in.count, grain_of(static_cast<size_t>(in.count)),
        [&](std::int64_t begin, std::int64_t end) {
            std::vector<double> around(points * b);
            for (std::int64_t k = begin; k < end; ++k) {
                frequencies.around(in.second[k], false, around.data());
                for (std::int64_t t = 0; t < star.count; ++t) {
                    const std::int64_t* corners = star.corners + 4 * t;
                    for (size_t m = 0; m < b; ++m) {
                        double v[4];
                        for (size_t c = 0; c < 4; ++c) {
                            v[c] = around[static_cast<size_t>(corners[c]) * b + m];
                        }
                        add_corner_weights(in.levels, start, b, v, star.times[t] * scale, same,
                                           &out[(static_cast<size_t>(k) * b + m) * b]);
                    }
                }
            }
        },
        control);
    return out;
}

TripletWeights gaussian_triplet_weights(const PhononTriplets& in, double sigma, bool whole,
                                        const Control& control) {
    TripletWeights out = empty_weights(in, whole);
    const auto b = static_cast<size_t>(in.modes);
    const double* levels = in.levels;
    const size_t start = first_live(in);
    const double height = 1.0 / (sigma * std::sqrt(2.0 * kPi));
    const auto gaussian = [&](double x) {
        const double z = x / sigma;
        const double power = 0.5 * z * z;
        return power > 746.0 ? 0.0 : height * std::exp(-power);  // zero in float64
    };
    const size_t tasks = static_cast<size_t>(in.count) * b;
    parallel_for(
        static_cast<std::int64_t>(tasks), grain_of(tasks),
        [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t task = begin; task < end; ++task) {
                const size_t k = static_cast<size_t>(task) / b;
                const size_t m = static_cast<size_t>(task) % b;
                const double w1 = in.frequencies[static_cast<size_t>(in.second[k]) * b + m];
                const double* f2 = in.frequencies + static_cast<size_t>(in.third[k]) * b;
                for (size_t n = 0; n < b; ++n) {
                    const size_t at = (static_cast<size_t>(task) * b + n) * b;
                    for (size_t l = start; l < b; ++l) {
                        out.joined[at + l] = gaussian(levels[l] - w1 - f2[n]);
                        const double rising = gaussian(levels[l] + w1 - f2[n]);
                        const double falling = gaussian(levels[l] - w1 + f2[n]);
                        out.parted[at + l] = rising - falling;
                        if (whole) {
                            out.whole[at + l] = out.joined[at + l] + rising + falling;
                        }
                    }
                }
            }
        },
        control);
    return out;
}

namespace {

// Of each block of modes of q, and each pair of atoms (c, b): the 9 pairs of
// axes of c and of b, each with the kBlock values of every bond of the pair.
// phase_of is the phase of q at a lattice vector.
template <class Phase>
std::vector<double> fold(const CubicBonds& bonds, const CubicTerms& terms, const Phase& phase_of,
                         const Complex* vectors, const Control& control) {
    const auto n = static_cast<size_t>(bonds.atoms);
    const size_t b = 3 * n;
    const size_t blocks = blocks_of(b);
    const auto total = static_cast<size_t>(bonds.pair_offsets[n * n]);
    // the conjugate vectors by blocks of modes, (blocks, b, kBlock)
    std::vector<double> turned(blocks * b * kBlock, 0.0);
    for (size_t l = 0; l < b; ++l) {
        for (size_t a = 0; a < b; ++a) {
            double* at = &turned[(l / kWide * b + a) * kBlock + l % kWide];
            at[0] = vectors[l * b + a].real();
            at[kWide] = -vectors[l * b + a].imag();
        }
    }
    std::vector<double> out(blocks * total * 9 * kBlock);
    const size_t tasks = n * n;
    parallel_for(
        static_cast<std::int64_t>(tasks), grain_of(tasks),
        [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t pair = begin; pair < end; ++pair) {
                const auto first = static_cast<size_t>(bonds.pair_offsets[pair]);
                const auto last = static_cast<size_t>(bonds.pair_offsets[pair + 1]);
                for (size_t bond = first; bond < last; ++bond) {
                    std::int64_t term = terms.offsets[bond];
                    while (term < terms.offsets[bond + 1]) {
                        // the terms of one atom of the cell of q
                        const std::int64_t atom = terms.atoms[term];
                        Complex sum[27] = {};
                        for (; term < terms.offsets[bond + 1] && terms.atoms[term] == atom;
                             ++term) {
                            const Complex phase = phase_of(terms.cells + 3 * term);
                            const double* values = terms.values + 27 * term;
                            for (size_t i = 0; i < 27; ++i) {
                                sum[i] += phase * values[i];
                            }
                        }
                        for (size_t block = 0; block < blocks; ++block) {
                            const double* modes =
                                &turned[(block * b + 3 * static_cast<size_t>(atom)) * kBlock];
                            for (size_t beta = 0; beta < 3; ++beta) {
                                for (size_t gamma = 0; gamma < 3; ++gamma) {
                                    double factors[6], add[kBlock];
                                    for (size_t alpha = 0; alpha < 3; ++alpha) {
                                        const Complex& v = sum[(alpha * 3 + beta) * 3 + gamma];
                                        factors[2 * alpha] = v.real();
                                        factors[2 * alpha + 1] = v.imag();
                                    }
                                    add_blocks(3, factors, modes, add);
                                    double* into =
                                        &out[((block * total + first) * 9 +
                                              (gamma * 3 + beta) * (last - first) + bond - first) *
                                             kBlock];
                                    for (size_t s = 0; s < kBlock; ++s) {
                                        into[s] += add[s];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        },
        control);
    return out;
}

// The Fourier sum over the bonds with the phase of q' at each: tensor (b x b x
// kBlock) by the components of q'' and of q', for one block of the folded
// constants.
void sum_bonds(const CubicBonds& bonds, const double* folded, const Complex* phase,
               double* tensor) {
    const auto n = static_cast<size_t>(bonds.atoms);
    const size_t b = 3 * n;
    for (size_t c = 0; c < n; ++c) {
        for (size_t a = 0; a < n; ++a) {
            const auto from = static_cast<size_t>(bonds.pair_offsets[c * n + a]);
            const auto to = static_cast<size_t>(bonds.pair_offsets[c * n + a + 1]);
            const auto* factors = reinterpret_cast<const double*>(phase + from);
            for (size_t gamma = 0; gamma < 3; ++gamma) {
                for (size_t beta = 0; beta < 3; ++beta) {
                    add_blocks(to - from, factors,
                               folded + (from * 9 + (gamma * 3 + beta) * (to - from)) * kBlock,
                               tensor + ((3 * c + gamma) * b + 3 * a + beta) * kBlock);
                }
            }
        }
    }
}

}  // namespace

std::vector<double> fold_constants(const CubicBonds& bonds, const CubicTerms& terms, std::int64_t q,
                                   const Complex* vectors, const Control& control) {
    const Phases phases(bonds.counts);
    std::int64_t g[3];
    point_of(q, bonds.counts, g);
    const auto phase = [&](const std::int64_t* cell) {
        std::int64_t steps[3];
        phases.steps(cell, steps);
        return phases.at(g, steps);
    };
    return fold(bonds, terms, phase, vectors, control);
}

std::vector<double> fold_constants_at(const CubicBonds& bonds, const CubicTerms& terms,
                                      const double* q, const Complex* vectors,
                                      const Control& control) {
    const auto phase = [&](const std::int64_t* cell) {
        double turns = 0.0;
        for (int d = 0; d < 3; ++d) {
            turns += q[d] * static_cast<double>(cell[d]);
        }
        return std::polar(1.0, 2.0 * kPi * turns);
    };
    return fold(bonds, terms, phase, vectors, control);
}

ScatteringRates three_phonon_rates(const PhononTriplets& in, const CubicBonds& bonds,
                                   const double* folded, const double* joined, const double* parted,
                                   const double* whole, const double* times, const Complex* vectors,
                                   const double* occupations, std::int64_t temperatures,
                                   double degenerate, const Control& control) {
    const auto n = static_cast<size_t>(bonds.atoms);
    const auto b = static_cast<size_t>(in.modes);
    const auto t_count = static_cast<size_t>(temperatures);
    const size_t blocks = blocks_of(b);
    const auto total = static_cast<size_t>(bonds.pair_offsets[n * n]);
    const double* levels = in.levels;
    const Phases phases(bonds.counts);
    std::vector<std::int64_t> steps(3 * total);
    for (size_t bond = 0; bond < total; ++bond) {
        phases.steps(bonds.steps + 3 * bond, &steps[3 * bond]);
    }
    // the number of points of the mesh, between the temperatures of the
    // occupations
    const auto points = static_cast<size_t>(bonds.counts[0] * bonds.counts[1] *
                                            bonds.counts[2]);
    // a task is one pair q', q'' and one block of modes of q; the sums of the
    // tasks are kept apart and added in order, so that the result does not
    // depend on the number of threads
    const size_t tasks = static_cast<size_t>(in.count) * blocks;
    std::vector<double> parts(tasks * t_count * kWide, 0.0);
    ScatteringRates out;
    out.rates.assign(t_count * b, 0.0);
    if (whole != nullptr) {
        out.second.assign(static_cast<size_t>(in.count) * t_count * b * b, 0.0);
        out.third.assign(static_cast<size_t>(in.count) * t_count * b * b, 0.0);
    }
    parallel_for(
        static_cast<std::int64_t>(tasks), grain_of(tasks),
        [&](std::int64_t begin, std::int64_t end) {
            std::vector<Complex> phase(total);
            std::vector<double> tensor(b * b * kBlock), half(kRows * b * kBlock);
            std::vector<double> plus(b * b * kWide), minus(b * b * kWide);
            std::vector<double> first(b * kWide), second(b * kWide);
            std::vector<char> active(b * b);
            // the whole of the weights; sqrt(n (n + 1)) of the modes of q' and
            // of q'', and the coupling to them, by temperature
            const size_t coupled = whole == nullptr ? 0 : b;
            std::vector<double> every(coupled * b * kWide);
            std::vector<double> size1(t_count * coupled), size2(t_count * coupled);
            std::vector<double> to1(t_count * coupled * kWide), to2(t_count * coupled * kWide);
            std::vector<size_t> runs1, runs2;
            for (std::int64_t task = begin; task < end; ++task) {
                const size_t k = static_cast<size_t>(task) / blocks;
                const size_t block = static_cast<size_t>(task) % blocks;
                const size_t l0 = block * kWide, wide = std::min(kWide, b - l0);
                const auto q1 = static_cast<size_t>(in.second[k]);
                const auto q2 = static_cast<size_t>(in.third[k]);
                const double* w1 = in.frequencies + q1 * b;
                const double* w2 = in.frequencies + q2 * b;

                // the weights of this block, averaged over degenerate modes
                std::fill(plus.begin(), plus.end(), 0.0);
                std::fill(minus.begin(), minus.end(), 0.0);
                for (size_t mn = 0; mn < b * b; ++mn) {
                    for (size_t s = 0; s < wide; ++s) {
                        const size_t at = (k * b * b + mn) * b + l0 + s;
                        plus[mn * kWide + s] = joined[at];
                        minus[mn * kWide + s] = parted[at];
                    }
                }
                runs_of(w1, b, degenerate, runs1);
                runs_of(w2, b, degenerate, runs2);
                average(runs1, runs2, b, plus.data());
                average(runs1, runs2, b, minus.data());
                if (whole != nullptr) {
                    std::fill(every.begin(), every.end(), 0.0);
                    for (size_t mn = 0; mn < b * b; ++mn) {
                        for (size_t s = 0; s < wide; ++s) {
                            every[mn * kWide + s] = whole[(k * b * b + mn) * b + l0 + s];
                        }
                    }
                    average(runs1, runs2, b, every.data());
                    std::fill(to1.begin(), to1.end(), 0.0);
                    std::fill(to2.begin(), to2.end(), 0.0);
                    for (size_t t = 0; t < t_count; ++t) {
                        for (size_t m = 0; m < b; ++m) {
                            const double n1 = occupations[(t * points + q1) * b + m];
                            const double n2 = occupations[(t * points + q2) * b + m];
                            size1[t * b + m] = std::sqrt(n1 * (n1 + 1.0));
                            size2[t * b + m] = std::sqrt(n2 * (n2 + 1.0));
                        }
                    }
                }
                bool any = false;
                for (size_t m = 0; m < b; ++m) {
                    for (size_t c = 0; c < b; ++c) {
                        const size_t at = (m * b + c) * kWide;
                        bool some = false;
                        for (size_t s = 0; s < kWide; ++s) {
                            some |= plus[at + s] != 0.0 || minus[at + s] != 0.0;
                            some |= whole != nullptr && every[at + s] != 0.0;
                        }
                        some = some && w1[m] > in.live && w2[c] > in.live;
                        active[m * b + c] = static_cast<char>(some);
                        any |= some;
                    }
                }
                if (!any) {
                    continue;
                }

                // the Fourier sum over the bonds: tensor (C, B, kBlock) by the
                // components C of q'' and B of q'
                std::int64_t g[3];
                point_of(in.second[k], bonds.counts, g);
                for (size_t bond = 0; bond < total; ++bond) {
                    phase[bond] = phases.at(g, &steps[3 * bond]);
                }
                sum_bonds(bonds, folded + block * total * 9 * kBlock, phase.data(), tensor.data());

                const auto* e1 = reinterpret_cast<const double*>(vectors + q1 * b * b);
                const auto* e2 = reinterpret_cast<const double*>(vectors + q2 * b * b);
                // the sums of the weighted strengths: over all, those that go
                // with the occupation of each mode of q', and of q''
                double all[kWide] = {};
                std::fill(first.begin(), first.end(), 0.0);
                std::fill(second.begin(), second.end(), 0.0);
                for (size_t m0 = 0; m0 < b; m0 += kRows) {
                    const size_t m1 = std::min(b, m0 + kRows);
                    bool busy[kRows];
                    for (size_t m = m0; m < m1; ++m) {
                        const char* row = &active[m * b];
                        busy[m - m0] = std::any_of(row, row + b, [](char x) { return x != 0; });
                    }
                    // the modes of q': half (m, C, kBlock)
                    for (size_t c = 0; c < b; ++c) {
                        for (size_t m = m0; m < m1; ++m) {
                            if (busy[m - m0]) {
                                add_blocks(b, e1 + 2 * m * b, &tensor[c * b * kBlock],
                                           &half[((m - m0) * b + c) * kBlock]);
                            }
                        }
                    }
                    // the modes of q'', where a weight is not zero
                    for (size_t m = m0; m < m1; ++m) {
                        for (size_t c = 0; c < b; ++c) {
                            if (!active[m * b + c]) {
                                continue;
                            }
                            double phi[kBlock];
                            add_blocks(b, e2 + 2 * c * b, &half[(m - m0) * b * kBlock], phi);
                            const double over = 1.0 / (w1[m] * w2[c]);
                            const double* p = &plus[(m * b + c) * kWide];
                            const double* d = &minus[(m * b + c) * kWide];
                            double strengths[kWide];
                            for (size_t s = 0; s < kWide; ++s) {
                                const double strength =
                                    (phi[s] * phi[s] + phi[kWide + s] * phi[kWide + s]) * over;
                                strengths[s] = strength;
                                all[s] += strength * p[s];
                                first[m * kWide + s] += strength * (p[s] + d[s]);
                                second[c * kWide + s] += strength * (p[s] - d[s]);
                            }
                            if (whole == nullptr) {
                                continue;
                            }
                            for (size_t s = 0; s < kWide; ++s) {
                                strengths[s] *= every[(m * b + c) * kWide + s];
                            }
                            for (size_t t = 0; t < t_count; ++t) {
                                double* a1 = &to1[(t * b + m) * kWide];
                                double* a2 = &to2[(t * b + c) * kWide];
                                const double s1 = size1[t * b + m], s2 = size2[t * b + c];
                                for (size_t s = 0; s < kWide; ++s) {
                                    a1[s] += strengths[s] * s2;
                                    a2[s] += strengths[s] * s1;
                                }
                            }
                        }
                    }
                }
                for (size_t t = 0; t < t_count; ++t) {
                    double* into = &parts[(static_cast<size_t>(task) * t_count + t) * kWide];
                    const double* n1 = occupations + (t * points + q1) * b;
                    const double* n2 = occupations + (t * points + q2) * b;
                    std::copy(all, all + kWide, into);
                    for (size_t m = 0; m < b; ++m) {
                        for (size_t s = 0; s < kWide; ++s) {
                            into[s] += n1[m] * first[m * kWide + s] + n2[m] * second[m * kWide + s];
                        }
                    }
                    for (size_t s = 0; s < wide; ++s) {
                        const double w0 = levels[l0 + s];
                        into[s] = w0 > in.live ? into[s] * times[k] / w0 : 0.0;
                        if (whole == nullptr || !(w0 > in.live)) {
                            continue;
                        }
                        const size_t row = ((k * t_count + t) * b + l0 + s) * b;
                        for (size_t m = 0; m < b; ++m) {
                            out.second[row + m] = to1[(t * b + m) * kWide + s] / w0;
                            out.third[row + m] = to2[(t * b + m) * kWide + s] / w0;
                        }
                    }
                }
            }
        },
        control);
    for (size_t task = 0; task < tasks; ++task) {
        const size_t l0 = task % blocks * kWide, wide = std::min(kWide, b - l0);
        for (size_t t = 0; t < t_count; ++t) {
            for (size_t s = 0; s < wide; ++s) {
                out.rates[t * b + l0 + s] += parts[(task * t_count + t) * kWide + s];
            }
        }
    }
    return out;
}

std::vector<double> three_phonon_spectrum(const SpectrumPairs& in, const CubicBonds& bonds,
                                          const double* folded, const TetrahedronStar* star,
                                          double same, double width, double step,
                                          std::int64_t count, const double* levels,
                                          std::int64_t own, const double* thermal,
                                          std::int64_t temperatures, double degenerate,
                                          const Control& control) {
    const auto b = static_cast<size_t>(in.modes);
    const auto pairs = static_cast<size_t>(in.count);
    const auto t_count = static_cast<size_t>(temperatures);
    // the frequencies of the grid and, behind them, the levels
    const auto grid = static_cast<size_t>(count);
    const size_t f_count = grid + static_cast<size_t>(own);
    const size_t blocks = blocks_of(b);
    const auto total = static_cast<size_t>(bonds.pair_offsets[bonds.atoms * bonds.atoms]);
    const Phases phases(bonds.counts);
    std::vector<std::int64_t> steps(3 * total);
    for (size_t bond = 0; bond < total; ++bond) {
        phases.steps(bonds.steps + 3 * bond, &steps[3 * bond]);
    }
    // the frequencies around q' and q'', for the tetrahedra
    PhononTriplets one{}, two{};
    one.frequencies = in.second_frequencies;
    two.frequencies = in.third_frequencies;
    one.modes = two.modes = in.modes;
    const size_t points = star == nullptr ? 1 : static_cast<size_t>(star->points);
    const double scale =
        star == nullptr
            ? 1.0 / (width * std::sqrt(2.0 * kPi))
            : 4.0 / std::accumulate(star->times, star->times + star->count, 0.0);
    // the pairs in groups, whose sums are kept apart and added in order, so
    // that the result does not depend on the number of threads; as many as
    // take about half a gigabyte
    const size_t size = t_count * blocks * f_count * kWide;
    const size_t groups = std::min(pairs, std::clamp<size_t>((size_t{1} << 26) / size, 16, 256));
    std::vector<std::vector<double>> sums(groups);
    parallel_for(
        static_cast<std::int64_t>(groups), 1,
        [&](std::int64_t begin, std::int64_t end) {
            std::vector<Complex> phase(total);
            std::vector<double> tensor(b * b * kBlock), half(b * kBlock);
            std::vector<double> strengths(b * b * kWide);
            std::vector<double> f1(points * b), f2(points * b);
            std::vector<double> joined(f_count), parted(f_count), n1(t_count * b), n2(t_count * b);
            std::vector<size_t> runs1, runs2;
            // of each pair of modes of q' and q'': the part of the grid that its
            // sum or difference reaches and where its weights start in kept,
            // those of the sum and those of the difference in turn, first
            // for this part, then for the levels
            std::vector<size_t> low(b * b), high(b * b), start(b * b);
            std::vector<double> kept;
            // the index in the grid at or below and above a frequency
            const auto below = [&](double x) {
                return std::min(grid, static_cast<size_t>(std::max(x, 0.0) / step));
            };
            const auto above = [&](double x) {
                return std::min(grid, static_cast<size_t>(std::max(x, 0.0) / step) + 2);
            };
            // the weights of one tetrahedron, or of one Gaussian
            const auto add_tetrahedron = [&](const double* v, double factor, double* into) {
                add_corner_averages(step, grid, v, factor, same, into);
                add_corner_weights(levels, 0, f_count - grid, v, factor, same, into + grid);
            };
            const auto add_gaussian = [&](double center, double factor, double* into) {
                const auto value = [&](double x) {
                    const double z = (x - center) / width;
                    return std::abs(z) > 10.0 ? 0.0 : factor * std::exp(-0.5 * z * z);
                };
                const size_t to = above(center + 10.0 * width);
                for (size_t f = below(center - 10.0 * width); f < to; ++f) {
                    into[f] += value(static_cast<double>(f) * step);
                }
                for (size_t f = grid; f < f_count; ++f) {
                    into[f] += value(levels[f - grid]);
                }
            };
            for (std::int64_t group = begin; group < end; ++group) {
                auto& sum = sums[static_cast<size_t>(group)];
                sum.assign(size, 0.0);
                const size_t k0 = static_cast<size_t>(group) * pairs / groups;
                const size_t k1 = (static_cast<size_t>(group) + 1) * pairs / groups;
                for (size_t k = k0; k < k1; ++k) {
                    if (control.cancel != nullptr && control.cancel->cancelled()) {
                        return;
                    }
                    const double* w1 = in.second_frequencies + in.second[k] * in.modes;
                    const double* w2 = in.third_frequencies + in.third[k] * in.modes;
                    if (star == nullptr) {
                        std::copy(w1, w1 + b, f1.begin());
                        std::copy(w2, w2 + b, f2.begin());
                    } else {
                        StarFrequencies(one, *star).around(in.second[k], false, f1.data());
                        StarFrequencies(two, *star).around(in.third[k], true, f2.data());
                    }
                    for (size_t t = 0; t < t_count; ++t) {
                        for (size_t m = 0; m < b; ++m) {
                            n1[t * b + m] = 1.0 / std::expm1(thermal[t] * w1[m]);
                            n2[t * b + m] = 1.0 / std::expm1(thermal[t] * w2[m]);
                        }
                    }

                    // the weights of the levels
                    kept.clear();
                    for (size_t mn = 0; mn < b * b; ++mn) {
                        const size_t m = mn / b, n = mn % b;
                        low[mn] = high[mn] = 0;
                        if (!(w1[m] > in.live && w2[n] > in.live)) {
                            continue;
                        }
                        double most_sum = 0.0, least_sum = f1[m] + f2[n];
                        double most_part = 0.0, least_part = std::abs(f1[m] - f2[n]);
                        bool sign = false;
                        for (size_t p = 0; p < points; ++p) {
                            const double x = f1[p * b + m] + f2[p * b + n];
                            const double y = f2[p * b + n] - f1[p * b + m];
                            most_sum = std::max(most_sum, x);
                            least_sum = std::min(least_sum, x);
                            most_part = std::max(most_part, std::abs(y));
                            least_part = std::min(least_part, std::abs(y));
                            sign |= y * (f2[n] - f1[m]) <= 0.0;
                        }
                        const double reach = star == nullptr ? 10.0 * width : 0.0;
                        const size_t from =
                            below(sign ? 0.0 : std::min(least_part, least_sum) - reach);
                        const size_t to = above(std::max(most_part, most_sum) + reach);
                        for (auto* weights : {&joined, &parted}) {
                            std::fill(weights->begin() + static_cast<std::ptrdiff_t>(from),
                                      weights->begin() + static_cast<std::ptrdiff_t>(to), 0.0);
                            std::fill(weights->begin() + static_cast<std::ptrdiff_t>(grid),
                                      weights->end(), 0.0);
                        }
                        if (star == nullptr) {
                            add_gaussian(w1[m] + w2[n], scale, joined.data());
                            add_gaussian(w2[n] - w1[m], scale, parted.data());
                            add_gaussian(w1[m] - w2[n], -scale, parted.data());
                        } else {
                            for (std::int64_t t = 0; t < star->count; ++t) {
                                double x[4], y[4], z[4];
                                for (size_t c = 0; c < 4; ++c) {
                                    const auto at =
                                        static_cast<size_t>(
                                            star->corners[4 * t + static_cast<std::int64_t>(c)]) *
                                        b;
                                    x[c] = f1[at + m] + f2[at + n];
                                    y[c] = f2[at + n] - f1[at + m];
                                    z[c] = -y[c];
                                }
                                const double factor = scale * star->times[t];
                                add_tetrahedron(x, factor, joined.data());
                                add_tetrahedron(y, factor, parted.data());
                                add_tetrahedron(z, -factor, parted.data());
                            }
                        }
                        low[mn] = from;
                        high[mn] = to;
                        start[mn] = kept.size();
                        for (size_t f = from; f < f_count; f = f + 1 == to ? grid : f + 1) {
                            kept.push_back(joined[f]);
                            kept.push_back(parted[f]);
                        }
                    }

                    std::int64_t g[3];
                    point_of(in.second[k], bonds.counts, g);
                    for (size_t bond = 0; bond < total; ++bond) {
                        phase[bond] = phases.at(g, &steps[3 * bond]);
                    }
                    runs_of(w1, b, degenerate, runs1);
                    runs_of(w2, b, degenerate, runs2);
                    const auto* e1 = reinterpret_cast<const double*>(in.second_vectors + k * b * b);
                    const auto* e2 = reinterpret_cast<const double*>(in.third_vectors + k * b * b);
                    for (size_t block = 0; block < blocks; ++block) {
                        sum_bonds(bonds, folded + block * total * 9 * kBlock, phase.data(),
                                  tensor.data());
                        for (size_t m = 0; m < b; ++m) {
                            for (size_t c = 0; c < b; ++c) {
                                add_blocks(b, e1 + 2 * m * b, &tensor[c * b * kBlock],
                                           &half[c * kBlock]);
                            }
                            for (size_t n = 0; n < b; ++n) {
                                double* into = &strengths[(m * b + n) * kWide];
                                if (!(w1[m] > in.live && w2[n] > in.live)) {
                                    std::fill(into, into + kWide, 0.0);
                                    continue;
                                }
                                double phi[kBlock];
                                add_blocks(b, e2 + 2 * n * b, half.data(), phi);
                                const double over = in.times[k] / (w1[m] * w2[n]);
                                for (size_t s = 0; s < kWide; ++s) {
                                    into[s] =
                                        (phi[s] * phi[s] + phi[kWide + s] * phi[kWide + s]) * over;
                                }
                            }
                        }
                        // the modes of one frequency share their strength
                        average(runs1, runs2, b, strengths.data());
                        for (size_t t = 0; t < t_count; ++t) {
                            double* out = &sum[(t * blocks + block) * f_count * kWide];
                            for (size_t mn = 0; mn < b * b; ++mn) {
                                const double a1 = n1[t * b + mn / b], a2 = n2[t * b + mn % b];
                                const double* from = &strengths[mn * kWide];
                                const double* weight = kept.data() + start[mn];
                                const auto add = [&](size_t f) {
                                    const double w =
                                        (a1 + a2 + 1.0) * weight[0] + (a1 - a2) * weight[1];
                                    for (size_t s = 0; s < kWide; ++s) {
                                        out[f * kWide + s] += w * from[s];
                                    }
                                    weight += 2;
                                };
                                if (high[mn] == 0) {
                                    continue;  // a mode that does not scatter
                                }
                                for (size_t f = low[mn]; f < high[mn]; ++f) {
                                    add(f);
                                }
                                for (size_t f = grid; f < f_count; ++f) {
                                    add(f);
                                }
                            }
                        }
                    }
                }
            }
        },
        control);
    if (control.cancel != nullptr && control.cancel->cancelled()) {
        throw Cancelled();
    }
    std::vector<double> out(t_count * b * f_count, 0.0);
    for (const auto& sum : sums) {
        for (size_t t = 0; t < t_count; ++t) {
            for (size_t l = 0; l < b; ++l) {
                const double* from = &sum[(t * blocks + l / kWide) * f_count * kWide + l % kWide];
                double* into = &out[(t * b + l) * f_count];
                for (size_t f = 0; f < f_count; ++f) {
                    into[f] += from[f * kWide];
                }
            }
        }
    }
    return out;
}

}  // namespace mdapy::analysis
