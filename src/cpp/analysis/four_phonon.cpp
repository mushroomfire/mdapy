// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "analysis/four_phonon.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>

#include "analysis/phonon_blocks.h"

namespace mdapy::analysis {

namespace {

using namespace phonon_blocks;

// The most quadruplets of one q1 in a task, for which the constants are folded
// once.
constexpr size_t kTask = 512;

// exp(x) for x from -700 to 0, to a few units in the last place, without
// branches, so that loops over it run on vector units.
inline double exp_below_zero(double x) {
    constexpr double kShift = 6755399441055744.0;  // 1.5 2^52: rounds to integers
    const double shifted = x * 1.4426950408889634 + kShift;
    const double whole = shifted - kShift;
    const double r = (x - whole * 0.693147180369123816490) - whole * 1.90821492927058770002e-10;
    double sum = 1.0 / 39916800.0;
    sum = sum * r + 1.0 / 3628800.0;
    sum = sum * r + 1.0 / 362880.0;
    sum = sum * r + 1.0 / 40320.0;
    sum = sum * r + 1.0 / 5040.0;
    sum = sum * r + 1.0 / 720.0;
    sum = sum * r + 1.0 / 120.0;
    sum = sum * r + 1.0 / 24.0;
    sum = sum * r + 1.0 / 6.0;
    sum = sum * r + 0.5;
    sum = sum * r + 1.0;
    sum = sum * r + 1.0;
    std::uint64_t power, bits;
    std::memcpy(&power, &shifted, sizeof(power));
    std::memcpy(&bits, &sum, sizeof(bits));
    bits += power << 52;
    std::memcpy(&sum, &bits, sizeof(sum));
    return sum;
}

// Gaussians at apart of the squared widths squares, and so many, over the root
// of 2 pi, zero beyond kReach widths. Whether any is not zero.
constexpr size_t kMany = 8 * kWide;
constexpr double kFar = 1e100;

bool gaussians(const double* apart, const double* squares, double* out) {
    // those within reach first, as most are not
    double x[kMany], width[kMany];
    size_t at[kMany];
    size_t near = 0;
    for (size_t i = 0; i < kMany; ++i) {
        x[near] = apart[i] * apart[i];
        width[near] = squares[i];
        at[near] = i;
        near += x[near] < kReach * kReach * width[near] ? 1 : 0;
    }
    if (near == 0) {
        return false;
    }
    for (size_t i = 0; i < near; ++i) {
        const double over = 1.0 / width[i];
        x[i] = 0.3989422804014327 * std::sqrt(over) * exp_below_zero(-0.5 * x[i] * over);
    }
    std::fill(out, out + kMany, 0.0);
    for (size_t i = 0; i < near; ++i) {
        out[at[i]] = x[i];
    }
    return true;
}

// The modes l of q and m of q1 of each of a block of kWide pairs (l, m), l
// slower, pairs beyond the last of no weight.
struct Lanes {
    double w0[kWide], w1[kWide], live[kWide];
    double change[4][kWide];
};

// The factors of the occupations, (b x b x 4 x kWide) by the modes of q2 and
// q3: with M = n + 1/2, of 2 M1 M2 M3, M1 / 2, M2 / 2 and M3 / 2; active (b x b),
// where any is not zero. forward: whether q1, q2, q3 are q.
bool weigh(const QuarticMesh& mesh, size_t b, const Lanes& in, const double* w2, const double* w3,
           const double* change2, const double* change3, const bool* forward, double* factors,
           char* active) {
    const double third = 4.0 / 3.0;
    const double least = mesh.sigma * mesh.sigma;
    const bool any_forward = forward[0] || forward[1] || forward[2];
    bool any = false;
    for (size_t n = 0; n < b; ++n) {
        for (size_t p = 0; p < b; ++p) {
            active[n * b + p] = 0;
            const double a = w2[n], c = w3[p];
            if (!(a > mesh.live) || !(c > mesh.live)) {
                continue;
            }
            double squares[8][kWide];
            if (mesh.changes == nullptr) {
                std::fill(&squares[0][0], &squares[0][0] + kMany, least);
            } else {
                const double* g2 = change2 + 4 * n;
                const double* g3 = change3 + 4 * p;
                const double both = g2[0] * g3[0] + g2[1] * g3[1] + g2[2] * g3[2];
                const double length = g2[3] + g3[3];
                for (size_t s = 0; s < kWide; ++s) {
                    const double x = in.change[0][s], y = in.change[1][s], z = in.change[2][s];
                    const double with2 = x * g2[0] + y * g2[1] + z * g2[2];
                    const double with3 = x * g3[0] + y * g3[1] + z * g3[2];
                    const double all = in.change[3][s] + length;
                    squares[0][s] = all - with2 - with3 - both;
                    squares[1][s] = all + with2 + with3 - both;
                    squares[2][s] = all + with2 - with3 + both;
                    squares[3][s] = all - with2 + with3 + both;
                }
                for (size_t k = 0; k < 4; ++k) {
                    for (size_t s = 0; s < kWide; ++s) {
                        // rounding may take what is zero below it
                        const double square = squares[k][s] > 0.0 ? squares[k][s] : 0.0;
                        squares[k][s] = squares[k + 4][s] = least + third * square;
                    }
                }
            }
            // all emitted; 1, 2 or 3 absorbed and the other two emitted; and
            // from 5 on the reverse
            double apart[8][kWide], found[8][kWide];
            for (size_t s = 0; s < kWide; ++s) {
                const double w0 = in.w0[s], w1 = in.w1[s];
                apart[0][s] = w0 - w1 - a - c;
                apart[4][s] = kFar;  // not all absorbed
                apart[1][s] = w0 + w1 - a - c;
                apart[2][s] = w0 - w1 + a - c;
                apart[3][s] = w0 - w1 - a + c;
                apart[5][s] = w0 - w1 + a + c;
                apart[6][s] = w0 + w1 - a + c;
                apart[7][s] = w0 + w1 + a - c;
            }
            if (!gaussians(&apart[0][0], &squares[0][0], &found[0][0])) {
                continue;
            }
            if (any_forward) {
                const auto near = [&](double x, double y) { return std::abs(x - y) < mesh.same; };
                for (size_t s = 0; s < kWide; ++s) {
                    // a phonon absorbed, and it and the one of q emitted
                    const double w0 = in.w0[s], w1 = in.w1[s];
                    const bool first = forward[0] && near(w1, w0) && near(a, c);
                    const bool second = forward[1] && near(a, w0) && near(c, w1);
                    const bool last = forward[2] && near(c, w0) && near(a, w1);
                    found[1][s] = second || last ? 0.0 : found[1][s];
                    found[2][s] = first || last ? 0.0 : found[2][s];
                    found[3][s] = first || second ? 0.0 : found[3][s];
                }
            }
            double* out = factors + (n * b + p) * 4 * kWide;
            double sum = 0.0;
            for (size_t s = 0; s < kWide; ++s) {
                const double d0 = in.live[s] * found[0][s];
                const double d1 = in.live[s] * (found[1][s] + found[5][s]);
                const double d2 = in.live[s] * (found[2][s] + found[6][s]);
                const double d3 = in.live[s] * (found[3][s] + found[7][s]);
                sum += d0 + d1 + d2 + d3;
                out[s] = 2.0 * (d0 + d1 + d2 + d3);
                out[kWide + s] = 0.5 * (d0 + d1 - d2 - d3);
                out[2 * kWide + s] = 0.5 * (d0 - d1 + d2 - d3);
                out[3 * kWide + s] = 0.5 * (d0 - d1 - d2 + d3);
            }
            active[n * b + p] = static_cast<char>(sum > 0.0);
            any |= sum > 0.0;
        }
    }
    return any;
}

}  // namespace

PhononQuadruplets phonon_quadruplets(const std::int64_t* counts, std::int64_t q,
                                     const std::int64_t* images, std::int64_t operations,
                                     const std::int64_t* firsts, std::int64_t count,
                                     const Control& control) {
    const std::int64_t points = counts[0] * counts[1] * counts[2];
    std::vector<std::int64_t> least(images, images + points);
    for (std::int64_t g = 1; g < operations; ++g) {
        for (std::int64_t k = 0; k < points; ++k) {
            least[static_cast<size_t>(k)] =
                std::min(least[static_cast<size_t>(k)], images[g * points + k]);
        }
    }
    std::int64_t here[3];
    point_of(q, counts, here);
    std::vector<PhononQuadruplets> parts(static_cast<size_t>(count));
    parallel_for(
        count, 1,
        [&](std::int64_t begin, std::int64_t end) {
            std::vector<std::int64_t> keeping, thirds[3];
            for (std::int64_t i = begin; i < end; ++i) {
                PhononQuadruplets& part = parts[static_cast<size_t>(i)];
                const std::int64_t q1 = firsts[i];
                keeping.clear();
                for (std::int64_t g = 0; g < operations; ++g) {
                    if (images[g * points + q1] == q1) {
                        keeping.push_back(g);
                    }
                }
                // the part of the index of q3 by each component of q2
                std::int64_t g1[3];
                point_of(q1, counts, g1);
                std::int64_t stride = points;
                for (size_t d = 0; d < 3; ++d) {
                    stride /= counts[d];
                    thirds[d].resize(static_cast<size_t>(counts[d]));
                    for (std::int64_t x = 0; x < counts[d]; ++x) {
                        const std::int64_t y = (here[d] - g1[d] - x) % counts[d];
                        thirds[d][static_cast<size_t>(x)] = (y < 0 ? y + counts[d] : y) * stride;
                    }
                }
                std::int64_t rest = 0, g2 = g1[2];
                for (std::int64_t q2 = q1; q2 < points; ++q2, ++g2) {
                    if (q2 == q1 || g2 == counts[2]) {
                        const std::int64_t row = q2 / counts[2];
                        rest = thirds[0][static_cast<size_t>(row / counts[1])] +
                               thirds[1][static_cast<size_t>(row % counts[1])];
                        g2 = q2 == q1 ? g2 : 0;
                    }
                    const std::int64_t q3 = rest + thirds[2][static_cast<size_t>(g2)];
                    if (q3 < q2) {
                        continue;
                    }
                    const std::int64_t r2 = least[static_cast<size_t>(q2)];
                    const std::int64_t r3 = least[static_cast<size_t>(q3)];
                    if (r2 < q1 || r3 < q1) {
                        continue;
                    }
                    // whether an image of the three comes before them, and the
                    // operations and orders that keep them
                    const std::int64_t own[3] = {q1, q2, q3};
                    std::int64_t kept = 0;
                    bool first = true;
                    const auto look = [&](std::int64_t g) {
                        const std::int64_t* image = images + g * points;
                        const std::int64_t to[3] = {image[q1], image[q2], image[q3]};
                        bool same = false;
                        for (int k = 0; k < 3 && first; ++k) {
                            if (to[k] != own[0]) {
                                continue;
                            }
                            const std::int64_t x = to[(k + 1) % 3], y = to[(k + 2) % 3];
                            const std::int64_t low = std::min(x, y), high = std::max(x, y);
                            first = low > q2 || (low == q2 && high >= q3);
                            same |= low == q2 && high == q3;
                        }
                        kept += same ? 1 : 0;
                    };
                    if (r2 == q1 || r3 == q1) {
                        for (std::int64_t g = 0; g < operations && first; ++g) {
                            look(g);
                        }
                    } else {
                        for (size_t g = 0; g < keeping.size() && first; ++g) {
                            look(keeping[g]);
                        }
                    }
                    if (!first) {
                        continue;
                    }
                    const std::int64_t orders =
                        q1 == q2 && q2 == q3 ? 1 : (q1 == q2 || q2 == q3 ? 3 : 6);
                    for (const std::int64_t k : own) {
                        part.points.push_back(static_cast<std::int32_t>(k));
                    }
                    part.times.push_back(static_cast<std::int32_t>(orders * operations / kept));
                }
            }
        },
        control);
    PhononQuadruplets out;
    size_t all = 0;
    for (const PhononQuadruplets& part : parts) {
        all += part.times.size();
    }
    out.points.reserve(3 * all);
    out.times.reserve(all);
    for (const PhononQuadruplets& part : parts) {
        out.points.insert(out.points.end(), part.points.begin(), part.points.end());
        out.times.insert(out.times.end(), part.times.begin(), part.times.end());
    }
    return out;
}

std::vector<double> fold_quartic(const CubicBonds& bonds, const QuarticTerms& terms, std::int64_t q,
                                 const Complex* vectors, const Control& control) {
    const auto b = static_cast<size_t>(3 * bonds.atoms);
    const std::int64_t triples = terms.bond_offsets[bonds.pair_offsets[bonds.atoms * bonds.atoms]];
    const Phases phases(bonds.counts);
    std::int64_t g[3];
    point_of(q, bonds.counts, g);
    std::vector<double> out(b * static_cast<size_t>(triples) * 54);
    auto* folded = reinterpret_cast<Complex*>(out.data());
    parallel_for(
        triples, grain_of(static_cast<size_t>(triples)),
        [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t triple = begin; triple < end; ++triple) {
                std::int64_t set = terms.set_offsets[triple];
                while (set < terms.set_offsets[triple + 1]) {
                    // the sets of one atom of the cell of q
                    const std::int64_t atom = terms.atoms[set];
                    Complex sum[81] = {};
                    for (; set < terms.set_offsets[triple + 1] && terms.atoms[set] == atom;
                         ++set) {
                        std::int64_t steps[3];
                        phases.steps(terms.cells + 3 * set, steps);
                        const Complex phase = phases.at(g, steps);
                        for (size_t i = 0; i < 81; ++i) {
                            sum[i] += phase * terms.values[81 * static_cast<size_t>(set) + i];
                        }
                    }
                    for (size_t l = 0; l < b; ++l) {
                        const Complex* e = vectors + l * b + 3 * atom;
                        Complex* into = &folded[(l * static_cast<size_t>(triples) +
                                              static_cast<size_t>(triple)) *
                                             27];
                        for (size_t i = 0; i < 27; ++i) {
                            // the axes of d, c and b, of b the fastest
                            const size_t at = (i % 3 * 3 + i / 3 % 3) * 3 + i / 9;
                            for (size_t alpha = 0; alpha < 3; ++alpha) {
                                into[i] += std::conj(e[alpha]) * sum[27 * alpha + at];
                            }
                        }
                    }
                }
            }
        },
        control);
    return out;
}

std::vector<double> four_phonon_rates(const QuarticMesh& mesh, const CubicBonds& bonds,
                                      const QuarticTerms& terms, std::int64_t q,
                                      const Complex* folded, const std::int32_t* quadruplets,
                                      const std::int32_t* times, std::int64_t count,
                                      const Control& control) {
    const auto n = static_cast<size_t>(bonds.atoms);
    const size_t b = 3 * n, pairs = b * b;
    const size_t blocks = blocks_of(pairs);
    const auto t_count = static_cast<size_t>(mesh.temperatures);
    const auto points =
        static_cast<size_t>(bonds.counts[0] * bonds.counts[1] * bonds.counts[2]);
    const auto total = static_cast<size_t>(bonds.pair_offsets[n * n]);
    const auto triples = static_cast<size_t>(terms.bond_offsets[total]);
    const Phases phases(bonds.counts);
    std::vector<std::int64_t> bond_steps(3 * total), triple_steps(3 * triples);
    for (size_t i = 0; i < total; ++i) {
        phases.steps(bonds.steps + 3 * i, &bond_steps[3 * i]);
    }
    for (size_t i = 0; i < triples; ++i) {
        phases.steps(terms.steps + 3 * i, &triple_steps[3 * i]);
    }
    // the tasks, each of one q1; their sums are kept apart and added in order,
    // so that the result does not depend on the number of threads
    std::vector<std::int64_t> starts;
    for (std::int64_t k = 0; k < count; ++k) {
        if (k == 0 || quadruplets[3 * k] != quadruplets[3 * k - 3] ||
            k - starts.back() == static_cast<std::int64_t>(kTask)) {
            starts.push_back(k);
        }
    }
    const size_t tasks = starts.size();
    starts.push_back(count);
    std::vector<double> parts(tasks * t_count * b, 0.0);
    const double* levels = mesh.frequencies + static_cast<size_t>(q) * b;
    parallel_for(
        static_cast<std::int64_t>(tasks), 1,
        [&](std::int64_t begin, std::int64_t end) {
            std::vector<double> twice(blocks * total * 9 * kBlock);
            std::vector<Lanes> lanes(blocks);
            std::vector<Complex> phase(total);
            std::vector<double> tensor(b * b * kBlock), half(b * kBlock);
            std::vector<double> factors(b * b * 4 * kWide);
            std::vector<char> active(b * b);
            // by temperature: n + 1/2 of the modes, and sums over those of q3
            std::vector<double> m1(t_count * blocks * kWide), m2(t_count * b), m3(t_count * b);
            std::vector<double> with3(t_count * kWide), only3(t_count * kWide);
            std::vector<double> lane_sums(t_count * blocks * kWide);
            for (std::int64_t task = begin; task < end; ++task) {
                const std::int64_t from = starts[static_cast<size_t>(task)];
                const std::int64_t to = starts[static_cast<size_t>(task) + 1];
                const auto q1 = static_cast<size_t>(quadruplets[3 * from]);
                std::int64_t g[3];
                point_of(static_cast<std::int64_t>(q1), bonds.counts, g);
                const double* w1 = mesh.frequencies + q1 * b;

                // the constants with the modes of q1 too, each pair (l, m) of
                // modes a lane
                std::fill(twice.begin(), twice.end(), 0.0);
                const Complex* e1 = mesh.vectors + q1 * b * b;
                for (size_t pair = 0; pair < n * n; ++pair) {
                    const auto first = static_cast<size_t>(bonds.pair_offsets[pair]);
                    const auto last = static_cast<size_t>(bonds.pair_offsets[pair + 1]);
                    for (size_t bond = first; bond < last; ++bond) {
                        for (auto triple = static_cast<size_t>(terms.bond_offsets[bond]);
                             triple < static_cast<size_t>(terms.bond_offsets[bond + 1]);
                             ++triple) {
                            const Complex turn = phases.at(g, &triple_steps[3 * triple]);
                            const auto atom = static_cast<size_t>(3 * terms.seconds[triple]);
                            for (size_t l = 0; l < b; ++l) {
                                const Complex* values = folded + (l * triples + triple) * 27;
                                for (size_t axes = 0; axes < 9; ++axes) {
                                    const Complex x = turn * values[3 * axes];
                                    const Complex y = turn * values[3 * axes + 1];
                                    const Complex z = turn * values[3 * axes + 2];
                                    for (size_t m = 0; m < b; ++m) {
                                        const Complex* e = e1 + m * b + atom;
                                        const Complex sum = e[0] * x + e[1] * y + e[2] * z;
                                        const size_t lane = l * b + m;
                                        double* into =
                                            &twice[((lane / kWide * total + first) * 9 +
                                                    axes * (last - first) + bond - first) *
                                                       kBlock +
                                                   lane % kWide];
                                        into[0] += sum.real();
                                        into[kWide] += sum.imag();
                                    }
                                }
                            }
                        }
                    }
                }
                for (size_t lane = 0; lane < blocks * kWide; ++lane) {
                    Lanes& at = lanes[lane / kWide];
                    const size_t s = lane % kWide;
                    const size_t l = std::min(lane, pairs - 1) / b, m = std::min(lane, pairs - 1) % b;
                    at.w0[s] = levels[l];
                    at.w1[s] = w1[m];
                    at.live[s] = lane < pairs && levels[l] > mesh.live && w1[m] > mesh.live;
                    for (size_t d = 0; d < 4; ++d) {
                        at.change[d][s] =
                            mesh.changes == nullptr ? 0.0 : mesh.changes[(q1 * b + m) * 4 + d];
                    }
                    for (size_t t = 0; t < t_count; ++t) {
                        m1[t * blocks * kWide + lane] =
                            mesh.occupations[(t * points + q1) * b + m] + 0.5;
                    }
                }
                std::fill(lane_sums.begin(), lane_sums.end(), 0.0);

                for (std::int64_t k = from; k < to; ++k) {
                    const auto q2 = static_cast<size_t>(quadruplets[3 * k + 1]);
                    const auto q3 = static_cast<size_t>(quadruplets[3 * k + 2]);
                    const double* w2 = mesh.frequencies + q2 * b;
                    const double* w3 = mesh.frequencies + q3 * b;
                    const bool forward[3] = {static_cast<std::int64_t>(q1) == q,
                                             static_cast<std::int64_t>(q2) == q,
                                             static_cast<std::int64_t>(q3) == q};
                    for (size_t t = 0; t < t_count; ++t) {
                        for (size_t m = 0; m < b; ++m) {
                            m2[t * b + m] = mesh.occupations[(t * points + q2) * b + m] + 0.5;
                            m3[t * b + m] = mesh.occupations[(t * points + q3) * b + m] + 0.5;
                        }
                    }
                    point_of(static_cast<std::int64_t>(q2), bonds.counts, g);
                    for (size_t bond = 0; bond < total; ++bond) {
                        phase[bond] = phases.at(g, &bond_steps[3 * bond]);
                    }
                    const auto* e2 = reinterpret_cast<const double*>(mesh.vectors + q2 * b * b);
                    const auto* e3 = reinterpret_cast<const double*>(mesh.vectors + q3 * b * b);
                    const auto many = static_cast<double>(times[k]);
                    for (size_t block = 0; block < blocks; ++block) {
                        const Lanes& in = lanes[block];
                        const double* change2 =
                            mesh.changes == nullptr ? nullptr : mesh.changes + q2 * b * 4;
                        const double* change3 =
                            mesh.changes == nullptr ? nullptr : mesh.changes + q3 * b * 4;
                        if (!weigh(mesh, b, in, w2, w3, change2, change3, forward, factors.data(),
                                   active.data())) {
                            continue;
                        }
                        sum_bonds(bonds, phase.data(), &twice[block * total * 9 * kBlock],
                                  tensor.data());
                        double only1[kWide] = {};
                        for (size_t m = 0; m < b; ++m) {
                            const char* row = &active[m * b];
                            if (std::none_of(row, row + b, [](char x) { return x != 0; })) {
                                continue;
                            }
                            for (size_t c = 0; c < b; ++c) {
                                add_blocks(b, e2 + 2 * m * b, &tensor[c * b * kBlock],
                                           &half[c * kBlock]);
                            }
                            double only2[kWide] = {};
                            std::fill(with3.begin(), with3.end(), 0.0);
                            std::fill(only3.begin(), only3.end(), 0.0);
                            for (size_t c = 0; c < b; ++c) {
                                if (!row[c]) {
                                    continue;
                                }
                                double phi[kBlock];
                                add_blocks(b, e3 + 2 * c * b, half.data(), phi);
                                const double over = many / (w2[m] * w3[c]);
                                const double* f = &factors[(m * b + c) * 4 * kWide];
                                double all[kWide], last[kWide];
                                for (size_t s = 0; s < kWide; ++s) {
                                    const double strength =
                                        (phi[s] * phi[s] + phi[kWide + s] * phi[kWide + s]) * over;
                                    all[s] = strength * f[s];
                                    only1[s] += strength * f[kWide + s];
                                    only2[s] += strength * f[2 * kWide + s];
                                    last[s] = strength * f[3 * kWide + s];
                                }
                                for (size_t t = 0; t < t_count; ++t) {
                                    const double x = m3[t * b + c];
                                    for (size_t s = 0; s < kWide; ++s) {
                                        with3[t * kWide + s] += x * all[s];
                                        only3[t * kWide + s] += x * last[s];
                                    }
                                }
                            }
                            for (size_t t = 0; t < t_count; ++t) {
                                const double x = m2[t * b + m];
                                const double* first = &m1[(t * blocks + block) * kWide];
                                double* into = &lane_sums[(t * blocks + block) * kWide];
                                for (size_t s = 0; s < kWide; ++s) {
                                    into[s] += x * (first[s] * with3[t * kWide + s] + only2[s]) +
                                               only3[t * kWide + s];
                                }
                            }
                        }
                        for (size_t t = 0; t < t_count; ++t) {
                            const double* first = &m1[(t * blocks + block) * kWide];
                            double* into = &lane_sums[(t * blocks + block) * kWide];
                            for (size_t s = 0; s < kWide; ++s) {
                                into[s] += first[s] * only1[s];
                            }
                        }
                    }
                }
                double* out = &parts[static_cast<size_t>(task) * t_count * b];
                for (size_t t = 0; t < t_count; ++t) {
                    for (size_t lane = 0; lane < pairs; ++lane) {
                        const double x = w1[lane % b];
                        if (x > mesh.live) {
                            out[t * b + lane / b] += lane_sums[t * blocks * kWide + lane] / x;
                        }
                    }
                }
            }
        },
        control);
    std::vector<double> rates(t_count * b, 0.0);
    for (size_t i = 0; i < parts.size(); ++i) {
        rates[i % rates.size()] += parts[i];
    }
    for (size_t t = 0; t < t_count; ++t) {
        for (size_t l = 0; l < b; ++l) {
            const double occupation =
                mesh.occupations[(t * points + static_cast<size_t>(q)) * b + l];
            rates[t * b + l] *=
                levels[l] > mesh.live ? 1.0 / (levels[l] * (1.0 + 2.0 * occupation)) : 0.0;
        }
    }
    return rates;
}

}  // namespace mdapy::analysis
