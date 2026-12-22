// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "analysis/wave_modes.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <vector>

namespace mdapy::analysis {
namespace {

constexpr double kTwoPi = 6.283185307179586476925;
// the atoms whose phases are held at once, few enough for the cache
constexpr std::int64_t kBlock = 256;
// a frame is summed in at most so many parts of whole blocks, one after the
// other in the end, whatever the number of threads
constexpr std::int64_t kParts = 16;
constexpr std::int64_t kLeast = 16;  // blocks of a part, at least
constexpr int kLanes = 4;            // partial sums the processor adds at once

// a sum over [first, last) of p[i] w[i], or of p[i] alone without w
inline double dot(const double* p, const double* w, std::int64_t first, std::int64_t last) {
    double sum[kLanes] = {0.0, 0.0, 0.0, 0.0};
    std::int64_t i = first;
    if (w == nullptr) {
        for (; i + kLanes <= last; i += kLanes) {
            for (int u = 0; u < kLanes; ++u) {
                sum[u] += p[i + u];
            }
        }
        for (; i < last; ++i) {
            sum[0] += p[i];
        }
    } else {
        for (; i + kLanes <= last; i += kLanes) {
            for (int u = 0; u < kLanes; ++u) {
                sum[u] += p[i + u] * w[i + u];
            }
        }
        for (; i < last; ++i) {
            sum[0] += p[i] * w[i];
        }
    }
    return (sum[0] + sum[1]) + (sum[2] + sum[3]);
}

}  // namespace

void wave_modes(const double* fractional, std::int64_t frames, std::int64_t n,
                const std::int32_t* type, int types, const std::int32_t* hkl, std::int64_t count,
                const double* strengths, int given, bool density, double* values,
                const Control& control) {
    const int own = density ? 1 : 0;
    const std::int64_t all = own + given;
    const std::int64_t size = 2 * count * types * all;  // doubles of a frame
    std::fill(values, values + frames * size, 0.0);
    if (n == 0 || size == 0 || frames == 0) {
        return;
    }
    std::int64_t reach[3] = {0, 0, 0};
    for (std::int64_t v = 0; v < count; ++v) {
        for (int d = 0; d < 3; ++d) {
            reach[d] = std::max<std::int64_t>(reach[d], std::abs(hkl[3 * v + d]));
        }
    }
    // the atoms by type, those of a type in their order
    std::vector<std::int64_t> order(static_cast<std::size_t>(n));
    {
        std::vector<std::int64_t> next(static_cast<std::size_t>(types) + 1, 0);
        for (std::int64_t i = 0; i < n; ++i) {
            ++next[static_cast<std::size_t>(type[i]) + 1];
        }
        for (std::size_t t = 0; t < static_cast<std::size_t>(types); ++t) {
            next[t + 1] += next[t];
        }
        for (std::int64_t i = 0; i < n; ++i) {
            order[static_cast<std::size_t>(next[static_cast<std::size_t>(type[i])]++)] = i;
        }
    }
    const std::int64_t blocks = (n + kBlock - 1) / kBlock;
    const std::int64_t length = std::max(kLeast, (blocks + kParts - 1) / kParts);
    const std::int64_t parts = (blocks + length - 1) / length;
    // the sums of the parts of a frame after the first, added in order
    std::vector<double> extra(static_cast<std::size_t>(frames * (parts - 1) * size), 0.0);
    const auto into = [&](std::int64_t frame, std::int64_t part) {
        return part == 0 ? values + frame * size
                         : extra.data() + (frame * (parts - 1) + part - 1) * size;
    };
    const std::int64_t row = reach[0] + reach[1] + reach[2] + 3;
    const std::int64_t start[3] = {0, reach[0] + 1, reach[0] + reach[1] + 2};
    parallel_for(
        frames * parts, 1,
        [&](std::int64_t begin, std::int64_t end) {
            // the phases exp(-2 pi i h f_d) of the atoms of a block for h from 0,
            // side by side for each h
            std::vector<double> re(static_cast<std::size_t>(row * kBlock));
            std::vector<double> im(static_cast<std::size_t>(row * kBlock));
            std::vector<double> weight(static_cast<std::size_t>(given * kBlock));
            double pr[kBlock], pi[kBlock];
            for (std::int64_t task = begin; task < end; ++task) {
                const std::int64_t frame = task / parts;
                const std::int64_t part = task % parts;
                const double* x = fractional + frame * n * 3;
                const double* w = strengths + (given > 0 ? frame * n * given : 0);
                double* out = into(frame, part);
                const std::int64_t stop = std::min(n, (part + 1) * length * kBlock);
                for (std::int64_t first = part * length * kBlock; first < stop; first += kBlock) {
                    const std::int64_t held = std::min(kBlock, stop - first);
                    for (std::int64_t a = 0; a < held; ++a) {
                        const std::int64_t atom = order[static_cast<std::size_t>(first + a)];
                        for (int d = 0; d < 3; ++d) {
                            // h (f - floor(f)) differs from h f by whole turns
                            const double f = x[3 * atom + d] - std::floor(x[3 * atom + d]);
                            const double turn = -kTwoPi * f;
                            const auto at = static_cast<std::size_t>(start[d] * kBlock + a);
                            re[at] = 1.0;
                            im[at] = 0.0;
                            if (reach[d] > 0) {
                                re[at + kBlock] = std::cos(turn);
                                im[at + kBlock] = std::sin(turn);
                            }
                        }
                        for (int s = 0; s < given; ++s) {
                            weight[static_cast<std::size_t>(s * kBlock + a)] = w[atom * given + s];
                        }
                    }
                    for (int d = 0; d < 3; ++d) {
                        // the phase of h from those of its halves, whose errors
                        // grow with the logarithm of h only
                        for (std::int64_t h = 2; h <= reach[d]; ++h) {
                            double* r = re.data() + (start[d] + h) * kBlock;
                            double* i = im.data() + (start[d] + h) * kBlock;
                            const double* r0 = re.data() + (start[d] + h / 2) * kBlock;
                            const double* i0 = im.data() + (start[d] + h / 2) * kBlock;
                            const double* r1 = re.data() + (start[d] + h - h / 2) * kBlock;
                            const double* i1 = im.data() + (start[d] + h - h / 2) * kBlock;
                            for (std::int64_t a = 0; a < held; ++a) {
                                r[a] = r0[a] * r1[a] - i0[a] * i1[a];
                                i[a] = r0[a] * i1[a] + i0[a] * r1[a];
                            }
                        }
                    }
                    for (std::int64_t v = 0; v < count; ++v) {
                        const double* r[3];
                        const double* i[3];
                        double sign[3];
                        for (int d = 0; d < 3; ++d) {
                            const std::int64_t h = hkl[3 * v + d];
                            r[d] = re.data() + (start[d] + std::abs(h)) * kBlock;
                            i[d] = im.data() + (start[d] + std::abs(h)) * kBlock;
                            sign[d] = h < 0 ? -1.0 : 1.0;
                        }
                        for (std::int64_t a = 0; a < held; ++a) {
                            const double ia = sign[0] * i[0][a];
                            const double ib = sign[1] * i[1][a];
                            const double ic = sign[2] * i[2][a];
                            const double qr = r[0][a] * r[1][a] - ia * ib;
                            const double qi = r[0][a] * ib + ia * r[1][a];
                            pr[a] = qr * r[2][a] - qi * ic;
                            pi[a] = qr * ic + qi * r[2][a];
                        }
                        for (std::int64_t a = 0; a < held;) {
                            // the atoms of one type
                            const std::int32_t t = type[order[static_cast<std::size_t>(first + a)]];
                            std::int64_t last = a + 1;
                            if (type[order[static_cast<std::size_t>(first + held - 1)]] == t) {
                                last = held;
                            } else {
                                while (type[order[static_cast<std::size_t>(first + last)]] == t) {
                                    ++last;
                                }
                            }
                            double* sum = out + 2 * (v * types + t) * all;
                            if (density) {
                                sum[0] += dot(pr, nullptr, a, last);
                                sum[1] += dot(pi, nullptr, a, last);
                            }
                            for (int s = 0; s < given; ++s) {
                                const double* ws = weight.data() + s * kBlock;
                                sum[2 * (own + s)] += dot(pr, ws, a, last);
                                sum[2 * (own + s) + 1] += dot(pi, ws, a, last);
                            }
                            a = last;
                        }
                    }
                }
            }
        },
        control);
    for (std::int64_t frame = 0; frame < frames; ++frame) {
        for (std::int64_t part = 1; part < parts; ++part) {
            const double* from = into(frame, part);
            double* to = values + frame * size;
            for (std::int64_t k = 0; k < size; ++k) {
                to[k] += from[k];
            }
        }
    }
}

}  // namespace mdapy::analysis
