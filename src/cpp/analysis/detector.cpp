// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "analysis/detector.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <limits>
#include <memory>

namespace mdapy::analysis {
namespace {

constexpr double kFourPi = 12.566370614359172953851;

// Calls visit(pixel, weight of the ray, polarization factor and weight of the
// direction, d = n - e) for each point of each pixel and direction of the beam.
template <class Visit>
void each_ray(const DetectorPlan& p, std::int64_t pixel, Visit visit) {
    const int ix = static_cast<int>(pixel % p.nx), iy = static_cast<int>(pixel / p.nx);
    for (int iv = 0; iv < p.nv; ++iv) {
        for (int iu = 0; iu < p.nu; ++iu) {
            const DetectorRay ray = detector_ray(p, ix, iy, iu, iv);
            for (int ie = 0; ie < p.ne; ++ie) {
                double d[3];
                const double factor = detector_turn(p, ray, ie, d);
                visit(ray.weight * factor * p.we[ie], d);
            }
        }
    }
}

std::int64_t pixels(const DetectorPlan& p) { return static_cast<std::int64_t>(p.nx) * p.ny; }

}  // namespace

void detector_span(const DetectorPlan& p, double* span, const Control& control) {
    using Span = std::array<double, 7>;
    constexpr double kFar = std::numeric_limits<double>::infinity();
    const Span result = parallel_reduce(
        pixels(p), 4096, Span{kFar, kFar, kFar, -kFar, -kFar, -kFar, 0.0},
        [&](std::int64_t begin, std::int64_t end) {
            Span s{kFar, kFar, kFar, -kFar, -kFar, -kFar, 0.0};
            for (std::int64_t i = begin; i < end; ++i) {
                const double least = p.k[p.begin[p.group[i]]], most = p.k[p.begin[p.group[i] + 1] - 1];
                each_ray(p, i, [&](double, const double* d) {
                    for (std::size_t a = 0; a < 3; ++a) {
                        s[a] = std::min(s[a], std::min(least * d[a], most * d[a]));
                        s[3 + a] = std::max(s[3 + a], std::max(least * d[a], most * d[a]));
                    }
                    s[6] = std::max(s[6], most * std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]));
                });
            }
            return s;
        },
        [](Span a, const Span& b) {
            for (std::size_t i = 0; i < 3; ++i) {
                a[i] = std::min(a[i], b[i]);
                a[3 + i] = std::max(a[3 + i], b[3 + i]);
            }
            a[6] = std::max(a[6], b[6]);
            return a;
        },
        control);
    std::copy(result.begin(), result.end(), span);
}

void detector_mark(const DetectorPlan& p, const DetectorTiles& t, std::uint8_t* marks, const Control& control) {
    const std::int64_t count = t.count[0] * t.count[1] * t.count[2];
    const auto seen = std::make_unique<std::atomic<std::uint8_t>[]>(static_cast<std::size_t>(count));
    for (std::int64_t i = 0; i < count; ++i) seen[static_cast<std::size_t>(i)].store(0);
    parallel_for(
        pixels(p), 4096,
        [&](std::int64_t begin, std::int64_t end) {
            std::int64_t last = -1;
            for (std::int64_t i = begin; i < end; ++i) {
                const std::int64_t from = p.begin[p.group[i]], to = p.begin[p.group[i] + 1];
                each_ray(p, i, [&](double, const double* d) {
                    for (std::int64_t ik = from; ik < to; ++ik) {
                        std::int64_t at = 0;
                        for (int a = 0; a < 3; ++a) {
                            at = at * t.count[a] + detector_tile_of(t, a, p.k[ik] * d[a] * t.scale[a]);
                        }
                        if (at != last) {
                            seen[static_cast<std::size_t>(at)].store(1, std::memory_order_relaxed);
                            last = at;
                        }
                    }
                });
            }
        },
        control);
    for (std::int64_t i = 0; i < count; ++i) marks[i] = seen[static_cast<std::size_t>(i)].load();
}

void detector_gather(const DetectorPlan& p, const DetectorTiles& t, const DetectorModes& modes,
                     const double* cubes, double* intensity, const Control& control) {
    if (modes.width < 2 || modes.width > kDetectorWidth) {
        throw InvalidInput("the width of the kernel must be from 2 to 16 points");
    }
    struct Wave {
        double x, y;
    };
    const Wave* waves = reinterpret_cast<const Wave*>(cubes);
    parallel_for(
        pixels(p), 256,
        [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t i = begin; i < end; ++i) {
                const int ix = static_cast<int>(i % p.nx), iy = static_cast<int>(i / p.nx);
                intensity[i] += modes.width == 7 ? detector_pixel<double, 7>(p, t, modes, ix, iy, waves)
                                                 : detector_pixel<double, 0>(p, t, modes, ix, iy, waves);
            }
        },
        control);
}

void detector_direct(const DetectorPlan& p, const double* positions, const double* strength,
                     const std::int64_t* first, double* intensity, const Control& control) {
    parallel_for(
        pixels(p), 1,
        [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t i = begin; i < end; ++i) {
                double sum = 0.0;
                each_ray(p, i, [&](double share, const double* d) {
                    for (std::int64_t ik = p.begin[p.group[i]]; ik < p.begin[p.group[i] + 1]; ++ik) {
                        const double q[3] = {p.k[ik] * d[0], p.k[ik] * d[1], p.k[ik] * d[2]};
                        const double s2 = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]) / (kFourPi * kFourPi);
                        double re = 0.0, im = 0.0;
                        for (int type = 0; type < p.types; ++type) {
                            double are = 0.0, aim = 0.0;
                            for (std::int64_t j = first[type]; j < first[type + 1]; ++j) {
                                const double* x = positions + 3 * j;
                                const double phase = q[0] * x[0] + q[1] * x[1] + q[2] * x[2];
                                are += strength[j] * std::cos(phase);
                                aim -= strength[j] * std::sin(phase);
                            }
                            detector_add(p.form + kDetectorForm * type, s2, are, aim, re, im);
                        }
                        sum += share * p.wk[ik] * (re * re + im * im);
                    }
                });
                intensity[i] += sum;
            }
        },
        control);
}

}  // namespace mdapy::analysis
