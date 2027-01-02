// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "build/dislocation_loop.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <vector>

namespace mdapy::build {
namespace {

using Vector = std::array<double, 3>;

Vector at(std::span<const double> values, std::size_t i) {
    return {values[3 * i], values[3 * i + 1], values[3 * i + 2]};
}

Vector minus(const Vector& a, const Vector& b) {
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

double dot(const Vector& a, const Vector& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

Vector cross(const Vector& a, const Vector& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

// The complex number whose argument is half the solid angle of a triangle seen
// from the origin (Van Oosterom and Strackee), for the unit vectors to its corners.
std::complex<double> half_angle(const Vector& a, const Vector& b, const Vector& c) {
    return {1.0 + dot(a, b) + dot(b, c) + dot(c, a), dot(a, cross(b, c))};
}

struct Polygon {
    std::size_t first;  // of its corners
    std::size_t count;
    Vector burgers;
    Vector center;
    Vector normal;    // times the area
    double distance;  // squared, from which on it is an infinitesimal loop
};

std::vector<Polygon> prepared(const DislocationLoops& loops) {
    std::vector<Polygon> polygons(loops.offsets.size() - 1);
    for (std::size_t p = 0; p < polygons.size(); ++p) {
        Polygon& polygon = polygons[p];
        polygon.first = static_cast<std::size_t>(loops.offsets[p]);
        polygon.count = static_cast<std::size_t>(loops.offsets[p + 1]) - polygon.first;
        polygon.burgers = at(loops.burgers, p);
        // the center of area of the fan of triangles about the first corner
        const Vector start = at(loops.corners, polygon.first);
        std::vector<Vector> areas;
        Vector total{};
        for (std::size_t i = 1; i + 1 < polygon.count; ++i) {
            const Vector area = cross(minus(at(loops.corners, polygon.first + i), start),
                                      minus(at(loops.corners, polygon.first + i + 1), start));
            areas.push_back(area);
            for (std::size_t d = 0; d < 3; ++d) {
                total[d] += area[d];
            }
        }
        const double square = dot(total, total);
        polygon.center = start;
        for (std::size_t i = 0; i < areas.size(); ++i) {
            const double weight = dot(areas[i], total) / square / 3.0;
            const Vector e = minus(at(loops.corners, polygon.first + i + 1), start);
            const Vector f = minus(at(loops.corners, polygon.first + i + 2), start);
            for (std::size_t d = 0; d < 3; ++d) {
                polygon.center[d] += weight * (e[d] + f[d]);
            }
        }
        double radius = 0.0;
        for (std::size_t i = 0; i < polygon.count; ++i) {
            const Vector r = minus(at(loops.corners, polygon.first + i), polygon.center);
            radius = std::max(radius, dot(r, r));
        }
        polygon.distance = loops.far * loops.far * radius;
        for (std::size_t d = 0; d < 3; ++d) {
            polygon.normal[d] = 0.5 * total[d];
        }
    }
    return polygons;
}

// 8 pi (1 - nu) times the displacement of an infinitesimal loop at r from it.
void add_far(const Polygon& polygon, const Vector& r, double square, double nu, Vector& u) {
    const double inverse = 1.0 / (square * std::sqrt(square));
    const double br = dot(polygon.burgers, r);
    const double nr = dot(polygon.normal, r);
    const double bn = dot(polygon.burgers, polygon.normal);
    const double elastic = 1.0 - 2.0 * nu;
    const double along = 3.0 * br * nr / square - elastic * bn;
    for (std::size_t d = 0; d < 3; ++d) {
        u[d] += inverse * (along * r[d] + elastic * (br * polygon.normal[d] +
                                                     nr * polygon.burgers[d]));
    }
}

// 8 pi (1 - nu) times the displacement of a polygon at x, Barnett's formula of
// a triangle summed over the edges and the solid angle over a fan of triangles.
void add_near(const Polygon& polygon, std::span<const double> corners, const Vector& x, double nu,
              Vector& u) {
    const Vector& b = polygon.burgers;
    struct Corner {
        Vector r;  // from x
        double length;
        Vector unit;
    };
    const auto seen = [&](std::size_t i) {
        Corner corner;
        corner.r = minus(at(corners, polygon.first + i), x);
        corner.length = std::sqrt(dot(corner.r, corner.r));
        for (std::size_t d = 0; d < 3; ++d) {
            corner.unit[d] = corner.r[d] / corner.length;
        }
        return corner;
    };
    const double elastic = 1.0 - 2.0 * nu;
    const Corner start = seen(0);
    Corner last = start;
    std::complex<double> angle{1.0, 0.0};
    for (std::size_t i = 1; i <= polygon.count; ++i) {
        const Corner next = i < polygon.count ? seen(i) : start;
        const Vector edge = minus(next.r, last.r);
        const double length = std::sqrt(dot(edge, edge));
        const double sum = last.length + next.length;
        const double logarithm = std::log((sum + length) / (sum - length)) / length;
        const Vector turned = cross(b, edge);
        const double twist = dot(b, cross(last.unit, next.unit)) / (1.0 + dot(last.unit, next.unit));
        for (std::size_t d = 0; d < 3; ++d) {
            u[d] += elastic * logarithm * turned[d] - twist * (last.unit[d] + next.unit[d]);
        }
        if (i > 1 && i < polygon.count) {
            angle *= half_angle(start.unit, last.unit, next.unit);
            // a size of about one; the argument stays
            angle /= std::abs(angle.real()) + std::abs(angle.imag());
        }
        last = next;
    }
    // half the solid angle, below pi, positive on the side the normal points to; close
    // to the polygon rounding may turn pi into -pi
    double half = -std::arg(angle);
    if (std::abs(half) > 0.5 * std::numbers::pi) {
        half = std::copysign(half, -dot(polygon.normal, start.r));
    }
    const double cut = 4.0 * (1.0 - nu) * half;
    for (std::size_t d = 0; d < 3; ++d) {
        u[d] += cut * b[d];
    }
}

}  // namespace

void add_loop_displacements(const DislocationLoops& loops, std::span<const double> points,
                            std::span<double> out, const Control& control) {
    const std::vector<Polygon> polygons = prepared(loops);
    const std::size_t images = loops.shifts.size() / 3;
    const double nu = loops.poisson;
    const double scale = 1.0 / (8.0 * std::numbers::pi * (1.0 - nu));
    parallel_for(
        static_cast<std::int64_t>(points.size() / 3), 256,
        [&](std::int64_t begin, std::int64_t end) {
            for (auto i = static_cast<std::size_t>(begin); i < static_cast<std::size_t>(end); ++i) {
                const Vector point = at(points, i);
                Vector u{};
                for (std::size_t m = 0; m < images; ++m) {
                    const Vector x = minus(point, at(loops.shifts, m));
                    for (const Polygon& polygon : polygons) {
                        const Vector r = minus(x, polygon.center);
                        const double square = dot(r, r);
                        if (square > polygon.distance) {
                            add_far(polygon, r, square, nu, u);
                        } else {
                            add_near(polygon, loops.corners, x, nu, u);
                        }
                    }
                }
                for (std::size_t d = 0; d < 3; ++d) {
                    out[3 * i + d] += scale * u[d];
                }
            }
        },
        control);
}

void points_inside(std::span<const double> triangles, std::span<const double> points,
                   std::span<std::uint8_t> inside, const Control& control) {
    const std::size_t count = triangles.size() / 9;
    parallel_for(
        static_cast<std::int64_t>(points.size() / 3), 16,
        [&](std::int64_t begin, std::int64_t end) {
            for (auto i = static_cast<std::size_t>(begin); i < static_cast<std::size_t>(end); ++i) {
                const Vector x = at(points, i);
                double half = 0.0;
                for (std::size_t t = 0; t < count; ++t) {
                    std::array<Vector, 3> unit;
                    for (std::size_t k = 0; k < 3; ++k) {
                        unit[k] = minus(at(triangles, 3 * t + k), x);
                        const double length = std::sqrt(dot(unit[k], unit[k]));
                        for (double& value : unit[k]) {
                            value /= length;
                        }
                    }
                    half += std::arg(half_angle(unit[0], unit[1], unit[2]));
                }
                // 2 pi for a point inside, 0 for one outside
                inside[i] = std::abs(half) > std::numbers::pi ? 1 : 0;
            }
        },
        control);
}

}  // namespace mdapy::build
