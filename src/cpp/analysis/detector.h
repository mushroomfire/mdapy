// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// What a flat detector records of a sample in an X-ray beam. The intensity of
// a pixel is a sum over nodes: points within the pixel, directions of the
// beam and wave numbers. A node is the wave vector q = k (n - e), n towards
// the point and e along the beam, and adds
//     w P |sum_j g_j (f_j(q) - i f''_j) exp(-i q . r_j)|^2.
// The amplitudes come from a sum over the atoms at each node, or from the
// sums over the atoms at the points of a grid of q, interpolated by the kernel
// of analysis/nufft.h. The functions of a node are shared with the GPU.

#pragma once

#include <cmath>
#include <cstdint>

#include "core/parallel.h"
#include "core/philox.h"  // MDAPY_HOST_DEVICE

namespace mdapy::analysis {

constexpr int kDetectorForm = 12;    // numbers of the form factor of an element
constexpr int kDetectorWidth = 16;   // most points of the kernel along an axis

// The beam, the detector and the nodes. Lengths along the detector in any unit.
struct DetectorPlan {
    double first[3], step_x[3], step_y[3];  // center of pixel (0, 0), and to the next
    double normal[3];                       // of the detector, away from the sample
    int nx, ny;
    int nu, nv;                     // points within a pixel along x and y
    const double *u, *wu, *v, *wv;  // in pixels from the center; weights
    int ne;                         // directions of the beam
    const double *e, *we, *axis;    // unit vectors, weights, axes of polarization
    int groups;                     // of pixels with the same wave numbers
    const std::int32_t* group;      // (ny nx) the group of a pixel
    const std::int64_t* begin;      // (groups + 1) its wave numbers in k
    const double *k, *wk;           // wave numbers in 1/A, increasing in a group
    int polarization;               // 0 none, 1 the mean of two axes, 2 along axis
    int types;
    const double* form;  // (types, 12): a1..a5, b1..b5, c + f', f''
};

// The tiles of the wave vectors in modes of the grid, m_a = q_a scale_a: tile i
// of an axis holds low + i inner <= m < low + (i + 1) inner.
struct DetectorTiles {
    double scale[3];
    std::int64_t low[3], inner[3], count[3];
};

struct DetectorRay {
    double n[3];
    double weight;  // of the point within the pixel times its solid angle per area
};

MDAPY_HOST_DEVICE inline DetectorRay detector_ray(const DetectorPlan& p, int ix, int iy, int iu, int iv) {
    const double x = ix + p.u[iu], y = iy + p.v[iv];
    DetectorRay r;
    double square = 0.0, across = 0.0;
    for (int a = 0; a < 3; ++a) {
        r.n[a] = p.first[a] + x * p.step_x[a] + y * p.step_y[a];
        square += r.n[a] * r.n[a];
        across += r.n[a] * p.normal[a];
    }
    const double length = sqrt(square);
    for (int a = 0; a < 3; ++a) r.n[a] /= length;
    r.weight = p.wu[iu] * p.wv[iv] * across / (length * square);
    return r;
}

// n - e, and the polarization factor.
MDAPY_HOST_DEVICE inline double detector_turn(const DetectorPlan& p, const DetectorRay& r, int ie, double* d) {
    double along = 0.0, electric = 0.0;
    for (int a = 0; a < 3; ++a) {
        d[a] = r.n[a] - p.e[3 * ie + a];
        along += r.n[a] * p.e[3 * ie + a];
        electric += r.n[a] * p.axis[3 * ie + a];
    }
    if (p.polarization == 0) return 1.0;
    return p.polarization == 1 ? 0.5 * (1.0 + along * along) : 1.0 - electric * electric;
}

// f(q) + f' of an element at s^2 = (q / 4 pi)^2.
template <class Real>
MDAPY_HOST_DEVICE inline Real detector_form(const double* form, Real s2) {
    Real f = static_cast<Real>(form[10]);
    for (int i = 0; i < 5; ++i) {
        if (form[i] != 0.0) f += static_cast<Real>(form[i]) * exp(-static_cast<Real>(form[5 + i]) * s2);
    }
    return f;
}

// Adds (f - i f'') (x + i y) of an element to an amplitude.
template <class Real>
MDAPY_HOST_DEVICE inline void detector_add(const double* form, Real s2, Real x, Real y, Real& re, Real& im) {
    const Real f = detector_form(form, s2), loss = static_cast<Real>(form[11]);
    re += f * x + loss * y;
    im += f * y - loss * x;
}

MDAPY_HOST_DEVICE inline std::int64_t detector_tile_of(const DetectorTiles& t, int axis, double m) {
    return static_cast<std::int64_t>(floor((m - static_cast<double>(t.low[axis])) /
                                           static_cast<double>(t.inner[axis])));
}

// The wave numbers between which k d may lie in a tile, a little wider; false
// when there are none.
MDAPY_HOST_DEVICE inline bool detector_interval(const DetectorTiles& t, const std::int64_t* tile,
                                         const double* d, double& from, double& to) {
    for (int a = 0; a < 3; ++a) {
        const double slope = d[a] * t.scale[a];
        const double left = static_cast<double>(t.low[a] + tile[a] * t.inner[a]) - 1e-6;
        const double right = static_cast<double>(t.low[a] + (tile[a] + 1) * t.inner[a]) + 1e-6;
        if (slope == 0.0) {
            if (left > 0.0 || right < 0.0) return false;
            continue;
        }
        const double one = left / slope, other = right / slope;
        from = fmax(from, fmin(one, other));
        to = fmin(to, fmax(one, other));
    }
    return from <= to;
}

// The first of the wave numbers begin to end that is not below x.
MDAPY_HOST_DEVICE inline std::int64_t detector_lower(const double* k, std::int64_t begin, std::int64_t end,
                                              double x) {
    while (begin < end) {
        const std::int64_t middle = begin + (end - begin) / 2;
        if (k[middle] < x) {
            begin = middle + 1;
        } else {
            end = middle;
        }
    }
    return begin;
}

// The sums over the atoms of each element at the modes from corner on, size of
// them along each axis, and the kernel that interpolates between them.
struct DetectorModes {
    std::int64_t tile[3], corner[3], size[3];
    int width;
    double beta;
};

// The kernel at count points along an axis, the first at z from its middle.
template <class Real>
MDAPY_HOST_DEVICE inline void detector_kernel(Real z, Real step, Real beta, int count, Real* weight) {
    for (int b = 0; b < count; ++b) {
        const Real at = z + static_cast<Real>(b) * step, s = static_cast<Real>(1) - at * at;
        weight[b] = s > static_cast<Real>(0) ? exp(beta * (sqrt(s) - static_cast<Real>(1))) : static_cast<Real>(0);
    }
}

// What the nodes of a pixel in a tile add to its intensity. cubes: (types,
// size[0], size[1], size[2]) numbers with the parts x and y. The place of a node
// and the sum are in double precision, the interpolation in Real. Width is that of
// the kernel when it is known beforehand, which is faster, or 0.
template <class Real, int Width, class Wave>
MDAPY_HOST_DEVICE inline double detector_pixel(const DetectorPlan& p, const DetectorTiles& t,
                                               const DetectorModes& g, int ix, int iy, const Wave* cubes) {
    constexpr double kOver = 1.0 / (12.566370614359172953851 * 12.566370614359172953851);
    const int group = p.group[static_cast<std::int64_t>(iy) * p.nx + ix];
    const std::int64_t first = p.begin[group], last = p.begin[group + 1];
    const std::int64_t cube = g.size[0] * g.size[1] * g.size[2];
    const int width = Width > 0 ? Width : g.width;
    const double half = 0.5 * width;
    const Real step = static_cast<Real>(1.0 / half), beta = static_cast<Real>(g.beta);
    constexpr int kRoom = Width > 0 ? Width : kDetectorWidth;
    Real w0[kRoom], w1[kRoom], w2[kRoom];
    double sum = 0.0;
    for (int iv = 0; iv < p.nv; ++iv) {
        for (int iu = 0; iu < p.nu; ++iu) {
            const DetectorRay ray = detector_ray(p, ix, iy, iu, iv);
            for (int ie = 0; ie < p.ne; ++ie) {
                double d[3];
                const double share = ray.weight * detector_turn(p, ray, ie, d) * p.we[ie];
                double from = p.k[first], to = p.k[last - 1];
                if (!detector_interval(t, g.tile, d, from, to)) continue;
                for (std::int64_t ik = detector_lower(p.k, first, last, from); ik < last && p.k[ik] <= to; ++ik) {
                    std::int64_t start[3];
                    Real begin[3];
                    bool inside = true;
                    double q2 = 0.0;
                    for (int a = 0; a < 3; ++a) {
                        const double q = p.k[ik] * d[a], m = q * t.scale[a];
                        inside = inside && detector_tile_of(t, a, m) == g.tile[a];
                        q2 += q * q;
                        const double lower = ceil(m - half);
                        start[a] = static_cast<std::int64_t>(lower) - g.corner[a];
                        begin[a] = static_cast<Real>((lower - m) / half);
                    }
                    if (!inside) continue;
                    detector_kernel(begin[0], step, beta, width, w0);
                    detector_kernel(begin[1], step, beta, width, w1);
                    detector_kernel(begin[2], step, beta, width, w2);
                    Real re = 0, im = 0;
                    for (int type = 0; type < p.types; ++type) {
                        Real x = 0, y = 0;
                        for (int b0 = 0; b0 < width; ++b0) {
                            for (int b1 = 0; b1 < width; ++b1) {
                                const Wave* row = cubes + type * cube +
                                                  ((start[0] + b0) * g.size[1] + start[1] + b1) * g.size[2] + start[2];
                                Real rx = 0, ry = 0;
                                for (int b2 = 0; b2 < width; ++b2) {
                                    rx += row[b2].x * w2[b2];
                                    ry += row[b2].y * w2[b2];
                                }
                                const Real w = w0[b0] * w1[b1];
                                x += w * rx;
                                y += w * ry;
                            }
                        }
                        detector_add(p.form + kDetectorForm * type, static_cast<Real>(q2 * kOver), x, y, re, im);
                    }
                    sum += share * p.wk[ik] *
                           (static_cast<double>(re) * static_cast<double>(re) +
                            static_cast<double>(im) * static_cast<double>(im));
                }
            }
        }
    }
    return sum;
}

// The least and the greatest of each component of q over the nodes, and the
// greatest length of q: 7 numbers.
void detector_span(const DetectorPlan& plan, double* span, const Control& control = {});

// Marks the tiles that hold a node with 1, count[0] x count[1] x count[2].
void detector_mark(const DetectorPlan& plan, const DetectorTiles& tiles, std::uint8_t* marks,
                   const Control& control = {});

// Adds the nodes of one tile to intensity (ny nx). cubes: (types, size[0],
// size[1], size[2]) complex sums over the atoms.
void detector_gather(const DetectorPlan& plan, const DetectorTiles& tiles, const DetectorModes& modes,
                     const double* cubes, double* intensity, const Control& control = {});

// Adds all nodes to intensity by sums over the atoms: positions (n x 3),
// strengths g, the atoms of element t from first[t] to first[t + 1].
void detector_direct(const DetectorPlan& plan, const double* positions, const double* strength,
                     const std::int64_t* first, double* intensity, const Control& control = {});

}  // namespace mdapy::analysis
