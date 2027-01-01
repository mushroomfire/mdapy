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
MDAPY_HOST_DEVICE inline double detector_form(const double* form, double s2) {
    double f = form[10];
    for (int i = 0; i < 5; ++i) {
        if (form[i] != 0.0) f += form[i] * exp(-form[5 + i] * s2);
    }
    return f;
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

// The least and the greatest of each component of q over the nodes, and the
// greatest length of q: 7 numbers.
void detector_span(const DetectorPlan& plan, double* span, const Control& control = {});

// Marks the tiles that hold a node with 1, count[0] x count[1] x count[2].
void detector_mark(const DetectorPlan& plan, const DetectorTiles& tiles, std::uint8_t* marks,
                   const Control& control = {});

// Adds the nodes of one tile to intensity (ny nx). cubes: (types, size[0],
// size[1], size[2]) complex sums over the atoms of each element at the modes
// from corner on.
void detector_gather(const DetectorPlan& plan, const DetectorTiles& tiles, const std::int64_t* tile,
                     const double* cubes, const std::int64_t* corner, const std::int64_t* size, int width,
                     double beta, double* intensity, const Control& control = {});

// Adds all nodes to intensity by sums over the atoms: positions (n x 3),
// strengths g, the atoms of element t from first[t] to first[t + 1].
void detector_direct(const DetectorPlan& plan, const double* positions, const double* strength,
                     const std::int64_t* first, double* intensity, const Control& control = {});

}  // namespace mdapy::analysis
