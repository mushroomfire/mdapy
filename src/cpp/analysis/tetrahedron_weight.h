// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The weight of a point in the linear tetrahedra around it, compiled by the
// host compiler, by nvcc and as HIP alike, so that the processor
// (analysis/phonon_scattering.cpp) and the GPU (cuda/phonon_scattering.cu)
// weigh the same.

#pragma once

#include <cmath>

#include "core/philox.h"  // MDAPY_HOST_DEVICE

namespace mdapy::analysis {

// The values at the corners of a linear tetrahedron in increasing order, and
// the place of the point, corner 0, among them, before those equal to it.
struct Corners {
    double s[4];
    int place;
};

MDAPY_HOST_DEVICE inline void in_order(double& a, double& b) {
    if (b < a) {
        const double c = a;
        a = b;
        b = c;
    }
}

MDAPY_HOST_DEVICE inline Corners sorted_corners(double a, double b, double c, double d) {
    Corners t;
    t.place = static_cast<int>(b < a) + static_cast<int>(c < a) + static_cast<int>(d < a);
    in_order(a, b);
    in_order(c, d);
    in_order(a, c);
    in_order(b, d);
    in_order(b, c);
    t.s[0] = a;
    t.s[1] = b;
    t.s[2] = c;
    t.s[3] = d;
    return t;
}

// The weight of the point in the integral of the delta function at level x,
// within the values of the corners, as phonopy's "I" weights: a level on a
// corner is taken with the range above it. Corners closer than same are one
// value. With the parts f(n, m) = (x - s[m]) / (s[n] - s[m]) of the way from
// corner m to corner n, 1 - f(m, n), each range has one denominator.
MDAPY_HOST_DEVICE inline double corner_weight(const Corners& t, double x, double same) {
    const double* s = t.s;
    const double d30 = s[3] - s[0];
    double a, b, c, front, over;  // three parts, two of which are in every weight
    if (x < s[1]) {
        const double d10 = s[1] - s[0], d20 = s[2] - s[0];
        if (d10 < same) return 0.0;
        const double way = x - s[0];
        over = 1.0 / (d10 * d20 * d30);
        const double part = way * over;
        a = part * d20 * d30;  // f(1, 0), f(2, 0), f(3, 0)
        b = part * d10 * d30;
        c = part * d10 * d20;
        front = a * b * (over * d10 * d20);
        switch (t.place) {
            case 0: return front * (3.0 - a - b - c);
            case 1: return front * a;
            case 2: return front * b;
            default: return front * c;
        }
    }
    if (x < s[2]) {
        const double d21 = s[2] - s[1], d20 = s[2] - s[0], d31 = s[3] - s[1];
        if (d21 < same) return 0.0;
        const double left = d21 * d20, right = d31 * d30;
        over = 1.0 / (left * right);
        const double lower = over * right, upper = over * left;
        const double f12 = (s[2] - x) * (lower * d20), f20 = (x - s[0]) * (lower * d21);
        const double f13 = (s[3] - x) * (upper * d30), f03 = (s[3] - x) * (upper * d31);
        const double f21 = 1.0 - f12;
        const double middle = f12 * f20 + f21 * f13;
        if (middle < same) return 0.0;
        front = upper * d31;
        switch (t.place) {
            case 0: return front * (f03 * middle + (1.0 - f20) * f20 * f12);
            case 1: return front * (f12 * middle + f13 * f13 * f21);
            case 2: return front * (f21 * middle + f20 * f20 * f12);
            default: return front * ((1.0 - f03) * middle + (1.0 - f13) * f13 * f21);
        }
    }
    const double d32 = s[3] - s[2], d31 = s[3] - s[1];
    if (d32 < same) return 0.0;
    over = 1.0 / (d32 * d31 * d30);
    const double part = (s[3] - x) * over;
    a = part * d31 * d30;  // f(2, 3), f(1, 3), f(0, 3)
    b = part * d32 * d30;
    c = part * d32 * d31;
    front = a * b * (over * d32 * d31);
    switch (t.place) {
        case 0: return front * c;
        case 1: return front * b;
        case 2: return front * a;
        default: return front * (3.0 - a - b - c);
    }
}

}  // namespace mdapy::analysis
