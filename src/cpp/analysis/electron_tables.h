// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// What a plane of atoms and the way to the next do to each wave, for the
// multislice calculations of the processor and of the GPU.

#pragma once

#include <cmath>

#include "core/philox.h"  // MDAPY_HOST_DEVICE

namespace mdapy::analysis {

// The value at u >= 0, in units of the distance of the points, of an even smooth
// function given at the points 0, 1, ..., points - 1: by the polynomial through
// the three points on either side. u < points - 3.
MDAPY_HOST_DEVICE inline double at_radius(const double* values, double u) {
    constexpr double kOver[6] = {-1.0 / 120, 1.0 / 24, -1.0 / 12, 1.0 / 12, -1.0 / 24, 1.0 / 120};
    const int first = static_cast<int>(u);
    const double t = u - first;
    double sum = 0.0;
    for (int j = 0; j < 6; ++j) {
        double weight = kOver[j];
        for (int m = 0; m < 6; ++m) {
            if (m != j) weight *= t - (m - 2);
        }
        const int i = first + j - 2;
        sum += weight * values[i < 0 ? -i : i];
    }
    return sum;
}

// By how much the wave (kx, ky) of a beam tilted to (tilt_x, tilt_y), all in 1/Å
// and as 1/d, is longer along the beam than the beam itself, in 1/Å: exact for
// free electrons, where the usual -λ k² / 2 leaves out λ³ k⁴ / 8, which counts at
// high angles.
MDAPY_HOST_DEVICE inline double along_beam(double wavelength, double tilt_x, double tilt_y,
                                           double kx, double ky) {
    const double full = 1.0 / (wavelength * wavelength);
    const double start = tilt_x * tilt_x + tilt_y * tilt_y;
    const double across = (kx + tilt_x) * (kx + tilt_x) + (ky + tilt_y) * (ky + tilt_y);
    return (start - across) / (std::sqrt(std::fmax(full - across, 0.0)) + std::sqrt(full - start));
}

}  // namespace mdapy::analysis
