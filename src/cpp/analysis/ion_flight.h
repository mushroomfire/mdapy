// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The flight of an ion by the method of Dormand and Prince of fifth order, with
// steps that keep its difference from fourth order within the tolerance: the steps
// apart from the field, for the processor and the GPU. The field at `next` goes to
// begin(), then that after each stage to stage(), 1 to 6 again and again.

#pragma once

#include <cmath>

#include "analysis/field_evaporation.h"

#if defined(__CUDACC__) || defined(__HIP__) || defined(__HIPCC__)
#define MDAPY_FLIGHT __host__ __device__ inline
#else
#define MDAPY_FLIGHT inline
#endif

namespace mdapy::analysis::flight {

enum State { kFlies = 0, kArrived = 1, kLost = 2 };

// Steps at most, taken or not.
constexpr int kMostSteps = 5000;

struct Ion {
    double origin[3];
    double y[6];     // place and velocity
    double k[7][6];  // their derivatives at the stages
    double next[6];  // where the field is needed
    double step;
    int steps;
    int state;
};

MDAPY_FLIGHT double norm(const double* v) {
    return sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

MDAPY_FLIGHT void place(const IonStart& start, Ion& ion) {
    for (int d = 0; d < 3; ++d) {
        ion.origin[d] = start.position[d];
        ion.y[d] = ion.next[d] = start.position[d];
        ion.y[3 + d] = ion.next[3 + d] = start.velocity[d];
    }
    ion.steps = 0;
    ion.state = kFlies;
}

// The derivatives at next, with the field there.
MDAPY_FLIGHT void derive(Ion& ion, int stage, const double* field) {
    for (int d = 0; d < 3; ++d) {
        ion.k[stage][d] = ion.next[3 + d];
        ion.k[stage][3 + d] = field[d];
    }
}

// The place of a stage from the derivatives before it.
MDAPY_FLIGHT void aim(Ion& ion, int stage) {
    constexpr double kTable[7][6] = {
        {},
        {1.0 / 5},
        {3.0 / 40, 9.0 / 40},
        {44.0 / 45, -56.0 / 15, 32.0 / 9},
        {19372.0 / 6561, -25360.0 / 2187, 64448.0 / 6561, -212.0 / 729},
        {9017.0 / 3168, -355.0 / 33, 46732.0 / 5247, 49.0 / 176, -5103.0 / 18656},
        {35.0 / 384, 0.0, 500.0 / 1113, 125.0 / 192, -2187.0 / 6784, 11.0 / 84}};
    for (int c = 0; c < 6; ++c) {
        double sum = 0.0;
        for (int s = 0; s < stage; ++s) sum += kTable[stage][s] * ion.k[s][c];
        ion.next[c] = ion.y[c] + ion.step * sum;
    }
}

MDAPY_FLIGHT void begin(Ion& ion, const FlightLimits& limits, const double* field) {
    derive(ion, 0, field);
    const double size = norm(field);
    ion.step = 0.01 * sqrt(limits.scale / (size > 1e-300 ? size : 1e-300));
    aim(ion, 1);
}

MDAPY_FLIGHT void stage(Ion& ion, const FlightLimits& limits, int stage, const double* field) {
    constexpr double kError[7] = {71.0 / 57600,      0.0,          -71.0 / 16695, 71.0 / 1920,
                                  -17253.0 / 339200, 22.0 / 525, -1.0 / 40};
    if (ion.state != kFlies) return;
    derive(ion, stage, field);
    if (stage < 6) {
        aim(ion, stage + 1);
        return;
    }
    double error[6], out[3], old[3];
    for (int c = 0; c < 6; ++c) {
        error[c] = 0.0;
        for (int s = 0; s < 7; ++s) error[c] += kError[s] * ion.k[s][c];
        error[c] *= ion.step;
    }
    for (int d = 0; d < 3; ++d) {
        out[d] = ion.next[d] - limits.center[d];
        old[d] = ion.next[d] - ion.origin[d];
    }
    const double speed = norm(ion.next + 3);
    const double far = norm(error) / (limits.scale + norm(old));
    const double fast = norm(error + 3) / (speed > 1e-300 ? speed : 1e-300);
    const double size = (far < fast ? fast : far) / limits.tolerance;
    ++ion.steps;
    if (!(size < 1e300)) {  // a field without a value
        ion.state = kLost;
        return;
    }
    if (size <= 1.0) {
        for (int c = 0; c < 6; ++c) {
            ion.y[c] = ion.next[c];
            ion.k[0][c] = ion.k[6][c];
        }
        if (norm(out) > limits.far) {
            ion.state = kArrived;
            return;
        }
    }
    if (ion.steps == kMostSteps) {
        ion.state = kLost;
        return;
    }
    const double factor = 0.9 * pow(size + 1e-30, -0.2);
    ion.step *= factor < 0.2 ? 0.2 : factor > 4.0 ? 4.0 : factor;
    aim(ion, 1);
}

// The direction at the end; NaN for an ion that did not arrive.
MDAPY_FLIGHT void direction(const Ion& ion, double* out) {
    const double speed = norm(ion.y + 3);
    for (int d = 0; d < 3; ++d) out[d] = ion.state == kArrived ? ion.y[3 + d] / speed : NAN;
}

}  // namespace mdapy::analysis::flight

#undef MDAPY_FLIGHT
