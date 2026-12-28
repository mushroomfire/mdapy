// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The generated readouts of MIRAP on NVIDIA GPUs: the readout of one
// architecture each (the S, M, L and XL tiers of mirap and the message layer
// of XL) as straight-line code, every index and coupling coefficient a
// constant of the code, the model's weights of the readout (mix, probes,
// scale and shift of the features) in the parameters of the kernel. They are
// written by generate.py from mirap's own generator. A model whose readout
// has the architecture of one of them, the same checksum of its flattened
// feature program, runs it in mixed precision in place of the team readout.

#pragma once

#include <cstddef>
#include <cstdint>

namespace mdapy::cuda::mirap_readouts {

// The buffers of a readout, in float; atom i of a buffer of (rows, n) at
// row * n + i.
struct Args {
    std::int64_t n = 0;      // atoms
    std::int64_t pitch = 0;  // of input and bar
    const std::int32_t* species = nullptr;
    int types = 0;
    const float* raw = nullptr;          // (rows, n): the raw moments
    const float* coef_radial = nullptr;  // the local descriptor: (types, types, basis, W_0)
    float* input = nullptr;              // (columns, pitch): the input of the fitting net
    const float* bar = nullptr;          // (columns, pitch): dE / d input
    int offset = 0;                      // the first column of the readout's features
    // the local descriptor: dE / d (angular sums, sum chi^2 of the angular
    // pairs), (angular_size + 1, n), and the rows of radj, (n, types,
    // radj_pitch): for the neighbors of each species dE / d (sum chi^2 of the
    // radial pairs, their radial sums)
    float* abar = nullptr;
    float* radj = nullptr;
    int radj_pitch = 0;
    // a message layer: dE / d (raw moments, sum chi^2), (n, mbar_pitch)
    float* mbar = nullptr;
    int mbar_pitch = 0;
    const float* constants = nullptr;  // those of the readout, on the device
};

struct Readout {
    const char* name;
    std::uint64_t checksum;  // of the flattened feature program
    bool message;            // the readout of a message layer
    // its coefficients, [mix | probes | scale (D) | shift (D)], scale the
    // inverse deviations of the features and shift - mean * scale
    int constants;
    // the shared memory of a block of each direction
    std::size_t forward_shared, backward_shared;
    // launch on the current device
    bool (*forward)(const Args&, const float* constants);
    bool (*backward)(const Args&, const float* constants);
};

// The generated readout of the checksum, or null.
const Readout* find(std::uint64_t checksum, bool message);

}  // namespace mdapy::cuda::mirap_readouts
