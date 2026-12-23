// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The frames of a training set with their neighbors, found once, and batches of
// them as calculators/mirap_gradient.h takes them, on the threads of the
// processor. Real is the number of the vectors, float or double.

#pragma once

#include <cstdint>
#include <vector>

#include "core/buffer.h"
#include "core/parallel.h"
#include "neighbor/frames.h"

namespace mdapy::calculators::training {

// The pairs of many frames: those of atom i, counted through all frames, are
// offsets[i] .. offsets[i + 1] - 1, each with its second atom, counted from the
// first of the frame, and the vector to it.
template <class Real>
struct FramePairs {
    Buffer<std::int64_t> offsets;
    Buffer<std::int32_t> neighbors;
    Buffer<Real> vectors;
};
template <class Real>
FramePairs<Real> frame_pairs(const neighbor::Frames& frames, double cutoff, const Control& control = {});

// The frames of a set as in FramePairs.
template <class Real>
struct FrameSet {
    std::int64_t count = 0;
    const std::int64_t *frames = nullptr, *offsets = nullptr;
    const std::int32_t *species = nullptr, *neighbors = nullptr;
    const Real* vectors = nullptr;
};

// Some frames of a set one after the other. The elements of a frame, in their
// order, are its slots, and slots is the most of a frame here. The pairs of atom
// i with neighbors in slot b are first[i slots + b] .. first[i slots + b + 1] - 1,
// those within the angular cutoff first, up to near[i slots + b]. atoms: the
// place in the set of each atom.
template <class Real>
struct FrameBatch {
    int slots = 0;
    std::int64_t most = 0, most_near = 0;  // pairs of an atom, and near ones of a slot
    std::vector<std::int64_t> frames, atoms;
    std::vector<std::int32_t> species;
    Buffer<std::int64_t> first, near;
    Buffer<std::int32_t> neighbors;  // counted through the batch
    Buffer<Real> vectors;
};
template <class Real>
FrameBatch<Real> frame_batch(const FrameSet<Real>& set, const std::vector<std::int64_t>& chosen, int types,
                             double cutoff_angular, const Control& control = {});

}  // namespace mdapy::calculators::training
