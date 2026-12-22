// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The sums over atoms at wave vectors of a periodic box for many frames, of
// the densities, the currents and other vectors of the atoms: what the time
// correlations of a trajectory are made of.

#pragma once

#include <cstdint>

#include "core/parallel.h"

namespace mdapy::analysis {

// For each of the frames, each of the count waves q = h b1 + k b2 + l b3 of the
// box, each type t and each strength s, the sum of w_s exp(-i q . r) over the
// atoms of type t. fractional (frames x n x 3): the coordinates along the
// vectors of the box, of any image. hkl (count x 3): the indices h, k, l.
// strengths (frames x n x given), or null when given is 0. The first strength
// is 1 for every atom when density is true, before those given. values (frames
// x count x types x strengths x 2): the real and the imaginary parts,
// overwritten. The sums run in an order that does not depend on the number of
// threads.
void wave_modes(const double* fractional, std::int64_t frames, std::int64_t n,
                const std::int32_t* type, int types, const std::int32_t* hkl, std::int64_t count,
                const double* strengths, int given, bool density, double* values,
                const Control& control = {});

}  // namespace mdapy::analysis
