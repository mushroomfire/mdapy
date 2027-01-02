// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The flights of ions into a target on the device. No CUDA syntax.

#pragma once

#include <cstdint>
#include <span>

#include "ions/ranges.h"

namespace mdapy::cuda {

struct IonTarget : ions::Target {
    using ions::Target::Target;
};

// As ions::Target::run. An ion takes the same steps, whatever flies with it; the
// energies along the depth are summed in integers, so that they have no order.
ions::Flights ion_flights(const IonTarget& target, std::uint64_t seed, std::int64_t first,
                          std::span<const double> positions, std::span<const double> directions,
                          std::span<const double> energies, double threshold,
                          const Control& control);

}  // namespace mdapy::cuda
