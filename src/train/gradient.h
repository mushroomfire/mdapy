// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#pragma once

#include <cstddef>
#include <memory>

#include "calculators/mirap_gradient.h"

namespace mdapy::train {

// calculators::training::mirap_session on the GPU.
std::unique_ptr<calculators::training::Session> session(const calculators::training::Architecture& a,
                                                        bool single);

// The most memory of the GPU, bytes, that arrays of this process held at once
// since the last reset.
std::size_t memory_peak(bool reset);

}  // namespace mdapy::train
