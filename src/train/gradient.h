// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#pragma once

#include "calculators/mirap_gradient.h"

namespace mdapy::train {

// calculators::training::mirap_gradient on the GPU, in double.
calculators::training::Outcome gradient(const calculators::training::Architecture& a,
                                        const calculators::training::Numbers& numbers,
                                        const calculators::training::Batch& batch);

}  // namespace mdapy::train
