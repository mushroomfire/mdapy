// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// cuda/mirap_class.cuh in double precision.

#include "cuda/mirap_class.cuh"

namespace mdapy::cuda::mirap_detail {

std::unique_ptr<Potential> make_mirap_double(const calculators::MirapModel& model, int team) {
    return std::make_unique<Mirap<double>>(model, team);
}

}  // namespace mdapy::cuda::mirap_detail
