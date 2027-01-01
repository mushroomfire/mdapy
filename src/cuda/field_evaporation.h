// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The charges of a needle on the device. No CUDA syntax.

#pragma once

#include <memory>

#include "analysis/field_evaporation.h"

namespace mdapy::cuda {

std::unique_ptr<analysis::ChargeSpace> device_charges();

}  // namespace mdapy::cuda
