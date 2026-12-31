// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The ground state of a positron on the device. No CUDA syntax.

#pragma once

#include "analysis/positron.h"

namespace mdapy::cuda {

// As analysis::positron_state. Throws std::invalid_argument when a line of the
// grid is longer than the shared memory of a block of the device.
template <class Real>
analysis::PositronResult positron_state(const analysis::PositronSample& sample, double* density,
                                        double* shares, const Control& control);

extern template analysis::PositronResult positron_state<float>(const analysis::PositronSample&,
                                                               double*, double*, const Control&);
extern template analysis::PositronResult positron_state<double>(const analysis::PositronSample&,
                                                                double*, double*, const Control&);

}  // namespace mdapy::cuda
