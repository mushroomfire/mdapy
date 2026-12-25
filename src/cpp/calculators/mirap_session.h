// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The model of a file for a session of the training (mirap_gradient.h), which
// computes the energies, forces and virials of many frames at once.

#pragma once

#include <optional>
#include <vector>

#include "calculators/mirap.h"
#include "calculators/mirap_gradient.h"

namespace mdapy::calculators::training {

struct SessionModel {
    Architecture architecture;
    std::vector<double> parameters, e_ref, q_mean, q_inv_std;  // Numbers
};

// The model for the elements keep (its indices, in their new order). A file has
// tables in the place of some parameters, which these give back exactly:
//   C^b_kc = sum_m U_bcm V_km with a mode for each function, V the identity and U
//   the table, W = gamma = beta = 0;
//   the bias of the first layer for each element, from an embedding that is 1 at
//   the element, with the biases as its weights.
// Nothing for a model that a session does not compute: with magnetic moments,
// equivariant layers, more than one message layer, cutoffs or tables that depend on
// the central atom, also those of a ZBL takeover, or a net or readout of another
// form.
std::optional<SessionModel> session_model(const MirapModel& model, const std::vector<int>& keep);

}  // namespace mdapy::calculators::training
