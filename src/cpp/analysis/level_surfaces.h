// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Integrals over the surfaces of constant energy of a band, by linear
// tetrahedra, of quantities given beside the energy at the points of the mesh.

#pragma once

#include <cstdint>
#include <vector>

#include "core/parallel.h"

namespace mdapy::analysis {

// The integrals (count x channels) of the parts (points x channels) over the
// surfaces where the values of a mesh are start + i step, as a density per
// unit of value: values and parts are linear in each of the tetrahedra, four
// points each, and their mean is taken. Over all values the integral is the
// mean of the parts over the corners. The result does not depend on the number
// of threads.
std::vector<double> level_surfaces(const double* values, const double* parts,
                                   std::int64_t channels, const std::int64_t* tetrahedra,
                                   std::int64_t tetrahedra_count, double start, double step,
                                   std::int64_t count, const Control& control = {});

}  // namespace mdapy::analysis
