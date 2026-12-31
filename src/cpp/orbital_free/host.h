// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#pragma once

#include <memory>
#include <vector>

#include "dft/orbital_free/orbital_free.h"

namespace mdapy::orbital_free {

// The orbital-free DFT of dft/orbital_free/orbital_free.h on the processor.
std::unique_ptr<dft::orbital_free::OrbitalFree> make_host(const dft::orbital_free::Options& options,
                                                          const std::vector<dft::orbital_free::Species>& species);

}  // namespace mdapy::orbital_free
