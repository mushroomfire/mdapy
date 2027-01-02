// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The flights of ions into a target, as Python sees them.

#include "bindings/ions.h"

#include <nanobind/nanobind.h>

#include <array>
#include <cstdint>

#include "bindings/control.h"

namespace mdapy::bindings {

void bind_ions(nb::module_& m) {
    using ions::Target;
    m.attr("groups") = ions::kGroups;
    m.attr("density_reach") = ions::kDensityReach;

    flights::bind_target<Target>(m, "Target", &Target::run)
        .def(
            "mean_factor",
            [](const Target& self, int layer, std::int64_t samples, std::uint64_t seed,
               const CancelToken* cancel) {
                std::array<double, 2> out{};
                run_released(
                    [&](const Control& control) {
                        out = self.mean_factor(layer, samples, seed, control);
                    },
                    nb::none(), cancel);
                return nb::make_tuple(out[0], out[1]);
            },
            nb::arg("layer"), nb::arg("samples"), nb::arg("seed"),
            nb::arg("cancel").none() = nullptr);
}

}  // namespace mdapy::bindings
