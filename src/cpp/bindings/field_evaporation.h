// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// What the field evaporation on the processor and on the GPU takes from Python,
// checked, and what it gives back.

#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/tuple.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include "analysis/field_evaporation.h"

namespace mdapy::bindings {

namespace nb = nanobind;

using TipPlaces = nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;
using TipReals = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using TipMask = nb::ndarray<const bool, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using TipPoint = nb::ndarray<const double, nb::shape<3>, nb::c_contig, nb::device::cpu>;

// The function of a module: run(sample, ions, progress, cancel) computes, without
// the lock of Python.
template <class Run>
void bind_field_evaporation(nb::module_& m, const char* name, Run run) {
    m.def(
        name,
        [run](TipPlaces positions, TipReals inverse_fields, TipReals ion_charges, TipMask fixed,
              TipMask end, double shell, double around, double reach, double exposed,
              int coordination, double area, TipPlaces element_positions, TipReals element_areas,
              double steepness, int emission, double energy, double spread, double distance,
              double voltage, std::uint64_t seed, TipPoint center, double far, double tolerance,
              std::int64_t ions, nb::object progress, const CancelToken* cancel) {
            const std::size_t n = positions.shape(0);
            if (n == 0 || inverse_fields.shape(0) != n || ion_charges.shape(0) != n ||
                fixed.shape(0) != n || end.shape(0) != n ||
                element_areas.shape(0) != element_positions.shape(0)) {
                throw std::invalid_argument("field_evaporation: the numbers of the atoms");
            }
            if (emission < 0 || emission > 2 || !(shell > 0.0) || !(around >= shell)) {
                throw std::invalid_argument("field_evaporation: the emission or the distances");
            }
            analysis::EvaporationSample s{};
            s.count = static_cast<std::int64_t>(n);
            s.positions = positions.data();
            s.inverse_fields = inverse_fields.data();
            s.ion_charges = ion_charges.data();
            s.fixed = fixed.data();
            s.end = end.data();
            s.shell = shell;
            s.around = around;
            s.reach = reach;
            s.exposed = exposed;
            s.coordination = coordination;
            s.area = area;
            s.elements = static_cast<std::int64_t>(element_areas.shape(0));
            s.element_positions = element_positions.data();
            s.element_areas = element_areas.data();
            s.steepness = steepness;
            s.emission = static_cast<analysis::Emission>(emission);
            s.energy = energy;
            s.spread = spread;
            s.distance = distance;
            s.voltage = voltage;
            s.seed = seed;
            for (int d = 0; d < 3; ++d) s.flight.center[d] = center.data()[d];
            s.flight.far = far;
            s.flight.scale = distance;
            s.flight.tolerance = tolerance;
            analysis::EvaporationResult r = run(s, ions, progress, cancel);
            const auto array = [](auto&& values) {
                using Vector = std::decay_t<decltype(values)>;
                auto* kept = new Vector(std::move(values));
                nb::capsule owner(kept, [](void* p) noexcept { delete static_cast<Vector*>(p); });
                return nb::ndarray<nb::numpy, typename Vector::value_type>(kept->data(),
                                                                           {kept->size()}, owner);
            };
            return nb::make_tuple(array(std::move(r.atoms)), array(std::move(r.directions)),
                                  array(std::move(r.ratios)), r.first_fixed, r.converged,
                                  array(std::move(r.surface)), array(std::move(r.charges)),
                                  array(std::move(r.fields)));
        },
        nb::kw_only(), nb::arg("positions"), nb::arg("inverse_fields"), nb::arg("ion_charges"),
        nb::arg("fixed"), nb::arg("end"), nb::arg("shell"), nb::arg("around"), nb::arg("reach"),
        nb::arg("exposed"), nb::arg("coordination"), nb::arg("area"),
        nb::arg("element_positions"), nb::arg("element_areas"), nb::arg("steepness"),
        nb::arg("emission"), nb::arg("energy"), nb::arg("spread"), nb::arg("distance"),
        nb::arg("voltage"), nb::arg("seed"), nb::arg("center"), nb::arg("far"),
        nb::arg("tolerance"), nb::arg("ions"), nb::arg("progress") = nb::none(),
        nb::arg("cancel").none() = nullptr);
}

}  // namespace mdapy::bindings
