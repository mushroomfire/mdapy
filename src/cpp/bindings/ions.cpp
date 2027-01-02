// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The flights of ions into a target, as Python sees them.

#include "ions/ranges.h"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include "bindings/control.h"

namespace mdapy::bindings {

namespace {

template <class T>
using Values = nb::ndarray<const T, nb::c_contig, nb::device::cpu>;

void require(bool good) {
    if (!good) throw std::invalid_argument("ions: arrays that do not fit each other");
}

template <class T>
std::vector<T> copied(const Values<T>& values) {
    return {values.data(), values.data() + values.size()};
}

template <class T>
nb::object array_of(std::vector<T> values, std::initializer_list<std::size_t> shape) {
    auto* kept = new std::vector<T>(std::move(values));
    nb::capsule owner(kept, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
    return nb::ndarray<nb::numpy, T>(kept->data(), shape.size(), shape.begin(), owner).cast();
}

// The layer described by a dict of simulation/_ion_ranges.py.
ions::Layer layer_of(nb::handle source, std::size_t kinds) {
    const auto doubles = [&](const char* name) {
        return copied(nb::cast<Values<double>>(source[name]));
    };
    ions::Layer layer{.cell = {},
                      .frames = {},
                      .roots = doubles("roots"),
                      .thickness = nb::cast<double>(source["thickness"]),
                      .repeated = nb::cast<bool>(source["repeated"]),
                      .shifted = nb::cast<bool>(source["shifted"]),
                      .energies = doubles("energies"),
                      .stopping = doubles("stopping"),
                      .norm = nb::cast<double>(source["norm"])};
    const auto cell = doubles("cell");
    require(cell.size() == layer.cell.size() && layer.roots.size() == 9 * kinds &&
            !layer.energies.empty() && layer.energies.size() == layer.stopping.size() &&
            layer.thickness >= 0.0 && layer.norm > 0.0);
    std::ranges::copy(cell, layer.cell.begin());
    for (nb::handle item : nb::cast<nb::list>(source["frames"])) {
        ions::Frame& frame = layer.frames.emplace_back();
        frame.places = copied(nb::cast<Values<double>>(item[0]));
        frame.kinds = copied(nb::cast<Values<std::int32_t>>(item[1]));
        require(!frame.kinds.empty() && frame.places.size() == 3 * frame.kinds.size() &&
                std::ranges::all_of(frame.kinds, [&](std::int32_t k) {
                    return k >= 0 && static_cast<std::size_t>(k) < kinds;
                }));
    }
    require(!layer.frames.empty());
    return layer;
}

}  // namespace

void bind_ions(nb::module_& m) {
    using ions::Target;
    m.attr("groups") = ions::kGroups;
    m.attr("density_reach") = ions::kDensityReach;

    nb::class_<Target>(m, "Target")
        .def(
            "__init__",
            [](Target* self, nb::list layers, Values<double> coefficients, Values<double> charges,
               Values<double> shifts, Values<double> slopes, Values<double> cutoffs,
               Values<double> masses, double ion_mass, nb::object power, Values<double> densities,
               Values<double> factors, Values<double> electrons) {
                const std::size_t kinds = charges.size();
                require(kinds > 0 && coefficients.ndim() == 3 && coefficients.shape(0) == kinds &&
                        coefficients.shape(1) > 0 && coefficients.shape(2) == 4 &&
                        shifts.size() == kinds && slopes.size() == kinds &&
                        cutoffs.size() == kinds && masses.size() == kinds && ion_mass > 0.0);
                ions::Pairs pairs{.coefficients = copied(coefficients),
                                  .count = static_cast<int>(coefficients.shape(1)),
                                  .charges = copied(charges),
                                  .shifts = copied(shifts),
                                  .slopes = copied(slopes),
                                  .cutoffs = copied(cutoffs),
                                  .inverse_masses = copied(masses)};
                for (double& mass : pairs.inverse_masses) mass = 1.0 / mass;
                ions::LocalStopping local;
                if (!power.is_none()) {
                    require(electrons.ndim() == 2 && electrons.shape(0) == kinds &&
                            electrons.shape(1) > 1 && densities.size() == factors.size());
                    local = {.on = true,
                             .power = nb::cast<double>(power),
                             .densities = copied(densities),
                             .factors = copied(factors),
                             .electrons = copied(electrons),
                             .points = static_cast<int>(electrons.shape(1)) - 1};
                }
                std::vector<ions::Layer> parts;
                for (nb::handle layer : layers) parts.push_back(layer_of(layer, kinds));
                new (self)
                    Target(std::move(parts), std::move(pairs), std::move(local), ion_mass);
            },
            nb::kw_only(), nb::arg("layers"), nb::arg("coefficients"), nb::arg("charges"),
            nb::arg("shifts"), nb::arg("slopes"), nb::arg("cutoffs"), nb::arg("masses"),
            nb::arg("ion_mass"), nb::arg("power").none(), nb::arg("densities"),
            nb::arg("factors"), nb::arg("electrons"))
        .def(
            "mean_factor",
            [](const Target& self, std::size_t layer, std::int64_t samples, std::uint64_t seed,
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
            nb::arg("cancel").none() = nullptr)
        .def(
            "run",
            [](const Target& self, std::uint64_t seed, std::int64_t first,
               Values<double> positions, Values<double> directions, Values<double> energies,
               double threshold, nb::object progress, const CancelToken* cancel) {
                const std::size_t count = energies.size();
                require(positions.size() == 3 * count && directions.size() == 3 * count);
                ions::Flights flights;
                run_released(
                    [&](const Control& control) {
                        flights = self.run(seed, first, {positions.data(), 3 * count},
                                           {directions.data(), 3 * count},
                                           {energies.data(), count}, threshold, control);
                    },
                    progress, cancel);
                std::vector<double> numbers;
                std::vector<std::int32_t> fates;
                for (const ions::Ion& ion : flights.ions) {
                    numbers.insert(numbers.end(), ion.position, ion.position + 3);
                    numbers.insert(numbers.end(), ion.direction, ion.direction + 3);
                    numbers.insert(numbers.end(), {ion.energy, ion.electronic, ion.nuclear,
                                                   ion.path, ion.violation});
                    fates.push_back(ion.fate);
                }
                std::vector<double> recoils;
                std::vector<std::int64_t> origins;
                for (const ions::Recoil& recoil : flights.recoils) {
                    recoils.insert(recoils.end(), recoil.position, recoil.position + 3);
                    recoils.insert(recoils.end(), recoil.direction, recoil.direction + 3);
                    recoils.push_back(recoil.energy);
                    origins.insert(origins.end(),
                                   {recoil.ion, recoil.layer, recoil.atom, recoil.kind});
                }
                const std::size_t hit = flights.recoils.size(), bins = flights.losses.bins;
                return nb::make_tuple(array_of(std::move(numbers), {count, 11}),
                                      array_of(std::move(fates), {count}),
                                      array_of(std::move(recoils), {hit, 7}),
                                      array_of(std::move(origins), {hit, 4}),
                                      flights.losses.width,
                                      array_of(std::move(flights.losses.sums),
                                               {ions::kGroups, bins, 2}));
            },
            nb::kw_only(), nb::arg("seed"), nb::arg("first"), nb::arg("positions"),
            nb::arg("directions"), nb::arg("energies"), nb::arg("threshold"),
            nb::arg("progress") = nb::none(), nb::arg("cancel").none() = nullptr);
}

}  // namespace mdapy::bindings
