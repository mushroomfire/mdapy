// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The boxes of object kinetic Monte Carlo, as Python sees them.

#include "monte_carlo/objects.h"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <ranges>
#include <stdexcept>
#include <utility>
#include <vector>

#include "bindings/control.h"

namespace mdapy::bindings {

namespace {

using monte_carlo::ObjectBox;
using monte_carlo::ObjectKind;
using monte_carlo::ObjectModel;

using Places = nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;
using Sizes = nb::ndarray<const std::int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Stages = nb::ndarray<const double, nb::shape<-1, 8>, nb::c_contig, nb::device::cpu>;

void require(bool good) {
    if (!good) throw std::invalid_argument("objects: arguments that do not fit each other");
}

template <class T>
nb::object array_of(std::vector<T> values, std::initializer_list<std::size_t> shape) {
    auto* kept = new std::vector<T>(std::move(values));
    nb::capsule owner(kept, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
    return nb::ndarray<nb::numpy, T>(kept->data(), shape.size(), shape.begin(), owner).cast();
}

monte_carlo::Vector row(const Places& a, std::size_t i) { return {a(i, 0), a(i, 1), a(i, 2)}; }

// Whether each size is one of its kind.
bool known(const ObjectModel& model, const Sizes& sizes) {
    return std::ranges::all_of(std::views::iota(std::size_t{0}, sizes.size()), [&](std::size_t i) {
        const std::int64_t n = sizes(i);
        const auto most = static_cast<std::int64_t>(model.kinds[n < 0 ? 0 : 1].energies.size());
        return n != 0 && std::abs(n) <= most;
    });
}

}  // namespace

void bind_objects(nb::module_& m) {
    nb::class_<ObjectKind>(m, "ObjectKind")
        .def(
            "__init__",
            [](ObjectKind* self, std::vector<double> energies, std::vector<double> prefactors,
               std::vector<double> barriers, double burgers, std::array<double, 2> efficiency, double lines,
               std::vector<double> production) {
                require(prefactors.size() == barriers.size() && barriers.size() <= energies.size() &&
                        production.size() <= energies.size());
                new (self) ObjectKind{.energies = std::move(energies),
                                      .prefactors = std::move(prefactors),
                                      .barriers = std::move(barriers),
                                      .burgers = burgers,
                                      .efficiency = efficiency,
                                      .lines = lines,
                                      .production = std::move(production)};
            },
            nb::kw_only(), nb::arg("energies"), nb::arg("prefactors"), nb::arg("barriers"), nb::arg("burgers"),
            nb::arg("efficiency"), nb::arg("lines"), nb::arg("production"));

    nb::class_<ObjectModel>(m, "ObjectModel")
        .def(
            "__init__",
            [](ObjectModel* self, std::array<double, 3> sides, bool film, double volume, double contact,
               double recombination, const ObjectKind& vacancies, const ObjectKind& interstitials,
               std::vector<std::int64_t> starts, const Places& places, const Sizes& sizes) {
                ObjectModel model{.sides = sides,
                                  .film = film,
                                  .volume = volume,
                                  .contact = contact,
                                  .recombination = recombination,
                                  .kinds = {vacancies, interstitials},
                                  .starts = std::move(starts),
                                  .places = {},
                                  .sizes = {sizes.data(), sizes.data() + sizes.size()}};
                for (std::size_t i = 0; i < places.shape(0); ++i) model.places.push_back(row(places, i));
                const auto count = static_cast<std::int64_t>(sizes.size());
                require(model.places.size() == sizes.size() && known(model, sizes));
                require(model.starts.empty() ||
                        (model.starts.size() > 1 && model.starts.front() == 0 && model.starts.back() == count &&
                         std::ranges::is_sorted(model.starts)));
                model.prepare();
                new (self) ObjectModel(std::move(model));
            },
            nb::kw_only(), nb::arg("sides"), nb::arg("film"), nb::arg("volume"), nb::arg("contact"),
            nb::arg("recombination"), nb::arg("vacancies"), nb::arg("interstitials"), nb::arg("starts"),
            nb::arg("places"), nb::arg("sizes"));

    nb::class_<ObjectBox>(m, "ObjectBox")
        .def(nb::init<std::shared_ptr<const ObjectModel>, std::uint64_t, std::uint64_t, std::uint64_t, std::int64_t>(),
             nb::arg("model"), nb::arg("seed"), nb::arg("run"), nb::arg("blocks"), nb::arg("hits"))
        .def(
            "add",
            [](ObjectBox& self, const Places& places, const Sizes& sizes, const Places& normals) {
                require(places.shape(0) == sizes.size() && normals.shape(0) == sizes.size() &&
                        known(self.model(), sizes));
                for (std::size_t i = 0; i < sizes.size(); ++i) {
                    self.add(row(places, i), sizes(i), row(normals, i));
                }
            },
            nb::arg("places"), nb::arg("sizes"), nb::arg("normals"))
        .def(
            "objects",
            [](const ObjectBox& self) {
                std::vector<double> places, normals;
                std::vector<std::int32_t> sizes;
                for (const auto& one : self.objects()) {
                    if (one.size == 0) continue;
                    places.insert(places.end(), one.place.begin(), one.place.end());
                    normals.insert(normals.end(), one.normal.begin(), one.normal.end());
                    sizes.push_back(one.size);
                }
                const std::size_t count = sizes.size();
                return nb::make_tuple(array_of(std::move(places), {count, 3}), array_of(std::move(sizes), {count}),
                                      array_of(std::move(normals), {count, 3}));
            })
        .def("absorbed",
             [](const ObjectBox& self, std::size_t kind) {
                 require(kind < 2);
                 const auto taken = self.absorbed(kind);
                 return array_of(std::vector<std::int64_t>(taken.begin(), taken.end()), {taken.size()});
             })
        .def_prop_ro("blocks", [](const ObjectBox& self) { return self.blocks(); })
        .def_prop_ro("tally", [](const ObjectBox& self) {
            const auto& t = self.tally();
            return nb::make_tuple(t.steps, t.hits, t.recombined, t.produced[0], t.produced[1]);
        });

    m.def(
        "run_boxes",
        [](const std::vector<ObjectBox*>& boxes, const Stages& stages, const nb::object& progress,
           const CancelToken* cancel) {
            std::vector<monte_carlo::ObjectStage> parts(stages.shape(0));
            for (std::size_t i = 0; i < parts.size(); ++i) {
                parts[i].duration = stages(i, 0);
                parts[i].damage = stages(i, 1);
                for (std::size_t k = 0; k < monte_carlo::kNodes; ++k) {
                    parts[i].beta[k] = stages(i, 2 + k);
                    parts[i].weight[k] = stages(i, 5 + k);
                }
            }
            std::vector<char> good;
            run_released([&](const Control& control) { good = monte_carlo::run_boxes(boxes, parts, control); },
                         progress, cancel);
            return std::ranges::all_of(good, [](char c) { return c != 0; });
        },
        nb::arg("boxes"), nb::arg("stages"), nb::arg("progress") = nb::none(), nb::arg("cancel").none() = nullptr);
}

}  // namespace mdapy::bindings
