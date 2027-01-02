// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The chain of the spins of the processor and of the GPU, as Python sees it: what it
// takes, checked, and what it gives back.

#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>

#include "monte_carlo/spins.h"

namespace mdapy::bindings {

namespace nb = nanobind;

using SpinLongs = nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using SpinInts = nb::ndarray<const std::int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using SpinIndices = nb::ndarray<const index_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using SpinReals = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using SpinVectors = nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;
using SpinTensors = nb::ndarray<const double, nb::shape<-1, 9>, nb::c_contig, nb::device::cpu>;

// Throws std::invalid_argument unless the rows of a list of n spins name others of them,
// or with own themselves too.
inline void check_bonds(std::int64_t n, const SpinLongs& offsets, const SpinIndices& neighbors,
                        bool own = false) {
    const auto pairs = static_cast<std::int64_t>(neighbors.shape(0));
    bool good = offsets.shape(0) == static_cast<std::size_t>(n) + 1 && offsets.data()[0] == 0 &&
                offsets.data()[n] == pairs;
    for (std::int64_t i = 0; good && i < n; ++i) {
        good = offsets.data()[i] <= offsets.data()[i + 1];
    }
    for (std::int64_t i = 0; good && i < n; ++i) {
        for (std::int64_t p = offsets.data()[i]; good && p < offsets.data()[i + 1]; ++p) {
            const std::int64_t j = neighbors.data()[p];
            good = j >= 0 && j < n && (own || j != i);
        }
    }
    if (!good) throw std::invalid_argument("the bonds do not fit the spins");
}

template <class T>
nb::object spin_array(std::initializer_list<std::size_t> shape, T*& data) {
    std::size_t size = 1;
    for (const std::size_t d : shape) size *= d;
    data = new T[size]();
    nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<T*>(p); });
    return nb::ndarray<nb::numpy, T>(data, shape.size(), shape.begin(), owner).cast();
}

template <class Chain>
void bind_spin_chain(nb::module_& m) {
    nb::class_<Chain>(m, "SpinChain")
        .def(
            "__init__",
            [](Chain* self, SpinLongs colors, SpinLongs offsets, SpinIndices neighbors,
               SpinReals couplings, std::optional<SpinInts> kinds, SpinTensors table,
               SpinVectors fields, std::optional<SpinReals> anisotropy, SpinVectors axes,
               SpinReals sizes, SpinInts groups, int group_count, SpinLongs ids,
               SpinVectors spins, std::uint64_t seed) {
                const auto n = static_cast<std::int64_t>(ids.shape(0));
                const auto all = [n](const auto& a) {
                    return static_cast<std::int64_t>(a.shape(0)) == n;
                };
                const std::size_t pairs = neighbors.shape(0);
                check_bonds(n, offsets, neighbors);
                bool good = n > 0 && colors.shape(0) > 1 && colors.data()[0] == 0 &&
                            colors.data()[colors.shape(0) - 1] == n &&
                            std::is_sorted(colors.data(), colors.data() + colors.shape(0)) &&
                            couplings.shape(0) == pairs && all(fields) && all(axes) &&
                            all(sizes) && all(groups) && all(spins) && group_count > 0 &&
                            (!anisotropy || all(*anisotropy));
                const auto inside = [](const SpinInts& a, std::int64_t count) {
                    return std::all_of(a.data(), a.data() + a.shape(0),
                                       [count](std::int32_t k) { return k >= 0 && k < count; });
                };
                good = good && inside(groups, group_count) &&
                       (!kinds || (kinds->shape(0) == pairs &&
                                   inside(*kinds, static_cast<std::int64_t>(table.shape(0)))));
                if (!good) throw std::invalid_argument("the terms do not fit the spins");
                monte_carlo::SpinSample s{};
                s.colors.assign(colors.data(), colors.data() + colors.shape(0));
                s.offsets = offsets.data();
                s.neighbors = neighbors.data();
                s.couplings = couplings.data();
                s.kinds = kinds ? kinds->data() : nullptr;
                s.table = table.data();
                s.rows = static_cast<std::int64_t>(table.shape(0));
                s.fields = fields.data();
                s.anisotropy = anisotropy ? anisotropy->data() : nullptr;
                s.axes = axes.data();
                s.sizes = sizes.data();
                s.groups = groups.data();
                s.group_count = group_count;
                s.ids = ids.data();
                s.spins = spins.data();
                s.seed = seed;
                nb::gil_scoped_release release;
                new (self) Chain(s);
            },
            nb::kw_only(), nb::arg("colors"), nb::arg("offsets"), nb::arg("neighbors"),
            nb::arg("couplings"), nb::arg("kinds").none(), nb::arg("table"), nb::arg("fields"),
            nb::arg("anisotropy").none(), nb::arg("axes"), nb::arg("sizes"), nb::arg("groups"),
            nb::arg("group_count"), nb::arg("ids"), nb::arg("spins"), nb::arg("seed"))
        .def(
            "run",
            [](Chain& c, std::int64_t sweeps, std::int64_t first, double beta, int over_relaxation,
               double width) {
                std::int64_t* counts;
                nb::object out =
                    spin_array({static_cast<std::size_t>(monte_carlo::kSpinMoves), 2}, counts);
                nb::gil_scoped_release release;
                c.run(sweeps, first, {beta, over_relaxation, width}, counts);
                return out;
            },
            nb::arg("sweeps"), nb::arg("first"), nb::arg("beta"), nb::arg("over_relaxation"),
            nb::arg("width"))
        .def(
            "hold",
            [](Chain& c, std::int64_t sweeps, std::int64_t first, double beta, double width,
               int rounds) {
                std::int64_t* counts;
                nb::object out = spin_array({2}, counts);
                nb::gil_scoped_release release;
                c.hold(sweeps, first, {beta, width, rounds}, counts);
                return out;
            },
            nb::arg("sweeps"), nb::arg("first"), nb::arg("beta"), nb::arg("width"),
            nb::arg("rounds"))
        .def("measure",
             [](const Chain& c) {
                 double* data;
                 nb::object out = spin_array({static_cast<std::size_t>(c.measures())}, data);
                 nb::gil_scoped_release release;
                 c.measure(data);
                 return out;
             })
        .def_prop_ro("spins", [](const Chain& c) {
            double* data;
            nb::object out = spin_array({static_cast<std::size_t>(c.size()), 3}, data);
            nb::gil_scoped_release release;
            c.spins(data);
            return out;
        });
}

}  // namespace mdapy::bindings
