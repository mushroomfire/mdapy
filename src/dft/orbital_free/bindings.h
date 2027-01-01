// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The class OrbitalFree of Python, the same in the module _dft of the GPU part
// and in mdapy._core: arrays of the processor in and out, hartree atomic units.

#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <initializer_list>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "dft/orbital_free/orbital_free.h"

namespace mdapy::bindings {

namespace nb = nanobind;

using OrbitalFreeCell = nb::ndarray<const double, nb::shape<3, 3>, nb::c_contig, nb::device::cpu>;
using OrbitalFreeRows = nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using OrbitalFreeBox = nb::ndarray<const double, nb::ndim<3>, nb::c_contig, nb::device::cpu>;

inline nb::ndarray<nb::numpy, double> orbital_free_array(std::initializer_list<std::size_t> dims, double*& data) {
    std::size_t size = 1;
    for (const std::size_t d : dims) size *= d;
    data = new double[size];
    nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<double*>(p); });
    return nb::ndarray<nb::numpy, double>(data, dims.size(), dims.begin(), owner);
}

// The solver that kMake, the function of a backend, makes: a type for each
// module, since nanobind keeps one class for a type in the whole process
template <auto kMake>
struct OrbitalFreeOf {
    std::unique_ptr<dft::orbital_free::OrbitalFree> solver;
};

// functional_of: the functional of a name
template <auto kMake>
void bind_orbital_free(nb::module_& m, dft::Functional (*functional_of)(const std::string&)) {
    using Bound = OrbitalFreeOf<kMake>;
    namespace of = dft::orbital_free;
    auto outcome = [](const of::Outcome& o) {
        nb::dict d;
        d["gradient"] = o.parts.gradient;
        d["local"] = o.parts.local;
        d["nonlocal"] = o.parts.nonlocal;
        d["external"] = o.parts.external;
        d["hartree"] = o.parts.hartree;
        d["exchange_correlation"] = o.parts.exchange_correlation;
        d["entropy_term"] = o.parts.heat;
        d["ions"] = o.ions;
        d["energy"] = o.parts.total() + o.ions;
        d["chemical_potential"] = o.level;
        d["residual"] = o.residual;
        d["least"] = o.least;
        d["most"] = o.most;
        d["reference"] = o.reference;
        d["iterations"] = o.iterations;
        d["transforms"] = o.transforms;
        d["converged"] = o.converged;
        d["ran_away"] = o.ran_away;
        d["vacuum"] = o.vacuum;
        return d;
    };
    nb::class_<Bound>(m, "OrbitalFree")
        // species: (table, charge, limit at q = 0) of each
        .def("__init__", [functional_of](Bound* self, std::array<int, 3> grid, int kinetic,
                                         const std::string& functional, nb::list species, double kt,
                                         double weight, double reference, std::vector<double> table,
                                         double table_first, double table_step, double most) {
            of::Options options;
            options.grid = grid;
            options.kinetic = static_cast<of::Kinetic>(kinetic);
            options.functional = functional_of(functional);
            options.kt = kt;
            options.weight = weight;
            options.reference = reference;
            options.table = std::move(table);
            options.table_first = table_first;
            options.table_step = table_step;
            options.most = most;
            std::vector<of::Species> all;
            for (nb::handle each : species) {
                const auto t = nb::cast<nb::tuple>(each);
                all.push_back({nb::cast<std::vector<double>>(t[0]), nb::cast<double>(t[1]), nb::cast<double>(t[2])});
            }
            new (self) Bound{kMake(options, all)};
        }, nb::arg("grid"), nb::arg("kinetic"), nb::arg("functional"), nb::arg("species"), nb::arg("kt"),
            nb::arg("weight"), nb::arg("reference"), nb::arg("table"), nb::arg("table_first"),
            nb::arg("table_step"), nb::arg("most"))
        .def("place", [](Bound& o, OrbitalFreeCell cell, OrbitalFreeRows fractional, std::vector<int> kinds,
                         double hot) {
            std::array<double, 9> a;
            std::copy(cell.data(), cell.data() + 9, a.begin());
            const std::vector<double> x(fractional.data(), fractional.data() + fractional.size());
            nb::gil_scoped_release release;
            o.solver->place(a, x, kinds, hot);
        })
        .def("minimize", [outcome](Bound& o, int order, double tolerance, int most, nb::object step) {
            of::Step report;
            if (!step.is_none())
                report = [&](int iteration, double energy, double residual, double level) {
                    nb::gil_scoped_acquire acquire;
                    step(iteration, energy, residual, level);
                };
            of::Outcome out;
            {
                nb::gil_scoped_release release;
                out = o.solver->minimize(order, tolerance, most, report);
            }
            return outcome(out);
        }, nb::arg("order"), nb::arg("tolerance"), nb::arg("most"), nb::arg("step").none())
        .def("forces", [](Bound& o) {
            const std::vector<double> f = o.solver->forces();
            double* data = nullptr;
            auto result = orbital_free_array({f.size() / 3, 3}, data);
            std::copy(f.begin(), f.end(), data);
            return result;
        })
        .def("strain", [](Bound& o) { return o.solver->strain(); })
        .def("keep", [](Bound& o) { o.solver->keep(); })
        .def("density", [](Bound& o, std::array<std::size_t, 3> n) {
            double* data = nullptr;
            auto result = orbital_free_array({n[0], n[1], n[2]}, data);
            o.solver->density(data);
            return result;
        })
        .def("set", [](Bound& o, OrbitalFreeBox phi) { o.solver->set(phi.data()); })
        .def("evaluate", [outcome](Bound& o, std::array<std::size_t, 3> n) {
            double* data = nullptr;
            auto result = orbital_free_array({n[0], n[1], n[2]}, data);
            const of::Outcome out = o.solver->evaluate(data);
            return nb::make_tuple(outcome(out), result);
        });
}

}  // namespace mdapy::bindings
