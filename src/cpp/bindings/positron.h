// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// What the positron states of the processor and of the GPU take from Python,
// checked, and what they give back.

#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/tuple.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>

#include "analysis/positron.h"

namespace mdapy::bindings {

namespace nb = nanobind;

using PositronVector = nb::ndarray<const double, nb::shape<3>, nb::c_contig, nb::device::cpu>;
using PositronMatrix = nb::ndarray<const double, nb::shape<3, 3>, nb::c_contig, nb::device::cpu>;
using PositronPlaces = nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;
using PositronKinds = nb::ndarray<const std::int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using PositronRadial = nb::ndarray<const double, nb::shape<-1, -1, analysis::kPositronColumns>,
                                   nb::c_contig, nb::device::cpu>;
using PositronReals = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using PositronCounts = nb::ndarray<const std::int32_t, nb::shape<3>, nb::c_contig, nb::device::cpu>;

inline analysis::PositronSample positron_sample(
    PositronCounts counts, PositronMatrix cell, PositronPlaces positions, PositronKinds kinds,
    PositronRadial tables, double step, PositronReals cutoffs, int form, double gradient,
    double screening, double nearest, PositronVector center, double radius, bool images,
    double tolerance, int steps) {
    constexpr double kPi = 3.14159265358979323846;
    analysis::PositronSample s{};
    const double* c = cell.data();
    double* inverse = s.grid.inverse;
    const double volume = c[0] * (c[4] * c[8] - c[5] * c[7]) - c[1] * (c[3] * c[8] - c[5] * c[6]) +
                          c[2] * (c[3] * c[7] - c[4] * c[6]);
    if (!(std::abs(volume) > 0.0)) throw std::invalid_argument("positron: a cell without volume");
    for (int i = 0; i < 3; ++i) {
        const int a = (i + 1) % 3, b = (i + 2) % 3;
        for (int j = 0; j < 3; ++j) {
            const int p = (j + 1) % 3, q = (j + 2) % 3;
            s.grid.cell[3 * i + j] = c[3 * i + j];
            inverse[3 * j + i] = (c[3 * a + p] * c[3 * b + q] - c[3 * a + q] * c[3 * b + p]) / volume;
        }
        s.grid.n[i] = counts.data()[i];
        if (s.grid.n[i] < 2 || s.grid.n[i] % 2 != 0) throw std::invalid_argument("positron: the grid");
        s.grid.center[i] = center.data()[i];
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            double sum = 0.0;
            for (int k = 0; k < 3; ++k) sum += inverse[3 * k + i] * inverse[3 * k + j];
            s.grid.metric[3 * i + j] = 2.0 * kPi * kPi * sum;
        }
    }
    s.grid.nearest = nearest;
    s.grid.radius = radius;
    s.tables = {static_cast<int>(tables.shape(1)), step, tables.data(), cutoffs.data()};
    s.functional = {form, gradient, screening};
    s.count = static_cast<std::int64_t>(positions.shape(0));
    s.positions = positions.data();
    s.kinds = kinds.data();
    if (kinds.shape(0) != positions.shape(0) || cutoffs.shape(0) != tables.shape(0)) {
        throw std::invalid_argument("positron: the numbers of the atoms");
    }
    for (std::size_t k = 0; k < cutoffs.shape(0); ++k) {
        if (!(std::sqrt(cutoffs.data()[k]) < step * (s.tables.points - 1))) {
            throw std::invalid_argument("positron: a cutoff beyond the table");
        }
    }
    for (std::int64_t a = 0; a < s.count; ++a) {
        if (s.kinds[a] < 0 || static_cast<std::size_t>(s.kinds[a]) >= tables.shape(0)) {
            throw std::invalid_argument("positron: the kind of an atom");
        }
    }
    s.images = images;
    s.tolerance = tolerance;
    s.steps = steps;
    return s;
}

// The function of a module: run(sample, density, shares, cancel, progress)
// computes, without the lock of Python.
template <class Run>
void bind_positron(nb::module_& m, const char* name, Run run) {
    m.def(
        name,
        [run](PositronCounts counts, PositronMatrix cell, PositronPlaces positions,
              PositronKinds kinds, PositronRadial tables, double step, PositronReals cutoffs,
              int form, double gradient, double screening, double nearest, PositronVector center,
              double radius, bool images, double tolerance, int steps, bool single,
              nb::object progress, const CancelToken* cancel) {
            const analysis::PositronSample s = positron_sample(
                counts, cell, positions, kinds, tables, step, cutoffs, form, gradient, screening,
                nearest, center, radius, images, tolerance, steps);
            const auto points = static_cast<std::size_t>(s.grid.points());
            auto density = std::make_unique<double[]>(points);
            auto shares = std::make_unique<double[]>(2 * static_cast<std::size_t>(s.count));
            const analysis::PositronResult r =
                run(s, single, density.get(), shares.get(), progress, cancel);
            const auto array = [](std::unique_ptr<double[]> data, std::initializer_list<std::size_t> shape) {
                double* p = data.release();
                nb::capsule owner(p, [](void* q) noexcept { delete[] static_cast<double*>(q); });
                return nb::ndarray<nb::numpy, double>(p, shape, owner);
            };
            const auto n = [&](int d) { return static_cast<std::size_t>(s.grid.n[d]); };
            return nb::make_tuple(array(std::move(density), {n(0), n(1), n(2)}),
                                  array(std::move(shares), {static_cast<std::size_t>(s.count), 2}),
                                  r.energy, r.residual, r.steps, r.converged);
        },
        nb::kw_only(), nb::arg("counts"), nb::arg("cell"), nb::arg("positions"), nb::arg("kinds"),
        nb::arg("tables"), nb::arg("step"), nb::arg("cutoffs"), nb::arg("form"),
        nb::arg("gradient"), nb::arg("screening"), nb::arg("nearest"), nb::arg("center"),
        nb::arg("radius"), nb::arg("images"), nb::arg("tolerance"), nb::arg("steps"),
        nb::arg("single"), nb::arg("progress") = nb::none(), nb::arg("cancel").none() = nullptr);
}

}  // namespace mdapy::bindings
