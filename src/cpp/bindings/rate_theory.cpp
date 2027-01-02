// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The rate equations of cluster dynamics, as Python sees them.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/tuple.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include "bindings/control.h"
#include "rate_theory/clusters.h"

namespace mdapy::bindings {

namespace {

template <class T>
using Values = nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Table = nb::ndarray<const double, nb::shape<-1, 2>, nb::c_contig, nb::device::cpu>;

template <class T>
std::span<const T> span_of(const Values<T>& values) {
    return {values.data(), values.shape(0)};
}

void require(bool good) {
    if (!good) throw std::invalid_argument("rate_theory: arrays that do not fit each other");
}

template <class T>
nb::object array_of(std::vector<T> values, std::initializer_list<std::size_t> shape) {
    auto* kept = new std::vector<T>(std::move(values));
    nb::capsule owner(kept, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
    return nb::ndarray<nb::numpy, T>(kept->data(), shape.size(), shape.begin(), owner).cast();
}

template <class T>
nb::object array_of(std::vector<T> values) {
    const std::size_t size = values.size();
    return array_of(std::move(values), {size});
}

bool below(std::span<const std::int32_t> values, std::size_t limit, std::int32_t least) {
    return std::ranges::all_of(values, [&](std::int32_t v) {
        return v >= least && (v < 0 || static_cast<std::size_t>(v) < limit);
    });
}

}  // namespace

void bind_rate_theory(nb::module_& m) {
    using rate_theory::RateEquations;

    m.def(
        "reaction_nodes",
        [](Values<std::int64_t> low, Values<std::int64_t> high, Values<std::int64_t> mobile) {
            require(low.shape(0) == high.shape(0) && low.shape(0) > 0);
            rate_theory::Nodes nodes =
                rate_theory::reaction_nodes(span_of(low), span_of(high), span_of(mobile));
            return nb::make_tuple(array_of(std::move(nodes.mobile)),
                                  array_of(std::move(nodes.from)), array_of(std::move(nodes.to)),
                                  array_of(std::move(nodes.size)),
                                  array_of(std::move(nodes.weight)));
        },
        nb::arg("low"), nb::arg("high"), nb::arg("mobile"));

    nb::class_<RateEquations>(m, "RateEquations")
        .def(
            "__init__",
            [](RateEquations* self, Values<std::int64_t> low, Values<std::int64_t> high,
               Values<std::int64_t> mobile, Values<double> prefactor, Values<double> barrier,
               Values<double> energy, Values<double> line, Values<std::int32_t> node_mobile,
               Values<std::int32_t> node_from, Values<std::int32_t> node_to,
               Values<double> node_size, Values<double> node_weight,
               Values<double> node_absorption, Values<double> node_energy,
               Values<std::int32_t> pair_first, Values<std::int32_t> pair_second,
               Values<std::int32_t> pair_to, Values<double> pair_first_absorption,
               Values<double> pair_second_absorption, Values<double> pair_energy,
               Values<double> production, double thickness, double radius) {
                const rate_theory::Sample sample{
                    .low = span_of(low),
                    .high = span_of(high),
                    .mobile = span_of(mobile),
                    .prefactor = span_of(prefactor),
                    .barrier = span_of(barrier),
                    .energy = span_of(energy),
                    .line = span_of(line),
                    .node_mobile = span_of(node_mobile),
                    .node_from = span_of(node_from),
                    .node_to = span_of(node_to),
                    .node_size = span_of(node_size),
                    .node_weight = span_of(node_weight),
                    .node_absorption = span_of(node_absorption),
                    .node_energy = span_of(node_energy),
                    .pair_first = span_of(pair_first),
                    .pair_second = span_of(pair_second),
                    .pair_to = span_of(pair_to),
                    .pair_first_absorption = span_of(pair_first_absorption),
                    .pair_second_absorption = span_of(pair_second_absorption),
                    .pair_energy = span_of(pair_energy),
                    .production = span_of(production),
                    .thickness = thickness,
                    .radius = radius};
                const std::size_t classes = sample.low.size(), count = sample.mobile.size();
                const auto same = [](std::size_t size, const auto&... spans) {
                    return ((spans.size() == size) && ...);
                };
                require(classes > 0 && count > 0 &&
                        same(classes, sample.high, sample.production) &&
                        same(count, sample.prefactor, sample.barrier, sample.energy, sample.line));
                require(same(sample.node_size.size(), sample.node_mobile, sample.node_from,
                             sample.node_to, sample.node_weight, sample.node_absorption,
                             sample.node_energy));
                require(same(sample.pair_to.size(), sample.pair_first, sample.pair_second,
                             sample.pair_first_absorption, sample.pair_second_absorption,
                             sample.pair_energy));
                require(below(sample.node_mobile, count, 0) &&
                        below(sample.node_from, classes, 0) &&
                        below(sample.node_to, classes, rate_theory::kAbove) &&
                        below(sample.pair_first, count, 0) &&
                        below(sample.pair_second, count, 0) &&
                        below(sample.pair_to, classes, rate_theory::kNothing));
                new (self) RateEquations(sample);
            },
            nb::kw_only(), nb::arg("low"), nb::arg("high"), nb::arg("mobile"),
            nb::arg("prefactor"), nb::arg("barrier"), nb::arg("energy"), nb::arg("line"),
            nb::arg("node_mobile"), nb::arg("node_from"), nb::arg("node_to"),
            nb::arg("node_size"), nb::arg("node_weight"), nb::arg("node_absorption"),
            nb::arg("node_energy"), nb::arg("pair_first"), nb::arg("pair_second"),
            nb::arg("pair_to"), nb::arg("pair_first_absorption"),
            nb::arg("pair_second_absorption"), nb::arg("pair_energy"), nb::arg("production"),
            nb::arg("thickness"), nb::arg("radius"))
        .def(
            "change",
            [](RateEquations& self, Table state, double temperature, double dose_rate) {
                const std::size_t classes = state.shape(0);
                require(classes == self.classes());
                std::vector<double> change(2 * classes);
                const auto accounts = self.change({state.data(), 2 * classes}, temperature,
                                                  dose_rate, change);
                return nb::make_tuple(
                    array_of(std::move(change), {classes, 2}),
                    array_of(std::vector<double>(accounts.begin(), accounts.end())));
            },
            nb::arg("state"), nb::arg("temperature"), nb::arg("dose_rate"))
        .def(
            "run",
            [](RateEquations& self, Table state, Values<double> accounts, double duration,
               std::tuple<double, double> temperatures, double dose_rate, Values<double> times,
               double tolerance, std::int64_t max_steps, nb::object progress,
               const CancelToken* cancel) {
                const std::size_t classes = state.shape(0), count = times.shape(0);
                require(classes == self.classes() &&
                        accounts.shape(0) == rate_theory::kAccounts);
                std::vector<double> end(state.data(), state.data() + 2 * classes);
                rate_theory::Accounts sums;
                std::copy_n(accounts.data(), sums.size(), sums.begin());
                std::vector<double> saved(count * (2 * classes + sums.size()));
                rate_theory::Report report{};
                run_released(
                    [&](const Control& control) {
                        report = self.run({.duration = duration,
                                           .first_temperature = std::get<0>(temperatures),
                                           .last_temperature = std::get<1>(temperatures),
                                           .dose_rate = dose_rate},
                                          tolerance, max_steps, end, sums, span_of(times), saved,
                                          control);
                    },
                    progress, cancel);
                return nb::make_tuple(
                    array_of(std::move(end), {classes, 2}),
                    array_of(std::vector<double>(sums.begin(), sums.end())),
                    array_of(std::move(saved), {count, 2 * classes + sums.size()}),
                    static_cast<int>(report.outcome), report.time, report.steps, report.rejected);
            },
            nb::kw_only(), nb::arg("state"), nb::arg("accounts"), nb::arg("duration"),
            nb::arg("temperatures"), nb::arg("dose_rate"), nb::arg("times"),
            nb::arg("tolerance"), nb::arg("max_steps"), nb::arg("progress") = nb::none(),
            nb::arg("cancel").none() = nullptr);
}

}  // namespace mdapy::bindings
