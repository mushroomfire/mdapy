// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The kernels of EXAFS for Python, in hartree atomic units.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/tuple.h>

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "analysis/fine_structure.h"
#include "bindings/control.h"
#include "core/index.h"

namespace mdapy::bindings {

namespace {

using Complex = std::complex<double>;
template <class T, int Dimensions>
using Input = nb::ndarray<const T, nb::ndim<Dimensions>, nb::c_contig, nb::device::cpu>;
using Places = nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;

template <class Array>
auto span_of(const Array& array) {
    return std::span(array.data(), array.size());
}

void require(bool fits, const char* message) {
    if (!fits) throw std::invalid_argument(message);
}

template <class T>
auto as_array(std::vector<T>&& values, std::initializer_list<std::size_t> shape) {
    auto kept = std::make_unique<std::vector<T>>(std::move(values));
    T* const data = kept->data();
    nb::capsule owner(kept.release(), [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
    return nb::ndarray<nb::numpy, T>(data, shape, owner);
}

auto self_energy(Input<double, 2> k, Input<double, 2> fermi, bool table) {
    require(k.shape(0) == fermi.shape(0) && k.shape(1) == fermi.shape(1), "self_energy: the shapes differ");
    const auto at = span_of(k), gas = span_of(fermi);
    require(std::ranges::all_of(at, [](double x) { return x > 0.0; }) &&
                std::ranges::all_of(gas, [](double x) { return x > 0.0; }),
            "self_energy: momenta must be positive");
    std::vector<Complex> out(at.size());
    run_released(
        [&](const Control& control) {
            parallel_for(
                static_cast<std::int64_t>(out.size()), 0,
                [&](std::int64_t begin, std::int64_t end) {
                    for (auto i = static_cast<std::size_t>(begin); i < static_cast<std::size_t>(end); ++i) {
                        out[i] = table ? analysis::self_energy_excess(at[i], gas[i])
                                       : Complex(analysis::self_energy_real(at[i], gas[i]),
                                                 analysis::self_energy_imaginary(at[i], gas[i]));
                    }
                },
                control);
        },
        nb::none(), nullptr);
    return as_array(std::move(out), {k.shape(0), k.shape(1)});
}

nb::tuple muffin_tin_scattering(Input<double, 1> radius, Input<double, 1> stretch, double step, double charge,
                                Input<Complex, 2> kinetic, Input<Complex, 1> outside, Input<Complex, 1> momentum,
                                Input<std::int32_t, 1> kappas, Input<double, 1> weight) {
    const std::size_t points = radius.size(), momenta = momentum.size(), waves = kappas.size();
    require(points >= 3 && points % 2 == 1 && stretch.size() == points && kinetic.shape(0) == momenta &&
                kinetic.shape(1) == points && outside.size() == momenta &&
                (weight.size() == 0 || weight.size() == points),
            "muffin_tin_scattering: the shapes do not fit");
    require(std::ranges::none_of(span_of(kappas), [](std::int32_t x) { return x == 0; }),
            "muffin_tin_scattering: kappa is never 0");
    const analysis::MuffinTin tin{.radius = span_of(radius), .stretch = span_of(stretch), .step = step,
                                  .charge = charge, .kinetic = span_of(kinetic), .outside = span_of(outside),
                                  .momentum = span_of(momentum)};
    const std::vector<int> numbers(kappas.data(), kappas.data() + waves);
    std::vector<Complex> t(momenta * waves), overlap(weight.size() == 0 ? 0 : momenta * waves);
    run_released(
        [&](const Control& control) {
            analysis::scatter_muffin_tin(tin, numbers, t, span_of(weight), overlap, control);
        },
        nb::none(), nullptr);
    const std::size_t rows = overlap.empty() ? 0 : momenta;
    return nb::make_tuple(as_array(std::move(t), {momenta, waves}), as_array(std::move(overlap), {rows, waves}));
}

nb::tuple bin_distances(Input<std::int64_t, 1> offsets, Input<index_t, 1> neighbors, Input<double, 1> distances,
                        Input<std::int32_t, 1> type, int types, double width, int bins) {
    require(offsets.size() == type.size() + 1 && neighbors.size() == distances.size() &&
                offsets.data()[type.size()] == static_cast<std::int64_t>(neighbors.size()),
            "bin_distances: the pairs do not fit the atoms");
    require(types > 0 && bins > 0 && width > 0.0 &&
                std::ranges::all_of(span_of(type), [&](std::int32_t x) { return x >= 0 && x < types; }),
            "bin_distances: a type or the bins");
    analysis::DistanceBins found;
    run_released(
        [&](const Control& control) {
            found = analysis::bin_distances<index_t>(span_of(offsets), span_of(neighbors), span_of(distances),
                                                     span_of(type), types, width, bins, control);
        },
        nb::none(), nullptr);
    const auto n = static_cast<std::size_t>(types), m = static_cast<std::size_t>(bins);
    return nb::make_tuple(as_array(std::move(found.counts), {n, n, m}), as_array(std::move(found.places), {n, n, m}));
}

nb::tuple scattering_paths(Input<std::int64_t, 1> starts, Places positions, Input<std::int32_t, 1> kinds,
                           Input<Complex, 3> t, Input<Complex, 1> momentum, Input<std::int32_t, 1> probes,
                           Input<std::int32_t, 1> final_waves, Input<Complex, 2> finals, double longest,
                           double fade, double weakest, double bin, int blocks, Input<Complex, 1> fine,
                           Input<double, 2> interpolation, nb::handle progress, const CancelToken* cancel) {
    const std::size_t atoms = positions.shape(0), species = t.shape(0), momenta = momentum.size();
    require(starts.size() >= 2 && kinds.size() == atoms && starts.data()[0] == 0 &&
                starts.data()[starts.size() - 1] == static_cast<std::int64_t>(atoms) &&
                std::ranges::is_sorted(span_of(starts)),
            "scattering_paths: the atoms do not fit the absorbers");
    require(species > 0 && t.shape(1) == momenta && t.shape(2) >= 4 && final_waves.size() > 0 &&
                finals.shape(0) == final_waves.size() && finals.shape(1) == momenta &&
                std::ranges::all_of(span_of(final_waves), [](std::int32_t x) { return x >= 0 && x <= 2; }) &&
                interpolation.shape(0) == fine.size() && interpolation.shape(1) == momenta && probes.size() > 0,
            "scattering_paths: the amplitudes");
    require(std::ranges::all_of(span_of(kinds),
                                [&](std::int32_t x) { return x >= 0 && static_cast<std::size_t>(x) < species; }) &&
                std::ranges::all_of(span_of(probes),
                                    [&](std::int32_t x) { return x >= 0 && static_cast<std::size_t>(x) < momenta; }),
            "scattering_paths: a kind or a probe");
    require(longest > 0.0 && fade > 0.0 && bin > 0.0 && blocks > 0 &&
                static_cast<std::size_t>(blocks) < starts.size(),
            "scattering_paths: the lengths or the blocks");
    std::vector<analysis::Vector3> around(atoms);
    for (std::size_t i = 0; i < atoms; ++i) std::copy_n(positions.data() + 3 * i, 3, around[i].begin());
    const std::vector<int> at(probes.data(), probes.data() + probes.size());
    const std::vector<int> ends(final_waves.data(), final_waves.data() + final_waves.size());
    const analysis::PathOptions options{.kinds = static_cast<int>(species), .momenta = static_cast<int>(momenta),
                                        .waves = static_cast<int>(t.shape(2)), .final_waves = ends,
                                        .finals = span_of(finals), .t = span_of(t),
                                        .momentum = span_of(momentum), .probes = at,
                                        .longest = longest, .fade = fade, .weakest = weakest, .bin = bin,
                                        .blocks = blocks, .fine = span_of(fine),
                                        .interpolation = span_of(interpolation)};
    analysis::PathSums sums;
    run_released(
        [&](const Control& control) {
            const analysis::Neighborhoods all{
                .starts = span_of(starts), .positions = around, .kinds = span_of(kinds)};
            sums = analysis::scattering_paths(all, options, control);
        },
        progress, cancel);
    return nb::make_tuple(as_array(std::move(sums.values), {static_cast<std::size_t>(blocks), fine.size()}),
                          sums.paths[0], sums.paths[1]);
}

}  // namespace

void bind_fine_structure(nb::module_& m) {
    m.def("self_energy", &self_energy, nb::arg("k"), nb::arg("fermi"), nb::arg("table"));
    m.def("muffin_tin_scattering", &muffin_tin_scattering, nb::kw_only(), nb::arg("radius"), nb::arg("stretch"),
          nb::arg("step"), nb::arg("charge"), nb::arg("kinetic"), nb::arg("outside"), nb::arg("momentum"),
          nb::arg("kappas"), nb::arg("weight"));
    m.def("bin_distances", &bin_distances, nb::arg("offsets"), nb::arg("neighbors"), nb::arg("distances"),
          nb::arg("type"), nb::arg("types"), nb::arg("width"), nb::arg("bins"));
    m.def("scattering_paths", &scattering_paths, nb::kw_only(), nb::arg("starts"), nb::arg("positions"),
          nb::arg("kinds"), nb::arg("t"), nb::arg("momentum"), nb::arg("probes"), nb::arg("final_waves"),
          nb::arg("finals"), nb::arg("longest"), nb::arg("fade"), nb::arg("weakest"), nb::arg("bin"), nb::arg("blocks"),
          nb::arg("fine"), nb::arg("interpolation"), nb::arg("progress") = nb::none(),
          nb::arg("cancel").none() = nullptr);
}

}  // namespace mdapy::bindings
