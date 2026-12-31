// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// What the calculations of a few beams on the processor and on the GPU take from
// Python, checked.

#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

#include "analysis/diffraction_contrast.h"

namespace mdapy::bindings {

namespace nb = nanobind;

// An array of Python, kept until the calculation is gone.
template <class Array>
std::shared_ptr<void> held(const Array& array) {
    return std::make_shared<Array>(array);
}

// The kernel and the arrays of the atoms, which it reads slab by slab.
template <class Kernel>
struct HeldBeams {
    std::shared_ptr<void> positions, kinds;
    std::unique_ptr<Kernel> kernel;
};

template <class T>
using BeamList = nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
template <class T>
using BeamTable = nb::ndarray<const T, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

// Calls make(sample) for the settings, a dict of the arrays and the numbers of
// analysis::BeamSample.
template <class Kernel, class Make>
HeldBeams<Kernel>* held_beams(nb::dict settings, Make make) {
    analysis::BeamSample s{};
    const auto wrong = [](const char* what) {
        throw std::invalid_argument(std::string("diffraction contrast: ") + what);
    };
    const auto integer = [&](const char* name) { return nb::cast<int>(settings[name]); };
    const auto number = [&](const char* name) { return nb::cast<double>(settings[name]); };
    const auto indices = [&](const char* name) { return nb::cast<BeamList<std::int32_t>>(settings[name]); };
    const auto numbers = [&](const char* name) { return nb::cast<BeamList<double>>(settings[name]); };
    s.nx = integer("nx");
    s.ny = integer("ny");
    s.lx = number("lx");
    s.ly = number("ly");
    s.wavelength = number("wavelength");
    s.tilt_x = number("tilt_x");
    s.tilt_y = number("tilt_y");
    s.slabs = integer("slabs");
    s.step = number("step");
    s.radius = number("radius");
    s.width = integer("width");
    s.beta = number("beta");
    s.top = number("top");
    s.thickness = number("thickness");
    s.periodic = nb::cast<bool>(settings["periodic"]);
    const auto limits = indices("limits"), field_limits = indices("field_limits");
    const auto unspread_x = numbers("unspread_x"), unspread_y = numbers("unspread_y");
    s.reach_x = static_cast<int>(limits.shape(0)) - 1;
    s.field_x = static_cast<int>(field_limits.shape(0)) - 1;
    if (s.reach_x < 0 || s.field_x < 0) wrong("the limits of the waves");
    s.reach_y = limits.data()[0];
    s.field_y = field_limits.data()[0];
    for (int h = 0; h <= s.reach_x; ++h) {
        if (limits.data()[h] < 0 || limits.data()[h] > s.reach_y) wrong("the limits of the waves");
    }
    for (int h = 0; h <= s.field_x; ++h) {
        if (field_limits.data()[h] < 0 || field_limits.data()[h] > s.field_y) wrong("the limits of the fields");
    }
    if (static_cast<int>(unspread_x.shape(0)) != s.field_x + 1 || static_cast<int>(unspread_y.shape(0)) != s.field_y + 1) {
        wrong("the transforms of the kernel");
    }
    // the waves that a product folds back must lie outside the discs
    if (s.nx < s.field_x + 2 * s.reach_x + 1 || s.ny < s.field_y + 2 * s.reach_y + 1 || s.nx < 2 * s.field_x + 1 ||
        s.ny < 2 * s.field_y + 1 || s.width < 2 || s.width > std::min(s.nx, s.ny)) {
        wrong("the points of the grid");
    }
    if (!(s.lx > 0.0) || !(s.ly > 0.0) || !(s.wavelength > 0.0) || !(s.step > 0.0) || s.slabs < 1 ||
        !(s.radius > 0.0)) {
        wrong("the lengths");
    }
    const auto waves = nb::cast<BeamTable<std::int32_t>>(settings["waves"]);
    const auto steps = nb::cast<BeamTable<std::int32_t>>(settings["steps"]);
    const auto pairs = nb::cast<BeamTable<std::int32_t>>(settings["pairs"]);
    const auto shares = numbers("shares"), along = numbers("along");
    s.beams = static_cast<int>(waves.shape(0));
    s.differences = static_cast<int>(steps.shape(0));
    if (s.beams < 1 || s.beams > analysis::kMostBeams || waves.shape(1) != 2 || steps.shape(1) != 2 ||
        s.differences < 1 || shares.shape(0) != waves.shape(0) || along.shape(0) != steps.shape(0) ||
        pairs.shape(0) != waves.shape(0) || pairs.shape(1) != waves.shape(0)) {
        wrong("the beams");
    }
    for (std::size_t i = 0; i < pairs.size(); ++i) {
        const int d = std::abs(pairs.data()[i]);
        if (d < 1 || d > s.differences) wrong("the differences of the beams");
    }
    const auto phases = nb::cast<BeamTable<double>>(settings["phases"]);
    s.elements = static_cast<int>(phases.shape(0));
    s.radii = static_cast<int>(phases.shape(1));
    BeamTable<double> absorption;
    if (!settings["absorption"].is_none()) {
        absorption = nb::cast<BeamTable<double>>(settings["absorption"]);
        if (absorption.shape(0) != phases.shape(0) || absorption.shape(1) != phases.shape(1)) wrong("the absorption");
        s.absorption = absorption.data();
    }
    double most = 0.0;
    for (int d = 0; d < s.differences; ++d) {
        most = std::max(most, std::hypot(std::hypot((std::abs(steps.data()[2 * d]) + s.field_x) / s.lx,
                                                    (std::abs(steps.data()[2 * d + 1]) + s.field_y) / s.ly),
                                         along.data()[d]));
    }
    if (s.elements < 1 || !(most / s.radius < s.radii - 3)) wrong("the tables end too early");
    const auto positions = nb::cast<BeamTable<double>>(settings["positions"]);
    const auto kinds = nb::cast<BeamList<std::int32_t>>(settings["kinds"]);
    if (positions.shape(1) != 3 || kinds.shape(0) != positions.shape(0)) wrong("the atoms");
    s.atoms = static_cast<std::int64_t>(positions.shape(0));
    for (std::int64_t i = 0; i < s.atoms; ++i) {
        if (kinds.data()[i] < 0 || kinds.data()[i] >= s.elements) wrong("the elements of the atoms");
    }
    const auto axes = numbers("axes"), corner = numbers("corner"), lean = numbers("lean");
    if (axes.shape(0) != 9 || corner.shape(0) != 2 || lean.shape(0) != 2) wrong("the view");
    std::copy_n(axes.data(), 9, s.axes);
    std::copy_n(corner.data(), 2, s.corner);
    std::copy_n(lean.data(), 2, s.lean);
    s.limits = limits.data();
    s.field_limits = field_limits.data();
    s.unspread_x = unspread_x.data();
    s.unspread_y = unspread_y.data();
    s.waves = waves.data();
    s.shares = shares.data();
    s.steps = steps.data();
    s.along = along.data();
    s.pairs = pairs.data();
    s.phases = phases.data();
    s.positions = positions.data();
    s.kinds = kinds.data();
    auto out = std::make_unique<HeldBeams<Kernel>>(HeldBeams<Kernel>{held(positions), held(kinds), nullptr});
    {
        nb::gil_scoped_release release;
        out->kernel = make(s);
    }
    return out.release();
}

// The spectra (beams, rows, columns) of a kernel.
template <class Real, class Kernel>
nb::object beam_spectra(const Kernel& k) {
    const std::size_t shape[3] = {k.beams(), k.rows(), k.columns()};
    auto* values = new std::complex<Real>[shape[0] * shape[1] * shape[2]];
    nb::capsule owner(values, [](void* p) noexcept { delete[] static_cast<std::complex<Real>*>(p); });
    k.spectra(values);
    return nb::ndarray<nb::numpy, std::complex<Real>>(values, 3, shape, owner).cast();
}

}  // namespace mdapy::bindings
