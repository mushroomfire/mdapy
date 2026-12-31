// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// What the multislice calculations of the processor and of the GPU take from
// Python, checked.

#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <complex>
#include <cstdint>
#include <stdexcept>

#include "analysis/multislice.h"

namespace mdapy::bindings {

namespace nb = nanobind;

using Spectra = nb::ndarray<const std::complex<double>, nb::ndim<3>, nb::c_contig, nb::device::cpu>;
using Spectrum =
    nb::ndarray<const std::complex<double>, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Cube = nb::ndarray<const double, nb::ndim<3>, nb::c_contig, nb::device::cpu>;
using Quadruples = nb::ndarray<const double, nb::shape<-1, 4>, nb::c_contig, nb::device::cpu>;
using Reals = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Indices1 = nb::ndarray<const std::int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Offsets1 = nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// What a multislice calculation takes from Python: the reach of the waves from the shape of factors,
// (elements, 2 reach_y + 1, 2 reach_x + 1), the planes from the offsets.
inline analysis::SliceSample slice_sample(int nx, int ny, Indices1 limits, Indices1 fine_limits,
                                          Cube factors, int width, double beta, Reals x, Reals y,
                                          Reals weights, Offsets1 offsets, Spectrum propagator) {
    analysis::SliceSample s{};
    s.nx = nx;
    s.ny = ny;
    s.elements = static_cast<int>(factors.shape(0));
    s.reach_y = static_cast<int>(factors.shape(1) / 2);
    s.reach_x = static_cast<int>(factors.shape(2) / 2);
    s.atoms = static_cast<std::int64_t>(x.shape(0));
    const auto blocks = static_cast<std::int64_t>(offsets.shape(0)) - 1;
    if (s.elements < 1 || factors.shape(1) % 2 != 1 || factors.shape(2) % 2 != 1 || nx <= 3 * s.reach_x ||
        ny <= 3 * s.reach_y || blocks < 1 || blocks % s.elements != 0 ||
        static_cast<int>(limits.shape(0)) != s.reach_x + 1 ||
        fine_limits.shape(0) != factors.shape(2) || y.shape(0) != x.shape(0) ||
        weights.shape(0) != x.shape(0) || width < 2 || width > std::min(nx, ny) ||
        static_cast<int>(propagator.shape(0)) != 2 * s.reach_y + 1 ||
        static_cast<int>(propagator.shape(1)) != 2 * s.reach_x + 1) {
        throw std::invalid_argument("multislice: the shape of the arrays");
    }
    for (std::size_t h = 0; h < limits.shape(0); ++h) {
        if (limits.data()[h] < 0 || limits.data()[h] > s.reach_y) {
            throw std::invalid_argument("multislice: the limits of the waves");
        }
    }
    for (std::size_t h = 0; h < fine_limits.shape(0); ++h) {
        if (fine_limits.data()[h] < 0 || fine_limits.data()[h] > 2 * s.reach_y) {
            throw std::invalid_argument("multislice: the limits of the potential");
        }
    }
    for (std::int64_t b = 0; b < blocks; ++b) {
        if (offsets.data()[b + 1] < offsets.data()[b]) {
            throw std::invalid_argument("multislice: the offsets");
        }
    }
    if (offsets.data()[0] != 0 || offsets.data()[blocks] != s.atoms) {
        throw std::invalid_argument("multislice: the offsets");
    }
    s.limits = limits.data();
    s.fine_limits = fine_limits.data();
    s.planes = static_cast<int>(blocks / s.elements);
    s.factors = factors.data();
    s.width = width;
    s.beta = beta;
    s.x = x.data();
    s.y = y.data();
    s.weights = weights.data();
    s.offsets = offsets.data();
    s.propagator = propagator.data();
    return s;
}

// The lens of the image of a spectrum on ny x nx points.
inline analysis::LensSample lens_sample(int nx, int ny, const Spectrum& spectrum, double lx,
                                        double ly, double wavelength, double aperture,
                                        const Quadruples& aberrations,
                                        const Quadruples& illumination) {
    if (spectrum.shape(0) % 2 != 1 || spectrum.shape(1) % 2 != 1 ||
        nx < static_cast<int>(spectrum.shape(1)) || ny < static_cast<int>(spectrum.shape(0))) {
        throw std::invalid_argument("lens_image: the shape of the spectrum");
    }
    return {lx,
            ly,
            wavelength,
            aperture,
            static_cast<std::int64_t>(aberrations.shape(0)),
            aberrations.data(),
            static_cast<std::int64_t>(illumination.shape(0)),
            illumination.data()};
}

}  // namespace mdapy::bindings
