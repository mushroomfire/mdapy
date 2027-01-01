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
#include <nanobind/stl/tuple.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <stdexcept>
#include <tuple>

#include "analysis/multislice.h"

namespace mdapy::bindings {

namespace nb = nanobind;

template <class Real>
using Spectra = nb::ndarray<const std::complex<Real>, nb::ndim<3>, nb::c_contig, nb::device::cpu>;
using Spectrum =
    nb::ndarray<const std::complex<double>, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Table = nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Pairs = nb::ndarray<const double, nb::shape<-1, 2>, nb::c_contig, nb::device::cpu>;
using Corners = nb::ndarray<const std::int32_t, nb::shape<-1, 2>, nb::c_contig, nb::device::cpu>;
template <class Real>
using OneSpectrum =
    nb::ndarray<const std::complex<Real>, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Weights = nb::ndarray<const double, nb::ndim<3>, nb::c_contig, nb::device::cpu>;
using Two = nb::ndarray<const double, nb::shape<2>, nb::c_contig, nb::device::cpu>;
using Quadruples = nb::ndarray<const double, nb::shape<-1, 4>, nb::c_contig, nb::device::cpu>;
using Reals = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Indices1 = nb::ndarray<const std::int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Offsets1 = nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// What the bonds of a crystal add: sites x rows x columns.
using Bonds = nb::ndarray<const std::complex<float>, nb::ndim<3>, nb::c_contig, nb::device::cpu>;

// The limits, unspread_x and unspread_y of a part of the potentials.
using PartTables = std::tuple<Indices1, Reals, Reals>;

// A part of the potentials, whose reaches are the lengths of the tables, below those that its grid
// has room for.
inline analysis::AtomPart atom_part(const analysis::SliceSample& s, const PartTables& tables,
                                    int room_x, int room_y) {
    const auto& [limits, unspread_x, unspread_y] = tables;
    const analysis::AtomPart part{static_cast<int>(unspread_x.shape(0)) - 1,
                                  static_cast<int>(unspread_y.shape(0)) - 1, limits.data(),
                                  unspread_x.data(), unspread_y.data()};
    if (part.reach_x < 0 || part.reach_y < 0 || part.reach_x >= room_x || part.reach_y >= room_y ||
        limits.shape(0) != unspread_x.shape(0)) {
        throw std::invalid_argument("multislice: the shape of the arrays");
    }
    for (std::size_t h = 0; h < limits.shape(0); ++h) {
        const int most = limits.data()[h];
        if (most < 0 || most > part.reach_y) {
            throw std::invalid_argument("multislice: the limits of the potential");
        }
        if (!(std::hypot(static_cast<double>(h) / s.lx, most / s.ly) / s.radius < s.radii - 3)) {
            throw std::invalid_argument("multislice: the phases end too early");
        }
    }
    return part;
}

// What a multislice calculation takes from Python: the reach of the waves from the limits, the
// planes from the offsets.
inline analysis::SliceSample slice_sample(int nx, int ny, Two size, double wavelength, Two tilt,
                                          double step, Indices1 limits, Table phases,
                                          double radius, int width, double beta,
                                          const PartTables& slow, const PartTables& rest,
                                          const Bonds& bonds, Reals x, Reals y, Reals weights, Offsets1 offsets, int wave_nx,
                                          int wave_ny, Indices1 wave_limits) {
    analysis::SliceSample s{};
    s.nx = nx;
    s.ny = ny;
    s.elements = static_cast<int>(phases.shape(0) / 2);
    s.radii = static_cast<int>(phases.shape(1));
    s.radius = radius;
    s.reach_x = static_cast<int>(limits.shape(0)) - 1;
    s.reach_y = s.reach_x >= 0 ? limits.data()[0] : -1;
    s.lx = size.data()[0];
    s.ly = size.data()[1];
    s.wavelength = wavelength;
    s.tilt_x = tilt.data()[0];
    s.tilt_y = tilt.data()[1];
    s.step = step;
    s.atoms = static_cast<std::int64_t>(x.shape(0));
    s.sites = static_cast<int>(bonds.shape(0));
    s.bond_y = static_cast<int>(bonds.shape(1) / 2);
    s.bond_x = static_cast<int>(bonds.shape(2) / 2);
    s.bonds = bonds.data();
    const auto blocks = static_cast<std::int64_t>(offsets.shape(0)) - 1;
    if (s.elements < 1 || phases.shape(0) % 2 != 0 || s.reach_y < 0 || nx <= 3 * s.reach_x ||
        ny <= 3 * s.reach_y || blocks < 1 || blocks % s.kinds() != 0 ||
        y.shape(0) != x.shape(0) || weights.shape(0) != x.shape(0) || width < 2 || width > std::min(nx, ny)) {
        throw std::invalid_argument("multislice: the shape of the arrays");
    }
    if (!(s.lx > 0.0) || !(s.ly > 0.0) || !(wavelength > 0.0) || !(radius > 0.0)) {
        throw std::invalid_argument("multislice: the lengths");
    }
    for (std::size_t h = 0; h < limits.shape(0); ++h) {
        if (limits.data()[h] < 0 || limits.data()[h] > s.reach_y) {
            throw std::invalid_argument("multislice: the limits of the waves");
        }
    }
    s.slow = atom_part(s, slow, (nx + 1) / 2, (ny + 1) / 2);
    s.rest = atom_part(s, rest, nx, ny);
    if (bonds.shape(1) % 2 != 1 || bonds.shape(2) % 2 != 1 || s.bond_x > s.slow.reach_x ||
        s.bond_y > s.slow.reach_y) {
        throw std::invalid_argument("multislice: the waves of the bonds");
    }
    for (std::int64_t b = 0; b < blocks; ++b) {
        if (offsets.data()[b + 1] < offsets.data()[b]) {
            throw std::invalid_argument("multislice: the offsets");
        }
    }
    if (offsets.data()[0] != 0 || offsets.data()[blocks] != s.atoms) {
        throw std::invalid_argument("multislice: the offsets");
    }
    // the reach of the waves along y is that of the column 0
    s.wave_nx = wave_nx;
    s.wave_ny = wave_ny;
    s.wave_reach_x = static_cast<int>(wave_limits.shape(0)) - 1;
    s.wave_reach_y = s.wave_reach_x >= 0 ? wave_limits.data()[0] : -1;
    s.wave_limits = wave_limits.data();
    if (s.wave_reach_y < 0 || wave_nx > nx || wave_ny > ny || wave_nx <= 3 * s.wave_reach_x ||
        wave_ny <= 3 * s.wave_reach_y) {
        throw std::invalid_argument("multislice: the grid of the waves");
    }
    for (std::size_t h = 0; h < wave_limits.shape(0); ++h) {
        if (wave_limits.data()[h] < 0 || wave_limits.data()[h] > s.wave_reach_y) {
            throw std::invalid_argument("multislice: the limits of the waves");
        }
    }
    s.limits = limits.data();
    s.planes = static_cast<int>(blocks / s.kinds());
    s.phases = phases.data();
    s.width = width;
    s.beta = beta;
    s.x = x.data();
    s.y = y.data();
    s.weights = weights.data();
    s.offsets = offsets.data();
    return s;
}

// Checks the probes that start in windows, (n, 2) places and corners, of one spectrum.
template <class Kernel>
void check_probes(const Kernel& k, int nx, int ny, std::size_t rows, std::size_t columns, const Pairs& places,
                  const Corners& corners) {
    bool right = rows == k.rows() && columns == k.columns() && places.shape(0) == corners.shape(0);
    for (std::size_t i = 0; right && i < corners.shape(0); ++i) {
        const std::int32_t* c = corners.data() + 2 * i;
        right = c[0] >= 0 && c[0] < nx && c[1] >= 0 && c[1] < ny;
    }
    if (!right) throw std::invalid_argument("multislice: the probes");
}

using Amplitudes = nb::ndarray<const std::complex<double>, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Turns = nb::ndarray<const std::complex<double>, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Places = nb::ndarray<const std::int32_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

// The probes of a scan as sums of beams; kept is one more than the largest place.
template <class Kernel>
analysis::BeamSum beam_sum(const Kernel& k, const Indices1& columns, const Indices1& rows,
                           const Amplitudes& amplitudes, const Turns& along_x,
                           const Turns& along_y, const Weights& weights, const Places& places) {
    const std::size_t beams = columns.shape(0);
    bool right = rows.shape(0) == beams && amplitudes.shape(0) == beams &&
                 weights.shape(1) == k.rows() && weights.shape(2) == k.columns() &&
                 places.shape(0) == k.rows() && places.shape(1) == k.columns();
    for (std::size_t b = 0; right && b < beams; ++b) {
        right = columns.data()[b] >= 0 && rows.data()[b] >= 0 &&
                static_cast<std::size_t>(columns.data()[b]) < along_x.shape(1) &&
                static_cast<std::size_t>(rows.data()[b]) < along_y.shape(1);
    }
    if (!right) throw std::invalid_argument("multislice: the beams of the probes");
    std::int32_t most = -1;
    for (std::size_t i = 0; i < places.size(); ++i) most = std::max(most, places.data()[i]);
    return {static_cast<std::int64_t>(beams),
            columns.data(),
            rows.data(),
            amplitudes.data(),
            static_cast<int>(along_x.shape(1)),
            static_cast<int>(along_y.shape(1)),
            static_cast<std::int64_t>(along_x.shape(0)),
            static_cast<std::int64_t>(along_y.shape(0)),
            along_x.data(),
            along_y.data(),
            static_cast<std::int64_t>(weights.shape(0)),
            weights.data(),
            static_cast<std::int64_t>(most) + 1,
            places.data()};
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
