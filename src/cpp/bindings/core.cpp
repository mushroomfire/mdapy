// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>

#include "bindings/control.h"
#include "core/buffer.h"
#include "core/hardware.h"
#include "core/parallel.h"
#include "core/philox.h"
#include "core/wrap.h"
#include "monte_carlo/force_bias.h"

namespace mdapy::bindings {
namespace {

using Positions = nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;
using Matrix = nb::ndarray<const double, nb::shape<3, 3>, nb::c_contig, nb::device::cpu>;
using Vector3 = nb::ndarray<const double, nb::shape<3>, nb::c_contig, nb::device::cpu>;
using Flags = nb::ndarray<const bool, nb::shape<3>, nb::c_contig, nb::device::cpu>;

template <class T>
nb::object owned_array(Buffer<T>* values, std::size_t n) {
    nb::capsule owner(values, [](void* p) noexcept { delete static_cast<Buffer<T>*>(p); });
    const std::size_t shape[2] = {n, 3};
    return nb::ndarray<nb::numpy, T>(values->data(), 2, shape, owner).cast();
}

nb::tuple wrap_positions(Positions positions, Matrix matrix, Matrix inverse, Vector3 origin,
                         Flags pbc) {
    const std::size_t n = positions.shape(0);
    auto* wrapped = new Buffer<double>(3 * n);
    auto* image = new Buffer<std::int64_t>(3 * n);
    nb::object first = owned_array(wrapped, n), second = owned_array(image, n);
    bool far = false;
    run_released(
        [&](const Control& control) {
            far = wrap(positions.data(), static_cast<std::int64_t>(n), matrix.data(),
                       inverse.data(), origin.data(), pbc.data(), wrapped->data(), image->data(),
                       control);
        },
        nb::none(), nullptr);
    return nb::make_tuple(first, second, far);
}

using Indices = nb::ndarray<const std::int64_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>;

// The four words of Philox4x64-10 for a counter and a key, for the tests.
nb::tuple philox_block(std::uint64_t c0, std::uint64_t c1, std::uint64_t c2, std::uint64_t c3,
                       std::uint64_t k0, std::uint64_t k1) {
    const random::Block out = random::philox({{c0, c1, c2, c3}}, k0, k1);
    return nb::make_tuple(out.v[0], out.v[1], out.v[2], out.v[3]);
}

// Three Gaussian numbers for each atom of indices, at a draw of a stream.
nb::object normal_noise(Indices indices, std::uint64_t seed, std::uint64_t stream,
                        std::uint64_t draw) {
    const std::size_t n = indices.shape(0);
    auto* out = new Buffer<double>(3 * n);
    nb::object array = owned_array(out, n);
    const std::int64_t* index = indices.data();
    double* values = out->data();
    run_released(
        [&](const Control& control) {
            parallel_for(
                static_cast<std::int64_t>(n), 0,
                [&](std::int64_t begin, std::int64_t end) {
                    for (std::int64_t i = begin; i < end; ++i) {
                        random::normal3(seed, stream, static_cast<std::uint64_t>(index[i]), draw,
                                        values + 3 * i);
                    }
                },
                control);
        },
        nb::none(), nullptr);
    return array;
}

using Triples = nb::ndarray<double, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;
using Masses = nb::ndarray<const double, nb::shape<-1>, nb::c_contig, nb::device::cpu>;

// The steps of the velocity Verlet integrator, atom by atom as NumPy computes
// them, in one pass: velocities += (c forces) / masses, and with dt
// positions += dt velocities after.
void kick_drift(Triples velocities, Positions forces, Masses masses, double c, Triples* positions,
                double dt) {
    const auto n = static_cast<std::int64_t>(velocities.shape(0));
    if (forces.shape(0) != velocities.shape(0) || masses.shape(0) != velocities.shape(0) ||
        (positions != nullptr && positions->shape(0) != velocities.shape(0))) {
        throw std::invalid_argument("the arrays of the atoms differ in length");
    }
    double* v = velocities.data();
    const double* f = forces.data();
    const double* m = masses.data();
    double* x = positions != nullptr ? positions->data() : nullptr;
    nb::gil_scoped_release release;
    parallel_for(n, 0, [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t i = begin; i < end; ++i) {
            for (int k = 0; k < 3; ++k) {
                v[3 * i + k] += (c * f[3 * i + k]) / m[i];
                if (x != nullptr) x[3 * i + k] += dt * v[3 * i + k];
            }
        }
    });
}

// One move of force-bias Monte Carlo of every atom: positions += those drawn, from
// the forces on the atoms, both in the frame of the dynamics. moving: the axes
// of the system along which each moves; most: the largest move of an atom of
// mass lightest.
void force_bias(Triples positions, Positions forces, Masses masses,
                nb::ndarray<const bool, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu> moving,
                Indices indices, Matrix rotation, double most, double lightest, double kt,
                std::uint64_t seed, std::uint64_t draw) {
    const auto n = static_cast<std::int64_t>(positions.shape(0));
    if (forces.shape(0) != positions.shape(0) || masses.shape(0) != positions.shape(0) ||
        moving.shape(0) != positions.shape(0) || indices.shape(0) != positions.shape(0)) {
        throw std::invalid_argument("the arrays of the atoms differ in length");
    }
    double* x = positions.data();
    const double* f = forces.data();
    const double* m = masses.data();
    const bool* free = moving.data();
    const std::int64_t* index = indices.data();
    const double* r = rotation.data();
    nb::gil_scoped_release release;
    parallel_for(n, 0, [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t i = begin; i < end; ++i) {
            const int axes = (free[3 * i] ? 1 : 0) | (free[3 * i + 1] ? 2 : 0) |
                             (free[3 * i + 2] ? 4 : 0);
            double d[3];
            monte_carlo::force_bias_move(seed, static_cast<std::uint64_t>(index[i]), draw, kt,
                                         monte_carlo::reach_of(most, lightest, m[i]), axes, r,
                                         f + 3 * i, d);
            for (int k = 0; k < 3; ++k) x[3 * i + k] += d[k];
        }
    });
}

// The largest over the atoms of the square of how far each moved from built,
// as NumPy sums the squares of an atom and takes the largest; with a map, a
// (3, 3) matrix m and origins lo and lo0, from where a box that changed took
// it, lo + (built - lo0) m.
double largest_step(Positions positions, Positions built,
                    std::optional<nb::ndarray<const double, nb::shape<3, 3>, nb::c_contig,
                                              nb::device::cpu>> map,
                    std::array<double, 3> lo, std::array<double, 3> lo0) {
    if (positions.shape(0) != built.shape(0)) {
        throw std::invalid_argument("the arrays of the atoms differ in length");
    }
    const auto n = static_cast<std::int64_t>(positions.shape(0));
    const double* x = positions.data();
    const double* b = built.data();
    const double* m = map ? map->data() : nullptr;
    nb::gil_scoped_release release;
    return parallel_reduce(
        n, 0, 0.0,
        [&](std::int64_t begin, std::int64_t end) {
            double most = 0.0;
            for (std::int64_t i = begin; i < end; ++i) {
                double d[3];
                if (m == nullptr) {
                    for (int k = 0; k < 3; ++k) d[k] = x[3 * i + k] - b[3 * i + k];
                } else {
                    const double r[3] = {b[3 * i] - lo0[0], b[3 * i + 1] - lo0[1],
                                         b[3 * i + 2] - lo0[2]};
                    for (int k = 0; k < 3; ++k) {
                        d[k] = x[3 * i + k] - lo[static_cast<std::size_t>(k)] -
                               (r[0] * m[k] + r[1] * m[3 + k] + r[2] * m[6 + k]);
                    }
                }
                const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                // a step that is not a number wins, as NumPy's max gives it
                if (std::isnan(r2)) return r2;
                if (r2 > most) most = r2;
            }
            return most;
        },
        [](double a, double b2) { return std::isnan(a) || std::isnan(b2) ? a + b2 : (b2 > a ? b2 : a); });
}

// values[rows] += added, row by row: what the ghosts have added to their atoms.
// values takes no array that would be converted: the sums would go to the copy.
void add_rows(nb::ndarray<double, nb::ndim<2>, nb::c_contig, nb::device::cpu> values,
              nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> rows,
              nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu> added) {
    if (rows.shape(0) != added.shape(0) || values.shape(1) != added.shape(1)) {
        throw std::invalid_argument("the rows added do not fit the values");
    }
    const auto n = static_cast<std::int64_t>(values.shape(0));
    const std::size_t width = values.shape(1);
    for (std::size_t k = 0; k < rows.shape(0); ++k) {
        const std::int64_t row = rows.data()[k];
        if (row < 0 || row >= n) throw std::invalid_argument("a row is outside the values");
        double* to = values.data() + static_cast<std::size_t>(row) * width;
        const double* from = added.data() + k * width;
        for (std::size_t e = 0; e < width; ++e) to[e] += from[e];
    }
}

}  // namespace

void bind_core(nb::module_& m) {
    m.def(
        "kick", [](Triples v, Positions f, Masses masses, double c) {
            kick_drift(v, f, masses, c, nullptr, 0.0);
        },
        nb::arg("velocities"), nb::arg("forces"), nb::arg("masses"), nb::arg("c"));
    m.def(
        "kick_drift",
        [](Triples v, Positions f, Masses masses, double c, Triples x, double dt) {
            kick_drift(v, f, masses, c, &x, dt);
        },
        nb::arg("velocities"), nb::arg("forces"), nb::arg("masses"), nb::arg("c"),
        nb::arg("positions"), nb::arg("dt"));
    m.def("largest_step", &largest_step, nb::arg("positions"), nb::arg("built"),
          nb::arg("map") = nb::none(), nb::arg("lo") = std::array<double, 3>{},
          nb::arg("lo0") = std::array<double, 3>{});
    m.def("add_rows", &add_rows, nb::arg("values").noconvert(), nb::arg("rows"),
          nb::arg("added"));
    m.def("philox", &philox_block, nb::arg("c0"), nb::arg("c1"), nb::arg("c2"), nb::arg("c3"),
          nb::arg("k0"), nb::arg("k1"));
    // positions take no array that would be converted: the moves would go to the copy
    m.def("force_bias", &force_bias, nb::arg("positions").noconvert(), nb::arg("forces"),
          nb::arg("masses"), nb::arg("moving"), nb::arg("indices"), nb::arg("rotation"),
          nb::arg("most"), nb::arg("lightest"), nb::arg("kt"), nb::arg("seed"), nb::arg("draw"));
    m.def("normals", &normal_noise, nb::arg("indices"), nb::arg("seed"), nb::arg("stream"),
          nb::arg("draw"));
    m.def("get_num_threads", &get_num_threads);
    m.def("set_num_threads", &set_num_threads, nb::arg("n"));
    m.def("hardware_threads", &hardware_threads);
    m.def("cpu_name", &cpu_name);
    m.def("memory_bytes", &memory_bytes);
    m.def("default_grain", &default_grain, nb::arg("n"));
    m.def("wrap", &wrap_positions, nb::arg("positions"), nb::arg("matrix"), nb::arg("inverse"),
          nb::arg("origin"), nb::arg("pbc"));

    nb::class_<CancelToken>(m, "CancelToken")
        .def(nb::init<>())
        .def("cancel", &CancelToken::cancel)
        .def("reset", &CancelToken::reset)
        .def_prop_ro("cancelled", &CancelToken::cancelled);
}

}  // namespace mdapy::bindings
