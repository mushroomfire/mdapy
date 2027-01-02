// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Bindings of the structure builder.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cstdint>
#include <initializer_list>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "bindings/control.h"
#include "build/crystal.h"
#include "build/packing.h"
#include "build/dislocation_loop.h"
#include "build/enumerate.h"
#include "build/polycrystal.h"
#include "build/sqs.h"
#include "core/buffer.h"
#include "core/index.h"

namespace mdapy::bindings {
namespace {

using Offsets = nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Neighbors = nb::ndarray<const index_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Shells = nb::ndarray<const std::int8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Types = nb::ndarray<const std::int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Values = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Points = nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;
using Matrices = nb::ndarray<const double, nb::shape<-1, 3, 3>, nb::c_contig, nb::device::cpu>;
using Triangles = Matrices;
using Matrix = nb::ndarray<const double, nb::shape<3, 3>, nb::c_contig, nb::device::cpu>;
using Vector3 = nb::ndarray<const double, nb::shape<3>, nb::c_contig, nb::device::cpu>;
using Spans = nb::ndarray<const std::int64_t, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;
using Quaternions = nb::ndarray<const double, nb::shape<-1, 4>, nb::c_contig, nb::device::cpu>;
using Periodic = nb::ndarray<const bool, nb::shape<3>, nb::c_contig, nb::device::cpu>;
using Counts = nb::ndarray<const std::int64_t, nb::shape<3>, nb::c_contig, nb::device::cpu>;

void check_pairs(const Offsets& offsets, const Neighbors& neighbors, const Shells& shell,
                 const Types& type, const Values& weights, int shells) {
    const auto n = static_cast<std::int64_t>(type.shape(0));
    if (static_cast<std::int64_t>(offsets.shape(0)) != n + 1 ||
        offsets.data()[n] != static_cast<std::int64_t>(neighbors.shape(0)) ||
        shell.shape(0) != neighbors.shape(0) ||
        static_cast<int>(weights.shape(0)) != shells) {
        throw std::invalid_argument("the offsets, pairs, shells and weights do not fit");
    }
    for (std::size_t p = 0; p < neighbors.shape(0); ++p) {
        if (neighbors.data()[p] < 0 || neighbors.data()[p] >= n) {
            throw std::invalid_argument("a neighbor index is outside the atoms");
        }
    }
}

double sqs_objective(Offsets offsets, Neighbors neighbors, Shells shell, int shells, Types type,
                     int elements, Values weights) {
    check_pairs(offsets, neighbors, shell, type, weights, shells);
    return build::sqs_objective(static_cast<std::int64_t>(type.shape(0)), offsets.data(),
                                neighbors.data(), shell.data(), shells, elements, type.data(),
                                weights.data());
}

nb::tuple sqs(Offsets offsets, Neighbors neighbors, Shells shell, int shells, Types type,
              int elements, Values weights, std::int64_t steps, double temperature,
              std::uint64_t seed, nb::handle progress, const CancelToken* cancel) {
    check_pairs(offsets, neighbors, shell, type, weights, shells);
    const auto n = static_cast<std::int64_t>(type.shape(0));
    auto* out = new std::vector<std::int32_t>(type.data(), type.data() + n);
    nb::capsule owner(out, [](void* p) noexcept { delete static_cast<std::vector<std::int32_t>*>(p); });
    build::SqsResult result{};
    run_released(
        [&](const Control& control) {
            result = build::sqs(n, offsets.data(), neighbors.data(), shell.data(), shells, elements,
                                out->data(), weights.data(), steps, temperature, seed, control);
        },
        progress, cancel);
    const std::size_t shape[1] = {static_cast<std::size_t>(n)};
    return nb::make_tuple(nb::ndarray<nb::numpy, std::int32_t>(out->data(), 1, shape, owner),
                          result.objective, result.start, result.accepted);
}

// A NumPy array that owns the memory of a buffer, without copying it.
template <class T>
nb::object to_array(Buffer<T>&& values, std::initializer_list<std::size_t> shape) {
    auto* owned = new Buffer<T>(std::move(values));
    nb::capsule owner(owned, [](void* p) noexcept { delete static_cast<Buffer<T>*>(p); });
    return nb::ndarray<nb::numpy, T>(owned->data(), shape.size(), shape.begin(), owner).cast();
}

// Whether offsets rise from 0 to last, one group after another, none empty.
bool splits(const Offsets& offsets, std::int64_t last) {
    if (offsets.shape(0) < 2 || offsets.data()[0] != 0 ||
        offsets.data()[offsets.shape(0) - 1] != last) {
        return false;
    }
    for (std::size_t i = 1; i < offsets.shape(0); ++i) {
        if (offsets.data()[i] <= offsets.data()[i - 1]) {
            return false;
        }
    }
    return true;
}

nb::tuple fill_crystal(Counts counts, Matrix vectors, Offsets plane_rows, Offsets row_atoms,
                       Points fractional, Offsets kinds, nb::handle progress,
                       const CancelToken* cancel) {
    const auto atoms_in_cell = static_cast<std::int64_t>(fractional.shape(0));
    if (static_cast<std::int64_t>(kinds.shape(0)) != atoms_in_cell ||
        !splits(row_atoms, atoms_in_cell) ||
        !splits(plane_rows, static_cast<std::int64_t>(row_atoms.shape(0)) - 1)) {
        throw std::invalid_argument("the planes, rows and atoms do not fit");
    }
    double total = static_cast<double>(atoms_in_cell);
    for (int e = 0; e < 3; ++e) {
        if (counts.data()[e] < 1) {
            throw std::invalid_argument("a crystal has at least one cell along each vector");
        }
        total *= static_cast<double>(counts.data()[e]);
    }
    // far more than any memory, and well below where the counts overflow
    if (total > 1e18) {
        throw InvalidInput("a crystal of so many atoms does not fit in memory");
    }
    for (std::int64_t a = 0; a < atoms_in_cell; ++a) {
        if (kinds.data()[a] < 0) {
            throw std::invalid_argument("a kind is negative");
        }
    }
    build::CrystalFill fill;
    fill.counts = counts.data();
    fill.vectors = vectors.data();
    fill.planes = static_cast<std::int64_t>(plane_rows.shape(0)) - 1;
    fill.plane_rows = plane_rows.data();
    fill.row_atoms = row_atoms.data();
    fill.fractional = fractional.data();
    fill.kinds = kinds.data();
    build::CrystalAtoms atoms;
    run_released([&](const Control& control) { atoms = build::fill_crystal(fill, control); },
                 progress, cancel);
    const std::size_t n = atoms.kind.size();
    return nb::make_tuple(to_array(std::move(atoms.positions), {n, 3}),
                          to_array(std::move(atoms.kind), {n}));
}

nb::tuple fill_grains(Points seeds, Matrices rotations, Values radii, Spans spans, Offsets offsets,
                      Points faces, Matrix cell, Vector3 origin, Points sites, Offsets centers_of,
                      Points centers, int axis, double tolerance, bool copies, double margin,
                      nb::handle progress, const CancelToken* cancel) {
    const auto grains = static_cast<std::int64_t>(seeds.shape(0));
    const auto count = static_cast<std::int64_t>(sites.shape(0));
    const auto middles = static_cast<std::int64_t>(centers.shape(0));
    if (static_cast<std::int64_t>(rotations.shape(0)) != grains ||
        static_cast<std::int64_t>(radii.shape(0)) != grains ||
        static_cast<std::int64_t>(spans.shape(0)) != grains ||
        static_cast<std::int64_t>(offsets.shape(0)) != grains + 1 ||
        offsets.data()[grains] != static_cast<std::int64_t>(faces.shape(0)) ||
        static_cast<std::int64_t>(centers_of.shape(0)) != count || axis < -1 || axis > 2) {
        throw std::invalid_argument("the grains, faces and sites do not fit");
    }
    for (std::int64_t s = 0; s < count; ++s) {
        if (centers_of.data()[s] < 0 || centers_of.data()[s] >= middles) {
            throw std::invalid_argument("a site has no center");
        }
    }
    build::GrainFill fill;
    fill.grains = grains;
    fill.seeds = seeds.data();
    fill.rotations = rotations.data();
    fill.radii = radii.data();
    fill.spans = spans.data();
    fill.offsets = offsets.data();
    fill.faces = faces.data();
    fill.cell = cell.data();
    fill.origin = origin.data();
    fill.sites = count;
    fill.site_positions = sites.data();
    fill.centers_of = centers_of.data();
    fill.centers = middles;
    fill.center_positions = centers.data();
    fill.axis = axis;
    fill.tolerance = tolerance;
    fill.copies = copies;
    fill.margin = margin;
    build::GrainAtoms atoms;
    run_released([&](const Control& control) { atoms = build::fill_grains(fill, control); }, progress,
                 cancel);
    const std::size_t n = atoms.grain.size();
    nb::object copy = nb::none(), edge = nb::none();
    if (copies) {
        copy = to_array(std::move(atoms.copy), {n});
    }
    if (margin >= 0.0) {
        edge = to_array(std::move(atoms.edge), {n});
    }
    return nb::make_tuple(to_array(std::move(atoms.positions), {n, 3}),
                          to_array(std::move(atoms.grain), {n}),
                          to_array(std::move(atoms.site), {n}), copy, edge);
}

// Where packed molecules may be, from the numbers of a region of mdapy.build:
// its shape, whether the outside is meant, its center or lower corner, its upper
// corner, its axis and its radius.
build::Space space_of(const Matrix& matrix, const Vector3& origin, const Periodic& pbc, int shape,
                      bool outside, const Vector3& low, const Vector3& high, int axis,
                      double radius) {
    if (shape < 0 || shape > 3 || axis < 0 || axis > 2) {
        throw std::invalid_argument("no such region");
    }
    const build::Region region{.shape = static_cast<build::Region::Shape>(shape),
                               .outside = outside,
                               .center = {low.data()[0], low.data()[1], low.data()[2]},
                               .axis = axis,
                               .radius = radius,
                               .low = {low.data()[0], low.data()[1], low.data()[2]},
                               .high = {high.data()[0], high.data()[1], high.data()[2]}};
    return build::Space(std::span<const double, 9>(matrix.data(), 9),
                        std::span<const double, 3>(origin.data(), 3),
                        std::span<const bool, 3>(pbc.data(), 3), region);
}

build::Bodies bodies_of(const Offsets& offsets, const Points& local, const Points& centers,
                        const Quaternions& turns) {
    if (!splits(offsets, static_cast<std::int64_t>(local.shape(0))) ||
        centers.shape(0) + 1 != offsets.shape(0) || turns.shape(0) != centers.shape(0)) {
        throw std::invalid_argument("the molecules and their atoms do not fit");
    }
    return {.offsets = {offsets.data(), offsets.shape(0)}, .local = {local.data(), local.size()}};
}

nb::object region_holds(const build::Space& space, Points points) {
    const std::size_t n = points.shape(0);
    Buffer<std::uint8_t> held(n);
    run_released(
        [&](const Control& control) {
            parallel_for(
                static_cast<std::int64_t>(n), 0,
                [&](std::int64_t begin, std::int64_t end) {
                    for (std::int64_t i = begin; i < end; ++i) {
                        held[i] = space.holds(points.data() + 3 * i) ? 1 : 0;
                    }
                },
                control);
        },
        nb::none(), nullptr);
    return to_array(std::move(held), {n});
}

nb::tuple packing_penalty(Offsets offsets, Points local, Points centers, Quaternions turns,
                          Points fixed, const build::Space& space, double tolerance) {
    const build::Bodies bodies = bodies_of(offsets, local, centers, turns);
    const std::size_t n = centers.shape(0);
    Buffer<double> gradient(6 * n);
    const double penalty = build::packing_penalty(
        bodies, {centers.data(), centers.size()}, {turns.data(), turns.size()},
        {fixed.data(), fixed.size()}, space, tolerance, gradient);
    return nb::make_tuple(penalty, to_array(std::move(gradient), {n, 6}));
}

nb::tuple pack(Offsets offsets, Points local, Points centers, Quaternions turns, Points fixed,
               Points sites, const build::Space& space, double tolerance, std::uint64_t seed,
               nb::handle progress, const CancelToken* cancel) {
    const build::Bodies bodies = bodies_of(offsets, local, centers, turns);
    if (sites.shape(0) == 0 || !(tolerance > 0.0)) {
        throw std::invalid_argument("packing needs sites and a positive tolerance");
    }
    build::Packed packed;
    run_released(
        [&](const Control& control) {
            packed = build::pack(bodies, {centers.data(), centers.size()},
                                 {turns.data(), turns.size()}, {fixed.data(), fixed.size()},
                                 {sites.data(), sites.size()}, space, tolerance, seed, control);
        },
        progress, cancel);
    Buffer<double> positions(packed.positions.begin(), packed.positions.end());
    return nb::make_tuple(to_array(std::move(positions), {local.shape(0), 3}), packed.fitted);
}

template <class Array>
auto span_of(const Array& values) {
    return std::span(values.data(), values.size());
}

nb::object loop_displacements(Points points, Points corners, Offsets offsets, Points burgers,
                              Points shifts, double poisson) {
    const std::size_t polygons = burgers.shape(0);
    if (offsets.shape(0) != polygons + 1 ||
        !splits(offsets, static_cast<std::int64_t>(corners.shape(0)))) {
        throw std::invalid_argument("the corners, polygons and Burgers vectors do not fit");
    }
    for (std::size_t p = 0; p < polygons; ++p) {
        if (offsets.data()[p + 1] - offsets.data()[p] < 3) {
            throw std::invalid_argument("a polygon has at least three corners");
        }
    }
    const build::DislocationLoops loops{.corners = span_of(corners),
                                        .offsets = span_of(offsets),
                                        .burgers = span_of(burgers),
                                        .shifts = span_of(shifts),
                                        .poisson = poisson};
    Buffer<double> out(points.size(), 0.0);
    run_released(
        [&](const Control& control) {
            build::add_loop_displacements(loops, span_of(points), std::span(out.data(), out.size()),
                                          control);
        },
        nb::none(), nullptr);
    return to_array(std::move(out), {points.shape(0), 3});
}

nb::object points_inside(Triangles triangles, Points points) {
    Buffer<std::uint8_t> inside(points.shape(0), 0);
    run_released(
        [&](const Control& control) {
            build::points_inside(span_of(triangles), span_of(points),
                                 std::span(inside.data(), inside.size()), control);
        },
        nb::none(), nullptr);
    return to_array(std::move(inside), {points.shape(0)});
}

using Permutations = nb::ndarray<const std::int32_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Allowed = nb::ndarray<const std::uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Bounds = nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// superlattices: a list of (permutations (P, N), translations, allowed (N, K),
// lowest (K,), highest (K,)); returns a list of (labels (M, N), stabilizers
// (M,), complete).
nb::list enumerate_labelings(nb::list superlattices, Permutations exchanges, std::int64_t limit,
                             nb::handle progress, const CancelToken* cancel) {
    const auto species = static_cast<std::int64_t>(exchanges.shape(1));
    if (species < 1 || species > 255 || exchanges.shape(0) < 1) {
        throw std::invalid_argument("the exchanges of species do not fit");
    }
    std::vector<build::Superlattice> lattices;
    // the converted arrays live as long as the search reads them
    std::vector<std::pair<Permutations, Allowed>> held;
    std::vector<std::pair<Bounds, Bounds>> bounds;
    for (nb::handle item : superlattices) {
        const auto given = nb::cast<nb::tuple>(item);
        const auto permutations = nb::cast<Permutations>(given[0]);
        const auto allowed = nb::cast<Allowed>(given[2]);
        const auto lowest = nb::cast<Bounds>(given[3]);
        const auto highest = nb::cast<Bounds>(given[4]);
        const auto sites = static_cast<std::int64_t>(permutations.shape(1));
        const auto translations = nb::cast<std::int64_t>(given[1]);
        if (sites < 1 || static_cast<std::int64_t>(allowed.shape(0)) != sites ||
            static_cast<std::int64_t>(allowed.shape(1)) != species ||
            static_cast<std::int64_t>(lowest.shape(0)) != species ||
            static_cast<std::int64_t>(highest.shape(0)) != species || translations < 1 ||
            translations > static_cast<std::int64_t>(permutations.shape(0))) {
            throw std::invalid_argument("the sites of a superlattice do not fit");
        }
        for (std::size_t p = 0; p < permutations.size(); ++p) {
            if (permutations.data()[p] < 0 || permutations.data()[p] >= sites) {
                throw std::invalid_argument("a permutation leaves the sites");
            }
        }
        held.emplace_back(permutations, allowed);
        bounds.emplace_back(lowest, highest);
        lattices.push_back({.permutations = {permutations.data(), permutations.size()},
                            .sites = sites,
                            .translations = translations,
                            .allowed = {allowed.data(), allowed.size()},
                            .lowest = {lowest.data(), lowest.size()},
                            .highest = {highest.data(), highest.size()}});
    }
    for (std::size_t e = 0; e < exchanges.size(); ++e) {
        if (exchanges.data()[e] < 0 || exchanges.data()[e] >= species) {
            throw std::invalid_argument("an exchange leaves the species");
        }
    }
    std::vector<build::Arrangements> results;
    run_released(
        [&](const Control& control) {
            results = build::enumerate_labelings(lattices, species,
                                                 {exchanges.data(), exchanges.size()}, limit,
                                                 control);
        },
        progress, cancel);
    nb::list out;
    for (std::size_t s = 0; s < results.size(); ++s) {
        const std::size_t count = results[s].stabilizers.size();
        const auto sites = static_cast<std::size_t>(lattices[s].sites);
        auto* labels = new std::vector<std::uint8_t>(std::move(results[s].labels));
        nb::capsule of_labels(labels, [](void* p) noexcept {
            delete static_cast<std::vector<std::uint8_t>*>(p);
        });
        auto* kept = new std::vector<std::int32_t>(std::move(results[s].stabilizers));
        nb::capsule of_kept(kept, [](void* p) noexcept {
            delete static_cast<std::vector<std::int32_t>*>(p);
        });
        const std::size_t shape[2] = {count, sites};
        out.append(nb::make_tuple(
            nb::ndarray<nb::numpy, std::uint8_t>(labels->data(), 2, shape, of_labels),
            nb::ndarray<nb::numpy, std::int32_t>(kept->data(), 1, shape, of_kept),
            results[s].complete));
    }
    return out;
}

}  // namespace

void bind_build(nb::module_& m) {
    m.def("fill_crystal", &fill_crystal, nb::arg("counts"), nb::arg("vectors"),
          nb::arg("plane_rows"), nb::arg("row_atoms"), nb::arg("fractional"), nb::arg("kinds"),
          nb::arg("progress") = nb::none(), nb::arg("cancel").none() = nullptr);
    m.def("enumerate_labelings", &enumerate_labelings, nb::arg("superlattices"),
          nb::arg("exchanges"), nb::arg("limit"), nb::arg("progress") = nb::none(),
          nb::arg("cancel").none() = nullptr);
    m.def("fill_grains", &fill_grains, nb::arg("seeds"), nb::arg("rotations"), nb::arg("radii"),
          nb::arg("spans"), nb::arg("offsets"), nb::arg("faces"), nb::arg("cell"), nb::arg("origin"),
          nb::arg("sites"), nb::arg("centers_of"), nb::arg("centers"), nb::arg("axis"),
          nb::arg("tolerance"), nb::arg("copies"), nb::arg("margin"),
          nb::arg("progress") = nb::none(), nb::arg("cancel").none() = nullptr);
    nb::class_<build::Space>(m, "PackingSpace", "Where the atoms of packed molecules may be")
        .def("holds", &region_holds, nb::arg("points"));
    m.def("packing_space", &space_of, nb::arg("matrix"), nb::arg("origin"), nb::arg("pbc"),
          nb::arg("shape"), nb::arg("outside"), nb::arg("low"), nb::arg("high"), nb::arg("axis"),
          nb::arg("radius"));
    m.def("packing_penalty", &packing_penalty, nb::arg("offsets"), nb::arg("local"),
          nb::arg("centers"), nb::arg("turns"), nb::arg("fixed"), nb::arg("space"),
          nb::arg("tolerance"));
    m.def("pack", &pack, nb::arg("offsets"), nb::arg("local"), nb::arg("centers"), nb::arg("turns"),
          nb::arg("fixed"), nb::arg("sites"), nb::arg("space"), nb::arg("tolerance"),
          nb::arg("seed"), nb::arg("progress") = nb::none(), nb::arg("cancel").none() = nullptr);
    m.def("loop_displacements", &loop_displacements, nb::arg("points"), nb::arg("corners"),
          nb::arg("offsets"), nb::arg("burgers"), nb::arg("shifts"), nb::arg("poisson"));
    m.def("points_inside", &points_inside, nb::arg("triangles"), nb::arg("points"));
    m.def("sqs_objective", &sqs_objective, nb::arg("offsets"), nb::arg("neighbors"),
          nb::arg("shell"), nb::arg("shells"), nb::arg("type"), nb::arg("elements"),
          nb::arg("weights"));
    m.def("sqs", &sqs, nb::arg("offsets"), nb::arg("neighbors"), nb::arg("shell"),
          nb::arg("shells"), nb::arg("type"), nb::arg("elements"), nb::arg("weights"),
          nb::arg("steps"), nb::arg("temperature"), nb::arg("seed"),
          nb::arg("progress") = nb::none(), nb::arg("cancel").none() = nullptr);
}

}  // namespace mdapy::bindings
