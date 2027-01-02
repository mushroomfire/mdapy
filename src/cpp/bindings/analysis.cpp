// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Bindings of the analyses.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "analysis/bader.h"
#include "analysis/dislocations.h"
#include "analysis/distribution.h"
#include "analysis/elastic_strain.h"
#include "analysis/tessellation.h"
#include "analysis/four_phonon.h"
#include "analysis/geometry.h"
#include "analysis/grain_boundaries.h"
#include "analysis/isosurface.h"
#include "analysis/level_surfaces.h"
#include "analysis/nufft.h"
#include "analysis/nye_tensor.h"
#include "analysis/phonon_scattering.h"
#include "analysis/rings.h"
#include "analysis/quests.h"
#include "analysis/scaled_basis.h"
#include "analysis/soap.h"
#include "neighbor/frames.h"
#include "analysis/steinhardt.h"
#include "analysis/strain.h"
#include "analysis/surface_mesh.h"
#include "analysis/voronoi.h"
#include "analysis/wave_modes.h"
#include "bindings/control.h"
#include "bindings/detector.h"
#include "bindings/diffraction_contrast.h"
#include "bindings/field_evaporation.h"
#include "bindings/frames.h"
#include "bindings/list_view.h"
#include "bindings/multislice.h"
#include "bindings/positron.h"
#include "core/buffer.h"
#include "core/parallel.h"

namespace mdapy::bindings {
namespace {

using Offsets = nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Neighbors = nb::ndarray<const index_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Types = nb::ndarray<const std::int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Vectors = nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;
using Shifts3 = nb::ndarray<const std::int8_t, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;
using Values = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// A one-dimensional NumPy array that owns the memory of a vector.
template <class T, class A>
nb::object as_array(std::vector<T, A>&& values) {
    auto* kept = new std::vector<T, A>(std::move(values));
    nb::capsule owner(kept, [](void* p) noexcept { delete static_cast<std::vector<T, A>*>(p); });
    const std::size_t shape[1] = {kept->size()};
    return nb::ndarray<nb::numpy, T>(kept->data(), 1, shape, owner).cast();
}

// The first count pairs of each atom (all when 0) closer than cutoff (all
// when 0), weighted by weights.
nb::object steinhardt(lists::Positions positions, lists::Matrix matrix, lists::Offsets offsets,
                      lists::Neighbors neighbors, lists::Shifts shifts,
                      lists::Distances distances, std::int64_t sorted, std::int64_t count,
                      double cutoff, std::optional<Values> weights,
                      const std::vector<int>& degrees, bool average, nb::handle progress,
                      const CancelToken* cancel) {
    const neighbor::ListView list = lists::view(positions, matrix, offsets, neighbors, shifts,
                                                distances, sorted, count, cutoff);
    if (weights && weights->shape(0) != neighbors.shape(0)) {
        throw std::invalid_argument("the weights do not fit the pairs");
    }
    const double* weight = weights ? weights->data() : nullptr;
    const auto n = static_cast<std::int64_t>(positions.shape(0));
    auto* q = new double[static_cast<std::size_t>(n) * degrees.size()];
    nb::capsule owner(q, [](void* p) noexcept { delete[] static_cast<double*>(p); });
    const std::size_t shape[2] = {static_cast<std::size_t>(n), degrees.size()};
    nb::object result = nb::ndarray<nb::numpy, double>(q, 2, shape, owner).cast();
    run_released(
        [&](const Control& control) {
            analysis::steinhardt(list, n, weight, degrees, average, q, control);
        },
        progress, cancel);
    return result;
}

// The solid-like bonds of each atom among the pairs steinhardt takes.
nb::object solid_bonds(lists::Positions positions, lists::Matrix matrix, lists::Offsets offsets,
                       lists::Neighbors neighbors, lists::Shifts shifts,
                       lists::Distances distances, std::int64_t sorted, std::int64_t count,
                       double cutoff, std::optional<Values> weights, int degree, double threshold,
                       nb::handle progress, const CancelToken* cancel) {
    const neighbor::ListView list = lists::view(positions, matrix, offsets, neighbors, shifts,
                                                distances, sorted, count, cutoff);
    if (weights && weights->shape(0) != neighbors.shape(0)) {
        throw std::invalid_argument("the weights do not fit the pairs");
    }
    const double* weight = weights ? weights->data() : nullptr;
    const auto n = static_cast<std::int64_t>(positions.shape(0));
    std::vector<std::int32_t> bonds(static_cast<std::size_t>(n));
    run_released(
        [&](const Control& control) {
            analysis::solid_bonds(list, n, weight, degree, threshold, bonds.data(), control);
        },
        progress, cancel);
    return as_array(std::move(bonds));
}

// The bonds are the pairs closer than cutoff, or than the limit of the types
// of their atoms when limits is given.
nb::tuple clusters(lists::Positions positions, lists::Matrix matrix, lists::Offsets offsets,
                      lists::Neighbors neighbors, lists::Shifts shifts,
                      lists::Distances distances, std::int64_t sorted, double cutoff,
                   std::optional<Types> type, std::optional<lists::Limits> limits) {
    neighbor::ListView list =
        lists::view(positions, matrix, offsets, neighbors, shifts, distances, sorted, 0, cutoff);
    const auto n = static_cast<std::int64_t>(positions.shape(0));
    if (limits) {
        if (!type) {
            throw std::invalid_argument("limits need a type for each atom");
        }
        list = lists::with_limits(list, n, *type, *limits);
    }
    for (std::size_t p = 0; p < neighbors.shape(0); ++p) {
        if (neighbors.data()[p] < 0 || neighbors.data()[p] >= n) {
            throw std::invalid_argument("a neighbor index is outside the atoms");
        }
    }
    std::vector<std::int64_t> cluster(static_cast<std::size_t>(n)), sizes(static_cast<std::size_t>(n));
    std::vector<std::int32_t> images(3 * static_cast<std::size_t>(n));
    std::vector<std::uint8_t> spanning(static_cast<std::size_t>(n));
    std::int64_t count;
    {
        nb::gil_scoped_release release;
        count = analysis::clusters(list, n, cluster.data(), sizes.data(), images.data(),
                                   spanning.data());
    }
    sizes.resize(static_cast<std::size_t>(count));
    spanning.resize(static_cast<std::size_t>(count));
    return nb::make_tuple(as_array(std::move(cluster)), as_array(std::move(sizes)),
                          as_array(std::move(images)), as_array(std::move(spanning)));
}

// The bonds are the pairs closer than cutoff, or than the limit of the types
// of their atoms when limits is given.
nb::object bond_angles(lists::Positions positions, lists::Matrix matrix, lists::Offsets offsets,
                      lists::Neighbors neighbors, lists::Shifts shifts,
                      lists::Distances distances, std::int64_t sorted, double cutoff,
                       Types type, int types, int bins, std::optional<lists::Limits> limits,
                       nb::handle progress, const CancelToken* cancel) {
    neighbor::ListView list =
        lists::view(positions, matrix, offsets, neighbors, shifts, distances, sorted, 0, cutoff);
    const auto n = static_cast<std::int64_t>(positions.shape(0));
    if (type.shape(0) != static_cast<std::size_t>(n)) {
        throw std::invalid_argument("type must have one value per atom");
    }
    if (bins < 1 || types < 1) {
        throw std::invalid_argument("bins and types must be at least 1");
    }
    for (std::int64_t i = 0; i < n; ++i) {
        if (type.data()[i] < 0 || type.data()[i] >= types) {
            throw std::invalid_argument("types must be from 0 to types - 1");
        }
    }
    if (limits) {
        list = lists::with_limits(list, n, type, *limits);
    }
    for (std::size_t p = 0; p < neighbors.shape(0); ++p) {
        if (neighbors.data()[p] < 0 || neighbors.data()[p] >= n) {
            throw std::invalid_argument("a neighbor index is outside the atoms");
        }
    }
    const std::size_t pairs = static_cast<std::size_t>(types) * (types + 1) / 2;
    const std::size_t size = static_cast<std::size_t>(types) * pairs * bins;
    auto* counts = new std::int64_t[size];
    nb::capsule owner(counts, [](void* p) noexcept { delete[] static_cast<std::int64_t*>(p); });
    const std::size_t shape[3] = {static_cast<std::size_t>(types), pairs, static_cast<std::size_t>(bins)};
    nb::object result = nb::ndarray<nb::numpy, std::int64_t>(counts, 3, shape, owner).cast();
    run_released(
        [&](const Control& control) {
            analysis::bond_angles(list, n, type.data(), types, bins, counts, control);
        },
        progress, cancel);
    return result;
}

nb::object pair_entropy(lists::Positions positions, lists::Matrix matrix, lists::Offsets offsets,
                      lists::Neighbors neighbors, lists::Shifts shifts,
                      lists::Distances distances, std::int64_t sorted, double cutoff,
                        double sigma, double density, nb::handle progress,
                        const CancelToken* cancel) {
    const neighbor::ListView list =
        lists::view(positions, matrix, offsets, neighbors, shifts, distances, sorted, 0, 0.0);
    if (!(cutoff > 0.0) || !(sigma > 0.0) || !(density >= 0.0)) {
        throw std::invalid_argument("cutoff and sigma must be positive, density not negative");
    }
    const auto n = static_cast<std::int64_t>(positions.shape(0));
    auto* entropy = new double[static_cast<std::size_t>(n)];
    nb::capsule owner(entropy, [](void* p) noexcept { delete[] static_cast<double*>(p); });
    const std::size_t shape[1] = {static_cast<std::size_t>(n)};
    nb::object result = nb::ndarray<nb::numpy, double>(entropy, 1, shape, owner).cast();
    run_released(
        [&](const Control& control) {
            analysis::pair_entropy(list, n, cutoff, sigma, density, entropy, control);
        },
        progress, cancel);
    return result;
}

using Positions3 = nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;
using Matrix3 = nb::ndarray<const double, nb::shape<3, 3>, nb::c_contig, nb::device::cpu>;
using Origin3 = nb::ndarray<const double, nb::shape<3>, nb::c_contig, nb::device::cpu>;
using Periodic = nb::ndarray<const bool, nb::shape<3>, nb::c_contig, nb::device::cpu>;

// The area of each face between two grains on the surface smoothed over radius.
nb::object grain_boundary_areas(Vectors midpoints, Vectors vectors, Offsets pairs, Matrix3 matrix,
                                Origin3 origin, Periodic pbc, double radius, nb::handle progress,
                                const CancelToken* cancel) {
    const auto n = static_cast<std::size_t>(midpoints.shape(0));
    if (vectors.shape(0) != n || pairs.shape(0) != n) {
        throw std::invalid_argument("one vector and one pair for each face");
    }
    std::vector<double> areas(n);
    run_released(
        [&](const Control& control) {
            analysis::projected_areas({.midpoints = {midpoints.data(), 3 * n},
                                       .vectors = {vectors.data(), 3 * n},
                                       .pairs = {pairs.data(), n}},
                                      {.matrix = std::span<const double, 9>(matrix.data(), 9),
                                       .origin = std::span<const double, 3>(origin.data(), 3),
                                       .pbc = std::span<const bool, 3>(pbc.data(), 3)},
                                      radius, areas, control);
        },
        progress, cancel);
    return as_array(std::move(areas));
}

nb::tuple voronoi(Positions3 positions, Matrix3 matrix, Origin3 origin, Periodic pbc,
                  double face_threshold, double relative_face_threshold, double edge_threshold,
                  bool faces, bool polyhedra, nb::handle progress, const CancelToken* cancel) {
    const auto n = static_cast<std::int64_t>(positions.shape(0));
    analysis::VoronoiCells cells;
    run_released(
        [&](const Control& control) {
            cells = analysis::voronoi(positions.data(), n, matrix.data(), origin.data(), pbc.data(),
                                      {face_threshold, relative_face_threshold, edge_threshold},
                                      faces, polyhedra, control);
        },
        progress, cancel);
    nb::object shapes = nb::none();
    if (polyhedra) {
        shapes = nb::make_tuple(
            as_array(std::move(cells.vertices)), as_array(std::move(cells.vertex_offsets)),
            as_array(std::move(cells.face_offsets)), as_array(std::move(cells.corner_offsets)),
            as_array(std::move(cells.corners)), as_array(std::move(cells.face_neighbors)),
            as_array(std::move(cells.face_areas)));
    }
    nb::object found = nb::none();
    if (faces) {
        found = nb::make_tuple(as_array(std::move(cells.offsets)),
                               as_array(std::move(cells.neighbors)),
                               as_array(std::move(cells.shifts)), as_array(std::move(cells.areas)),
                               as_array(std::move(cells.edges)));
    }
    return nb::make_tuple(as_array(std::move(cells.volumes)), as_array(std::move(cells.radii)),
                          as_array(std::move(cells.coordination)), found, shapes);
}

// The Delaunay tetrahedra of the vertices of Voronoi cells, for the tests of
// the tessellation: atoms (T, 4), shifts (T, 4, 3), neighbors (T, 4), sides
// (T, 4) and whether an atom met its own image; window as voronoi_vertices.
nb::tuple delaunay_tetrahedra(Positions3 positions, Matrix3 matrix, Origin3 origin,
                              Periodic pbc, double window) {
    const auto n = static_cast<std::int64_t>(positions.shape(0));
    analysis::Tetrahedra tetrahedra;
    run_released(
        [&](const Control& control) {
            tetrahedra = analysis::delaunay(
                analysis::voronoi_vertices(positions.data(), n, matrix.data(), origin.data(),
                                           pbc.data(), control, window),
                control);
        },
        nb::none(), nullptr);
    const bool repeated = tetrahedra.repeated;
    return nb::make_tuple(as_array(std::move(tetrahedra.atoms)),
                          as_array(std::move(tetrahedra.shifts)),
                          as_array(std::move(tetrahedra.neighbors)),
                          as_array(std::move(tetrahedra.sides)), repeated);
}

nb::tuple surface_mesh(Positions3 positions, Positions3 jittered, Matrix3 matrix,
                       Origin3 origin, Periodic pbc, double radius, int smoothing, bool regions,
                       nb::handle progress, const CancelToken* cancel) {
    const auto n = static_cast<std::int64_t>(positions.shape(0));
    if (static_cast<std::int64_t>(jittered.shape(0)) != n) {
        throw std::invalid_argument("positions and jittered must have the same atoms");
    }
    analysis::SurfaceMesh mesh;
    analysis::Regions found;
    double solid_volume = 0.0;
    run_released(
        [&](const Control& control) {
            const analysis::Tetrahedra tetrahedra = analysis::delaunay(
                analysis::voronoi_vertices(jittered.data(), n, matrix.data(), origin.data(),
                                           pbc.data(), stage(control, 0, 4)),
                stage(control, 1, 4));
            if (tetrahedra.repeated) {
                throw std::invalid_argument("an atom meets its own periodic image");
            }
            mesh = analysis::alpha_shape(tetrahedra, n, positions.data(), jittered.data(),
                                         matrix.data(), radius, stage(control, 2, 4));
            for (std::size_t t = 0; t < mesh.solid.size(); ++t) {
                solid_volume += mesh.solid[t] != 0 ? mesh.volumes[t] : 0.0;
            }
            if (regions) {
                found = analysis::surface_regions(tetrahedra, mesh);
            }
            analysis::smooth_mesh(mesh, matrix.data(), smoothing, stage(control, 3, 4));
        },
        progress, cancel);
    nb::object table = nb::none();
    if (regions) {
        table = nb::make_tuple(as_array(std::move(found.faces)), as_array(std::move(found.solid)),
                               as_array(std::move(found.exterior)),
                               as_array(std::move(found.periodic)),
                               as_array(std::move(found.volumes)));
    }
    return nb::make_tuple(as_array(std::move(mesh.atoms)), as_array(std::move(mesh.vertices)),
                          as_array(std::move(mesh.faces)), as_array(std::move(mesh.shifts)),
                          solid_volume, table);
}

nb::tuple dislocation_analysis(Positions3 positions, Positions3 jittered, Matrix3 matrix,
                               Matrix3 inverse, Origin3 origin, Periodic pbc, int crystal,
                               bool defects, int max_circuit, int stretch, double separation,
                               int smoothing, int mesh_smoothing, bool interface, bool low_ca,
                               bool core, nb::handle progress, const CancelToken* cancel) {
    const auto n = static_cast<std::int64_t>(positions.shape(0));
    if (static_cast<std::int64_t>(jittered.shape(0)) != n) {
        throw std::invalid_argument("positions and jittered must have the same atoms");
    }
    analysis::DislocationOptions options;
    options.crystal = crystal;
    options.defects = defects;
    options.max_circuit = max_circuit;
    options.stretch = stretch;
    options.separation = separation;
    options.smoothing = smoothing;
    options.mesh_smoothing = mesh_smoothing;
    options.interface = interface;
    options.low_ca = low_ca;
    options.core = core;
    analysis::Dislocations found;
    run_released(
        [&](const Control& control) {
            found = analysis::dislocation_analysis(positions.data(), jittered.data(), n,
                                                   matrix.data(), inverse.data(), origin.data(),
                                                   pbc.data(), options, control);
        },
        progress, cancel);
    std::vector<double> points, burgers;
    std::vector<std::int64_t> offsets = {0}, cluster, ends;
    std::vector<std::uint8_t> closed;
    for (const auto& s : found.network.segments) {
        points.insert(points.end(), s.points.begin(), s.points.end());
        offsets.push_back(static_cast<std::int64_t>(points.size() / 3));
        burgers.insert(burgers.end(), s.burgers.begin(), s.burgers.end());
        cluster.push_back(s.cluster);
        ends.insert(ends.end(), s.junctions.begin(), s.junctions.end());
        closed.push_back(s.closed ? 1 : 0);
    }
    return nb::make_tuple(
        as_array(std::move(found.structures.structure)), as_array(std::move(found.clusters.cluster)),
        as_array(std::move(found.clusters.structure)), as_array(std::move(found.clusters.size)),
        as_array(std::move(found.clusters.orientation)), as_array(std::move(points)),
        as_array(std::move(offsets)), as_array(std::move(burgers)), as_array(std::move(cluster)),
        as_array(std::move(ends)), as_array(std::move(closed)), found.network.junctions,
        as_array(std::move(found.defects.atoms)), as_array(std::move(found.defects.vertices)),
        as_array(std::move(found.defects.faces)), as_array(std::move(found.defects.shifts)),
        as_array(std::move(found.interface.atoms)), as_array(std::move(found.interface.vertices)),
        as_array(std::move(found.interface.faces)),
        as_array(std::move(found.interface.shifts)), as_array(std::move(found.spatial)),
        as_array(std::move(found.core)));
}

nb::object soap(Types species, int species_count, Vectors positions, Matrix3 matrix,
                Offsets offsets, Neighbors neighbors, Shifts3 shifts, int n_max, int l_max,
                double eta, Values alphas, Values betas, bool crossover, nb::handle progress,
                const CancelToken* cancel) {
    const auto n = static_cast<std::int64_t>(positions.shape(0));
    if (static_cast<std::int64_t>(species.shape(0)) != n ||
        static_cast<std::int64_t>(offsets.shape(0)) != n + 1 ||
        neighbors.shape(0) != shifts.shape(0)) {
        throw std::invalid_argument("species, positions and neighbors do not match");
    }
    analysis::SoapBasis basis;
    basis.n_max = n_max;
    basis.l_max = l_max;
    basis.eta = eta;
    basis.alphas.assign(alphas.data(), alphas.data() + alphas.shape(0));
    basis.betas.assign(betas.data(), betas.data() + betas.shape(0));
    basis.crossover = crossover;
    const std::int64_t dimension = analysis::soap_dimension(basis, species_count);
    std::vector<double> found;
    run_released(
        [&](const Control& control) {
            found = analysis::soap(basis, species_count, species.data(), n, positions.data(),
                                   matrix.data(), offsets.data(), neighbors.data(),
                                   shifts.data(), control);
        },
        progress, cancel);
    auto* values = new std::vector<double>(std::move(found));
    nb::capsule owner(values, [](void* v) noexcept { delete static_cast<std::vector<double>*>(v); });
    const std::size_t shape[2] = {static_cast<std::size_t>(n), static_cast<std::size_t>(dimension)};
    return nb::ndarray<nb::numpy, double>(values->data(), 2, shape, owner).cast();
}

// The descriptor of QUESTS of each atom.
nb::object quests(int k, double cutoff, Vectors positions, Matrix3 matrix, Offsets offsets,
                  Neighbors neighbors, Shifts3 shifts, nb::handle progress,
                  const CancelToken* cancel) {
    const auto n = static_cast<std::int64_t>(positions.shape(0));
    if (static_cast<std::int64_t>(offsets.shape(0)) != n + 1 ||
        neighbors.shape(0) != shifts.shape(0)) {
        throw std::invalid_argument("positions and neighbors do not match");
    }
    if (k < 1 || !(cutoff > 0)) {
        throw std::invalid_argument("k must be positive and cutoff above zero");
    }
    std::vector<double> found;
    run_released(
        [&](const Control& control) {
            found = analysis::quests(k, cutoff, n, positions.data(), matrix.data(),
                                     offsets.data(), neighbors.data(), shifts.data(), control);
        },
        progress, cancel);
    auto* values = new std::vector<double>(std::move(found));
    nb::capsule owner(values, [](void* v) noexcept { delete static_cast<std::vector<double>*>(v); });
    const std::size_t shape[2] = {static_cast<std::size_t>(n), static_cast<std::size_t>(2 * k - 1)};
    return nb::ndarray<nb::numpy, double>(values->data(), 2, shape, owner).cast();
}

using Points = nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

// log sum_j exp(-|x_i - y_j|^2 / (2 bandwidth^2)) for each point x_i.
nb::object log_gaussian_sums(Points x, Points y, double bandwidth, nb::handle progress,
                             const CancelToken* cancel) {
    if (x.shape(1) != y.shape(1) || y.shape(0) == 0 || !(bandwidth > 0)) {
        throw std::invalid_argument("points of one dimension, a reference and a bandwidth above zero");
    }
    const auto m = static_cast<std::int64_t>(x.shape(0));
    std::vector<double> found;
    run_released(
        [&](const Control& control) {
            found = analysis::log_gaussian_sums(m, x.data(), static_cast<std::int64_t>(y.shape(0)),
                                                y.data(), static_cast<std::int64_t>(x.shape(1)),
                                                bandwidth, control);
        },
        progress, cancel);
    return as_array(std::move(found));
}

// The descriptor in a fixed basis on distances scaled by the radii of each pair.
nb::object scaled_basis(Types species, int species_count, Values radii, Vectors positions,
                        Matrix3 matrix, Offsets offsets, Neighbors neighbors, Shifts3 shifts,
                        int radial, int angular, int l_max, int chemical, double cutoff,
                        double angular_cutoff, nb::handle progress, const CancelToken* cancel) {
    const auto n = static_cast<std::int64_t>(positions.shape(0));
    if (static_cast<std::int64_t>(species.shape(0)) != n ||
        static_cast<std::int64_t>(offsets.shape(0)) != n + 1 ||
        neighbors.shape(0) != shifts.shape(0) ||
        static_cast<std::int64_t>(radii.shape(0)) != species_count) {
        throw std::invalid_argument("species, radii, positions and neighbors do not match");
    }
    if (radial < 1 || angular < 0 || l_max < 0 || chemical < 0 || !(cutoff > 0) ||
        !(angular_cutoff > 0) || angular_cutoff > cutoff) {
        throw std::invalid_argument("the basis needs radial functions and cutoffs above zero");
    }
    analysis::ScaledBasis basis;
    basis.radial = radial;
    basis.angular = angular;
    basis.l_max = l_max;
    basis.chemical = chemical;
    basis.cutoff = cutoff;
    basis.angular_cutoff = angular_cutoff;
    const std::int64_t dimension = analysis::scaled_basis_dimension(basis, species_count);
    std::vector<double> found;
    run_released(
        [&](const Control& control) {
            found = analysis::scaled_basis(basis, species_count, species.data(), radii.data(), n,
                                           positions.data(), matrix.data(), offsets.data(),
                                           neighbors.data(), shifts.data(), control);
        },
        progress, cancel);
    auto* values = new std::vector<double>(std::move(found));
    nb::capsule owner(values, [](void* v) noexcept { delete static_cast<std::vector<double>*>(v); });
    const std::size_t shape[2] = {static_cast<std::size_t>(n), static_cast<std::size_t>(dimension)};
    return nb::ndarray<nb::numpy, double>(values->data(), 2, shape, owner).cast();
}

// The mean power spectrum of each of many frames.
nb::object soap_frames(Types species, int species_count, frames::Starts starts, frames::Positions positions,
                       frames::Matrices matrices, frames::Origins origins, frames::Flags pbc, double cutoff,
                       int n_max, int l_max, double eta, Values alphas, Values betas, bool crossover,
                       nb::handle progress, const CancelToken* cancel) {
    const neighbor::Frames all = frames::of(starts, positions, matrices, origins, pbc);
    if (species.shape(0) != positions.shape(0)) {
        throw std::invalid_argument("species must have one value per atom");
    }
    analysis::SoapBasis basis;
    basis.n_max = n_max;
    basis.l_max = l_max;
    basis.eta = eta;
    basis.alphas.assign(alphas.data(), alphas.data() + alphas.shape(0));
    basis.betas.assign(betas.data(), betas.data() + betas.shape(0));
    basis.crossover = crossover;
    const std::int64_t dimension = analysis::soap_dimension(basis, species_count);
    std::vector<double> found;
    run_released(
        [&](const Control& control) {
            found = analysis::soap_frames(basis, species_count, species.data(), all, cutoff, control);
        },
        progress, cancel);
    auto* values = new std::vector<double>(std::move(found));
    nb::capsule owner(values, [](void* v) noexcept { delete static_cast<std::vector<double>*>(v); });
    const std::size_t shape[2] = {static_cast<std::size_t>(all.count), static_cast<std::size_t>(dimension)};
    return nb::ndarray<nb::numpy, double>(values->data(), 2, shape, owner).cast();
}

nb::tuple find_rings(Offsets offsets, Offsets other,
                     nb::ndarray<const std::int32_t, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu> shifts,
                     int min_size, int max_size, nb::handle progress, const CancelToken* cancel) {
    analysis::RingBonds bonds;
    bonds.n = static_cast<std::int64_t>(offsets.shape(0)) - 1;
    if (bonds.n < 0 || static_cast<std::size_t>(offsets.data()[bonds.n]) != other.shape(0) ||
        other.shape(0) != shifts.shape(0)) {
        throw std::invalid_argument("offsets, other and shifts do not match");
    }
    bonds.offsets = offsets.data();
    bonds.other = other.data();
    bonds.shifts = shifts.data();
    analysis::Rings found;
    run_released(
        [&](const Control& control) {
            found = analysis::find_rings(bonds, min_size, max_size, control);
        },
        progress, cancel);
    return nb::make_tuple(as_array(std::move(found.atoms)), as_array(std::move(found.shifts)),
                          as_array(std::move(found.starts)));
}

nb::tuple isosurface(nb::ndarray<const double, nb::ndim<3>, nb::c_contig, nb::device::cpu> values,
                     Periodic pbc, double level, bool left_handed) {
    const std::array<std::int64_t, 3> n = {static_cast<std::int64_t>(values.shape(0)),
                                           static_cast<std::int64_t>(values.shape(1)),
                                           static_cast<std::int64_t>(values.shape(2))};
    analysis::Isosurface found;
    {
        nb::gil_scoped_release release;
        found = analysis::isosurface(values.data(), n, pbc.data(), level, left_handed);
    }
    return nb::make_tuple(as_array(std::move(found.vertices)), as_array(std::move(found.faces)),
                          as_array(std::move(found.shifts)));
}

nb::tuple basins(nb::ndarray<const double, nb::ndim<3>, nb::c_contig, nb::device::cpu> reference,
                 nb::ndarray<const double, nb::ndim<4>, nb::c_contig, nb::device::cpu> integrands,
                 nb::ndarray<const std::int32_t, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu> offsets,
                 nb::ndarray<const double, nb::shape<-1>, nb::c_contig, nb::device::cpu> weights,
                 double vacuum, nb::handle progress, const CancelToken* cancel) {
    const std::array<std::int64_t, 3> n = {static_cast<std::int64_t>(reference.shape(0)),
                                           static_cast<std::int64_t>(reference.shape(1)),
                                           static_cast<std::int64_t>(reference.shape(2))};
    for (int d = 0; d < 3; ++d)
        if (static_cast<std::int64_t>(integrands.shape(static_cast<std::size_t>(d) + 1)) != n[static_cast<std::size_t>(d)])
            throw std::invalid_argument("the integrands on the grid of the reference");
    if (offsets.shape(0) != weights.shape(0)) throw std::invalid_argument("a weight for each offset");
    const int count = static_cast<int>(integrands.shape(0));
    analysis::Basins found;
    run_released(
        [&](const Control& control) {
            found = analysis::basins(reference.data(), integrands.data(), count, n, offsets.data(),
                                     weights.data(), static_cast<int>(offsets.shape(0)), vacuum, control);
        },
        progress, cancel);
    // the sums (maxima, count + 1) flat
    return nb::make_tuple(as_array(std::move(found.maxima)), as_array(std::move(found.sums)),
                          as_array(std::move(found.vacuum)));
}

nb::tuple elastic_strain(Positions3 positions, Matrix3 matrix, Matrix3 inverse, Origin3 origin,
                         Periodic pbc, int crystal, double a, double axial, nb::handle progress,
                         const CancelToken* cancel) {
    const auto n = static_cast<std::int64_t>(positions.shape(0));
    analysis::ElasticStrainOptions options;
    options.crystal = crystal;
    options.a = a;
    options.axial = axial;
    analysis::ElasticStrain found;
    run_released(
        [&](const Control& control) {
            found = analysis::elastic_strain(positions.data(), n, matrix.data(), inverse.data(),
                                             origin.data(), pbc.data(), options, control);
        },
        progress, cancel);
    return nb::make_tuple(as_array(std::move(found.structure)), as_array(std::move(found.strain)));
}

// The pairs are those of the atoms within a cutoff; the ideal vectors of the
// sites of the perfect crystal come one site after the other.
nb::tuple nye_tensor(Positions3 positions, Matrix3 matrix, Offsets offsets, Neighbors neighbors,
                     Shifts3 shifts, Offsets ideal_offsets, Positions3 ideal, double cosine,
                     nb::handle progress, const CancelToken* cancel) {
    analysis::NyeInput input;
    input.n = static_cast<std::int64_t>(positions.shape(0));
    input.sites = static_cast<std::int64_t>(ideal_offsets.shape(0)) - 1;
    if (offsets.shape(0) != positions.shape(0) + 1 || shifts.shape(0) != neighbors.shape(0) ||
        offsets.data()[input.n] != static_cast<std::int64_t>(neighbors.shape(0)) ||
        input.sites < 1 ||
        ideal_offsets.data()[input.sites] != static_cast<std::int64_t>(ideal.shape(0))) {
        throw std::invalid_argument("the pairs do not fit the atoms");
    }
    input.positions = positions.data();
    input.matrix = matrix.data();
    input.offsets = offsets.data();
    input.neighbors = neighbors.data();
    input.shifts = shifts.data();
    input.ideal_offsets = ideal_offsets.data();
    input.ideal = ideal.data();
    input.cosine = cosine;
    analysis::NyeOutput found;
    run_released([&](const Control& control) { found = analysis::nye_tensor(input, control); },
                 progress, cancel);
    return nb::make_tuple(as_array(std::move(found.correspondence)),
                          as_array(std::move(found.gradient)), as_array(std::move(found.matched)));
}

using Doubles = nb::ndarray<const double, nb::c_contig, nb::device::cpu>;
using Int3 = nb::ndarray<const std::int64_t, nb::shape<3>, nb::c_contig, nb::device::cpu>;
using Double3 = nb::ndarray<const double, nb::shape<3>, nb::c_contig, nb::device::cpu>;
using Tetrahedra = nb::ndarray<const std::int64_t, nb::shape<-1, 4>, nb::c_contig, nb::device::cpu>;

// The complex numbers of an array of float64 pairs, real and imaginary.
const std::complex<double>* complex_data(const Doubles& values) {
    return reinterpret_cast<const std::complex<double>*>(values.data());
}

using Integers = nb::ndarray<const std::int64_t, nb::c_contig, nb::device::cpu>;

// Throws unless every index of an array lies in [0, limit).
void check_indices(const Integers& indices, std::int64_t limit, const char* message) {
    for (std::size_t i = 0; i < indices.size(); ++i) {
        if (indices.data()[i] < 0 || indices.data()[i] >= limit) {
            throw std::invalid_argument(message);
        }
    }
}

// The pairs q', q'' of a mesh of frequencies (N, b) for q of frequencies
// levels (b).
analysis::PhononTriplets phonon_triplets(const Doubles& frequencies, const Doubles& levels,
                                         const Integers& second, const Integers& third,
                                         double live) {
    if (frequencies.ndim() != 2 || second.size() != third.size() ||
        levels.size() != frequencies.shape(1)) {
        throw std::invalid_argument("phonon triplets: arrays of inconsistent sizes");
    }
    const auto points = static_cast<std::int64_t>(frequencies.shape(0));
    const char* outside = "phonon triplets: a wave vector is no point of the mesh";
    check_indices(second, points, outside);
    check_indices(third, points, outside);
    return {frequencies.data(), static_cast<std::int64_t>(frequencies.shape(1)),
            levels.data(),      static_cast<std::int64_t>(second.size()),
            second.data(),      third.data(),
            live};
}

// The weights of the deltas of the conservation of energy of the triplets,
// each (count, modes of q', of q'', of q); the third None unless asked for.
nb::tuple triplet_weights(analysis::TripletWeights&& weights, const Integers& second,
                          const Doubles& frequencies) {
    const std::size_t b = frequencies.shape(1);
    const nb::tuple shape = nb::make_tuple(second.size(), b, b, b);
    return nb::make_tuple(as_array(std::move(weights.joined)).attr("reshape")(shape),
                          as_array(std::move(weights.parted)).attr("reshape")(shape),
                          weights.whole.empty()
                              ? nb::object(nb::none())
                              : as_array(std::move(weights.whole)).attr("reshape")(shape));
}

// The tetrahedra around a point of a mesh of frequencies (N, b).
analysis::TetrahedronStar tetrahedron_star(const Doubles& frequencies, const Int3& counts,
                                           const Integers& steps, const Tetrahedra& corners,
                                           const Doubles& times) {
    analysis::TetrahedronStar star{};
    std::copy(counts.data(), counts.data() + 3, star.counts);
    star.steps = steps.data();
    star.points = static_cast<std::int64_t>(steps.size() / 3);
    star.corners = corners.data();
    star.times = times.data();
    star.count = static_cast<std::int64_t>(corners.shape(0));
    if (times.size() != corners.shape(0) || star.counts[0] < 1 || star.counts[1] < 1 ||
        star.counts[2] < 1 ||
        star.counts[0] * star.counts[1] * star.counts[2] !=
            static_cast<std::int64_t>(frequencies.shape(0))) {
        throw std::invalid_argument("tetrahedra: arrays of inconsistent sizes");
    }
    for (std::size_t i = 0; i < corners.size(); ++i) {
        if (corners.data()[i] < 0 || corners.data()[i] >= star.points) {
            throw std::invalid_argument("tetrahedra: a corner is no point");
        }
    }
    return star;
}

nb::tuple tetrahedron_triplet_weights(Doubles frequencies, Doubles levels, Integers second,
                                      Integers third, double live, Int3 counts, Integers steps,
                                      Tetrahedra corners, Doubles times, double same, bool whole) {
    const analysis::PhononTriplets triplets =
        phonon_triplets(frequencies, levels, second, third, live);
    const analysis::TetrahedronStar star =
        tetrahedron_star(frequencies, counts, steps, corners, times);
    analysis::TripletWeights weights;
    run_released(
        [&](const Control& control) {
            weights = analysis::tetrahedron_triplet_weights(triplets, star, same, whole, control);
        },
        nb::none(), nullptr);
    return triplet_weights(std::move(weights), second, frequencies);
}

// Those of elastic scattering to points, (count, modes there, modes of q).
nb::object tetrahedron_weights(Doubles frequencies, Doubles levels, Integers points, double live,
                               Int3 counts, Integers steps, Tetrahedra corners, Doubles times,
                               double same) {
    const analysis::PhononTriplets triplets =
        phonon_triplets(frequencies, levels, points, points, live);
    const analysis::TetrahedronStar star =
        tetrahedron_star(frequencies, counts, steps, corners, times);
    std::vector<double> weights;
    run_released(
        [&](const Control& control) {
            weights = analysis::tetrahedron_weights(triplets, star, same, control);
        },
        nb::none(), nullptr);
    return as_array(std::move(weights))
        .attr("reshape")(points.size(), frequencies.shape(1), frequencies.shape(1));
}

nb::tuple gaussian_triplet_weights(Doubles frequencies, Doubles levels, Integers second,
                                   Integers third, double live, double sigma, bool whole) {
    const analysis::PhononTriplets triplets =
        phonon_triplets(frequencies, levels, second, third, live);
    analysis::TripletWeights weights;
    run_released(
        [&](const Control& control) {
            weights = analysis::gaussian_triplet_weights(triplets, sigma, whole, control);
        },
        nb::none(), nullptr);
    return triplet_weights(std::move(weights), second, frequencies);
}

// The bonds of third order force constants among n atoms on a mesh.
analysis::CubicBonds cubic_bonds(std::int64_t n, const Int3& counts, const Integers& pair_offsets,
                                 const Integers& steps) {
    analysis::CubicBonds bonds{};
    bonds.atoms = n;
    std::copy(counts.data(), counts.data() + 3, bonds.counts);
    bonds.pair_offsets = pair_offsets.data();
    bonds.steps = steps.data();
    const std::int64_t* offsets = pair_offsets.data();
    if (n < 1 || pair_offsets.size() != static_cast<std::size_t>(n * n + 1) || offsets[0] != 0 ||
        !std::is_sorted(offsets, offsets + n * n + 1) ||
        3 * static_cast<std::size_t>(offsets[n * n]) != steps.size() || bonds.counts[0] < 1 ||
        bonds.counts[1] < 1 || bonds.counts[2] < 1) {
        throw std::invalid_argument("cubic force constants: arrays of inconsistent sizes");
    }
    return bonds;
}

// Complex arrays come and go as float64 pairs. q is a point of the mesh, or
// (3) a wave vector.
template <class Point>
nb::object fold_constants(Int3 counts, Integers pair_offsets, Integers steps, Integers offsets,
                          Integers atoms, Integers cells, Doubles values, Point q,
                          Doubles vectors) {
    const auto modes = static_cast<std::int64_t>(vectors.shape(0));
    const analysis::CubicBonds bonds = cubic_bonds(modes / 3, counts, pair_offsets, steps);
    const std::size_t terms = atoms.size();
    if (vectors.size() != 2 * vectors.shape(0) * vectors.shape(0) ||
        offsets.size() != steps.size() / 3 + 1 || offsets.data()[0] != 0 ||
        !std::is_sorted(offsets.data(), offsets.data() + offsets.size()) ||
        static_cast<std::size_t>(offsets.data()[offsets.size() - 1]) != terms ||
        cells.size() != 3 * terms || values.size() != 27 * terms) {
        throw std::invalid_argument("fold_constants: arrays of inconsistent sizes");
    }
    check_indices(atoms, modes / 3, "fold_constants: an atom is not in the cell");
    std::vector<double> folded;
    run_released(
        [&](const Control& control) {
            const analysis::CubicTerms parts{offsets.data(), atoms.data(), cells.data(),
                                             values.data()};
            if constexpr (std::is_same_v<Point, std::int64_t>) {
                folded = analysis::fold_constants(bonds, parts, q, complex_data(vectors), control);
            } else {
                folded = analysis::fold_constants_at(bonds, parts, q.data(), complex_data(vectors),
                                                     control);
            }
        },
        nb::none(), nullptr);
    return as_array(std::move(folded));
}

nb::tuple three_phonon_rates(Doubles frequencies, Doubles levels, Integers second, Integers third,
                              double live, Int3 counts, Integers pair_offsets, Integers steps,
                              Doubles folded, Doubles joined, Doubles parted,
                              std::optional<Doubles> whole, Doubles times,
                              Doubles vectors, Doubles occupations, double degenerate) {
    const analysis::PhononTriplets triplets =
        phonon_triplets(frequencies, levels, second, third, live);
    const std::size_t points = frequencies.shape(0), b = frequencies.shape(1);
    const analysis::CubicBonds bonds =
        cubic_bonds(triplets.modes / 3, counts, pair_offsets, steps);
    const std::size_t weights = second.size() * b * b * b;
    // blocks of 8 modes, 9 pairs of axes, 8 complex numbers
    if (b % 3 != 0 || folded.size() != (b + 7) / 8 * (steps.size() / 3) * 9 * 16 ||
        joined.size() != weights || parted.size() != weights ||
        (whole && whole->size() != weights) || times.size() != second.size() ||
        vectors.size() != 2 * points * b * b || occupations.ndim() != 3 ||
        occupations.size() != occupations.shape(0) * points * b ||
        static_cast<std::size_t>(bonds.counts[0] * bonds.counts[1] * bonds.counts[2]) != points) {
        throw std::invalid_argument("three_phonon_rates: arrays of inconsistent sizes");
    }
    analysis::ScatteringRates found;
    run_released(
        [&](const Control& control) {
            found = analysis::three_phonon_rates(
                triplets, bonds, folded.data(), joined.data(), parted.data(),
                whole ? whole->data() : nullptr, times.data(), complex_data(vectors),
                occupations.data(), static_cast<std::int64_t>(occupations.shape(0)), degenerate,
                control);
        },
        nb::none(), nullptr);
    const std::size_t temperatures = occupations.shape(0);
    nb::object rates =
        as_array(std::move(found.rates)).attr("reshape")(nb::make_tuple(temperatures, b));
    if (!whole) {
        return nb::make_tuple(rates, nb::none(), nb::none());
    }
    const nb::tuple shape = nb::make_tuple(second.size(), temperatures, b, b);
    return nb::make_tuple(rates, as_array(std::move(found.second)).attr("reshape")(shape),
                          as_array(std::move(found.third)).attr("reshape")(shape));
}

// (temperatures, modes, count + levels); with the tetrahedra of steps and corners, or
// without them by Gaussians of the width.
nb::object three_phonon_spectrum(Doubles second_frequencies, Doubles third_frequencies,
                                 Integers second, Integers third, Doubles times,
                                 Doubles second_vectors, Doubles third_vectors, double live,
                                 Int3 counts, Integers pair_offsets, Integers steps,
                                 Doubles folded, double step, std::int64_t count,
                                 Doubles levels, Doubles thermal, double degenerate, double width,
                                 std::optional<Integers> star_steps,
                                 std::optional<Tetrahedra> corners,
                                 std::optional<Doubles> star_times, double same,
                                 const CancelToken* cancel) {
    const std::size_t points = second_frequencies.shape(0), b = second_frequencies.shape(1);
    const std::size_t triplets = second.size();
    const analysis::CubicBonds bonds =
        cubic_bonds(static_cast<std::int64_t>(b / 3), counts, pair_offsets, steps);
    if (b % 3 != 0 || !(step > 0.0) || count < 2 || third_frequencies.size() != points * b || third.size() != triplets ||
        times.size() != triplets || second_vectors.size() != 2 * triplets * b * b ||
        third_vectors.size() != 2 * triplets * b * b ||
        folded.size() != (b + 7) / 8 * (steps.size() / 3) * 9 * 16 ||
        static_cast<std::size_t>(bonds.counts[0] * bonds.counts[1] * bonds.counts[2]) != points) {
        throw std::invalid_argument("three_phonon_spectrum: arrays of inconsistent sizes");
    }
    const char* outside = "three_phonon_spectrum: a wave vector is no point of the mesh";
    check_indices(second, static_cast<std::int64_t>(points), outside);
    check_indices(third, static_cast<std::int64_t>(points), outside);
    std::optional<analysis::TetrahedronStar> star;
    if (star_steps) {
        star = tetrahedron_star(second_frequencies, counts, *star_steps, *corners, *star_times);
    }
    const analysis::SpectrumPairs pairs{second_frequencies.data(),
                                        third_frequencies.data(),
                                        static_cast<std::int64_t>(b),
                                        static_cast<std::int64_t>(triplets),
                                        second.data(),
                                        third.data(),
                                        times.data(),
                                        complex_data(second_vectors),
                                        complex_data(third_vectors),
                                        live};
    std::vector<double> found;
    run_released(
        [&](const Control& control) {
            found = analysis::three_phonon_spectrum(
                pairs, bonds, folded.data(), star ? &*star : nullptr, same, width, step, count,
                levels.data(), static_cast<std::int64_t>(levels.size()), thermal.data(),
                static_cast<std::int64_t>(thermal.size()), degenerate, control);
        },
        nb::none(), cancel);
    return as_array(std::move(found)).attr("reshape")(thermal.size(), b, static_cast<std::size_t>(count) + levels.size());
}

// The operations images (operations, N), of the mesh; firsts, the points q1.
nb::tuple phonon_quadruplets(Int3 counts, std::int64_t q, Integers images, Integers firsts) {
    const std::int64_t* c = counts.data();
    const char* outside = "phonon quadruplets: a wave vector is no point of the mesh";
    if (c[0] < 1 || c[1] < 1 || c[2] < 1 || q < 0 || q >= c[0] * c[1] * c[2]) {
        throw std::invalid_argument(outside);
    }
    const std::int64_t points = c[0] * c[1] * c[2];
    const auto operations = static_cast<std::int64_t>(images.size()) / points;
    if (operations < 1 || static_cast<std::int64_t>(images.size()) != operations * points) {
        throw std::invalid_argument("phonon quadruplets: arrays of inconsistent sizes");
    }
    check_indices(images, points, outside);
    check_indices(firsts, points, outside);
    analysis::PhononQuadruplets found;
    run_released(
        [&](const Control& control) {
            found = analysis::phonon_quadruplets(c, q, images.data(), operations, firsts.data(),
                                                 static_cast<std::int64_t>(firsts.size()), control);
        },
        nb::none(), nullptr);
    const std::size_t count = found.times.size();
    return nb::make_tuple(
        as_array(std::move(found.points)).attr("reshape")(nb::make_tuple(count, 3)),
        as_array(std::move(found.times)));
}

// The fourth order terms of the bonds, by the keywords of their dictionary.
analysis::QuarticTerms quartic_terms(const analysis::CubicBonds& bonds, const nb::dict& terms) {
    const auto ints = [&](const char* name) { return nb::cast<Integers>(terms[name]); };
    const Integers bond_offsets = ints("bond_offsets"), seconds = ints("seconds");
    const Integers steps = ints("steps"), set_offsets = ints("set_offsets");
    const Integers atoms = ints("atoms"), cells = ints("cells");
    const auto values = nb::cast<Doubles>(terms["values"]);
    const std::int64_t total = bonds.pair_offsets[bonds.atoms * bonds.atoms];
    const auto rising = [](const Integers& offsets, std::size_t count, std::size_t last) {
        const std::int64_t* o = offsets.data();
        return offsets.size() == count + 1 && o[0] == 0 && std::is_sorted(o, o + count + 1) &&
               static_cast<std::size_t>(o[count]) == last;
    };
    if (!rising(bond_offsets, static_cast<std::size_t>(total), seconds.size()) ||
        !rising(set_offsets, seconds.size(), atoms.size()) || steps.size() != 3 * seconds.size() ||
        cells.size() != 3 * atoms.size() || values.size() != 81 * atoms.size()) {
        throw std::invalid_argument("quartic force constants: arrays of inconsistent sizes");
    }
    check_indices(seconds, bonds.atoms, "quartic force constants: an atom is not in the cell");
    check_indices(atoms, bonds.atoms, "quartic force constants: an atom is not in the cell");
    // the dictionary keeps the arrays
    return {bond_offsets.data(), seconds.data(), steps.data(), set_offsets.data(),
            atoms.data(),        cells.data(),   values.data()};
}

// Complex arrays come and go as float64 pairs.
nb::object fold_quartic(Int3 counts, Integers pair_offsets, Integers steps, nb::dict terms,
                        std::int64_t q, Doubles vectors) {
    const auto b = static_cast<std::int64_t>(vectors.shape(0));
    const analysis::CubicBonds bonds = cubic_bonds(b / 3, counts, pair_offsets, steps);
    const analysis::QuarticTerms quartic = quartic_terms(bonds, terms);
    if (vectors.size() != 2 * vectors.shape(0) * vectors.shape(0)) {
        throw std::invalid_argument("fold_quartic: arrays of inconsistent sizes");
    }
    std::vector<double> folded;
    run_released(
        [&](const Control& control) {
            folded = analysis::fold_quartic(bonds, quartic, q, complex_data(vectors), control);
        },
        nb::none(), nullptr);
    return as_array(std::move(folded));
}

using Points32 = nb::ndarray<const std::int32_t, nb::c_contig, nb::device::cpu>;

nb::object four_phonon_rates(Doubles frequencies, Doubles vectors, Doubles occupations,
                             std::optional<Doubles> changes, double sigma, double live, double same,
                             Int3 counts, Integers pair_offsets, Integers steps, nb::dict terms,
                             std::int64_t q, Doubles folded, Points32 quadruplets,
                             Points32 times) {
    if (frequencies.ndim() != 2 || occupations.ndim() != 3) {
        throw std::invalid_argument("four_phonon_rates: arrays of inconsistent sizes");
    }
    const std::size_t points = frequencies.shape(0), b = frequencies.shape(1);
    const analysis::CubicBonds bonds =
        cubic_bonds(static_cast<std::int64_t>(b / 3), counts, pair_offsets, steps);
    const analysis::QuarticTerms quartic = quartic_terms(bonds, terms);
    const auto triples =
        static_cast<std::size_t>(quartic.bond_offsets[bonds.pair_offsets[b / 3 * (b / 3)]]);
    if (b % 3 != 0 || vectors.size() != 2 * points * b * b ||
        occupations.size() != occupations.shape(0) * points * b ||
        (changes && changes->size() != 4 * points * b) || folded.size() != 2 * b * triples * 27 ||
        quadruplets.size() != 3 * times.size() || q < 0 ||
        q >= static_cast<std::int64_t>(points) || !(sigma > 0.0) ||
        static_cast<std::size_t>(bonds.counts[0] * bonds.counts[1] * bonds.counts[2]) != points) {
        throw std::invalid_argument("four_phonon_rates: arrays of inconsistent sizes");
    }
    for (std::size_t i = 0; i < quadruplets.size(); ++i) {
        if (quadruplets.data()[i] < 0 ||
            static_cast<std::size_t>(quadruplets.data()[i]) >= points) {
            throw std::invalid_argument("four_phonon_rates: a wave vector is no point of the mesh");
        }
    }
    const analysis::QuarticMesh mesh{frequencies.data(),
                                     complex_data(vectors),
                                     occupations.data(),
                                     static_cast<std::int64_t>(occupations.shape(0)),
                                     changes ? changes->data() : nullptr,
                                     sigma,
                                     live,
                                     same};
    std::vector<double> rates;
    run_released(
        [&](const Control& control) {
            rates = analysis::four_phonon_rates(mesh, bonds, quartic, q, complex_data(folded),
                                                quadruplets.data(), times.data(),
                                                static_cast<std::int64_t>(times.size()), control);
        },
        nb::none(), nullptr);
    return as_array(std::move(rates)).attr("reshape")(nb::make_tuple(occupations.shape(0), b));
}

// The integrals of parts (points, channels) over the surfaces where values
// (points) are start + i step, by the tetrahedra (t, 4); flat, count first.
nb::object level_surfaces(Values values, Doubles parts, Tetrahedra tetrahedra, double start,
                          double step, std::int64_t count) {
    const auto points = static_cast<std::int64_t>(values.shape(0));
    if (parts.ndim() != 2 || parts.shape(0) != values.shape(0) || !(step > 0.0) || count < 0) {
        throw std::invalid_argument("level_surfaces: arrays of inconsistent sizes");
    }
    for (std::size_t i = 0; i < tetrahedra.size(); ++i) {
        if (tetrahedra.data()[i] < 0 || tetrahedra.data()[i] >= points) {
            throw std::invalid_argument("level_surfaces: a corner is no point of the mesh");
        }
    }
    std::vector<double> out;
    run_released(
        [&](const Control& control) {
            out = analysis::level_surfaces(values.data(), parts.data(),
                                           static_cast<std::int64_t>(parts.shape(1)),
                                           tetrahedra.data(),
                                           static_cast<std::int64_t>(tetrahedra.shape(0)), start,
                                           step, count, control);
        },
        nb::none(), nullptr);
    return as_array(std::move(out));
}

nb::object steinhardt_nearest(Positions3 positions, Matrix3 matrix, Origin3 origin,
                              Periodic pbc, int k, const std::vector<int>& degrees,
                              nb::handle progress, const CancelToken* cancel) {
    const auto n = static_cast<std::int64_t>(positions.shape(0));
    auto* q = new double[static_cast<std::size_t>(n) * degrees.size()];
    nb::capsule owner(q, [](void* p) noexcept { delete[] static_cast<double*>(p); });
    const std::size_t shape[2] = {static_cast<std::size_t>(n), degrees.size()};
    nb::object result = nb::ndarray<nb::numpy, double>(q, 2, shape, owner).cast();
    run_released(
        [&](const Control& control) {
            analysis::steinhardt_nearest(positions.data(), n, matrix.data(), origin.data(),
                                         pbc.data(), k, degrees, q, control);
        },
        progress, cancel);
    return result;
}

// The sums of products (degrees x bins), the pairs of each bin and the
// squares of each degree, of the pairs steinhardt takes.
nb::tuple bond_correlation(lists::Positions positions, lists::Matrix matrix,
                           lists::Offsets offsets, lists::Neighbors neighbors,
                           lists::Shifts shifts, lists::Distances distances, std::int64_t sorted,
                           std::int64_t count, double cutoff, std::optional<Values> weights,
                           const std::vector<int>& degrees, Origin3 origin, Periodic pbc,
                           double r_max, int bins, nb::handle progress,
                           const CancelToken* cancel) {
    const neighbor::ListView list = lists::view(positions, matrix, offsets, neighbors, shifts,
                                                distances, sorted, count, cutoff);
    if (weights && weights->shape(0) != neighbors.shape(0)) {
        throw std::invalid_argument("the weights do not fit the pairs");
    }
    const double* weight = weights ? weights->data() : nullptr;
    const auto n = static_cast<std::int64_t>(positions.shape(0));
    std::vector<double> sums(degrees.size() * static_cast<std::size_t>(bins));
    std::vector<double> squares(degrees.size());
    std::vector<std::int64_t> counts(static_cast<std::size_t>(bins));
    run_released(
        [&](const Control& control) {
            analysis::bond_correlation(list, n, weight, degrees, positions.data(), matrix.data(),
                                       origin.data(), pbc.data(), r_max, bins, sums.data(),
                                       counts.data(), squares.data(), control);
        },
        progress, cancel);
    return nb::make_tuple(as_array(std::move(sums)), as_array(std::move(counts)),
                          as_array(std::move(squares)));
}

nb::object pair_histogram(Positions3 positions, Matrix3 matrix, Origin3 origin, Periodic pbc,
                          double r_max, int bins, Types type, int types, nb::handle progress,
                          const CancelToken* cancel) {
    const auto n = static_cast<std::int64_t>(positions.shape(0));
    if (type.shape(0) != positions.shape(0) || bins < 1 || types < 1) {
        throw std::invalid_argument("the types do not fit the atoms");
    }
    for (std::int64_t i = 0; i < n; ++i) {
        if (type.data()[i] < 0 || type.data()[i] >= types) {
            throw std::invalid_argument("a type is outside the range");
        }
    }
    std::vector<std::int64_t> counts;
    run_released(
        [&](const Control& control) {
            counts = analysis::pair_histogram(positions.data(), n, matrix.data(), origin.data(),
                                              pbc.data(), r_max, bins, type.data(), types,
                                              control);
        },
        progress, cancel);
    auto* kept = new std::vector<std::int64_t>(std::move(counts));
    nb::capsule owner(kept, [](void* p) noexcept {
        delete static_cast<std::vector<std::int64_t>*>(p);
    });
    const std::size_t shape[3] = {static_cast<std::size_t>(types),
                                  static_cast<std::size_t>(types), static_cast<std::size_t>(bins)};
    return nb::ndarray<nb::numpy, std::int64_t>(kept->data(), 3, shape, owner).cast();
}

using Limits = nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

// Checks that a list in CSR form fits its distances and the types of its atoms.
std::int64_t check_list(Offsets offsets, Neighbors neighbors, Values distances, Types type,
                        int types) {
    if (offsets.shape(0) < 1 || distances.shape(0) != neighbors.shape(0) ||
        offsets.data()[offsets.shape(0) - 1] != static_cast<std::int64_t>(neighbors.shape(0)) ||
        type.shape(0) != offsets.shape(0) - 1 || types < 1) {
        throw std::invalid_argument("the pairs do not fit the atoms or their types");
    }
    const auto n = static_cast<std::int64_t>(type.shape(0));
    for (std::int64_t i = 0; i < n; ++i) {
        if (type.data()[i] < 0 || type.data()[i] >= types) {
            throw std::invalid_argument("a type is outside the range");
        }
    }
    return n;
}

nb::object pair_histogram_list(Offsets offsets, Neighbors neighbors, Values distances,
                               double r_max, int bins, Types type, int types,
                               nb::handle progress, const CancelToken* cancel) {
    const std::int64_t n = check_list(offsets, neighbors, distances, type, types);
    if (bins < 1 || !(r_max > 0.0)) {
        throw std::invalid_argument("bins and r_max must be positive");
    }
    std::vector<std::int64_t> counts;
    run_released(
        [&](const Control& control) {
            counts = analysis::pair_histogram_list(n, offsets.data(), neighbors.data(),
                                                   distances.data(), r_max, bins, type.data(),
                                                   types, control);
        },
        progress, cancel);
    auto* kept = new std::vector<std::int64_t>(std::move(counts));
    nb::capsule owner(kept, [](void* p) noexcept {
        delete static_cast<std::vector<std::int64_t>*>(p);
    });
    const std::size_t shape[3] = {static_cast<std::size_t>(types),
                                  static_cast<std::size_t>(types), static_cast<std::size_t>(bins)};
    return nb::ndarray<nb::numpy, std::int64_t>(kept->data(), 3, shape, owner).cast();
}

nb::object count_neighbors_list(Offsets offsets, Neighbors neighbors, Values distances,
                                Types type, int types, Limits limits, nb::handle progress,
                                const CancelToken* cancel) {
    const std::int64_t n = check_list(offsets, neighbors, distances, type, types);
    if (limits.shape(0) != static_cast<std::size_t>(types) ||
        limits.shape(1) != static_cast<std::size_t>(types)) {
        throw std::invalid_argument("the limits do not fit the types");
    }
    auto* counts = new std::int64_t[static_cast<std::size_t>(n) * types];
    nb::capsule owner(counts, [](void* p) noexcept { delete[] static_cast<std::int64_t*>(p); });
    const std::size_t shape[2] = {static_cast<std::size_t>(n), static_cast<std::size_t>(types)};
    nb::object result = nb::ndarray<nb::numpy, std::int64_t>(counts, 2, shape, owner).cast();
    run_released(
        [&](const Control& control) {
            analysis::count_neighbors_list(n, offsets.data(), neighbors.data(), distances.data(),
                                           type.data(), types, limits.data(), counts, control);
        },
        progress, cancel);
    return result;
}

nb::object count_neighbors(Positions3 positions, Matrix3 matrix, Origin3 origin, Periodic pbc,
                           Types type, int types, Limits limits, bool per_pair,
                           nb::handle progress, const CancelToken* cancel) {
    const auto n = static_cast<std::int64_t>(positions.shape(0));
    if (type.shape(0) != positions.shape(0) || types < 1 ||
        limits.shape(0) != static_cast<std::size_t>(types) ||
        limits.shape(1) != static_cast<std::size_t>(types)) {
        throw std::invalid_argument("the types do not fit the atoms or the limits");
    }
    for (std::int64_t i = 0; i < n; ++i) {
        if (type.data()[i] < 0 || type.data()[i] >= types) {
            throw std::invalid_argument("a type is outside the range");
        }
    }
    auto* counts = new std::int64_t[static_cast<std::size_t>(n) * types];
    nb::capsule owner(counts, [](void* p) noexcept { delete[] static_cast<std::int64_t*>(p); });
    const std::size_t shape[2] = {static_cast<std::size_t>(n), static_cast<std::size_t>(types)};
    nb::object result = nb::ndarray<nb::numpy, std::int64_t>(counts, 2, shape, owner).cast();
    run_released(
        [&](const Control& control) {
            analysis::count_neighbors(positions.data(), n, matrix.data(), origin.data(),
                                      pbc.data(), type.data(), types, limits.data(), per_pair,
                                      counts, control);
        },
        progress, cancel);
    return result;
}

nb::tuple wave_densities(Positions3 positions, Matrix3 matrix, Types type, int types,
                         double q_max, nb::handle progress, const CancelToken* cancel) {
    const auto n = static_cast<std::int64_t>(positions.shape(0));
    if (type.shape(0) != positions.shape(0) || types < 1 || !(q_max > 0.0)) {
        throw std::invalid_argument("invalid arguments to the wave densities");
    }
    for (std::int64_t i = 0; i < n; ++i) {
        if (type.data()[i] < 0 || type.data()[i] >= types) {
            throw std::invalid_argument("a type is outside the range");
        }
    }
    std::vector<double> lengths, rho_re, rho_im;
    run_released(
        [&](const Control& control) {
            analysis::wave_densities(positions.data(), n, matrix.data(), type.data(), nullptr, types,
                                     q_max, lengths, rho_re, rho_im, 0, control);
        },
        progress, cancel);
    const auto count = lengths.size();
    auto own = [](std::vector<double>&& values) {
        auto* kept = new std::vector<double>(std::move(values));
        return std::make_pair(kept, nb::capsule(kept, [](void* p) noexcept {
                                  delete static_cast<std::vector<double>*>(p);
                              }));
    };
    auto [kept_lengths, lengths_owner] = own(std::move(lengths));
    auto [kept_re, re_owner] = own(std::move(rho_re));
    auto [kept_im, im_owner] = own(std::move(rho_im));
    const std::size_t one[1] = {count};
    const std::size_t two[2] = {count, static_cast<std::size_t>(types)};
    return nb::make_tuple(nb::ndarray<nb::numpy, double>(kept_lengths->data(), 1, one, lengths_owner),
                          nb::ndarray<nb::numpy, double>(kept_re->data(), 2, two, re_owner),
                          nb::ndarray<nb::numpy, double>(kept_im->data(), 2, two, im_owner));
}

using Indices3 = nb::ndarray<const std::int32_t, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;

nb::tuple wave_densities_at(Positions3 positions, Matrix3 matrix, Types type, int types,
                            Indices3 hkl, nb::handle progress, const CancelToken* cancel) {
    const auto n = static_cast<std::int64_t>(positions.shape(0));
    if (type.shape(0) != positions.shape(0) || types < 1) {
        throw std::invalid_argument("invalid arguments to the wave densities");
    }
    for (std::int64_t i = 0; i < n; ++i) {
        if (type.data()[i] < 0 || type.data()[i] >= types) {
            throw std::invalid_argument("a type is outside the range");
        }
    }
    const auto count = static_cast<std::int64_t>(hkl.shape(0));
    for (std::int64_t i = 0; i < 3 * count; ++i) {
        // indices whose tables of phases fit in memory
        if (std::abs(static_cast<std::int64_t>(hkl.data()[i])) > 1000000) {
            throw std::invalid_argument("an index of a wave vector is too large");
        }
    }
    std::vector<double> rho_re, rho_im;
    run_released(
        [&](const Control& control) {
            analysis::wave_densities_at(positions.data(), n, matrix.data(), type.data(), nullptr,
                                        types, hkl.data(), count, rho_re, rho_im, 0, control);
        },
        progress, cancel);
    auto own = [](std::vector<double>&& values) {
        auto* kept = new std::vector<double>(std::move(values));
        return std::make_pair(kept, nb::capsule(kept, [](void* p) noexcept {
                                  delete static_cast<std::vector<double>*>(p);
                              }));
    };
    auto [kept_re, re_owner] = own(std::move(rho_re));
    auto [kept_im, im_owner] = own(std::move(rho_im));
    const std::size_t two[2] = {static_cast<std::size_t>(count), static_cast<std::size_t>(types)};
    return nb::make_tuple(nb::ndarray<nb::numpy, double>(kept_re->data(), 2, two, re_owner),
                          nb::ndarray<nb::numpy, double>(kept_im->data(), 2, two, im_owner));
}


template <class Real>
std::unique_ptr<analysis::Multislice<Real>> make_multislice(
    int nx, int ny, Two size, double wavelength, Two tilt, double step, Indices1 limits,
    Table phases, double radius, int width, double beta, const PartTables& slow, const PartTables& rest,
    const Bonds& bonds, Reals x, Reals y, Reals weights, Offsets1 offsets, int wave_nx, int wave_ny, Indices1 wave_limits) {
    return std::make_unique<analysis::Multislice<Real>>(
        slice_sample(nx, ny, size, wavelength, tilt, step, limits, phases, radius,
                     width, beta, slow, rest, bonds, x, y, weights, offsets, wave_nx, wave_ny,
                     wave_limits));
}

template <class Real>
void bind_multislice(nb::module_& m, const char* name) {
    using Kernel = analysis::Multislice<Real>;
    nb::class_<Kernel>(m, name)
        .def(nb::new_(&make_multislice<Real>), nb::kw_only(), nb::arg("nx"), nb::arg("ny"), nb::arg("size"),
             nb::arg("wavelength"), nb::arg("tilt"), nb::arg("step"), nb::arg("limits"),
             nb::arg("phases"), nb::arg("radius"), nb::arg("width"),
             nb::arg("beta"), nb::arg("slow"), nb::arg("rest"), nb::arg("bonds"),
             nb::arg("x"), nb::arg("y"), nb::arg("weights"), nb::arg("offsets"), nb::arg("wave_nx"),
             nb::arg("wave_ny"), nb::arg("wave_limits"))
        .def(
            "load",
            [](Kernel& k, int first, int count, const CancelToken* cancel) {
                run_released([&](const Control& control) { k.load(first, count, control); },
                             nb::none(), cancel);
            },
            nb::arg("first"), nb::arg("count"), nb::arg("cancel").none() = nullptr)
        .def(
            "start",
            [](Kernel& k, Spectra<Real> spectra) {
                if (spectra.shape(1) != k.rows() || spectra.shape(2) != k.columns()) {
                    throw std::invalid_argument("multislice: the shape of the spectra");
                }
                nb::gil_scoped_release release;
                k.start(static_cast<std::int64_t>(spectra.shape(0)), spectra.data());
            },
            nb::arg("spectra"))
        .def(
            "propagate",
            [](Kernel& k, int first, int count, const CancelToken* cancel) {
                run_released([&](const Control& control) { k.propagate(first, count, control); },
                             nb::none(), cancel);
            },
            nb::arg("first"), nb::arg("count"), nb::arg("cancel").none() = nullptr)
        .def(
            "probes",
            [](Kernel& k, OneSpectrum<Real> spectrum, Pairs places, Corners corners) {
                check_probes(k, k.points_x(), k.points_y(), spectrum.shape(0), spectrum.shape(1), places, corners);
                nb::gil_scoped_release release;
                k.probes(static_cast<std::int64_t>(places.shape(0)), spectrum.data(), places.data(),
                         corners.data());
            },
            nb::arg("spectrum"), nb::arg("places"), nb::arg("corners"))
        .def(
            "detect",
            [](const Kernel& k, Weights weights) {
                if (weights.shape(1) != k.rows() || weights.shape(2) != k.columns()) {
                    throw std::invalid_argument("multislice: the shape of the detectors");
                }
                const std::size_t shape[2] = {static_cast<std::size_t>(k.count()), weights.shape(0)};
                auto* values = new double[shape[0] * shape[1]];
                nb::capsule owner(values, [](void* p) noexcept { delete[] static_cast<double*>(p); });
                run_released(
                    [&](const Control& control) {
                        k.detect(static_cast<std::int64_t>(shape[1]), weights.data(), values, control);
                    },
                    nb::none(), nullptr);
                return nb::ndarray<nb::numpy, double>(values, 2, shape, owner);
            },
            nb::arg("weights"))
        .def("hold", &Kernel::hold, nb::arg("beams"), nb::arg("stops"))
        .def(
            "keep",
            [](Kernel& k, std::int64_t stop, std::int64_t first, const CancelToken* cancel) {
                run_released([&](const Control& control) { k.keep(stop, first, control); }, nb::none(), cancel);
            },
            nb::arg("stop"), nb::arg("first"), nb::arg("cancel").none() = nullptr)
        .def(
            "combine",
            [](const Kernel& k, std::int64_t stop, Indices1 columns, Indices1 rows,
               Amplitudes amplitudes, Turns along_x, Turns along_y, Weights weights,
               Places places, const CancelToken* cancel) {
                const analysis::BeamSum sum =
                    beam_sum(k, columns, rows, amplitudes, along_x, along_y, weights, places);
                const std::size_t ny = along_y.shape(0), nx = along_x.shape(0);
                const std::size_t kept = static_cast<std::size_t>(sum.kept);
                const std::size_t shape[3] = {ny, nx, weights.shape(0)}, seen[3] = {kept, ny, nx};
                auto* signals = new double[ny * nx * weights.shape(0)];
                nb::capsule owner(signals, [](void* p) noexcept { delete[] static_cast<double*>(p); });
                auto* patterns = new float[kept * ny * nx]();
                nb::capsule keeper(patterns, [](void* p) noexcept { delete[] static_cast<float*>(p); });
                run_released(
                    [&](const Control& control) {
                        k.combine(stop, sum, signals, kept > 0 ? patterns : nullptr, control);
                    },
                    nb::none(), cancel);
                return nb::make_tuple(nb::ndarray<nb::numpy, double>(signals, 3, shape, owner),
                                      nb::ndarray<nb::numpy, float>(patterns, 3, seen, keeper));
            },
            nb::arg("stop"), nb::arg("columns"), nb::arg("rows"), nb::arg("amplitudes"), nb::arg("along_x"),
            nb::arg("along_y"), nb::arg("weights"), nb::arg("places"), nb::arg("cancel").none() = nullptr)
        .def("spectra", [](const Kernel& k) {
            const std::size_t shape[3] = {static_cast<std::size_t>(k.count()), k.rows(),
                                          k.columns()};
            auto* values = new std::complex<Real>[shape[0] * shape[1] * shape[2]];
            nb::capsule owner(
                values, [](void* p) noexcept { delete[] static_cast<std::complex<Real>*>(p); });
            run_released([&](const Control& control) { k.spectra(values, control); }, nb::none(),
                         nullptr);
            return nb::ndarray<nb::numpy, std::complex<Real>>(values, 3, shape, owner);
        });
}

template <class Real>
void bind_few_beams(nb::module_& m, const char* name) {
    using Kernel = analysis::FewBeams<Real>;
    using Held = HeldBeams<Kernel>;
    nb::class_<Held>(m, name)
        .def(nb::new_([](nb::dict settings) {
                 return held_beams<Kernel>(settings, [](const analysis::BeamSample& s) {
                     return std::make_unique<Kernel>(s, Control{});
                 });
             }),
             nb::arg("settings"))
        .def("start", [](Held& h) { h.kernel->start(); })
        .def(
            "advance",
            [](Held& h, int first, int count, const CancelToken* cancel) {
                run_released([&](const Control& control) { h.kernel->advance(first, count, control); },
                             nb::none(), cancel);
            },
            nb::arg("first"), nb::arg("count"), nb::arg("cancel").none() = nullptr)
        .def("spectra", [](const Held& h) { return beam_spectra<Real>(*h.kernel); });
}

// The image of a spectrum (2 reach_y + 1, 2 reach_x + 1) on ny x nx points.
nb::object lens_image(int nx, int ny, Spectrum spectrum, double lx, double ly, double wavelength,
                      double aperture, Quadruples aberrations, Quadruples illumination,
                      nb::handle progress, const CancelToken* cancel) {
    const analysis::LensSample lens =
        lens_sample(nx, ny, spectrum, lx, ly, wavelength, aperture, aberrations, illumination);
    const int reach_y = static_cast<int>(spectrum.shape(0) / 2);
    const int reach_x = static_cast<int>(spectrum.shape(1) / 2);
    const std::size_t shape[2] = {static_cast<std::size_t>(ny), static_cast<std::size_t>(nx)};
    auto* values = new double[shape[0] * shape[1]];
    nb::capsule owner(values, [](void* p) noexcept { delete[] static_cast<double*>(p); });
    run_released(
        [&](const Control& control) {
            analysis::lens_image(nx, ny, reach_x, reach_y, spectrum.data(), lens, values, control);
        },
        progress, cancel);
    return nb::ndarray<nb::numpy, double>(values, 2, shape, owner).cast();
}

// The grid of the spreading of a non-uniform Fourier transform, grid[0] x
// grid[1] x grid[2] complex numbers as a last axis of two doubles.
nb::object es_spread(Positions3 fractional, Values strength, Int3 shift, Int3 grid, int width,
                     double beta, nb::handle progress, const CancelToken* cancel) {
    const auto n = static_cast<std::int64_t>(fractional.shape(0));
    if (strength.shape(0) != fractional.shape(0) || !(beta > 0.0)) {
        throw std::invalid_argument("invalid arguments to the spreading");
    }
    const std::int64_t* g = grid.data();
    if (g[0] < 1 || g[1] < 1 || g[2] < 1) {
        throw std::invalid_argument("the grid must have points");
    }
    const auto size = static_cast<std::size_t>(g[0] * g[1] * g[2]);
    auto* values = new double[2 * size];
    nb::capsule owner(values, [](void* p) noexcept { delete[] static_cast<double*>(p); });
    const std::size_t shape[4] = {static_cast<std::size_t>(g[0]), static_cast<std::size_t>(g[1]),
                                  static_cast<std::size_t>(g[2]), 2};
    nb::object result = nb::ndarray<nb::numpy, double>(values, 4, shape, owner).cast();
    run_released(
        [&](const Control& control) {
            analysis::spread_es(fractional.data(), n, strength.data(), shift.data(), g, width,
                                beta, values, control);
        },
        progress, cancel);
    return result;
}

// The pictures of a flat detector: a plan is the dict of HeldPlan.
using Intensity = nb::ndarray<double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Marks = nb::ndarray<std::uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Cubes = nb::ndarray<const double, nb::shape<-1, -1, -1, -1, 2>, nb::c_contig, nb::device::cpu>;

nb::object detector_span(nb::dict settings, nb::handle progress, const CancelToken* cancel) {
    const HeldPlan held(settings);
    std::vector<double> span(7);
    run_released([&](const Control& control) { analysis::detector_span(held.plan, span.data(), control); },
                 progress, cancel);
    return nb::make_tuple(nb::make_tuple(span[0], span[1], span[2]), nb::make_tuple(span[3], span[4], span[5]),
                          span[6]);
}

void detector_mark(nb::dict settings, Double3 scale, Int3 low, Int3 inner, Int3 count, Marks marks,
                   nb::handle progress, const CancelToken* cancel) {
    const HeldPlan held(settings);
    const auto tiles = detector_tiles(scale.data(), low.data(), inner.data(), count.data());
    if (static_cast<std::int64_t>(marks.shape(0)) != tiles.count[0] * tiles.count[1] * tiles.count[2]) {
        throw std::invalid_argument("the marks of the tiles");
    }
    run_released(
        [&](const Control& control) { analysis::detector_mark(held.plan, tiles, marks.data(), control); },
        progress, cancel);
}

void detector_gather(nb::dict settings, Double3 scale, Int3 low, Int3 inner, Int3 count, Int3 tile, Cubes cubes,
                     Int3 corner, int width, double beta, Intensity intensity, nb::handle progress,
                     const CancelToken* cancel) {
    const HeldPlan held(settings);
    const auto tiles = detector_tiles(scale.data(), low.data(), inner.data(), count.data());
    const std::int64_t size[3] = {static_cast<std::int64_t>(cubes.shape(1)), static_cast<std::int64_t>(cubes.shape(2)),
                                  static_cast<std::int64_t>(cubes.shape(3))};
    const auto modes = detector_modes(tiles, tile.data(), corner.data(), size, width, beta);
    if (static_cast<int>(cubes.shape(0)) != held.plan.types) throw std::invalid_argument("the elements of the modes");
    held.check(intensity.shape(0));
    run_released(
        [&](const Control& control) {
            analysis::detector_gather(held.plan, tiles, modes, cubes.data(), intensity.data(), control);
        },
        progress, cancel);
}

void detector_direct(nb::dict settings, Positions3 positions, Values strength, Offsets first, Intensity intensity,
                     nb::handle progress, const CancelToken* cancel) {
    const HeldPlan held(settings);
    held.check(intensity.shape(0));
    held.check_atoms(first.data(), first.shape(0), positions.shape(0), strength.shape(0));
    run_released(
        [&](const Control& control) {
            analysis::detector_direct(held.plan, positions.data(), strength.data(), first.data(), intensity.data(),
                                      control);
        },
        progress, cancel);
}

using Frames3 = nb::ndarray<const double, nb::shape<-1, -1, 3>, nb::c_contig, nb::device::cpu>;
using FrameValues = nb::ndarray<const double, nb::ndim<3>, nb::c_contig, nb::device::cpu>;
using Indices3 = nb::ndarray<const std::int32_t, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;

// The modes of frames, (frames, waves, types, strengths, 2) doubles.
nb::object wave_modes(Frames3 fractional, Types type, int types, Indices3 hkl,
                      std::optional<FrameValues> strengths, bool density, nb::handle progress,
                      const CancelToken* cancel) {
    const auto frames = static_cast<std::int64_t>(fractional.shape(0));
    const auto n = static_cast<std::int64_t>(fractional.shape(1));
    const auto count = static_cast<std::int64_t>(hkl.shape(0));
    if (type.shape(0) != fractional.shape(1) || types < 1 ||
        (strengths && (strengths->shape(0) != fractional.shape(0) ||
                       strengths->shape(1) != fractional.shape(1)))) {
        throw std::invalid_argument("invalid arguments to the wave modes");
    }
    for (std::int64_t i = 0; i < n; ++i) {
        if (type.data()[i] < 0 || type.data()[i] >= types) {
            throw std::invalid_argument("a type is outside the range");
        }
    }
    for (std::int64_t i = 0; i < 3 * count; ++i) {
        // indices whose tables of phases fit in memory
        if (std::abs(static_cast<std::int64_t>(hkl.data()[i])) > 100000) {
            throw std::invalid_argument("an index of a wave vector is too large");
        }
    }
    const int given = strengths ? static_cast<int>(strengths->shape(2)) : 0;
    const std::size_t shape[5] = {fractional.shape(0), hkl.shape(0),
                                  static_cast<std::size_t>(types),
                                  static_cast<std::size_t>(given + (density ? 1 : 0)), 2};
    auto* values = new double[shape[0] * shape[1] * shape[2] * shape[3] * shape[4]];
    nb::capsule owner(values, [](void* p) noexcept { delete[] static_cast<double*>(p); });
    nb::object result = nb::ndarray<nb::numpy, double>(values, 5, shape, owner).cast();
    run_released(
        [&](const Control& control) {
            analysis::wave_modes(fractional.data(), frames, n, type.data(), types, hkl.data(),
                                 count, strengths ? strengths->data() : nullptr, given, density,
                                 values, control);
        },
        progress, cancel);
    return result;
}

nb::tuple structure_factor(Positions3 positions, Matrix3 matrix, Types type, int types,
                           double q_max, int bins, std::int64_t block, std::optional<Values> weight,
                           nb::handle progress, const CancelToken* cancel) {
    const auto n = static_cast<std::int64_t>(positions.shape(0));
    if (type.shape(0) != positions.shape(0) || bins < 1 || types < 1 || !(q_max > 0.0) ||
        (weight && weight->shape(0) != positions.shape(0))) {
        throw std::invalid_argument("invalid arguments to the structure factor");
    }
    for (std::int64_t i = 0; i < n; ++i) {
        if (type.data()[i] < 0 || type.data()[i] >= types) {
            throw std::invalid_argument("a type is outside the range");
        }
    }
    std::vector<double> sums;
    std::vector<std::int64_t> vectors;
    run_released(
        [&](const Control& control) {
            analysis::structure_factor(positions.data(), n, matrix.data(), type.data(),
                                       weight ? weight->data() : nullptr, types, q_max, bins,
                                       sums, vectors, block, control);
        },
        progress, cancel);
    auto* kept = new std::vector<double>(std::move(sums));
    nb::capsule owner(kept, [](void* p) noexcept { delete static_cast<std::vector<double>*>(p); });
    const std::size_t shape[3] = {static_cast<std::size_t>(types),
                                  static_cast<std::size_t>(types), static_cast<std::size_t>(bins)};
    auto* counted = new std::vector<std::int64_t>(std::move(vectors));
    nb::capsule counted_owner(counted, [](void* p) noexcept {
        delete static_cast<std::vector<std::int64_t>*>(p);
    });
    const std::size_t count_shape[1] = {static_cast<std::size_t>(bins)};
    return nb::make_tuple(
        nb::ndarray<nb::numpy, double>(kept->data(), 3, shape, owner),
        nb::ndarray<nb::numpy, std::int64_t>(counted->data(), 1, count_shape, counted_owner));
}



// Arrays for the results of the atomic strain of n atoms, the strain tensor
// and the non-affine displacement only when asked for, and the tuple
// (shear, volumetric, strain (n, 3, 3) or None, nonaffine or None) that owns
// them.
struct StrainArrays {
    Buffer<double> strain, shear, volumetric, nonaffine;
    StrainArrays(std::int64_t n, bool tensor, bool d2min)
        : strain(tensor ? 9 * static_cast<std::size_t>(n) : 0), shear(static_cast<std::size_t>(n)),
          volumetric(static_cast<std::size_t>(n)),
          nonaffine(d2min ? static_cast<std::size_t>(n) : 0), tensor_(tensor), d2min_(d2min) {}
    analysis::StrainOutput output() {
        return {tensor_ ? strain.data() : nullptr, shear.data(), volumetric.data(),
                d2min_ ? nonaffine.data() : nullptr};
    }
    nb::tuple to_tuple() {
        const std::size_t n = shear.size();
        nb::object tensor = nb::none(), d2min = nb::none();
        if (tensor_) {
            auto* kept = new Buffer<double>(std::move(strain));
            nb::capsule owner(kept,
                              [](void* p) noexcept { delete static_cast<Buffer<double>*>(p); });
            const std::size_t shape[3] = {n, 3, 3};
            tensor = nb::cast(nb::ndarray<nb::numpy, double>(kept->data(), 3, shape, owner));
        }
        if (d2min_) {
            d2min = as_array(std::move(nonaffine));
        }
        return nb::make_tuple(as_array(std::move(shear)), as_array(std::move(volumetric)), tensor,
                              d2min);
    }

private:
    bool tensor_, d2min_;
};

analysis::StrainInput strain_input(Positions3 reference, Matrix3 reference_inverse,
                                   Origin3 reference_origin, Positions3 positions,
                                   Matrix3 inverse, Origin3 origin, Periodic pbc,
                                   Matrix3 reference_matrix, Matrix3 matrix) {
    if (positions.shape(0) != reference.shape(0)) {
        throw std::invalid_argument("the reference and the system have different atoms");
    }
    return {static_cast<std::int64_t>(reference.shape(0)),
            reference.data(),
            reference_inverse.data(),
            reference_origin.data(),
            positions.data(),
            inverse.data(),
            origin.data(),
            pbc.data(),
            reference_matrix.data(),
            matrix.data()};
}

nb::tuple atomic_strain_search(double cutoff, Positions3 reference, Matrix3 reference_inverse,
                               Origin3 reference_origin, Positions3 positions, Matrix3 inverse,
                               Origin3 origin, Periodic pbc, Matrix3 reference_matrix,
                               Matrix3 matrix, bool tensor, bool d2min, nb::handle progress,
                               const CancelToken* cancel) {
    const analysis::StrainInput input =
        strain_input(reference, reference_inverse, reference_origin, positions, inverse, origin,
                     pbc, reference_matrix, matrix);
    StrainArrays arrays(input.n, tensor, d2min);
    run_released(
        [&](const Control& control) {
            analysis::atomic_strain_search(cutoff, input, arrays.output(), control);
        },
        progress, cancel);
    return arrays.to_tuple();
}

nb::tuple atomic_strain_list(Offsets offsets, Neighbors neighbors, Shifts3 shifts,
                             Values distances, double cutoff, Positions3 reference,
                             Matrix3 reference_inverse, Origin3 reference_origin,
                             Positions3 positions, Matrix3 inverse, Origin3 origin, Periodic pbc,
                             Matrix3 reference_matrix, Matrix3 matrix, bool tensor, bool d2min,
                             nb::handle progress, const CancelToken* cancel) {
    const analysis::StrainInput input =
        strain_input(reference, reference_inverse, reference_origin, positions, inverse, origin,
                     pbc, reference_matrix, matrix);
    if (offsets.shape(0) != static_cast<std::size_t>(input.n) + 1 ||
        shifts.shape(0) != neighbors.shape(0) || distances.shape(0) != neighbors.shape(0) ||
        offsets.data()[input.n] != static_cast<std::int64_t>(neighbors.shape(0))) {
        throw std::invalid_argument("the pairs do not fit the atoms");
    }
    StrainArrays arrays(input.n, tensor, d2min);
    run_released(
        [&](const Control& control) {
            analysis::atomic_strain_list(offsets.data(), neighbors.data(), shifts.data(),
                                         distances.data(), cutoff, input, arrays.output(),
                                         control);
        },
        progress, cancel);
    return arrays.to_tuple();
}

}  // namespace

using Trajectory = nb::ndarray<const double, nb::ndim<3>, nb::c_contig, nb::device::cpu>;

// positions: (n, frames, 3), the trajectory of each atom in a row.
nb::tuple lindemann(Trajectory positions, nb::handle progress, const CancelToken* cancel) {
    const auto n = static_cast<std::int64_t>(positions.shape(0));
    const auto frames = static_cast<std::int64_t>(positions.shape(1));
    if (positions.shape(2) != 3 || n < 2 || frames < 1) {
        throw std::invalid_argument("positions must be (atoms >= 2, frames >= 1, 3)");
    }
    std::vector<double> atomic(static_cast<std::size_t>(n)), running(static_cast<std::size_t>(frames));
    run_released(
        [&](const Control& control) {
            analysis::lindemann(n, frames, positions.data(), atomic.data(), running.data(), control);
        },
        progress, cancel);
    return nb::make_tuple(as_array(std::move(atomic)), as_array(std::move(running)));
}

// The neighbors are the pairs closer than cutoff.
nb::object atomic_temperature(lists::Positions positions, lists::Matrix matrix,
                              lists::Offsets offsets, lists::Neighbors neighbors,
                              lists::Shifts shifts, lists::Distances distances,
                              std::int64_t sorted, double cutoff, Values mass,
                              Positions3 velocities, double energy_unit, double boltzmann,
                              nb::handle progress, const CancelToken* cancel) {
    const neighbor::ListView list =
        lists::view(positions, matrix, offsets, neighbors, shifts, distances, sorted, 0, cutoff);
    const auto n = static_cast<std::int64_t>(positions.shape(0));
    if (mass.shape(0) != static_cast<std::size_t>(n) ||
        velocities.shape(0) != static_cast<std::size_t>(n)) {
        throw std::invalid_argument("the masses and velocities do not fit the atoms");
    }
    for (std::size_t p = 0; p < neighbors.shape(0); ++p) {
        if (neighbors.data()[p] < 0 || neighbors.data()[p] >= n) {
            throw std::invalid_argument("a neighbor index is outside the atoms");
        }
    }
    std::vector<double> temperature(static_cast<std::size_t>(n));
    run_released(
        [&](const Control& control) {
            analysis::atomic_temperature(list, n, mass.data(), velocities.data(), energy_unit,
                                         boltzmann, temperature.data(), control);
        },
        progress, cancel);
    return as_array(std::move(temperature));
}

nb::object pair_entropy_search(Positions3 positions, Matrix3 matrix, Origin3 origin,
                               Periodic pbc, double cutoff, double sigma, double density,
                               nb::handle progress, const CancelToken* cancel) {
    if (!(cutoff > 0.0) || !(sigma > 0.0) || !(density >= 0.0)) {
        throw std::invalid_argument("cutoff and sigma must be positive, density not negative");
    }
    const auto n = static_cast<std::int64_t>(positions.shape(0));
    std::vector<double> entropy(static_cast<std::size_t>(n));
    run_released(
        [&](const Control& control) {
            analysis::pair_entropy_search(positions.data(), n, matrix.data(), origin.data(),
                                          pbc.data(), cutoff, sigma, density, entropy.data(),
                                          control);
        },
        progress, cancel);
    return as_array(std::move(entropy));
}

nb::tuple clusters_search(Positions3 positions, Matrix3 matrix, Origin3 origin, Periodic pbc,
                          Types type, int types, Limits limits, bool per_pair,
                          nb::handle progress, const CancelToken* cancel) {
    const auto n = static_cast<std::int64_t>(positions.shape(0));
    if (type.shape(0) != positions.shape(0) || types < 1 ||
        limits.shape(0) != static_cast<std::size_t>(types) ||
        limits.shape(1) != static_cast<std::size_t>(types)) {
        throw std::invalid_argument("the types do not fit the atoms or the limits");
    }
    for (std::int64_t i = 0; i < n; ++i) {
        if (type.data()[i] < 0 || type.data()[i] >= types) {
            throw std::invalid_argument("a type is outside the range");
        }
    }
    std::vector<std::int64_t> cluster(static_cast<std::size_t>(n)), sizes(static_cast<std::size_t>(n));
    std::vector<std::int32_t> images(3 * static_cast<std::size_t>(n));
    std::vector<std::uint8_t> spanning(static_cast<std::size_t>(n));
    std::int64_t count = 0;
    run_released(
        [&](const Control& control) {
            count = analysis::clusters_search(positions.data(), n, matrix.data(), origin.data(),
                                              pbc.data(), type.data(), types, limits.data(),
                                              per_pair, cluster.data(), sizes.data(),
                                              images.data(), spanning.data(), control);
        },
        progress, cancel);
    sizes.resize(static_cast<std::size_t>(count));
    spanning.resize(static_cast<std::size_t>(count));
    return nb::make_tuple(as_array(std::move(cluster)), as_array(std::move(sizes)),
                          as_array(std::move(images)), as_array(std::move(spanning)));
}

nb::object bond_angles_search(Positions3 positions, Matrix3 matrix, Origin3 origin, Periodic pbc,
                              Types type, int types, Limits limits, bool per_pair, int bins,
                              nb::handle progress, const CancelToken* cancel) {
    const auto n = static_cast<std::int64_t>(positions.shape(0));
    if (type.shape(0) != positions.shape(0) || types < 1 || bins < 1 ||
        limits.shape(0) != static_cast<std::size_t>(types) ||
        limits.shape(1) != static_cast<std::size_t>(types)) {
        throw std::invalid_argument("the types do not fit the atoms or the limits");
    }
    for (std::int64_t i = 0; i < n; ++i) {
        if (type.data()[i] < 0 || type.data()[i] >= types) {
            throw std::invalid_argument("a type is outside the range");
        }
    }
    const std::size_t pairs = static_cast<std::size_t>(types) * (types + 1) / 2;
    auto* counts = new std::int64_t[static_cast<std::size_t>(types) * pairs * bins];
    nb::capsule owner(counts, [](void* p) noexcept { delete[] static_cast<std::int64_t*>(p); });
    const std::size_t shape[3] = {static_cast<std::size_t>(types), pairs, static_cast<std::size_t>(bins)};
    nb::object result = nb::ndarray<nb::numpy, std::int64_t>(counts, 3, shape, owner).cast();
    run_released(
        [&](const Control& control) {
            analysis::bond_angles_search(positions.data(), n, matrix.data(), origin.data(),
                                         pbc.data(), type.data(), types, limits.data(), per_pair,
                                         bins, counts, control);
        },
        progress, cancel);
    return result;
}

nb::object atomic_temperature_search(Positions3 positions, Matrix3 matrix, Origin3 origin,
                                     Periodic pbc, double cutoff, Values mass,
                                     Positions3 velocities, double energy_unit, double boltzmann,
                                     nb::handle progress, const CancelToken* cancel) {
    const auto n = static_cast<std::int64_t>(positions.shape(0));
    if (mass.shape(0) != static_cast<std::size_t>(n) ||
        velocities.shape(0) != static_cast<std::size_t>(n)) {
        throw std::invalid_argument("the masses and velocities do not fit the atoms");
    }
    if (!(cutoff > 0.0)) {
        throw std::invalid_argument("cutoff must be positive");
    }
    std::vector<double> temperature(static_cast<std::size_t>(n));
    run_released(
        [&](const Control& control) {
            analysis::atomic_temperature_search(positions.data(), n, matrix.data(), origin.data(),
                                                pbc.data(), cutoff, mass.data(),
                                                velocities.data(), energy_unit, boltzmann,
                                                temperature.data(), control);
        },
        progress, cancel);
    return as_array(std::move(temperature));
}

void bind_analysis(nb::module_& m) {
    m.def("grain_boundary_areas", &grain_boundary_areas, nb::arg("midpoints"), nb::arg("vectors"),
          nb::arg("pairs"), nb::arg("matrix"), nb::arg("origin"), nb::arg("pbc"), nb::arg("radius"),
          nb::arg("progress") = nb::none(), nb::arg("cancel").none() = nullptr);
    bind_fine_structure(m);
    m.def("steinhardt_nearest", &steinhardt_nearest, nb::arg("positions"), nb::arg("matrix"),
          nb::arg("origin"), nb::arg("pbc"), nb::arg("k"), nb::arg("degrees"),
          nb::arg("progress") = nb::none(), nb::arg("cancel").none() = nullptr);
    m.def("steinhardt", &steinhardt,
          nb::arg("positions"), nb::arg("matrix"), nb::arg("offsets"), nb::arg("neighbors"),
          nb::arg("shifts"), nb::arg("distances"), nb::arg("sorted"), nb::arg("count"),
          nb::arg("cutoff"), nb::arg("weights").none(), nb::arg("degrees"), nb::arg("average"),
          nb::arg("progress") = nb::none(), nb::arg("cancel").none() = nullptr);
    m.def("bond_correlation", &bond_correlation, nb::arg("positions"), nb::arg("matrix"),
          nb::arg("offsets"), nb::arg("neighbors"), nb::arg("shifts"), nb::arg("distances"),
          nb::arg("sorted"), nb::arg("count"), nb::arg("cutoff"), nb::arg("weights").none(),
          nb::arg("degrees"), nb::arg("origin"), nb::arg("pbc"), nb::arg("r_max"),
          nb::arg("bins"), nb::arg("progress") = nb::none(), nb::arg("cancel") = nb::none());
    m.def("solid_bonds", &solid_bonds,
          nb::arg("positions"), nb::arg("matrix"), nb::arg("offsets"), nb::arg("neighbors"),
          nb::arg("shifts"), nb::arg("distances"), nb::arg("sorted"), nb::arg("count"),
          nb::arg("cutoff"), nb::arg("weights").none(), nb::arg("degree"), nb::arg("threshold"),
          nb::arg("progress") = nb::none(), nb::arg("cancel").none() = nullptr);
    m.def("clusters", &clusters,
          nb::arg("positions"), nb::arg("matrix"), nb::arg("offsets"), nb::arg("neighbors"),
          nb::arg("shifts"), nb::arg("distances"), nb::arg("sorted"), nb::arg("cutoff"),
          nb::arg("type").none() = nb::none(), nb::arg("limits").none() = nb::none());
    m.def("dislocation_analysis", &dislocation_analysis, nb::arg("positions"),
          nb::arg("jittered"), nb::arg("matrix"), nb::arg("inverse"), nb::arg("origin"),
          nb::arg("pbc"), nb::arg("crystal"), nb::arg("defects"), nb::arg("max_circuit"),
          nb::arg("stretch"), nb::arg("separation"), nb::arg("smoothing"),
          nb::arg("mesh_smoothing"), nb::arg("interface"), nb::arg("low_ca"), nb::arg("core"),
          nb::arg("progress") = nb::none(), nb::arg("cancel").none() = nullptr);
    m.def("soap", &soap, nb::arg("species"), nb::arg("species_count"), nb::arg("positions"),
          nb::arg("matrix"), nb::arg("offsets"), nb::arg("neighbors"), nb::arg("shifts"),
          nb::arg("n_max"), nb::arg("l_max"), nb::arg("eta"), nb::arg("alphas"), nb::arg("betas"),
          nb::arg("crossover"), nb::arg("progress") = nb::none(),
          nb::arg("cancel").none() = nullptr);
    m.def("quests", &quests, nb::arg("k"), nb::arg("cutoff"), nb::arg("positions"),
          nb::arg("matrix"), nb::arg("offsets"), nb::arg("neighbors"), nb::arg("shifts"),
          nb::arg("progress") = nb::none(), nb::arg("cancel").none() = nullptr);
    m.def("log_gaussian_sums", &log_gaussian_sums, nb::arg("x"), nb::arg("y"),
          nb::arg("bandwidth"), nb::arg("progress") = nb::none(),
          nb::arg("cancel").none() = nullptr);
    m.def("scaled_basis", &scaled_basis, nb::arg("species"), nb::arg("species_count"),
          nb::arg("radii"), nb::arg("positions"), nb::arg("matrix"), nb::arg("offsets"),
          nb::arg("neighbors"), nb::arg("shifts"), nb::arg("radial"), nb::arg("angular"),
          nb::arg("l_max"), nb::arg("chemical"), nb::arg("cutoff"), nb::arg("angular_cutoff"),
          nb::arg("progress") = nb::none(), nb::arg("cancel").none() = nullptr);
    m.def("soap_frames", &soap_frames, nb::arg("species"), nb::arg("species_count"),
          nb::arg("starts"), nb::arg("positions"), nb::arg("matrices"), nb::arg("origins"),
          nb::arg("pbc"), nb::arg("cutoff"), nb::arg("n_max"), nb::arg("l_max"), nb::arg("eta"),
          nb::arg("alphas"), nb::arg("betas"), nb::arg("crossover"),
          nb::arg("progress") = nb::none(), nb::arg("cancel").none() = nullptr);
    m.def("find_rings", &find_rings, nb::arg("offsets"), nb::arg("other"), nb::arg("shifts"),
          nb::arg("min_size"), nb::arg("max_size"), nb::arg("progress") = nb::none(),
          nb::arg("cancel").none() = nullptr);
    m.def("gaussian_triplet_weights", &gaussian_triplet_weights, nb::arg("frequencies"),
          nb::arg("levels"), nb::arg("second"), nb::arg("third"), nb::arg("live"), nb::arg("sigma"),
          nb::arg("whole"));
    m.def("fold_constants", &fold_constants<std::int64_t>, nb::arg("counts"), nb::arg("pair_offsets"),
          nb::arg("steps"), nb::arg("offsets"), nb::arg("atoms"), nb::arg("cells"),
          nb::arg("values"), nb::arg("q"), nb::arg("vectors"));
    m.def("fold_constants_at", &fold_constants<Double3>, nb::arg("counts"),
          nb::arg("pair_offsets"), nb::arg("steps"), nb::arg("offsets"), nb::arg("atoms"),
          nb::arg("cells"), nb::arg("values"), nb::arg("q"), nb::arg("vectors"));
    m.def("three_phonon_spectrum", &three_phonon_spectrum, nb::arg("second_frequencies"),
          nb::arg("third_frequencies"), nb::arg("second"), nb::arg("third"), nb::arg("times"),
          nb::arg("second_vectors"), nb::arg("third_vectors"), nb::arg("live"), nb::arg("counts"),
          nb::arg("pair_offsets"), nb::arg("steps"), nb::arg("folded"), nb::arg("step"),
          nb::arg("count"), nb::arg("levels"), nb::arg("thermal"), nb::arg("degenerate"), nb::arg("width"),
          nb::arg("star_steps").none(), nb::arg("corners").none(), nb::arg("star_times").none(),
          nb::arg("same"), nb::arg("cancel").none() = nullptr);
    m.def("three_phonon_rates", &three_phonon_rates, nb::arg("frequencies"), nb::arg("levels"),
          nb::arg("second"), nb::arg("third"), nb::arg("live"), nb::arg("counts"),
          nb::arg("pair_offsets"), nb::arg("steps"), nb::arg("folded"), nb::arg("joined"),
          nb::arg("parted"), nb::arg("whole").none(), nb::arg("times"), nb::arg("vectors"),
          nb::arg("occupations"), nb::arg("degenerate"));
    m.def("phonon_quadruplets", &phonon_quadruplets, nb::arg("counts"), nb::arg("q"),
          nb::arg("images"), nb::arg("firsts"));
    m.def("fold_quartic", &fold_quartic, nb::arg("counts"), nb::arg("pair_offsets"),
          nb::arg("steps"), nb::arg("terms"), nb::arg("q"), nb::arg("vectors"));
    m.def("four_phonon_rates", &four_phonon_rates, nb::arg("frequencies"), nb::arg("vectors"),
          nb::arg("occupations"), nb::arg("changes").none(), nb::arg("sigma"), nb::arg("live"),
          nb::arg("same"), nb::arg("counts"), nb::arg("pair_offsets"), nb::arg("steps"),
          nb::arg("terms"), nb::arg("q"), nb::arg("folded"), nb::arg("quadruplets"),
          nb::arg("times"));
    m.def("level_surfaces", &level_surfaces, nb::arg("values"), nb::arg("parts"),
          nb::arg("tetrahedra"), nb::arg("start"), nb::arg("step"), nb::arg("count"));
    m.def("tetrahedron_weights", &tetrahedron_weights, nb::arg("frequencies"), nb::arg("levels"),
          nb::arg("points"), nb::arg("live"), nb::arg("counts"), nb::arg("steps"),
          nb::arg("corners"), nb::arg("times"), nb::arg("same"));
    m.def("tetrahedron_triplet_weights", &tetrahedron_triplet_weights, nb::arg("frequencies"),
          nb::arg("levels"), nb::arg("second"), nb::arg("third"), nb::arg("live"),
          nb::arg("counts"), nb::arg("steps"), nb::arg("corners"), nb::arg("times"),
          nb::arg("same"), nb::arg("whole"));
    m.def("isosurface", &isosurface, nb::arg("values"), nb::arg("pbc"), nb::arg("level"),
          nb::arg("left_handed"));
    m.def("basins", &basins, nb::arg("reference"), nb::arg("integrands"), nb::arg("offsets"),
          nb::arg("weights"), nb::arg("vacuum"), nb::arg("progress").none() = nb::none(),
          nb::arg("cancel").none() = nb::none());
    m.def("elastic_strain", &elastic_strain, nb::arg("positions"), nb::arg("matrix"),
          nb::arg("inverse"), nb::arg("origin"), nb::arg("pbc"), nb::arg("crystal"), nb::arg("a"),
          nb::arg("axial"), nb::arg("progress") = nb::none(), nb::arg("cancel").none() = nullptr);
    m.def("nye_tensor", &nye_tensor, nb::arg("positions"), nb::arg("matrix"),
          nb::arg("offsets"), nb::arg("neighbors"), nb::arg("shifts"), nb::arg("ideal_offsets"),
          nb::arg("ideal"), nb::arg("cosine"), nb::arg("progress") = nb::none(),
          nb::arg("cancel").none() = nullptr);
    m.def("delaunay_tetrahedra", &delaunay_tetrahedra, nb::arg("positions"), nb::arg("matrix"),
          nb::arg("origin"), nb::arg("pbc"), nb::arg("window") = 1e-10);
    m.def("surface_mesh", &surface_mesh, nb::arg("positions"), nb::arg("jittered"),
          nb::arg("matrix"), nb::arg("origin"), nb::arg("pbc"), nb::arg("radius"),
          nb::arg("smoothing"), nb::arg("regions"), nb::arg("progress") = nb::none(),
          nb::arg("cancel").none() = nullptr);
    m.def("voronoi", &voronoi, nb::arg("positions"), nb::arg("matrix"), nb::arg("origin"),
          nb::arg("pbc"), nb::arg("face_threshold"), nb::arg("relative_face_threshold"),
          nb::arg("edge_threshold"), nb::arg("faces"), nb::arg("polyhedra"),
          nb::arg("progress") = nb::none(), nb::arg("cancel").none() = nullptr);
    m.def("atomic_strain_search", &atomic_strain_search, nb::arg("cutoff"), nb::arg("reference"),
          nb::arg("reference_inverse"), nb::arg("reference_origin"), nb::arg("positions"),
          nb::arg("inverse"), nb::arg("origin"), nb::arg("pbc"), nb::arg("reference_matrix"),
          nb::arg("matrix"), nb::arg("tensor"), nb::arg("d2min"), nb::arg("progress") = nb::none(),
          nb::arg("cancel").none() = nullptr);
    m.def("atomic_strain_list", &atomic_strain_list, nb::arg("offsets"), nb::arg("neighbors"),
          nb::arg("shifts"), nb::arg("distances"), nb::arg("cutoff"), nb::arg("reference"),
          nb::arg("reference_inverse"), nb::arg("reference_origin"), nb::arg("positions"),
          nb::arg("inverse"), nb::arg("origin"), nb::arg("pbc"), nb::arg("reference_matrix"),
          nb::arg("matrix"), nb::arg("tensor"), nb::arg("d2min"), nb::arg("progress") = nb::none(),
          nb::arg("cancel").none() = nullptr);
    m.def("wave_densities", &wave_densities, nb::arg("positions"), nb::arg("matrix"),
          nb::arg("type"), nb::arg("types"), nb::arg("q_max"), nb::arg("progress") = nb::none(),
          nb::arg("cancel").none() = nullptr);
    m.def("wave_densities_at", &wave_densities_at, nb::arg("positions"), nb::arg("matrix"),
          nb::arg("type"), nb::arg("types"), nb::arg("hkl"), nb::arg("progress") = nb::none(),
          nb::arg("cancel").none() = nullptr);
    m.def("wave_modes", &wave_modes, nb::arg("fractional"), nb::arg("type"), nb::arg("types"),
          nb::arg("hkl"), nb::arg("strengths").none() = nb::none(), nb::arg("density") = true,
          nb::arg("progress") = nb::none(), nb::arg("cancel").none() = nullptr);
    bind_multislice<float>(m, "MultisliceSingle");
    bind_multislice<double>(m, "MultisliceDouble");
    bind_few_beams<float>(m, "FewBeamsSingle");
    bind_few_beams<double>(m, "FewBeamsDouble");
    bind_positron(m, "positron_state",
                  [](const analysis::PositronSample& s, bool single, double* density,
                     double* shares, const nb::object& progress, const CancelToken* cancel) {
                      analysis::PositronResult r;
                      run_released(
                          [&](const Control& control) {
                              r = single ? analysis::positron_state<float>(s, density, shares, control)
                                         : analysis::positron_state<double>(s, density, shares, control);
                          },
                          progress, cancel);
                      return r;
                  });
    bind_field_evaporation(m, "field_evaporation",
                           [](const analysis::EvaporationSample& s, std::int64_t ions,
                              const nb::object& progress, const CancelToken* cancel) {
                               analysis::EvaporationResult r;
                               run_released(
                                   [&](const Control& control) {
                                       const auto space = analysis::host_charges();
                                       r = analysis::evaporate(s, ions, *space, control);
                                   },
                                   progress, cancel);
                               return r;
                           });
    m.def("lens_image", &lens_image, nb::kw_only(), nb::arg("nx"), nb::arg("ny"),
          nb::arg("spectrum"), nb::arg("lx"), nb::arg("ly"), nb::arg("wavelength"),
          nb::arg("aperture"), nb::arg("aberrations"), nb::arg("illumination"),
          nb::arg("progress") = nb::none(), nb::arg("cancel").none() = nullptr);
    m.def("es_spread", &es_spread, nb::arg("fractional"), nb::arg("strength"), nb::arg("shift"),
          nb::arg("grid"), nb::arg("width"), nb::arg("beta"), nb::arg("progress") = nb::none(),
          nb::arg("cancel").none() = nullptr);
    m.def("detector_span", &detector_span, nb::arg("plan"), nb::arg("progress") = nb::none(),
          nb::arg("cancel").none() = nullptr);
    m.def("detector_mark", &detector_mark, nb::arg("plan"), nb::arg("scale"), nb::arg("low"), nb::arg("inner"),
          nb::arg("count"), nb::arg("marks"), nb::arg("progress") = nb::none(), nb::arg("cancel").none() = nullptr);
    m.def("detector_gather", &detector_gather, nb::arg("plan"), nb::arg("scale"), nb::arg("low"), nb::arg("inner"),
          nb::arg("count"), nb::arg("tile"), nb::arg("cubes"), nb::arg("corner"), nb::arg("width"), nb::arg("beta"),
          nb::arg("intensity"), nb::arg("progress") = nb::none(), nb::arg("cancel").none() = nullptr);
    m.def("detector_direct", &detector_direct, nb::arg("plan"), nb::arg("positions"), nb::arg("strength"),
          nb::arg("first"), nb::arg("intensity"), nb::arg("progress") = nb::none(),
          nb::arg("cancel").none() = nullptr);
    m.def("structure_factor", &structure_factor, nb::arg("positions"), nb::arg("matrix"),
          nb::arg("type"), nb::arg("types"), nb::arg("q_max"), nb::arg("bins"),
          nb::arg("block") = 0, nb::arg("weight").none() = nb::none(), nb::arg("progress") = nb::none(),
          nb::arg("cancel").none() = nullptr);
    m.def("pair_histogram", &pair_histogram, nb::arg("positions"), nb::arg("matrix"),
          nb::arg("origin"), nb::arg("pbc"), nb::arg("r_max"), nb::arg("bins"), nb::arg("type"),
          nb::arg("types"), nb::arg("progress") = nb::none(),
          nb::arg("cancel").none() = nullptr);
    m.def("pair_entropy", &pair_entropy,
          nb::arg("positions"), nb::arg("matrix"), nb::arg("offsets"), nb::arg("neighbors"),
          nb::arg("shifts"), nb::arg("distances"), nb::arg("sorted"), nb::arg("cutoff"),
          nb::arg("sigma"), nb::arg("density"), nb::arg("progress") = nb::none(),
          nb::arg("cancel").none() = nullptr);
    m.def("lindemann", &lindemann, nb::arg("positions"), nb::arg("progress") = nb::none(),
          nb::arg("cancel").none() = nullptr);
    m.def("atomic_temperature", &atomic_temperature,
          nb::arg("positions"), nb::arg("matrix"), nb::arg("offsets"), nb::arg("neighbors"),
          nb::arg("shifts"), nb::arg("distances"), nb::arg("sorted"), nb::arg("cutoff"),
          nb::arg("mass"), nb::arg("velocities"), nb::arg("energy_unit"), nb::arg("boltzmann"),
          nb::arg("progress") = nb::none(), nb::arg("cancel").none() = nullptr);
    m.def("pair_entropy_search", &pair_entropy_search, nb::arg("positions"), nb::arg("matrix"),
          nb::arg("origin"), nb::arg("pbc"), nb::arg("cutoff"), nb::arg("sigma"),
          nb::arg("density"), nb::arg("progress") = nb::none(),
          nb::arg("cancel").none() = nullptr);
    m.def("pair_histogram_list", &pair_histogram_list, nb::arg("offsets"),
          nb::arg("neighbors"), nb::arg("distances"), nb::arg("r_max"), nb::arg("bins"),
          nb::arg("type"), nb::arg("types"), nb::arg("progress") = nb::none(),
          nb::arg("cancel").none() = nullptr);
    m.def("count_neighbors_list", &count_neighbors_list, nb::arg("offsets"),
          nb::arg("neighbors"), nb::arg("distances"), nb::arg("type"), nb::arg("types"),
          nb::arg("limits"), nb::arg("progress") = nb::none(),
          nb::arg("cancel").none() = nullptr);
    m.def("count_neighbors", &count_neighbors, nb::arg("positions"), nb::arg("matrix"),
          nb::arg("origin"), nb::arg("pbc"), nb::arg("type"), nb::arg("types"),
          nb::arg("limits"), nb::arg("per_pair"), nb::arg("progress") = nb::none(),
          nb::arg("cancel").none() = nullptr);
    m.def("clusters_search", &clusters_search, nb::arg("positions"), nb::arg("matrix"),
          nb::arg("origin"), nb::arg("pbc"), nb::arg("type"), nb::arg("types"),
          nb::arg("limits"), nb::arg("per_pair"), nb::arg("progress") = nb::none(),
          nb::arg("cancel").none() = nullptr);
    m.def("bond_angles_search", &bond_angles_search, nb::arg("positions"), nb::arg("matrix"),
          nb::arg("origin"), nb::arg("pbc"), nb::arg("type"), nb::arg("types"),
          nb::arg("limits"), nb::arg("per_pair"), nb::arg("bins"),
          nb::arg("progress") = nb::none(), nb::arg("cancel").none() = nullptr);
    m.def("atomic_temperature_search", &atomic_temperature_search, nb::arg("positions"),
          nb::arg("matrix"), nb::arg("origin"), nb::arg("pbc"), nb::arg("cutoff"),
          nb::arg("mass"), nb::arg("velocities"), nb::arg("energy_unit"), nb::arg("boltzmann"),
          nb::arg("progress") = nb::none(), nb::arg("cancel").none() = nullptr);
    m.def("bond_angles", &bond_angles,
          nb::arg("positions"), nb::arg("matrix"), nb::arg("offsets"), nb::arg("neighbors"),
          nb::arg("shifts"), nb::arg("distances"), nb::arg("sorted"), nb::arg("cutoff"),
          nb::arg("type"), nb::arg("types"), nb::arg("bins"), nb::arg("limits").none(),
          nb::arg("progress") = nb::none(), nb::arg("cancel").none() = nullptr);
}

}  // namespace mdapy::bindings
