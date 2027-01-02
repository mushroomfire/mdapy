// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Bindings of the compiled calculators.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "bindings/control.h"
#include "bindings/scattering.h"
#include "bindings/spins.h"
#include "bindings/frames.h"
#include "calculators/adp.h"
#include "calculators/d3.h"
#include "calculators/eam.h"
#include "calculators/many_body.h"
#include "calculators/meam.h"
#include "calculators/mirap.h"
#include "calculators/nep.h"
#include "calculators/once.h"
#include "calculators/pair.h"
#include "calculators/scattering.h"
#include "calculators/spin.h"
#include "calculators/stillinger_weber.h"
#include "calculators/tersoff.h"
#include "neighbor/frames.h"
#include "core/index.h"
#include "core/parallel.h"
#include "monte_carlo/exchange.h"
#include "monte_carlo/mirap_swaps.h"
#include "monte_carlo/nep_swaps.h"
#include "monte_carlo/nothing.h"
#include "monte_carlo/semi_grand.h"
#include "monte_carlo/swap.h"

namespace mdapy::bindings {
namespace {

using Table = nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Species = nb::ndarray<const std::int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Offsets = nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Neighbors = nb::ndarray<const index_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Positions = nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;
using Matrix = nb::ndarray<const double, nb::shape<3, 3>, nb::c_contig, nb::device::cpu>;
using Shifts = nb::ndarray<const std::int8_t, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;
using Mask = nb::ndarray<const bool, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Flat = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

template <class T>
nb::object new_array(std::size_t ndim, const std::size_t* shape, T*& data) {
    std::size_t size = 1;
    for (std::size_t k = 0; k < ndim; ++k) {
        size *= shape[k];
    }
    data = new T[size];
    nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<T*>(p); });
    return nb::ndarray<nb::numpy, T>(data, ndim, shape, owner).cast();
}

// embedding: (elements, nrho); density: (elements, nr); pair: (elements *
// (elements + 1) / 2, nr), the lower triangle by rows.
// rho_max: where the embedding energy goes on linearly, by default the end
// of its table; LAMMPS puts it one step beyond for funcfl files
calculators::EamPotential make_eam(Table embedding, Table density, Table pair, double drho,
                                   double dr, double cutoff, std::optional<double> rho_max) {
    if (pair.shape(1) != density.shape(1)) {
        throw std::invalid_argument("inconsistent EAM tables");
    }
    const auto nrho = static_cast<int>(embedding.shape(1));
    return calculators::make_eam_potential(
        embedding.data(), static_cast<int>(embedding.shape(0)), nrho, density.data(),
        static_cast<int>(density.shape(0)), pair.data(), static_cast<int>(pair.shape(0)),
        static_cast<int>(density.shape(1)), drho, dr, cutoff,
        rho_max.value_or((nrho - 1) * drho));
}

// Whether every index lies in [0, n), found by the threads without the GIL, as
// each step of a dynamics asks: the sign bits of j and of n - 1 - j, one of
// which is set for an index outside, gathered without a comparison, which the
// vector instructions of any x86-64 do.
bool within(const index_t* indices, std::int64_t count, std::int64_t n) {
    using Bits = std::make_unsigned_t<index_t>;
    if (count == 0) return true;
    if (n <= 0) return false;
    constexpr auto kLargest = static_cast<std::int64_t>(std::numeric_limits<index_t>::max());
    const auto last = static_cast<Bits>(std::min(n - 1, kLargest));
    nb::gil_scoped_release release;
    const Bits outside = parallel_reduce(
        count, 0, Bits{0},
        [&](std::int64_t begin, std::int64_t end) {
            Bits bits = 0;
            for (std::int64_t p = begin; p < end; ++p) {
                const auto j = static_cast<Bits>(indices[p]);
                bits |= j | (last - j);
            }
            return bits;
        },
        [](Bits a, Bits b) { return a | b; });
    return (outside >> (std::numeric_limits<Bits>::digits - 1)) == 0;
}

using Reverse = nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// The reverse of each pair given, after checking that one is given for each
// and that each lies among the pairs; null when none is given.
const std::int64_t* reverse_of(const std::optional<Reverse>& reverse, Neighbors neighbors) {
    if (!reverse.has_value()) {
        return nullptr;
    }
    const auto count = static_cast<std::int64_t>(neighbors.shape(0));
    if (static_cast<std::int64_t>(reverse->shape(0)) != count) {
        throw std::invalid_argument("a reverse for each pair");
    }
    const std::int64_t* r = reverse->data();
    {
        nb::gil_scoped_release release;
        const bool inside = parallel_reduce(
            count, 0, true,
            [&](std::int64_t begin, std::int64_t end) {
                for (std::int64_t q = begin; q < end; ++q) {
                    if (r[q] < 0 || r[q] >= count) {
                        return false;
                    }
                }
                return true;
            },
            [](bool a, bool b) { return a && b; });
        if (!inside) {
            throw std::invalid_argument("a reverse pair is outside the pairs");
        }
    }
    return r;
}

// For each pair (i, j, s) of a full neighbor list, the index of (j, i, -s).
nb::object reverse_pairs(Offsets offsets, Neighbors neighbors, Shifts shifts) {
    const auto n = static_cast<std::int64_t>(offsets.shape(0)) - 1;
    if (n < 0 || neighbors.shape(0) != shifts.shape(0) ||
        offsets.data()[n] != static_cast<std::int64_t>(neighbors.shape(0)) ||
        !within(neighbors.data(), static_cast<std::int64_t>(neighbors.shape(0)), n)) {
        throw std::invalid_argument("not a neighbor list");
    }
    std::int64_t* out;
    const std::size_t shape[1] = {neighbors.shape(0)};
    nb::object result = new_array(1, shape, out);
    run_released(
        [&](const Control& control) {
            const std::vector<std::int64_t> reverse = calculators::reverse_pairs(
                n, offsets.data(), neighbors.data(), shifts.data(), control);
            std::copy(reverse.begin(), reverse.end(), out);
        },
        nb::none(), nullptr);
    return result;
}

// One sweep of the directions of the magnetic moments, in place. anisotropy and axes: of
// each atom, or one for all; kinds and table: the tensors the pairs add to their couplings.
void spin_sweep(nb::ndarray<double, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu> spins,
                Offsets order, Offsets offsets, Neighbors neighbors, Flat couplings,
                std::optional<Species> kinds, std::optional<SpinTensors> table, Flat rates,
                Positions fields, Flat anisotropy, Positions axes, double h, bool cayley,
                int iterations, double damping, std::optional<Positions> noise) {
    const auto n = static_cast<std::int64_t>(spins.shape(0));
    const auto pairs = static_cast<std::int64_t>(neighbors.shape(0));
    const bool of_atoms = anisotropy.shape(0) != 1;
    if (offsets.shape(0) != static_cast<std::size_t>(n) + 1 || offsets.data()[0] != 0 ||
        offsets.data()[n] != pairs || couplings.shape(0) != neighbors.shape(0) ||
        !within(neighbors.data(), pairs, n) || rates.shape(0) != spins.shape(0) ||
        fields.shape(0) != spins.shape(0) || axes.shape(0) != anisotropy.shape(0) ||
        (of_atoms && anisotropy.shape(0) != spins.shape(0)) ||
        kinds.has_value() != table.has_value() ||
        (kinds && (kinds->shape(0) != neighbors.shape(0) ||
                   !std::all_of(kinds->data(), kinds->data() + pairs,
                                [rows = static_cast<std::int64_t>(table->shape(0))](
                                    std::int32_t k) { return k >= 0 && k < rows; }))) ||
        (noise && noise->shape(0) != spins.shape(0))) {
        throw std::invalid_argument("the terms of the moments do not fit the atoms");
    }
    for (std::int64_t i = 0; i < n; ++i) {
        if (offsets.data()[i + 1] < offsets.data()[i]) {
            throw std::invalid_argument("the terms of the moments do not fit the atoms");
        }
    }
    const std::span<const std::int64_t> turned(order.data(), order.shape(0));
    if (std::ranges::any_of(turned, [n](std::int64_t i) { return i < 0 || i >= n; })) {
        throw std::invalid_argument("the order of the sweep names atoms that are not there");
    }
    const calculators::SpinTerms terms{.bonds = {.offsets = offsets.data(),
                                                 .neighbors = neighbors.data(),
                                                 .couplings = couplings.data(),
                                                 .kinds = kinds ? kinds->data() : nullptr,
                                                 .table = table ? table->data() : nullptr},
                                       .rates = rates.data(),
                                       .fields = fields.data(),
                                       .anisotropy = anisotropy.data(),
                                       .axes = axes.data(),
                                       .of_atoms = of_atoms};
    const double* drawn = noise ? noise->data() : nullptr;
    nb::gil_scoped_release release;
    calculators::spin_sweep(terms, turned, h, cayley, iterations, damping, drawn, spins.data());
}

// The bond of each pair, or -1.
nb::object match_bonds(Offsets offsets, Neighbors neighbors, Positions vectors, Species types,
                       Positions bonds,
                       nb::ndarray<const std::int32_t, nb::shape<-1, 2>, nb::c_contig,
                                   nb::device::cpu>
                           bond_types,
                       double near) {
    const auto n = static_cast<std::int64_t>(types.shape(0));
    const auto pairs = static_cast<std::int64_t>(neighbors.shape(0));
    if (offsets.shape(0) != types.shape(0) + 1 || offsets.data()[n] != pairs ||
        vectors.shape(0) != neighbors.shape(0) || !within(neighbors.data(), pairs, n) ||
        bond_types.shape(0) != bonds.shape(0)) {
        throw std::invalid_argument("the bonds or the pairs do not fit");
    }
    auto* found = new std::int32_t[neighbors.shape(0)];
    nb::capsule owner(found, [](void* p) noexcept { delete[] static_cast<std::int32_t*>(p); });
    {
        nb::gil_scoped_release release;
        calculators::match_bonds(n, offsets.data(), neighbors.data(), vectors.data(), types.data(),
                                 static_cast<std::int64_t>(bonds.shape(0)), bonds.data(),
                                 bond_types.data(), near, found);
    }
    return nb::ndarray<nb::numpy, std::int32_t>(found, {neighbors.shape(0)}, owner).cast();
}

// The number of centres among the atoms, the first of them.
std::int64_t centres_of(std::int64_t centers, Species species) {
    const auto n = static_cast<std::int64_t>(species.shape(0));
    if (centers < 0 || centers > n) {
        throw std::invalid_argument("the centres are not among the atoms");
    }
    return centers;
}

// The atoms and their neighbor list fit together and the species lie below count.
void check_input(std::int64_t count, Species species, Positions positions, Offsets offsets,
                 Neighbors neighbors, Shifts shifts) {
    const auto n = static_cast<std::int64_t>(species.shape(0));
    if (positions.shape(0) != species.shape(0) ||
        offsets.shape(0) != static_cast<std::size_t>(n) + 1 ||
        neighbors.shape(0) != shifts.shape(0) ||
        offsets.data()[n] != static_cast<std::int64_t>(neighbors.shape(0))) {
        throw std::invalid_argument("the neighbor list does not fit the atoms");
    }
    // the rows one after another from the first pair to the last: none reaches
    // outside the pairs
    bool ordered = offsets.data()[0] == 0;
    for (std::int64_t i = 0; i < n; ++i) {
        ordered = ordered && offsets.data()[i] <= offsets.data()[i + 1];
    }
    if (!ordered) {
        throw std::invalid_argument("the offsets of the neighbor list do not go up from 0");
    }
    if (!within(neighbors.data(), static_cast<std::int64_t>(neighbors.shape(0)), n)) {
        throw std::invalid_argument("a neighbor index is outside the atoms");
    }
    for (std::int64_t i = 0; i < n; ++i) {
        if (species.data()[i] < 0 || species.data()[i] >= count) {
            throw std::invalid_argument("a species index is outside the potential");
        }
    }
}

using Values = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// That a list and a mask fit atoms of so many elements.
void check_swaps(int elements, const Species& species, const Positions& positions,
                 const Offsets& offsets, const Neighbors& neighbors, const Shifts& shifts,
                 const std::optional<Mask>& mask) {
    const auto n = static_cast<std::int64_t>(species.shape(0));
    if (n == 0 || positions.shape(0) != species.shape(0) ||
        offsets.shape(0) != static_cast<std::size_t>(n) + 1 ||
        neighbors.shape(0) != shifts.shape(0) || (mask && mask->shape(0) != species.shape(0)) ||
        offsets.data()[n] != static_cast<std::int64_t>(neighbors.shape(0)) ||
        !within(neighbors.data(), static_cast<std::int64_t>(neighbors.shape(0)), n)) {
        throw std::invalid_argument("the neighbor list or the mask does not fit the atoms");
    }
    for (std::int64_t i = 0; i < n; ++i) {
        if (species.data()[i] < 0 || species.data()[i] >= elements) {
            throw std::invalid_argument("a species index is outside the potential");
        }
    }
}

const std::uint8_t* bytes_of(const std::optional<Mask>& mask) {
    return mask ? reinterpret_cast<const std::uint8_t*>(mask->data()) : nullptr;
}

// pairs: (P, 2) species that trade places; mask: (n,) the atoms that may.
void make_eam_swaps(monte_carlo::SwapChain* chain, const calculators::EamPotential& potential,
                    Species species, Positions positions, Matrix matrix, Offsets offsets,
                    Neighbors neighbors, Shifts shifts, std::vector<std::pair<int, int>> pairs,
                    std::optional<Mask> mask, std::uint64_t seed, double max_distance) {
    check_swaps(potential.elements, species, positions, offsets, neighbors, shifts, mask);
    nb::gil_scoped_release release;
    new (chain) monte_carlo::SwapChain(
        potential, static_cast<std::int64_t>(species.shape(0)), species.data(), positions.data(),
        matrix.data(), offsets.data(), neighbors.data(), shifts.data(), std::move(pairs),
        bytes_of(mask), seed, max_distance);
}

// The chain of a model whose energy, a Swaps, also takes the list. model: a
// NepModel or a MirapModel.
template <class Swaps, class Model>
void make_model_swaps(monte_carlo::SwapChain* chain, const Model& model, Species species,
                      Positions positions, Matrix matrix, Offsets offsets, Neighbors neighbors,
                      Shifts shifts, std::vector<std::pair<int, int>> pairs,
                      std::optional<Mask> mask, std::uint64_t seed, double max_distance) {
    check_swaps(model.types, species, positions, offsets, neighbors, shifts, mask);
    nb::gil_scoped_release release;
    new (chain) monte_carlo::SwapChain(
        model.types, model.cutoff(),
        [&](const monte_carlo::Rows& rows) {
            return std::make_unique<Swaps>(
                model, rows, positions.data(), matrix.data(), offsets.data(), neighbors.data(),
                shifts.data());
        },
        static_cast<std::int64_t>(species.shape(0)), species.data(), positions.data(),
        matrix.data(), offsets.data(), neighbors.data(), shifts.data(), std::move(pairs),
        bytes_of(mask), seed, max_distance);
}

using Atoms = nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// The number of elements of a potential and its cutoff.
template <class Model>
std::pair<int, double> reach_of(const Model& model) {
    if constexpr (std::is_same_v<Model, calculators::EamPotential>) {
        return {model.elements, model.cutoff};
    } else {
        return {model.types, model.cutoff()};
    }
}

// What makes the energy, a Swaps, of a model and a list. nothing: the species
// that is no atom, -1 for none (monte_carlo/nothing.h).
template <class Swaps, class Model>
monte_carlo::MakeEnergy energy_maker(const Model& model, Positions positions, Matrix matrix,
                                     Offsets offsets, Neighbors neighbors, Shifts shifts,
                                     int nothing = -1) {
    return [&model, nothing, x = positions.data(), h = matrix.data(), o = offsets.data(),
            j = neighbors.data(), s = shifts.data()](const monte_carlo::Rows& rows)
               -> std::unique_ptr<monte_carlo::SwapEnergy> {
        std::unique_ptr<Swaps> energy;
        if constexpr (std::is_same_v<Swaps, monte_carlo::EamSwaps>) {
            energy = std::make_unique<Swaps>(model, rows);
        } else {
            energy = std::make_unique<Swaps>(model, rows, x, h, o, j, s);
        }
        energy->set_nothing(nothing);
        return energy;
    };
}

// The chain of the changes of element. set: the species that atoms change
// between; mask: (n,) the atoms that may.
template <class Swaps, class Model>
void make_changes(monte_carlo::ChangeChain* chain, const Model& model, Species species,
                  Positions positions, Matrix matrix, Offsets offsets, Neighbors neighbors,
                  Shifts shifts, std::vector<int> set, std::optional<Mask> mask,
                  std::uint64_t seed) {
    const auto [types, cutoff] = reach_of(model);
    check_swaps(types, species, positions, offsets, neighbors, shifts, mask);
    const auto make = energy_maker<Swaps>(model, positions, matrix, offsets, neighbors, shifts);
    nb::gil_scoped_release release;
    new (chain) monte_carlo::ChangeChain(
        types, cutoff, make, static_cast<std::int64_t>(species.shape(0)), species.data(),
        positions.data(), matrix.data(), offsets.data(), neighbors.data(), shifts.data(),
        std::move(set), bytes_of(mask), seed);
}

// The chain of atoms of the species gas that come and go: a model with nothing.
// points: (n,) the atoms and trial points that may.
template <class Swaps, class Model>
void make_exchanges(monte_carlo::ExchangeChain* chain, const Model& model, Species species,
                    Positions positions, Matrix matrix, Offsets offsets, Neighbors neighbors,
                    Shifts shifts, std::array<double, 3> origin, std::array<bool, 3> pbc, int gas,
                    std::optional<Mask> points, std::uint64_t seed) {
    const int types = reach_of(model).first;
    const double cutoff = reach_of(model).second;
    check_swaps(types, species, positions, offsets, neighbors, shifts, points);
    const auto make =
        energy_maker<Swaps>(model, positions, matrix, offsets, neighbors, shifts, types - 1);
    nb::gil_scoped_release release;
    new (chain) monte_carlo::ExchangeChain(
        types, cutoff, make, static_cast<std::int64_t>(species.shape(0)), species.data(),
        positions.data(), matrix.data(), origin.data(), pbc.data(), offsets.data(),
        neighbors.data(), shifts.data(), gas, bytes_of(points), seed);
}

// What a round did: points that were not there, inserted, points that were there,
// removed, the sum of the changes of the energy, energies computed and in how many
// steps.
nb::tuple tuple_of(const monte_carlo::ExchangeCounts& c) {
    return nb::make_tuple(c.trials, c.inserted, c.present, c.removed, c.energy, c.energies,
                          c.steps);
}

// atoms: (C,) and to: (C,) the species that each of them alone becomes. nothing:
// as of energy_maker.
template <class Swaps, class Model>
nb::object single_changes(const Model& model, Species species, Positions positions, Matrix matrix,
                          Offsets offsets, Neighbors neighbors, Shifts shifts, Atoms atoms,
                          Species to, int nothing) {
    const int types = reach_of(model).first;
    const double cutoff = reach_of(model).second;
    check_swaps(types, species, positions, offsets, neighbors, shifts, std::nullopt);
    const auto n = static_cast<std::int64_t>(species.shape(0));
    if (atoms.shape(0) != to.shape(0)) throw std::invalid_argument("a species for each atom");
    for (std::size_t k = 0; k < atoms.shape(0); ++k) {
        if (atoms.data()[k] < 0 || atoms.data()[k] >= n || to.data()[k] < 0 ||
            to.data()[k] >= types) {
            throw std::invalid_argument("no such atom or species");
        }
    }
    const auto make =
        energy_maker<Swaps>(model, positions, matrix, offsets, neighbors, shifts, nothing);
    double* changes;
    const std::size_t shape[1] = {atoms.shape(0)};
    nb::object out = new_array(1, shape, changes);
    run_released(
        [&](const Control& control) {
            monte_carlo::single_changes(cutoff, make, n, species.data(), positions.data(),
                                        matrix.data(), offsets.data(), neighbors.data(),
                                        shifts.data(), static_cast<std::int64_t>(shape[0]),
                                        atoms.data(), to.data(), changes, control);
        },
        nb::none(), nullptr);
    return out;
}

nb::tuple run_swaps(monte_carlo::SwapChain& chain, std::int64_t batches, std::int64_t first,
                    double kt, nb::handle progress, const CancelToken* cancel) {
    monte_carlo::SwapCounts counts;
    run_released([&](const Control& control) { counts = chain.run(batches, first, kt, control); },
                 progress, cancel);
    return nb::make_tuple(counts.drawn, counts.attempted, counts.accepted, counts.energy,
                          counts.kept);
}

template <class T>
nb::object copied(const std::vector<T>& values) {
    T* data;
    const std::size_t shape[1] = {values.size()};
    nb::object out = new_array(1, shape, data);
    std::copy(values.begin(), values.end(), data);
    return out;
}

template <class Swaps, class Model>
void bind_single_changes(nb::module_& m) {
    m.def("single_changes", &single_changes<Swaps, Model>, nb::arg("model"), nb::arg("species"),
          nb::arg("positions"), nb::arg("matrix"), nb::arg("offsets"), nb::arg("neighbors"),
          nb::arg("shifts"), nb::arg("atoms"), nb::arg("to"), nb::arg("nothing") = -1);
    m.def("with_nothing", [](const Model& model) { return monte_carlo::with_nothing(model); },
          nb::arg("model"));
}

template <class Swaps, class Model>
void bind_changes(nb::class_<monte_carlo::ChangeChain>& chain) {
    chain.def("__init__", &make_changes<Swaps, Model>, nb::keep_alive<1, 2>(), nb::arg("model"),
              nb::arg("species"), nb::arg("positions"), nb::arg("matrix"), nb::arg("offsets"),
              nb::arg("neighbors"), nb::arg("shifts"), nb::arg("set"), nb::arg("mask").none(),
              nb::arg("seed"));
}

template <class Swaps, class Model>
void bind_exchanges(nb::class_<monte_carlo::ExchangeChain>& chain) {
    chain.def("__init__", &make_exchanges<Swaps, Model>, nb::keep_alive<1, 2>(),
              nb::arg("model"), nb::arg("species"), nb::arg("positions"), nb::arg("matrix"),
              nb::arg("offsets"), nb::arg("neighbors"), nb::arg("shifts"), nb::arg("origin"),
              nb::arg("pbc"), nb::arg("gas"), nb::arg("points").none(), nb::arg("seed"));
}

// The first pass of EAM for the first centers atoms: their embedding
// energies and the slopes of their embedding functions.
nb::tuple eam_densities(const calculators::EamPotential& potential, Species species,
                        Positions positions, Matrix matrix, Offsets offsets, Neighbors neighbors,
                        Shifts shifts, std::int64_t centers) {
    check_input(potential.elements, species, positions, offsets, neighbors, shifts);
    const std::int64_t c = centres_of(centers, species);
    double *energies, *slopes;
    const std::size_t shape[1] = {static_cast<std::size_t>(c)};
    nb::object e = new_array(1, shape, energies);
    nb::object s = new_array(1, shape, slopes);
    run_released(
        [&](const Control& control) {
            calculators::eam_densities(potential, c, species.data(), positions.data(),
                                       matrix.data(), offsets.data(), neighbors.data(),
                                       shifts.data(), energies, slopes, control);
        },
        nb::none(), nullptr);
    return nb::make_tuple(e, s);
}

// The second: given the slopes of every atom, the energies of the centres
// (their embedding energies given, the pair energies added), their forces
// and, with virial, their virials (None without).
nb::tuple eam_forces(const calculators::EamPotential& potential, Species species,
                     Positions positions, Matrix matrix, Offsets offsets, Neighbors neighbors,
                     Shifts shifts, Values slopes, Values embedding, bool virial, bool heat) {
    check_input(potential.elements, species, positions, offsets, neighbors, shifts);
    const std::int64_t c = centres_of(static_cast<std::int64_t>(embedding.shape(0)), species);
    if (slopes.shape(0) != species.shape(0)) {
        throw std::invalid_argument("a slope for each atom");
    }
    double *energies, *forces, *virials = nullptr;
    const std::size_t shape1[1] = {static_cast<std::size_t>(c)};
    const std::size_t shape2[2] = {static_cast<std::size_t>(c), 3};
    const std::size_t shape3[3] = {static_cast<std::size_t>(c), 3, 3};
    nb::object e = new_array(1, shape1, energies);
    nb::object f = new_array(2, shape2, forces);
    nb::object w = virial ? new_array(3, shape3, virials) : nb::none();
    std::copy(embedding.data(), embedding.data() + c, energies);
    run_released(
        [&](const Control& control) {
            calculators::eam_forces(potential, c, species.data(), positions.data(),
                                    matrix.data(), offsets.data(), neighbors.data(),
                                    shifts.data(), slopes.data(), energies, forces, virials,
                                    control, heat);
        },
        nb::none(), nullptr);
    return nb::make_tuple(e, f, w);
}

nb::tuple compute_eam(const calculators::EamPotential& potential, Species species,
                      Positions positions, Matrix matrix, Offsets offsets, Neighbors neighbors,
                      Shifts shifts, nb::handle progress, const CancelToken* cancel,
                      bool heat, bool virial, bool once, bool energy) {
    const auto n = static_cast<std::int64_t>(species.shape(0));
    check_input(potential.elements, species, positions, offsets, neighbors, shifts);
    double *energies = nullptr, *forces, *virials = nullptr;
    const std::size_t shape1[1] = {static_cast<std::size_t>(n)};
    const std::size_t shape2[2] = {static_cast<std::size_t>(n), 3};
    const std::size_t shape3[3] = {static_cast<std::size_t>(n), 3, 3};
    // on several threads they come at no cost
    nb::object e = energy || !once ? new_array(1, shape1, energies) : nb::none();
    nb::object f = new_array(2, shape2, forces);
    nb::object w = virial ? new_array(3, shape3, virials) : nb::none();
    run_released(
        [&](const Control& control) {
            calculators::compute_eam(potential, n, species.data(), positions.data(),
                                     matrix.data(), offsets.data(), neighbors.data(),
                                     shifts.data(), energies, forces, virials, control,
                                     heat, once);
        },
        progress, cancel);
    return nb::make_tuple(e, f, w);
}


// style: "lj/cut", "morse", "ufm" or "zbl"; cutsq and offset: (species,
// species); coefficients: (species, species, pair_width(style)), see
// PairPotential.
calculators::PairPotential make_pair(const std::string& style, Flat cutsq, Flat offset,
                                     Flat coefficients) {
    calculators::PairStyle kind;
    if (style == "lj/cut") {
        kind = calculators::PairStyle::LennardJones;
    } else if (style == "morse") {
        kind = calculators::PairStyle::Morse;
    } else if (style == "ufm") {
        kind = calculators::PairStyle::UhlenbeckFord;
    } else if (style == "zbl") {
        kind = calculators::PairStyle::ZBL;
    } else {
        throw std::invalid_argument("unknown pair style");
    }
    const auto t = static_cast<std::size_t>(std::llround(std::sqrt(double(cutsq.shape(0)))));
    const auto width = static_cast<std::size_t>(calculators::pair_width(kind));
    if (t == 0 || t * t != cutsq.shape(0) || offset.shape(0) != t * t ||
        coefficients.shape(0) != width * t * t) {
        throw std::invalid_argument("inconsistent pair tables");
    }
    return calculators::make_pair_potential(kind, static_cast<int>(t), cutsq.data(),
                                            offset.data(), coefficients.data());
}

using Ids = nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Origin = nb::ndarray<const double, nb::shape<3>, nb::c_contig, nb::device::cpu>;
using Periodic = nb::ndarray<const bool, nb::shape<3>, nb::c_contig, nb::device::cpu>;

// A NumPy array that owns the memory of a vector, without copying it.
template <class T, class A>
nb::object to_array(std::vector<T, A>&& values, std::initializer_list<std::size_t> shape) {
    auto* owned = new std::vector<T, A>(std::move(values));
    nb::capsule owner(owned, [](void* p) noexcept { delete static_cast<std::vector<T, A>*>(p); });
    return nb::ndarray<nb::numpy, T>(owned->data(), shape.size(), shape.begin(), owner).cast();
}

// The arrays of a list of pairs: offsets, neighbors, shifts and, when kept,
// distances.
nb::tuple pair_arrays(calculators::OncePairs&& pairs, bool distances) {
    const std::size_t n = pairs.offsets.size(), count = pairs.neighbors.size();
    nb::object a = to_array(std::move(pairs.offsets), {n});
    nb::object b = to_array(std::move(pairs.neighbors), {count});
    nb::object c = to_array(std::move(pairs.shifts), {count, 3});
    if (!distances) return nb::make_tuple(a, b, c);
    return nb::make_tuple(a, b, c, to_array(std::move(pairs.distances), {count}));
}

// The pairs of a full list in the order that sums alike on one thread and on
// several, or with half those that one thread computes (calculators/once.h).
nb::tuple pairs_in_order(Offsets offsets, Neighbors neighbors, Shifts shifts, bool half) {
    const auto n = static_cast<std::int64_t>(offsets.shape(0)) - 1;
    if (n < 0 || neighbors.shape(0) != shifts.shape(0) ||
        offsets.data()[n] != static_cast<std::int64_t>(neighbors.shape(0))) {
        throw std::invalid_argument("the neighbor list does not fit the atoms");
    }
    calculators::OncePairs pairs;
    {
        nb::gil_scoped_release release;
        pairs = half ? calculators::later_halves(n, offsets.data(), neighbors.data(), shifts.data())
                     : calculators::rows_in_order(n, offsets.data(), neighbors.data(),
                                                  shifts.data());
    }
    return pair_arrays(std::move(pairs), false);
}

// The pairs each process of MPI computes once of its first centers atoms,
// found by one search on one thread, with their distances; with full, the
// full list of those atoms after them.
nb::tuple build_once(Positions positions, Matrix matrix, Origin origin, Periodic pbc,
                     double cutoff, std::int64_t centers, Ids ids, bool full) {
    const auto n = static_cast<std::int64_t>(positions.shape(0));
    if (ids.shape(0) != positions.shape(0) || centers < 0 || centers > n) {
        throw std::invalid_argument("an id for each atom, and centers among them");
    }
    calculators::OncePairs once, all;
    {
        nb::gil_scoped_release release;
        once = calculators::build_once(positions.data(), n, matrix.data(), origin.data(),
                                       pbc.data(), cutoff, centers, ids.data(),
                                       full ? &all : nullptr);
    }
    if (!full) return pair_arrays(std::move(once), true);
    return nb::make_tuple(pair_arrays(std::move(once), true), pair_arrays(std::move(all), true));
}

// The pairs of a full neighbor list of the atoms that a process of MPI
// computes on one thread, each pair once among the processes: offsets, j and
// shifts of a list of their own.
nb::tuple once_pairs(Offsets offsets, Neighbors neighbors, Shifts shifts, std::int64_t centers,
                     Ids ids, Positions positions, Matrix matrix) {
    const auto n = static_cast<std::int64_t>(positions.shape(0));
    if (offsets.shape(0) != static_cast<std::size_t>(n) + 1 ||
        neighbors.shape(0) != shifts.shape(0) ||
        offsets.data()[n] != static_cast<std::int64_t>(neighbors.shape(0)) ||
        ids.shape(0) != positions.shape(0) || centers < 0 || centers > n ||
        !within(neighbors.data(), static_cast<std::int64_t>(neighbors.shape(0)), n)) {
        throw std::invalid_argument("the neighbor list does not fit the atoms");
    }
    calculators::OncePairs once;
    {
        nb::gil_scoped_release release;
        once = calculators::once_pairs(n, centers, offsets.data(), neighbors.data(),
                                       shifts.data(), ids.data(), positions.data(),
                                       matrix.data());
    }
    return pair_arrays(std::move(once), false);
}

// On one thread, each pair once among the processes of MPI: the densities the
// pairs of the first centers atoms give every atom.
nb::object eam_densities_once(const calculators::EamPotential& potential, Species species,
                              Positions positions, Matrix matrix, Offsets offsets,
                              Neighbors neighbors, Shifts shifts, std::int64_t centers) {
    check_input(potential.elements, species, positions, offsets, neighbors, shifts);
    const std::int64_t c = centres_of(centers, species);
    double* rho;
    const std::size_t shape[1] = {species.shape(0)};
    nb::object out = new_array(1, shape, rho);
    std::fill(rho, rho + species.shape(0), 0.0);
    {
        nb::gil_scoped_release release;
        calculators::eam_densities_once(potential, c, species.data(), positions.data(),
                                        matrix.data(), offsets.data(), neighbors.data(),
                                        shifts.data(), rho);
    }
    return out;
}

// The embedding energies and slopes of the first atoms, one for each density.
nb::tuple eam_embedding(const calculators::EamPotential& potential, Species species,
                        Values rho) {
    const auto c = static_cast<std::int64_t>(rho.shape(0));
    if (c > static_cast<std::int64_t>(species.shape(0))) {
        throw std::invalid_argument("more densities than atoms");
    }
    for (std::int64_t i = 0; i < c; ++i) {
        if (species.data()[i] < 0 || species.data()[i] >= potential.elements) {
            throw std::invalid_argument("a species index is outside the potential");
        }
    }
    double *energies, *slopes;
    const std::size_t shape[1] = {static_cast<std::size_t>(c)};
    nb::object e = new_array(1, shape, energies);
    nb::object s = new_array(1, shape, slopes);
    calculators::eam_embedding(potential, c, species.data(), rho.data(), energies, slopes);
    return nb::make_tuple(e, s);
}

// On one thread, each pair once among the processes of MPI: the pair
// energies, forces and virials (None without virial) the pairs of the first
// centers atoms give every atom, from the slopes of every atom.
nb::tuple eam_forces_once(const calculators::EamPotential& potential, Species species,
                          Positions positions, Matrix matrix, Offsets offsets,
                          Neighbors neighbors, Shifts shifts, std::int64_t centers,
                          Values slopes, bool virial, bool heat,
                          bool energy) {
    check_input(potential.elements, species, positions, offsets, neighbors, shifts);
    const std::int64_t c = centres_of(centers, species);
    if (slopes.shape(0) != species.shape(0)) {
        throw std::invalid_argument("a slope for each atom");
    }
    const std::size_t n = species.shape(0);
    double *energies = nullptr, *forces, *virials = nullptr;
    const std::size_t shape1[1] = {n};
    const std::size_t shape2[2] = {n, 3};
    const std::size_t shape3[3] = {n, 3, 3};
    nb::object e = energy ? new_array(1, shape1, energies) : nb::none();
    nb::object f = new_array(2, shape2, forces);
    nb::object w = virial ? new_array(3, shape3, virials) : nb::none();
    if (energies != nullptr) std::fill(energies, energies + n, 0.0);
    std::fill(forces, forces + 3 * n, 0.0);
    if (virials != nullptr) {
        std::fill(virials, virials + 9 * n, 0.0);
    }
    {
        nb::gil_scoped_release release;
        calculators::eam_forces_once(potential, c, species.data(), positions.data(),
                                     matrix.data(), offsets.data(), neighbors.data(),
                                     shifts.data(), slopes.data(), energies, forces, virials,
                                     heat);
    }
    return nb::make_tuple(e, f, w);
}

// On one thread, each pair once among the processes of MPI: the energies (None
// without energy), forces and virials (None without virial) the pairs of the
// first centers atoms give every atom.
nb::tuple compute_pair_once(const calculators::PairPotential& potential, Species species,
                            Positions positions, Matrix matrix, Offsets offsets,
                            Neighbors neighbors, Shifts shifts, std::int64_t centers,
                            bool virial, bool energy) {
    check_input(potential.species, species, positions, offsets, neighbors, shifts);
    const std::int64_t c = centres_of(centers, species);
    const auto n = static_cast<std::int64_t>(species.shape(0));
    double *energies = nullptr, *forces, *virials = nullptr;
    const std::size_t shape1[1] = {static_cast<std::size_t>(n)};
    const std::size_t shape2[2] = {static_cast<std::size_t>(n), 3};
    const std::size_t shape3[3] = {static_cast<std::size_t>(n), 3, 3};
    nb::object e = energy ? new_array(1, shape1, energies) : nb::none();
    nb::object f = new_array(2, shape2, forces);
    nb::object w = virial ? new_array(3, shape3, virials) : nb::none();
    {
        nb::gil_scoped_release release;
        calculators::compute_pair_once(potential, n, c, species.data(), positions.data(),
                                       matrix.data(), offsets.data(), neighbors.data(),
                                       shifts.data(), energies, forces, virials);
    }
    return nb::make_tuple(e, f, w);
}

nb::tuple compute_pair(const calculators::PairPotential& potential, Species species,
                       Positions positions, Matrix matrix, Offsets offsets, Neighbors neighbors,
                       Shifts shifts, nb::handle progress, const CancelToken* cancel, bool virial,
                       bool once, bool energy) {
    check_input(potential.species, species, positions, offsets, neighbors, shifts);
    const auto n = static_cast<std::int64_t>(species.shape(0));
    double *energies = nullptr, *forces, *virials = nullptr;
    const std::size_t shape1[1] = {static_cast<std::size_t>(n)};
    const std::size_t shape2[2] = {static_cast<std::size_t>(n), 3};
    const std::size_t shape3[3] = {static_cast<std::size_t>(n), 3, 3};
    nb::object e = energy ? new_array(1, shape1, energies) : nb::none();
    nb::object f = new_array(2, shape2, forces);
    nb::object w = virial ? new_array(3, shape3, virials) : nb::none();
    run_released(
        [&](const Control& control) {
            calculators::compute_pair(potential, n, species.data(), positions.data(),
                                      matrix.data(), offsets.data(), neighbors.data(),
                                      shifts.data(), energies, forces, virials, control, once);
        },
        progress, cancel);
    return nb::make_tuple(e, f, w);
}

calculators::ScatteringPairs make_scattering_pairs(Positions positions, Species species, int types,
                                                   Matrix matrix, Flat origin, double cutoff,
                                                   int intervals) {
    if (origin.shape(0) != 3 || positions.shape(0) != species.shape(0)) {
        throw std::invalid_argument("inconsistent atoms of the scattering pairs");
    }
    const std::span<const double> places{positions.data(), positions.size()};
    const std::span<const std::int32_t> kinds{species.data(), species.size()};
    nb::gil_scoped_release release;
    return calculators::ScatteringPairs(places, kinds, types, matrix.data(), origin.data(), cutoff,
                                        intervals);
}

// The numbers of pairs by channel and knot, int64, and their unit.
nb::tuple scattering_histogram(const calculators::ScatteringPairs& pairs) {
    calculators::PairCounts result;
    {
        nb::gil_scoped_release release;
        result = pairs.histogram();
    }
    std::int64_t* out;
    const std::size_t shape[2] = {static_cast<std::size_t>(pairs.channels()),
                                  static_cast<std::size_t>(pairs.knots())};
    nb::object counts = new_array(2, shape, out);
    std::ranges::copy(result.counts, out);
    return nb::make_tuple(counts, result.unit);
}

nb::tuple scattering_forces(const calculators::ScatteringPairs& pairs, Table splines,
                            std::size_t atoms) {
    double *forces, *virial;
    const std::size_t shape[2] = {atoms, 3}, square[2] = {3, 3};
    nb::object f = new_array(2, shape, forces);
    nb::object w = new_array(2, square, virial);
    {
        nb::gil_scoped_release release;
        pairs.forces({splines.data(), splines.size()}, {forces, 3 * atoms},
                     std::span<double, 9>{virial, 9});
    }
    return nb::make_tuple(f, w);
}

nb::tuple fit_scattering(const calculators::ScatteringCurve& curve, Flat model) {
    const calculators::ScatteringFit fit =
        calculators::fit_scattering(curve, {model.data(), model.size()});
    return nb::make_tuple(fit.scale, fit.offset);
}

// The energy, its uniform part (ScatteringEnergy) and its derivatives by q.
nb::tuple scattering_energy(const std::vector<calculators::ScatteringCurve>& curves, Flat pairs,
                            double density, double each) {
    double* by_q;
    const std::size_t shape[1] = {pairs.size()};
    nb::object slopes = new_array(1, shape, by_q);
    const calculators::ScatteringEnergy found = calculators::scattering_energy(
        curves, {pairs.data(), pairs.size()}, density, each, {by_q, pairs.size()});
    return nb::make_tuple(found.energy, found.uniform, slopes);
}

nb::object scattering_pair_weights(Table elements, Offsets numbers) {
    const std::size_t count = numbers.size();
    if (elements.shape(1) != count) throw std::invalid_argument("a number for each element");
    double* out;
    const std::size_t shape[2] = {elements.shape(0), count * (count + 1) / 2};
    nb::object result = new_array(2, shape, out);
    calculators::scattering_pair_weights({elements.data(), elements.size()},
                                         {numbers.data(), count}, {out, shape[0] * shape[1]});
    return result;
}

nb::object project(Table kernel, Table weights, Table values) {
    double* out;
    const std::size_t shape[1] = {kernel.shape(0)};
    nb::object result = new_array(1, shape, out);
    nb::gil_scoped_release release;
    calculators::project({kernel.data(), kernel.size()}, {weights.data(), weights.size()},
                         {values.data(), values.size()}, static_cast<std::int64_t>(shape[0]),
                         static_cast<std::int64_t>(kernel.shape(1)),
                         static_cast<std::int64_t>(weights.shape(1)), {out, shape[0]});
    return result;
}

nb::object project_back(Table kernel, Table weights, Flat row) {
    double* out;
    const std::size_t shape[2] = {weights.shape(1), kernel.shape(1)};
    nb::object result = new_array(2, shape, out);
    nb::gil_scoped_release release;
    calculators::project_back({kernel.data(), kernel.size()}, {weights.data(), weights.size()},
                              {row.data(), row.size()}, static_cast<std::int64_t>(kernel.shape(0)),
                              static_cast<std::int64_t>(shape[1]),
                              static_cast<std::int64_t>(shape[0]), {out, shape[0] * shape[1]});
    return result;
}

using References = nb::ndarray<const std::int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// damping: "bj" or "zero"; the tables of each species as make_d3_potential
// takes them, reference_cn (species, 7), vdw (species, species).
calculators::D3Potential make_d3(const std::string& damping, References references,
                                 Flat reference_cn, Flat rcov, Flat r4r2, Flat vdw, Flat c6,
                                 double s6, double s8, double s9, double a1, double a2,
                                 double rs6, double rs8, double alpha, double hartree,
                                 double cutoff, double cn_cutoff, double three_body_cutoff) {
    calculators::D3Damping kind;
    if (damping == "bj") {
        kind = calculators::D3Damping::Rational;
    } else if (damping == "zero") {
        kind = calculators::D3Damping::Zero;
    } else {
        throw std::invalid_argument("unknown D3 damping");
    }
    const std::size_t t = references.shape(0);
    if (t == 0 || reference_cn.shape(0) != t * calculators::kD3References ||
        rcov.shape(0) != t || r4r2.shape(0) != t || vdw.shape(0) != t * t) {
        throw std::invalid_argument("inconsistent D3 tables");
    }
    return calculators::make_d3_potential(
        kind, static_cast<int>(t), references.data(), reference_cn.data(), rcov.data(),
        r4r2.data(), vdw.data(), c6.data(), static_cast<std::int64_t>(c6.shape(0)), s6, s8, s9,
        a1, a2, rs6, rs8, alpha, hartree, cutoff, cn_cutoff, three_body_cutoff);
}

nb::tuple compute_d3(const calculators::D3Potential& potential, Species species,
                     Positions positions, Matrix matrix, Offsets offsets, Neighbors neighbors,
                     Shifts shifts, nb::handle progress, const CancelToken* cancel, bool virial) {
    check_input(potential.species, species, positions, offsets, neighbors, shifts);
    const auto n = static_cast<std::int64_t>(species.shape(0));
    double *energies, *forces, *virials = nullptr;
    const std::size_t shape1[1] = {static_cast<std::size_t>(n)};
    const std::size_t shape2[2] = {static_cast<std::size_t>(n), 3};
    const std::size_t shape3[3] = {static_cast<std::size_t>(n), 3, 3};
    nb::object e = new_array(1, shape1, energies);
    nb::object f = new_array(2, shape2, forces);
    nb::object w = virial ? new_array(3, shape3, virials) : nb::none();
    run_released(
        [&](const Control& control) {
            calculators::compute_d3(potential, n, species.data(), positions.data(),
                                    matrix.data(), offsets.data(), neighbors.data(),
                                    shifts.data(), energies, forces, virials, control);
        },
        progress, cancel);
    return nb::make_tuple(e, f, w);
}

// rows: elements^3 rows of 14 numbers, see TersoffPotential::parameters
calculators::TersoffPotential make_tersoff(int elements, Flat rows) {
    const auto count = static_cast<std::size_t>(elements) * static_cast<std::size_t>(elements) *
                       static_cast<std::size_t>(elements);
    if (elements < 1 || rows.shape(0) != 14 * count) {
        throw std::invalid_argument("a Tersoff potential needs 14 numbers for each triplet");
    }
    return calculators::make_tersoff(elements, rows.data());
}

nb::tuple compute_tersoff(const calculators::TersoffPotential& potential, Species species,
                          Positions positions, Matrix matrix, Offsets offsets,
                          Neighbors neighbors, Shifts shifts, nb::handle progress,
                          const CancelToken* cancel, bool heat, std::int64_t centers,
                          const std::optional<Reverse>& reverse) {
    check_input(potential.elements, species, positions, offsets, neighbors, shifts);
    const auto n = static_cast<std::int64_t>(species.shape(0));
    const std::int64_t c = centers < 0 ? n : centres_of(centers, species);
    double *energies, *forces, *virials;
    const std::size_t shape1[1] = {static_cast<std::size_t>(n)};
    const std::size_t shape2[2] = {static_cast<std::size_t>(n), 3};
    const std::size_t shape3[3] = {static_cast<std::size_t>(n), 3, 3};
    nb::object e = new_array(1, shape1, energies);
    nb::object f = new_array(2, shape2, forces);
    nb::object w = new_array(3, shape3, virials);
    const std::int64_t* given = reverse_of(reverse, neighbors);
    run_released(
        [&](const Control& control) {
            calculators::compute_tersoff(potential, n, species.data(), positions.data(),
                                         matrix.data(), offsets.data(), neighbors.data(),
                                         shifts.data(), energies, forces, virials, control,
                                         heat, c, given);
        },
        progress, cancel);
    return nb::make_tuple(e, f, w);
}

// rows: elements^3 rows of 11 numbers, see StillingerWeberPotential::parameters
// On one thread, each term once among the processes of MPI: the energies,
// forces and virials (None without virial) the terms of the first centers
// atoms give every atom, the two-body terms of the pairs of once_*, the
// others over the full list. kernel: compute_stillinger_weber_once or
// compute_tersoff_once.
template <class Potential, class Kernel>
nb::tuple three_body_once(const Potential& potential, Kernel kernel, Species species,
                          Positions positions, Matrix matrix, Offsets offsets,
                          Neighbors neighbors, Shifts shifts, Offsets once_offsets,
                          Neighbors once_neighbors, Shifts once_shifts, std::int64_t centers,
                          bool virial) {
    check_input(potential.elements, species, positions, offsets, neighbors, shifts);
    check_input(potential.elements, species, positions, once_offsets, once_neighbors,
                once_shifts);
    const std::int64_t c = centres_of(centers, species);
    const auto n = static_cast<std::int64_t>(species.shape(0));
    double *energies, *forces, *virials = nullptr;
    const std::size_t shape1[1] = {static_cast<std::size_t>(n)};
    const std::size_t shape2[2] = {static_cast<std::size_t>(n), 3};
    const std::size_t shape3[3] = {static_cast<std::size_t>(n), 3, 3};
    nb::object e = new_array(1, shape1, energies);
    nb::object f = new_array(2, shape2, forces);
    nb::object w = virial ? new_array(3, shape3, virials) : nb::none();
    {
        nb::gil_scoped_release release;
        kernel(potential, n, species.data(), positions.data(), matrix.data(), offsets.data(),
               neighbors.data(), shifts.data(), once_offsets.data(), once_neighbors.data(),
               once_shifts.data(), c, energies, forces, virials);
    }
    return nb::make_tuple(e, f, w);
}

calculators::StillingerWeberPotential make_stillinger_weber(int elements, Flat rows) {
    const auto count = static_cast<std::size_t>(elements) * static_cast<std::size_t>(elements) *
                       static_cast<std::size_t>(elements);
    if (elements < 1 || rows.shape(0) != 11 * count) {
        throw std::invalid_argument("a Stillinger-Weber potential needs 11 numbers for each triplet");
    }
    return calculators::make_stillinger_weber(elements, rows.data());
}

nb::tuple compute_stillinger_weber(const calculators::StillingerWeberPotential& potential,
                                   Species species, Positions positions, Matrix matrix,
                                   Offsets offsets, Neighbors neighbors, Shifts shifts,
                                   nb::handle progress, const CancelToken* cancel, bool heat,
                                   std::int64_t centers,
                                   const std::optional<Reverse>& reverse) {
    check_input(potential.elements, species, positions, offsets, neighbors, shifts);
    const auto n = static_cast<std::int64_t>(species.shape(0));
    const std::int64_t c = centers < 0 ? n : centres_of(centers, species);
    double *energies, *forces, *virials;
    const std::size_t shape1[1] = {static_cast<std::size_t>(n)};
    const std::size_t shape2[2] = {static_cast<std::size_t>(n), 3};
    const std::size_t shape3[3] = {static_cast<std::size_t>(n), 3, 3};
    nb::object e = new_array(1, shape1, energies);
    nb::object f = new_array(2, shape2, forces);
    nb::object w = new_array(3, shape3, virials);
    const std::int64_t* given = reverse_of(reverse, neighbors);
    run_released(
        [&](const Control& control) {
            calculators::compute_stillinger_weber(potential, n, species.data(), positions.data(),
                                                  matrix.data(), offsets.data(), neighbors.data(),
                                                  shifts.data(), energies, forces, virials,
                                                  control, heat, c, given);
        },
        progress, cancel);
    return nb::make_tuple(e, f, w);
}

// embedding: (elements, nrho); density: (elements, nr); pair, dipole and
// quadrupole: (elements * (elements + 1) / 2, nr), the lower triangle by rows
calculators::AdpPotential make_adp(Table embedding, Table density, Table pair, Table dipole,
                                   Table quadrupole, double drho, double dr, double cutoff) {
    const auto elements = static_cast<int>(embedding.shape(0));
    const auto pairs = static_cast<std::size_t>(elements * (elements + 1) / 2);
    if (density.shape(0) != static_cast<std::size_t>(elements) || pair.shape(0) != pairs ||
        dipole.shape(0) != pairs || quadrupole.shape(0) != pairs ||
        pair.shape(1) != density.shape(1) || dipole.shape(1) != density.shape(1) ||
        quadrupole.shape(1) != density.shape(1)) {
        throw std::invalid_argument("inconsistent ADP tables");
    }
    return calculators::make_adp_potential(
        embedding.data(), elements, static_cast<int>(embedding.shape(1)), density.data(),
        pair.data(), dipole.data(), quadrupole.data(), static_cast<int>(density.shape(1)), drho,
        dr, cutoff);
}

// The first pass of ADP for the first centers atoms: their energies and
// states (centers, 10): F'(rho), the dipole and the quadrupole.
nb::tuple adp_densities(const calculators::AdpPotential& potential, Species species,
                        Positions positions, Matrix matrix, Offsets offsets, Neighbors neighbors,
                        Shifts shifts, std::int64_t centers) {
    check_input(potential.elements, species, positions, offsets, neighbors, shifts);
    const std::int64_t c = centres_of(centers, species);
    double *energies, *state;
    const std::size_t shape1[1] = {static_cast<std::size_t>(c)};
    const std::size_t shape2[2] = {static_cast<std::size_t>(c), calculators::kState};
    nb::object e = new_array(1, shape1, energies);
    nb::object s = new_array(2, shape2, state);
    run_released(
        [&](const Control& control) {
            calculators::adp_densities(potential, c, species.data(), positions.data(),
                                       matrix.data(), offsets.data(), neighbors.data(),
                                       shifts.data(), energies, state, control);
        },
        nb::none(), nullptr);
    return nb::make_tuple(e, s);
}

using States = nb::ndarray<const double, nb::shape<-1, calculators::kState>, nb::c_contig,
                           nb::device::cpu>;

// The second: given the states of every atom, the energies of the centres
// (theirs given, the pair energies added), their forces and, with virial,
// their virials (None without).
nb::tuple adp_forces(const calculators::AdpPotential& potential, Species species,
                     Positions positions, Matrix matrix, Offsets offsets, Neighbors neighbors,
                     Shifts shifts, States state, Values given, bool virial) {
    check_input(potential.elements, species, positions, offsets, neighbors, shifts);
    const std::int64_t c = centres_of(static_cast<std::int64_t>(given.shape(0)), species);
    if (state.shape(0) != species.shape(0)) {
        throw std::invalid_argument("a state for each atom");
    }
    double *energies, *forces, *virials = nullptr;
    const std::size_t shape1[1] = {static_cast<std::size_t>(c)};
    const std::size_t shape2[2] = {static_cast<std::size_t>(c), 3};
    const std::size_t shape3[3] = {static_cast<std::size_t>(c), 3, 3};
    nb::object e = new_array(1, shape1, energies);
    nb::object f = new_array(2, shape2, forces);
    nb::object w = virial ? new_array(3, shape3, virials) : nb::none();
    std::copy(given.data(), given.data() + c, energies);
    run_released(
        [&](const Control& control) {
            calculators::adp_forces(potential, c, species.data(), positions.data(),
                                    matrix.data(), offsets.data(), neighbors.data(),
                                    shifts.data(), state.data(), energies, forces, virials,
                                    control);
        },
        nb::none(), nullptr);
    return nb::make_tuple(e, f, w);
}

// On one thread, each pair once among the processes of MPI: the sums
// (n, 10) the pairs of the first centers atoms give every atom, its density,
// dipole and quadrupole.
nb::object adp_densities_once(const calculators::AdpPotential& potential, Species species,
                              Positions positions, Matrix matrix, Offsets offsets,
                              Neighbors neighbors, Shifts shifts, std::int64_t centers) {
    check_input(potential.elements, species, positions, offsets, neighbors, shifts);
    const std::int64_t c = centres_of(centers, species);
    double* sums;
    const std::size_t shape[2] = {species.shape(0), calculators::kState};
    nb::object out = new_array(2, shape, sums);
    std::fill(sums, sums + calculators::kState * species.shape(0), 0.0);
    {
        nb::gil_scoped_release release;
        calculators::adp_densities_once(potential, c, species.data(), positions.data(),
                                        matrix.data(), offsets.data(), neighbors.data(),
                                        shifts.data(), sums);
    }
    return out;
}

// The energies and states (c, 10) of the first atoms, one for each row of
// whole sums.
nb::tuple adp_embedding(const calculators::AdpPotential& potential, Species species,
                        States sums) {
    const auto c = static_cast<std::int64_t>(sums.shape(0));
    if (c > static_cast<std::int64_t>(species.shape(0))) {
        throw std::invalid_argument("more sums than atoms");
    }
    for (std::int64_t i = 0; i < c; ++i) {
        if (species.data()[i] < 0 || species.data()[i] >= potential.elements) {
            throw std::invalid_argument("a species index is outside the potential");
        }
    }
    double *energies, *state;
    const std::size_t shape1[1] = {static_cast<std::size_t>(c)};
    const std::size_t shape2[2] = {static_cast<std::size_t>(c), calculators::kState};
    nb::object e = new_array(1, shape1, energies);
    nb::object s = new_array(2, shape2, state);
    calculators::adp_embedding(potential, c, species.data(), sums.data(), energies, state);
    return nb::make_tuple(e, s);
}

// On one thread, each pair once among the processes of MPI: the pair
// energies, forces and virials (None without virial) the pairs of the first
// centers atoms give every atom, from the states of every atom.
nb::tuple adp_forces_once(const calculators::AdpPotential& potential, Species species,
                          Positions positions, Matrix matrix, Offsets offsets,
                          Neighbors neighbors, Shifts shifts, std::int64_t centers,
                          States state, bool virial) {
    check_input(potential.elements, species, positions, offsets, neighbors, shifts);
    const std::int64_t c = centres_of(centers, species);
    if (state.shape(0) != species.shape(0)) {
        throw std::invalid_argument("a state for each atom");
    }
    const std::size_t n = species.shape(0);
    double *energies, *forces, *virials = nullptr;
    const std::size_t shape1[1] = {n};
    const std::size_t shape2[2] = {n, 3};
    const std::size_t shape3[3] = {n, 3, 3};
    nb::object e = new_array(1, shape1, energies);
    nb::object f = new_array(2, shape2, forces);
    nb::object w = virial ? new_array(3, shape3, virials) : nb::none();
    std::fill(energies, energies + n, 0.0);
    std::fill(forces, forces + 3 * n, 0.0);
    if (virials != nullptr) {
        std::fill(virials, virials + 9 * n, 0.0);
    }
    {
        nb::gil_scoped_release release;
        calculators::adp_forces_once(potential, c, species.data(), positions.data(),
                                     matrix.data(), offsets.data(), neighbors.data(),
                                     shifts.data(), state.data(), energies, forces, virials);
    }
    return nb::make_tuple(e, f, w);
}

nb::tuple compute_adp(const calculators::AdpPotential& potential, Species species,
                      Positions positions, Matrix matrix, Offsets offsets, Neighbors neighbors,
                      Shifts shifts, nb::handle progress, const CancelToken* cancel, bool virial) {
    check_input(potential.elements, species, positions, offsets, neighbors, shifts);
    const auto n = static_cast<std::int64_t>(species.shape(0));
    double *energies, *forces, *virials = nullptr;
    const std::size_t shape1[1] = {static_cast<std::size_t>(n)};
    const std::size_t shape2[2] = {static_cast<std::size_t>(n), 3};
    const std::size_t shape3[3] = {static_cast<std::size_t>(n), 3, 3};
    nb::object e = new_array(1, shape1, energies);
    nb::object f = new_array(2, shape2, forces);
    nb::object w = virial ? new_array(3, shape3, virials) : nb::none();
    run_released(
        [&](const Control& control) {
            calculators::compute_adp(potential, n, species.data(), positions.data(),
                                     matrix.data(), offsets.data(), neighbors.data(),
                                     shifts.data(), energies, forces, virials, control);
        },
        progress, cancel);
    return nb::make_tuple(e, f, w);
}

using Array = nb::ndarray<const double, nb::c_contig, nb::device::cpu>;

// element: (17, elements), see MeamPotential::Row; ebound: (elements,
// elements); cmin, cmax: (elements, elements, elements); tables: (pairs, 7,
// nr); options: ialloy, mixture_ref_t, emb_lin_neg, bkgd_dyn; numbers: rc,
// delr, gsmooth_factor, dr, cutoff
calculators::MeamPotential make_meam(Table element, Table ebound, Array cmin, Array cmax,
                                     Array tables, const std::vector<int>& options,
                                     const std::vector<double>& numbers) {
    const auto e = static_cast<std::size_t>(element.shape(1));
    if (element.shape(0) != 17 || ebound.shape(0) != e || ebound.shape(1) != e ||
        cmin.ndim() != 3 || cmax.ndim() != 3 || cmin.size() != e * e * e ||
        cmax.size() != e * e * e || tables.ndim() != 3 ||
        tables.shape(0) != e * (e + 1) / 2 || tables.shape(1) != 7 || tables.shape(2) < 3 ||
        options.size() != 4 || numbers.size() != 5) {
        throw std::invalid_argument("inconsistent MEAM tables");
    }
    return calculators::make_meam_potential(static_cast<int>(e), element.data(), ebound.data(),
                                            cmin.data(), cmax.data(), tables.data(),
                                            static_cast<int>(tables.shape(2)), options.data(),
                                            numbers.data());
}

// The energies, forces and virials (None without virial) the energies of the
// first centers atoms, or of all, give every atom; with once, on one thread,
// put straight on the atoms.
nb::tuple compute_meam(const calculators::MeamPotential& potential, Species species,
                       Positions positions, Matrix matrix, Offsets offsets, Neighbors neighbors,
                       Shifts shifts, nb::handle progress, const CancelToken* cancel,
                       const std::optional<Reverse>& reverse, std::int64_t centers, bool virial,
                       bool once) {
    check_input(potential.elements, species, positions, offsets, neighbors, shifts);
    const auto n = static_cast<std::int64_t>(species.shape(0));
    const std::int64_t c = centers < 0 ? n : centres_of(centers, species);
    double *energies, *forces, *virials = nullptr;
    const std::size_t shape1[1] = {static_cast<std::size_t>(n)};
    const std::size_t shape2[2] = {static_cast<std::size_t>(n), 3};
    const std::size_t shape3[3] = {static_cast<std::size_t>(n), 3, 3};
    nb::object e = new_array(1, shape1, energies);
    nb::object f = new_array(2, shape2, forces);
    nb::object w = virial ? new_array(3, shape3, virials) : nb::none();
    if (once) {
        {
            nb::gil_scoped_release release;
            calculators::compute_meam_once(potential, n, species.data(), positions.data(),
                                           matrix.data(), offsets.data(), neighbors.data(),
                                           shifts.data(), c, energies, forces, virials);
        }
        return nb::make_tuple(e, f, w);
    }
    const std::int64_t* given = reverse_of(reverse, neighbors);
    run_released(
        [&](const Control& control) {
            calculators::compute_meam(potential, n, species.data(), positions.data(),
                                      matrix.data(), offsets.data(), neighbors.data(),
                                      shifts.data(), energies, forces, virials, control, given,
                                      c);
        },
        progress, cancel);
    return nb::make_tuple(e, f, w);
}

std::vector<double> copy(Flat values) {
    return {values.data(), values.data() + values.shape(0)};
}

// sizes: types, n_radial, n_angular, k_radial, k_angular, l_max, four_body,
// five_body, neurons; the arrays flattened in the layout of NepModel.
calculators::NepModel make_nep(const std::vector<int>& sizes, Flat rc_radial, Flat rc_angular,
                               Flat w0, Flat b0, Flat w1, double b1, Flat c_radial,
                               Flat c_angular, Flat q_scaler, Flat zbl) {
    if (sizes.size() != 9) {
        throw std::invalid_argument("make_nep needs 9 sizes");
    }
    calculators::NepModel model;
    model.types = sizes[0];
    model.n_radial = sizes[1];
    model.n_angular = sizes[2];
    model.k_radial = sizes[3];
    model.k_angular = sizes[4];
    model.l_max = sizes[5];
    model.four_body = sizes[6] != 0;
    model.five_body = sizes[7] != 0;
    model.neurons = sizes[8];
    model.rc_radial = copy(rc_radial);
    model.rc_angular = copy(rc_angular);
    model.w0 = copy(w0);
    model.b0 = copy(b0);
    model.w1 = copy(w1);
    model.b1 = b1;
    model.c_radial = copy(c_radial);
    model.c_angular = copy(c_angular);
    model.q_scaler = copy(q_scaler);
    model.zbl = copy(zbl);
    model.prepare();
    return model;
}

void check_nep_input(const calculators::NepModel& model, Species species, Positions positions,
                     Offsets offsets, Neighbors neighbors, Shifts shifts) {
    check_input(model.types, species, positions, offsets, neighbors, shifts);
}

nb::tuple compute_nep(const calculators::NepModel& model, Species species, Positions positions,
                      Matrix matrix, Offsets offsets, Neighbors neighbors, Shifts shifts,
                      nb::handle progress, const CancelToken* cancel, std::int64_t centers,
                      const std::optional<Reverse>& reverse) {
    check_nep_input(model, species, positions, offsets, neighbors, shifts);
    const auto n = static_cast<std::int64_t>(species.shape(0));
    const std::int64_t c = centers < 0 ? n : centres_of(centers, species);
    double *energies, *forces, *virials;
    const std::size_t shape1[1] = {static_cast<std::size_t>(n)};
    const std::size_t shape2[2] = {static_cast<std::size_t>(n), 3};
    const std::size_t shape3[3] = {static_cast<std::size_t>(n), 3, 3};
    nb::object e = new_array(1, shape1, energies);
    nb::object f = new_array(2, shape2, forces);
    nb::object w = new_array(3, shape3, virials);
    const std::int64_t* given = reverse_of(reverse, neighbors);
    run_released(
        [&](const Control& control) {
            calculators::compute_nep(model, n, species.data(), positions.data(), matrix.data(),
                                     offsets.data(), neighbors.data(), shifts.data(), energies,
                                     forces, virials, nullptr, control, c, given);
        },
        progress, cancel);
    return nb::make_tuple(e, f, w);
}

// The descriptors alone, without the network and the forces.
nb::object nep_descriptors(const calculators::NepModel& model, Species species,
                           Positions positions, Matrix matrix, Offsets offsets,
                           Neighbors neighbors, Shifts shifts, nb::handle progress,
                           const CancelToken* cancel) {
    check_nep_input(model, species, positions, offsets, neighbors, shifts);
    const auto n = static_cast<std::int64_t>(species.shape(0));
    double* q;
    const std::size_t shape[2] = {static_cast<std::size_t>(n), static_cast<std::size_t>(model.dim)};
    nb::object d = new_array(2, shape, q);
    run_released(
        [&](const Control& control) {
            calculators::compute_nep(model, n, species.data(), positions.data(), matrix.data(),
                                     offsets.data(), neighbors.data(), shifts.data(), nullptr,
                                     nullptr, nullptr, q, control);
        },
        progress, cancel);
    return d;
}

// Many frames, each as compute_nep finds it alone: with forces, the energies
// (n), forces (n x 3) and the virial of each frame (frames x 3 x 3); without,
// the mean descriptors of each frame (frames x dim).
nb::object nep_frames(const calculators::NepModel& model, Species species, frames::Starts starts,
                      frames::Positions positions, frames::Matrices matrices, frames::Origins origins,
                      frames::Flags pbc, double cutoff, bool forces, nb::handle progress,
                      const CancelToken* cancel) {
    const neighbor::Frames all = frames::of(starts, positions, matrices, origins, pbc);
    const auto n = static_cast<std::int64_t>(positions.shape(0));
    if (static_cast<std::int64_t>(species.shape(0)) != n) {
        throw std::invalid_argument("species must have one value per atom");
    }
    for (std::int64_t i = 0; i < n; ++i) {
        if (species.data()[i] < 0 || species.data()[i] >= model.types) {
            throw std::invalid_argument("a species index is outside the potential");
        }
    }
    const auto atoms = static_cast<std::size_t>(n), count = static_cast<std::size_t>(all.count);
    if (forces) {
        double *e, *f, *w;
        const std::size_t shape1[1] = {atoms}, shape2[2] = {atoms, 3}, shape3[3] = {count, 3, 3};
        nb::object energies = new_array(1, shape1, e);
        nb::object force = new_array(2, shape2, f);
        nb::object virials = new_array(3, shape3, w);
        run_released(
            [&](const Control& control) {
                calculators::compute_nep_frames(model, all, species.data(), cutoff, e, f, w, nullptr, control);
            },
            progress, cancel);
        return nb::make_tuple(energies, force, virials);
    }
    double* q;
    const std::size_t shape[2] = {count, static_cast<std::size_t>(model.dim)};
    nb::object descriptors = new_array(2, shape, q);
    run_released(
        [&](const Control& control) {
            calculators::compute_nep_frames(model, all, species.data(), cutoff, nullptr, nullptr, nullptr, q,
                                            control);
        },
        progress, cancel);
    return descriptors;
}

// The magnetic moments of n atoms, or null.
const double* moments_of(const std::optional<Positions>& moments, std::int64_t n) {
    if (!moments) {
        return nullptr;
    }
    if (static_cast<std::int64_t>(moments->shape(0)) != n) {
        throw InvalidInput("the magnetic moments must have one row per atom");
    }
    return moments->data();
}

// Energies (n), forces (n x 3) and, with virial, the virials of the atoms
// (n x 3 x 3, else None); with moments, also minus the derivative of the energy
// by them (n x 3). With centers, the first centers atoms alone have energies.
// Without atomic, the sum (3 x 3) of the virials of the first owned atoms, or of
// all, in their place: what each has then only adds up, and stays here.
nb::tuple compute_mirap(const calculators::MirapModel& model, Species species,
                        Positions positions, Matrix matrix, Offsets offsets, Neighbors neighbors,
                        Shifts shifts, bool virial, nb::handle progress, const CancelToken* cancel,
                        const std::optional<Reverse>& reverse,
                        const std::optional<Positions>& moments,
                        const std::optional<std::int64_t>& centers, bool atomic,
                        const std::optional<std::int64_t>& owned) {
    check_input(model.types, species, positions, offsets, neighbors, shifts);
    const auto n = static_cast<std::int64_t>(species.shape(0));
    const std::int64_t centres = centers ? centres_of(*centers, species) : n;
    const double* magnetic = moments_of(moments, n);
    double *energies, *forces, *virials = nullptr, *fields = nullptr;
    const std::size_t shape1[1] = {static_cast<std::size_t>(n)};
    const std::size_t shape2[2] = {static_cast<std::size_t>(n), 3};
    const std::size_t shape3[3] = {static_cast<std::size_t>(n), 3, 3};
    nb::object e = new_array(1, shape1, energies);
    nb::object f = new_array(2, shape2, forces);
    const std::int64_t summed = owned ? centres_of(*owned, species) : n;
    const std::size_t square[2] = {3, 3};
    double* total = nullptr;
    std::vector<double> shares;
    nb::object w = nb::none();
    if (virial && atomic) {
        w = new_array(3, shape3, virials);
    } else if (virial) {
        w = new_array(2, square, total);
        shares.resize(9 * static_cast<std::size_t>(n));
        virials = shares.data();
    }
    nb::object b = moments ? new_array(2, shape2, fields) : nb::none();
    const std::int64_t* given = reverse_of(reverse, neighbors);
    run_released(
        [&](const Control& control) {
            calculators::compute_mirap(model, n, species.data(), positions.data(), matrix.data(),
                                       offsets.data(), neighbors.data(), shifts.data(), energies,
                                       forces, virials, control, given, magnetic, fields,
                                       centres, atomic);
        },
        progress, cancel);
    if (total != nullptr) {
        std::fill(total, total + 9, 0.0);
        for (std::size_t k = 0; k < 9 * static_cast<std::size_t>(summed); ++k) {
            total[k % 9] += shares[k];
        }
    }
    return moments ? nb::make_tuple(e, f, w, b) : nb::make_tuple(e, f, w);
}

nb::object mirap_descriptors(const calculators::MirapModel& model, Species species,
                             Positions positions, Matrix matrix, Offsets offsets,
                             Neighbors neighbors, Shifts shifts, nb::handle progress,
                             const CancelToken* cancel, const std::optional<Positions>& moments) {
    check_input(model.types, species, positions, offsets, neighbors, shifts);
    const auto n = static_cast<std::int64_t>(species.shape(0));
    const double* magnetic = moments_of(moments, n);
    double* q;
    const std::size_t shape[2] = {static_cast<std::size_t>(n),
                                  static_cast<std::size_t>(model.net_inputs)};
    nb::object d = new_array(2, shape, q);
    run_released(
        [&](const Control& control) {
            calculators::mirap_descriptors(model, n, species.data(), positions.data(),
                                           matrix.data(), offsets.data(), neighbors.data(),
                                           shifts.data(), q, control, magnetic);
        },
        progress, cancel);
    return d;
}

}  // namespace

void bind_calculators(nb::module_& m) {
    nb::class_<calculators::MirapModel>(m, "MirapModel")
        .def_ro("types", &calculators::MirapModel::types)
        .def_ro("names", &calculators::MirapModel::names)
        .def_ro("experts", &calculators::MirapModel::experts)
        .def_prop_ro("messages",
                     [](const calculators::MirapModel& model) {
                         return static_cast<int>(model.messages.size() +
                                                 model.equivariant.layers.size());
                     })
        .def_prop_ro("message_cutoffs",
                     [](const calculators::MirapModel& model) {
                         std::vector<double> cutoffs;
                         for (const calculators::MirapMessage& message : model.messages) {
                             cutoffs.push_back(message.cutoff);
                         }
                         cutoffs.insert(cutoffs.end(), model.equivariant.layers.size(),
                                        model.equivariant.cutoff);
                         return cutoffs;
                     })
        .def_prop_ro("equivariant",
                     [](const calculators::MirapModel& model) {
                         return model.equivariant.channels > 0;
                     })
        .def_prop_ro("magnetic",
                     [](const calculators::MirapModel& model) { return model.spin.features > 0; })
        .def_prop_ro("spin_range",
                     [](const calculators::MirapModel& model) { return model.spin.range; })
        .def_prop_ro("cutoff", &calculators::MirapModel::cutoff);
    m.def("read_mirap", &calculators::read_mirap, nb::arg("path"));
    m.def("select_mirap_types", &calculators::select_mirap_types, nb::arg("model"),
          nb::arg("keep"));
    m.def("merge_mirap_experts", &calculators::merge_mirap_experts, nb::arg("model"),
          nb::arg("amount"));
    m.def("mirap_descriptors", &mirap_descriptors, nb::arg("model"), nb::arg("species"),
          nb::arg("positions"), nb::arg("matrix"), nb::arg("offsets"), nb::arg("neighbors"),
          nb::arg("shifts"), nb::arg("progress") = nb::none(),
          nb::arg("cancel").none() = nullptr, nb::arg("moments") = nb::none());
    m.def("compute_mirap", &compute_mirap, nb::arg("model"), nb::arg("species"),
          nb::arg("positions"), nb::arg("matrix"), nb::arg("offsets"), nb::arg("neighbors"),
          nb::arg("shifts"), nb::arg("virial") = true, nb::arg("progress") = nb::none(),
          nb::arg("cancel").none() = nullptr, nb::arg("reverse") = nb::none(),
          nb::arg("moments") = nb::none(), nb::arg("centers") = nb::none(),
          nb::arg("atomic") = true, nb::arg("owned") = nb::none());
    nb::class_<calculators::MeamPotential>(m, "MeamPotential")
        .def_ro("elements", &calculators::MeamPotential::elements)
        .def_ro("cutoff", &calculators::MeamPotential::cutoff);
    m.def("make_meam", &make_meam, nb::arg("element"), nb::arg("ebound"), nb::arg("cmin"),
          nb::arg("cmax"), nb::arg("tables"), nb::arg("options"), nb::arg("numbers"));
    m.def("compute_meam", &compute_meam, nb::arg("potential"), nb::arg("species"),
          nb::arg("positions"), nb::arg("matrix"), nb::arg("offsets"), nb::arg("neighbors"),
          nb::arg("shifts"), nb::arg("progress") = nb::none(),
          nb::arg("cancel").none() = nullptr, nb::arg("reverse") = nb::none(),
          nb::arg("centers") = -1, nb::arg("virial") = true, nb::arg("once") = false);
    nb::class_<calculators::AdpPotential>(m, "AdpPotential")
        .def_ro("elements", &calculators::AdpPotential::elements)
        .def_ro("cutoff", &calculators::AdpPotential::cutoff);
    m.def("make_adp", &make_adp, nb::arg("embedding"), nb::arg("density"), nb::arg("pair"),
          nb::arg("dipole"), nb::arg("quadrupole"), nb::arg("drho"), nb::arg("dr"),
          nb::arg("cutoff"));
    m.def("compute_adp", &compute_adp, nb::arg("potential"), nb::arg("species"),
          nb::arg("positions"), nb::arg("matrix"), nb::arg("offsets"), nb::arg("neighbors"),
          nb::arg("shifts"), nb::arg("progress") = nb::none(),
          nb::arg("cancel").none() = nullptr,
          nb::arg("virial") = true);
    m.def("adp_densities_once", &adp_densities_once, nb::arg("potential"),
          nb::arg("species"), nb::arg("positions"), nb::arg("matrix"), nb::arg("offsets"),
          nb::arg("neighbors"), nb::arg("shifts"), nb::arg("centers"));
    m.def("adp_embedding", &adp_embedding, nb::arg("potential"), nb::arg("species"),
          nb::arg("sums"));
    m.def("adp_forces_once", &adp_forces_once, nb::arg("potential"), nb::arg("species"),
          nb::arg("positions"), nb::arg("matrix"), nb::arg("offsets"), nb::arg("neighbors"),
          nb::arg("shifts"), nb::arg("centers"), nb::arg("state"), nb::arg("virial"));
    m.def("adp_densities", &adp_densities, nb::arg("potential"), nb::arg("species"),
          nb::arg("positions"), nb::arg("matrix"), nb::arg("offsets"), nb::arg("neighbors"),
          nb::arg("shifts"), nb::arg("centers"));
    m.def("adp_forces", &adp_forces, nb::arg("potential"), nb::arg("species"),
          nb::arg("positions"), nb::arg("matrix"), nb::arg("offsets"), nb::arg("neighbors"),
          nb::arg("shifts"), nb::arg("state"), nb::arg("given"), nb::arg("virial"));
    nb::class_<calculators::StillingerWeberPotential>(m, "StillingerWeberPotential")
        .def_ro("elements", &calculators::StillingerWeberPotential::elements)
        .def_ro("cutoff", &calculators::StillingerWeberPotential::cutoff);
    m.def("make_stillinger_weber", &make_stillinger_weber, nb::arg("elements"), nb::arg("rows"));
    m.def("compute_stillinger_weber", &compute_stillinger_weber, nb::arg("potential"),
          nb::arg("species"), nb::arg("positions"), nb::arg("matrix"), nb::arg("offsets"),
          nb::arg("neighbors"), nb::arg("shifts"), nb::arg("progress") = nb::none(),
          nb::arg("cancel").none() = nullptr, nb::arg("heat") = false,
          nb::arg("centers") = -1,
          nb::arg("reverse") = nb::none());
    nb::class_<calculators::TersoffPotential>(m, "TersoffPotential")
        .def_ro("elements", &calculators::TersoffPotential::elements)
        .def_ro("cutoff", &calculators::TersoffPotential::cutoff);
    m.def("make_tersoff", &make_tersoff, nb::arg("elements"), nb::arg("rows"));
    m.def("reverse_pairs", &reverse_pairs, nb::arg("offsets"), nb::arg("neighbors"),
          nb::arg("shifts"));
    m.def("spin_sweep", &spin_sweep, nb::arg("spins").noconvert(), nb::arg("order"),
          nb::arg("offsets"), nb::arg("neighbors"), nb::arg("couplings"),
          nb::arg("kinds").none(), nb::arg("table").none(), nb::arg("rates"), nb::arg("fields"),
          nb::arg("anisotropy"), nb::arg("axes"), nb::arg("h"),
          nb::arg("cayley"), nb::arg("iterations"), nb::arg("damping"),
          nb::arg("noise").none() = nb::none());
    m.def("match_bonds", &match_bonds, nb::arg("offsets"), nb::arg("neighbors"),
          nb::arg("vectors"), nb::arg("types"), nb::arg("bonds"), nb::arg("bond_types"),
          nb::arg("near"));
    m.def("build_once", &build_once, nb::arg("positions"), nb::arg("matrix"), nb::arg("origin"),
          nb::arg("pbc"), nb::arg("cutoff"), nb::arg("centers"), nb::arg("ids"),
          nb::arg("full"));
    m.def(
        "compute_stillinger_weber_once",
        [](const calculators::StillingerWeberPotential& potential, Species species,
           Positions positions, Matrix matrix, Offsets offsets, Neighbors neighbors,
           Shifts shifts, Offsets once_offsets, Neighbors once_neighbors, Shifts once_shifts,
           std::int64_t centers, bool virial) {
            return three_body_once(potential, &calculators::compute_stillinger_weber_once,
                                   species, positions, matrix, offsets, neighbors, shifts,
                                   once_offsets, once_neighbors, once_shifts, centers, virial);
        },
        nb::arg("potential"), nb::arg("species"), nb::arg("positions"), nb::arg("matrix"),
        nb::arg("offsets"), nb::arg("neighbors"), nb::arg("shifts"), nb::arg("once_offsets"),
        nb::arg("once_neighbors"), nb::arg("once_shifts"), nb::arg("centers"),
        nb::arg("virial"));
    m.def(
        "compute_tersoff_once",
        [](const calculators::TersoffPotential& potential, Species species, Positions positions,
           Matrix matrix, Offsets offsets, Neighbors neighbors, Shifts shifts,
           Offsets once_offsets, Neighbors once_neighbors, Shifts once_shifts,
           std::int64_t centers, bool virial) {
            return three_body_once(potential, &calculators::compute_tersoff_once, species,
                                   positions, matrix, offsets, neighbors, shifts, once_offsets,
                                   once_neighbors, once_shifts, centers, virial);
        },
        nb::arg("potential"), nb::arg("species"), nb::arg("positions"), nb::arg("matrix"),
        nb::arg("offsets"), nb::arg("neighbors"), nb::arg("shifts"), nb::arg("once_offsets"),
        nb::arg("once_neighbors"), nb::arg("once_shifts"), nb::arg("centers"),
        nb::arg("virial"));
    m.def("compute_tersoff", &compute_tersoff, nb::arg("potential"), nb::arg("species"),
          nb::arg("positions"), nb::arg("matrix"), nb::arg("offsets"), nb::arg("neighbors"),
          nb::arg("shifts"), nb::arg("progress") = nb::none(),
          nb::arg("cancel").none() = nullptr, nb::arg("heat") = false,
          nb::arg("centers") = -1,
          nb::arg("reverse") = nb::none());
    nb::class_<calculators::PairPotential>(m, "PairPotential")
        .def_ro("species", &calculators::PairPotential::species)
        .def_ro("cutoff", &calculators::PairPotential::cutoff);
    m.def("make_pair", &make_pair, nb::arg("style"), nb::arg("cutsq"), nb::arg("offset"),
          nb::arg("coefficients"));
    m.def("compute_pair_once", &compute_pair_once, nb::arg("potential"), nb::arg("species"),
          nb::arg("positions"), nb::arg("matrix"), nb::arg("offsets"), nb::arg("neighbors"),
          nb::arg("shifts"), nb::arg("centers"), nb::arg("virial"), nb::arg("energy") = true);
    m.def("once_pairs", &once_pairs, nb::arg("offsets"), nb::arg("neighbors"),
          nb::arg("shifts"), nb::arg("centers"), nb::arg("ids"), nb::arg("positions"),
          nb::arg("matrix"));
    m.def("eam_densities_once", &eam_densities_once, nb::arg("potential"), nb::arg("species"),
          nb::arg("positions"), nb::arg("matrix"), nb::arg("offsets"), nb::arg("neighbors"),
          nb::arg("shifts"), nb::arg("centers"));
    m.def("eam_embedding", &eam_embedding, nb::arg("potential"), nb::arg("species"),
          nb::arg("rho"));
    m.def("eam_forces_once", &eam_forces_once, nb::arg("potential"), nb::arg("species"),
          nb::arg("positions"), nb::arg("matrix"), nb::arg("offsets"), nb::arg("neighbors"),
          nb::arg("shifts"), nb::arg("centers"), nb::arg("slopes"), nb::arg("virial"),
          nb::arg("heat") = false, nb::arg("energy") = true);
    m.def("compute_pair", &compute_pair, nb::arg("potential"), nb::arg("species"),
          nb::arg("positions"), nb::arg("matrix"), nb::arg("offsets"), nb::arg("neighbors"),
          nb::arg("shifts"), nb::arg("progress") = nb::none(),
          nb::arg("cancel").none() = nullptr,
          nb::arg("virial") = true, nb::arg("once") = false, nb::arg("energy") = true);
    nb::class_<calculators::ScatteringPairs>(m, "ScatteringPairs")
        .def_prop_ro("channels", &calculators::ScatteringPairs::channels)
        .def_prop_ro("knots", &calculators::ScatteringPairs::knots)
        .def_prop_ro("most_pairs", &calculators::ScatteringPairs::most_pairs)
        .def("histogram", &scattering_histogram)
        .def("forces", &scattering_forces, nb::arg("splines"), nb::arg("atoms"));
    translate_scattering_errors();
    nb::class_<calculators::ScatteringCurve>(m, "ScatteringCurve")
        .def(
            "__init__",
            [](calculators::ScatteringCurve* self, const std::string& name, Flat uniform,
               Offsets used,
               std::optional<Table> transform, Flat target, Flat error, bool scale, bool offset) {
                new (self) calculators::ScatteringCurve(
                    scattering_curve(name, uniform, used, transform, target, error, scale, offset));
            },
            nb::arg("name"), nb::arg("uniform"), nb::arg("used"), nb::arg("transform").none(),
            nb::arg("target"), nb::arg("error"), nb::arg("scale"), nb::arg("offset"));
    m.def("fit_scattering", &fit_scattering, nb::arg("curve"), nb::arg("model"));
    m.def("scattering_energy", &scattering_energy, nb::arg("curves"), nb::arg("pairs"),
          nb::arg("density"), nb::arg("each"));
    m.def("scattering_pair_weights", &scattering_pair_weights, nb::arg("elements"),
          nb::arg("numbers"));
    m.def("scattering_pairs", &make_scattering_pairs, nb::arg("positions"), nb::arg("species"),
          nb::arg("types"), nb::arg("matrix"), nb::arg("origin"), nb::arg("cutoff"),
          nb::arg("intervals"));
    m.def("project", &project, nb::arg("kernel"), nb::arg("weights"), nb::arg("values"));
    m.def("project_back", &project_back, nb::arg("kernel"), nb::arg("weights"), nb::arg("row"));
    nb::class_<calculators::D3Potential>(m, "D3Potential")
        .def_ro("species", &calculators::D3Potential::species)
        .def_ro("reach", &calculators::D3Potential::reach);
    m.def("make_d3", &make_d3, nb::arg("damping"), nb::arg("references"),
          nb::arg("reference_cn"), nb::arg("rcov"), nb::arg("r4r2"), nb::arg("vdw"),
          nb::arg("c6"), nb::arg("s6"), nb::arg("s8"), nb::arg("s9"), nb::arg("a1"),
          nb::arg("a2"), nb::arg("rs6"), nb::arg("rs8"), nb::arg("alpha"), nb::arg("hartree"), nb::arg("cutoff"),
          nb::arg("cn_cutoff"), nb::arg("three_body_cutoff"));
    m.def("compute_d3", &compute_d3, nb::arg("potential"), nb::arg("species"),
          nb::arg("positions"), nb::arg("matrix"), nb::arg("offsets"), nb::arg("neighbors"),
          nb::arg("shifts"), nb::arg("progress") = nb::none(),
          nb::arg("cancel").none() = nullptr, nb::arg("virial") = true);
    nb::class_<calculators::EamPotential>(m, "EamPotential")
        .def_ro("elements", &calculators::EamPotential::elements)
        .def_ro("cutoff", &calculators::EamPotential::cutoff)
        .def_ro("rho_max", &calculators::EamPotential::rho_max);
    m.def("make_eam", &make_eam, nb::arg("embedding"), nb::arg("density"), nb::arg("pair"),
          nb::arg("drho"), nb::arg("dr"), nb::arg("cutoff"), nb::arg("rho_max") = nb::none());
    m.def("compute_eam", &compute_eam, nb::arg("potential"), nb::arg("species"),
          nb::arg("positions"), nb::arg("matrix"), nb::arg("offsets"), nb::arg("neighbors"),
          nb::arg("shifts"),
          nb::arg("progress") = nb::none(), nb::arg("cancel").none() = nullptr,
          nb::arg("heat") = false,
          nb::arg("virial") = true, nb::arg("once") = false, nb::arg("energy") = true);
    m.def("pairs_in_order", &pairs_in_order, nb::arg("offsets"), nb::arg("neighbors"),
          nb::arg("shifts"), nb::arg("half"));
    m.def("eam_densities", &eam_densities, nb::arg("potential"), nb::arg("species"),
          nb::arg("positions"), nb::arg("matrix"), nb::arg("offsets"), nb::arg("neighbors"),
          nb::arg("shifts"), nb::arg("centers"));
    m.def("eam_forces", &eam_forces, nb::arg("potential"), nb::arg("species"),
          nb::arg("positions"), nb::arg("matrix"), nb::arg("offsets"), nb::arg("neighbors"),
          nb::arg("shifts"), nb::arg("slopes"), nb::arg("embedding"), nb::arg("virial"),
          nb::arg("heat") = false);
    nb::class_<calculators::NepModel>(m, "NepModel")
        .def_ro("types", &calculators::NepModel::types)
        .def_ro("dim", &calculators::NepModel::dim);
    nb::class_<monte_carlo::SwapChain>(m, "SwapChain")
        .def("__init__", &make_eam_swaps, nb::keep_alive<1, 2>(), nb::arg("potential"),
             nb::arg("species"), nb::arg("positions"), nb::arg("matrix"), nb::arg("offsets"),
             nb::arg("neighbors"), nb::arg("shifts"), nb::arg("pairs"), nb::arg("mask").none(),
             nb::arg("seed"), nb::arg("max_distance") = 0.0)
        .def("__init__", &make_model_swaps<monte_carlo::NepSwaps, calculators::NepModel>,
             nb::keep_alive<1, 2>(), nb::arg("model"),
             nb::arg("species"), nb::arg("positions"), nb::arg("matrix"), nb::arg("offsets"),
             nb::arg("neighbors"), nb::arg("shifts"), nb::arg("pairs"), nb::arg("mask").none(),
             nb::arg("seed"), nb::arg("max_distance") = 0.0)
        .def("__init__", &make_model_swaps<monte_carlo::MirapSwaps, calculators::MirapModel>,
             nb::keep_alive<1, 2>(), nb::arg("model"),
             nb::arg("species"), nb::arg("positions"), nb::arg("matrix"), nb::arg("offsets"),
             nb::arg("neighbors"), nb::arg("shifts"), nb::arg("pairs"), nb::arg("mask").none(),
             nb::arg("seed"), nb::arg("max_distance") = 0.0)
        .def_prop_ro("near", &monte_carlo::SwapChain::near)
        .def("run", &run_swaps, nb::arg("batches"), nb::arg("first"), nb::arg("kt"),
             nb::arg("progress") = nb::none(), nb::arg("cancel").none() = nullptr)
        .def("energy",
             [](monte_carlo::SwapChain& chain) {
                 nb::gil_scoped_release release;
                 return chain.energy();
             })
        .def_prop_rw("size", &monte_carlo::SwapChain::size, &monte_carlo::SwapChain::set_size)
        .def_prop_ro("species",
                     [](const monte_carlo::SwapChain& chain) { return copied(chain.species()); })
        .def_prop_ro("origin",
                     [](const monte_carlo::SwapChain& chain) { return copied(chain.origin()); });
    nb::class_<monte_carlo::ChangeChain> changes(m, "ChangeChain");
    bind_spin_chain<monte_carlo::SpinChain>(m);
    m.def(
        "color_spins",
        [](SpinLongs offsets, SpinIndices neighbors, SpinLongs order) {
            const auto n = static_cast<std::int64_t>(order.shape(0));
            check_bonds(n, offsets, neighbors);
            if (!std::all_of(order.data(), order.data() + n,
                             [n](std::int64_t i) { return i >= 0 && i < n; })) {
                throw std::invalid_argument("the order names spins that are not there");
            }
            std::int32_t* colors;
            nb::object out = spin_array({order.shape(0)}, colors);
            nb::gil_scoped_release release;
            monte_carlo::color_spins(n, offsets.data(), neighbors.data(), order.data(), colors);
            return out;
        },
        nb::arg("offsets"), nb::arg("neighbors"), nb::arg("order"));
    bind_changes<monte_carlo::EamSwaps, calculators::EamPotential>(changes);
    bind_changes<monte_carlo::NepSwaps, calculators::NepModel>(changes);
    bind_changes<monte_carlo::MirapSwaps, calculators::MirapModel>(changes);
    changes
        .def(
            "run",
            [](monte_carlo::ChangeChain& chain, std::int64_t batches, std::int64_t first,
               double kt, std::vector<double> gains, std::vector<double> stiffness,
               std::vector<double> targets, nb::handle progress, const CancelToken* cancel) {
                const monte_carlo::Weights weights{std::move(gains), std::move(stiffness),
                                                   std::move(targets)};
                monte_carlo::ChangeCounts counts;
                run_released(
                    [&](const Control& control) {
                        counts = chain.run(batches, first, kt, weights, control);
                    },
                    progress, cancel);
                return nb::make_tuple(counts.drawn, counts.attempted, counts.accepted,
                                      counts.energy);
            },
            nb::arg("batches"), nb::arg("first"), nb::arg("kt"), nb::arg("gains"),
            nb::arg("stiffness"), nb::arg("targets"), nb::arg("progress") = nb::none(),
            nb::arg("cancel").none() = nullptr)
        .def("energy",
             [](monte_carlo::ChangeChain& chain) {
                 nb::gil_scoped_release release;
                 return chain.energy();
             })
        .def_prop_rw("size", &monte_carlo::ChangeChain::size, &monte_carlo::ChangeChain::set_size)
        .def_prop_ro("members",
                     [](const monte_carlo::ChangeChain& chain) { return copied(chain.members()); })
        .def_prop_ro("numbers",
                     [](const monte_carlo::ChangeChain& chain) { return copied(chain.numbers()); });
    nb::class_<monte_carlo::ExchangeChain> exchanges(m, "ExchangeChain");
    bind_exchanges<monte_carlo::EamSwaps, calculators::EamPotential>(exchanges);
    bind_exchanges<monte_carlo::NepSwaps, calculators::NepModel>(exchanges);
    bind_exchanges<monte_carlo::MirapSwaps, calculators::MirapModel>(exchanges);
    exchanges
        .def("round",
             [](monte_carlo::ExchangeChain& chain, std::uint64_t number, double kt,
                double log_ratio, double min_distance) {
                 monte_carlo::ExchangeCounts counts;
                 {
                     nb::gil_scoped_release release;
                     counts = chain.round(number, kt, log_ratio, min_distance);
                 }
                 return tuple_of(counts);
             },
             nb::arg("number"), nb::arg("kt"), nb::arg("log_ratio"), nb::arg("min_distance"))
        .def("energy",
             [](monte_carlo::ExchangeChain& chain) {
                 nb::gil_scoped_release release;
                 return chain.energy();
             })
        .def_prop_ro("species", [](const monte_carlo::ExchangeChain& chain) {
            return copied(chain.species());
        });
    nb::class_<monte_carlo::ExchangePoints>(m, "ExchangePoints")
        .def("__init__",
             [](monte_carlo::ExchangePoints* out, Positions positions, Matrix matrix,
                std::array<double, 3> origin, std::array<bool, 3> pbc, double cutoff,
                std::optional<Mask> points) {
                 if (points && points->shape(0) != positions.shape(0)) {
                     throw std::invalid_argument("the mask does not fit the atoms");
                 }
                 new (out) monte_carlo::ExchangePoints(
                     static_cast<std::int64_t>(positions.shape(0)), positions.data(),
                     matrix.data(), origin.data(), pbc.data(), cutoff, bytes_of(points));
             },
             nb::arg("positions"), nb::arg("matrix"), nb::arg("origin"), nb::arg("pbc"),
             nb::arg("cutoff"), nb::arg("points").none())
        // the points in the order of a round and the number each decides with
        .def("order",
             [](const monte_carlo::ExchangePoints& points, std::uint64_t seed,
                std::uint64_t number) {
                 std::vector<std::int64_t> atoms;
                 std::vector<double> uniforms;
                 for (const auto& decision : points.order(seed, number)) {
                     atoms.push_back(decision.atom);
                     uniforms.push_back(decision.uniform);
                 }
                 return nb::make_tuple(copied(atoms), copied(uniforms));
             },
             nb::arg("seed"), nb::arg("number"));
    m.def("trial_number", &monte_carlo::trial_number, nb::arg("mean"), nb::arg("seed"),
          nb::arg("number"));
    // (count, 3) fractions of the box
    m.def("trial_places",
          [](std::size_t count, std::uint64_t seed, std::uint64_t number) {
              double* data;
              const std::size_t shape[2] = {count, 3};
              nb::object out = new_array(2, shape, data);
              monte_carlo::trial_places(static_cast<std::int64_t>(count), seed, number, data);
              return out;
          },
          nb::arg("count"), nb::arg("seed"), nb::arg("number"));
    bind_single_changes<monte_carlo::EamSwaps, calculators::EamPotential>(m);
    bind_single_changes<monte_carlo::NepSwaps, calculators::NepModel>(m);
    bind_single_changes<monte_carlo::MirapSwaps, calculators::MirapModel>(m);
    m.def("make_nep", &make_nep, nb::arg("sizes"), nb::arg("rc_radial"), nb::arg("rc_angular"),
          nb::arg("w0"), nb::arg("b0"), nb::arg("w1"), nb::arg("b1"), nb::arg("c_radial"),
          nb::arg("c_angular"), nb::arg("q_scaler"), nb::arg("zbl"));
    m.def("nep_descriptors", &nep_descriptors, nb::arg("model"), nb::arg("species"),
          nb::arg("positions"), nb::arg("matrix"), nb::arg("offsets"), nb::arg("neighbors"),
          nb::arg("shifts"), nb::arg("progress") = nb::none(),
          nb::arg("cancel").none() = nullptr);
    m.def("compute_nep", &compute_nep, nb::arg("model"), nb::arg("species"),
          nb::arg("positions"), nb::arg("matrix"), nb::arg("offsets"), nb::arg("neighbors"),
          nb::arg("shifts"), nb::arg("progress") = nb::none(),
          nb::arg("cancel").none() = nullptr, nb::arg("centers") = -1,
          nb::arg("reverse") = nb::none());
    m.def("nep_frames", &nep_frames, nb::arg("model"), nb::arg("species"), nb::arg("starts"),
          nb::arg("positions"), nb::arg("matrices"), nb::arg("origins"), nb::arg("pbc"),
          nb::arg("cutoff"), nb::arg("forces"), nb::arg("progress") = nb::none(),
          nb::arg("cancel").none() = nullptr);
}

}  // namespace mdapy::bindings
