// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The walk of a vacancy on a lattice, as Python sees it.

#include "monte_carlo/vacancy.h"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include "bindings/control.h"

namespace mdapy::bindings {

namespace {

using monte_carlo::VacancyWalk;

template <class T>
using Row = nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

template <class T>
std::span<const T> view(const Row<T>& a) {
    return {a.data(), a.size()};
}

template <class T>
nb::object copied(std::span<const T> values) {
    auto* kept = new std::vector<T>(values.begin(), values.end());
    nb::capsule owner(kept, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
    return nb::ndarray<nb::numpy, T>(kept->data(), {kept->size()}, owner).cast();
}

void make_walk(VacancyWalk* self, const Row<std::int64_t>& box, const Row<std::int32_t>& offsets,
               const Row<std::int32_t>& shells, const Row<double>& saddle,
               const Row<double>& half, const Row<double>& barriers,
               const Row<double>& prefactors, bool alternate, double beta,
               const Row<std::uint8_t>& occupants, std::int64_t vacancy, std::int64_t host,
               bool keep, bool basins, std::uint64_t seed, std::int64_t first) {
    if (box.size() != 9) throw std::invalid_argument("the box has 9 numbers");
    const std::int64_t* h = box.data();
    const monte_carlo::SiteBox sites({{{h[0], h[1], h[2]}, {h[3], h[4], h[5]}, {h[6], h[7], h[8]}}});
    const std::size_t s = shells.size(), b = barriers.size();
    // E Z of the barriers and E Z S E of the energies give the elements
    const std::size_t e = s == 0 || b == 0 ? 0 : saddle.size() / (b * s);
    const monte_carlo::JumpTable table{.elements = static_cast<std::int64_t>(e),
                                       .offsets = view(offsets),
                                       .shells = view(shells),
                                       .saddle = view(saddle),
                                       .half = view(half),
                                       .barriers = view(barriers),
                                       .prefactors = view(prefactors),
                                       .alternate = alternate};
    if (e == 0 || e > 255 || offsets.size() != 3 * s || prefactors.size() != b || b % e != 0 ||
        half.size() != saddle.size() || saddle.size() != b * s * e ||
        static_cast<std::size_t>(table.jumps()) > s ||
        occupants.size() != static_cast<std::size_t>(sites.size()) || vacancy < 0 ||
        vacancy >= sites.size() || host < 0 || host >= table.elements || first < 0 ||
        std::ranges::any_of(view(occupants), [e](std::uint8_t k) { return k >= e; })) {
        throw std::invalid_argument("the numbers of the walk do not fit together");
    }
    nb::gil_scoped_release release;
    new (self) VacancyWalk(sites, table, beta, view(occupants), vacancy,
                           static_cast<std::uint8_t>(host), keep, basins, seed, first);
}

// The tree of jumps alone, for what is checked about it: for each node its parent, the
// jump that led to it and the one that leads back, and the rates.
nb::object leave_tree(const Row<std::int32_t>& parents, const Row<std::int32_t>& jumps,
                      const Row<std::int32_t>& backs, const Row<double>& rates, int node,
                      int jump) {
    const std::size_t n = parents.size(), z = n == 0 ? 0 : rates.size() / n;
    if (n == 0 || z == 0 || z > monte_carlo::JumpTree::kMostJumps || rates.size() != n * z ||
        jumps.size() != n || backs.size() != n || node < 0 || static_cast<std::size_t>(node) >= n ||
        jump < 0 || static_cast<std::size_t>(jump) >= z) {
        throw std::invalid_argument("the numbers of the tree do not fit together");
    }
    monte_carlo::JumpTree tree;
    for (std::size_t i = 0; i < n; ++i) {
        tree.add(parents.data()[i], jumps.data()[i], backs.data()[i],
                 view(rates).subspan(i * z, z));
    }
    tree.solve();
    const double share = tree[node].time * tree[node].rates[static_cast<std::size_t>(jump)];
    tree.given({node, jump, share});
    std::vector<double> times, given, down, up;
    for (const auto& t : tree.nodes()) {
        times.push_back(t.time);
        given.push_back(t.given_time);
        down.push_back(t.down);
        up.push_back(t.up);
    }
    const auto out = [](const std::vector<double>& v) {
        return copied(std::span<const double>(v));
    };
    return nb::make_tuple(share, out(times), out(given), out(down), out(up));
}

}  // namespace

void bind_vacancy(nb::module_& m) {
    m.def("leave_tree", &leave_tree, nb::arg("parents"), nb::arg("jumps"), nb::arg("backs"),
          nb::arg("rates"), nb::arg("node"), nb::arg("jump"));
    nb::class_<VacancyWalk>(m, "VacancyWalk")
        .def("__init__", &make_walk, nb::kw_only(), nb::arg("box"), nb::arg("offsets"),
             nb::arg("shells"), nb::arg("saddle"), nb::arg("half"), nb::arg("barriers"),
             nb::arg("prefactors"), nb::arg("alternate"), nb::arg("beta"), nb::arg("occupants"),
             nb::arg("vacancy"),
             nb::arg("host"), nb::arg("keep"), nb::arg("basins"), nb::arg("seed"),
             nb::arg("first"))
        .def(
            "run",
            [](VacancyWalk& walk, std::int64_t jumps, const nb::object& progress,
               const CancelToken* cancel) {
                run_released([&](const Control& control) { walk.run(jumps, control); }, progress,
                             cancel);
            },
            nb::arg("jumps"), nb::arg("progress") = nb::none(), nb::arg("cancel").none() = nullptr)
        .def("barriers",
             [](const VacancyWalk& walk) {
                 std::vector<double> forward(walk.jumps_from_a_site()), back(forward.size());
                 walk.barriers(forward, back);
                 return nb::make_tuple(copied(std::span<const double>(forward)),
                                       copied(std::span<const double>(back)));
             })
        .def("energy",
             [](const VacancyWalk& walk, const Row<double>& pairs, const Row<double>& vacancy) {
                 const std::size_t e = walk.jumps().size();
                 if (vacancy.size() != e * walk.shells() || pairs.size() != e * vacancy.size()) {
                     throw std::invalid_argument("the energies do not fit the shells");
                 }
                 nb::gil_scoped_release release;
                 return walk.energy(view(pairs), view(vacancy));
             })
        .def_prop_ro("time", [](const VacancyWalk& w) { return w.sums().time; })
        .def_prop_ro("matrix_time", [](const VacancyWalk& w) { return w.sums().matrix_time; })
        .def_prop_ro("time_per_site", [](const VacancyWalk& w) { return w.sums().time_per_site; })
        .def_prop_ro("raised", [](const VacancyWalk& w) { return w.sums().raised; })
        .def_prop_ro("computed", [](const VacancyWalk& w) { return w.sums().computed; })
        .def_prop_ro("matrix_sites", &VacancyWalk::matrix_sites)
        .def_prop_ro("vacancy", &VacancyWalk::vacancy)
        .def_prop_ro("neighbors",
                     [](const VacancyWalk& w) {
                         return copied(std::span<const std::int64_t>(w.neighbors()));
                     })
        .def_prop_ro("jumps", [](const VacancyWalk& w) { return copied(w.jumps()); })
        .def_prop_ro("origins", [](const VacancyWalk& w) { return copied(w.origins()); })
        .def_prop_ro("displacements",
                     [](const VacancyWalk& w) { return copied(w.displacements()); });
}

}  // namespace mdapy::bindings
