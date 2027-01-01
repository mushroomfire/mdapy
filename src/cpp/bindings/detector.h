// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The plan of a picture on a flat detector as the processor and the GPU take
// it from Python, checked.

#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "analysis/detector.h"

namespace mdapy::bindings {

namespace nb = nanobind;

// The arrays of a dict, kept while the plan is used.
struct HeldPlan {
    template <class T>
    using List = nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

    analysis::DetectorPlan plan{};
    std::vector<List<double>> numbers;
    List<std::int32_t> group;
    List<std::int64_t> begin;

    explicit HeldPlan(const nb::dict& settings) {
        const auto wrong = [](const char* what) {
            throw std::invalid_argument(std::string("detector: ") + what);
        };
        const auto list = [&](const char* name) -> List<double> {
            numbers.push_back(nb::cast<List<double>>(settings[name]));
            return numbers.back();
        };
        const auto vector = [&](const char* name, double* out) {
            const auto values = list(name);
            if (values.shape(0) != 3) wrong("a vector has three components");
            std::copy_n(values.data(), 3, out);
        };
        analysis::DetectorPlan& p = plan;
        vector("first", p.first);
        vector("step_x", p.step_x);
        vector("step_y", p.step_y);
        vector("normal", p.normal);
        p.nx = nb::cast<int>(settings["nx"]);
        p.ny = nb::cast<int>(settings["ny"]);
        p.polarization = nb::cast<int>(settings["polarization"]);
        const auto weighted = [&](const char* name, const char* weight, const double*& at, const double*& w) {
            const auto values = list(name);
            const auto n = values.shape(0);
            at = values.data();
            const auto weights = list(weight);
            w = weights.data();
            if (n < 1 || weights.shape(0) != n) wrong("the nodes and their weights");
            return static_cast<std::int64_t>(n);
        };
        p.nu = static_cast<int>(weighted("u", "wu", p.u, p.wu));
        p.nv = static_cast<int>(weighted("v", "wv", p.v, p.wv));
        const std::int64_t waves = weighted("k", "wk", p.k, p.wk);
        const auto weights = list("we");
        p.ne = static_cast<int>(weights.shape(0));
        p.we = weights.data();
        const auto along = list("e"), axis = list("axis"), form = list("form");
        const auto three = 3 * static_cast<std::size_t>(p.ne);
        if (p.ne < 1 || along.shape(0) != three || axis.shape(0) != three) wrong("the directions of the beam");
        p.e = along.data();
        p.axis = axis.data();
        p.form = form.data();
        p.types = static_cast<int>(form.shape(0) / analysis::kDetectorForm);
        if (p.types < 1 || form.shape(0) % analysis::kDetectorForm != 0) wrong("the form factors");
        group = nb::cast<List<std::int32_t>>(settings["group"]);
        begin = nb::cast<List<std::int64_t>>(settings["begin"]);
        p.groups = static_cast<int>(begin.shape(0)) - 1;
        if (p.nx < 1 || p.ny < 1 || group.shape(0) != static_cast<std::size_t>(p.nx) * static_cast<std::size_t>(p.ny)) {
            wrong("the pixels");
        }
        if (p.groups < 1 || begin.data()[0] != 0 || begin.data()[p.groups] != waves) wrong("the groups of the pixels");
        for (int g = 0; g < p.groups; ++g) {
            const std::int64_t from = begin.data()[g], to = begin.data()[g + 1];
            if (to <= from || to > waves || !std::is_sorted(p.k + from, p.k + to)) wrong("the wave numbers");
        }
        for (std::size_t i = 0; i < group.shape(0); ++i) {
            if (group.data()[i] < 0 || group.data()[i] >= p.groups) wrong("the group of a pixel");
        }
        p.group = group.data();
        p.begin = begin.data();
    }

    // That an array has a number for each pixel.
    void check(std::size_t size) const {
        if (size != group.shape(0)) throw std::invalid_argument("detector: a number for each pixel");
    }
    // That the atoms of element t are those from first[t] to first[t + 1].
    void check_atoms(const std::int64_t* first, std::size_t count, std::size_t atoms, std::size_t strengths) const {
        if (count != static_cast<std::size_t>(plan.types) + 1 || first[0] != 0 ||
            first[count - 1] != static_cast<std::int64_t>(atoms) || !std::is_sorted(first, first + count) ||
            strengths != atoms) {
            throw std::invalid_argument("detector: the atoms of the elements");
        }
    }
};

inline analysis::DetectorTiles detector_tiles(const double* scale, const std::int64_t* low, const std::int64_t* inner,
                                              const std::int64_t* count) {
    analysis::DetectorTiles t{};
    for (int a = 0; a < 3; ++a) {
        if (!(scale[a] > 0.0) || inner[a] < 1 || count[a] < 1) throw std::invalid_argument("detector: the tiles");
        t.scale[a] = scale[a];
        t.low[a] = low[a];
        t.inner[a] = inner[a];
        t.count[a] = count[a];
    }
    return t;
}

// The modes around a tile, checked to hold what the kernel of its nodes reaches.
inline analysis::DetectorModes detector_modes(const analysis::DetectorTiles& tiles, const std::int64_t* tile,
                                              const std::int64_t* corner, const std::int64_t* size, int width,
                                              double beta) {
    analysis::DetectorModes m{};
    m.width = width;
    m.beta = beta;
    for (int a = 0; a < 3; ++a) {
        m.tile[a] = tile[a];
        m.corner[a] = corner[a];
        m.size[a] = size[a];
        const std::int64_t from = tiles.low[a] + tile[a] * tiles.inner[a];
        // ceil(m - width / 2) and width points from it, from <= m < from + inner
        if (corner[a] > from - width / 2 || corner[a] + size[a] < from + tiles.inner[a] + width / 2 + 1) {
            throw std::invalid_argument("detector: the modes do not cover the tile");
        }
    }
    return m;
}

}  // namespace mdapy::bindings
