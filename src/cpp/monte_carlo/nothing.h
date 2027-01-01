// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Potentials with one more species, the last: nothing. An atom of it has no
// energy and no other atom feels it, so that an atom that comes or goes is one
// that changes its species (exchange.h).

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

#include "calculators/eam.h"
#include "calculators/mirap.h"
#include "calculators/nep.h"

namespace mdapy::monte_carlo {

// A table of block numbers for each pair of count species [a][b], with the block
// given for every pair of the species after them.
inline std::vector<double> with_pairs_of_nothing(const std::vector<double>& table, int count,
                                                 const std::vector<double>& block) {
    if (table.empty()) return table;
    const auto size = static_cast<std::ptrdiff_t>(block.size());
    std::vector<double> out;
    out.reserve(static_cast<std::size_t>((count + 1) * (count + 1) * size));
    for (int a = 0; a <= count; ++a) {
        for (int b = 0; b <= count; ++b) {
            const auto from = a < count && b < count ? table.begin() + (a * count + b) * size
                                                     : block.begin();
            out.insert(out.end(), from, from + size);
        }
    }
    return out;
}

// The same with zeros.
inline std::vector<double> with_pairs_of_nothing(const std::vector<double>& table, int count) {
    return with_pairs_of_nothing(
        table, count,
        std::vector<double>(table.size() / static_cast<std::size_t>(count * count), 0.0));
}

// Numbers of each of count species, with zeros for the one after them.
inline void add_nothing(std::vector<double>& values, int count) {
    values.resize(values.size() + values.size() / static_cast<std::size_t>(count), 0.0);
}

inline calculators::EamPotential with_nothing(calculators::EamPotential m) {
    const auto flat = [](const calculators::Spline& like) {
        const auto grid = like.grid();
        const std::vector<double> zeros(static_cast<std::size_t>(grid.n), 0.0);
        return calculators::Spline(zeros.data(), grid.n, 1.0 / grid.inverse_delta);
    };
    const calculators::Spline zero = flat(m.density.front());
    m.embedding.push_back(flat(m.embedding.front()));
    if (m.density_per_pair) {
        std::vector<calculators::Spline> density;
        for (int a = 0; a <= m.elements; ++a) {
            for (int b = 0; b <= m.elements; ++b) {
                density.push_back(a < m.elements && b < m.elements ? m.density_of(a, b) : zero);
            }
        }
        m.density = std::move(density);
    } else {
        m.density.push_back(zero);
    }
    m.pair.insert(m.pair.end(), static_cast<std::size_t>(m.elements) + 1, zero);
    ++m.elements;
    return m;
}

inline calculators::NepModel with_nothing(calculators::NepModel m) {
    const int types = m.types;
    // the cutoff of a pair is the mean of two: with these below zero, so that no
    // pair is within it
    m.rc_radial.push_back(-*std::max_element(m.rc_radial.begin(), m.rc_radial.end()));
    m.rc_angular.push_back(-*std::max_element(m.rc_angular.begin(), m.rc_angular.end()));
    add_nothing(m.w0, types);
    add_nothing(m.b0, types);
    add_nothing(m.w1, types);
    // the energy of a network is sum w1 tanh(-b0) - b1 then: zero
    const std::size_t first = static_cast<std::size_t>(types) * static_cast<std::size_t>(m.neurons);
    m.b0[first] = -1.0;
    m.w1[first] = m.b1 / std::tanh(1.0);
    m.c_radial = with_pairs_of_nothing(m.c_radial, types);
    m.c_angular = with_pairs_of_nothing(m.c_angular, types);
    // an outer cutoff that is not the inner one, and no charge
    std::vector<double> none(12, 0.0);
    none[1] = 1.0;
    m.zbl = with_pairs_of_nothing(m.zbl, types, none);
    ++m.types;
    m.prepare();
    return m;
}

// Of a model without message layers, moments and experts.
inline calculators::MirapModel with_nothing(calculators::MirapModel m) {
    const int types = m.types;
    // The moments of an atom are normalized by the envelopes of its pairs, so
    // these must be zero too: beyond this cutoff in Å, closer than any two atoms.
    const std::vector<double> reach{1e-4};
    m.per_type_cutoff = true;
    m.rc_radial_pair = with_pairs_of_nothing(m.rc_radial_pair, types, reach);
    m.rc_angular_pair = with_pairs_of_nothing(m.rc_angular_pair, types, reach);
    m.coef_radial = with_pairs_of_nothing(m.coef_radial, types);
    m.coef_angular = with_pairs_of_nothing(m.coef_angular, types);
    add_nothing(m.biases[0], types);
    add_nothing(m.w_out, types);
    add_nothing(m.e_ref, types);
    if (!m.linear.empty()) add_nothing(m.linear, types);
    std::vector<double> none(12, 0.0);
    none[3] = 1.0;  // outer radius
    m.zbl = with_pairs_of_nothing(m.zbl, types, none);
    m.takeover = with_pairs_of_nothing(m.takeover, types, {0.0, 1e-5});
    m.names.emplace_back("nothing");
    ++m.types;
    return m;
}

}  // namespace mdapy::monte_carlo
