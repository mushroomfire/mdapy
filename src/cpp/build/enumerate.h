// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Symmetry-inequivalent arrangements of species on the sites of a
// superlattice, by orderly generation.

#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "core/parallel.h"

namespace mdapy::build {

// The sites of one superlattice and the group that makes arrangements on
// them equivalent.
struct Superlattice {
    // (P, sites): operation p makes of the labeling c the labeling with
    // c[permutations[p * sites + i]] at site i. The identity is first, and the
    // first `translations` operations are the translations; the P operations
    // form a group as permutations.
    std::span<const std::int32_t> permutations;
    std::int64_t sites = 0;
    std::int64_t translations = 1;
    std::span<const std::uint8_t> allowed;  // (sites, species): may a site hold it
    std::span<const std::int64_t> lowest;   // (species,): fewest sites with it
    std::span<const std::int64_t> highest;  // (species,): most sites with it
};

struct Arrangements {
    std::vector<std::uint8_t> labels;  // (count, sites), in lexicographic order
    // of each labeling, the number of (operation, exchange) pairs that keep it
    std::vector<std::int32_t> stabilizers;
    bool complete = true;  // false: there are more than the limit
};

// For each superlattice, the labelings that are lexicographically smallest in
// their orbit under the operations, each combined with one of the exchanges of
// species (E, species), the identity first, and that no translation other
// than the identity keeps without exchange. Each superlattice is searched by
// one thread, so the results do not depend on the number of threads.
std::vector<Arrangements> enumerate_labelings(std::span<const Superlattice> superlattices,
                                              std::int64_t species,
                                              std::span<const std::int32_t> exchanges,
                                              std::int64_t limit, const Control& control = {});

}  // namespace mdapy::build
