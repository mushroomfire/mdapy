// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The draws and the claims of the Monte Carlo of swaps (swap.h) and of changes of
// element (semi_grand.h), the same on the processor and on the GPU.

#pragma once

#include <cstdint>

#include "core/philox.h"

namespace mdapy::monte_carlo {

constexpr std::uint64_t kStream = 7;  // of the random numbers, besides those of the dynamics
constexpr std::uint64_t kChangeStream = 10;  // of the changes of element (semi_grand.h)
constexpr std::uint64_t kUnclaimed = ~std::uint64_t{0};
constexpr std::uint64_t kLastRound = 0xfffffffeu;

// The random words of swap index of a batch: its pair of species, its two
// atoms and its decision.
MDAPY_HOST_DEVICE inline random::Block words_of(std::uint64_t seed, std::uint64_t index,
                                                std::uint64_t batch) {
    const random::Block counter{{index, batch, kStream, 0}};
    return random::philox(counter, seed, kStream);
}

// The random words of change index of a batch: its new element, its place and,
// last, its decision.
MDAPY_HOST_DEVICE inline random::Block change_words_of(std::uint64_t seed, std::uint64_t index,
                                                       std::uint64_t batch) {
    const random::Block counter{{index, batch, kChangeStream, 0}};
    return random::philox(counter, seed, kChangeStream);
}

// A number from 0 to count - 1 from a random word.
MDAPY_HOST_DEVICE inline std::int64_t below(std::uint64_t word, std::uint64_t count) {
    std::uint64_t high, low;
    random::multiply(word, count, high, low);
    return static_cast<std::int64_t>(high);
}

// What swap index claims its atoms with in a round, which counts down.
MDAPY_HOST_DEVICE inline std::uint64_t claim_of(std::uint64_t round, std::int64_t index) {
    return round << 32 | static_cast<std::uint64_t>(index);
}

}  // namespace mdapy::monte_carlo
