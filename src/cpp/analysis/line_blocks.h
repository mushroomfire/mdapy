// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Blocks of lines of an array of the plane, rows or columns, for the transforms
// of analysis/fourier_lines.h, and parallel loops over them.

#pragma once

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "analysis/fourier_lines.h"
#include "core/parallel.h"

namespace mdapy::analysis {

inline std::size_t size(std::int64_t n) { return static_cast<std::size_t>(n); }

// The place on a grid of n points of the column c of the waves 0, ..., reach,
// -reach, ..., -1.
inline std::size_t place(std::size_t c, int reach, int n) {
    const std::size_t kept = size(2 * reach + 1);
    return c <= size(reach) ? c : c + size(n) - kept;
}

// The lines of a block of a plan and room for their transform: neighbouring
// rows of an array, or neighbouring columns. The room is that of an earlier block
// of the thread where it can be, for blocks are many and short-lived; what it holds
// is undefined.
template <class Real>
class Block {
public:
    static constexpr std::size_t W = Lines<Real>::kLanes;
    using Complex = std::complex<Real>;

    explicit Block(const Lines<Real>& plan)
        : plan_(plan), data_(taken(plan.block())), other_(taken(plan.block())) {}
    ~Block() {
        spare().push_back(std::move(other_));
        spare().push_back(std::move(data_));
    }
    Block(const Block&) = delete;
    Block& operator=(const Block&) = delete;

    Real* point(std::size_t j) { return data_.data() + 2 * W * j; }
    void zero() { std::fill(data_.begin(), data_.end(), Real(0)); }
    void transform(bool inverse) { plan_.transform(data_.data(), other_.data(), inverse); }

    static void put(Real* at, const Complex& value) {
        at[0] = value.real();
        at[W] = value.imag();
    }
    static Complex get(const Real* at) { return Complex(at[0], at[W]); }

    // The waves of rows of kept columns, zero beyond them.
    void take_rows(const Complex* from, std::size_t lines, std::size_t kept, int reach) {
        zero();
        for (std::size_t c = 0; c < kept; ++c) {
            Real* to = point(place(c, reach, plan_.size()));
            for (std::size_t l = 0; l < lines; ++l) put(to + l, from[l * kept + c]);
        }
    }
    void give_rows(Complex* to, std::size_t lines, std::size_t kept, int reach) {
        for (std::size_t c = 0; c < kept; ++c) {
            const Real* from = point(place(c, reach, plan_.size()));
            for (std::size_t l = 0; l < lines; ++l) to[l * kept + c] = get(from + l);
        }
    }
    // Every point of columns of an array of pitch columns, from the first on.
    void take_columns(const Complex* from, std::size_t lines, std::size_t pitch) {
        if (lines < W) zero();
        for (std::size_t y = 0; y < size(plan_.size()); ++y, from += pitch) {
            Real* to = point(y);
            for (std::size_t l = 0; l < lines; ++l) put(to + l, from[l]);
        }
    }
    void give_columns(Complex* to, std::size_t lines, std::size_t pitch) {
        for (std::size_t y = 0; y < size(plan_.size()); ++y, to += pitch) {
            const Real* from = point(y);
            for (std::size_t l = 0; l < lines; ++l) to[l] = get(from + l);
        }
    }

private:
    static std::vector<std::vector<Real>>& spare() {
        thread_local std::vector<std::vector<Real>> room;
        return room;
    }
    static std::vector<Real> taken(std::size_t n) {
        if (spare().empty()) return std::vector<Real>(n);
        std::vector<Real> room = std::move(spare().back());
        spare().pop_back();
        room.resize(n);
        return room;
    }

    const Lines<Real>& plan_;
    std::vector<Real> data_, other_;
};

// Calls body(array, first, lines, block, second) for each block of the n lines
// of each of count arrays, with two blocks of the plan to work in.
template <class Real, class Body>
void each_block(const Lines<Real>& plan, std::int64_t count, std::size_t n, const Control& control,
                Body body) {
    constexpr std::size_t W = Block<Real>::W;
    const auto blocks = static_cast<std::int64_t>((n + W - 1) / W);
    parallel_for(
        count * blocks, 1,
        [&](std::int64_t begin, std::int64_t end) {
            Block<Real> block(plan), second(plan);
            for (std::int64_t b = begin; b < end; ++b) {
                const std::size_t first = size(b % blocks) * W;
                body(size(b / blocks), first, std::min(W, n - first), block, second);
            }
        },
        control);
}

}  // namespace mdapy::analysis
