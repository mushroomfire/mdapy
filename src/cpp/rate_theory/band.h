// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// A banded matrix and its elimination with partial pivoting, for the immobile
// clusters of the rate equations.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

namespace mdapy::rate_theory {

// n rows with the entries of the columns i - half .. i + half. Each row has room
// for half more on the right, which pivoting fills.
class Band {
public:
    Band(std::size_t rows, std::size_t half)
        : rows_(rows), half_(half), width_(3 * half + 1), values_(rows * width_), pivot_(rows) {}

    double& operator()(std::size_t i, std::size_t j) { return values_[i * width_ + half_ + j - i]; }
    double operator()(std::size_t i, std::size_t j) const {
        return values_[i * width_ + half_ + j - i];
    }

    void clear() { std::ranges::fill(values_, 0.0); }

    // this = shift - other
    void shifted(double shift, const Band& other) {
        std::ranges::transform(other.values_, values_.begin(), [](double v) { return -v; });
        for (std::size_t i = 0; i < rows_; ++i) (*this)(i, i) += shift;
    }

    // Replaces the matrix by its factors; false when it is singular.
    bool factor() {
        for (std::size_t k = 0; k < rows_; ++k) {
            const std::size_t last = std::min(k + half_, rows_ - 1);
            const std::size_t length = std::min(k + 2 * half_, rows_ - 1) - k + 1;
            std::size_t best = k;
            for (std::size_t i = k + 1; i <= last; ++i) {
                if (std::abs((*this)(i, k)) > std::abs((*this)(best, k))) best = i;
            }
            pivot_[k] = best;
            const std::span<double> row(&(*this)(k, k), length);
            if (best != k) std::ranges::swap_ranges(row, std::span(&(*this)(best, k), length));
            if (row[0] == 0.0 || !std::isfinite(row[0])) return false;
            for (std::size_t i = k + 1; i <= last; ++i) {
                const std::span<double> below(&(*this)(i, k), length);
                const double f = below[0] /= row[0];
                if (f == 0.0) continue;
                for (std::size_t j = 1; j < length; ++j) below[j] -= f * row[j];
            }
        }
        return true;
    }

    // Solves for `count` right-hand sides, x[row * count + side], in place.
    void solve(std::span<double> x, std::size_t count) const {
        const auto side = [&](std::size_t i) { return x.subspan(i * count, count); };
        const auto subtract = [&](std::size_t i, double f, std::size_t k) {
            if (f == 0.0) return;
            for (std::size_t c = 0; c < count; ++c) side(i)[c] -= f * side(k)[c];
        };
        for (std::size_t k = 0; k < rows_; ++k) {
            if (pivot_[k] != k) std::ranges::swap_ranges(side(k), side(pivot_[k]));
            const std::size_t last = std::min(k + half_, rows_ - 1);
            for (std::size_t i = k + 1; i <= last; ++i) subtract(i, (*this)(i, k), k);
        }
        for (std::size_t k = rows_; k-- > 0;) {
            const std::size_t last = std::min(k + 2 * half_, rows_ - 1);
            for (std::size_t j = k + 1; j <= last; ++j) subtract(k, (*this)(k, j), j);
            for (double& v : side(k)) v /= (*this)(k, k);
        }
    }

private:
    std::size_t rows_, half_, width_;
    std::vector<double> values_;
    std::vector<std::size_t> pivot_;
};

}  // namespace mdapy::rate_theory
