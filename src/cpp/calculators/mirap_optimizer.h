// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The optimizer of the training of MIRAP models, on a flat vector of
// parameters, over a Backend of calculators/mirap_gradient.h. The gradient is
// scaled down to a norm of at most 10 over all parameters; then
//   the matrices by Muon (K. Jordan and others, 2024): the momentum
//     M <- 0.95 M + G, the update U = G + 0.95 M, brought near the orthogonal
//     factor of its polar decomposition by five steps of Newton and Schulz,
//     X <- (3.4445 - 4.7750 X X^T + 2.0315 (X X^T)^2) X from U / |U|, and
//     P <- (1 - r d) P - 0.2 r sqrt(max(rows, columns)) X, r the rate, d the decay;
//   the rest by AdamW with the largest second moment so far (S. J. Reddi, S.
//     Kale and S. Kumar, ICLR 2018), without decay.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

#include "calculators/mirap_gradient_terms.h"

namespace mdapy::calculators::training {

// count matrices one after the other from `offset` on, row-major
struct Matrices {
    std::int64_t offset;
    int count, rows, columns;
};
struct Range {
    std::int64_t first, last;
};

// A matrix, turned where it has more rows than columns: `rows` are the fewer.
template <class Real>
struct Wide {
    std::int64_t offset;
    int rows, columns;
    int turned;
    Real scale;  // 0.2 sqrt(columns)
    MDAPY_HD std::int64_t at(int r, int c) const {
        return offset + (turned ? std::int64_t(c) * rows + r : std::int64_t(r) * columns + c);
    }
};

constexpr double kLargestNorm = 10.0, kMomentum = 0.95;
constexpr int kOrthogonalSteps = 5, kSquareBlock = 1024;

template <class Real>
struct SquareSums {
    const Real* g;
    std::int64_t n;
    double* out;
    MDAPY_HD void operator()(std::int64_t b) const {
        const std::int64_t end = (b + 1) * kSquareBlock;
        double sum = 0;
        for (std::int64_t i = b * kSquareBlock; i < (end < n ? end : n); ++i) sum += double(g[i]) * double(g[i]);
        out[b] = sum;
    }
};

template <class Real>
struct Scale {
    Real* x;
    Real factor;
    MDAPY_HD void operator()(std::int64_t i) const { x[i] *= factor; }
};

// Row t of the matrices of a bundle, each filled up to (rows, columns) with
// zeros: the momentum, the update to x and its square.
template <class Real>
struct MuonUpdate {
    const Wide<Real>* matrices;
    int rows, columns;
    const Real* g;
    Real *momentum, *x;
    double* squares;
    MDAPY_HD void operator()(std::int64_t t) const {
        const Wide<Real>& m = matrices[t / rows];
        const int r = static_cast<int>(t % rows);
        double sum = 0;
        for (int c = 0; c < columns; ++c) {
            Real u = 0;
            if (r < m.rows && c < m.columns) {
                const std::int64_t i = m.at(r, c);
                momentum[i] = Real(kMomentum) * momentum[i] + g[i];
                u = g[i] + Real(kMomentum) * momentum[i];
            }
            x[t * columns + c] = u;
            sum += double(u) * double(u);
        }
        squares[t] = sum;
    }
};

// x over its norm; the sum of the squares of the rows is that of the matrix
template <class Real>
struct Normalize {
    int rows, columns;
    const double* squares;
    Real* x;
    MDAPY_HD void operator()(std::int64_t t) const {
        const double* mine = squares + t / rows * rows;
        double sum = 0;
        for (int r = 0; r < rows; ++r) sum += mine[r];
        const Real factor = static_cast<Real>(1.0 / (root(sum) + 1e-7));
        for (int c = 0; c < columns; ++c) x[t * columns + c] *= factor;
    }
};

// 3.4445 - 4.7750 s + 2.0315 s^2, from s and s^2
template <class Real>
struct NewtonSchulz {
    int rows;
    const Real* s;
    Real* square;
    MDAPY_HD void operator()(std::int64_t t) const {
        const bool diagonal = t % rows == t / rows % rows;
        square[t] = Real(diagonal ? 3.4445 : 0.0) - Real(4.7750) * s[t] + Real(2.0315) * square[t];
    }
};

template <class Real>
struct MuonStep {
    const Wide<Real>* matrices;
    int rows, columns;
    const Real* x;
    Real* p;
    Real rate, keep;  // keep: 1 - rate decay
    MDAPY_HD void operator()(std::int64_t t) const {
        const Wide<Real>& m = matrices[t / rows];
        const int r = static_cast<int>(t % rows);
        if (r >= m.rows) return;
        for (int c = 0; c < m.columns; ++c) {
            Real& to = p[m.at(r, c)];
            to = keep * to - rate * m.scale * x[t * columns + c];
        }
    }
};

template <class Real>
struct AdamStep {
    const Real* g;
    Real *first, *second, *highest, *p;
    std::int64_t from;
    Real rate, root_scale;  // the rate over 1 - 0.9^t, 1 / sqrt(1 - 0.999^t)
    MDAPY_HD void operator()(std::int64_t t) const {
        const std::int64_t i = from + t;
        first[i] += Real(0.1) * (g[i] - first[i]);
        second[i] = Real(0.999) * second[i] + Real(0.001) * g[i] * g[i];
        if (!(highest[i] >= second[i])) highest[i] = second[i];
        p[i] -= rate * first[i] / (root(highest[i]) * root_scale + Real(1e-8));
    }
};

template <class Real, class Backend>
class Optimizer {
public:
    // The matrices by Muon, those given together in products of their own and
    // the single ones in one; the ranges by AdamW.
    Optimizer(Backend& on, std::int64_t size, const std::vector<Matrices>& matrices, std::vector<Range> rest)
        : on_(on), size_(size), rest_(std::move(rest)) {
        std::vector<Wide<Real>> all;
        const auto add = [&](const Matrices& m) {
            const int few = std::min(m.rows, m.columns), many = std::max(m.rows, m.columns);
            Bundle& b = bundles_.back();
            b.rows = std::max(b.rows, few);
            b.columns = std::max(b.columns, many);
            b.count += m.count;
            for (int k = 0; k < m.count; ++k) {
                all.push_back({m.offset + std::int64_t(k) * m.rows * m.columns, few, many, m.rows > m.columns,
                               static_cast<Real>(0.2 * std::sqrt(static_cast<double>(many)))});
            }
        };
        bundles_.push_back({0, 0, 0, 0});
        for (const Matrices& m : matrices) {
            if (m.count == 1) add(m);
        }
        for (const Matrices& m : matrices) {
            if (m.count == 1) continue;
            bundles_.push_back({static_cast<std::int64_t>(all.size()), 0, 0, 0});
            add(m);
        }
        std::int64_t wide = 1, square = 1, rows = (size + kSquareBlock - 1) / kSquareBlock;
        for (const Bundle& b : bundles_) {
            wide = std::max(wide, std::int64_t(b.count) * b.rows * b.columns);
            square = std::max(square, std::int64_t(b.count) * b.rows * b.rows);
            rows = std::max(rows, std::int64_t(b.count) * b.rows);
        }
        matrices_ = take<Wide<Real>>(static_cast<std::int64_t>(all.size()));
        on_.upload(matrices_, all.data(), static_cast<std::int64_t>(all.size()));
        for (Real*& x : state_) {
            x = take<Real>(size);
            on_.fill_zero(x, size);
        }
        squares_ = take<double>(rows);
        x_ = take<Real>(wide);
        next_ = take<Real>(wide);
        s_ = take<Real>(square);
        square_ = take<Real>(square);
        on_.wait();
    }

    // The momentum of the matrices and the first moment of the rest, the second
    // moment, its largest value so far.
    static constexpr int kStates = 3;
    Real* state(int k) { return state_[k]; }
    std::int64_t steps = 0;

    // changes p, and g where its norm is too large; that norm
    double step(Real* p, Real* g, double rate, double decay) {
        const std::int64_t blocks = (size_ + kSquareBlock - 1) / kSquareBlock;
        on_.each(blocks, SquareSums<Real>{g, size_, squares_});
        std::vector<double> sums(static_cast<std::size_t>(blocks));
        on_.download(squares_, sums.data(), blocks);
        double norm = 0;
        for (const double x : sums) norm += x;
        norm = std::sqrt(norm);
        const double factor = kLargestNorm / (norm + 1e-6);
        if (!(factor >= 1.0)) on_.each(size_, Scale<Real>{g, static_cast<Real>(factor)});
        ++steps;
        for (const Bundle& b : bundles_) muon(b, p, g, rate, decay);
        const double t = static_cast<double>(steps);
        const Real first = static_cast<Real>(rate / (1.0 - std::pow(0.9, t)));
        const Real second = static_cast<Real>(1.0 / std::sqrt(1.0 - std::pow(0.999, t)));
        for (const Range& r : rest_) {
            on_.each(r.last - r.first,
                     AdamStep<Real>{g, state_[0], state_[1], state_[2], p, r.first, first, second});
        }
        return norm;
    }

private:
    struct Bundle {
        std::int64_t first;  // matrix
        int count, rows, columns;
    };

    template <class T>
    T* take(std::int64_t n) {
        memory_.emplace_back();
        memory_.back().reserve(static_cast<std::size_t>(std::max<std::int64_t>(n, 1)) * sizeof(T));
        return static_cast<T*>(memory_.back().address());
    }

    void muon(const Bundle& b, Real* p, const Real* g, double rate, double decay) {
        const Wide<Real>* mine = matrices_ + b.first;
        const int m = b.rows, n = b.columns;
        const std::int64_t rows = std::int64_t(b.count) * m, wide = std::int64_t(m) * n, square = std::int64_t(m) * m;
        on_.each(rows, MuonUpdate<Real>{mine, m, n, g, state_[0], x_, squares_});
        on_.each(rows, Normalize<Real>{m, n, squares_, x_});
        for (int k = 0; k < kOrthogonalSteps; ++k) {
            on_.multiply_each(b.count, wide, wide, square, false, true, m, m, n, x_, n, x_, n, s_, m, false);
            on_.multiply_each(b.count, square, square, square, false, false, m, m, m, s_, m, s_, m, square_, m,
                              false);
            on_.each(b.count * square, NewtonSchulz<Real>{m, s_, square_});
            on_.multiply_each(b.count, square, wide, wide, false, false, m, n, m, square_, m, x_, n, next_, n,
                              false);
            std::swap(x_, next_);
        }
        on_.each(rows, MuonStep<Real>{mine, m, n, x_, p, static_cast<Real>(rate),
                                      static_cast<Real>(1.0 - rate * decay)});
    }

    Backend& on_;
    std::int64_t size_;
    std::vector<Range> rest_;
    std::vector<Bundle> bundles_;
    std::vector<typename Backend::Memory> memory_;
    Wide<Real>* matrices_ = nullptr;
    Real* state_[kStates] = {};
    double* squares_ = nullptr;
    Real *x_ = nullptr, *next_ = nullptr, *s_ = nullptr, *square_ = nullptr;
};

}  // namespace mdapy::calculators::training
