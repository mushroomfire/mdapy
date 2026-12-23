// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "calculators/mirap_gradient.h"

namespace mdapy::calculators::training {
namespace {

// Plain loops on one thread.
struct Processor {
    template <class T>
    using Array = std::vector<T>;

    template <class T>
    std::vector<T> make(std::int64_t n) {
        return std::vector<T>(static_cast<std::size_t>(n));
    }
    template <class T>
    std::vector<T> upload(const T* from, std::int64_t n) {
        return std::vector<T>(from, from + n);
    }
    void fill_zero(double* p, std::int64_t n) { std::fill(p, p + n, 0.0); }
    void download(const double* p, double* to, std::int64_t n) { std::copy(p, p + n, to); }

    template <class F>
    void each(std::int64_t n, const F& f) {
        for (std::int64_t i = 0; i < n; ++i) f(i);
    }

    void multiply(bool ta, bool tb, std::int64_t rows, std::int64_t columns, std::int64_t depth,
                  const double* a, std::int64_t a_row, const double* b, std::int64_t b_row, double* c,
                  std::int64_t c_row) {
        for (std::int64_t i = 0; i < rows; ++i) {
            for (std::int64_t k = 0; k < depth; ++k) {
                const double x = ta ? a[k * a_row + i] : a[i * a_row + k];
                if (x == 0.0) continue;
                for (std::int64_t j = 0; j < columns; ++j) {
                    c[i * c_row + j] += x * (tb ? b[j * b_row + k] : b[k * b_row + j]);
                }
            }
        }
    }
};

}  // namespace

Outcome mirap_gradient(const Architecture& a, const Numbers& numbers, const Batch& batch) {
    Processor processor;
    return Gradient<double, Processor>(processor, a, numbers, batch).run();
}

}  // namespace mdapy::calculators::training
