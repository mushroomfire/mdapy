// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "calculators/mirap_gradient.h"

#include <cstddef>
#include <limits>

namespace mdapy::calculators::training {
namespace {

// Plain loops on one thread.
struct Processor {
    static constexpr std::size_t kScratch = std::numeric_limits<std::size_t>::max();
    static constexpr bool kParallel = false;
    class Memory {
    public:
        void reserve(std::size_t bytes) {
            const std::size_t size = (bytes + sizeof(std::max_align_t) - 1) / sizeof(std::max_align_t);
            if (size > size_) {
                data_ = std::make_unique<std::max_align_t[]>(size);
                size_ = size;
            }
        }
        void* address() { return data_.get(); }

    private:
        std::unique_ptr<std::max_align_t[]> data_;
        std::size_t size_ = 0;
    };

    template <class T>
    void upload(T* p, const T* from, std::int64_t n) {
        if (n > 0) std::copy_n(from, n, p);
    }
    template <class T>
    void download(const T* p, T* to, std::int64_t n) {
        if (n > 0) std::copy_n(p, n, to);
    }
    template <class T>
    void fill_zero(T* p, std::int64_t n) {
        for (std::int64_t i = 0; i < n; ++i) p[i] = T(0);
    }
    void wait() {}

    template <class F>
    void each(std::int64_t n, const F& f) {
        for (std::int64_t i = 0; i < n; ++i) f(i);
    }
    template <class Real, class F>
    void teams(std::int64_t n, int scratch, const F& f) {
        std::vector<Real> numbers(static_cast<std::size_t>(scratch));
        for (std::int64_t i = 0; i < n; ++i) f(i, Team<Real>{0, 1, numbers.data()});
    }

    template <class T>
    void multiply(bool ta, bool tb, std::int64_t rows, std::int64_t columns, std::int64_t depth, const T* a,
                  std::int64_t a_row, const T* b, std::int64_t b_row, T* c, std::int64_t c_row, bool add) {
        for (std::int64_t i = 0; i < rows; ++i) {
            if (!add) fill_zero(c + i * c_row, columns);
            for (std::int64_t k = 0; k < depth; ++k) {
                const T x = ta ? a[k * a_row + i] : a[i * a_row + k];
                if (x == T(0)) continue;
                for (std::int64_t j = 0; j < columns; ++j) {
                    c[i * c_row + j] += x * (tb ? b[j * b_row + k] : b[k * b_row + j]);
                }
            }
        }
    }
    template <class T>
    void multiply_each(std::int64_t count, std::int64_t a_step, std::int64_t b_step, std::int64_t c_step, bool ta,
                       bool tb, std::int64_t rows, std::int64_t columns, std::int64_t depth, const T* a,
                       std::int64_t a_row, const T* b, std::int64_t b_row, T* c, std::int64_t c_row, bool add) {
        for (std::int64_t k = 0; k < count; ++k) {
            multiply(ta, tb, rows, columns, depth, a + k * a_step, a_row, b + k * b_step, b_row, c + k * c_step,
                     c_row, add);
        }
    }
    template <class Real>
    std::unique_ptr<EquivariantTraining<Real>> equivariant(const Architecture&, const Layout&) {
        throw std::invalid_argument("the training of MIRAP-X runs on a GPU alone");
    }
};

}  // namespace

std::unique_ptr<Session> mirap_session(const Architecture& a, bool single) {
    if (single) return std::make_unique<Gradient<float, Processor>>(a);
    return std::make_unique<Gradient<double, Processor>>(a);
}

}  // namespace mdapy::calculators::training
