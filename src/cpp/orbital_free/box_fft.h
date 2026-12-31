// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Fourier transforms of a real box of n1 x n2 x n3 points on the processor,
// the third index the fastest, to its n1 x n2 x (n3 / 2 + 1) components and
// back, as pairs (real, imaginary), unnormalized, exp(-i ...) forward: the
// conventions of dft/fft/box_fft.h, the transform on the GPU. The third and
// the second axis go plane by plane, then the first; two real lines are one
// complex line.

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <vector>

#include "analysis/fourier_lines.h"
#include "core/parallel.h"

namespace mdapy::orbital_free {

class HostFft {
public:
    explicit HostFft(const std::array<int, 3>& grid)
        : n1_(static_cast<std::size_t>(grid[0])), n2_(static_cast<std::size_t>(grid[1])),
          n3_(static_cast<std::size_t>(grid[2])), half_(n3_ / 2 + 1), x_(grid[0]), y_(grid[1]), z_(grid[2]) {}

    int count() const { return count_; }

    void forward(const double* values, double* spectrum) {
        ++count_;
        parallel_for(static_cast<std::int64_t>(n1_), 1, [&](std::int64_t begin, std::int64_t end) {
            Work work(std::max(y_.block(), z_.block()));
            for (std::int64_t i = begin; i < end; ++i) {
                const double* const from = values + static_cast<std::size_t>(i) * n2_ * n3_;
                double* const to = spectrum + static_cast<std::size_t>(i) * n2_ * half_ * 2;
                for (std::size_t line = 0; line < n2_; line += 2 * W) split(from, to, line, work);
                strided(to, half_, half_, y_, false, work);
            }
        });
        first_axis(spectrum, false);
    }

    // the spectrum is overwritten; the imaginary parts of what is its own
    // opposite are left out
    void inverse(double* spectrum, double* values) {
        ++count_;
        first_axis(spectrum, true);
        parallel_for(static_cast<std::int64_t>(n1_), 1, [&](std::int64_t begin, std::int64_t end) {
            Work work(std::max(y_.block(), z_.block()));
            for (std::int64_t i = begin; i < end; ++i) {
                double* const from = spectrum + static_cast<std::size_t>(i) * n2_ * half_ * 2;
                double* const to = values + static_cast<std::size_t>(i) * n2_ * n3_;
                strided(from, half_, half_, y_, true, work);
                for (std::size_t line = 0; line < n2_; line += 2 * W) join(from, to, line, work);
            }
        });
    }

private:
    using Lines = analysis::Lines<double>;
    static constexpr std::size_t W = Lines::kLanes;

    struct Work {
        explicit Work(std::size_t size) : data(size), other(size) {}
        std::vector<double> data, other;
    };

    // the lines line ... line + 2 W - 1 of a plane along the third axis: the
    // even ones the real parts of W complex lines, the odd ones the imaginary
    void split(const double* from, double* to, std::size_t line, Work& work) const {
        double* const a = work.data.data();
        for (std::size_t l = 0; l < W; ++l) {
            const std::size_t even = line + 2 * l, odd = even + 1;
            for (std::size_t j = 0; j < n3_; ++j) {
                a[2 * W * j + l] = even < n2_ ? from[even * n3_ + j] : 0.0;
                a[2 * W * j + W + l] = odd < n2_ ? from[odd * n3_ + j] : 0.0;
            }
        }
        z_.transform(a, work.other.data(), false);
        for (std::size_t l = 0; l < W; ++l) {
            const std::size_t even = line + 2 * l, odd = even + 1;
            if (even >= n2_) break;
            for (std::size_t k = 0; k < half_; ++k) {
                const double *p = a + 2 * W * k + l, *q = a + 2 * W * ((n3_ - k) % n3_) + l;
                double* out = to + (even * half_ + k) * 2;
                out[0] = 0.5 * (p[0] + q[0]);
                out[1] = 0.5 * (p[W] - q[W]);
                if (odd >= n2_) continue;
                out = to + (odd * half_ + k) * 2;
                out[0] = 0.5 * (p[W] + q[W]);
                out[1] = 0.5 * (q[0] - p[0]);
            }
        }
    }

    void join(const double* from, double* to, std::size_t line, Work& work) const {
        double* const a = work.data.data();
        std::fill(work.data.begin(), work.data.end(), 0.0);
        for (std::size_t l = 0; l < W; ++l) {
            const std::size_t even = line + 2 * l, odd = even + 1;
            if (even >= n2_) break;
            for (std::size_t k = 0; k < half_; ++k) {
                const bool own = k == 0 || 2 * k == n3_;
                const double* const u = from + (even * half_ + k) * 2;
                const double zero[2] = {0.0, 0.0};
                const double* const v = odd < n2_ ? from + (odd * half_ + k) * 2 : zero;
                const double ui = own ? 0.0 : u[1], vi = own ? 0.0 : v[1];
                a[2 * W * k + l] = u[0] - vi;
                a[2 * W * k + W + l] = ui + v[0];
                if (own) continue;
                a[2 * W * (n3_ - k) + l] = u[0] + vi;
                a[2 * W * (n3_ - k) + W + l] = v[0] - ui;
            }
        }
        z_.transform(a, work.other.data(), true);
        for (std::size_t l = 0; l < W; ++l) {
            const std::size_t even = line + 2 * l, odd = even + 1;
            for (std::size_t j = 0; j < n3_; ++j) {
                if (even < n2_) to[even * n3_ + j] = a[2 * W * j + l];
                if (odd < n2_) to[odd * n3_ + j] = a[2 * W * j + W + l];
            }
        }
    }

    // count lines side by side, stride numbers from a point to the next
    static void strided(double* data, std::size_t count, std::size_t stride, const Lines& plan, bool inverse,
                        Work& work) {
        double* const a = work.data.data();
        const auto n = static_cast<std::size_t>(plan.size());
        for (std::size_t c = 0; c < count; c += W) {
            const std::size_t lanes = std::min(W, count - c);
            for (std::size_t j = 0; j < n; ++j) {
                const double* const from = data + (j * stride + c) * 2;
                double* const to = a + 2 * W * j;
                for (std::size_t l = 0; l < lanes; ++l) {
                    to[l] = from[2 * l];
                    to[W + l] = from[2 * l + 1];
                }
                for (std::size_t l = lanes; l < W; ++l) to[l] = to[W + l] = 0.0;
            }
            plan.transform(a, work.other.data(), inverse);
            for (std::size_t j = 0; j < n; ++j) {
                const double* const from = a + 2 * W * j;
                double* const to = data + (j * stride + c) * 2;
                for (std::size_t l = 0; l < lanes; ++l) {
                    to[2 * l] = from[l];
                    to[2 * l + 1] = from[W + l];
                }
            }
        }
    }

    void first_axis(double* spectrum, bool inverse) const {
        parallel_for(static_cast<std::int64_t>(n2_), 1, [&](std::int64_t begin, std::int64_t end) {
            Work work(x_.block());
            for (std::int64_t j = begin; j < end; ++j)
                strided(spectrum + static_cast<std::size_t>(j) * half_ * 2, half_, n2_ * half_, x_, inverse, work);
        });
    }

    std::size_t n1_, n2_, n3_, half_;
    Lines x_, y_, z_;
    int count_ = 0;
};

}  // namespace mdapy::orbital_free
