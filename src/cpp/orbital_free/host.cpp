// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The orbital-free DFT of dft/orbital_free on the processor: the same loops
// and minimizer as on the GPU, on the thread pool. Sums go by chunks of a
// fixed size, so that they do not depend on the number of threads.

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

#include "core/parallel.h"
#include "dft/orbital_free/orbital_free.h"
#include "dft/orbital_free/solver.h"
#include "orbital_free/box_fft.h"
#include "orbital_free/host.h"

namespace mdapy::orbital_free {

namespace {

namespace of = mdapy::dft::orbital_free;

constexpr std::int64_t kChunk = 4096;

class Host {
public:
    // memory with the few calls of the GPU's that the solver makes
    template <class T>
    class Array {
    public:
        void resize(std::size_t size) {
            if (size == values_.size()) return;
            values_ = std::vector<T>(size);
        }
        void reserve(std::size_t size) {
            if (size > values_.size()) resize(size);
        }
        void assign(const T* from, std::size_t count) {
            reserve(count);
            if (count > 0) std::memcpy(values_.data(), from, count * sizeof(T));
        }
        void download(T* to, std::size_t count) const {
            if (count > values_.size()) throw std::out_of_range("a copy beyond the array");
            if (count > 0) std::memcpy(to, values_.data(), count * sizeof(T));
        }
        T* data() { return values_.data(); }
        const T* data() const { return values_.data(); }
        std::size_t size() const { return values_.size(); }

    private:
        std::vector<T> values_;
    };

    using Fft = HostFft;

    template <class Step>
    void run(std::size_t count, const Step& step) {
        parallel_for(static_cast<std::int64_t>(count), grain<Step>(), [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t i = begin; i < end; ++i) step(static_cast<std::size_t>(i), nullptr);
        });
    }

    template <int Width, class Step>
    std::array<double, Width> sum(std::size_t count, const Step& step) {
        using Sums = std::array<double, Width>;
        return parallel_reduce(
            static_cast<std::int64_t>(count), grain<Step>(), Sums{},
            [&](std::int64_t begin, std::int64_t end) {
                Sums local{};
                for (std::int64_t i = begin; i < end; ++i) step(static_cast<std::size_t>(i), local.data());
                return local;
            },
            [](Sums a, const Sums& b) {
                for (std::size_t d = 0; d < static_cast<std::size_t>(Width); ++d) a[d] += b[d];
                return a;
            });
    }

    std::array<double, 2> extremes(const double* x, std::size_t count) {
        using Pair = std::array<double, 2>;
        return parallel_reduce(
            static_cast<std::int64_t>(count), kChunk, Pair{1e300, 0.0},
            [&](std::int64_t begin, std::int64_t end) {
                Pair p{1e300, 0.0};
                for (std::int64_t i = begin; i < end; ++i) {
                    p[0] = std::min(p[0], x[i] * x[i]);
                    p[1] = std::max(p[1], x[i] * x[i]);
                }
                return p;
            },
            [](const Pair& a, const Pair& b) { return Pair{std::min(a[0], b[0]), std::max(a[1], b[1])}; });
    }

private:
    // the loops over atoms are long
    template <class Step>
    static constexpr std::int64_t grain() {
        return std::is_same_v<Step, of::Spread> || std::is_same_v<Step, of::Gather> || std::is_same_v<Step, of::Pairs>
                   ? 16
                   : kChunk;
    }
};

}  // namespace

std::unique_ptr<of::OrbitalFree> make_host(const of::Options& options, const std::vector<of::Species>& species) {
    return std::make_unique<of::Solver<Host>>(options, species);
}

}  // namespace mdapy::orbital_free
