// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "monte_carlo/spins.h"

#include <algorithm>
#include <array>

#include "core/parallel.h"

namespace mdapy::monte_carlo {

namespace {

constexpr std::int64_t kGrain = 128;  // spins of a chunk, some tens of microseconds

template <class T>
std::vector<T> kept(const T* data, std::int64_t count) {
    return data == nullptr ? std::vector<T>() : std::vector<T>(data, data + count);
}

template <std::size_t N>
std::array<std::int64_t, N> sum_of(const std::array<std::int64_t, N>& a,
                                   const std::array<std::int64_t, N>& b) {
    std::array<std::int64_t, N> out = a;
    for (std::size_t k = 0; k < N; ++k) {
        out[k] += b[k];
    }
    return out;
}

}  // namespace

int color_spins(std::int64_t n, const std::int64_t* offsets, const index_t* neighbors,
                const std::int64_t* order, std::int32_t* colors) {
    std::fill(colors, colors + n, -1);
    std::vector<std::int64_t> seen;  // by color, the last spin that found it taken
    for (std::int64_t k = 0; k < n; ++k) {
        const std::int64_t i = order[k];
        for (std::int64_t p = offsets[i]; p < offsets[i + 1]; ++p) {
            const std::int32_t c = colors[neighbors[p]];
            if (c >= 0) {
                seen[static_cast<std::size_t>(c)] = i;
            }
        }
        const auto at = std::find_if(seen.begin(), seen.end(),
                                     [i](std::int64_t last) { return last != i; });
        colors[i] = static_cast<std::int32_t>(at - seen.begin());
        if (at == seen.end()) {
            seen.push_back(-1);
        }
    }
    return static_cast<int>(seen.size());
}

SpinChain::SpinChain(const SpinSample& s) : colors_(s.colors), groups_(s.group_count), seed_(s.seed) {
    const std::int64_t n = colors_.back(), pairs = s.offsets[n];
    offsets_ = kept(s.offsets, n + 1);
    neighbors_ = kept(s.neighbors, pairs);
    couplings_ = kept(s.couplings, pairs);
    kinds_ = kept(s.kinds, pairs);
    table_ = kept(s.table, 9 * s.rows);
    fields_ = kept(s.fields, 3 * n);
    anisotropy_ = kept(s.anisotropy, n);
    axes_ = kept(s.axes, 3 * n);
    sizes_ = kept(s.sizes, n);
    group_ = kept(s.groups, n);
    ids_ = kept(s.ids, n);
    spins_ = kept(s.spins, 3 * n);
}

SpinView SpinChain::view() const {
    return {.n = size(),
            .bonds = {.offsets = offsets_.data(),
                      .neighbors = neighbors_.data(),
                      .couplings = couplings_.data(),
                      .kinds = kinds_.empty() ? nullptr : kinds_.data(),
                      .table = table_.data()},
            .fields = fields_.data(),
            .anisotropy = anisotropy_.empty() ? nullptr : anisotropy_.data(),
            .axes = axes_.data(),
            .ids = ids_.data()};
}

template <int Move>
void SpinChain::pass(const SpinSweep& sweep, std::uint64_t number, std::uint64_t pass,
                     std::int64_t* counts) {
    using Counts = std::array<std::int64_t, 2 * kSpinMoves>;
    const SpinView s = view();
    for (std::size_t c = 0; c + 1 < colors_.size(); ++c) {
        const std::int64_t start = colors_[c];
        const Counts tried = parallel_reduce(
            colors_[c + 1] - start, kGrain, Counts{},
            [&](std::int64_t begin, std::int64_t end) {
                Counts made{};
                for (std::int64_t i = start + begin; i < start + end; ++i) {
                    const int done = move_spin<Move>(s, i, sweep.beta, sweep.width, seed_, number,
                                                     pass, spins_.data());
                    if (done >= 0) {
                        made[static_cast<std::size_t>(done)] += 1;
                    }
                }
                return made;
            },
            sum_of<2 * kSpinMoves>);
        for (std::size_t k = 0; k < kSpinMoves; ++k) {
            counts[2 * k] += tried[2 * k] + tried[2 * k + 1];
            counts[2 * k + 1] += tried[2 * k + 1];
        }
    }
}

void SpinChain::run(std::int64_t sweeps, std::int64_t first, const SpinSweep& sweep,
                    std::int64_t* counts) {
    for (std::int64_t t = first; t < first + sweeps; ++t) {
        const auto number = static_cast<std::uint64_t>(t);
        pass<kHeatBath>(sweep, number, 0, counts);
        int passes = 1;
        for (; passes <= sweep.over_relaxation; ++passes) {
            pass<kOverRelaxation>(sweep, number, static_cast<std::uint64_t>(passes), counts);
        }
        if (!anisotropy_.empty()) {
            pass<kCone>(sweep, number, static_cast<std::uint64_t>(passes), counts);
        }
    }
}

void SpinChain::hold(std::int64_t sweeps, std::int64_t first, const PairSweep& sweep,
                     std::int64_t* counts) {
    using Counts = std::array<std::int64_t, 2>;
    const SpinView s = view();
    const auto colors = static_cast<std::int64_t>(colors_.size()) - 1;
    for (std::int64_t t = first; t < first + sweeps; ++t) {
        const auto number = static_cast<std::uint64_t>(t);
        for (std::int64_t c = 0; c < pair_passes(colors, sweep.rounds); ++c) {
            const PairPass pass = pair_pass(colors_.data(), colors, seed_, number, c);
            const Counts tried = parallel_reduce(
                pass.pairs(), kGrain / 2, Counts{},
                [&](std::int64_t begin, std::int64_t end) {
                    Counts made{};
                    for (std::int64_t k = begin; k < end; ++k) {
                        const int done =
                            move_pair(s, sizes_.data(), pass, k, sweep.beta, sweep.width, seed_,
                                      number, static_cast<std::uint64_t>(c), spins_.data());
                        if (done >= 0) {
                            made[static_cast<std::size_t>(done)] += 1;
                        }
                    }
                    return made;
                },
                sum_of<2>);
            counts[0] += tried[0] + tried[1];
            counts[1] += tried[1];
        }
    }
}

void SpinChain::measure(double* out) const {
    const SpinView s = view();
    const auto width = static_cast<std::size_t>(measures());
    const std::vector<double> sums = parallel_reduce(
        size(), 4 * kGrain, std::vector<double>(width, 0.0),
        [&](std::int64_t begin, std::int64_t end) {
            std::vector<double> part(width, 0.0);
            for (std::int64_t i = begin; i < end; ++i) {
                double torque[3];
                part[0] += spin_energy(s, spins_.data(), i, torque);
                const auto at = static_cast<std::size_t>(i);
                const std::size_t group = 4 + 3 * static_cast<std::size_t>(group_[at]);
                for (std::size_t a = 0; a < 3; ++a) {
                    part[1 + a] += torque[a];
                    part[group + a] += sizes_[at] * spins_[3 * at + a];
                }
            }
            return part;
        },
        [](std::vector<double> a, const std::vector<double>& b) {
            for (std::size_t k = 0; k < a.size(); ++k) {
                a[k] += b[k];
            }
            return a;
        });
    std::copy(sums.begin(), sums.end(), out);
}

void SpinChain::spins(double* out) const { std::copy(spins_.begin(), spins_.end(), out); }

}  // namespace mdapy::monte_carlo
