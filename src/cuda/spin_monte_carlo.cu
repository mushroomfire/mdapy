// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The passes of monte_carlo/spins.cpp on the device. The bonds are stored by their
// number within a spin, so that the threads of a block read side by side. Counting the
// moves accepted is left out where every move is.

#include "cuda/spin_monte_carlo.h"

#include <algorithm>
#include <cstddef>
#include <vector>

#include "cuda/device.cuh"

namespace mdapy::cuda {

namespace {

using monte_carlo::kSpinMoves;
using monte_carlo::SpinView;
using Count = unsigned long long;

// Adds the lanes of a group for which yes holds to count; every lane comes here.
__device__ __forceinline__ void count_lanes(bool yes, Count* count) {
    const unsigned lanes = MDAPY_BALLOT(yes);
    if (threadIdx.x % kLanes == 0 && lanes != 0) {
        atomicAdd(count, static_cast<Count>(__popc(lanes)));
    }
}

// One move of each of count spins from first, those of a color.
template <int Move>
__global__ void spin_kernel(const std::int64_t first, const std::int64_t count, const SpinView s,
                            const double beta, const double width, const std::uint64_t seed,
                            const std::uint64_t sweep, const std::uint64_t pass,
                            double* __restrict__ spins, Count* __restrict__ counts) {
    const std::int64_t k = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int made = -1;
    if (k < count) {
        made = monte_carlo::move_spin<Move>(s, first + k, beta, width, seed, sweep, pass, spins);
    }
    if (s.anisotropy != nullptr) {  // else the host knows
        count_lanes(made == 2 * Move, counts + 2 * Move);
        count_lanes(made == 2 * Move + 1, counts + 2 * Move + 1);
        if (Move == monte_carlo::kCone) {
            count_lanes(made == 2 * monte_carlo::kMirror, counts + 2 * monte_carlo::kMirror);
            count_lanes(made == 2 * monte_carlo::kMirror + 1,
                        counts + 2 * monte_carlo::kMirror + 1);
        }
    }
}

// The pairs of a pass that leave the moment across z (monte_carlo/spin_pairs.h).
__global__ void pair_kernel(const monte_carlo::PairPass pass, const SpinView s,
                            const double* __restrict__ sizes, const double beta, const double width,
                            const std::uint64_t seed, const std::uint64_t sweep,
                            const std::uint64_t number, double* __restrict__ spins,
                            Count* __restrict__ counts) {
    const std::int64_t k = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int made = -1;
    if (k < pass.pairs()) {
        made = monte_carlo::move_pair(s, sizes, pass, k, beta, width, seed, sweep, number, spins);
    }
    count_lanes(made == 0, counts);
    count_lanes(made == 1, counts + 1);
}

// The energy and the torque of each spin, four columns.
__global__ void energy_kernel(const SpinView s, const double* __restrict__ spins,
                              double* __restrict__ out) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= s.n) return;
    double torque[3];
    out[i] = monte_carlo::spin_energy(s, spins, i, torque);
    for (int a = 0; a < 3; ++a) {
        out[(1 + a) * s.n + i] = torque[a];
    }
}

// The moment of each spin of a group, three columns.
__global__ void moment_kernel(const std::int64_t n, const std::int32_t group,
                              const std::int32_t* __restrict__ groups,
                              const double* __restrict__ sizes, const double* __restrict__ spins,
                              double* __restrict__ out) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double size = groups[i] == group ? sizes[i] : 0.0;
    for (int a = 0; a < 3; ++a) {
        out[a * n + i] = size * spins[3 * i + a];
    }
}

}  // namespace

struct SpinChain::Memory {
    std::vector<std::int64_t> colors;
    std::uint64_t seed;
    int groups;
    SpinView view;
    Buffer<std::int32_t> counts, kinds, group;
    Buffer<index_t> neighbors;
    Buffer<std::int64_t> ids;
    Buffer<double> couplings, table, fields, anisotropy, axes, sizes, spins;
    mutable Buffer<double> columns;
    Buffer<Count> moves;

    template <int Move>
    void pass(const monte_carlo::SpinSweep& sweep, std::uint64_t number, std::uint64_t pass) {
        for (std::size_t c = 0; c + 1 < colors.size(); ++c) {
            const std::int64_t count = colors[c + 1] - colors[c];
            spin_kernel<Move><<<blocks(count), kBlock>>>(colors[c], count, view, sweep.beta,
                                                         sweep.width, seed, number, pass,
                                                         spins.data(), moves.data());
            MDAPY_LAUNCHED();
        }
    }
};

SpinChain::SpinChain(const monte_carlo::SpinSample& s) : memory_(std::make_unique<Memory>()) {
    Memory& m = *memory_;
    m.colors = s.colors;
    m.seed = s.seed;
    m.groups = s.group_count;
    const std::int64_t n = m.colors.back();
    const auto count = static_cast<std::size_t>(n);
    std::vector<std::int32_t> rows(count);
    for (std::int64_t i = 0; i < n; ++i) {
        rows[static_cast<std::size_t>(i)] =
            static_cast<std::int32_t>(s.offsets[i + 1] - s.offsets[i]);
    }
    const auto most = static_cast<std::size_t>(*std::max_element(rows.begin(), rows.end()));
    // the rows side by side; what lies beyond the end of one is not read
    const auto sideways = [&](const auto* data, auto& buffer) {
        std::vector<std::decay_t<decltype(*data)>> wide(most * count);
        for (std::size_t i = 0; i < count; ++i) {
            for (std::size_t p = 0; p < static_cast<std::size_t>(rows[i]); ++p) {
                wide[p * count + i] = data[static_cast<std::size_t>(s.offsets[i]) + p];
            }
        }
        buffer.upload(wide.data(), wide.size());
    };
    m.counts.upload(rows.data(), count);
    sideways(s.neighbors, m.neighbors);
    sideways(s.couplings, m.couplings);
    if (s.kinds != nullptr) {
        sideways(s.kinds, m.kinds);
    }
    m.table.upload(s.table, 9 * static_cast<std::size_t>(s.rows));
    m.fields.upload(s.fields, 3 * count);
    if (s.anisotropy != nullptr) {
        m.anisotropy.upload(s.anisotropy, count);
    }
    m.axes.upload(s.axes, 3 * count);
    m.sizes.upload(s.sizes, count);
    m.group.upload(s.groups, count);
    m.ids.upload(s.ids, count);
    m.spins.upload(s.spins, 3 * count);
    m.moves.resize(2 * kSpinMoves);
    m.view = {.n = n,
              .bonds = {.stride = n,
                        .counts = m.counts.data(),
                        .neighbors = m.neighbors.data(),
                        .couplings = m.couplings.data(),
                        .kinds = m.kinds.data(),
                        .table = m.table.data()},
              .fields = m.fields.data(),
              .anisotropy = m.anisotropy.data(),
              .axes = m.axes.data(),
              .ids = m.ids.data()};
}

SpinChain::~SpinChain() = default;

std::int64_t SpinChain::size() const { return memory_->colors.back(); }

int SpinChain::measures() const { return 4 + 3 * memory_->groups; }

void SpinChain::run(std::int64_t sweeps, std::int64_t first, const monte_carlo::SpinSweep& sweep,
                    std::int64_t* counts) {
    Memory& m = *memory_;
    const bool held = m.anisotropy.size() > 0;
    m.moves.zero();
    for (std::int64_t t = first; t < first + sweeps; ++t) {
        const auto number = static_cast<std::uint64_t>(t);
        m.pass<monte_carlo::kHeatBath>(sweep, number, 0);
        int passes = 1;
        for (; passes <= sweep.over_relaxation; ++passes) {
            m.pass<monte_carlo::kOverRelaxation>(sweep, number, static_cast<std::uint64_t>(passes));
        }
        if (held) {
            m.pass<monte_carlo::kCone>(sweep, number, static_cast<std::uint64_t>(passes));
        }
    }
    if (!held) {
        // all accepted, but for a turn about no field at all, which changes nothing
        const int kinds[2] = {monte_carlo::kHeatBath, monte_carlo::kOverRelaxation};
        const std::int64_t each[2] = {1, sweep.over_relaxation};
        for (int k = 0; k < 2; ++k) {
            counts[2 * kinds[k]] += sweeps * size() * each[k];
            counts[2 * kinds[k] + 1] += sweeps * size() * each[k];
        }
        MDAPY_CUDA(cudaStreamSynchronize(nullptr));
        return;
    }
    Count made[2 * kSpinMoves];
    m.moves.download(made, 2 * kSpinMoves);
    for (int k = 0; k < kSpinMoves; ++k) {
        counts[2 * k] += static_cast<std::int64_t>(made[2 * k] + made[2 * k + 1]);
        counts[2 * k + 1] += static_cast<std::int64_t>(made[2 * k + 1]);
    }
}

void SpinChain::hold(std::int64_t sweeps, std::int64_t first, const monte_carlo::PairSweep& sweep,
                     std::int64_t* counts) {
    Memory& m = *memory_;
    const auto colors = static_cast<std::int64_t>(m.colors.size()) - 1;
    m.moves.zero();
    for (std::int64_t t = first; t < first + sweeps; ++t) {
        const auto number = static_cast<std::uint64_t>(t);
        for (std::int64_t c = 0; c < monte_carlo::pair_passes(colors, sweep.rounds); ++c) {
            const monte_carlo::PairPass pass =
                monte_carlo::pair_pass(m.colors.data(), colors, m.seed, number, c);
            if (pass.pairs() == 0) continue;
            pair_kernel<<<blocks(pass.pairs()), kBlock>>>(
                pass, m.view, m.sizes.data(), sweep.beta, sweep.width, m.seed, number,
                static_cast<std::uint64_t>(c), m.spins.data(), m.moves.data());
            MDAPY_LAUNCHED();
        }
    }
    Count made[2];
    m.moves.download(made, 2);
    counts[0] += static_cast<std::int64_t>(made[0] + made[1]);
    counts[1] += static_cast<std::int64_t>(made[1]);
}

void SpinChain::measure(double* out) const {
    const Memory& m = *memory_;
    const std::int64_t n = size();
    m.columns.resize(4 * static_cast<std::size_t>(n));
    energy_kernel<<<blocks(n), kBlock>>>(m.view, m.spins.data(), m.columns.data());
    MDAPY_LAUNCHED();
    sum_columns(m.columns.data(), 4, n, out);
    for (int g = 0; g < m.groups; ++g) {
        moment_kernel<<<blocks(n), kBlock>>>(n, g, m.group.data(), m.sizes.data(), m.spins.data(),
                                             m.columns.data());
        MDAPY_LAUNCHED();
        sum_columns(m.columns.data(), 3, n, out + 4 + 3 * g);
    }
}

void SpinChain::spins(double* out) const {
    memory_->spins.download(out, 3 * static_cast<std::size_t>(size()));
}

}  // namespace mdapy::cuda
