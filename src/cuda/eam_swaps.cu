// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The swaps of the embedded atom method on the device: the density at each atom
// is kept, so that a swap needs the pairs of its two atoms alone. The formulas
// are those of eam.cu.

#include <algorithm>
#include <vector>

#include "cuda/splines.cuh"
#include "cuda/swap.cuh"

namespace mdapy::cuda {

namespace {

constexpr int kThreads = 64;  // of a swap

// The potential, densities and then pair terms r phi(r), as in eam.cu, and
// what is kept.
struct EamView {
    Splines<double> pairs, embedding;
    const int* density;
    const int* pair;
    int elements;
    double rho_max;
    double* rho;    // the density at each atom
    double* added;  // its change in a trial, else 0
    int* owner;     // the first pair of a trial that reaches the atom, else kNoOwner
};

__device__ inline double density_of(const EamView& e, int source, int receiver, double r) {
    return spline_value(e.pairs, e.density[source * e.elements + receiver], r);
}

__device__ inline double pair_of(const EamView& e, int a, int b, double r) {
    return spline_value(e.pairs, e.pair[a * e.elements + b], r);
}

__device__ inline double embedding(const EamView& e, int species, double rho) {
    double value, slope;
    spline(e.embedding, species, rho, value, slope);
    return rho > e.rho_max ? value + slope * (rho - e.rho_max) : value;
}

// The energy of each atom, and the density at it, from the species.
__global__ void densities(SwapView v, EamView e, double* energies) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= v.n) return;
    const int si = v.species[i];
    double rho = 0.0, pair = 0.0;
    const SwapRow row = row_of(v, i);
    std::int32_t j;
    double r;
    for (std::int64_t p = row.begin; p < row.end; ++p) {
        if (!pair_at(v, row, p, j, r) || !felt(v, i, j)) continue;
        const int sj = v.species[j];
        rho += density_of(e, sj, si, r);
        pair += pair_of(e, si, sj, r) / r;
    }
    e.rho[i] = rho;
    energies[i] = embedding(e, si, rho) + 0.5 * pair;
}

// DeviceSwapEnergy::decide: each block of threads takes one swap and shares the
// neighbors of its two atoms.
__global__ void eam_decide(SwapView v, EamView e, double beta, std::uint64_t round, bool claimed) {
    __shared__ double parts[kThreads];
    __shared__ int lost;
    const int index = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x);
    const std::int32_t atoms[2] = {v.first[index], v.second[index]};
    const std::int32_t a = atoms[0], b = atoms[1];
    const SwapRow rows[2] = {row_of(v, a), row_of(v, b)};
    std::int32_t j;
    double r;
    if (claimed) {
        const Word mine = monte_carlo::claim_of(round, index);
        if (t == 0) lost = 0;
        MDAPY_SYNC_BLOCK();
        bool missed = t == 0 && (v.claims[a] != mine || v.claims[b] != mine);
        for (int side = 0; side < 2; ++side) {
            for (std::int64_t p = rows[side].begin + t; p < rows[side].end; p += kThreads) {
                if (pair_at(v, rows[side], p, j, r)) missed = missed || v.claims[j] != mine;
            }
        }
        if (missed) lost = 1;
        MDAPY_SYNC_BLOCK();
        if (lost != 0) return;
    }
    if (t == 0) ++v.kept[index];
    const int kinds[2] = {v.species[a], v.species[b]};
    if (v.trade[kinds[0] * v.elements + kinds[1]] == 0) return;
    // The two atoms: their whole new densities, and their pairs. A pair of a
    // with b, or of either with an image of itself, is in both rows or twice in
    // one: half of it each time. An atom near both, or near one through several
    // images, gathers its change from every pair; the first of them owns it.
    double energy = 0.0;
    double rho[2] = {0.0, 0.0};
    const int before_b = static_cast<int>(rows[0].end - rows[0].begin);  // the pairs of a first
    for (int side = 0; side < 2; ++side) {
        const int from = kinds[side], to = kinds[1 - side];
        for (std::int64_t p = rows[side].begin + t; p < rows[side].end; p += kThreads) {
            if (!pair_at(v, rows[side], p, j, r)) continue;
            const int before = v.species[j];
            const int after = j == a ? kinds[1] : j == b ? kinds[0] : before;
            const bool inside = j == a || j == b;
            rho[side] += density_of(e, after, to, r);
            energy += (inside ? 0.5 : 1.0) *
                      (pair_of(e, to, after, r) - pair_of(e, from, before, r)) / r;
            if (!inside) {
                atomicAdd(&e.added[j],
                          density_of(e, to, before, r) - density_of(e, from, before, r));
                atomicMin(&e.owner[j], static_cast<int>(p - rows[side].begin) + side * before_b);
            }
        }
    }
    together();
    for (int side = 0; side < 2; ++side) {
        rho[side] = block_sum<kThreads>(parts, rho[side]);
        if (t == 0) {
            energy += embedding(e, kinds[1 - side], rho[side]) -
                      embedding(e, kinds[side], e.rho[atoms[side]]);
        }
    }
    for (int side = 0; side < 2; ++side) {
        for (std::int64_t p = rows[side].begin + t; p < rows[side].end; p += kThreads) {
            if (!pair_at(v, rows[side], p, j, r)) continue;
            if (e.owner[j] == static_cast<int>(p - rows[side].begin) + side * before_b) {
                const int s = v.species[j];
                energy += embedding(e, s, e.rho[j] + e.added[j]) - embedding(e, s, e.rho[j]);
            }
        }
    }
    energy = block_sum<kThreads>(parts, energy);
    const bool accept = accepts(v, index, beta, energy);
    for (int side = 0; side < 2; ++side) {
        for (std::int64_t p = rows[side].begin + t; p < rows[side].end; p += kThreads) {
            if (!pair_at(v, rows[side], p, j, r)) continue;
            if (e.owner[j] == static_cast<int>(p - rows[side].begin) + side * before_b) {
                if (accept) e.rho[j] += e.added[j];
                e.added[j] = 0.0;
                e.owner[j] = kNoOwner;
            }
        }
    }
    if (t != 0) return;
    if (accept) {
        e.rho[a] = rho[0];
        e.rho[b] = rho[1];
    }
    settle(v, index, accept, energy);
}

// DeviceSwapEnergy::single: each block of threads takes one atom and shares its
// neighbors.
__global__ void eam_single(SwapView v, EamView e) {
    __shared__ double parts[kThreads];
    const int index = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x);
    const std::int32_t i = v.first[index];
    if (i < 0) return;
    const int from = v.species[i], to = v.second[index];
    const SwapRow row = row_of(v, i);
    double energy = 0.0, rho = 0.0;
    for (std::int64_t p = row.begin + t; p < row.end; p += kThreads) {
        std::int32_t j, k;
        double r, distance;
        if (!pair_at(v, row, p, j, r) || !felt_by_changing(v, i, j)) continue;
        const bool inside = j == i;  // an image of itself: twice in the row
        const int before = v.species[j], after = inside ? to : before;
        rho += density_of(e, after, to, r);
        energy += (inside ? 0.5 : 1.0) *
                  (pair_of(e, to, after, r) - pair_of(e, from, before, r)) / r;
        if (inside) continue;
        // an atom near through several images gathers its change at the first
        double added = 0.0;
        bool owns = true;
        for (std::int64_t q = row.begin; q < row.end; ++q) {
            if (!pair_at(v, row, q, k, distance) || k != j) continue;
            if (q < p) {
                owns = false;
                break;
            }
            added += density_of(e, to, before, distance) - density_of(e, from, before, distance);
        }
        if (owns) {
            energy += embedding(e, before, e.rho[j] + added) - embedding(e, before, e.rho[j]);
        }
    }
    rho = block_sum<kThreads>(parts, rho);
    if (t == 0) energy += embedding(e, to, rho) - embedding(e, from, e.rho[i]);
    energy = block_sum<kThreads>(parts, energy);
    if (t == 0) v.changes[index] = energy;
}

// The densities after the changes made of those of eam_single.
__global__ void eam_keep(SwapView v, EamView e, const std::uint8_t* made) {
    __shared__ double parts[kThreads];
    const int index = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x);
    if (made[index] == 0) return;
    const std::int32_t i = v.first[index];
    const int from = v.species[i], to = v.second[index];
    const SwapRow row = row_of(v, i);
    double rho = 0.0;
    for (std::int64_t p = row.begin + t; p < row.end; p += kThreads) {
        std::int32_t j;
        double r;
        if (!pair_at(v, row, p, j, r) || !felt_by_changing(v, i, j)) continue;
        const int before = v.species[j];
        rho += density_of(e, j == i ? to : before, to, r);
        if (j != i) {
            atomicAdd(&e.added[j], density_of(e, to, before, r) - density_of(e, from, before, r));
            atomicMin(&e.owner[j], static_cast<int>(p - row.begin));
        }
    }
    rho = block_sum<kThreads>(parts, rho);
    together();
    for (std::int64_t p = row.begin + t; p < row.end; p += kThreads) {
        std::int32_t j;
        double r;
        if (!pair_at(v, row, p, j, r)) continue;
        if (e.owner[j] == static_cast<int>(p - row.begin)) {
            e.rho[j] += e.added[j];
            e.added[j] = 0.0;
            e.owner[j] = kNoOwner;
        }
    }
    if (t == 0) e.rho[i] = rho;
}

class EamSwaps final : public DeviceSwapEnergy {
public:
    explicit EamSwaps(const calculators::EamPotential& p)
        : elements_(p.elements), rho_max_(p.rho_max) {
        Rows<double> tables, embedding;
        for (const auto& spline : p.density) tables.add(spline);
        for (const auto& spline : p.pair) tables.add(spline);
        for (const auto& spline : p.embedding) embedding.add(spline);
        const int e = p.elements;
        std::vector<int> density(static_cast<std::size_t>(e * e)), pair(density.size());
        for (int a = 0; a < e; ++a) {
            for (int b = 0; b < e; ++b) {
                density[a * e + b] = p.density_per_pair ? a * e + b : a;
                const int hi = std::max(a, b), lo = std::min(a, b);
                pair[a * e + b] = static_cast<int>(p.density.size()) + hi * (hi + 1) / 2 + lo;
            }
        }
        pairs_.upload(tables);
        embedding_.upload(embedding);
        density_.upload(density.data(), density.size());
        pair_.upload(pair.data(), pair.size());
    }

    void start(const SwapView& v, double*) override {
        const auto count = static_cast<std::size_t>(v.n);
        rho_.resize(count);
        added_.resize(count);
        added_.zero();
        owner_.resize(count);
        MDAPY_CUDA(cudaMemset(owner_.data(), kNoOwner & 0xff, count * sizeof(int)));
    }

    void refresh(const SwapView& v, double* energies) override {
        densities<<<blocks(v.n), kBlock>>>(v, view(), energies);
        MDAPY_LAUNCHED();
    }

    void decide(const SwapView& v, unsigned swaps, double beta, std::uint64_t round,
                bool claimed) override {
        eam_decide<<<swaps, kThreads>>>(v, view(), beta, round, claimed);
    }

    void single(const SwapView& v, unsigned count, const Decisions& decided) override {
        eam_single<<<count, kThreads>>>(v, view());
        MDAPY_LAUNCHED();
        if (!decided) return;
        if (const std::uint8_t* made = decided(0, count)) {
            eam_keep<<<count, kThreads>>>(v, view(), made);
            MDAPY_LAUNCHED();
        }
    }

private:
    EamView view() {
        return EamView{pairs_.view(), embedding_.view(), density_.data(), pair_.data(), elements_,
                       rho_max_,      rho_.data(),       added_.data(),   owner_.data()};
    }

    int elements_;
    double rho_max_;
    DeviceRows<double> pairs_, embedding_;
    Buffer<int> density_, pair_, owner_;
    Buffer<double> rho_, added_;
};

}  // namespace

std::unique_ptr<DeviceSwapEnergy> make_eam_swaps(const calculators::EamPotential& potential) {
    return std::make_unique<EamSwaps>(potential);
}

}  // namespace mdapy::cuda
