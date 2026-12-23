// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The Monte Carlo of swaps on the device: the draws, the claims and the
// decisions of monte_carlo/swap.h, where the rule and its balance are
// explained. Each block of threads takes one swap of a batch and shares the
// neighbors of its two atoms; a batch is two kernels, as every claim is made
// before any is read. All in double precision.

#include <algorithm>
#include <stdexcept>
#include <vector>

#include "cuda/atoms.cuh"
#include "cuda/neighbors.cuh"
#include "cuda/primitives.cuh"
#include "cuda/splines.cuh"
#include "monte_carlo/draw.h"

namespace mdapy::cuda {

namespace {

constexpr int kThreads = 64;         // of a swap
constexpr int kNoOwner = 0x7f7f7f7f;  // above every pair of a swap, bytes alike
using Word = unsigned long long;      // of the atomics, 64 bits as std::uint64_t

struct View {
    std::int64_t n;
    // the pairs of each atom within the cutoff
    const std::int64_t* offsets;
    const std::int32_t* neighbors;
    const double* distances;
    // the potential: densities, then pair terms r phi(r); as in eam.cu
    Splines<double> pairs, embedding;
    const int* density;
    const int* pair;
    int elements;
    double rho_max;
    // the pairs of species that trade places, and the atoms of each species
    // that may move: species s from members[starts[s]], atom i at place[i]
    int kinds;
    const int* kind;
    const std::int32_t* starts;
    std::int32_t* members;
    std::int32_t* place;
    std::int32_t* species;
    std::int32_t* origin;
    Word* claims;
    double* rho;    // the density at each atom
    double* added;  // its change in a trial, else 0
    int* owner;     // the first pair of a trial that reaches the atom, else kNoOwner
    // of each swap of a batch
    std::int32_t* first;
    std::int32_t* second;
    double* uniform;
    // of all the batches of a run, by the index of the swap in its batch, so
    // that no sum depends on which swap ends first
    std::int64_t* attempted;
    std::int64_t* accepted;
    double* changes;
};

__device__ inline double density_of(const View& v, int source, int receiver, double r) {
    return spline_value(v.pairs, v.density[source * v.elements + receiver], r);
}

__device__ inline double pair_of(const View& v, int a, int b, double r) {
    return spline_value(v.pairs, v.pair[a * v.elements + b], r);
}

__device__ inline double embedding(const View& v, int species, double rho) {
    double value, slope;
    spline(v.embedding, species, rho, value, slope);
    return rho > v.rho_max ? value + slope * (rho - v.rho_max) : value;
}

// What the threads of a block wrote, to shared memory and to the device, is
// there for all of them.
__device__ inline void together() {
    __threadfence_block();
    MDAPY_SYNC_BLOCK();
}

// The sum of the values of the threads of a block, for each of them.
__device__ inline double block_sum(double* parts, double value) {
    const int t = static_cast<int>(threadIdx.x);
    parts[t] = value;
    for (int half = kThreads / 2; half > 0; half /= 2) {
        MDAPY_SYNC_BLOCK();
        if (t < half) parts[t] += parts[t + half];
    }
    MDAPY_SYNC_BLOCK();
    const double sum = parts[0];
    MDAPY_SYNC_BLOCK();
    return sum;
}

// The energy of each atom, and the density at it, from the species.
__global__ void densities(View v, double* energies) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= v.n) return;
    const int si = v.species[i];
    double rho = 0.0, pair = 0.0;
    for (std::int64_t p = v.offsets[i]; p < v.offsets[i + 1]; ++p) {
        const int sj = v.species[v.neighbors[p]];
        const double r = v.distances[p];
        rho += density_of(v, sj, si, r);
        pair += pair_of(v, si, sj, r) / r;
    }
    v.rho[i] = rho;
    energies[i] = embedding(v, si, rho) + 0.5 * pair;
}

// The swaps of a batch and, unless it has only one, their claims.
__global__ void draw(View v, std::uint64_t seed, std::uint64_t batch, std::uint64_t round,
                     bool claim) {
    const int index = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x);
    const random::Block words =
        monte_carlo::words_of(seed, static_cast<std::uint64_t>(index), batch);
    const int* kind = v.kind + 2 * monte_carlo::below(words.v[0], v.kinds);
    std::int32_t atoms[2];
    for (int side = 0; side < 2; ++side) {
        const std::int32_t from = v.starts[kind[side]], to = v.starts[kind[side] + 1];
        atoms[side] = v.members[from + monte_carlo::below(words.v[1 + side], to - from)];
    }
    if (t == 0) {
        v.first[index] = atoms[0];
        v.second[index] = atoms[1];
        v.uniform[index] = random::open_uniform(words.v[3]);
    }
    if (!claim) return;
    const Word mine = monte_carlo::claim_of(round, index);
    for (const std::int32_t i : atoms) {
        if (t == 0) atomicMin(&v.claims[i], mine);
        const std::int64_t end = v.offsets[i + 1];
        for (std::int64_t p = v.offsets[i] + t; p < end; p += kThreads) {
            atomicMin(&v.claims[v.neighbors[p]], mine);
        }
    }
}

// The swaps of a batch that hold all they claimed: the energy change of each,
// its decision and, when accepted, the swap. What a block writes is of atoms
// its swap claimed or in the places of its two atoms in the lists.
__global__ void decide(View v, double beta, std::uint64_t round, bool claimed) {
    __shared__ double parts[kThreads];
    __shared__ int lost;
    const int index = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x);
    const std::int32_t atoms[2] = {v.first[index], v.second[index]};
    const std::int32_t a = atoms[0], b = atoms[1];
    const std::int64_t begin[2] = {v.offsets[a], v.offsets[b]};
    const std::int64_t end[2] = {v.offsets[a + 1], v.offsets[b + 1]};
    if (claimed) {
        const Word mine = monte_carlo::claim_of(round, index);
        if (t == 0) lost = 0;
        MDAPY_SYNC_BLOCK();
        bool missed = t == 0 && (v.claims[a] != mine || v.claims[b] != mine);
        for (int side = 0; side < 2; ++side) {
            for (std::int64_t p = begin[side] + t; p < end[side]; p += kThreads) {
                missed = missed || v.claims[v.neighbors[p]] != mine;
            }
        }
        if (missed) lost = 1;
        MDAPY_SYNC_BLOCK();
        if (lost != 0) return;
    }
    const int kinds[2] = {v.species[a], v.species[b]};
    // The two atoms: their whole new densities, and their pairs. A pair of a
    // with b, or of either with an image of itself, is in both rows or twice in
    // one: half of it each time. An atom near both, or near one through several
    // images, gathers its change from every pair; the first of them owns it.
    double energy = 0.0;
    double rho[2] = {0.0, 0.0};
    const int before_b = static_cast<int>(end[0] - begin[0]);  // the pairs of a come first
    for (int side = 0; side < 2; ++side) {
        const int from = kinds[side], to = kinds[1 - side];
        for (std::int64_t p = begin[side] + t; p < end[side]; p += kThreads) {
            const std::int32_t j = v.neighbors[p];
            const double r = v.distances[p];
            const int before = v.species[j];
            const int after = j == a ? kinds[1] : j == b ? kinds[0] : before;
            const bool inside = j == a || j == b;
            rho[side] += density_of(v, after, to, r);
            energy += (inside ? 0.5 : 1.0) *
                      (pair_of(v, to, after, r) - pair_of(v, from, before, r)) / r;
            if (!inside) {
                atomicAdd(&v.added[j],
                          density_of(v, to, before, r) - density_of(v, from, before, r));
                atomicMin(&v.owner[j], static_cast<int>(p - begin[side]) + side * before_b);
            }
        }
    }
    together();
    for (int side = 0; side < 2; ++side) {
        rho[side] = block_sum(parts, rho[side]);
        if (t == 0) {
            energy += embedding(v, kinds[1 - side], rho[side]) -
                      embedding(v, kinds[side], v.rho[atoms[side]]);
        }
    }
    for (int side = 0; side < 2; ++side) {
        for (std::int64_t p = begin[side] + t; p < end[side]; p += kThreads) {
            const std::int32_t j = v.neighbors[p];
            if (v.owner[j] == static_cast<int>(p - begin[side]) + side * before_b) {
                const int s = v.species[j];
                energy += embedding(v, s, v.rho[j] + v.added[j]) - embedding(v, s, v.rho[j]);
            }
        }
    }
    energy = block_sum(parts, energy);
    // also false for a change that is not a number
    const bool accept = energy <= 0.0 || v.uniform[index] < exp(-beta * energy);
    for (int side = 0; side < 2; ++side) {
        for (std::int64_t p = begin[side] + t; p < end[side]; p += kThreads) {
            const std::int32_t j = v.neighbors[p];
            if (v.owner[j] == static_cast<int>(p - begin[side]) + side * before_b) {
                if (accept) v.rho[j] += v.added[j];
                v.added[j] = 0.0;
                v.owner[j] = kNoOwner;
            }
        }
    }
    if (t != 0) return;
    ++v.attempted[index];
    if (!accept) return;
    ++v.accepted[index];
    v.changes[index] += energy;
    v.rho[a] = rho[0];
    v.rho[b] = rho[1];
    const std::int32_t at = v.place[a], of = v.place[b];
    v.members[at] = b;
    v.members[of] = a;
    v.place[a] = of;
    v.place[b] = at;
    v.species[a] = kinds[1];
    v.species[b] = kinds[0];
    const std::int32_t from = v.origin[a];
    v.origin[a] = v.origin[b];
    v.origin[b] = from;
}

// The pairs within the cutoff of the neighbor list of the dynamics: how many
// each atom has, then, from the sums of those, the pairs themselves.
__global__ void rows_of(std::int64_t n, const double4a* x, Images<double> images,
                        const std::int32_t* indices, const std::int32_t* counts, double cutsq,
                        const std::int64_t* offsets, std::int64_t* found,
                        std::int32_t* neighbors, double* distances) {
    __shared__ double steps[81];
    fill_steps(images, steps);
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i > n) return;
    if (i == n) {
        if (found != nullptr) found[n] = 0;
        return;
    }
    const double4a xi = x[i];
    std::int64_t at = found != nullptr ? 0 : offsets[i];
    const int count = counts[i];
    for (int k = 0; k < count; ++k) {
        const auto packed =
            static_cast<std::uint32_t>(indices[static_cast<std::int64_t>(k) * n + i]);
        const auto j = static_cast<std::int32_t>(packed & kIndexMask);
        const double4a xj = x[j];
        double dx = xj.x - xi.x, dy = xj.y - xi.y, dz = xj.z - xi.z;
        add_step(steps, packed >> kIndexBits, dx, dy, dz);
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 < cutsq) {
            if (found == nullptr) {
                neighbors[at] = j;
                distances[at] = sqrt(r2);
            }
            ++at;
        }
    }
    if (found != nullptr) found[i] = at;
}

}  // namespace

struct SwapChain::Impl {
    std::uint64_t seed;
    std::vector<int> kinds;  // the pairs of species, two each
    int elements;
    double cutoff, rho_max;
    DeviceRows<double> pairs, embedding;
    Buffer<int> density, pair, kind;

    std::int64_t n = 0, size = 1;
    Buffer<std::int64_t> offsets, found;
    Buffer<unsigned char> scan_scratch;
    Buffer<std::int32_t> neighbors;
    Buffer<double> distances;
    // the caller's atom at each place of the device, empty for the same order
    std::vector<std::int32_t> order;
    std::vector<std::int32_t> starts;
    Buffer<std::int32_t> device_starts, members, place, species, origin;
    Buffer<Word> claims;
    std::uint64_t round = monte_carlo::kLastRound;
    Buffer<double> rho, added, energies;
    Buffer<int> owner;
    Buffer<std::int32_t> first, second;
    Buffer<double> uniform, changes;
    Buffer<std::int64_t> attempted, accepted;

    View view() {
        return View{n, offsets.data(), neighbors.data(), distances.data(), pairs.view(),
                    embedding.view(), density.data(), pair.data(), elements, rho_max,
                    static_cast<int>(kinds.size() / 2), kind.data(), device_starts.data(),
                    members.data(), place.data(), species.data(), origin.data(), claims.data(),
                    rho.data(), added.data(), owner.data(), first.data(), second.data(),
                    uniform.data(), attempted.data(), accepted.data(), changes.data()};
    }

    // The atoms of n that may move into their lists, in the order of the
    // caller, which the draws go by; kinds_of their species in that order.
    void start(const std::int32_t* kinds_of, const std::uint8_t* mask) {
        const auto count = static_cast<std::size_t>(n);
        std::vector<std::int32_t> where(count);  // the place of each atom of the caller
        for (std::size_t p = 0; p < count; ++p) {
            where[order.empty() ? p : static_cast<std::size_t>(order[p])] =
                static_cast<std::int32_t>(p);
        }
        starts.assign(static_cast<std::size_t>(elements) + 1, 0);
        for (std::size_t i = 0; i < count; ++i) {
            if (mask == nullptr || mask[i] != 0) ++starts[kinds_of[i] + 1];
        }
        for (int s = 0; s < elements; ++s) starts[s + 1] += starts[s];
        for (const int s : kinds) {
            if (starts[s] == starts[s + 1]) {
                throw std::invalid_argument("a pair of species has no atoms to swap");
            }
        }
        std::vector<std::int32_t> next(starts.begin(), starts.end() - 1);
        const auto movable = static_cast<std::size_t>(starts.back());
        std::vector<std::int32_t> list(movable), at(count, 0), placed(count), same(count);
        for (std::size_t i = 0; i < count; ++i) {
            const auto p = static_cast<std::size_t>(where[i]);
            placed[p] = kinds_of[i];
            same[i] = static_cast<std::int32_t>(i);
            if (mask == nullptr || mask[i] != 0) {
                at[p] = next[kinds_of[i]]++;
                list[static_cast<std::size_t>(at[p])] = where[i];
            }
        }
        device_starts.upload(starts.data(), starts.size());
        members.upload(list.data(), list.size());
        place.upload(at.data(), count);
        species.upload(placed.data(), count);
        origin.upload(same.data(), count);
        if (claims.size() != count) {
            claims.resize(count);
            unclaim();
        }
        rho.resize(count);
        energies.resize(count);
        added.resize(count);
        added.zero();
        owner.resize(count);
        MDAPY_CUDA(cudaMemset(owner.data(), kNoOwner & 0xff, count * sizeof(int)));
        resize(monte_carlo::batch_size(static_cast<std::int64_t>(movable),
                                       static_cast<std::int64_t>(neighbors.size()), n));
    }

    void unclaim() {
        MDAPY_CUDA(cudaMemset(claims.data(), 0xff, claims.size() * sizeof(Word)));
        round = monte_carlo::kLastRound;
    }

    void resize(std::int64_t swaps) {
        const auto count = static_cast<std::size_t>(swaps);
        size = swaps;
        first.resize(count);
        second.resize(count);
        uniform.resize(count);
        changes.resize(count);
        attempted.resize(count);
        accepted.resize(count);
    }

    void need_atoms() const {
        if (n == 0) throw std::logic_error("the swaps have no atoms yet");
    }

    void refresh() {
        densities<<<blocks(n), kBlock>>>(view(), energies.data());
        MDAPY_LAUNCHED();
    }
};

SwapChain::SwapChain(const calculators::EamPotential& p,
                     const std::vector<std::pair<int, int>>& pairs, std::uint64_t seed)
    : impl_(std::make_unique<Impl>()) {
    Impl& s = *impl_;
    s.seed = seed;
    s.elements = p.elements;
    s.cutoff = p.cutoff;
    s.rho_max = p.rho_max;
    if (pairs.empty()) {
        throw std::invalid_argument("swaps need a pair of species");
    }
    for (const auto& [one, other] : pairs) {
        if (one < 0 || other < 0 || one >= p.elements || other >= p.elements || one == other) {
            throw std::invalid_argument("a pair of species has no atoms to swap");
        }
        s.kinds.push_back(one);
        s.kinds.push_back(other);
    }
    s.kind.upload(s.kinds.data(), s.kinds.size());
    const int e = p.elements;
    Rows<double> tables, embedding;
    for (const auto& spline : p.density) tables.add(spline);
    for (const auto& spline : p.pair) tables.add(spline);
    for (const auto& spline : p.embedding) embedding.add(spline);
    std::vector<int> density(static_cast<std::size_t>(e * e)), pair(density.size());
    for (int a = 0; a < e; ++a) {
        for (int b = 0; b < e; ++b) {
            density[a * e + b] = p.density_per_pair ? a * e + b : a;
            const int hi = std::max(a, b), lo = std::min(a, b);
            pair[a * e + b] = static_cast<int>(p.density.size()) + hi * (hi + 1) / 2 + lo;
        }
    }
    s.pairs.upload(tables);
    s.embedding.upload(embedding);
    s.density.upload(density.data(), density.size());
    s.pair.upload(pair.data(), pair.size());
}

SwapChain::~SwapChain() = default;

void SwapChain::place(std::int64_t n, const std::int32_t* species, const double* positions,
                      const double* matrix, const std::int64_t* offsets,
                      const index_t* neighbors, const std::int8_t* shifts,
                      const std::uint8_t* mask) {
    Impl& s = *impl_;
    const monte_carlo::Rows rows =
        monte_carlo::rows_within(s.cutoff, n, positions, matrix, offsets, neighbors, shifts);
    const std::vector<std::int32_t> narrow(rows.neighbors.begin(), rows.neighbors.end());
    s.n = n;
    s.order.clear();
    s.offsets.upload(rows.offsets.data(), rows.offsets.size());
    s.neighbors.upload(narrow.data(), narrow.size());
    s.distances.upload(rows.distances.data(), rows.distances.size());
    s.start(species, mask);
}

void SwapChain::place(const Atoms& atoms, Neighbors& list, const Box& box,
                      const std::int32_t* species, const std::uint8_t* mask) {
    Impl& s = *impl_;
    const Atoms::Impl& a = atoms.impl();
    Neighbors::Impl& l = list.impl();
    if (l.n != a.n || l.builds == 0 || l.cutoff + 1e-12 < s.cutoff) {
        throw std::logic_error("the neighbor list does not fit the atoms or the cutoff");
    }
    s.n = a.n;
    s.order = a.order();
    const auto places = static_cast<std::size_t>(a.n) + 1;
    s.offsets.resize(places);
    s.found.resize(places);
    const double4a* x = l.local<double>(a, box);
    const Images<double> images = l.steps<double>(box);
    const double cutsq = s.cutoff * s.cutoff;
    const unsigned groups = blocks(a.n + 1);
    rows_of<<<groups, kBlock>>>(a.n, x, images, l.indices.data(), l.counts.data(), cutsq, nullptr,
                                s.found.data(), nullptr, nullptr);
    MDAPY_LAUNCHED();
    std::size_t scratch = 0;
    MDAPY_CUDA(cub::DeviceScan::ExclusiveSum(nullptr, scratch, s.found.data(), s.offsets.data(),
                                             static_cast<int>(places)));
    s.scan_scratch.resize(scratch);
    MDAPY_CUDA(cub::DeviceScan::ExclusiveSum(s.scan_scratch.data(), scratch, s.found.data(),
                                             s.offsets.data(), static_cast<int>(places)));
    std::int64_t pairs = 0;
    MDAPY_CUDA(cudaMemcpy(&pairs, s.offsets.data() + a.n, sizeof(pairs), cudaMemcpyDeviceToHost));
    s.neighbors.resize(static_cast<std::size_t>(pairs));
    s.distances.resize(static_cast<std::size_t>(pairs));
    rows_of<<<groups, kBlock>>>(a.n, x, images, l.indices.data(), l.counts.data(), cutsq,
                                s.offsets.data(), nullptr, s.neighbors.data(),
                                s.distances.data());
    MDAPY_LAUNCHED();
    s.start(species, mask);
}

std::int64_t SwapChain::atoms() const { return impl_->n; }

std::int64_t SwapChain::size() const { return impl_->size; }

void SwapChain::set_size(std::int64_t size) {
    if (size < 1 || size > 0x7fffffff) {
        throw std::invalid_argument("a batch needs from 1 to 2^31 - 1 swaps");
    }
    impl_->resize(size);
}

double SwapChain::energy() {
    Impl& s = *impl_;
    s.need_atoms();
    s.refresh();
    double energy = 0.0;
    sum_columns(s.energies.data(), 1, s.n, &energy);
    return energy;
}

monte_carlo::SwapCounts SwapChain::run(std::int64_t batches, std::int64_t first, double kt) {
    Impl& s = *impl_;
    s.need_atoms();
    if (!(kt > 0.0) || batches < 0) {
        throw std::invalid_argument("swaps need a positive temperature");
    }
    s.refresh();
    s.attempted.zero();
    s.accepted.zero();
    s.changes.zero();
    const View v = s.view();
    const double beta = 1.0 / kt;
    const auto swaps = static_cast<unsigned>(s.size);
    const bool claim = s.size > 1;
    for (std::int64_t batch = 0; batch < batches; ++batch) {
        draw<<<swaps, kThreads>>>(v, s.seed, static_cast<std::uint64_t>(first + batch), s.round,
                                  claim);
        decide<<<swaps, kThreads>>>(v, beta, s.round, claim);
        if (--s.round == 0) s.unclaim();  // after 2^32 batches the claims start again
    }
    MDAPY_LAUNCHED();
    const auto count = static_cast<std::size_t>(s.size);
    std::vector<std::int64_t> attempted(count), accepted(count);
    std::vector<double> changes(count);
    s.attempted.download(attempted.data(), count);
    s.accepted.download(accepted.data(), count);
    s.changes.download(changes.data(), count);
    monte_carlo::SwapCounts counts;
    counts.drawn = batches * s.size;
    for (std::size_t k = 0; k < count; ++k) {
        counts.attempted += attempted[k];
        counts.accepted += accepted[k];
        counts.energy += changes[k];
    }
    return counts;
}

void SwapChain::species(std::int32_t* out) const {
    const Impl& s = *impl_;
    std::vector<std::int32_t> placed(static_cast<std::size_t>(s.n));
    s.species.download(placed.data(), placed.size());
    for (std::size_t p = 0; p < placed.size(); ++p) {
        out[s.order.empty() ? p : static_cast<std::size_t>(s.order[p])] = placed[p];
    }
}

void SwapChain::origin(std::int64_t* out) const {
    const Impl& s = *impl_;
    std::vector<std::int32_t> placed(static_cast<std::size_t>(s.n));
    s.origin.download(placed.data(), placed.size());
    for (std::size_t p = 0; p < placed.size(); ++p) {
        out[s.order.empty() ? p : static_cast<std::size_t>(s.order[p])] = placed[p];
    }
}

}  // namespace mdapy::cuda
