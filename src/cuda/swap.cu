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
    // The pairs of each atom: of the host, those within the cutoff by offsets
    // and with their distances; or of the list of the dynamics, whose rows are
    // most long and hold its skin and the images of the pairs, from the
    // positions of the atoms as the list has them (Neighbors::Impl::local).
    const std::int64_t* offsets;  // null for the list of the dynamics
    const std::int32_t* neighbors;
    const double* distances;
    const std::int32_t* counts;
    const double4a* x;
    Images<double> images;
    std::int64_t most;
    double cutsq;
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
    // or the pairs of places near enough, near of them, 0 for any distance;
    // trade: whether two species do, at a * elements + b
    std::int64_t near;
    const std::int32_t* near_first;
    const std::int32_t* near_second;
    const std::uint8_t* trade;
    std::int32_t* species;
    std::int32_t* origin;  // the atom of the caller now at each place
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
    std::int64_t* kept;
    std::int64_t* attempted;
    std::int64_t* accepted;
    double* changes;
};

// The pairs of atom i, from begin to end among those of all.
struct Row {
    std::int64_t begin, end;
    double4a at;
};

__device__ inline Row row_of(const View& v, std::int64_t i) {
    if (v.offsets != nullptr) return Row{v.offsets[i], v.offsets[i + 1], double4a{}};
    return Row{i * v.most, i * v.most + v.counts[i], v.x[i]};
}

// Pair p of the row, its atom and its distance; false beyond the cutoff.
__device__ inline bool pair_at(const View& v, const Row& row, std::int64_t p, std::int32_t& j,
                               double& r) {
    if (v.offsets != nullptr) {
        j = v.neighbors[p];
        r = v.distances[p];
        return true;
    }
    const auto packed = static_cast<std::uint32_t>(v.neighbors[p]);
    const int code = static_cast<int>(packed >> kIndexBits);
    const int d0 = code % 3 - 1, d1 = (code / 3) % 3 - 1, d2 = code / 9 - 1;
    j = static_cast<std::int32_t>(packed & kIndexMask);
    const double4a xj = v.x[j];
    const double* h = v.images.h;
    const double dx = xj.x - row.at.x + (d0 * h[0] + d1 * h[3] + d2 * h[6]);
    const double dy = xj.y - row.at.y + (d0 * h[1] + d1 * h[4] + d2 * h[7]);
    const double dz = xj.z - row.at.z + (d0 * h[2] + d1 * h[5] + d2 * h[8]);
    const double r2 = dx * dx + dy * dy + dz * dz;
    r = sqrt(r2);
    return r2 < v.cutsq;
}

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
    const Row row = row_of(v, i);
    std::int32_t j;
    double r;
    for (std::int64_t p = row.begin; p < row.end; ++p) {
        if (!pair_at(v, row, p, j, r)) continue;
        const int sj = v.species[j];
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
    std::int32_t atoms[2];
    if (v.near > 0) {
        const std::int64_t k = monte_carlo::below(words.v[1], v.near);
        atoms[0] = v.near_first[k];
        atoms[1] = v.near_second[k];
    } else {
        const int* kind = v.kind + 2 * monte_carlo::below(words.v[0], v.kinds);
        for (int side = 0; side < 2; ++side) {
            const std::int32_t from = v.starts[kind[side]], to = v.starts[kind[side] + 1];
            atoms[side] = v.members[from + monte_carlo::below(words.v[1 + side], to - from)];
        }
    }
    if (t == 0) {
        v.first[index] = atoms[0];
        v.second[index] = atoms[1];
        v.uniform[index] = random::open_uniform(words.v[3]);
    }
    if (!claim) return;
    const Word mine = monte_carlo::claim_of(round, index);
    std::int32_t j;
    double r;
    for (const std::int32_t i : atoms) {
        if (t == 0) atomicMin(&v.claims[i], mine);
        const Row row = row_of(v, i);
        for (std::int64_t p = row.begin + t; p < row.end; p += kThreads) {
            if (pair_at(v, row, p, j, r)) atomicMin(&v.claims[j], mine);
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
    const Row rows[2] = {row_of(v, a), row_of(v, b)};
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
            rho[side] += density_of(v, after, to, r);
            energy += (inside ? 0.5 : 1.0) *
                      (pair_of(v, to, after, r) - pair_of(v, from, before, r)) / r;
            if (!inside) {
                atomicAdd(&v.added[j],
                          density_of(v, to, before, r) - density_of(v, from, before, r));
                atomicMin(&v.owner[j], static_cast<int>(p - rows[side].begin) + side * before_b);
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
        for (std::int64_t p = rows[side].begin + t; p < rows[side].end; p += kThreads) {
            if (!pair_at(v, rows[side], p, j, r)) continue;
            if (v.owner[j] == static_cast<int>(p - rows[side].begin) + side * before_b) {
                const int s = v.species[j];
                energy += embedding(v, s, v.rho[j] + v.added[j]) - embedding(v, s, v.rho[j]);
            }
        }
    }
    energy = block_sum(parts, energy);
    // also false for a change that is not a number
    const bool accept = energy <= 0.0 || v.uniform[index] < exp(-beta * energy);
    for (int side = 0; side < 2; ++side) {
        for (std::int64_t p = rows[side].begin + t; p < rows[side].end; p += kThreads) {
            if (!pair_at(v, rows[side], p, j, r)) continue;
            if (v.owner[j] == static_cast<int>(p - rows[side].begin) + side * before_b) {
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

// The number of pairs of each atom.
__global__ void count_pairs(View v, double* pairs) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= v.n) return;
    const Row row = row_of(v, i);
    int count = 0;
    std::int32_t j;
    double r;
    for (std::int64_t p = row.begin; p < row.end; ++p) count += pair_at(v, row, p, j, r);
    pairs[i] = count;
}

// The pairs of places near enough, of atoms that may move, each once, as the
// numbers of their atoms by the caller, the smaller in the upper half: how
// many each atom has, or, with keys, the pairs in any order. Before any swap,
// when origin gives the atom of the caller at each place.
__global__ void near_pairs(View v, const std::uint8_t* mask, double distance, double* pairs,
                           Word* found, Word* keys) {
    const std::int64_t p = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= v.n) return;
    const std::int32_t i = v.origin[p];
    int count = 0;
    if (mask == nullptr || mask[i] != 0) {
        const Row row = row_of(v, p);
        std::int32_t q;
        double r;
        for (std::int64_t k = row.begin; k < row.end; ++k) {
            if (!pair_at(v, row, k, q, r) || !(r < distance)) continue;
            const std::int32_t j = v.origin[q];
            if (j <= i || (mask != nullptr && mask[j] == 0)) continue;
            ++count;
            if (keys != nullptr) {
                keys[atomicAdd(found, Word{1})] = static_cast<Word>(i) << 32 | static_cast<Word>(j);
            }
        }
    }
    if (keys == nullptr) pairs[p] = count;
}

// The places of the pairs, sorted by their atoms.
__global__ void near_places(std::int64_t near, const Word* keys, const std::int32_t* where,
                            std::int32_t* first, std::int32_t* second) {
    const std::int64_t k = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= near) return;
    first[k] = where[keys[k] >> 32];
    second[k] = where[keys[k] & 0xffffffffu];
}

// The atoms of the caller where the device has them, original[p] at place p or
// in its own order: the place of each, their species by place, and what sorts
// them into the lists, their species or, for one that may not move, none.
__global__ void arrange(std::int64_t n, const std::int32_t* original, const std::int32_t* kinds_of,
                        const std::uint8_t* mask, int none, std::int32_t* where,
                        std::int32_t* species, std::int32_t* origin, std::int32_t* keys,
                        std::int32_t* atoms) {
    const std::int64_t p = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= n) return;
    const std::int32_t i = original == nullptr ? static_cast<std::int32_t>(p) : original[p];
    where[i] = static_cast<std::int32_t>(p);
    species[p] = kinds_of[i];
    origin[p] = i;
    keys[p] = mask == nullptr || mask[p] != 0 ? kinds_of[p] : none;
    atoms[p] = static_cast<std::int32_t>(p);
}

// The lists from the atoms of the caller sorted, and the place of each in them.
__global__ void enlist(std::int64_t movable, const std::int32_t* atoms, const std::int32_t* where,
                       std::int32_t* members, std::int32_t* place) {
    const std::int64_t k = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= movable) return;
    const std::int32_t p = where[atoms[k]];
    members[k] = p;
    place[p] = static_cast<std::int32_t>(k);
}

// Values by place in the order of the caller.
__global__ void by_caller(std::int64_t n, const std::int32_t* where, const std::int32_t* in,
                          std::int32_t* out) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[where[i]];
}

// The atoms of the dynamics traded: at each place the species, the mass and
// the velocity of the atom now there.
__global__ void traded(std::int64_t n, const std::int32_t* where, const std::int32_t* origin,
                       const std::int32_t* species, const double* v, const double* m,
                       double* v_new, double* m_new, std::int32_t* species_new, double4a* x) {
    const std::int64_t p = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= n) return;
    const std::int64_t from = where[origin[p]];
    for (int k = 0; k < 3; ++k) v_new[3 * p + k] = v[3 * from + k];
    m_new[p] = m[from];
    species_new[p] = species[p];
    x[p].w = static_cast<double>(species[p]);
}

}  // namespace

struct SwapChain::Impl {
    std::uint64_t seed;
    std::vector<int> kinds;  // the pairs of species, two each
    int elements;
    double cutoff, rho_max, max_distance;
    Buffer<std::uint8_t> trade;
    std::int64_t near = 0;
    Buffer<Word> near_found, near_keys, near_sorted;
    Buffer<std::int32_t> near_first, near_second;
    DeviceRows<double> pairs, embedding;
    Buffer<int> density, pair, kind;

    std::int64_t n = 0, size = 1;
    Buffer<std::int64_t> offsets;  // the pairs of a list of the host
    Buffer<std::int32_t> neighbors;
    Buffer<double> distances;
    // The atoms and the list of the dynamics, which hold their pairs until the
    // atoms move; null for a list of the host.
    const Atoms::Impl* atoms = nullptr;
    Neighbors::Impl* list = nullptr;
    Box box{};
    Buffer<unsigned char> scratch;
    // the place on the device of each atom of the caller
    Buffer<std::int32_t> where;
    Buffer<std::int32_t> kinds_of, keys, keys_sorted, sorted;  // to make the lists
    Buffer<std::uint8_t> may;
    std::uint64_t version = 0, serial = 0;  // of the atoms and the list of the dynamics
    std::vector<std::int32_t> starts;
    Buffer<std::int32_t> device_starts, members, place, species, origin;
    Buffer<Word> claims;
    std::uint64_t round = monte_carlo::kLastRound;
    Buffer<double> rho, added, energies;
    Buffer<int> owner;
    Buffer<std::int32_t> first, second;
    Buffer<double> uniform, changes;
    Buffer<std::int64_t> kept, attempted, accepted;
    Buffer<double> velocities, masses;  // room for those traded

    View view() {
        const bool own = list == nullptr;
        return View{n, own ? offsets.data() : nullptr,
                    own ? neighbors.data() : list->rows.data(), distances.data(),
                    own ? nullptr : list->counts.data(),
                    own ? nullptr : list->local<double>(*atoms, box),
                    own ? Images<double>{} : list->steps<double>(box), own ? 0 : list->most,
                    cutoff * cutoff, pairs.view(),
                    embedding.view(), density.data(), pair.data(), elements, rho_max,
                    static_cast<int>(kinds.size() / 2), kind.data(), device_starts.data(),
                    members.data(), place.data(), near, near_first.data(), near_second.data(),
                    trade.data(), species.data(), origin.data(), claims.data(),
                    rho.data(), added.data(), owner.data(), first.data(), second.data(),
                    uniform.data(), kept.data(), attempted.data(), accepted.data(), changes.data()};
    }

    // The atoms that may move into their lists, in the order of the caller,
    // which the draws go by; species_of their species in that order, original
    // the atom of the caller at each place on the device, null for its order.
    void start(const std::int32_t* species_of, const std::uint8_t* mask,
               const std::int32_t* original) {
        const auto count = static_cast<std::size_t>(n);
        starts.assign(static_cast<std::size_t>(elements) + 1, 0);
        for (std::size_t i = 0; i < count; ++i) {
            if (species_of[i] < 0 || species_of[i] >= elements) {
                throw std::invalid_argument("a species index is outside the potential");
            }
            if (mask == nullptr || mask[i] != 0) ++starts[species_of[i] + 1];
        }
        for (int s = 0; s < elements; ++s) starts[s + 1] += starts[s];
        for (const int s : kinds) {
            if (starts[s] == starts[s + 1]) {
                throw std::invalid_argument("a pair of species has no atoms to swap");
            }
        }
        const std::int64_t movable = starts.back();
        device_starts.upload(starts.data(), starts.size());
        kinds_of.upload(species_of, count);
        if (mask != nullptr) may.upload(mask, count);
        for (auto* buffer : {&where, &species, &origin, &keys, &keys_sorted, &sorted, &members,
                             &place}) {
            buffer->resize(count);
        }
        // members holds the atoms to sort until the lists are made in it
        arrange<<<blocks(n), kBlock>>>(n, original, kinds_of.data(),
                                       mask == nullptr ? nullptr : may.data(), elements,
                                       where.data(), species.data(), origin.data(), keys.data(),
                                       members.data());
        MDAPY_LAUNCHED();
        int bits = 1;
        while ((elements >> bits) != 0) ++bits;
        std::size_t bytes = 0;  // the sort keeps the order of the atoms of a species
        MDAPY_CUDA(cub::DeviceRadixSort::SortPairs(nullptr, bytes, keys.data(), keys_sorted.data(),
                                                   members.data(), sorted.data(),
                                                   static_cast<int>(n), 0, bits));
        scratch.resize(bytes);
        MDAPY_CUDA(cub::DeviceRadixSort::SortPairs(scratch.data(), bytes, keys.data(),
                                                   keys_sorted.data(), members.data(),
                                                   sorted.data(), static_cast<int>(n), 0, bits));
        enlist<<<blocks(movable), kBlock>>>(movable, sorted.data(), where.data(), members.data(),
                                            place.data());
        MDAPY_LAUNCHED();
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
        count_pairs<<<blocks(n), kBlock>>>(view(), energies.data());
        MDAPY_LAUNCHED();
        double found = 0.0;
        sum_columns(energies.data(), 1, n, &found);
        near = 0;
        if (max_distance != 0.0) find_near(mask == nullptr ? nullptr : may.data());
        resize(monte_carlo::batch_size(movable, static_cast<std::int64_t>(found), n));
    }

    // The pairs of places near enough, in the order of the processor.
    void find_near(const std::uint8_t* mask) {
        near_pairs<<<blocks(n), kBlock>>>(view(), mask, max_distance, energies.data(), nullptr,
                                          nullptr);
        MDAPY_LAUNCHED();
        double pairs = 0.0;
        sum_columns(energies.data(), 1, n, &pairs);
        if (pairs > 0x7fffffff) {
            throw std::invalid_argument("more than 2^31 - 1 pairs of neighbors");
        }
        const auto count = static_cast<std::size_t>(pairs);
        if (count == 0) return;
        near_found.resize(1);
        near_found.zero();
        near_keys.resize(count);
        near_sorted.resize(count);
        near_first.resize(count);
        near_second.resize(count);
        near_pairs<<<blocks(n), kBlock>>>(view(), mask, max_distance, nullptr, near_found.data(),
                                          near_keys.data());
        MDAPY_LAUNCHED();
        int bits = 33;  // of the larger number below, the smaller above
        while (bits < 64 && (n >> (bits - 32)) != 0) ++bits;
        std::size_t bytes = 0;
        MDAPY_CUDA(cub::DeviceRadixSort::SortKeys(nullptr, bytes, near_keys.data(),
                                                  near_sorted.data(), static_cast<int>(count), 0,
                                                  bits));
        scratch.resize(bytes);
        MDAPY_CUDA(cub::DeviceRadixSort::SortKeys(scratch.data(), bytes, near_keys.data(),
                                                  near_sorted.data(), static_cast<int>(count), 0,
                                                  bits));
        near = static_cast<std::int64_t>(count);
        near_places<<<blocks(near), kBlock>>>(near, near_sorted.data(), where.data(),
                                              near_first.data(), near_second.data());
        MDAPY_LAUNCHED();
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
        kept.resize(count);
        attempted.resize(count);
        accepted.resize(count);
    }

    void need_atoms() const {
        if (n == 0) throw std::logic_error("the swaps have no atoms yet");
        if (list != nullptr && (version != atoms->version || serial != list->serial)) {
            throw std::logic_error("the atoms are not where the swaps have them");
        }
    }

    // Values by place into host memory in the order of the caller.
    void read(const Buffer<std::int32_t>& values, std::int32_t* out) {
        by_caller<<<blocks(n), kBlock>>>(n, where.data(), values.data(), sorted.data());
        MDAPY_LAUNCHED();
        sorted.download(out, static_cast<std::size_t>(n));
    }

    void refresh() {
        densities<<<blocks(n), kBlock>>>(view(), energies.data());
        MDAPY_LAUNCHED();
    }
};

SwapChain::SwapChain(const calculators::EamPotential& p,
                     const std::vector<std::pair<int, int>>& pairs, std::uint64_t seed,
                     double max_distance)
    : impl_(std::make_unique<Impl>()) {
    Impl& s = *impl_;
    s.seed = seed;
    s.elements = p.elements;
    s.cutoff = p.cutoff;
    s.rho_max = p.rho_max;
    s.max_distance = max_distance;
    if (!(max_distance >= 0.0 && max_distance <= p.cutoff)) {
        throw std::invalid_argument("the distance of neighbors is beyond the cutoff");
    }
    const auto elements = static_cast<std::size_t>(p.elements);
    std::vector<std::uint8_t> trade(elements * elements, 0);
    if (pairs.empty()) {
        throw std::invalid_argument("swaps need a pair of species");
    }
    for (const auto& [one, other] : pairs) {
        if (one < 0 || other < 0 || one >= p.elements || other >= p.elements || one == other) {
            throw std::invalid_argument("a pair of species has no atoms to swap");
        }
        s.kinds.push_back(one);
        s.kinds.push_back(other);
        trade[one * p.elements + other] = trade[other * p.elements + one] = 1;
    }
    s.trade.upload(trade.data(), trade.size());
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
    s.atoms = nullptr;
    s.list = nullptr;
    s.offsets.upload(rows.offsets.data(), rows.offsets.size());
    s.neighbors.upload(narrow.data(), narrow.size());
    s.distances.upload(rows.distances.data(), rows.distances.size());
    s.start(species, mask, nullptr);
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
    s.atoms = &a;
    s.list = &l;
    s.box = box;
    s.version = a.version;
    s.serial = l.serial;
    s.start(species, mask, a.original.size() == 0 ? nullptr : a.original.data());
}

void SwapChain::trade(Atoms& atoms) {
    Impl& s = *impl_;
    Atoms::Impl& a = atoms.impl();
    s.need_atoms();
    if (s.atoms != &a) throw std::logic_error("the swaps are of other atoms");
    s.velocities.resize(a.velocities.size());
    s.masses.resize(a.masses.size());
    traded<<<blocks(s.n), kBlock>>>(s.n, s.where.data(), s.origin.data(), s.species.data(),
                                    a.velocities.data(), a.masses.data(), s.velocities.data(),
                                    s.masses.data(), a.species.data(), a.x.data());
    MDAPY_LAUNCHED();
    a.velocities.swap(s.velocities);
    a.masses.swap(s.masses);
    ++a.version;
}

std::int64_t SwapChain::atoms() const { return impl_->n; }

std::int64_t SwapChain::near() const { return impl_->near; }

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
    if (s.max_distance != 0.0 && s.near == 0) {
        throw std::invalid_argument("no two atoms are near enough to swap");
    }
    s.refresh();
    s.kept.zero();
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
    std::vector<std::int64_t> kept(count), attempted(count), accepted(count);
    std::vector<double> changes(count);
    s.kept.download(kept.data(), count);
    s.attempted.download(attempted.data(), count);
    s.accepted.download(accepted.data(), count);
    s.changes.download(changes.data(), count);
    monte_carlo::SwapCounts counts;
    counts.drawn = batches * s.size;
    for (std::size_t k = 0; k < count; ++k) {
        counts.kept += kept[k];
        counts.attempted += attempted[k];
        counts.accepted += accepted[k];
        counts.energy += changes[k];
    }
    return counts;
}

void SwapChain::species(std::int32_t* out) const { impl_->read(impl_->species, out); }

void SwapChain::origin(std::int64_t* out) const {
    std::vector<std::int32_t> atoms(static_cast<std::size_t>(impl_->n));
    impl_->read(impl_->origin, atoms.data());
    std::copy(atoms.begin(), atoms.end(), out);
}

}  // namespace mdapy::cuda
