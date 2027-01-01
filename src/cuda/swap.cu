// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The Monte Carlo of swaps on the device: the draws, the claims and the
// decisions of monte_carlo/swap.h, where the rule and its balance are
// explained. Each block of threads takes one swap of a batch and shares the
// neighbors of its two atoms; a batch is two kernels, as every claim is made
// before any is read, the second that of the potential (swap.cuh). All in
// double precision.
//
// And the changes of element of monte_carlo/semi_grand.h, with the same claims.
// The energy changes of a batch are computed on the device. The decisions are
// one after the other, as each depends on the numbers of atoms that the ones
// before it left: the processor makes them, by its own rule, from a few numbers
// of each change, which takes less time than one thread of the device would. The
// device then writes what is kept of those made.
//
// And the atoms that come and go of monte_carlo/exchange.h, whose rounds are made
// by the processor from energy changes of the device.

#include <algorithm>
#include <stdexcept>
#include <vector>

#include "cuda/primitives.cuh"
#include "cuda/swap.cuh"
#include "monte_carlo/semi_grand.h"
#include "neighbor/frame.h"

namespace mdapy::cuda {

namespace {

constexpr int kThreads = 64;  // of a swap
constexpr std::int64_t kSingles = 1024;  // changes of single atoms at once

// The swaps of a batch and, unless it has only one, their claims.
__global__ void draw(SwapView v, std::uint64_t seed, std::uint64_t batch, std::uint64_t round,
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
        const SwapRow row = row_of(v, i);
        for (std::int64_t p = row.begin + t; p < row.end; p += kThreads) {
            if (pair_at(v, row, p, j, r)) atomicMin(&v.claims[j], mine);
        }
    }
}

// A batch of changes of element: the places, the species of the set and the
// number in the set of each species, -1 outside.
struct ChangeView {
    std::int64_t places;
    const std::int32_t* place;
    int set_size;
    const std::int32_t* set;
    const std::int32_t* member;
};

// What decides a change but its energy: the largest rise of W it is accepted
// at, and its element before and after by their numbers in the set, from -1 for
// one that did not hold what it claimed.
struct Offer {
    double most;
    std::int32_t from, to;
};

// The places of the changes of a batch and, unless it has only one, their
// claims.
__global__ void draw_changes(SwapView v, ChangeView c, std::uint64_t seed, std::uint64_t batch,
                             std::uint64_t round, bool claim) {
    const int index = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x);
    const random::Block words =
        monte_carlo::change_words_of(seed, static_cast<std::uint64_t>(index), batch);
    const std::int32_t i = c.place[monte_carlo::below(words.v[1], c.places)];
    if (t == 0) v.first[index] = i;
    if (!claim) return;
    const Word mine = monte_carlo::claim_of(round, index);
    if (t == 0) atomicMin(&v.claims[i], mine);
    const SwapRow row = row_of(v, i);
    std::int32_t j;
    double r;
    for (std::int64_t p = row.begin + t; p < row.end; p += kThreads) {
        if (pair_at(v, row, p, j, r)) atomicMin(&v.claims[j], mine);
    }
}

// Which of them hold all they claimed, and what these are.
__global__ void hold_changes(SwapView v, ChangeView c, std::uint64_t seed, std::uint64_t batch,
                             std::uint64_t round, double kt, bool claimed, Offer* offers) {
    __shared__ int lost;
    const int index = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x);
    const std::int32_t i = v.first[index];
    if (t == 0) lost = 0;
    MDAPY_SYNC_BLOCK();
    if (claimed) {
        const Word mine = monte_carlo::claim_of(round, index);
        bool missed = t == 0 && v.claims[i] != mine;
        const SwapRow row = row_of(v, i);
        std::int32_t j;
        double r;
        for (std::int64_t p = row.begin + t; p < row.end; p += kThreads) {
            if (pair_at(v, row, p, j, r)) missed = missed || v.claims[j] != mine;
        }
        if (missed) lost = 1;
        MDAPY_SYNC_BLOCK();
    }
    if (t != 0) return;
    if (lost != 0) {
        v.first[index] = -1;
        offers[index].from = -1;
        return;
    }
    const random::Block words =
        monte_carlo::change_words_of(seed, static_cast<std::uint64_t>(index), batch);
    const int from = c.member[v.species[i]];
    const auto step = static_cast<int>(monte_carlo::below(words.v[0], c.set_size - 1)) + 1;
    const int to = (from + step) % c.set_size;
    v.second[index] = c.set[to];
    offers[index] = Offer{-kt * log(random::open_uniform(words.v[3])), from, to};
}

// The atoms changed by the changes made.
__global__ void make_changes(SwapView v, std::int64_t count, const std::uint8_t* made) {
    const std::int64_t k = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k < count && made[k] != 0) v.species[v.first[k]] = v.second[k];
}

// The number of pairs of each atom.
__global__ void count_pairs(SwapView v, double* pairs) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= v.n) return;
    const SwapRow row = row_of(v, i);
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
__global__ void near_pairs(SwapView v, const std::uint8_t* mask, double distance, double* pairs,
                           Word* found, Word* keys) {
    const std::int64_t p = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= v.n) return;
    const std::int32_t i = v.origin[p];
    int count = 0;
    if (mask == nullptr || mask[i] != 0) {
        const SwapRow row = row_of(v, p);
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

// The places of atoms of the caller.
__global__ void places_of(std::int64_t count, const std::int32_t* where, const std::int32_t* atoms,
                          std::int32_t* places) {
    const std::int64_t k = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k < count) places[k] = where[atoms[k]];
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
    int nothing = -1;
    double cutoff, max_distance;
    std::unique_ptr<DeviceSwapEnergy> energy;
    Buffer<std::uint8_t> trade;
    std::int64_t near = 0;
    Buffer<Word> near_found, near_keys, near_sorted;
    Buffer<std::int32_t> near_first, near_second;
    Buffer<int> kind;

    std::int64_t n = 0, size = 1;
    std::int64_t pairs = 0;  // in the rows of all atoms
    Buffer<std::int64_t> offsets;  // the pairs of a list of the host
    Buffer<std::int32_t> neighbors;
    // their distances, or for the directions the positions and the images
    Buffer<double> distances;
    Buffer<double4a> positions;
    Buffer<std::int8_t> shifts;
    Images<double> vectors{};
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
    Buffer<double> energies;
    Buffer<std::int32_t> first, second;
    Buffer<double> uniform, changes;
    Buffer<std::int64_t> kept, attempted, accepted;
    Buffer<double> velocities, masses;  // room for those traded
    // of changes of single atoms
    Buffer<std::int32_t> single_atoms, single_places, single_species;
    Buffer<double> single_changes;
    Buffer<std::uint8_t> all_made;

    SwapView view() {
        SwapView v{};
        v.n = n;
        v.nothing = nothing;
        if (list == nullptr) {
            v.offsets = offsets.data();
            v.neighbors = neighbors.data();
            if (energy->directions()) {
                v.shifts = shifts.data();
                v.x = positions.data();
                v.images = vectors;
            } else {
                v.distances = distances.data();
            }
        } else {
            v.neighbors = list->rows.data();
            v.counts = list->counts.data();
            v.x = list->local<double>(*atoms, box);
            v.images = list->steps<double>(box);
            v.most = list->most;
        }
        v.cutsq = cutoff * cutoff;
        v.elements = elements;
        v.kinds = static_cast<int>(kinds.size() / 2);
        v.kind = kind.data();
        v.starts = device_starts.data();
        v.members = members.data();
        v.place = place.data();
        v.near = near;
        v.near_first = near_first.data();
        v.near_second = near_second.data();
        v.trade = trade.data();
        v.species = species.data();
        v.origin = origin.data();
        v.claims = claims.data();
        v.first = first.data();
        v.second = second.data();
        v.uniform = uniform.data();
        v.kept = kept.data();
        v.attempted = attempted.data();
        v.accepted = accepted.data();
        v.changes = changes.data();
        return v;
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
        energies.resize(count);
        energy->start(view(), energies.data());
        count_pairs<<<blocks(n), kBlock>>>(view(), energies.data());
        MDAPY_LAUNCHED();
        double found = 0.0;
        sum_columns(energies.data(), 1, n, &found);
        pairs = static_cast<std::int64_t>(found);
        near = 0;
        if (max_distance != 0.0) find_near(mask == nullptr ? nullptr : may.data());
        resize(monte_carlo::batch_size(movable, pairs, n));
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
        energy->refresh(view(), energies.data());
    }

    // The atoms at their places with a list of the host, rows its pairs within the
    // cutoff; before start.
    void hold(const monte_carlo::Rows& rows, std::int64_t count_of, const double* positions_of,
              const double* matrix, const std::int64_t* all_offsets,
              const index_t* all_neighbors, const std::int8_t* all_shifts);

    // The energy changes, after refresh, of count changes of single atoms, each alone,
    // some at a time, into out; or, without it, the changes made, of which no two
    // touch an atom.
    void single(std::int64_t count, const std::int32_t* which, const std::int32_t* to,
                double* out) {
        SwapView v = view();
        for (std::int64_t begin = 0; begin < count; begin += kSingles) {
            const std::int64_t some = std::min(kSingles, count - begin);
            const auto room = static_cast<std::size_t>(some);
            single_atoms.upload(which + begin, room);
            single_species.upload(to + begin, room);
            single_places.resize(room);
            single_changes.resize(room);
            places_of<<<blocks(some), kBlock>>>(some, where.data(), single_atoms.data(),
                                                single_places.data());
            MDAPY_LAUNCHED();
            v.first = single_places.data();
            v.second = single_species.data();
            v.changes = single_changes.data();
            const auto moves = static_cast<unsigned>(some);
            if (out != nullptr) {
                energy->single(v, moves);
                single_changes.download(out + begin, room);
                continue;
            }
            all_made.resize(room);
            MDAPY_CUDA(cudaMemset(all_made.data(), 1, room));
            energy->single(v, moves, [&](unsigned, unsigned) { return all_made.data(); });
            make_changes<<<blocks(some), kBlock>>>(v, some, all_made.data());
            MDAPY_LAUNCHED();
        }
    }

    // What the chain needs whatever the potential, of so many elements.
    void prepare(int count, double reach, const std::vector<std::pair<int, int>>& pairs,
                 std::uint64_t number, double distance, bool last_is_nothing) {
        seed = number;
        elements = count;
        nothing = last_is_nothing ? count - 1 : -1;
        cutoff = reach;
        max_distance = distance;
        if (!(distance >= 0.0 && distance <= reach)) {
            throw std::invalid_argument("the distance of neighbors is beyond the cutoff");
        }
        std::vector<std::uint8_t> trades(static_cast<std::size_t>(count) * count, 0);
        for (const auto& [one, other] : pairs) {
            if (one < 0 || other < 0 || one >= count || other >= count || one == other) {
                throw std::invalid_argument("a pair of species has no atoms to swap");
            }
            kinds.push_back(one);
            kinds.push_back(other);
            trades[one * count + other] = trades[other * count + one] = 1;
        }
        trade.upload(trades.data(), trades.size());
        if (!kinds.empty()) kind.upload(kinds.data(), kinds.size());
    }
};

SwapChain::SwapChain(const calculators::EamPotential& potential,
                     const std::vector<std::pair<int, int>>& pairs, std::uint64_t seed,
                     double max_distance, bool nothing)
    : impl_(std::make_unique<Impl>()) {
    impl_->prepare(potential.elements, potential.cutoff, pairs, seed, max_distance, nothing);
    impl_->energy = make_eam_swaps(potential);
}

SwapChain::SwapChain(const calculators::NepModel& model,
                     const std::vector<std::pair<int, int>>& pairs, std::uint64_t seed,
                     double max_distance, bool nothing)
    : impl_(std::make_unique<Impl>()) {
    impl_->prepare(model.types, model.cutoff(), pairs, seed, max_distance, nothing);
    impl_->energy = make_nep_swaps(model);
}

SwapChain::SwapChain(const calculators::MirapModel& model,
                     const std::vector<std::pair<int, int>>& pairs, std::uint64_t seed,
                     double max_distance, Precision precision, std::int64_t at_once, int team,
                     bool nothing)
    : impl_(std::make_unique<Impl>()) {
    impl_->prepare(model.types, model.cutoff(), pairs, seed, max_distance, nothing);
    impl_->energy = make_mirap_swaps(model, precision, at_once, team);
}

SwapChain::~SwapChain() = default;

void SwapChain::place(std::int64_t n, const std::int32_t* species, const double* positions,
                      const double* matrix, const std::int64_t* offsets,
                      const index_t* neighbors, const std::int8_t* shifts,
                      const std::uint8_t* mask) {
    impl_->hold(monte_carlo::rows_within(impl_->cutoff, n, positions, matrix, offsets, neighbors,
                                         shifts),
                n, positions, matrix, offsets, neighbors, shifts);
    impl_->start(species, mask, nullptr);
}

void SwapChain::Impl::hold(const monte_carlo::Rows& rows, std::int64_t count_of,
                           const double* positions_of, const double* matrix,
                           const std::int64_t* all_offsets, const index_t* all_neighbors,
                           const std::int8_t* all_shifts) {
    Impl& s = *this;
    const std::vector<std::int32_t> narrow(rows.neighbors.begin(), rows.neighbors.end());
    s.n = count_of;
    s.atoms = nullptr;
    s.list = nullptr;
    s.offsets.upload(rows.offsets.data(), rows.offsets.size());
    s.neighbors.upload(narrow.data(), narrow.size());
    if (s.energy->directions()) {
        // the images of the pairs of the rows, in the order rows_within keeps
        std::vector<std::int8_t> images;
        images.reserve(3 * rows.neighbors.size());
        for (std::int64_t i = 0; i < s.n; ++i) {
            for (std::int64_t p = all_offsets[i]; p < all_offsets[i + 1]; ++p) {
                double v[3];
                const auto j = static_cast<std::int64_t>(all_neighbors[p]);
                const double r2 = neighbor::pair_vector(positions_of + 3 * i, positions_of + 3 * j,
                                                        all_shifts + 3 * p, matrix, v);
                if (r2 < s.cutoff * s.cutoff) {
                    images.insert(images.end(), all_shifts + 3 * p, all_shifts + 3 * p + 3);
                }
            }
        }
        std::vector<double4a> at(static_cast<std::size_t>(s.n));
        for (std::size_t i = 0; i < at.size(); ++i) {
            const double* x = positions_of + 3 * i;
            at[i] = double4a{x[0], x[1], x[2], 0.0};
        }
        s.shifts.upload(images.data(), images.size());
        s.positions.upload(at.data(), at.size());
        std::copy(matrix, matrix + 9, s.vectors.h);
    } else {
        s.distances.upload(rows.distances.data(), rows.distances.size());
    }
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

void SwapChain::changes(std::int64_t count, const std::int64_t* atoms, const std::int32_t* to,
                        double* out) {
    Impl& s = *impl_;
    s.need_atoms();
    std::vector<std::int32_t> narrow(static_cast<std::size_t>(count));
    for (std::int64_t k = 0; k < count; ++k) {
        if (atoms[k] < 0 || atoms[k] >= s.n || to[k] < 0 || to[k] >= s.elements) {
            throw std::invalid_argument("no such atom or species");
        }
        narrow[static_cast<std::size_t>(k)] = static_cast<std::int32_t>(atoms[k]);
    }
    s.refresh();
    s.single(count, narrow.data(), to, out);
}

monte_carlo::SwapCounts SwapChain::run(std::int64_t batches, std::int64_t first, double kt) {
    Impl& s = *impl_;
    s.need_atoms();
    if (!(kt > 0.0) || batches < 0) {
        throw std::invalid_argument("swaps need a positive temperature");
    }
    if (s.kinds.empty()) throw std::invalid_argument("swaps need a pair of species");
    if (s.max_distance != 0.0 && s.near == 0) {
        throw std::invalid_argument("no two atoms are near enough to swap");
    }
    s.refresh();
    s.kept.zero();
    s.attempted.zero();
    s.accepted.zero();
    s.changes.zero();
    const SwapView v = s.view();
    const double beta = 1.0 / kt;
    const auto swaps = static_cast<unsigned>(s.size);
    const bool claim = s.size > 1;
    for (std::int64_t batch = 0; batch < batches; ++batch) {
        draw<<<swaps, kThreads>>>(v, s.seed, static_cast<std::uint64_t>(first + batch), s.round,
                                  claim);
        s.energy->decide(v, swaps, beta, s.round, claim);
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

struct ChangeChain::Impl {
    SwapChain::Impl* chain;
    std::vector<int> set;
    std::vector<std::int32_t> member;
    Buffer<std::int32_t> device_set, device_member, place;
    std::int64_t places = 0;
    std::vector<std::int64_t> numbers;
    Buffer<Offer> device_offers;
    Buffer<std::uint8_t> device_made;
    std::vector<Offer> offers;
    std::vector<double> energies;
    std::vector<std::uint8_t> made;

    // The places, in the order of the caller, after the chain took its atoms.
    void start(const std::int32_t* species, const std::uint8_t* mask) {
        SwapChain::Impl& s = *chain;
        std::vector<std::int32_t> atoms;
        numbers.assign(set.size(), 0);
        for (std::int64_t i = 0; i < s.n; ++i) {
            const std::int32_t m = member[species[i]];
            if (m < 0 || (mask != nullptr && mask[i] == 0)) continue;
            atoms.push_back(static_cast<std::int32_t>(i));
            ++numbers[m];
        }
        places = static_cast<std::int64_t>(atoms.size());
        if (places == 0) throw std::invalid_argument("no atom may change its element");
        s.sorted.upload(atoms.data(), atoms.size());
        place.resize(atoms.size());
        places_of<<<blocks(places), kBlock>>>(places, s.where.data(), s.sorted.data(),
                                              place.data());
        MDAPY_LAUNCHED();
        resize(monte_carlo::change_batch_size(places, s.pairs, s.n));
    }

    void resize(std::int64_t size) {
        chain->resize(size);
        const auto count = static_cast<std::size_t>(size);
        device_offers.resize(count);
        device_made.resize(count);
        offers.resize(count);
        energies.resize(count);
        made.resize(count);
    }

    ChangeView view() const {
        return ChangeView{places, place.data(), static_cast<int>(set.size()), device_set.data(),
                          device_member.data()};
    }
};

ChangeChain::ChangeChain(SwapChain& chain, std::vector<int> set) : impl_(std::make_unique<Impl>()) {
    Impl& c = *impl_;
    c.chain = chain.impl_.get();
    c.member.assign(static_cast<std::size_t>(c.chain->elements), -1);
    for (std::size_t k = 0; k < set.size(); ++k) {
        if (set[k] < 0 || set[k] >= c.chain->elements || c.member[set[k]] >= 0) {
            throw std::invalid_argument("the set needs different species of the potential");
        }
        c.member[set[k]] = static_cast<std::int32_t>(k);
    }
    if (set.size() < 2) throw std::invalid_argument("changes of element need two species");
    c.device_set.upload(set.data(), set.size());
    c.device_member.upload(c.member.data(), c.member.size());
    c.set = std::move(set);
}

ChangeChain::~ChangeChain() = default;

void ChangeChain::start(const std::int32_t* species, const std::uint8_t* mask) {
    impl_->start(species, mask);
}

std::int64_t ChangeChain::size() const { return impl_->chain->size; }

void ChangeChain::set_size(std::int64_t size) {
    if (size < 1 || size > 0x7fffffff) {
        throw std::invalid_argument("a batch needs from 1 to 2^31 - 1 changes");
    }
    impl_->resize(size);
}

std::int64_t ChangeChain::atoms() const { return impl_->chain->n; }

const std::vector<std::int64_t>& ChangeChain::numbers() const { return impl_->numbers; }

void ChangeChain::members(std::int32_t* out) const {
    Impl& c = *impl_;
    c.chain->read(c.chain->species, out);
    for (std::int64_t i = 0; i < c.chain->n; ++i) out[i] = c.member[out[i]];
}

monte_carlo::ChangeCounts ChangeChain::run(std::int64_t batches, std::int64_t first, double kt,
                                           const monte_carlo::Weights& weights) {
    Impl& c = *impl_;
    SwapChain::Impl& s = *c.chain;
    s.need_atoms();
    if (!(kt > 0.0) || batches < 0) {
        throw std::invalid_argument("changes of element need a positive temperature");
    }
    if (weights.gains.size() != c.set.size() || weights.stiffness.size() != c.set.size() ||
        weights.targets.size() != c.set.size()) {
        throw std::invalid_argument("a weight for each species of the set");
    }
    s.refresh();
    const SwapView v = s.view();
    const ChangeView view = c.view();
    const auto size = static_cast<unsigned>(s.size);
    const bool claim = s.size > 1;
    monte_carlo::ChangeCounts counts;
    counts.drawn = batches * s.size;
    for (std::int64_t batch = 0; batch < batches; ++batch) {
        const auto number = static_cast<std::uint64_t>(first + batch);
        draw_changes<<<size, kThreads>>>(v, view, s.seed, number, s.round, claim);
        hold_changes<<<size, kThreads>>>(v, view, s.seed, number, s.round, kt, claim,
                                         c.device_offers.data());
        MDAPY_LAUNCHED();
        bool read = false;
        const auto decided = [&](unsigned from, unsigned to) -> const std::uint8_t* {
            if (!read) c.device_offers.download(c.offers.data(), size);
            read = true;
            const std::size_t count = to - from;
            MDAPY_CUDA(cudaMemcpy(c.energies.data() + from, s.changes.data() + from,
                                  count * sizeof(double), cudaMemcpyDeviceToHost));
            std::int64_t accepted = 0;
            for (unsigned k = from; k < to; ++k) {
                const Offer& offer = c.offers[k];
                c.made[k] = 0;
                if (offer.from < 0) continue;
                const auto a = static_cast<std::size_t>(offer.from);
                const auto b = static_cast<std::size_t>(offer.to);
                ++counts.attempted;
                // false for a change that is not a number
                if (!(monte_carlo::rise_of(c.energies[k], a, b, weights, c.numbers) <
                      offer.most)) {
                    continue;
                }
                c.made[k] = 1;
                ++accepted;
                --c.numbers[a];
                ++c.numbers[b];
                counts.energy += c.energies[k];
            }
            counts.accepted += accepted;
            if (accepted == 0) return nullptr;
            MDAPY_CUDA(cudaMemcpy(c.device_made.data() + from, c.made.data() + from, count,
                                  cudaMemcpyHostToDevice));
            return c.device_made.data();
        };
        const std::int64_t before = counts.accepted;
        c.device_made.zero();
        s.energy->single(v, size, decided);
        if (counts.accepted != before) {
            make_changes<<<blocks(s.size), kBlock>>>(v, s.size, c.device_made.data());
            MDAPY_LAUNCHED();
        }
        if (--s.round == 0) s.unclaim();  // after 2^32 batches the claims start again
    }
    return counts;
}

struct ExchangeChain::Impl {
    SwapChain* chain;
    std::uint64_t seed;
    int gas = 0;
    bool fresh = false;  // whether what is kept was computed from the species
    monte_carlo::Rows rows;
    std::unique_ptr<monte_carlo::ExchangePoints> points;
    std::vector<std::int32_t> species, which, to;

    // The moves as the device takes them.
    void take(const std::vector<monte_carlo::Move>& moves) {
        which.clear();
        to.clear();
        for (const monte_carlo::Move& move : moves) {
            which.push_back(static_cast<std::int32_t>(move.a));
            to.push_back(move.to_a);
        }
    }
};

ExchangeChain::ExchangeChain(SwapChain& chain, std::uint64_t seed)
    : impl_(std::make_unique<Impl>()) {
    if (chain.impl_->nothing < 0) {
        throw std::invalid_argument("atoms that come and go need a potential with nothing");
    }
    impl_->chain = &chain;
    impl_->seed = seed;
}

ExchangeChain::~ExchangeChain() = default;

void ExchangeChain::place(std::int64_t n, const std::int32_t* species, const double* positions,
                          const double* matrix, const double* origin, const bool* pbc,
                          const std::int64_t* offsets, const index_t* neighbors,
                          const std::int8_t* shifts, int gas, const std::uint8_t* points) {
    Impl& e = *impl_;
    SwapChain::Impl& s = *e.chain->impl_;
    if (gas < 0 || gas >= s.nothing) {
        throw std::invalid_argument("the gas needs a species of the potential");
    }
    for (std::int64_t i = 0; i < n; ++i) {
        if ((points == nullptr || points[i] != 0) && species[i] != gas && species[i] != s.nothing) {
            throw std::invalid_argument("a point that comes and goes is of the gas or nothing");
        }
    }
    e.rows = monte_carlo::rows_within(s.cutoff, n, positions, matrix, offsets, neighbors, shifts);
    s.hold(e.rows, n, positions, matrix, offsets, neighbors, shifts);
    s.start(species, nullptr, nullptr);
    e.species.assign(species, species + n);
    e.gas = gas;
    e.points = std::make_unique<monte_carlo::ExchangePoints>(n, positions, matrix, origin, pbc,
                                                             s.cutoff, points);
    e.fresh = false;
}

double ExchangeChain::energy() {
    impl_->fresh = true;
    return impl_->chain->energy();
}

monte_carlo::ExchangeCounts ExchangeChain::round(std::uint64_t number, double kt, double log_ratio,
                                                 double min_distance) {
    Impl& e = *impl_;
    SwapChain::Impl& s = *e.chain->impl_;
    s.need_atoms();
    if (!(kt > 0.0)) throw std::invalid_argument("exchanges need a positive temperature");
    if (!e.fresh) s.refresh();
    e.fresh = false;  // from here on by the changes
    monte_carlo::ExchangeEnergies energies;
    energies.changes = [&](const std::vector<monte_carlo::Move>& moves,
                           std::vector<double>& changes) {
        e.take(moves);
        s.single(static_cast<std::int64_t>(moves.size()), e.which.data(), e.to.data(),
                 changes.data());
    };
    energies.make = [&](const std::vector<monte_carlo::Move>& moves) {
        e.take(moves);
        s.single(static_cast<std::int64_t>(moves.size()), e.which.data(), e.to.data(), nullptr);
    };
    return e.points->round(e.rows, e.species.data(), e.gas, s.nothing, e.seed, number, kt,
                           log_ratio, min_distance, energies);
}

const std::vector<std::int32_t>& ExchangeChain::species() const { return impl_->species; }

}  // namespace mdapy::cuda
