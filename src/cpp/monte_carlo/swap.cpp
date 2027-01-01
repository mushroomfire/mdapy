// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "monte_carlo/swap.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <tuple>
#include <utility>

#include "core/philox.h"
#include "monte_carlo/draw.h"
#include "neighbor/frame.h"

namespace mdapy::monte_carlo {

namespace {

constexpr std::int64_t kGrain = 8;  // draws of a chunk
// swaps whose energy changes are computed together: enough for many threads,
// and what they change stays small in memory
constexpr std::int64_t kTogether = 32;

}  // namespace

Rows rows_within(double cutoff, std::int64_t n, const double* positions, const double* matrix,
                 const std::int64_t* offsets, const index_t* neighbors, const std::int8_t* shifts) {
    const double cutoff2 = cutoff * cutoff;
    const auto within = [&](std::int64_t i, std::int64_t p, double& r2) {
        double v[3];
        r2 = neighbor::pair_vector(positions + 3 * i,
                                   positions + 3 * static_cast<std::int64_t>(neighbors[p]),
                                   shifts + 3 * p, matrix, v);
        return r2 < cutoff2;
    };
    Rows rows;
    rows.offsets.assign(static_cast<std::size_t>(n) + 1, 0);
    parallel_for(n, 0, [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t i = begin; i < end; ++i) {
            std::int64_t count = 0;
            double r2;
            for (std::int64_t p = offsets[i]; p < offsets[i + 1]; ++p) {
                count += within(i, p, r2);
            }
            rows.offsets[static_cast<std::size_t>(i) + 1] = count;
        }
    });
    prefix_sum(rows.offsets.data(), n + 1);
    const auto pairs = static_cast<std::size_t>(rows.offsets.back());
    rows.neighbors.resize(pairs);
    rows.distances.resize(pairs);
    parallel_for(n, 0, [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t i = begin; i < end; ++i) {
            auto k = static_cast<std::size_t>(rows.offsets[static_cast<std::size_t>(i)]);
            double r2;
            for (std::int64_t p = offsets[i]; p < offsets[i + 1]; ++p) {
                if (within(i, p, r2)) {
                    rows.neighbors[k] = neighbors[p];
                    rows.distances[k++] = std::sqrt(r2);
                }
            }
        }
    });
    return rows;
}

Directions directions_within(double near, const Rows& rows, const double* positions,
                             const double* matrix, const std::int64_t* offsets,
                             const index_t* neighbors, const std::int8_t* shifts) {
    const auto n = static_cast<std::int64_t>(rows.offsets.size()) - 1;
    Directions directions;
    directions.offsets.assign(rows.offsets.size(), 0);
    parallel_for(n, 0, [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t i = begin; i < end; ++i) {
            for (auto p = rows.offsets[i]; p < rows.offsets[i + 1]; ++p) {
                directions.offsets[i + 1] += rows.distances[p] < near;
            }
        }
    });
    prefix_sum(directions.offsets.data(), n + 1);
    directions.units.resize(3 * static_cast<std::size_t>(directions.offsets[n]));
    parallel_for(n, 0, [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t i = begin; i < end; ++i) {
            double* unit = directions.units.data() + 3 * directions.offsets[i];
            for (auto p = offsets[i]; p < offsets[i + 1]; ++p) {
                double v[3];
                const double r = std::sqrt(neighbor::pair_vector(
                    positions + 3 * i, positions + 3 * static_cast<std::int64_t>(neighbors[p]),
                    shifts + 3 * p, matrix, v));
                if (r < near) {
                    for (int c = 0; c < 3; ++c) *unit++ = v[c] / r;
                }
            }
        }
    });
    return directions;
}

std::int64_t batch_size(std::int64_t movable, std::int64_t pairs, std::int64_t n) {
    // About half of the swaps drawn are kept, and of the most that a batch can
    // keep some four fifths.
    const double around = static_cast<double>(pairs) / static_cast<double>(n) + 1.0;
    return std::max<std::int64_t>(
        1, static_cast<std::int64_t>(static_cast<double>(movable) / (16.0 * around)));
}

EamSwaps::EamSwaps(const calculators::EamPotential& potential, const Rows& rows)
    : potential_(potential),
      rows_(rows),
      rho_(rows.offsets.size() - 1, 0.0),
      added_(rows.offsets.size() - 1, 0.0) {}

double EamSwaps::embedding(int species, double rho) const {
    double value, slope;
    potential_.embedding[static_cast<std::size_t>(species)].evaluate(rho, value, slope);
    return rho > potential_.rho_max ? value + slope * (rho - potential_.rho_max) : value;
}

double EamSwaps::refresh(const std::int32_t* species, const Control& control) {
    const auto n = static_cast<std::int64_t>(rho_.size());
    const auto sum = [&](std::int64_t begin, std::int64_t end) {
        double energy = 0.0;
        for (std::int64_t i = begin; i < end; ++i) {
            const int si = species[i];
            double rho = 0.0, pair = 0.0;
            for (auto p = rows_.offsets[i]; p < rows_.offsets[i + 1]; ++p) {
                const int sj = species[rows_.neighbors[p]];
                if (si == nothing_ || sj == nothing_) continue;
                const double r = rows_.distances[p];
                rho += potential_.density_of(sj, si).value(r);
                pair += potential_.pair_of(si, sj).value(r) / r;
            }
            rho_[i] = rho;
            energy += embedding(si, rho) + 0.5 * pair;
        }
        return energy;
    };
    return parallel_reduce(n, 0, 0.0, sum, [](double a, double b) { return a + b; }, control);
}

double EamSwaps::change(const std::int32_t* species, const Move& move, Trial& trial,
                        double* added) {
    trial.atoms.clear();
    trial.values.clear();
    const int sides = move.sides();
    double energy = 0.0;
    // The atoms of the move: their whole new densities, and their pairs. A pair
    // of a with b, or of either with an image of itself, is in both rows or
    // twice in one: half of it each time.
    for (int side = 0; side < sides; ++side) {
        const std::int64_t i = move.atom(side);
        const int from = species[i], to = move.to(side);
        double rho = 0.0;
        for (auto p = rows_.offsets[i]; p < rows_.offsets[i + 1]; ++p) {
            const auto j = static_cast<std::int64_t>(rows_.neighbors[p]);
            const double r = rows_.distances[p];
            const int before = species[j], after = move.after(species, j);
            const bool inside = move.holds(j);
            if (before == nothing_ && !inside) continue;
            rho += potential_.density_of(after, to).value(r);
            energy += (inside ? 0.5 : 1.0) *
                      (potential_.pair_of(to, after).value(r) -
                       potential_.pair_of(from, before).value(r)) / r;
            if (!inside) {
                added[j] += potential_.density_of(to, before).value(r) -
                            potential_.density_of(from, before).value(r);
            }
        }
        energy += embedding(to, rho) - embedding(from, rho_[i]);
        trial.atoms.push_back(i);
        trial.values.push_back(rho);
    }
    // the atoms around them, each once: its change is taken at its first pair
    for (int side = 0; side < sides; ++side) {
        const std::int64_t i = move.atom(side);
        for (auto p = rows_.offsets[i]; p < rows_.offsets[i + 1]; ++p) {
            const auto j = static_cast<std::int64_t>(rows_.neighbors[p]);
            if (added[j] != 0.0) {
                const double rho = rho_[j] + added[j];
                added[j] = 0.0;
                energy += embedding(species[j], rho) - embedding(species[j], rho_[j]);
                trial.atoms.push_back(j);
                trial.values.push_back(rho);
            }
        }
    }
    return energy;
}

void EamSwaps::accept(const Trial& trial) {
    for (std::size_t k = 0; k < trial.atoms.size(); ++k) {
        rho_[trial.atoms[k]] = trial.values[k];
    }
}

void single_changes(double cutoff, const MakeEnergy& make, std::int64_t n,
                    const std::int32_t* species, const double* positions, const double* matrix,
                    const std::int64_t* offsets, const index_t* neighbors,
                    const std::int8_t* shifts, std::int64_t count, const std::int64_t* atoms,
                    const std::int32_t* to, double* out, const Control& control) {
    const Rows rows = rows_within(cutoff, n, positions, matrix, offsets, neighbors, shifts);
    const std::unique_ptr<SwapEnergy> energy = make(rows);
    energy->refresh(species, control);
    const auto change = [&](std::int64_t first, std::int64_t some, std::vector<Trial>& trials) {
        Move moves[kTogether];
        for (std::int64_t k = 0; k < some; ++k) {
            moves[k] = Move{atoms[first + k], -1, to[first + k], 0};
        }
        trials.resize(static_cast<std::size_t>(kTogether));
        energy->changes(species, moves, some, trials.data(), false);
        for (std::int64_t k = 0; k < some; ++k) out[first + k] = trials[k].energy;
    };
    if (energy->grain() == 0) {  // the threads share the work of some moves
        std::vector<Trial> trials;
        for (std::int64_t first = 0; first < count; first += kTogether) {
            change(first, std::min(kTogether, count - first), trials);
            if (control.cancel != nullptr && control.cancel->cancelled()) throw Cancelled();
        }
        return;
    }
    parallel_for(count, energy->grain(), [&](std::int64_t begin, std::int64_t end) {
        std::vector<Trial> trials;
        for (std::int64_t first = begin; first < end; first += kTogether) {
            change(first, std::min(kTogether, end - first), trials);
        }
    }, control);
}

namespace {

template <class Body>
void each_claimed(const Rows& rows, std::initializer_list<std::int64_t> atoms, Body&& body) {
    for (const std::int64_t i : atoms) {
        body(i);
        for (auto p = rows.offsets[i]; p < rows.offsets[i + 1]; ++p) {
            body(static_cast<std::int64_t>(rows.neighbors[p]));
        }
    }
}

}  // namespace

Claims::Claims(std::int64_t n)
    : claims_(new std::atomic<std::uint64_t>[static_cast<std::size_t>(n)]), n_(n), round_(1) {
    next();
}

void Claims::claim(const Rows& rows, std::initializer_list<std::int64_t> atoms,
                   std::int64_t index) {
    const std::uint64_t claim = claim_of(round_, index);
    each_claimed(rows, atoms, [&](std::int64_t j) {
        std::uint64_t held = claims_[j].load(std::memory_order_relaxed);
        while (claim < held && !claims_[j].compare_exchange_weak(held, claim,
                                                                 std::memory_order_relaxed)) {
        }
    });
}

bool Claims::holds(const Rows& rows, std::initializer_list<std::int64_t> atoms,
                   std::int64_t index) const {
    const std::uint64_t claim = claim_of(round_, index);
    bool all = true;
    each_claimed(rows, atoms, [&](std::int64_t j) {
        all = all && claims_[j].load(std::memory_order_relaxed) == claim;
    });
    return all;
}

void Claims::next() {
    if (--round_ == 0) {  // at first, and after 2^32 batches again
        for (std::int64_t i = 0; i < n_; ++i) {
            claims_[i].store(kUnclaimed, std::memory_order_relaxed);
        }
        round_ = kLastRound;
    }
}

void each_batch(std::int64_t batches, std::int64_t first, const Control& control,
                const std::function<void(std::int64_t)>& body) {
    using Clock = std::chrono::steady_clock;
    auto shown = Clock::now();
    for (std::int64_t batch = 0; batch < batches; ++batch) {
        body(first + batch);
        if (control.cancel != nullptr && control.cancel->cancelled()) {
            throw Cancelled();
        }
        const auto now = Clock::now();
        if (control.monitor && now - shown > std::chrono::milliseconds(50)) {
            shown = now;
            if (!control.monitor(batch + 1, batches)) {
                throw Cancelled();
            }
        }
    }
    if (control.monitor && !control.monitor(batches, batches)) {
        throw Cancelled();
    }
}

SwapChain::SwapChain(const calculators::EamPotential& potential, std::int64_t n,
                     const std::int32_t* species, const double* positions, const double* matrix,
                     const std::int64_t* offsets, const index_t* neighbors,
                     const std::int8_t* shifts, std::vector<std::pair<int, int>> pairs,
                     const std::uint8_t* mask, std::uint64_t seed, double max_distance)
    : SwapChain(
          potential.elements, potential.cutoff,
          [&](const Rows& rows) { return std::make_unique<EamSwaps>(potential, rows); }, n,
          species, positions, matrix, offsets, neighbors, shifts, std::move(pairs), mask, seed,
          max_distance) {}

SwapChain::SwapChain(int elements, double cutoff, const Make& make, std::int64_t n,
                     const std::int32_t* species, const double* positions, const double* matrix,
                     const std::int64_t* offsets, const index_t* neighbors,
                     const std::int8_t* shifts, std::vector<std::pair<int, int>> pairs,
                     const std::uint8_t* mask, std::uint64_t seed, double max_distance)
    : seed_(seed),
      rows_(rows_within(cutoff, n, positions, matrix, offsets, neighbors, shifts)),
      energy_(make(rows_)),
      species_(species, species + n),
      origin_(static_cast<std::size_t>(n)),
      pairs_(std::move(pairs)),
      trade_(static_cast<std::size_t>(elements) * static_cast<std::size_t>(elements)),
      neighbors_only_(max_distance != 0.0),
      lists_(static_cast<std::size_t>(elements)),
      place_(static_cast<std::size_t>(n), 0),
      claims_(n) {
    std::int64_t movable = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        origin_[i] = i;
        if (mask == nullptr || mask[i] != 0) {
            auto& list = lists_[species[i]];
            place_[i] = static_cast<std::int64_t>(list.size());
            list.push_back(i);
            ++movable;
        }
    }
    if (pairs_.empty()) {
        throw std::invalid_argument("swaps need a pair of species");
    }
    for (const auto& [one, other] : pairs_) {
        if (one < 0 || other < 0 || one >= elements || other >= elements ||
            one == other || lists_[one].empty() || lists_[other].empty()) {
            throw std::invalid_argument("a pair of species has no atoms to swap");
        }
        trade_[one * elements + other] = trade_[other * elements + one] = 1;
    }
    if (neighbors_only_) {
        if (!(max_distance > 0.0 && max_distance <= cutoff)) {
            throw std::invalid_argument("the distance of neighbors is beyond the cutoff");
        }
        for (std::int64_t i = 0; i < n; ++i) {
            if (mask != nullptr && mask[i] == 0) continue;
            const auto start = near_.size();
            for (auto p = rows_.offsets[i]; p < rows_.offsets[i + 1]; ++p) {
                const auto j = static_cast<std::int64_t>(rows_.neighbors[p]);
                if (j > i && rows_.distances[p] < max_distance &&
                    (mask == nullptr || mask[j] != 0)) {
                    near_.emplace_back(i, j);
                }
            }
            std::sort(near_.begin() + static_cast<std::ptrdiff_t>(start), near_.end());
        }
    }
    set_size(batch_size(movable, rows_.offsets.back(), n));
}

void SwapChain::set_size(std::int64_t size) {
    if (size < 1 || size > 0x7fffffff) {
        throw std::invalid_argument("a batch needs from 1 to 2^31 - 1 swaps");
    }
    size_ = size;
    swaps_.resize(static_cast<std::size_t>(size));
}

// Swap index of a batch: its atoms and its random number, and its claims.
void SwapChain::draw(std::int64_t index, std::int64_t batch) {
    const random::Block words = words_of(seed_, static_cast<std::uint64_t>(index),
                                         static_cast<std::uint64_t>(batch));
    Swap& swap = swaps_[index];
    if (neighbors_only_) {
        std::tie(swap.a, swap.b) = near_[below(words.v[1], near_.size())];
    } else {
        const auto& [one, other] = pairs_[below(words.v[0], pairs_.size())];
        swap.a = lists_[one][below(words.v[1], lists_[one].size())];
        swap.b = lists_[other][below(words.v[2], lists_[other].size())];
    }
    swap.uniform = random::open_uniform(words.v[3]);
    if (size_ == 1) {
        return;
    }
    claims_.claim(rows_, {swap.a, swap.b}, index);
}

// Whether the swap is kept and has something to swap, so that it is attempted.
bool SwapChain::keep(std::int64_t index) {
    Swap& swap = swaps_[index];
    swap.kept = true;
    swap.attempted = swap.accepted = false;
    if (size_ > 1) {
        swap.kept = claims_.holds(rows_, {swap.a, swap.b}, index);
        if (!swap.kept) {
            return false;
        }
    }
    const auto elements = static_cast<std::int64_t>(lists_.size());
    swap.attempted = trade_[species_[swap.a] * elements + species_[swap.b]] != 0;
    return swap.attempted;
}

// The decision on a swap attempted and, when accepted, the swap. All of what it
// writes is of atoms it claimed or in the places of its two atoms in the lists.
void SwapChain::settle(std::int64_t index, double beta, const Trial& trial) {
    Swap& swap = swaps_[index];
    swap.change = trial.energy;
    // also false for a change that is not a number
    if (!(swap.change <= 0.0 || swap.uniform < std::exp(-beta * swap.change))) {
        return;
    }
    swap.accepted = true;
    energy_->accept(trial);
    std::swap(lists_[species_[swap.a]][place_[swap.a]], lists_[species_[swap.b]][place_[swap.b]]);
    std::swap(place_[swap.a], place_[swap.b]);
    std::swap(species_[swap.a], species_[swap.b]);
    std::swap(origin_[swap.a], origin_[swap.b]);
}

void SwapChain::decide(std::int64_t index, double beta) {
    if (keep(index)) {
        thread_local Trial trial;
        const Move move = move_of(swaps_[index]);
        energy_->changes(species_.data(), &move, 1, &trial, true);
        settle(index, beta, trial);
    }
}

// The decisions on the whole batch, some swaps at a time, whose energy changes
// the threads compute together: a small batch would leave most without one.
void SwapChain::decide_together(double beta) {
    parallel_for(size_, kGrain, [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t i = begin; i < end; ++i) keep(i);
    });
    attempts_.clear();
    moves_.clear();
    for (std::int64_t i = 0; i < size_; ++i) {
        const Swap& swap = swaps_[i];
        if (swap.attempted) {
            attempts_.push_back(i);
            moves_.push_back(move_of(swap));
        }
    }
    const auto count = static_cast<std::int64_t>(attempts_.size());
    trials_.resize(static_cast<std::size_t>(kTogether));
    for (std::int64_t first = 0; first < count; first += kTogether) {
        const std::int64_t some = std::min(kTogether, count - first);
        energy_->changes(species_.data(), moves_.data() + first, some, trials_.data(), true);
        parallel_for(some, 1, [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t k = begin; k < end; ++k) {
                settle(attempts_[first + k], beta, trials_[k]);
            }
        });
    }
}

double SwapChain::energy(const Control& control) {
    const double energy = energy_->refresh(species_.data(), control);
    fresh_ = true;
    return energy;
}

SwapCounts SwapChain::run(std::int64_t batches, std::int64_t first, double kt,
                          const Control& control) {
    if (!(kt > 0.0) || batches < 0) {
        throw std::invalid_argument("swaps need a positive temperature");
    }
    if (neighbors_only_ && near_.empty()) {
        throw std::invalid_argument("no two atoms are near enough to swap");
    }
    if (!fresh_) {
        energy();
    }
    fresh_ = false;  // from here on by the changes of the swaps
    const double beta = 1.0 / kt;
    SwapCounts counts;
    each_batch(batches, first, control, [&](std::int64_t batch) {
        parallel_for(size_, kGrain, [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t i = begin; i < end; ++i) draw(i, batch);
        });
        if (energy_->grain() == 0) {
            decide_together(beta);
        } else {
            parallel_for(size_, energy_->grain(), [&](std::int64_t begin, std::int64_t end) {
                for (std::int64_t i = begin; i < end; ++i) decide(i, beta);
            });
        }
        claims_.next();
        counts.drawn += size_;
        for (const Swap& swap : swaps_) {
            counts.kept += swap.kept;
            counts.attempted += swap.attempted;
            if (swap.accepted) {
                ++counts.accepted;
                counts.energy += swap.change;
            }
        }
    });
    return counts;
}

}  // namespace mdapy::monte_carlo
