// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "monte_carlo/semi_grand.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

#include "core/philox.h"
#include "monte_carlo/draw.h"

namespace mdapy::monte_carlo {

namespace {

constexpr std::int64_t kGrain = 32;  // draws of a chunk
// changes computed together: enough for many threads, small in memory. The
// potentials whose threads share the work of each keep much of it and need few.
constexpr std::int64_t kTogether = 256, kTogetherShared = 32;

}  // namespace

std::int64_t change_batch_size(std::int64_t places, std::int64_t pairs, std::int64_t n) {
    // About half of the changes drawn are kept, and of the most that a batch can
    // keep some four fifths.
    const double around = static_cast<double>(pairs) / static_cast<double>(n) + 1.0;
    return std::max<std::int64_t>(
        1, static_cast<std::int64_t>(static_cast<double>(places) / (4.0 * around)));
}

ChangeChain::ChangeChain(int elements, double cutoff, const MakeEnergy& make, std::int64_t n,
                         const std::int32_t* species, const double* positions,
                         const double* matrix, const std::int64_t* offsets,
                         const index_t* neighbors, const std::int8_t* shifts, std::vector<int> set,
                         const std::uint8_t* mask, std::uint64_t seed)
    : seed_(seed),
      rows_(rows_within(cutoff, n, positions, matrix, offsets, neighbors, shifts)),
      energy_(make(rows_)),
      species_(species, species + n),
      set_(std::move(set)),
      member_(static_cast<std::size_t>(elements), -1),
      numbers_(set_.size(), 0),
      claims_(n) {
    for (std::size_t k = 0; k < set_.size(); ++k) {
        if (set_[k] < 0 || set_[k] >= elements || member_[set_[k]] >= 0) {
            throw std::invalid_argument("the set needs different species of the potential");
        }
        member_[set_[k]] = static_cast<int>(k);
    }
    if (set_.size() < 2) {
        throw std::invalid_argument("changes of element need two species");
    }
    for (std::int64_t i = 0; i < n; ++i) {
        const int member = member_[species[i]];
        if (member >= 0 && (mask == nullptr || mask[i] != 0)) {
            places_.push_back(i);
            ++numbers_[member];
        }
    }
    if (places_.empty()) {
        throw std::invalid_argument("no atom may change its element");
    }
    set_size(change_batch_size(places(), rows_.offsets.back(), n));
}

void ChangeChain::set_size(std::int64_t size) {
    if (size < 1 || size > 0x7fffffff) {
        throw std::invalid_argument("a batch needs from 1 to 2^31 - 1 changes");
    }
    size_ = size;
    changes_.resize(static_cast<std::size_t>(size));
}

// Change index of a batch: its place and its random numbers, and its claims.
void ChangeChain::draw(std::int64_t index, std::int64_t batch) {
    const random::Block words = change_words_of(seed_, static_cast<std::uint64_t>(index),
                                                static_cast<std::uint64_t>(batch));
    Change& change = changes_[index];
    change.other = words.v[0];
    change.atom = places_[below(words.v[1], places_.size())];
    change.uniform = random::open_uniform(words.v[3]);
    if (size_ > 1) claims_.claim(rows_, {change.atom}, index);
}

// The decisions on a batch, some changes at a time: the changes of U in many
// threads, the decisions in one, what is accepted written in many.
void ChangeChain::decide(double kt, const Weights& weights, ChangeCounts& counts) {
    parallel_for(size_, kGrain, [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t i = begin; i < end; ++i) {
            changes_[i].kept = size_ == 1 || claims_.holds(rows_, {changes_[i].atom}, i);
        }
    });
    claims_.next();
    kept_.clear();
    moves_.clear();
    const auto elements = static_cast<int>(set_.size());
    for (std::int64_t i = 0; i < size_; ++i) {
        const Change& change = changes_[i];
        if (!change.kept) continue;
        const int now = member_[species_[change.atom]];
        const auto step = static_cast<int>(below(change.other, set_.size() - 1)) + 1;
        kept_.push_back(i);
        moves_.push_back(Move{change.atom, -1, set_[(now + step) % elements], 0});
    }
    const auto count = static_cast<std::int64_t>(kept_.size());
    counts.drawn += size_;
    counts.attempted += count;
    const std::int64_t grain = energy_->grain();
    const std::int64_t together = grain == 0 ? kTogetherShared : kTogether;
    const std::int64_t keeping = 4 * std::max<std::int64_t>(grain, 1);  // of a chunk
    trials_.resize(static_cast<std::size_t>(together));
    accepted_.resize(static_cast<std::size_t>(together));
    for (std::int64_t first = 0; first < count; first += together) {
        const std::int64_t some = std::min(together, count - first);
        const Move* moves = moves_.data() + first;
        if (grain == 0) {  // the threads share the work of each
            energy_->changes(species_.data(), moves, some, trials_.data(), true);
        } else {
            parallel_for(some, grain, [&](std::int64_t begin, std::int64_t end) {
                energy_->changes(species_.data(), moves + begin, end - begin,
                                 trials_.data() + begin, true);
            });
        }
        std::int64_t made = 0;
        for (std::int64_t k = 0; k < some; ++k) {
            const auto a = static_cast<std::size_t>(member_[species_[moves[k].a]]);
            const auto b = static_cast<std::size_t>(member_[moves[k].to_a]);
            const double rise = rise_of(trials_[k].energy, a, b, weights, numbers_);
            // false for a change that is not a number
            accepted_[k] = rise < -kt * std::log(changes_[kept_[first + k]].uniform);
            if (accepted_[k] == 0) continue;
            ++made;
            --numbers_[a];
            ++numbers_[b];
            counts.energy += trials_[k].energy;
        }
        counts.accepted += made;
        if (made == 0) continue;
        parallel_for(some, keeping, [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t k = begin; k < end; ++k) {
                if (accepted_[k] == 0) continue;
                energy_->accept(trials_[k]);
                species_[moves[k].a] = moves[k].to_a;
            }
        });
    }
}

std::vector<std::int32_t> ChangeChain::members() const {
    std::vector<std::int32_t> out(species_.size());
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = member_[species_[i]];
    return out;
}

double ChangeChain::energy(const Control& control) {
    const double energy = energy_->refresh(species_.data(), control);
    fresh_ = true;
    return energy;
}

ChangeCounts ChangeChain::run(std::int64_t batches, std::int64_t first, double kt,
                              const Weights& weights, const Control& control) {
    if (!(kt > 0.0) || batches < 0) {
        throw std::invalid_argument("changes of element need a positive temperature");
    }
    if (weights.gains.size() != set_.size() || weights.stiffness.size() != set_.size() ||
        weights.targets.size() != set_.size()) {
        throw std::invalid_argument("a weight for each species of the set");
    }
    if (!fresh_) {
        energy();
    }
    fresh_ = false;  // from here on by the changes of the atoms
    ChangeCounts counts;
    each_batch(batches, first, control, [&](std::int64_t batch) {
        parallel_for(size_, kGrain, [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t i = begin; i < end; ++i) draw(i, batch);
        });
        decide(kt, weights, counts);
    });
    return counts;
}

}  // namespace mdapy::monte_carlo
