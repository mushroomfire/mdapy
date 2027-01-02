// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "build/enumerate.h"

#include <algorithm>
#include <cstddef>

namespace mdapy::build {
namespace {

// A comparison of a labeling with its image under an operation that is still
// open: the two agree below site `next`.
struct Comparison {
    std::int32_t operation;  // index of (permutation, exchange)
    std::int32_t next;
};

class Search {
public:
    Search(const Superlattice& lattice, std::int64_t species,
           std::span<const std::int32_t> exchanges, std::int64_t limit, const Control& control)
        : lattice_(lattice),
          species_(species),
          exchanges_(exchanges),
          exchange_count_(std::ssize(exchanges) / species),
          limit_(limit),
          control_(control),
          label_(static_cast<std::size_t>(lattice.sites), 0),
          count_(static_cast<std::size_t>(species), 0),
          open_(static_cast<std::size_t>(lattice.sites) + 1) {}

    Arrangements run() {
        const std::int64_t operations = std::ssize(lattice_.permutations) / lattice_.sites;
        for (std::int64_t g = 1; g < operations * exchange_count_; ++g) {
            open_.front().push_back({.operation = static_cast<std::int32_t>(g), .next = 0});
        }
        descend(0);
        return std::move(result_);
    }

private:
    bool stopped() {
        // a token is read now and then: it costs more than a node of the tree
        if ((++nodes_ & 0xffff) == 0 && control_.cancel && control_.cancel->cancelled()) {
            stopped_ = true;
        }
        return stopped_;
    }

    // Whether species k at site d leaves the bounds of the composition within
    // reach.
    bool fits(std::int64_t d, std::int64_t k) const {
        if (!lattice_.allowed[static_cast<std::size_t>(d * species_ + k)] ||
            count_[static_cast<std::size_t>(k)] >= lattice_.highest[static_cast<std::size_t>(k)]) {
            return false;
        }
        std::int64_t missing = 0;
        for (std::int64_t j = 0; j < species_; ++j) {
            const auto at = static_cast<std::size_t>(j);
            missing += std::max<std::int64_t>(lattice_.lowest[at] - count_[at] - (j == k), 0);
        }
        return missing <= lattice_.sites - d - 1;
    }

    // Carries the open comparisons on after site d; false if an image is
    // smaller than the labeling.
    bool compare(std::int64_t d) {
        auto& kept = open_[static_cast<std::size_t>(d) + 1];
        kept.clear();
        const std::int64_t sites = lattice_.sites;
        for (const Comparison& open : open_[static_cast<std::size_t>(d)]) {
            const std::int32_t* image = lattice_.permutations.data() +
                                        open.operation / exchange_count_ * sites;
            const std::int32_t* exchange =
                exchanges_.data() + open.operation % exchange_count_ * species_;
            std::int64_t i = open.next;
            int order = 0;
            while (i <= d && image[i] <= d) {
                const int other = exchange[label_[static_cast<std::size_t>(image[i])]];
                const int own = label_[static_cast<std::size_t>(i)];
                if (other != own) {
                    order = other < own ? -1 : 1;
                    break;
                }
                ++i;
            }
            if (order < 0) {
                return false;
            }
            if (order == 0) {
                kept.push_back({.operation = open.operation, .next = static_cast<std::int32_t>(i)});
            }
        }
        return true;
    }

    void finish() {
        const auto& kept = open_.back();
        const auto translation = [this](const Comparison& c) {
            return c.operation % exchange_count_ == 0 &&
                   c.operation / exchange_count_ < lattice_.translations;
        };
        if (std::ranges::any_of(kept, translation)) {
            return;  // it repeats with a smaller cell
        }
        if (std::ssize(result_.stabilizers) >= limit_) {
            result_.complete = false;
            stopped_ = true;
            return;
        }
        result_.labels.insert(result_.labels.end(), label_.begin(), label_.end());
        result_.stabilizers.push_back(static_cast<std::int32_t>(kept.size()) + 1);
    }

    void descend(std::int64_t d) {
        if (d == lattice_.sites) {
            finish();
            return;
        }
        for (std::int64_t k = 0; k < species_; ++k) {
            if (stopped()) {
                return;
            }
            if (!fits(d, k)) {
                continue;
            }
            label_[static_cast<std::size_t>(d)] = static_cast<std::uint8_t>(k);
            ++count_[static_cast<std::size_t>(k)];
            if (compare(d)) {
                descend(d + 1);
            }
            --count_[static_cast<std::size_t>(k)];
        }
    }

    const Superlattice& lattice_;
    std::int64_t species_;
    std::span<const std::int32_t> exchanges_;
    std::int64_t exchange_count_;
    std::int64_t limit_;
    const Control& control_;
    std::vector<std::uint8_t> label_;
    std::vector<std::int64_t> count_;
    std::vector<std::vector<Comparison>> open_;  // after each number of sites
    Arrangements result_;
    std::uint64_t nodes_ = 0;
    bool stopped_ = false;
};

}  // namespace

std::vector<Arrangements> enumerate_labelings(std::span<const Superlattice> superlattices,
                                              std::int64_t species,
                                              std::span<const std::int32_t> exchanges,
                                              std::int64_t limit, const Control& control) {
    std::vector<Arrangements> results(superlattices.size());
    parallel_for(
        std::ssize(superlattices), 1,
        [&](std::int64_t begin, std::int64_t end) {
            for (auto s = static_cast<std::size_t>(begin); s < static_cast<std::size_t>(end); ++s) {
                results[s] =
                    Search(superlattices[s], species, exchanges, limit, control).run();
            }
        },
        control);
    return results;
}

}  // namespace mdapy::build
