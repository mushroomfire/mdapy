// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "monte_carlo/vacancy.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "core/philox.h"

namespace mdapy::monte_carlo {

namespace {

constexpr std::size_t kMostJumps = 12, kMostSites = 256;
constexpr std::int64_t kBlock = 1 << 16;      // jumps between two looks at what was kept
constexpr std::int64_t kPlain = 64 * kBlock;  // jumps without keeping, when it does not pay
constexpr double kPays = 0.8;  // keeping costs about a fifth of computing the rates
constexpr std::uint32_t kDominant = 1u << 31;  // beside the raised jumps: one has kShare

std::int64_t floor_div(std::int64_t a, std::int64_t b) {
    return a / b - static_cast<std::int64_t>(a % b < 0);
}

// The two random numbers of each jump: four make a block of the generator.
class Draws {
public:
    explicit Draws(std::uint64_t seed) : seed_(seed) {}
    const std::uint64_t* of(std::int64_t number) {
        const auto block = static_cast<std::uint64_t>(number) >> 1;
        if (block != block_) {
            words_ = random::philox({{block, 0, 0, 0}}, seed_, kVacancyStream);
            block_ = block;
        }
        return words_.v + 2 * (number & 1);
    }

private:
    std::uint64_t seed_, block_ = std::numeric_limits<std::uint64_t>::max();
    random::Block words_{};
};

}  // namespace

SiteBox::SiteBox(const std::array<Site, 3>& h) : h_(h) {
    if (h[0][0] < 1 || h[1][1] < 1 || h[2][2] < 1 || h[1][0] != 0 || h[2][0] != 0 ||
        h[2][1] != 0 || size() > std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument("the box is no triangle of whole numbers, or too large");
    }
}

Site SiteBox::at(std::int64_t index) const {
    return {index / (h_[1][1] * h_[2][2]), index / h_[2][2] % h_[1][1], index % h_[2][2]};
}

void SiteBox::wrap(Site& x) const {
    for (std::size_t c = 0; c < 3; ++c) {
        const std::int64_t n = floor_div(x[c], h_[c][c]);
        for (std::size_t k = c; k < 3; ++k) x[k] -= n * h_[c][k];
    }
}

VacancyWalk::VacancyWalk(const SiteBox& box, const JumpTable& table, double beta,
                         std::span<const std::uint8_t> occupants, std::int64_t vacancy,
                         std::uint8_t host, bool keep, bool basins, std::uint64_t seed,
                         std::int64_t first)
    : box_(box),
      elements_(table.elements),
      z_(table.jumps()),
      s_(table.sites()),
      shells_(table.shells.begin(), table.shells.end()),
      prefactors_(table.prefactors.begin(), table.prefactors.end()),
      alternate_(table.alternate),
      beta_(beta),
      host_(host),
      occupants_(occupants.begin(), occupants.end()),
      made_(index_of(table.elements), 0.0),
      here_(vacancy),
      x_(box.at(vacancy)),
      seed_(seed),
      number_(first),
      keep_(keep),
      basins_(basins) {
    if (index_of(z_) > kMostJumps || index_of(s_) > kMostSites) {
        throw std::invalid_argument("too many jumps or sites near them");
    }
    if (alternate_ && !box_.keeps_parity()) {
        throw std::invalid_argument("the box does not hold whole cells of two sites");
    }
    occupants_[index_of(here_)] = host_;  // no atom, and nothing that asks for it is told so
    std::vector<std::int64_t> images{0};
    const Site step{box_.index({1, 0, 0}), box_.index({0, 1, 0}), 1};
    for (std::int64_t s = 0; s < s_; ++s) {
        Site o{};
        for (std::size_t c = 0; c < 3; ++c) {
            o[c] = table.offsets[index_of(3 * s) + c];
            reach_ = std::max(reach_, std::abs(o[c]));
        }
        offsets_.push_back(o);
        strides_.push_back(o[0] * step[0] + o[1] * step[1] + o[2] * step[2]);
        box_.wrap(o);
        images.push_back(box_.index(o));
        if (shells_[index_of(s)] > 0) close_.push_back(static_cast<std::int32_t>(s));
    }
    std::ranges::sort(images);
    if (std::ranges::adjacent_find(images) != images.end()) {
        throw std::invalid_argument("the box is too small: a jump would meet its own image");
    }
    for (std::int64_t d = 0; d < z_; ++d) {
        // from the other kind of layer the offset itself leads back, as it is inverted
        const Site& o = offsets_[index_of(d)];
        const bool same = alternate_ && (o[2] & 1) != 0;
        const Site back = same ? o : Site{-o[0], -o[1], -o[2]};
        const auto found = std::ranges::find(offsets_, back) - offsets_.begin();
        if (found >= z_) throw std::invalid_argument("a jump has none that undoes it");
        reverse_.push_back(static_cast<std::size_t>(found));
    }
    // the host at every site is the base, the others differ from it: fewer to sum
    const std::int64_t row = s_ * elements_;
    table_.resize(index_of(2 * elements_ * z_ * row));
    base_.resize(index_of(2 * elements_ * z_));
    for (std::int64_t k = 0; k < elements_ * z_; ++k) {
        double* base = &base_[index_of(2 * k)];
        base[0] = table.barriers[index_of(k)];
        for (std::int64_t s = 0; s < s_; ++s) {
            const std::size_t at = index_of(k * row + s * elements_);
            base[0] += table.saddle[at + host_];
            base[1] += table.half[at + host_];
            for (std::size_t b = 0; b < index_of(elements_); ++b) {
                table_[2 * (at + b)] = table.saddle[at + b] - table.saddle[at + host_];
                table_[2 * (at + b) + 1] = table.half[at + b] - table.half[at + host_];
            }
        }
    }
    const std::size_t n = index_of(box_.size());
    origins_.resize(n);
    for (std::size_t i = 0; i < n; ++i) origins_[i] = static_cast<std::int32_t>(i);
    moved_.assign(3 * n, 0);
    near_.assign(n, 0);
    std::array<std::int64_t, kMostSites> sites;
    for (std::int64_t i = 0; i < box_.size(); ++i) {
        if (occupants_[index_of(i)] == host_) continue;
        around(box_.at(i), i, sites);
        for (const std::int32_t s : close_) ++near_[index_of(sites[index_of(s)])];
    }
    for (std::int64_t i = 0; i < box_.size(); ++i) matrix_sites_ += counts(i);
    summed_.assign(index_of(2 * z_), 0.0);
    if (basins_) single_ = summed_;
    raised_.assign(2, 0);
    std::ranges::fill(sites, here_);  // where nothing but the host is noted
    rates(0, sites);
}

void VacancyWalk::around(const Site& x, std::int64_t here, std::span<std::int64_t> out) const {
    const std::int64_t way = sign(x);
    if (box_.inside(x, reach_)) {
        for (std::size_t s = 0; s < strides_.size(); ++s) out[s] = here + way * strides_[s];
        return;
    }
    for (std::size_t s = 0; s < offsets_.size(); ++s) {
        const Site& o = offsets_[s];
        Site y{x[0] + way * o[0], x[1] + way * o[1], x[2] + way * o[2]};
        box_.wrap(y);
        out[s] = box_.index(y);
    }
}

void VacancyWalk::energies(std::span<const std::int64_t> sites, std::span<double> q,
                           std::span<double> h) const {
    std::array<std::size_t, kMostSites> others;  // the places in a row of the table
    std::size_t count = 0;
    for (std::size_t s = 0; s < index_of(s_); ++s) {
        const std::uint8_t b = occupants_[index_of(sites[s])];
        others[count] = 2 * (s * index_of(elements_) + b);
        count += static_cast<std::size_t>(b != host_);
    }
    for (std::size_t d = 0; d < index_of(z_); ++d) {
        const std::size_t k = occupants_[index_of(sites[d])] * index_of(z_) + d;
        const double* row = &table_[2 * k * index_of(s_ * elements_)];
        double a = base_[2 * k], b = base_[2 * k + 1];
        for (std::size_t i = 0; i < count; ++i) {
            a += row[others[i]];
            b += row[others[i] + 1];
        }
        q[d] = a;
        h[d] = b;
    }
}

void VacancyWalk::barriers(std::span<double> forward, std::span<double> back) const {
    std::array<std::int64_t, kMostSites> sites;
    std::array<double, kMostJumps> q, h;
    around(x_, here_, sites);
    energies(sites, q, h);
    for (std::size_t d = 0; d < index_of(z_); ++d) {
        const double saddle = std::max(q[d], std::abs(h[d]) + kLeast);
        forward[d] = saddle + h[d];
        back[d] = saddle - h[d];
    }
}

std::vector<std::int64_t> VacancyWalk::neighbors() const {
    std::array<std::int64_t, kMostSites> sites;
    around(x_, here_, sites);
    std::vector<std::int64_t> out;
    for (std::size_t d = 0; d < index_of(z_); ++d) out.push_back(occupants_[index_of(sites[d])]);
    return out;
}

void VacancyWalk::rates(std::int64_t slot, std::span<const std::int64_t> sites) {
    std::array<double, kMostJumps> q, h;
    energies(sites, q, h);
    double* sum = &summed_[index_of(slot * z_)];
    double total = 0.0, largest = 0.0;
    std::uint32_t raised = 0;
    for (std::size_t d = 0; d < index_of(z_); ++d) {
        const double least = std::abs(h[d]) + kLeast;
        if (q[d] < least) {
            q[d] = least;
            raised |= 1u << d;
        }
        const std::size_t k = occupants_[index_of(sites[d])] * index_of(z_) + d;
        const double rate = prefactors_[k] * std::exp(-beta_ * (q[d] + h[d]));
        total += rate;
        sum[d] = total;
        largest = std::max(largest, rate);
        if (basins_) single_[index_of(slot * z_) + d] = rate;
    }
    if (basins_ && largest >= kShare * total) raised |= kDominant;
    raised_[index_of(slot)] = raised;
    ++sums_.computed;
}

// The slot with the rates of the site of the vacancy, computed unless they are kept.
std::int64_t VacancyWalk::slot_of(bool keep) {
    std::array<std::int64_t, kMostSites> sites;
    if (!keep) {
        around(x_, here_, sites);
        rates(1, sites);
        return 1;
    }
    std::int32_t& slot = slots_[index_of(here_)];
    if (slot >= 0) return slot;
    around(x_, here_, sites);
    bool pure = true;
    for (std::size_t s = 0; s < index_of(s_); ++s) {
        pure = pure && occupants_[index_of(sites[s])] == host_;
    }
    if (pure) return slot = 0;
    if (free_.empty()) {
        free_.push_back(static_cast<std::int32_t>(raised_.size()));
        raised_.push_back(0);
        summed_.resize(summed_.size() + index_of(z_));
        if (basins_) single_.resize(summed_.size());
    }
    slot = free_.back();
    free_.pop_back();
    rates(slot, sites);
    return slot;
}

// An atom that is not of the host leaves the site `to` for that of the vacancy.
void VacancyWalk::other_moves(std::int64_t to, const Site& target, std::uint8_t element,
                              bool kept) {
    std::array<std::int64_t, kMostSites> sites;
    around(target, to, sites);
    occupants_[index_of(to)] = host_;
    matrix_sites_ += counts(to);
    for (const std::int32_t s : close_) {
        const std::int64_t y = sites[index_of(s)];
        --near_[index_of(y)];
        matrix_sites_ += counts(y);
    }
    const auto forget = [&] {
        for (std::size_t s = 0; s < index_of(s_); ++s) {
            std::int32_t& slot = slots_[index_of(sites[s])];
            if (slot > 0) free_.push_back(slot);
            slot = -1;
        }
    };
    if (kept) forget();
    around(x_, here_, sites);
    matrix_sites_ -= counts(here_);
    occupants_[index_of(here_)] = element;
    for (const std::int32_t s : close_) {
        const std::int64_t y = sites[index_of(s)];
        matrix_sites_ -= counts(y);
        ++near_[index_of(y)];
    }
    if (kept) forget();
}

// The atom at the end of a jump and the vacancy change places; returns its element.
inline std::uint8_t VacancyWalk::move(std::size_t jump, bool kept) {
    const std::int64_t way = sign(x_);
    const Site o{way * offsets_[jump][0], way * offsets_[jump][1], way * offsets_[jump][2]};
    Site x{x_[0] + o[0], x_[1] + o[1], x_[2] + o[2]};
    std::int64_t to = here_ + way * strides_[jump];
    if (!box_.inside(x_, 1)) {
        box_.wrap(x);
        to = box_.index(x);
    }
    const std::uint8_t element = occupants_[index_of(to)];
    if (element != host_) other_moves(to, x, element, kept);
    std::swap(origins_[index_of(here_)], origins_[index_of(to)]);
    std::int32_t* moved = &moved_[3 * index_of(origins_[index_of(here_)])];
    for (std::size_t c = 0; c < 3; ++c) moved[c] -= static_cast<std::int32_t>(o[c]);
    here_ = to;
    x_ = x;
    return element;
}

// Joins the state of now, which a jump of a node of the basin has led to.
void VacancyWalk::join(int parent, std::size_t jump, std::uint8_t element, std::int64_t slot) {
    const bool first = parent == JumpTree::kNone;
    states_.push_back({.matrix = near_[index_of(here_)] == 0,
                       .matrix_sites = matrix_sites_,
                       .raised = raised_[index_of(slot)],
                       .element = element});
    node_ = tree_.add(parent, static_cast<int>(jump),
                      first ? JumpTree::kNone : static_cast<int>(reverse_[jump]),
                      std::span<const double>(single_).subspan(index_of(slot * z_), index_of(z_)));
}

// Along the jumps of the basin, from the node where the vacancy is to another.
void VacancyWalk::walk_to(int node, bool keep) {
    std::array<std::size_t, kMostStates> down;
    std::size_t count = 0;
    for (int from = node_, to = node; from != to;) {
        if (tree_[from].depth >= tree_[to].depth) {
            move(static_cast<std::size_t>(tree_[from].back), keep);
            from = tree_[from].parent;
        } else {
            down[count++] = static_cast<std::size_t>(tree_[to].jump);
            to = tree_[to].parent;
        }
    }
    while (count > 0) move(down[--count], keep);
    node_ = node;
}

void VacancyWalk::leave_basin(std::int64_t slot, const std::uint64_t* words, bool keep) {
    tree_.clear();
    states_.clear();
    join(JumpTree::kNone, 0, host_, slot);
    tree_.solve();
    while (tree_.size() < kMostStates) {
        const JumpTree::Exit way = tree_.largest_exit();
        if (!(way.share >= kShare)) break;
        walk_to(way.node, keep);
        const std::uint8_t element = move(static_cast<std::size_t>(way.jump), keep);
        join(way.node, static_cast<std::size_t>(way.jump), element, slot_of(keep));
        tree_.solve();
    }
    asked_ += static_cast<std::int64_t>(tree_.size()) - 1;
    const JumpTree::Exit exit = tree_.exit_at(random::open_uniform(words[0]));
    tree_.given(exit);
    const double scatter = -std::log(random::open_uniform(words[1]));
    for (std::size_t i = 0; i < tree_.size(); ++i) {
        const JumpTree::Node& n = tree_[static_cast<int>(i)];
        const State& s = states_[i];
        const double time = n.given_time * scatter;
        sums_.time += time;
        if (s.matrix) {
            sums_.matrix_time += time;
            sums_.time_per_site += time / static_cast<double>(s.matrix_sites);
        }
        if (n.parent == JumpTree::kNone) continue;
        made_[s.element] += n.down + n.up;
        const std::uint32_t above = states_[static_cast<std::size_t>(n.parent)].raised;
        sums_.raised += n.down * ((above >> n.jump) & 1u) + n.up * ((s.raised >> n.back) & 1u);
    }
    walk_to(exit.node, keep);
    sums_.raised += (states_[static_cast<std::size_t>(exit.node)].raised >> exit.jump) & 1u;
    made_[move(static_cast<std::size_t>(exit.jump), keep)] += 1.0;
}

template <bool Keep>
bool VacancyWalk::steps(std::int64_t count) {
    Draws draws(seed_);
    const std::int64_t before = sums_.computed;
    asked_ = count;
    const std::size_t last = index_of(z_ - 1);
    for (std::int64_t n = 0; n < count; ++n) {
        const std::size_t slot = index_of(slot_of(Keep));
        const std::uint64_t* words = draws.of(number_++);
        if (raised_[slot] & kDominant) [[unlikely]] {
            leave_basin(static_cast<std::int64_t>(slot), words, Keep);
            continue;
        }
        const double* sum = &summed_[slot * index_of(z_)];
        const double target = random::open_uniform(words[0]) * sum[last];
        std::size_t d = 0;
        for (std::size_t k = 0; k < last; ++k) d += static_cast<std::size_t>(target >= sum[k]);
        const double time = -std::log(random::open_uniform(words[1])) / sum[last];
        sums_.time += time;
        if (near_[index_of(here_)] == 0) {
            sums_.matrix_time += time;
            sums_.time_per_site += time / static_cast<double>(matrix_sites_);
        }
        sums_.raised += (raised_[slot] >> d) & 1u;
        made_[move(d, Keep)] += 1.0;
    }
    return static_cast<double>(sums_.computed - before) <= kPays * static_cast<double>(asked_);
}

void VacancyWalk::run(std::int64_t jumps, const Control& control) {
    for (std::int64_t done = 0; done < jumps;) {
        if ((control.cancel != nullptr && control.cancel->cancelled()) ||
            (control.monitor && !control.monitor(done, jumps))) {
            throw Cancelled();
        }
        const std::int64_t count = std::min(jumps - done, kBlock);
        if (keep_ && plain_left_ <= 0) {
            if (slots_.empty()) slots_.assign(occupants_.size(), -1);
            if (!steps<true>(count)) {
                plain_left_ = kPlain;
                slots_.clear();
                free_.clear();
                raised_.resize(2);
                summed_.resize(index_of(2 * z_));
                if (basins_) single_.resize(summed_.size());
            }
        } else {
            steps<false>(count);
            plain_left_ -= count;
        }
        if (!std::isfinite(sums_.time)) return;  // the caller says so
        done += count;
    }
    if (control.monitor && !control.monitor(jumps, jumps)) {
        throw Cancelled();
    }
}

double VacancyWalk::energy(std::span<const double> pairs, std::span<const double> vacancy) const {
    const std::size_t e = index_of(elements_);
    std::array<std::int64_t, kMostSites> sites;
    double twice = 0.0, bound = 0.0;
    for (std::int64_t i = 0; i < box_.size(); ++i) {
        around(box_.at(i), i, sites);
        const std::size_t a = occupants_[index_of(i)];
        for (const std::int32_t k : close_) {
            const std::int64_t y = sites[index_of(k)];
            if (y == here_) continue;
            const std::size_t shell = index_of(shells_[index_of(k)] - 1);
            const std::size_t b = occupants_[index_of(y)];
            if (i == here_) {
                bound += vacancy[shell * e + b];
            } else {
                twice += pairs[(shell * e + a) * e + b];
            }
        }
    }
    return 0.5 * twice + bound;
}

}  // namespace mdapy::monte_carlo
