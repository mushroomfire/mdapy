// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "monte_carlo/exchange.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include "core/philox.h"

namespace mdapy::monte_carlo {

namespace {

// moves computed together, as in semi_grand.cpp
constexpr std::int64_t kTogether = 256, kTogetherShared = 32;

// What the random numbers of a round are for.
enum Use : std::uint64_t { kDecision, kNumber, kPlace };

random::Block words_of(std::uint64_t seed, std::uint64_t number, Use use, std::int64_t index) {
    const random::Block counter{{static_cast<std::uint64_t>(index), number, kExchangeStream, use}};
    return random::philox(counter, seed, kExchangeStream);
}

// The inverse of a matrix by rows, and the distance between each pair of faces.
void invert(const double* h, double* inverse, double* heights) {
    const auto cross = [&](int a, int b, double* out) {
        const double *u = h + 3 * a, *v = h + 3 * b;
        out[0] = u[1] * v[2] - u[2] * v[1];
        out[1] = u[2] * v[0] - u[0] * v[2];
        out[2] = u[0] * v[1] - u[1] * v[0];
    };
    for (int k = 0; k < 3; ++k) {
        double normal[3];
        cross((k + 1) % 3, (k + 2) % 3, normal);
        const double* edge = h + 3 * k;
        const double volume = edge[0] * normal[0] + edge[1] * normal[1] + edge[2] * normal[2];
        const double area = std::sqrt(normal[0] * normal[0] + normal[1] * normal[1] +
                                      normal[2] * normal[2]);
        heights[k] = std::abs(volume) / area;
        for (int e = 0; e < 3; ++e) inverse[3 * e + k] = normal[e] / volume;
    }
}

}  // namespace

ExchangePoints::ExchangePoints(std::int64_t n, const double* positions, const double* matrix,
                               const double* origin, const bool* pbc, double cutoff,
                               const std::uint8_t* points)
    : cutoff_(cutoff) {
    double inverse[9], heights[3];
    invert(matrix, inverse, heights);
    int cells[3];
    for (int k = 0; k < 3; ++k) {
        cells[k] = std::max(1, 2 * static_cast<int>(std::min(heights[k] / (4.0 * cutoff), 1e6)));
    }
    for (std::int64_t i = 0; i < n; ++i) {
        if (points != nullptr && points[i] == 0) continue;
        int color = 0;
        for (int k = 0; k < 3; ++k) {
            double f = 0.0;
            for (int e = 0; e < 3; ++e) {
                f += (positions[3 * i + e] - origin[e]) * inverse[3 * e + k];
            }
            if (pbc[k]) f -= std::floor(f);
            // a place on a face, by its rounding, may be in the cell on either side:
            // who waits for whom is asked of the rows, never of the cells
            const double cell = std::clamp(f, 0.0, 1.0) * cells[k];
            color |= (std::min(static_cast<int>(cell), cells[k] - 1) & 1) << k;
        }
        points_.push_back(i);
        color_.push_back(static_cast<std::uint8_t>(color));
        x_.insert(x_.end(), positions + 3 * i, positions + 3 * i + 3);
    }
}

std::vector<ExchangePoints::Decision> ExchangePoints::order(std::uint64_t seed,
                                                            std::uint64_t number) const {
    // By color, then by two random words. The words belong to the number of a
    // point, which tells who was there; but they are independent and alike for
    // all, so the order they give does not. A tie goes by the place, never by the
    // number.
    struct Key {
        std::uint8_t color;
        std::array<std::uint64_t, 2> words;
        double uniform;
        std::size_t point;
    };
    std::vector<Key> keys(points_.size());
    parallel_for(static_cast<std::int64_t>(keys.size()), 0,
                 [&](std::int64_t begin, std::int64_t end) {
                     for (std::int64_t p = begin; p < end; ++p) {
                         const auto k = static_cast<std::size_t>(p);
                         const random::Block words = words_of(seed, number, kDecision, p);
                         keys[k] = Key{color_[k],
                                       {words.v[1], words.v[2]},
                                       random::open_uniform(words.v[0]),
                                       k};
                     }
                 });
    std::sort(keys.begin(), keys.end(), [&](const Key& a, const Key& b) {
        if (a.color != b.color) return a.color < b.color;
        if (a.words != b.words) return a.words < b.words;
        const double *x = &x_[3 * a.point], *y = &x_[3 * b.point];
        return std::lexicographical_compare(x, x + 3, y, y + 3);
    });
    std::vector<Decision> out;
    out.reserve(keys.size());
    for (const Key& key : keys) out.push_back({points_[key.point], key.uniform, key.color});
    return out;
}

std::int64_t trial_number(double mean, std::uint64_t seed, std::uint64_t number) {
    if (!(mean >= 0.0 && mean < 1e9)) {
        throw std::invalid_argument("the mean number of trial points must be from 0 to 1e9");
    }
    const auto parts = static_cast<std::int64_t>(std::ceil(mean / 16.0));
    const double each = parts == 0 ? 0.0 : mean / static_cast<double>(parts);
    std::int64_t count = 0;
    for (std::int64_t part = 0; part < parts; ++part) {
        const double u = random::open_uniform(words_of(seed, number, kNumber, part).v[0]);
        double chance = std::exp(-each), sum = chance;
        // the sum may stay below u by its rounding: what is left is below that
        for (int k = 1; u > sum && chance > 1e-18; ++k) {
            chance *= each / k;
            sum += chance;
            ++count;
        }
    }
    return count;
}

void trial_places(std::int64_t count, std::uint64_t seed, std::uint64_t number, double* out) {
    parallel_for(count, 0, [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t i = begin; i < end; ++i) {
            const random::Block words = words_of(seed, number, kPlace, i);
            for (int k = 0; k < 3; ++k) out[3 * i + k] = random::open_uniform(words.v[k]);
        }
    });
}

ExchangeCounts ExchangePoints::round(const Rows& rows, std::int32_t* species, int gas,
                                     int nothing, std::uint64_t seed, std::uint64_t number,
                                     double kt, double log_ratio, double min_distance,
                                     const ExchangeEnergies& energies) const {
    if (!(min_distance <= cutoff_)) {
        throw std::invalid_argument("min_distance must be at most the cutoff");
    }
    const std::vector<Decision> order = this->order(seed, number);
    const std::size_t count = order.size();
    ExchangeCounts counts;
    const auto each_around = [&](std::int64_t i, auto&& body) {
        body(i);
        for (auto p = rows.offsets[i]; p < rows.offsets[i + 1]; ++p) {
            body(static_cast<std::int64_t>(rows.neighbors[p]));
        }
    };
    const auto crowded = [&](std::int64_t i) {
        for (auto p = rows.offsets[i]; p < rows.offsets[i + 1]; ++p) {
            const auto j = static_cast<std::int64_t>(rows.neighbors[p]);
            if (rows.distances[p] < min_distance && species[j] != nothing && j != i) return true;
        }
        return false;
    };
    // the steps at which an atom, or a point, was last claimed, by a change of the
    // step or by a point that waits for one, and was last reached by a change made
    std::vector<std::int64_t> claimed(rows.offsets.size() - 1, 0), reached(claimed);
    // a point to decide, whose energy change stays right until a change is made that
    // reaches an atom of its own
    struct Left {
        const Decision* point;
        double change;
        bool passed, known;
    };
    std::vector<Left> left, waiting;
    std::vector<Move> moves, made;
    std::vector<double> changes;
    const auto move_of = [&](std::int64_t i) {
        return Move{i, -1, species[i] == gas ? nothing : gas, 0};
    };
    for (std::size_t first = 0, last; first < count; first = last) {
        left.clear();
        for (last = first; last < count && order[last].color == order[first].color; ++last) {
            left.push_back({&order[last], 0.0, false, false});
            const bool there = species[order[last].atom] == gas;
            ++(there ? counts.present : counts.trials);
        }
        while (!left.empty()) {
            ++counts.steps;
            parallel_for(static_cast<std::int64_t>(left.size()), 0,
                         [&](std::int64_t begin, std::int64_t end) {
                             for (std::int64_t k = begin; k < end; ++k) {
                                 if (!left[k].known) left[k].passed = crowded(left[k].point->atom);
                             }
                         });
            moves.clear();
            for (const Left& one : left) {
                if (!one.known && !one.passed) moves.push_back(move_of(one.point->atom));
            }
            changes.resize(moves.size());
            if (!moves.empty()) energies.changes(moves, changes);
            counts.energies += static_cast<std::int64_t>(moves.size());
            std::size_t next = 0;
            for (Left& one : left) {
                if (!one.known && !one.passed) one.change = changes[next++];
                one.known = true;
            }
            made.clear();
            waiting.clear();
            for (const Left& one : left) {
                const std::int64_t i = one.point->atom;
                bool waits = false;
                each_around(i, [&](std::int64_t j) { waits = waits || claimed[j] == counts.steps; });
                if (waits) {
                    waiting.push_back(one);
                } else {
                    if (one.passed) continue;
                    const Move move = move_of(i);
                    const double rise = one.change + (move.to_a == gas ? -kt : kt) * log_ratio;
                    // A change that is not finite is refused both ways: that it is not
                    // is of the two states, whichever comes first.
                    if (!std::isfinite(one.change) ||
                        !(rise < -kt * std::log(one.point->uniform))) {
                        continue;
                    }
                    made.push_back(move);
                    counts.energy += one.change;
                    ++(move.to_a == gas ? counts.inserted : counts.removed);
                    each_around(i, [&](std::int64_t j) { reached[j] = counts.steps; });
                }
                each_around(i, [&](std::int64_t j) { claimed[j] = counts.steps; });
            }
            for (Left& one : waiting) {
                each_around(one.point->atom, [&](std::int64_t j) {
                    one.known = one.known && reached[j] != counts.steps;
                });
            }
            if (!made.empty()) {
                energies.make(made);
                for (const Move& move : made) species[move.a] = move.to_a;
            }
            left.swap(waiting);
        }
    }
    return counts;
}

ExchangeChain::ExchangeChain(int elements, double cutoff, const MakeEnergy& make, std::int64_t n,
                             const std::int32_t* species, const double* positions,
                             const double* matrix, const double* origin, const bool* pbc,
                             const std::int64_t* offsets, const index_t* neighbors,
                             const std::int8_t* shifts, int gas, const std::uint8_t* points,
                             std::uint64_t seed)
    : seed_(seed),
      gas_(gas),
      nothing_(elements - 1),
      rows_(rows_within(cutoff, n, positions, matrix, offsets, neighbors, shifts)),
      energy_(make(rows_)),
      species_(species, species + n),
      points_(n, positions, matrix, origin, pbc, cutoff, points) {
    if (gas < 0 || gas >= nothing_) {
        throw std::invalid_argument("the gas needs a species of the potential");
    }
    for (std::int64_t i = 0; i < n; ++i) {
        if ((points == nullptr || points[i] != 0) && species[i] != gas && species[i] != nothing_) {
            throw std::invalid_argument("a point that comes and goes is of the gas or nothing");
        }
    }
}

double ExchangeChain::energy() {
    fresh_ = true;
    return energy_->refresh(species_.data(), {});
}

ExchangeCounts ExchangeChain::round(std::uint64_t number, double kt, double log_ratio,
                                    double min_distance) {
    if (!(kt > 0.0)) throw std::invalid_argument("exchanges need a positive temperature");
    if (!fresh_) energy();
    fresh_ = false;  // from here on by the changes
    const std::int64_t grain = energy_->grain();
    const std::int64_t together = grain == 0 ? kTogetherShared : kTogether;
    trials_.resize(static_cast<std::size_t>(together));
    // some of the moves at a time, into the trials
    const auto each = [&](const std::vector<Move>& moves, bool apart, auto&& use) {
        const auto count = static_cast<std::int64_t>(moves.size());
        for (std::int64_t first = 0; first < count; first += together) {
            const std::int64_t some = std::min(together, count - first);
            if (grain == 0) {  // the threads share the work of each
                energy_->changes(species_.data(), moves.data() + first, some, trials_.data(),
                                 apart);
            } else {
                parallel_for(some, grain, [&](std::int64_t begin, std::int64_t end) {
                    energy_->changes(species_.data(), moves.data() + first + begin, end - begin,
                                     trials_.data() + begin, apart);
                });
            }
            use(first, some);
        }
    };
    ExchangeEnergies energies;
    energies.changes = [&](const std::vector<Move>& moves, std::vector<double>& changes) {
        each(moves, false, [&](std::int64_t first, std::int64_t some) {
            for (std::int64_t k = 0; k < some; ++k) changes[first + k] = trials_[k].energy;
        });
    };
    energies.make = [&](const std::vector<Move>& moves) {
        each(moves, true, [&](std::int64_t, std::int64_t some) {
            for (std::int64_t k = 0; k < some; ++k) energy_->accept(trials_[k]);
        });
    };
    return points_.round(rows_, species_.data(), gas_, nothing_, seed_, number, kt, log_ratio,
                         min_distance, energies);
}

}  // namespace mdapy::monte_carlo
