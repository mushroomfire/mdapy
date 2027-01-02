// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "ions/ranges.h"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <numbers>
#include <numeric>
#include <ranges>
#include <stdexcept>
#include <utility>

namespace mdapy::ions {

namespace {

constexpr double kBin = 2.0;         // Angstrom
constexpr double kDeviations = 5.0;  // of a displacement that the search allows for

std::array<double, 9> inverse(const std::array<double, 9>& m) {
    // of a matrix whose first two rows have no third component
    const double det = m[0] * m[4] - m[1] * m[3];
    if (!(det != 0.0) || !(m[8] > 0.0) || m[2] != 0.0 || m[5] != 0.0) {
        throw std::invalid_argument("ions: a cell that is not flat at the surface");
    }
    const double a = m[4] / det, b = -m[1] / det, c = -m[3] / det, d = m[0] / det;
    return {a, b, 0.0, c, d, 0.0, -(m[6] * a + m[7] * c) / m[8], -(m[6] * b + m[7] * d) / m[8],
            1.0 / m[8]};
}

// Joins the bins in pairs.
void widen(Losses& losses) {
    for (auto* values : {&losses.electronic, &losses.nuclear}) {
        const std::size_t half = (values->size() + 1) / 2;
        for (std::size_t k = 0; k < half; ++k) {
            const double next = 2 * k + 1 < values->size() ? (*values)[2 * k + 1] : 0.0;
            (*values)[k] = (*values)[2 * k] + next;
        }
        values->resize(half);
    }
    losses.width *= 2.0;
}

void add(Losses& losses, double depth, double electronic, double nuclear) {
    const double deep = std::max(depth, 0.0);
    while (deep >= losses.width * static_cast<double>(kMostBins)) widen(losses);
    const auto bin = static_cast<std::size_t>(deep / losses.width);
    if (bin >= losses.electronic.size()) {
        losses.electronic.resize(bin + 1);
        losses.nuclear.resize(bin + 1);
    }
    losses.electronic[bin] += electronic;
    losses.nuclear[bin] += nuclear;
}

// What an ion gives away, and the arrays of its list.
struct HostBook {
    std::vector<Recoil>& recoils;
    Losses& losses;

    bool room(const Alone&, int) const { return true; }
    void hit(int, const Recoil& recoil) { recoils.push_back(recoil); }
    void lose(double depth, double electronic, double nuclear) {
        add(losses, depth, electronic, nuclear);
    }
};

struct HostAtoms {
    std::vector<double> numbers = std::vector<double>(Near::kNumbers * kMostAtoms);
    std::vector<std::uint64_t> images = std::vector<std::uint64_t>(kMostAtoms);
    std::vector<std::int32_t> names = std::vector<std::int32_t>(Near::kNames * kMostAtoms);

    Near list() {
        return {.numbers = numbers.data(),
                .images = images.data(),
                .names = names.data(),
                .capacity = kMostAtoms};
    }
};

// Tables that stay where they are, and keep those made for the view.
struct Kept {
    std::vector<std::vector<LayerView>> layers;
    std::vector<std::vector<FrameView>> frames;
    std::vector<std::vector<Repulsion>> pairs;

    template <class T>
    const T* operator()(std::span<const T> values) {
        if constexpr (std::same_as<T, LayerView>) {
            return layers.emplace_back(values.begin(), values.end()).data();
        } else if constexpr (std::same_as<T, FrameView>) {
            return frames.emplace_back(values.begin(), values.end()).data();
        } else if constexpr (std::same_as<T, Repulsion>) {
            return pairs.emplace_back(values.begin(), values.end()).data();
        } else {
            return values.data();
        }
    }
};

void fly(const TargetView& target, std::uint64_t seed, double threshold, Flight& f,
         Account& account, const Near& atoms, HostBook& book) {
    const Alone team;
    while (f.stage != kDone) {
        if (f.stage == kRenew) {
            renew(target, team, seed, threshold, f, account, atoms, book);
        } else if (f.stage == kStep) {
            advance(target, team, seed, f, account, atoms, book);
        } else if (f.stage == kSettle) {
            settle(target, team, threshold, f, account, atoms, book);
        } else {
            throw InvalidInput("the target has too many atoms near one place");
        }
    }
}

GroupLosses group(std::span<Losses> losses, std::int64_t first) {
    GroupLosses out{.width = kFirstWidth, .bins = 1, .sums = {}};
    for (const Losses& one : losses) out.width = std::max(out.width, one.width);
    for (Losses& one : losses) {
        while (one.width < out.width) widen(one);
        out.bins = std::max(out.bins, one.electronic.size());
    }
    out.sums.assign(kGroups * out.bins * 2, 0.0);
    for (std::size_t n = 0; n < losses.size(); ++n) {
        const std::size_t part = (static_cast<std::size_t>(first) + n) % kGroups;
        double* sums = out.sums.data() + part * out.bins * 2;
        for (std::size_t k = 0; k < losses[n].electronic.size(); ++k) {
            sums[2 * k] += losses[n].electronic[k];
            sums[2 * k + 1] += losses[n].nuclear[k];
        }
    }
    return out;
}

}  // namespace

Target::Target(std::vector<Layer> layers, Pairs pairs, LocalStopping local, double ion_mass)
    : layers_(std::move(layers)),
      pairs_(std::move(pairs)),
      local_(std::move(local)),
      ion_mass_(ion_mass) {
    const std::size_t kinds = pairs_.charges.size();
    if (layers_.empty() || layers_.size() > static_cast<std::size_t>(kMostLayers) || kinds == 0) {
        throw std::invalid_argument("ions: no layers, too many or no atoms");
    }
    cutoff_ = std::ranges::max(pairs_.cutoffs);
    double widest = 0.0;
    tops_.push_back(0.0);
    for (Layer& layer : layers_) {
        tops_.push_back(tops_.back() + layer.thickness);
        for (std::size_t k = 0; k < kinds; ++k) {
            const auto root = std::span(layer.roots).subspan(9 * k, 9);
            widest = std::max(
                widest, std::inner_product(root.begin(), root.end(), root.begin(), 0.0));
        }
        const auto& m = layer.cell;
        const auto inv = inverses_.emplace_back(inverse(m));
        std::array<int, 3>& shape = shapes_.emplace_back();
        for (std::size_t d = 0; d < 3; ++d) {  // by the distance of the faces
            const double height = 1.0 / std::hypot(inv[d], inv[3 + d], inv[6 + d]);
            shape[d] = std::max(1, static_cast<int>(height / kBin));
        }
        auto& frames = cells_.emplace_back();
        for (Frame& frame : layer.frames) {
            Cells& cells = frames.emplace_back();
            const auto total = static_cast<std::size_t>(shape[0]) *
                               static_cast<std::size_t>(shape[1]) *
                               static_cast<std::size_t>(shape[2]);
            std::vector<std::size_t> bins(frame.kinds.size());
            cells.first.assign(total + 1, 0);
            for (std::size_t a = 0; a < bins.size(); ++a) {
                std::size_t bin = 0;
                for (std::size_t d = 0; d < 3; ++d) {
                    const int n = shape[d];
                    const int at = static_cast<int>(frame.places[3 * a + d] * n);
                    bin = bin * static_cast<std::size_t>(n) +
                          static_cast<std::size_t>(std::clamp(at, 0, n - 1));
                }
                bins[a] = bin;
                ++cells.first[bin + 1];
            }
            std::partial_sum(cells.first.begin(), cells.first.end(), cells.first.begin());
            cells.atoms.resize(bins.size());
            std::vector<std::int32_t> next(cells.first.begin(), cells.first.end() - 1);
            Frame sorted{.places = std::vector<double>(frame.places.size()),
                         .kinds = std::vector<std::int32_t>(bins.size())};
            for (std::size_t a = 0; a < bins.size(); ++a) {
                const auto to = static_cast<std::size_t>(next[bins[a]]++);
                cells.atoms[to] = static_cast<std::int32_t>(a);
                sorted.kinds[to] = frame.kinds[a];
                for (std::size_t d = 0; d < 3; ++d) {
                    sorted.places[3 * to + d] = frame.places[3 * a + d];
                }
            }
            frame = std::move(sorted);
        }
    }
    margin_ = kDeviations * std::sqrt(widest);
    const double reach = local_.on ? std::max(cutoff_, kDensityReach) : cutoff_;
    radius_ = reach + kSkin + margin_;
}

double Target::atoms_within(double radius) const {
    double most = 0.0;
    for (const Layer& layer : layers_) {
        const auto& m = layer.cell;
        const double volume = std::abs((m[0] * m[4] - m[1] * m[3]) * m[8]);
        for (const Frame& frame : layer.frames) {
            most = std::max(most, static_cast<double>(frame.kinds.size()) / volume);
        }
    }
    return most * 4.0 / 3.0 * std::numbers::pi * radius * radius * radius;
}

Flights Target::run(std::uint64_t seed, std::int64_t first, std::span<const double> positions,
                    std::span<const double> directions, std::span<const double> energies,
                    double threshold, const Control& control) const {
    const std::size_t count = energies.size();
    Flights out;
    out.ions.resize(count);
    std::vector<Losses> losses(count,
                               {.width = kFirstWidth, .electronic = {}, .nuclear = {}});
    std::vector<std::vector<Recoil>> recoils(count);
    Kept kept;
    const TargetView target = view(kept);
    parallel_for(
        static_cast<std::int64_t>(count), 1,
        [&](std::int64_t from, std::int64_t to) {
            HostAtoms atoms;
            for (std::int64_t n = from; n < to; ++n) {
                const auto i = static_cast<std::size_t>(n);
                const double* position = positions.data() + 3 * i;
                Flight flight = begin(target, position, directions.data() + 3 * i, energies[i]);
                const auto number = static_cast<std::uint64_t>(first + n);
                Account account = open(number, position, energies[i]);
                HostBook book{.recoils = recoils[i], .losses = losses[i]};
                fly(target, seed, threshold, flight, account, atoms.list(), book);
                out.ions[i] = end(target, flight, account);
            }
        },
        control);
    std::size_t total = 0;
    for (const auto& part : recoils) total += part.size();
    out.recoils.reserve(total);
    for (const auto& part : recoils) {
        out.recoils.insert(out.recoils.end(), part.begin(), part.end());
    }
    out.losses = group(losses, first);
    return out;
}

std::array<double, 2> Target::mean_factor(int layer, std::int64_t samples, std::uint64_t seed,
                                          const Control& control) const {
    const auto& m = layers_.at(static_cast<std::size_t>(layer)).cell;
    Kept kept;
    const TargetView target = view(kept);
    const double top = target.layers[layer].top;
    using Sum = std::array<double, 2>;
    const Sum sums = parallel_reduce(
        samples, 256, Sum{},
        [&](std::int64_t begin, std::int64_t end) {
            Sum sum{};
            for (std::int64_t n = begin; n < end; ++n) {
                // the additive sequence of the powers of 1 / 1.2207440846...
                constexpr double kSteps[3] = {0.8191725133961644, 0.6710436067037892,
                                              0.5497004779019701};
                double f[3];
                for (int d = 0; d < 3; ++d) {
                    const double x = 0.5 + static_cast<double>(n) * kSteps[d];
                    f[d] = x - std::floor(x);
                }
                const double at[3] = {f[0] * m[0] + f[1] * m[3] + f[2] * m[6],
                                      f[0] * m[1] + f[1] * m[4] + f[2] * m[7],
                                      f[2] * m[8] + top};
                const Draw draw{.seed = seed, .ion = static_cast<std::uint64_t>(n)};
                bool matter = false;
                double electrons = 0.0;
                const auto found = [&](const Alone&, const Bin& bin) {
                    Site site;
                    for (std::int32_t k = bin.first; k < bin.last; ++k) {
                        if (!bin.site(k, site)) continue;
                        const double apart2 = distance2(site.position, at);
                        matter = matter || apart2 < kMatterReach * kMatterReach;
                        if (!target.local_on) continue;
                        double place[3];
                        copy3(site.position, place);
                        displace(target, site.image, site.atom, site.kind, draw, place);
                        const double r2 = distance2(at, place);
                        if (r2 < kDensityReach * kDensityReach) {
                            electrons += electrons_of(target, site.kind, r2);
                        }
                    }
                };
                const Ball ball{at, kMatterReach + margin_, -kEndless, kEndless};
                search(target, Alone{}, layer, ball, draw, found);
                if (!matter) continue;
                sum[0] += 1.0;
                sum[1] += target.local_on ? local_factor(target.local, electrons) : 1.0;
            }
            return sum;
        },
        [](const Sum& a, const Sum& b) { return Sum{a[0] + b[0], a[1] + b[1]}; }, control);
    return {sums[0] / static_cast<double>(samples), sums[1] / std::max(sums[0], 1.0)};
}

}  // namespace mdapy::ions
