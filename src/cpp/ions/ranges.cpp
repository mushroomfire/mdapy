// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "ions/ranges.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <ranges>
#include <stdexcept>
#include <utility>

#include "core/philox.h"

namespace mdapy::ions {

namespace {

constexpr double kSkin = 1.0;        // Angstrom
constexpr double kBin = 2.0;         // Angstrom
constexpr double kDeviations = 5.0;  // of a displacement that the search allows for
constexpr int kMostAtoms = 384;      // near an ion
constexpr double kAtRest = 1e-3;     // eV
constexpr std::int64_t kMostSteps = 20'000'000;
constexpr double kFirstWidth = 0.5;  // Angstrom, of a bin of the losses
constexpr std::size_t kMostBins = 4096;
constexpr std::int64_t kHalfImages = 1 << 19;
// The places of the counter of an image that atoms do not use.
constexpr std::uint64_t kShift = ~std::uint64_t{0};
constexpr std::uint64_t kFrame = kShift - 1;

double distance2(const double* a, const double* b) {
    const double apart[3] = {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
    return dot(apart, apart);
}

std::uint64_t image_key(std::int64_t i, std::int64_t j, std::int64_t k, std::size_t layer) {
    const auto part = [](std::int64_t n) {
        return static_cast<std::uint64_t>(n + kHalfImages) & (2 * kHalfImages - 1);
    };
    return part(i) << 44 | part(j) << 24 | part(k) << 4 | layer;
}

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
    if (layers_.empty() || layers_.size() > kMostLayers || kinds == 0) {
        throw std::invalid_argument("ions: no layers, too many or no atoms");
    }
    for (std::size_t k = 0; k < kinds; ++k) {
        repulsions_.push_back(
            {.coefficients = pairs_.coefficients.data() +
                             4 * k * static_cast<std::size_t>(pairs_.count),
             .count = pairs_.count,
             .inverse_step = pairs_.count / pairs_.cutoffs[k],
             .charge = pairs_.charges[k],
             .shift = pairs_.shifts[k],
             .slope = pairs_.slopes[k],
             .cutoff = pairs_.cutoffs[k]});
    }
    cutoff_ = std::ranges::max(pairs_.cutoffs);
    reach_ = local_.on ? std::max(cutoff_, kDensityReach) : cutoff_;
    double widest = 0.0;
    tops_.push_back(0.0);
    for (const Layer& layer : layers_) {
        tops_.push_back(tops_.back() + layer.thickness);
        for (std::size_t k = 0; k < kinds; ++k) {
            const auto root = std::span(layer.roots).subspan(9 * k, 9);
            widest = std::max(
                widest, std::inner_product(root.begin(), root.end(), root.begin(), 0.0));
        }
        const auto& m = layer.cell;
        const auto inv = inverses_.emplace_back(inverse(m));
        std::array<int, 3> shape;
        for (std::size_t d = 0; d < 3; ++d) {  // by the distance of the faces
            const double height = 1.0 / std::hypot(inv[d], inv[3 + d], inv[6 + d]);
            shape[d] = std::max(1, static_cast<int>(height / kBin));
        }
        auto& frames = cells_.emplace_back();
        for (const Frame& frame : layer.frames) {
            Cells& cells = frames.emplace_back();
            cells.shape = shape;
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
            for (std::size_t a = 0; a < bins.size(); ++a) {
                cells.atoms[static_cast<std::size_t>(next[bins[a]]++)] =
                    static_cast<std::int32_t>(a);
            }
        }
    }
    margin_ = kDeviations * std::sqrt(widest);
}

// Calls found(site) for the atoms of a layer whose site is within the radius.
template <class Found>
void Target::sites(std::size_t layer, double top, double bottom, const double* center,
                   double radius, std::uint64_t seed, std::uint64_t ion, Found&& found) const {
    const Layer& material = layers_[layer];
    const auto& m = material.cell;
    const auto& inv = inverses_[layer];
    const double depth = center[2] - tops_[layer];
    std::size_t chosen = 0;
    if (material.frames.size() > 1) {
        const auto words =
            random::philox({{image_key(0, 0, 0, layer), kFrame, 0, 0}}, seed, ion);
        chosen = static_cast<std::size_t>(words.v[0] % material.frames.size());
    }
    const Frame& frame = material.frames[chosen];
    const Cells& cells = cells_[layer][chosen];
    std::array<double, 3> width;  // of the sphere, in bins
    for (std::size_t d = 0; d < 3; ++d) {
        width[d] = radius * std::hypot(inv[d], inv[3 + d], inv[6 + d]) * cells.shape[d];
    }
    const auto floor_of = [](double x) { return static_cast<std::int64_t>(std::floor(x)); };
    const auto image_of = [](std::int64_t bin, int n) {
        return bin >= 0 ? bin / n : -((-bin + n - 1) / n);
    };
    const double c = depth * inv[8] * cells.shape[2];
    std::int64_t low = floor_of(c - width[2]), high = floor_of(c + width[2]);
    if (!material.repeated) {
        low = std::max<std::int64_t>(low, 0);
        high = std::min<std::int64_t>(high, cells.shape[2] - 1);
    }
    std::int64_t last = std::numeric_limits<std::int64_t>::min();
    double side[2] = {0.0, 0.0}, a = 0.0, b = 0.0;
    for (std::int64_t k = low; k <= high; ++k) {
        const std::int64_t image_k = image_of(k, cells.shape[2]);
        if (image_k != last) {
            last = image_k;
            if (material.shifted) {
                const auto words =
                    random::philox({{image_key(0, 0, image_k, layer), kShift, 0, 0}}, seed, ion);
                const double u = random::open_uniform(words.v[0]);
                const double v = random::open_uniform(words.v[1]);
                side[0] = u * m[0] + v * m[3];
                side[1] = u * m[1] + v * m[4];
            }
            const double x = center[0] - side[0], y = center[1] - side[1];
            a = (x * inv[0] + y * inv[3] + depth * inv[6]) * cells.shape[0];
            b = (x * inv[1] + y * inv[4] + depth * inv[7]) * cells.shape[1];
        }
        const std::int64_t first_a = floor_of(a - width[0]), last_a = floor_of(a + width[0]);
        const std::int64_t first_b = floor_of(b - width[1]), last_b = floor_of(b + width[1]);
        for (std::int64_t i = first_a; i <= last_a; ++i) {
            const std::int64_t image_i = image_of(i, cells.shape[0]);
            for (std::int64_t j = first_b; j <= last_b; ++j) {
                const std::int64_t image_j = image_of(j, cells.shape[1]);
                const auto bin = static_cast<std::size_t>(
                    ((i - image_i * cells.shape[0]) * cells.shape[1] + j -
                     image_j * cells.shape[1]) *
                        cells.shape[2] +
                    k - image_k * cells.shape[2]);
                for (std::int32_t n = cells.first[bin]; n < cells.first[bin + 1]; ++n) {
                    const std::int32_t atom = cells.atoms[static_cast<std::size_t>(n)];
                    const double* place =
                        frame.places.data() + 3 * static_cast<std::size_t>(atom);
                    const double f[3] = {place[0] + static_cast<double>(image_i),
                                         place[1] + static_cast<double>(image_j),
                                         place[2] + static_cast<double>(image_k)};
                    Site site{
                        .position = {f[0] * m[0] + f[1] * m[3] + f[2] * m[6] + side[0],
                                     f[0] * m[1] + f[1] * m[4] + f[2] * m[7] + side[1],
                                     f[2] * m[8]},
                        .image = image_key(image_i, image_j, image_k, layer),
                        .atom = atom,
                        .kind = frame.kinds[static_cast<std::size_t>(atom)]};
                    if (site.position[2] < top || !(site.position[2] < bottom)) continue;
                    site.position[2] += tops_[layer];
                    if (distance2(site.position, center) < radius * radius) found(site);
                }
            }
        }
    }
}

// The same for all layers, each between its top and its bottom.
template <class Found>
void Target::sites(const double* center, double radius, std::uint64_t seed, std::uint64_t ion,
                   Found&& found) const {
    for (std::size_t layer = 0; layer < layers_.size(); ++layer) {
        if (center[2] + radius < tops_[layer] || center[2] - radius > tops_[layer + 1]) continue;
        // a film holds all its atoms, the last of them at its bottom
        const double bottom = layers_[layer].repeated ? layers_[layer].thickness
                                                      : std::numeric_limits<double>::infinity();
        const double top =
            layers_[layer].repeated ? 0.0 : -std::numeric_limits<double>::infinity();
        sites(layer, top, bottom, center, radius, seed, ion, found);
    }
}

void Target::displace(const Site& site, std::uint64_t seed, std::uint64_t ion,
                      double* out) const {
    std::copy_n(site.position, 3, out);
    if (margin_ == 0.0) return;
    const double* root =
        layers_[site.image & (kMostLayers - 1)].roots.data() + 9 * static_cast<std::size_t>(site.kind);
    double noise[3];
    random::normal3(seed, ion, site.image, static_cast<std::uint64_t>(site.atom), noise);
    for (int d = 0; d < 3; ++d) out[d] += dot(root + 3 * d, noise);
}

// The layer of a depth, or the number of layers outside the target.
std::size_t Target::layer_at(double depth) const {
    if (depth < 0.0 || depth > tops_.back()) return layers_.size();
    const auto above = std::ranges::upper_bound(tops_, depth);
    return std::min(static_cast<std::size_t>(above - tops_.begin()) - 1, layers_.size() - 1);
}

void Target::fly(std::uint64_t seed, std::uint64_t number, double threshold, Ion& ion,
                 std::vector<Recoil>& recoils, Losses& losses) const {
    const double* masses = pairs_.inverse_masses.data();
    const double first = ion.energy;
    const double start = ion.position[2];
    Flight now{};
    const double speed = std::sqrt(2.0 * first / ion_mass_);
    for (int d = 0; d < 3; ++d) {
        now.position[d] = ion.position[d];
        now.velocity[d] = speed * ion.direction[d];
    }
    std::array<Near, kMostAtoms> atoms;
    std::array<double[3], kMostAtoms> push;
    int count = 0;
    const double radius = reach_ + kSkin + margin_;
    double center[3] = {0.0, 0.0, -std::numeric_limits<double>::infinity()};  // of the list

    const auto leave = [&](const Near& atom) {
        if (!atom.moved) return;
        const double energy = 0.5 / masses[atom.kind] * dot(atom.velocity, atom.velocity);
        ion.nuclear += energy;
        add(losses, atom.site[2], 0.0, energy);
        if (energy < threshold) return;
        Recoil& recoil = recoils.emplace_back();
        recoil.ion = static_cast<std::int64_t>(number);
        recoil.energy = energy;
        recoil.atom = atom.atom;
        recoil.kind = atom.kind;
        recoil.layer = static_cast<std::int32_t>(atom.image & (kMostLayers - 1));
        const double length = std::sqrt(dot(atom.velocity, atom.velocity));
        for (int d = 0; d < 3; ++d) {
            recoil.position[d] = atom.site[d];
            recoil.direction[d] = atom.velocity[d] / length;
        }
    };
    // An atom stays in the list as long as its site could be found again, so
    // that one that was hit never comes back to its site beside the ion.
    const auto renew = [&] {
        double before[3];
        std::copy_n(center, 3, before);
        std::copy_n(now.position, 3, center);
        int kept = 0;
        for (int i = 0; i < count; ++i) {
            const Near& atom = atoms[static_cast<std::size_t>(i)];
            const double near = reach_ + kSkin;
            if (distance2(atom.site, center) < radius * radius ||
                (atom.moved && distance2(atom.position, center) < near * near)) {
                atoms[static_cast<std::size_t>(kept++)] = atom;
            } else {
                leave(atom);
            }
        }
        count = kept;
        sites(center, radius, seed, number, [&](const Site& site) {
            if (distance2(site.position, before) < radius * radius) return;  // in the list
            for (int i = 0; i < kept; ++i) {
                const Near& atom = atoms[static_cast<std::size_t>(i)];
                if (atom.atom == site.atom && atom.image == site.image) return;
            }
            if (count == kMostAtoms) {
                throw InvalidInput("the target has too many atoms near one place");
            }
            Near& atom = atoms[static_cast<std::size_t>(count++)];
            atom = {};
            displace(site, seed, number, atom.position);
            std::copy_n(site.position, 3, atom.site);
            atom.image = site.image;
            atom.atom = site.atom;
            atom.kind = site.kind;
        });
    };
    const auto in_matter = [&] {
        for (int i = 0; i < count; ++i) {
            if (distance2(atoms[static_cast<std::size_t>(i)].position, now.position) <
                kMatterReach * kMatterReach) {
                return true;
            }
        }
        if (radius >= kMatterReach + kSkin) return false;
        bool found = false;
        sites(now.position, kMatterReach, seed, number, [&](const Site&) { found = true; });
        return found;
    };

    renew();
    forces(repulsions_.data(), now, atoms.data(), push.data(), count);
    const double brought = now.potential;
    double slow = 0.0;
    ion.fate = kUnfinished;
    for (std::int64_t steps = 0; steps < kMostSteps; ++steps) {
        const double step = 1.0 / step_rate(repulsions_.data(), masses, ion_mass_, now,
                                            atoms.data(), count);
        kick(masses, ion_mass_, 0.5 * step, now, atoms.data(), push.data(), count);
        drift(step, now, atoms.data(), count);
        if (distance2(now.position, center) > kSkin * kSkin) {
            renew();
        }
        forces(repulsions_.data(), now, atoms.data(), push.data(), count);
        kick(masses, ion_mass_, 0.5 * step, now, atoms.data(), push.data(), count);

        double energy = kinetic(now.velocity, ion_mass_);
        const double gone = step * std::sqrt(2.0 * energy / ion_mass_);
        ion.path += gone;
        const double depth = now.position[2];
        const std::size_t here = layer_at(depth);
        if (here < layers_.size() && in_matter()) {
            const Layer& layer = layers_[here];
            const Stopping table{.energies = layer.energies.data(),
                                 .values = layer.stopping.data(),
                                 .count = static_cast<int>(layer.energies.size())};
            double power = stopping_power(table, energy);
            if (local_.on) {
                const Local law{.densities = local_.densities.data(),
                                .factors = local_.factors.data(),
                                .count = static_cast<int>(local_.densities.size()),
                                .power = local_.power};
                power *= local_factor(law, density_at(local_.electrons.data(), local_.points,
                                                      now.position, atoms.data(), count)) /
                         layer.norm;
            }
            const double lost = brake(power, step, ion_mass_, now);
            ion.electronic += lost;
            energy -= lost;
            add(losses, depth, lost, 0.0);
        }
        if (depth < start - kLongestStep) {
            ion.fate = kReflected;
            break;
        }
        if (depth > tops_.back() + cutoff_ + margin_) {
            ion.fate = kTransmitted;
            break;
        }
        slow = energy < kStopEnergy ? slow + gone : 0.0;
        if (slow > kStopPath || energy + now.potential < kAtRest) {
            ion.fate = kStopped;
            break;
        }
    }
    for (int i = 0; i < count; ++i) leave(atoms[static_cast<std::size_t>(i)]);
    const double energy = kinetic(now.velocity, ion_mass_);
    const double length = std::sqrt(dot(now.velocity, now.velocity));
    ion.energy = energy + now.potential;
    for (int d = 0; d < 3; ++d) {
        ion.position[d] = now.position[d];
        ion.direction[d] = length > 0.0 ? now.velocity[d] / length : 0.0;
    }
    ion.violation =
        std::abs(ion.energy + ion.electronic + ion.nuclear - first - brought) / first;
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
    parallel_for(
        static_cast<std::int64_t>(count), 1,
        [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t n = begin; n < end; ++n) {
                const auto i = static_cast<std::size_t>(n);
                Ion& ion = out.ions[i];
                ion = {};
                std::copy_n(positions.data() + 3 * i, 3, ion.position);
                std::copy_n(directions.data() + 3 * i, 3, ion.direction);
                ion.energy = energies[i];
                fly(seed, static_cast<std::uint64_t>(first + n), threshold, ion, recoils[i],
                    losses[i]);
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

std::array<double, 2> Target::mean_factor(std::size_t layer, std::int64_t samples,
                                          std::uint64_t seed, const Control& control) const {
    const Layer& material = layers_.at(layer);
    const auto& m = material.cell;
    const double endless = std::numeric_limits<double>::infinity();
    const Local law{.densities = local_.densities.data(),
                    .factors = local_.factors.data(),
                    .count = static_cast<int>(local_.densities.size()),
                    .power = local_.power};
    using Sum = std::array<double, 2>;
    const Sum sums = parallel_reduce(
        samples, 256, Sum{},
        [&](std::int64_t begin, std::int64_t end) {
            Sum sum{};
            std::array<Near, kMostAtoms> atoms;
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
                                      f[2] * m[8] + tops_[layer]};
                const auto ion = static_cast<std::uint64_t>(n);
                bool matter = false;
                int count = 0;
                sites(layer, -endless, endless, at, kMatterReach + margin_, seed, ion,
                      [&](const Site& site) {
                          matter = matter || distance2(site.position, at) <
                                                 kMatterReach * kMatterReach;
                          if (!local_.on || count == kMostAtoms) return;
                          Near& atom = atoms[static_cast<std::size_t>(count++)];
                          displace(site, seed, ion, atom.position);
                          atom.kind = site.kind;
                      });
                if (!matter) continue;
                sum[0] += 1.0;
                sum[1] += local_.on ? local_factor(law, density_at(local_.electrons.data(),
                                                                   local_.points, at,
                                                                   atoms.data(), count))
                                    : 1.0;
            }
            return sum;
        },
        [](const Sum& a, const Sum& b) { return Sum{a[0] + b[0], a[1] + b[1]}; }, control);
    return {sums[0] / static_cast<double>(samples), sums[1] / std::max(sums[0], 1.0)};
}

}  // namespace mdapy::ions
