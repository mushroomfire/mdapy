// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "dft/scf/occupations.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "dft/lapack/host.h"

namespace mdapy::dft {

namespace {

constexpr double kSqrtPi = 1.77245385090551602730;
constexpr double kSqrt2 = 1.41421356237309504880;

}  // namespace

Smearing smearing_of(const std::string& name) {
    if (name == "fixed") return Smearing::Fixed;
    if (name == "gaussian") return Smearing::Gaussian;
    if (name == "fermi-dirac") return Smearing::FermiDirac;
    if (name == "methfessel-paxton") return Smearing::MethfesselPaxton;
    if (name == "marzari-vanderbilt") return Smearing::MarzariVanderbilt;
    throw std::invalid_argument("no smearing named " + name +
                                "; fixed, gaussian, fermi-dirac, methfessel-paxton or marzari-vanderbilt");
}

double smeared_occupation(Smearing smearing, double u) {
    switch (smearing) {
        case Smearing::Gaussian: return 0.5 * std::erfc(u);
        case Smearing::FermiDirac:
            return u > 0.0 ? std::exp(-u) / (1.0 + std::exp(-u)) : 1.0 / (1.0 + std::exp(u));
        case Smearing::MethfesselPaxton: return 0.5 * std::erfc(u) - u * std::exp(-u * u) / (2.0 * kSqrtPi);
        case Smearing::MarzariVanderbilt: {
            const double s = u + 1.0 / kSqrt2;
            return 0.5 * std::erfc(s) + std::exp(-s * s) / (kSqrt2 * kSqrtPi);
        }
        case Smearing::Fixed: break;
    }
    return u < 0.0 ? 1.0 : 0.0;
}

double smeared_delta(Smearing smearing, double u) {
    switch (smearing) {
        case Smearing::Gaussian: return std::exp(-u * u) / kSqrtPi;
        case Smearing::FermiDirac: {
            const double c = std::cosh(0.5 * u);
            return 0.25 / (c * c);
        }
        case Smearing::MethfesselPaxton: return std::exp(-u * u) * (1.5 - u * u) / kSqrtPi;
        case Smearing::MarzariVanderbilt: {
            const double s = u + 1.0 / kSqrt2;
            return std::exp(-s * s) * (1.0 + kSqrt2 * s) / kSqrtPi;
        }
        case Smearing::Fixed: break;
    }
    return 0.0;
}

double smeared_entropy(Smearing smearing, double u) {
    switch (smearing) {
        case Smearing::Gaussian: return -std::exp(-u * u) / (2.0 * kSqrtPi);
        case Smearing::FermiDirac: {
            const double f = smeared_occupation(smearing, u);
            double e = 0.0;
            if (f > 0.0) e += f * std::log(f);
            if (f < 1.0) e += (1.0 - f) * std::log1p(-f);
            return e;
        }
        case Smearing::MethfesselPaxton: return std::exp(-u * u) * (2.0 * u * u - 1.0) / (4.0 * kSqrtPi);
        case Smearing::MarzariVanderbilt: {
            const double s = u + 1.0 / kSqrt2;
            return -s * std::exp(-s * s) / (kSqrt2 * kSqrtPi);
        }
        case Smearing::Fixed: break;
    }
    return 0.0;
}

Occupation occupy(const std::vector<double>& eigenvalues, const std::vector<double>& weights, int bands,
                  double electrons, double f_max, Smearing smearing, double sigma) {
    const std::size_t nk = weights.size(), nb = static_cast<std::size_t>(bands);
    if (bands < 1 || eigenvalues.size() != nk * nb)
        throw std::invalid_argument("the eigenvalues are (k-points, bands)");
    double total_weight = 0.0;
    for (const double w : weights) total_weight += w;
    if (!(electrons > 0.0) || electrons > f_max * bands * total_weight + 1e-9)
        throw std::invalid_argument("the bands cannot hold the electrons");
    Occupation out;
    out.f.assign(nk * nb, 0.0);
    if (smearing == Smearing::Fixed) {
        const double filled = electrons / (f_max * total_weight);
        const int occupied = static_cast<int>(std::lround(filled));
        if (std::abs(filled - occupied) > 1e-9)
            throw std::invalid_argument("fixed occupations need whole bands of electrons; use a smearing");
        out.fermi = -std::numeric_limits<double>::infinity();
        out.lowest_empty = std::numeric_limits<double>::infinity();
        for (std::size_t k = 0; k < nk; ++k)
            for (std::size_t b = 0; b < nb; ++b) {
                const double e = eigenvalues[k * nb + b];
                if (static_cast<int>(b) < occupied) {
                    out.f[k * nb + b] = 1.0;
                    out.fermi = std::max(out.fermi, e);
                } else {
                    out.lowest_empty = std::min(out.lowest_empty, e);
                }
            }
        if (occupied == bands) out.lowest_empty = out.fermi;
        out.levels = {out.fermi, out.fermi};
        return out;
    }
    if (!(sigma > 0.0)) throw std::invalid_argument("a smearing needs a positive width");
    auto count = [&](double mu) {
        double n = 0.0;
        for (std::size_t k = 0; k < nk; ++k)
            for (std::size_t b = 0; b < nb; ++b)
                n += weights[k] * f_max * smeared_occupation(smearing, (eigenvalues[k * nb + b] - mu) / sigma);
        return n;
    };
    const auto [lo_it, hi_it] = std::minmax_element(eigenvalues.begin(), eigenvalues.end());
    double lo = *lo_it - 20.0 * sigma, hi = *hi_it + 20.0 * sigma;
    if (!(count(lo) < electrons) || !(count(hi) > electrons))
        throw std::runtime_error("no Fermi level holds the electrons; more bands are needed");
    for (int i = 0; i < 200 && hi - lo > 1e-15 * std::max(1.0, std::abs(lo)); ++i) {
        const double mid = 0.5 * (lo + hi);
        (count(mid) < electrons ? lo : hi) = mid;
    }
    const double mu = 0.5 * (lo + hi);
    out.fermi = out.lowest_empty = mu;
    out.levels = {mu, mu};
    for (std::size_t k = 0; k < nk; ++k)
        for (std::size_t b = 0; b < nb; ++b) {
            const double u = (eigenvalues[k * nb + b] - mu) / sigma;
            out.f[k * nb + b] = smeared_occupation(smearing, u);
            out.entropy += weights[k] * f_max * sigma * smeared_entropy(smearing, u);
        }
    return out;
}

Occupation occupy_fixed_moment(const std::vector<double>& eigenvalues, const std::vector<double>& weights, int bands,
                               double electrons, double moment, Smearing smearing, double sigma) {
    const std::size_t rows = weights.size(), nk = rows / 2, nb = static_cast<std::size_t>(bands);
    if (bands < 1 || rows % 2 != 0 || eigenvalues.size() != rows * nb)
        throw std::invalid_argument("the eigenvalues of a fixed moment are (2, k-points, bands)");
    if (!std::isfinite(moment) || std::abs(moment) > electrons + 1e-9)
        throw std::invalid_argument("the total moment is at most the electrons");
    const double nan = std::numeric_limits<double>::quiet_NaN();
    Occupation out;
    out.f.assign(rows * nb, 0.0);
    out.levels = {nan, nan};
    out.lowest_empty = std::numeric_limits<double>::infinity();
    for (std::size_t s = 0; s < 2; ++s) {
        const double held = 0.5 * (s == 0 ? electrons + moment : electrons - moment);
        const auto first = eigenvalues.begin() + static_cast<std::ptrdiff_t>(s * nk * nb);
        const auto last = first + static_cast<std::ptrdiff_t>(nk * nb);
        if (held < 1e-9) {  // no electrons of this spin: its bands empty
            out.lowest_empty = std::min(out.lowest_empty, *std::min_element(first, last));
            continue;
        }
        const std::vector<double> e(first, last);
        const std::vector<double> w(weights.begin() + static_cast<std::ptrdiff_t>(s * nk),
                                    weights.begin() + static_cast<std::ptrdiff_t>((s + 1) * nk));
        const Occupation one = occupy(e, w, bands, held, 1.0, smearing, sigma);
        std::copy(one.f.begin(), one.f.end(), out.f.begin() + static_cast<std::ptrdiff_t>(s * nk * nb));
        out.entropy += one.entropy;
        out.levels[s] = one.fermi;
        out.lowest_empty = std::min(out.lowest_empty, one.lowest_empty);
    }
    const double up = out.levels[0], down = out.levels[1];
    if (std::isnan(up) || std::isnan(down))
        out.fermi = std::isnan(up) ? down : up;
    else
        out.fermi = smearing == Smearing::Fixed ? std::max(up, down) : 0.5 * (up + down);
    if (smearing != Smearing::Fixed) out.lowest_empty = out.fermi;
    return out;
}

Occupation occupy_followed(const std::vector<double>& eigenvalues, int bands, double electrons, double moment,
                           const std::vector<FollowedOrbital>& orbitals) {
    const std::size_t nb = static_cast<std::size_t>(std::max(bands, 0));
    if (bands < 1 || eigenvalues.size() != 2 * nb)
        throw std::invalid_argument("the eigenvalues of an excited state are (2, bands)");
    const double nan = std::numeric_limits<double>::quiet_NaN();
    Occupation out;
    out.f.assign(2 * nb, 0.0);
    out.levels = {nan, nan};
    out.lowest_empty = std::numeric_limits<double>::infinity();
    for (int s = 0; s < 2; ++s) {
        const double held = 0.5 * (s == 0 ? electrons + moment : electrons - moment);
        const int whole = static_cast<int>(std::lround(held));
        if (std::abs(held - whole) > 1e-9 || whole < 0)
            throw std::invalid_argument("an excited state fills whole bands of each spin");
        const std::size_t row = static_cast<std::size_t>(s) * nb;
        std::vector<char> taken(nb, 0);
        int rest = whole;  // the electrons of the bands that are no orbital
        for (const auto& o : orbitals) {
            if (o.spin != s) continue;
            if (o.name < 0 || o.band < 0 || o.band >= bands || taken[static_cast<std::size_t>(o.band)] != 0)
                throw std::invalid_argument("each orbital of an excited state is a band of its own");
            if (!(o.occupation >= 0.0 && o.occupation <= 1.0))
                throw std::invalid_argument("the occupation of an orbital is from 0 to 1");
            taken[static_cast<std::size_t>(o.band)] = 1;
            out.f[row + static_cast<std::size_t>(o.band)] = o.occupation;
            if (o.name < whole) --rest;
        }
        for (std::size_t b = 0; b < nb && rest > 0; ++b)
            if (taken[b] == 0) {
                out.f[row + b] = 1.0;
                --rest;
            }
        if (rest > 0) throw std::invalid_argument("the bands cannot hold the electrons");
        for (std::size_t b = 0; b < nb; ++b) {
            const double e = eigenvalues[row + b], f = out.f[row + b];
            if (f > 0.0 && !(e <= out.levels[static_cast<std::size_t>(s)])) out.levels[static_cast<std::size_t>(s)] = e;
            if (f < 1.0) out.lowest_empty = std::min(out.lowest_empty, e);
        }
    }
    out.fermi = std::isnan(out.levels[1]) || out.levels[0] > out.levels[1] ? out.levels[0] : out.levels[1];
    return out;
}

std::vector<int> assign_followed(const std::vector<FollowedOrbital>& orbitals, const std::vector<double>& weights,
                                 int bands, std::vector<double>& overlaps) {
    const std::size_t count = orbitals.size(), nb = static_cast<std::size_t>(std::max(bands, 0));
    if (weights.size() != count * nb) throw std::invalid_argument("the weights are (orbitals, bands)");
    // the orbitals of one spin and occupation, in the order of their names
    std::vector<std::vector<std::size_t>> spaces;
    for (std::size_t i = 0; i < count; ++i) {
        auto found = std::find_if(spaces.begin(), spaces.end(), [&](const std::vector<std::size_t>& space) {
            const auto& o = orbitals[space.front()];
            return o.spin == orbitals[i].spin && std::abs(o.occupation - orbitals[i].occupation) < 1e-12;
        });
        if (found == spaces.end())
            spaces.push_back({i});
        else
            found->push_back(i);
    }
    std::vector<std::vector<double>> weight(spaces.size(), std::vector<double>(nb, 0.0));
    std::vector<std::vector<int>> found(spaces.size());
    for (std::size_t c = 0; c < spaces.size(); ++c) {
        std::sort(spaces[c].begin(), spaces[c].end(),
                  [&](std::size_t a, std::size_t b) { return orbitals[a].name < orbitals[b].name; });
        for (const std::size_t i : spaces[c])
            for (std::size_t b = 0; b < nb; ++b) weight[c][b] += weights[i * nb + b];
    }
    std::vector<char> taken(2 * nb, 0);  // of each spin
    for (std::size_t left = count; left > 0; --left) {
        double best = -1.0;
        std::size_t space = 0, band = 0;
        for (std::size_t c = 0; c < spaces.size(); ++c) {
            if (found[c].size() == spaces[c].size()) continue;
            const std::size_t row = static_cast<std::size_t>(orbitals[spaces[c].front()].spin) * nb;
            for (std::size_t b = 0; b < nb; ++b)
                if (taken[row + b] == 0 && weight[c][b] > best) {
                    best = weight[c][b];
                    space = c;
                    band = b;
                }
        }
        if (best < 0.0) throw std::invalid_argument("fewer bands than orbitals followed");
        taken[static_cast<std::size_t>(orbitals[spaces[space].front()].spin) * nb + band] = 1;
        found[space].push_back(static_cast<int>(band));
    }
    std::vector<int> out(count, 0);
    overlaps.assign(count, 0.0);
    for (std::size_t c = 0; c < spaces.size(); ++c) {
        std::sort(found[c].begin(), found[c].end());
        for (std::size_t i = 0; i < spaces[c].size(); ++i) {
            out[spaces[c][i]] = found[c][i];
            overlaps[spaces[c][i]] = weight[c][static_cast<std::size_t>(found[c][i])];
        }
    }
    return out;
}

std::vector<TurnedBands> turn_partners(std::vector<double>& energies, std::vector<std::complex<double>>& products,
                                       const std::vector<FollowedOrbital>& orbitals, int electrons,
                                       std::vector<char>& in_level) {
    using C = std::complex<double>;
    const std::size_t nb = energies.size(), m = orbitals.size();
    if (products.size() != m * nb) throw std::invalid_argument("the products are (orbitals, bands)");
    in_level.assign(m, 0);
    // the bands [first, last) near each orbital, those that share bands one level
    struct Level {
        std::size_t first, last;
        std::vector<std::size_t> orbitals;
    };
    std::vector<Level> levels;
    for (std::size_t r = 0; r < m; ++r) {
        double weight = 0.0, center = 0.0;
        for (std::size_t b = 0; b < nb; ++b) {
            const double w = std::norm(products[b * m + r]);
            weight += w;
            center += w * energies[b];
        }
        if (!(weight > 0.1)) continue;  // an orbital the bands have lost
        center /= weight;
        Level level{nb, 0, {r}};
        for (std::size_t b = 0; b < nb; ++b)
            if (std::abs(energies[b] - center) < kPartners) {
                level.first = std::min(level.first, b);
                level.last = b + 1;
            }
        if (level.first >= level.last) continue;
        for (std::size_t l = levels.size(); l-- > 0;)
            if (levels[l].first < level.last && level.first < levels[l].last) {
                level.first = std::min(level.first, levels[l].first);
                level.last = std::max(level.last, levels[l].last);
                level.orbitals.insert(level.orbitals.end(), levels[l].orbitals.begin(), levels[l].orbitals.end());
                levels.erase(levels.begin() + static_cast<std::ptrdiff_t>(l));
            }
        levels.push_back(level);
    }
    std::vector<TurnedBands> out;
    for (auto& level : levels) {
        const std::size_t n = level.last - level.first, first = level.first;
        std::sort(level.orbitals.begin(), level.orbitals.end());
        // the occupations of the level, those of the orbitals filled in the
        // ground state and of the others
        std::array<std::vector<double>, 2> kinds;
        for (const std::size_t r : level.orbitals) {
            auto& of = kinds[orbitals[r].name < electrons ? 0 : 1];
            if (std::none_of(of.begin(), of.end(),
                             [&](double f) { return std::abs(f - orbitals[r].occupation) < 1e-12; }))
                of.push_back(orbitals[r].occupation);
        }
        if (kinds[0].size() + kinds[1].size() == 1 && level.orbitals.size() >= n) continue;
        const double step = energies[level.last - 1] - energies[first] + kApart;
        // the fuller the lower: +1, +2, ... steps of those left, -1, -2, ... of
        // those that got electrons
        std::vector<double> shift;
        for (const std::size_t r : level.orbitals) {
            const double f = orbitals[r].occupation;
            const bool left = orbitals[r].name < electrons;
            const auto& of = kinds[left ? 0 : 1];
            const auto beyond = std::count_if(of.begin(), of.end(),
                                              [&](double x) { return left ? x > f + 1e-12 : x < f - 1e-12; });
            shift.push_back((left ? step : -step) * static_cast<double>(beyond + 1));
        }
        std::vector<C> a(n * n, C(0.0));
        for (std::size_t j = 0; j < n; ++j) {
            for (std::size_t i = 0; i < n; ++i)
                for (std::size_t o = 0; o < shift.size(); ++o)
                    a[j * n + i] += shift[o] * std::conj(products[(first + i) * m + level.orbitals[o]]) *
                                    products[(first + j) * m + level.orbitals[o]];
            a[j * n + j] += energies[first + j];
        }
        std::vector<double> values(n), mean(n, 0.0);
        host::eigh(a.data(), static_cast<int>(n), values.data());
        for (std::size_t j = 0; j < n; ++j)
            for (std::size_t i = 0; i < n; ++i) mean[j] += std::norm(a[j * n + i]) * energies[first + i];
        std::vector<std::size_t> order(n);
        std::iota(order.begin(), order.end(), std::size_t{0});
        std::stable_sort(order.begin(), order.end(), [&](std::size_t x, std::size_t y) { return mean[x] < mean[y]; });
        TurnedBands turned{static_cast<int>(first), static_cast<int>(n), std::vector<C>(n * n)};
        std::vector<C> of_turned(n * m, C(0.0));
        for (std::size_t j = 0; j < n; ++j)
            for (std::size_t i = 0; i < n; ++i) {
                const C u = a[order[j] * n + i];
                turned.turn[j * n + i] = u;
                for (std::size_t r = 0; r < m; ++r) of_turned[j * m + r] += products[(first + i) * m + r] * u;
            }
        std::copy(of_turned.begin(), of_turned.end(), products.begin() + static_cast<std::ptrdiff_t>(first * m));
        for (std::size_t j = 0; j < n; ++j) energies[first + j] = mean[order[j]];
        for (const std::size_t r : level.orbitals) in_level[r] = 1;
        out.push_back(std::move(turned));
    }
    return out;
}

}  // namespace mdapy::dft
