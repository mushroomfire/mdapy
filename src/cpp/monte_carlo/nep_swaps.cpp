// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.


#include "monte_carlo/nep_swaps.h"

#include <algorithm>
#include <cmath>

#include "calculators/nep_terms.h"
#include "neighbor/frame.h"

namespace mdapy::monte_carlo {

using calculators::NepModel;

// The basis functions of a pair, kept while the cutoff stays the same: that of
// a pair of elements is the mean of theirs, mostly one for all.
struct Basis {
    std::vector<double> f, fp;
    double r = -1.0, rc = -1.0;

    // f_k(r) for a cutoff, or null beyond it.
    const double* at(double distance, double cutoff) {
        if (distance >= cutoff) {
            return nullptr;
        }
        if (distance != r || cutoff != rc) {
            r = distance;
            rc = cutoff;
            calculators::chebyshev_basis(r, rc, static_cast<int>(f.size()) - 1, f.data(),
                                         fp.data());
        }
        return f.data();
    }
};

struct NepSwaps::Work {
    Basis radial, angular;
    std::vector<double> g, y, q;
    // of the atoms around the two of a swap, by slot: the changes of their
    // radial descriptors and sums of harmonics, and whether of the sums too
    std::vector<std::int64_t> atoms;
    std::vector<double> added;
    std::vector<std::uint8_t> whole;

    void prepare(const NepModel& model) {
        const auto size = [](int count) { return static_cast<std::size_t>(count) + 1; };
        for (Basis* basis : {&radial, &angular}) {
            const std::size_t count = size(basis == &radial ? model.k_radial : model.k_angular);
            basis->f.resize(count);
            basis->fp.resize(count);
            basis->rc = -1.0;
        }
        g.resize(static_cast<std::size_t>(calculators::kMaxFunctions));
        y.resize(static_cast<std::size_t>(model.harmonic_count()));
        q.resize(static_cast<std::size_t>(model.dim));
    }
};

namespace {

// out_n += sign * sum over k of c[k][n] f_k for n < count; none for f null.
void add_functions(const double* c, int count, const std::vector<double>& basis, const double* f,
                   double sign, double* out) {
    if (f == nullptr) {
        return;
    }
    double sum[calculators::kMaxFunctions];
    calculators::contract(c, count, static_cast<int>(basis.size()), f, nullptr, sum, nullptr);
    for (int n = 0; n < count; ++n) {
        out[n] += sign * sum[n];
    }
}

}  // namespace

NepSwaps::NepSwaps(const NepModel& model, const Rows& rows, const double* positions,
                   const double* matrix, const std::int64_t* offsets, const index_t* neighbors,
                   const std::int8_t* shifts)
    : model_(model),
      rows_(rows),
      radial_(model.n_radial + 1),
      angular_(model.n_angular + 1),
      harmonics_(model.harmonic_count()),
      neurons_(model.neurons),
      sums_(static_cast<std::size_t>(radial_)),
      inputs_(sums_ + static_cast<std::size_t>(angular_) * static_cast<std::size_t>(harmonics_)),
      stride_(inputs_ + static_cast<std::size_t>(neurons_) + 1),
      near_(*std::max_element(model.rc_angular.begin(), model.rc_angular.end())),
      unit_offsets_(rows.offsets.size(), 0),
      kept_((rows.offsets.size() - 1) * stride_),
      slot_(rows.offsets.size() - 1, -1) {
    const auto n = static_cast<std::int64_t>(slot_.size());
    parallel_for(n, 0, [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t i = begin; i < end; ++i) {
            for (auto p = rows_.offsets[i]; p < rows_.offsets[i + 1]; ++p) {
                unit_offsets_[i + 1] += rows_.distances[p] < near_;
            }
        }
    });
    prefix_sum(unit_offsets_.data(), n + 1);
    units_.resize(3 * static_cast<std::size_t>(unit_offsets_[n]));
    parallel_for(n, 0, [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t i = begin; i < end; ++i) {
            double* unit = units_.data() + 3 * unit_offsets_[i];
            for (auto p = offsets[i]; p < offsets[i + 1]; ++p) {
                double v[3];
                const double r = std::sqrt(neighbor::pair_vector(
                    positions + 3 * i, positions + 3 * static_cast<std::int64_t>(neighbors[p]),
                    shifts + 3 * p, matrix, v));
                if (r < near_) {
                    for (int c = 0; c < 3; ++c) *unit++ = v[c] / r;
                }
            }
        }
    });
}

double NepSwaps::repulsion(int a, int b, double r) const {
    if (model_.zbl.empty() || r >= angular_cutoff(a, b)) {
        return 0.0;
    }
    double energy, slope;
    calculators::zbl_pair(&model_.zbl[static_cast<std::size_t>(a * model_.types + b) * 12], r,
                          energy, slope);
    return energy;
}

// The radial descriptors and sums of harmonics of atom i when a and b have
// traded places, or, for a = b = -1, as the species are, into own. For i = a or
// b, the atoms around it get a slot in work and the changes they see there.
// repulsion: of the pairs, half of each for a = -1, else the change of it.
void NepSwaps::add_row(const std::int32_t* species, std::int64_t i, std::int64_t a, std::int64_t b,
                       double* own, Work& work, double* repulsion_sum) {
    const bool swap = a >= 0;
    const auto types = static_cast<std::size_t>(model_.types);
    const auto after_of = [&](std::int64_t j) {
        return species[j == a ? b : j == b ? a : j];
    };
    const int from = species[i], to = after_of(i);
    const auto radial_of = [&](int one, int other) {
        return &model_.c_radial_swapped[(static_cast<std::size_t>(one) * types +
                                         static_cast<std::size_t>(other)) *
                                        static_cast<std::size_t>(radial_) * work.radial.f.size()];
    };
    const auto angular_of = [&](int one, int other) {
        return &model_.c_angular_swapped[(static_cast<std::size_t>(one) * types +
                                          static_cast<std::size_t>(other)) *
                                         static_cast<std::size_t>(angular_) *
                                         work.angular.f.size()];
    };
    const auto add_harmonics = [&](const double* g, bool reversed, double* sums) {
        // Y_l(-u) = (-1)^l Y_l(u)
        for (int k = 0; k < angular_; ++k) {
            double* row = sums + k * harmonics_;
            for (int l = 1; l <= model_.l_max; ++l) {
                const double gk = reversed && l % 2 == 1 ? -g[k] : g[k];
                for (int h = l * l - 1; h < (l + 1) * (l + 1) - 1; ++h) {
                    row[h] += gk * work.y[h];
                }
            }
        }
    };
    const double* unit = units_.data() + 3 * unit_offsets_[i];
    for (auto p = rows_.offsets[i]; p < rows_.offsets[i + 1]; ++p) {
        const auto j = static_cast<std::int64_t>(rows_.neighbors[p]);
        const double r = rows_.distances[p];
        const int before = species[j], after = after_of(j);
        const bool around = swap && j != a && j != b;
        const bool near = r < near_;
        double* added = nullptr;
        if (around) {
            if (slot_[j] < 0) {
                slot_[j] = static_cast<std::int32_t>(work.atoms.size());
                work.atoms.push_back(j);
                work.whole.push_back(0);
                work.added.resize(work.added.size() + inputs_, 0.0);
            }
            added = &work.added[static_cast<std::size_t>(slot_[j]) * inputs_];
        }
        add_functions(radial_of(to, after), radial_, work.radial.f,
                      work.radial.at(r, radial_cutoff(to, after)), 1.0, own);
        if (around) {
            add_functions(radial_of(before, to), radial_, work.radial.f,
                          work.radial.at(r, radial_cutoff(before, to)), 1.0, added);
            add_functions(radial_of(before, from), radial_, work.radial.f,
                          work.radial.at(r, radial_cutoff(before, from)), -1.0, added);
        }
        if (!near) {
            continue;
        }
        calculators::evaluate_harmonics(model_, unit, r, work.y.data(), nullptr);
        unit += 3;
        std::fill(work.g.begin(), work.g.end(), 0.0);
        add_functions(angular_of(to, after), angular_, work.angular.f,
                      work.angular.at(r, angular_cutoff(to, after)), 1.0, work.g.data());
        add_harmonics(work.g.data(), false, own + sums_);
        if (around) {
            work.whole[static_cast<std::size_t>(slot_[j])] = 1;
            std::fill(work.g.begin(), work.g.end(), 0.0);
            add_functions(angular_of(before, to), angular_, work.angular.f,
                          work.angular.at(r, angular_cutoff(before, to)), 1.0, work.g.data());
            add_functions(angular_of(before, from), angular_, work.angular.f,
                          work.angular.at(r, angular_cutoff(before, from)), -1.0, work.g.data());
            add_harmonics(work.g.data(), true, added + sums_);
        }
        // a pair of a with b, or of either with an image of itself, is in both
        // rows or twice in one: half of it each time
        *repulsion_sum += (around ? 1.0 : 0.5) *
                          (repulsion(to, after, r) - (swap ? repulsion(from, before, r) : 0.0));
    }
}

// The inputs of the neurons of an atom and the energy of its network, from its
// radial descriptors and sums of harmonics.
double NepSwaps::finish(int species, double* kept, Work& work) const {
    const auto layer = static_cast<std::size_t>(species) * static_cast<std::size_t>(neurons_);
    const auto dim = static_cast<std::size_t>(model_.dim);
    double* q = work.q.data();
    std::copy(kept, kept + radial_, q);
    calculators::nep_invariants(model_, kept + sums_, q + radial_);
    double* input = kept + inputs_;
    for (int k = 0; k < neurons_; ++k) {
        input[k] = -model_.b0[layer + static_cast<std::size_t>(k)];
    }
    for (std::size_t d = 0; d < dim; ++d) {
        const double* w = &model_.w0_swapped[layer * dim + d * static_cast<std::size_t>(neurons_)];
        const double scaled = q[d] * model_.q_scaler[d];
        for (int k = 0; k < neurons_; ++k) {
            input[k] += w[k] * scaled;
        }
    }
    return kept[stride_ - 1] = calculators::nep_energy(model_, species, input);
}

double NepSwaps::refresh(const std::int32_t* species, const Control& control) {
    const auto sum = [&](std::int64_t begin, std::int64_t end) {
        Work work;
        work.prepare(model_);
        double energy = 0.0, repulsion = 0.0;
        for (std::int64_t i = begin; i < end; ++i) {
            double* kept = &kept_[static_cast<std::size_t>(i) * stride_];
            std::fill(kept, kept + inputs_, 0.0);
            add_row(species, i, -1, -1, kept, work, &repulsion);
            energy += finish(species[i], kept, work);
        }
        return energy + repulsion;
    };
    return parallel_reduce(static_cast<std::int64_t>(slot_.size()), 0, 0.0, sum,
                           [](double a, double b) { return a + b; }, control);
}

double NepSwaps::change(const std::int32_t* species, std::int64_t a, std::int64_t b,
                        Trial& trial) {
    thread_local Work work;
    work.prepare(model_);
    work.atoms.clear();
    work.added.clear();
    work.whole.clear();
    trial.atoms.assign({a, b});
    trial.whole.assign(2, 1);
    trial.values.assign(2 * stride_, 0.0);
    double energy = 0.0;
    for (int side = 0; side < 2; ++side) {
        const std::int64_t i = side == 0 ? a : b;
        double* own = &trial.values[static_cast<std::size_t>(side) * stride_];
        add_row(species, i, a, b, own, work, &energy);
        energy += finish(species[side == 0 ? b : a], own, work) -
                  kept_[(static_cast<std::size_t>(i) + 1) * stride_ - 1];
    }
    const std::size_t around = work.atoms.size();
    trial.atoms.insert(trial.atoms.end(), work.atoms.begin(), work.atoms.end());
    trial.whole.insert(trial.whole.end(), work.whole.begin(), work.whole.end());
    trial.values.resize((around + 2) * stride_);
    for (std::size_t s = 0; s < around; ++s) {
        const std::int64_t j = work.atoms[s];
        slot_[j] = -1;
        const double* kept = &kept_[static_cast<std::size_t>(j) * stride_];
        const double* added = &work.added[s * inputs_];
        double* now = &trial.values[(s + 2) * stride_];
        if (work.whole[s] != 0) {
            for (std::size_t k = 0; k < inputs_; ++k) {
                now[k] = kept[k] + added[k];
            }
            energy += finish(species[j], now, work) - kept[stride_ - 1];
            continue;
        }
        // beyond the angular cutoff: only the radial descriptors change
        const auto neurons = static_cast<std::size_t>(neurons_);
        const std::size_t layer =
            static_cast<std::size_t>(species[j]) * neurons * static_cast<std::size_t>(model_.dim);
        double* input = now + inputs_;
        std::copy(kept + inputs_, kept + stride_ - 1, input);
        for (std::size_t d = 0; d < sums_; ++d) {
            now[d] = kept[d] + added[d];
            const double* w = &model_.w0_swapped[layer + d * neurons];
            const double scaled = added[d] * model_.q_scaler[d];
            for (std::size_t k = 0; k < neurons; ++k) {
                input[k] += w[k] * scaled;
            }
        }
        now[stride_ - 1] = calculators::nep_energy(model_, species[j], input);
        energy += now[stride_ - 1] - kept[stride_ - 1];
    }
    return energy;
}

void NepSwaps::accept(const Trial& trial) {
    for (std::size_t s = 0; s < trial.atoms.size(); ++s) {
        const double* now = &trial.values[s * stride_];
        double* kept = &kept_[static_cast<std::size_t>(trial.atoms[s]) * stride_];
        if (trial.whole[s] != 0) {
            std::copy(now, now + stride_, kept);
        } else {
            std::copy(now, now + sums_, kept);
            std::copy(now + inputs_, now + stride_, kept + inputs_);
        }
    }
}

}  // namespace mdapy::monte_carlo
