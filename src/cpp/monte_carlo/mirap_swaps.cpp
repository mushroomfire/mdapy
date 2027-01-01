// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "monte_carlo/mirap_swaps.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace mdapy::monte_carlo {

using calculators::Columns;
using calculators::lanes;
using calculators::MirapGroup;
using calculators::MirapModel;
using calculators::MirapRadial;

namespace {

constexpr int V = calculators::kMirapLanes;

double normalizer(double sum) { return std::sqrt(sum + 0.25); }

}  // namespace

// The radial functions of the pairs of a row and their amplitudes: of all the
// pairs at the radial cutoffs, of the near ones at the angular cutoffs.
struct MirapSwaps::Terms {
    MirapRadial radial, near;
    Columns scalar, angular;
    Columns slopes;  // the kernels' derivatives, not used
};

struct MirapSwaps::Work {
    // the pairs of the row at hand, those closer than the largest angular cutoff
    // first, each part by the element of the neighbor after the swap
    int count = 0, near = 0, stride = 0;
    std::vector<std::int64_t> atom;  // the neighbor
    std::vector<MirapGroup> groups, near_groups;
    Columns r, unit, cutoff, seen;
    Columns y, dy, space;  // harmonics
    std::vector<int> starts;
    // with the elements after the swap, from the atom of the row; and from its
    // neighbors, with its element after the swap and before
    Terms own, gained, lost;
    // the moments and norms of a and b after the swap; and of the atoms around
    // them, by slot, their changes, and whether those of the angular ones too
    std::vector<double> two;
    std::vector<std::int64_t> atoms;
    std::vector<double> added;
    std::vector<std::uint8_t> whole;
    // of a block of atoms, in lanes
    std::vector<double> a0, x, z, inter, out, input, net, next, slope;

    void prepare(const MirapModel& m) {
        starts.resize(2 * static_cast<std::size_t>(m.types) + 1);
        a0.resize(lanes(m.widths[0]));
        x.resize(lanes(m.angular_size));
        z.resize(lanes(m.z_size));
        inter.resize(lanes(m.inter_size));
        out.resize(lanes(m.dim));
        input.resize(lanes(m.dim));
        const int widest = *std::max_element(m.neurons, m.neurons + m.layers);
        for (std::vector<double>* v : {&net, &next, &slope}) v->resize(lanes(widest));
    }
};

MirapSwaps::MirapSwaps(const MirapModel& model, const Rows& rows, const double* positions,
                       const double* matrix, const std::int64_t* offsets,
                       const index_t* neighbors, const std::int8_t* shifts)
    : model_(model),
      rows_(rows),
      alike_(!model.per_type_cutoff && model.takeover.empty()),
      angular_(static_cast<std::size_t>(model.widths[0])),
      norms_(angular_ + static_cast<std::size_t>(model.angular_size)),
      inputs_(norms_ + 2),
      stride_(inputs_ + static_cast<std::size_t>(model.neurons[0]) + 2),
      directions_(directions_within(model.rc_angular, rows, positions, matrix, offsets, neighbors,
                                    shifts)),
      kept_((rows.offsets.size() - 1) * stride_),
      slot_(rows.offsets.size() - 1, -1) {
    if (!model.messages.empty() || model.equivariant.channels > 0 || model.spin.features > 0) {
        throw std::invalid_argument(
            "swaps need a MIRAP model without message layers and magnetic moments");
    }
    for (int f = 0; f < model.scalars; ++f) few_.push_back(f);
    if (model.f_s0 >= 0) few_.push_back(model.f_s0);
    std::vector<double> weights;
    for (int f : few_) {
        const std::ptrdiff_t width = model.neurons[0];
        const auto row = model.weights[0].begin() + f * width;
        weights.insert(weights.end(), row, row + width);
    }
    few_weights_ = calculators::mirap_panels(weights, static_cast<int>(few_.size()),
                                             model.neurons[0]);
}

// Half of the repulsion of a pair, by the table of the atom center.
double MirapSwaps::repulsion(int center, int neighbor, double r) const {
    const std::size_t pair = pair_of(center, neighbor);
    if (model_.zbl.empty() || r >= model_.rc_angular_pair[pair] ||
        r >= model_.zbl[12 * pair + 3]) {
        return 0.0;
    }
    double slope;
    return calculators::mirap_zbl(&model_.zbl[12 * pair], r, slope);
}

// The pairs of the row of atom i, the neighbors with their elements after the
// move.
void MirapSwaps::load(const std::int32_t* species, std::int64_t i, const Move& move,
                      Work& work) const {
    const std::int64_t begin = rows_.offsets[i], end = rows_.offsets[i + 1];
    const int types = model_.types;
    const auto place_of = [&](std::int64_t p) {
        const auto j = static_cast<std::int64_t>(rows_.neighbors[p]);
        const int element = move.after(species, j);
        return static_cast<std::size_t>(
            rows_.distances[p] < model_.rc_angular ? element : types + element);
    };
    std::vector<int>& starts = work.starts;
    std::fill(starts.begin(), starts.end(), 0);
    // what is no atom (nothing.h) has no pairs, but with the atom of the move
    const bool none = move.a < 0 && species[i] == nothing_;
    const auto passed = [&](std::int64_t p) {
        const auto j = static_cast<std::int64_t>(rows_.neighbors[p]);
        return none || (species[j] == nothing_ && !move.holds(j));
    };
    int count = 0;
    for (auto p = begin; p < end; ++p) {
        if (passed(p)) continue;
        ++starts[place_of(p) + 1];
        ++count;
    }
    work.groups.clear();
    work.near_groups.clear();
    for (int k = 0; k < 2 * types; ++k) {
        const int first = starts[static_cast<std::size_t>(k)];
        int& last = starts[static_cast<std::size_t>(k) + 1];
        last += first;
        if (last > first) {
            work.groups.push_back({k % types, first, last});
            if (k < types) work.near_groups.push_back(work.groups.back());
        }
    }
    work.count = count;
    work.near = starts[static_cast<std::size_t>(types)];
    work.stride = (work.count + V - 1) / V * V;
    work.atom.resize(static_cast<std::size_t>(work.count));
    work.r.resize(1, work.stride);
    work.unit.resize(3, work.stride);
    work.cutoff.resize(1, work.stride);
    work.seen.resize(1, work.stride);
    const double* unit = directions_.units.data() + 3 * directions_.offsets[i];
    for (auto p = begin; p < end; ++p) {
        if (passed(p)) {
            if (rows_.distances[p] < model_.rc_angular) unit += 3;
            continue;
        }
        const int q = starts[place_of(p)]++;
        work.atom[static_cast<std::size_t>(q)] = static_cast<std::int64_t>(rows_.neighbors[p]);
        work.r[0][q] = rows_.distances[p];
        if (rows_.distances[p] < model_.rc_angular) {
            for (int c = 0; c < 3; ++c) work.unit[c][q] = *unit++;
        }
    }
}

// The radial functions of the first count pairs at the cutoffs of a table
// [center][neighbor]. The envelope is zero beyond the cutoff of a pair.
void MirapSwaps::functions(const std::vector<double>& cutoffs, int element, Center center,
                           const std::vector<MirapGroup>& groups, int count, Work& work,
                           MirapRadial& out) const {
    const double* r = work.r[0];
    double *cutoff = work.cutoff[0], *seen = work.seen[0];
    for (const MirapGroup& group : groups) {
        const std::size_t pair = center == Center::row ? pair_of(element, group.element)
                                                       : pair_of(group.element, element);
        std::fill(cutoff + group.begin, cutoff + group.end, cutoffs[pair]);
        if (!model_.takeover.empty()) {
            double slope;
            for (int p = group.begin; p < group.end; ++p) {
                seen[p] = calculators::mirap_effective(&model_.takeover[2 * pair], r[p], slope);
            }
        }
    }
    out.compute(model_.takeover.empty() ? r : seen, cutoff, count, work.stride, model_.basis);
}

// The terms of the pairs of the row, whose atom is of the element given; with
// the radial functions of alike, or their own for null.
void MirapSwaps::terms(int element, Center center, const Terms* alike, Work& work,
                       Terms& out) const {
    const Terms& from = alike == nullptr ? out : *alike;
    if (alike == nullptr) {
        functions(model_.rc_radial_pair, element, center, work.groups, work.count, work,
                  out.radial);
        functions(model_.rc_angular_pair, element, center, work.near_groups, work.near, work,
                  out.near);
    }
    const auto amplitudes = [&](const std::vector<double>& table, int channels,
                                const MirapRadial& radial, const std::vector<MirapGroup>& groups,
                                int count, Columns& amp) {
        const std::ptrdiff_t block = static_cast<std::ptrdiff_t>(model_.basis) * channels;
        const std::ptrdiff_t first = center == Center::row ? block * model_.types : block;
        const std::ptrdiff_t step = center == Center::row ? block : block * model_.types;
        calculators::mirap_amplitudes(radial, table.data() + first * element, step, model_.basis,
                                      channels, groups, count, work.stride, amp, out.slopes);
    };
    amplitudes(model_.coef_radial, model_.widths[0], from.radial, work.groups, work.count,
               out.scalar);
    amplitudes(model_.coef_angular, model_.widths[1], from.near, work.near_groups, work.near,
               out.angular);
}

// The moments and norms of atom i after the move, or, for that of no atom, as
// the species are, into own. For an atom of the move, the changes that the atoms
// around it see are added to work. repulsion: of the pairs, the half of atom i
// without a move, else the change of it, with both halves of the pairs with the
// atoms around.
void MirapSwaps::add_row(const std::int32_t* species, std::int64_t i, const Move& move,
                         double* own, Work& work, double* repulsion_sum, std::int32_t* slot) {
    const bool moves = move.a >= 0;
    const int from = species[i], to = move.after(species, i);
    load(species, i, move, work);
    terms(to, Center::row, nullptr, work, work.own);
    calculators::mirap_harmonics(model_.l_max, work.unit, work.near, work.stride, work.y, work.dy,
                                 work.space);
    for (int c = 0; c < model_.widths[0]; ++c) {
        own[c] = calculators::sum_of(work.own.scalar[c], work.count);
    }
    for (int l = 1; l <= model_.l_max; ++l) {
        const int width = model_.widths[l];
        for (int m = 0; m < 2 * l + 1; ++m) {
            double* row = own + angular_ + model_.angular_offset[l] + m * width;
            for (int c = 0; c < width; ++c) {
                row[c] = calculators::sum_of(work.y[l * l + m], work.own.angular[c], work.near);
            }
        }
    }
    const double *chi = work.own.radial.chi[0], *near = work.own.near.chi[0];
    own[norms_] = calculators::sum_of(chi, chi, work.count);
    own[norms_ + 1] = calculators::sum_of(near, near, work.near);
    if (!model_.zbl.empty()) {
        for (const MirapGroup& group : work.near_groups) {
            for (int p = group.begin; p < group.end; ++p) {
                const std::int64_t j = work.atom[static_cast<std::size_t>(p)];
                const double r = work.r[0][p];
                const int before = species[j], after = group.element;
                double energy = repulsion(to, after, r);
                if (moves) energy -= repulsion(from, before, r);
                // a pair of a with b, or of either with an image of itself, is
                // in both rows or twice in one: half of it each time
                if (moves && !move.holds(j)) {
                    energy += repulsion(after, to, r) - repulsion(before, from, r);
                }
                *repulsion_sum += energy;
            }
        }
    }
    if (moves) {
        add_around(species, from, to, move, work, slot);
    }
}

// Adds the changes that the neighbors in the row at hand, but the atoms of the
// move, see when its atom goes from one element to another.
void MirapSwaps::add_around(const std::int32_t* species, int from, int to, const Move& move,
                            Work& work, std::int32_t* slots) {
    const Terms* alike = alike_ ? &work.own : nullptr;
    terms(to, Center::neighbor, alike, work, work.gained);
    terms(from, Center::neighbor, alike, work, work.lost);
    for (int p = 0; p < work.count; ++p) {
        const std::int64_t j = work.atom[static_cast<std::size_t>(p)];
        if (move.holds(j)) {
            continue;
        }
        if (slots[j] < 0) {
            slots[j] = static_cast<std::int32_t>(work.atoms.size());
            work.atoms.push_back(j);
            work.whole.push_back(0);
            work.added.resize(work.added.size() + inputs_, 0.0);
        }
        const auto slot = static_cast<std::size_t>(slots[j]);
        double* added = &work.added[slot * inputs_];
        for (int c = 0; c < model_.widths[0]; ++c) {
            added[c] += work.gained.scalar[c][p] - work.lost.scalar[c][p];
        }
        const auto add_norm = [&](std::size_t k, const MirapRadial& gained,
                                  const MirapRadial& lost) {
            const double now = gained.chi[0][p], then = lost.chi[0][p];
            added[norms_ + k] += now * now - then * then;
        };
        if (!alike_) add_norm(0, work.gained.radial, work.lost.radial);
        const double r = work.r[0][p];
        if (r >= model_.rc_angular_pair[pair_of(species[j], to)] &&
            r >= model_.rc_angular_pair[pair_of(species[j], from)]) {
            continue;
        }
        work.whole[slot] = 1;
        if (!alike_) add_norm(1, work.gained.near, work.lost.near);
        for (int l = 1; l <= model_.l_max; ++l) {
            const int width = model_.widths[l];
            // from the neighbor the pair points the other way: Y(-u) = (-1)^l Y(u)
            const double sign = l % 2 == 0 ? 1.0 : -1.0;
            for (int m = 0; m < 2 * l + 1; ++m) {
                const double y = sign * work.y[l * l + m][p];
                double* row = added + angular_ + model_.angular_offset[l] + m * width;
                for (int c = 0; c < width; ++c) {
                    row[c] += y * (work.gained.angular[c][p] - work.lost.angular[c][p]);
                }
            }
        }
    }
}

// The inputs of the first layer and the energies of up to V atoms, from their
// moments and norms in kept. before: null, or what was kept of them before
// changes of the radial moments and their norm alone.
void MirapSwaps::evaluate(int count, const int* elements, double* const* kept,
                          const double* const* before, Work& work) const {
    const MirapModel& m = model_;
    const int first = m.neurons[0];
    std::vector<double>&input = work.input, &net = work.net;
    if (before == nullptr) {
        // the lanes without an atom hold zeros, and any normalizer
        std::fill(work.a0.begin(), work.a0.end(), 0.0);
        std::fill(work.x.begin(), work.x.end(), 0.0);
        double s0[V], sa[V];
        std::fill(s0, s0 + V, 0.5);
        std::fill(sa, sa + V, 0.5);
        for (int b = 0; b < count; ++b) {
            const auto lane = static_cast<std::size_t>(b);
            s0[b] = normalizer(kept[b][norms_]);
            sa[b] = normalizer(kept[b][norms_ + 1]);
            for (int c = 0; c < m.widths[0]; ++c) work.a0[lanes(c) + lane] = kept[b][c] / s0[b];
            const double* x = kept[b] + angular_;
            for (int q = 0; q < m.angular_size; ++q) work.x[lanes(q) + lane] = x[q] / sa[b];
        }
        calculators::mirap_mix(m, work.x.data(), work.z.data(), work.inter.data());
        calculators::mirap_features(m, work.a0.data(), work.z.data(), work.inter.data(),
                                    work.out.data());
        if (m.f_s0 >= 0) {
            std::copy(s0, s0 + V, work.out.data() + lanes(m.f_s0));
            std::copy(sa, sa + V, work.out.data() + lanes(m.f_sa));
        }
        for (int f = 0; f < m.dim; ++f) {
            const double mean = m.q_mean[static_cast<std::size_t>(f)];
            const double scale = m.q_inv_std[static_cast<std::size_t>(f)];
            for (std::size_t k = lanes(f); k < lanes(f + 1); ++k) {
                input[k] = (work.out[k] - mean) * scale;
            }
        }
        for (int o = 0; o < first; ++o) {
            for (int b = 0; b < V; ++b) {
                const int element = b < count ? elements[b] : 0;
                net[lanes(o) + static_cast<std::size_t>(b)] =
                    m.biases[0][static_cast<std::size_t>(element * first + o)];
            }
        }
        calculators::mirap_forward(m.panels[0], input.data(), net.data());
    } else {
        // the changes of the few features, for the change of the inputs
        const int columns = static_cast<int>(few_.size());
        std::fill_n(input.begin(), lanes(columns), 0.0);
        std::fill_n(net.begin(), lanes(first), 0.0);
        for (int b = 0; b < count; ++b) {
            const auto lane = static_cast<std::size_t>(b);
            const double now = normalizer(kept[b][norms_]), then = normalizer(before[b][norms_]);
            for (int q = 0; q < columns; ++q) {
                const auto f = static_cast<std::size_t>(few_[static_cast<std::size_t>(q)]);
                const double change =
                    q < m.scalars ? kept[b][q] / now - before[b][q] / then : now - then;
                input[lanes(q) + lane] = change * m.q_inv_std[f];
            }
            for (int o = 0; o < first; ++o) {
                net[lanes(o) + lane] = before[b][inputs_ + static_cast<std::size_t>(o)];
            }
        }
        calculators::mirap_forward(few_weights_, input.data(), net.data());
    }
    for (int b = 0; b < count; ++b) {
        const auto lane = static_cast<std::size_t>(b);
        for (int o = 0; o < first; ++o) {
            kept[b][inputs_ + static_cast<std::size_t>(o)] = net[lanes(o) + lane];
        }
        double linear = before == nullptr ? 0.0 : before[b][stride_ - 1];
        if (!m.linear.empty()) {
            const double* v = &m.linear[static_cast<std::size_t>(elements[b]) *
                                        static_cast<std::size_t>(m.net_inputs)];
            const int columns = before == nullptr ? m.dim : static_cast<int>(few_.size());
            for (int q = 0; q < columns; ++q) {
                const int f = before == nullptr ? q : few_[static_cast<std::size_t>(q)];
                linear += v[f] * input[lanes(q) + lane];
            }
        }
        kept[b][stride_ - 1] = linear;
    }
    calculators::mirap_silu(net.data(), work.slope.data(), lanes(first));
    for (int n = 1; n < m.layers; ++n) {
        const int width = m.neurons[n];
        for (int o = 0; o < width; ++o) {
            std::fill_n(work.next.begin() + static_cast<std::ptrdiff_t>(lanes(o)), V,
                        m.biases[n][static_cast<std::size_t>(o)]);
        }
        calculators::mirap_forward(m.panels[n], net.data(), work.next.data());
        calculators::mirap_silu(work.next.data(), work.slope.data(), lanes(width));
        net.swap(work.next);
    }
    const int last = m.neurons[m.layers - 1];
    for (int b = 0; b < count; ++b) {
        double energy = 0.0;
        for (int o = 0; o < last; ++o) {
            energy += m.w_out[static_cast<std::size_t>(elements[b] * last + o)] *
                      net[lanes(o) + static_cast<std::size_t>(b)];
        }
        kept[b][stride_ - 2] = energy;
    }
}

double MirapSwaps::refresh(const std::int32_t* species, const Control& control) {
    const auto sum = [&](std::int64_t begin, std::int64_t end) {
        Work work;
        work.prepare(model_);
        double energy = 0.0, repulsion = 0.0;
        for (std::int64_t first = begin; first < end; first += V) {
            const int count = static_cast<int>(std::min<std::int64_t>(V, end - first));
            double* kept[V];
            int elements[V];
            for (int b = 0; b < count; ++b) {
                kept[b] = &kept_[static_cast<std::size_t>(first + b) * stride_];
                elements[b] = species[first + b];
                add_row(species, first + b, Move{-1, -1, 0, 0}, kept[b], work, &repulsion,
                        nullptr);
            }
            evaluate(count, elements, kept, nullptr, work);
            for (int b = 0; b < count; ++b) {
                energy += model_.e_ref[static_cast<std::size_t>(elements[b])] +
                          (kept[b][stride_ - 2] + kept[b][stride_ - 1]);
            }
        }
        return energy + repulsion;
    };
    return parallel_reduce(static_cast<std::int64_t>(slot_.size()), 0, 0.0, sum,
                           [](double a, double b) { return a + b; }, control);
}

// What a move changes, but for the nets: into the trial the atoms, those of the
// move first and those that change as a whole before the others, with their
// moments and norms after it; and the change of the repulsion.
void MirapSwaps::gather(const std::int32_t* species, const Move& move, Trial& trial,
                        std::int32_t* slots) {
    thread_local Work work;
    work.prepare(model_);
    work.atoms.clear();
    work.whole.clear();
    work.added.clear();
    const auto sides = static_cast<std::size_t>(move.sides());
    work.two.resize(sides * inputs_);
    trial.energy = 0.0;
    trial.atoms.clear();
    for (std::size_t side = 0; side < sides; ++side) {
        trial.atoms.push_back(move.atom(static_cast<int>(side)));
        add_row(species, trial.atoms.back(), move, &work.two[side * inputs_], work, &trial.energy,
                slots);
    }
    const std::size_t around = work.atoms.size();
    trial.whole.assign(sides, 1);
    trial.values.resize((around + sides) * stride_);
    for (std::size_t side = 0; side < sides; ++side) {
        std::copy_n(&work.two[side * inputs_], inputs_, &trial.values[side * stride_]);
    }
    for (const int whole : {1, 0}) {
        for (std::size_t slot = 0; slot < around; ++slot) {
            if (work.whole[slot] != whole) {
                continue;
            }
            const std::int64_t i = work.atoms[slot];
            const double* before = &kept_[static_cast<std::size_t>(i) * stride_];
            const double* added = &work.added[slot * inputs_];
            double* after = &trial.values[trial.atoms.size() * stride_];
            for (std::size_t k = 0; k < inputs_; ++k) after[k] = before[k] + added[k];
            trial.atoms.push_back(i);
            trial.whole.push_back(static_cast<std::uint8_t>(whole));
            slots[i] = -1;
        }
    }
}

namespace {

// The atoms of a trial that change as a whole, its first ones; and the blocks
// of these and of the others.
struct Blocks {
    std::int64_t whole, whole_blocks, blocks;
    explicit Blocks(const Trial& trial) {
        const auto atoms = static_cast<std::int64_t>(trial.atoms.size());
        whole = std::count(trial.whole.begin(), trial.whole.end(), 1);
        whole_blocks = (whole + V - 1) / V;
        blocks = whole_blocks + (atoms - whole + V - 1) / V;
    }
};

}  // namespace

void MirapSwaps::evaluate_block(const std::int32_t* species, const Move& move, Trial& trial,
                                std::int64_t block) const {
    thread_local Work work;
    work.prepare(model_);
    const Blocks blocks(trial);
    const bool whole = block < blocks.whole_blocks;
    const std::int64_t first =
        whole ? V * block : blocks.whole + V * (block - blocks.whole_blocks);
    const auto end = whole ? blocks.whole : static_cast<std::int64_t>(trial.atoms.size());
    const int count = static_cast<int>(std::min<std::int64_t>(V, end - first));
    double* after[V];
    const double* before[V];
    int elements[V];
    for (int k = 0; k < count; ++k) {
        const auto slot = static_cast<std::size_t>(first + k);
        after[k] = &trial.values[slot * stride_];
        before[k] = &kept_[static_cast<std::size_t>(trial.atoms[slot]) * stride_];
        elements[k] = move.after(species, trial.atoms[slot]);
    }
    evaluate(count, elements, after, whole ? nullptr : before, work);
}

void MirapSwaps::changes(const std::int32_t* species, const Move* moves, std::int64_t count,
                         Trial* trials, bool apart) {
    parallel_for(count, 1, [&](std::int64_t begin, std::int64_t end) {
        std::int32_t* slots = own_or(slot_, apart, std::int32_t{-1});
        for (std::int64_t k = begin; k < end; ++k) {
            gather(species, moves[k], trials[k], slots);
        }
    });
    std::vector<std::int64_t> starts(static_cast<std::size_t>(count) + 1, 0);
    for (std::int64_t k = 0; k < count; ++k) {
        starts[k + 1] = starts[k] + Blocks(trials[k]).blocks;
    }
    parallel_for(starts.back(), 1, [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t block = begin; block < end; ++block) {
            const auto k = std::upper_bound(starts.begin(), starts.end(), block) -
                           starts.begin() - 1;
            evaluate_block(species, moves[k], trials[k], block - starts[k]);
        }
    });
    for (std::int64_t k = 0; k < count; ++k) {
        Trial& trial = trials[k];
        if (moves[k].b < 0) {  // the reference energies of two that swap add up to the same
            trial.energy += model_.e_ref[static_cast<std::size_t>(moves[k].to_a)] -
                            model_.e_ref[static_cast<std::size_t>(species[moves[k].a])];
        }
        for (std::size_t slot = 0; slot < trial.atoms.size(); ++slot) {
            const double* before = &kept_[static_cast<std::size_t>(trial.atoms[slot]) * stride_];
            const double* after = &trial.values[slot * stride_];
            trial.energy += (after[stride_ - 2] - before[stride_ - 2]) +
                            (after[stride_ - 1] - before[stride_ - 1]);
        }
    }
}

void MirapSwaps::accept(const Trial& trial) {
    for (std::size_t slot = 0; slot < trial.atoms.size(); ++slot) {
        std::copy_n(trial.values.begin() + static_cast<std::ptrdiff_t>(slot * stride_), stride_,
                    kept_.begin() + static_cast<std::ptrdiff_t>(
                                        static_cast<std::size_t>(trial.atoms[slot]) * stride_));
    }
}

}  // namespace mdapy::monte_carlo
