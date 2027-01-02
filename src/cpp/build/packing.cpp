// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "build/packing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <deque>
#include <functional>
#include <limits>
#include <numbers>
#include <numeric>
#include <optional>

#include "core/buffer.h"
#include "core/index.h"
#include "core/philox.h"
#include "neighbor/cell_list.h"

namespace mdapy::build {
namespace {

constexpr std::uint64_t kPackingStream = 15;  // of the random numbers
// the overlaps are minimized for distances this much above the tolerance, so
// that the last of them are gone after a finite number of steps
constexpr double kAim = 1.02;
constexpr double kSkin = 0.3;        // of the pair list, in tolerances
constexpr double kLongestStep = 0.4;  // of an atom in one step, in tolerances
constexpr std::size_t kMemory = 8;   // steps that L-BFGS remembers
constexpr int kSteps = 400;          // at most between two moves of stuck molecules
constexpr int kWindow = 40;          // steps in which the penalty must fall by kFall
constexpr double kFall = 0.9;
constexpr int kMoves = 12;     // times that stuck molecules are moved
constexpr int kRemovals = 80;  // times that stuck molecules are removed
constexpr std::int64_t kTrials = 16;  // random places tried for a stuck molecule

double dot(const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

Vec3 cross(const double* a, const double* b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

// r turned by the unit quaternion q.
Vec3 turned(const double* q, const double* r) {
    Vec3 t = cross(q + 1, r);
    for (double& x : t) x *= 2.0;
    const Vec3 u = cross(q + 1, t.data());
    return {r[0] + q[0] * t[0] + u[0], r[1] + q[0] * t[1] + u[1], r[2] + q[0] * t[2] + u[2]};
}

// q followed by the rotation by the vector w, made a unit quaternion again.
void turn(double* q, const Vec3& w) {
    const double angle = std::sqrt(dot(w.data(), w.data()));
    const double s = angle > 1e-8 ? std::sin(0.5 * angle) / angle : 0.5;
    const double c = std::cos(0.5 * angle);
    const double v[3] = {s * w[0], s * w[1], s * w[2]};
    const Vec3 x = cross(v, q + 1);
    const double next[4] = {c * q[0] - dot(v, q + 1), c * q[1] + q[0] * v[0] + x[0],
                            c * q[2] + q[0] * v[1] + x[1], c * q[3] + q[0] * v[2] + x[2]};
    const double norm = std::hypot(std::hypot(next[0], next[1]), std::hypot(next[2], next[3]));
    for (int k = 0; k < 4; ++k) q[k] = next[k] / norm;
}

// The molecules with their centers, rotations and atoms, and the penalty of
// their overlaps.
class Packing {
public:
    Packing(const Bodies& bodies, std::span<const double> centers, std::span<const double> turns,
            std::span<const double> fixed, const Space& space, double tolerance,
            const Control& control)
        : bodies_(bodies),
          space_(space),
          tolerance_(tolerance),
          aim_(kAim * tolerance),
          margin_((kAim - 1.0) * tolerance),
          count_(bodies.count()),
          atoms_(bodies.atoms()),
          centers_(centers.begin(), centers.end()),
          turns_(turns.begin(), turns.end()),
          length_(static_cast<std::size_t>(count_)),
          reach_(static_cast<std::size_t>(count_)),
          present_(static_cast<std::size_t>(count_), 1),
          penalty_(static_cast<std::size_t>(count_)),
          stuck_(static_cast<std::size_t>(count_)),
          owner_(static_cast<std::size_t>(atoms_)),
          positions_(static_cast<std::size_t>(3 * atoms_)) {
        control_.cancel = control.cancel;
        positions_.insert(positions_.end(), fixed.begin(), fixed.end());
        check_atom_count(static_cast<std::int64_t>(positions_.size() / 3));
        for (std::int64_t m = 0; m < count_; ++m) {
            double sum = 0.0, far = 0.0;
            for (std::int64_t a = bodies.offsets[m]; a < bodies.offsets[m + 1]; ++a) {
                owner_[a] = static_cast<std::int32_t>(m);
                const double r2 = dot(&bodies.local[3 * a], &bodies.local[3 * a]);
                sum += r2;
                far = std::max(far, r2);
            }
            const auto atoms = static_cast<double>(bodies.offsets[m + 1] - bodies.offsets[m]);
            // a rotation is measured by how far it moves the atoms
            length_[m] = far > 0.0 ? std::sqrt(sum / atoms) : 1.0;
            reach_[m] = std::sqrt(far) / length_[m];
        }
    }

    // The penalty of the molecules where they are. gradient: 6 per molecule,
    // the rotations in units of the length of the molecule. Notes the penalty of each
    // molecule and which ones still overlap.
    double evaluate(std::span<double> gradient) {
        place();
        follow();
        struct Sum {
            double penalty = 0.0;
            std::int64_t stuck = 0;
        };
        const Sum sum = parallel_reduce(
            count_, 0, Sum{},
            [&](std::int64_t begin, std::int64_t end) {
                Sum part;
                for (std::int64_t m = begin; m < end; ++m) {
                    of_molecule(m, &gradient[6 * m]);
                    part.penalty += penalty_[m];
                    part.stuck += stuck_[m];
                }
                return part;
            },
            [](const Sum& a, const Sum& b) { return Sum{a.penalty + b.penalty, a.stuck + b.stuck}; },
            control_);
        stuck_count_ = sum.stuck;
        return sum.penalty;
    }

    // Moves the molecules by step times direction, 6 per molecule.
    void move(std::span<const double> direction, double step) {
        parallel_for(
            count_, 0,
            [&](std::int64_t begin, std::int64_t end) {
                for (std::int64_t m = begin; m < end; ++m) {
                    const double* p = &direction[6 * m];
                    for (int e = 0; e < 3; ++e) centers_[3 * m + e] += step * p[e];
                    const double scale = step / length_[m];
                    turn(&turns_[4 * m], {scale * p[3], scale * p[4], scale * p[5]});
                }
            },
            control_);
    }

    // The farthest that an atom moves with direction.
    double farthest(std::span<const double> direction) const {
        return parallel_reduce(
            count_, 0, 0.0,
            [&](std::int64_t begin, std::int64_t end) {
                double most = 0.0;
                for (std::int64_t m = begin; m < end; ++m) {
                    const double* p = &direction[6 * m];
                    most = std::max(most, std::sqrt(dot(p, p)) +
                                              reach_[m] * std::sqrt(dot(p + 3, p + 3)));
                }
                return most;
            },
            [](double a, double b) { return std::max(a, b); }, control_);
    }

    // The molecules that overlap, the worst first, at most most of them.
    std::vector<std::int64_t> worst(std::int64_t most) const {
        std::vector<std::int64_t> found;
        for (std::int64_t m = 0; m < count_; ++m) {
            if (stuck_[m] != 0) found.push_back(m);
        }
        std::ranges::stable_sort(found, [&](std::int64_t a, std::int64_t b) {
            return penalty_[a] > penalty_[b];
        });
        found.resize(std::min(found.size(), static_cast<std::size_t>(most)));
        return found;
    }

    // Puts each of the molecules at the best of some random sites, in a
    // random orientation.
    void relocate(std::span<const std::int64_t> molecules, std::span<const double> sites,
                  std::uint64_t seed, std::uint64_t round) {
        // all trials in one grid behind the other atoms; those of one
        // molecule do not see each other, nor the molecules that are moved
        const auto moved = static_cast<std::int64_t>(molecules.size());
        const auto others = static_cast<std::int64_t>(positions_.size() / 3);
        std::vector<std::uint8_t> leaves(static_cast<std::size_t>(count_), 0);
        std::vector<double> all(positions_.begin(), positions_.end());
        std::vector<Vec3> trial_centers;
        std::vector<std::array<double, 4>> trial_turns;
        std::vector<std::int64_t> trial_of;
        const std::uint64_t places = sites.size() / 3;
        for (std::int64_t k = 0; k < moved; ++k) {
            const std::int64_t m = molecules[k];
            leaves[m] = 1;
            for (std::int64_t t = 0; t < kTrials; ++t) {
                const random::Block words = random::philox(
                    {{static_cast<std::uint64_t>(m), static_cast<std::uint64_t>(t), round, 0}},
                    seed, kPackingStream);
                std::uint64_t site, low;
                random::multiply(words.v[0], places, site, low);
                trial_centers.push_back({sites[3 * site], sites[3 * site + 1], sites[3 * site + 2]});
                const double u = random::open_uniform(words.v[1]);
                const double a = 2.0 * std::numbers::pi * random::open_uniform(words.v[2]);
                const double b = 2.0 * std::numbers::pi * random::open_uniform(words.v[3]);
                trial_turns.push_back({std::sqrt(u) * std::cos(b), std::sqrt(1.0 - u) * std::sin(a),
                                       std::sqrt(1.0 - u) * std::cos(a), std::sqrt(u) * std::sin(b)});
                for (std::int64_t i = bodies_.offsets[m]; i < bodies_.offsets[m + 1]; ++i) {
                    const Vec3 r = turned(trial_turns.back().data(), &bodies_.local[3 * i]);
                    for (int e = 0; e < 3; ++e) all.push_back(trial_centers.back()[e] + r[e]);
                    trial_of.push_back(k * kTrials + t);
                }
            }
        }
        const auto total = static_cast<std::int64_t>(all.size() / 3);
        check_atom_count(total);
        const neighbor::CellGrid grid(all.data(), total, space_.matrix(), space_.origin(),
                                      space_.pbc(), aim_);
        Buffer<double> cost(static_cast<std::size_t>(total - others));
        parallel_for(
            total, 0,
            [&](std::int64_t begin, std::int64_t end) {
                for (std::int64_t t = begin; t < end; ++t) {
                    const std::int64_t i = grid.atom(t);
                    if (i < others) continue;
                    double sum = 0.0;
                    grid.visit(t, [&](index_t j, const std::int32_t*, double r2) {
                        if (j >= others || (j < atoms_ && (leaves[owner_[j]] != 0 ||
                                                           present_[owner_[j]] == 0))) {
                            return;
                        }
                        const double overlap = aim_ - std::sqrt(r2);
                        sum += overlap * overlap;
                    });
                    Vec3 unused{};
                    cost[i - others] = 0.5 * sum + space_.penalty(&all[3 * i], margin_, unused.data());
                }
            },
            control_);
        std::vector<double> penalty(static_cast<std::size_t>(moved * kTrials), 0.0);
        for (std::size_t i = 0; i < trial_of.size(); ++i) penalty[trial_of[i]] += cost[i];
        for (std::int64_t k = 0; k < moved; ++k) {
            const auto first = penalty.begin() + k * kTrials;
            const std::int64_t best =
                k * kTrials + (std::min_element(first, first + kTrials) - first);
            std::ranges::copy(trial_centers[best], centers_.begin() + 3 * molecules[k]);
            std::ranges::copy(trial_turns[best], turns_.begin() + 4 * molecules[k]);
        }
        listed_.clear();
    }

    void remove(std::span<const std::int64_t> molecules) {
        for (const std::int64_t m : molecules) present_[m] = 0;
        listed_.clear();
    }

    // The gradient with respect to rotations in radians.
    void to_radians(std::span<double> gradient) const {
        for (std::int64_t m = 0; m < count_; ++m) {
            for (int e = 3; e < 6; ++e) gradient[6 * m + e] *= length_[m];
        }
    }

    std::int64_t molecules() const { return count_; }
    std::int64_t present() const { return std::accumulate(present_.begin(), present_.end(), std::int64_t{0}); }
    std::int64_t stuck() const { return stuck_count_; }
    const Control& control() const { return control_; }
    double tolerance() const { return tolerance_; }
    std::vector<double> positions() const {
        return {positions_.begin(), positions_.begin() + 3 * atoms_};
    }

private:
    void place() {
        parallel_for(
            count_, 0,
            [&](std::int64_t begin, std::int64_t end) {
                for (std::int64_t m = begin; m < end; ++m) {
                    for (std::int64_t a = bodies_.offsets[m]; a < bodies_.offsets[m + 1]; ++a) {
                        const Vec3 r = turned(&turns_[4 * m], &bodies_.local[3 * a]);
                        for (int e = 0; e < 3; ++e) positions_[3 * a + e] = centers_[3 * m + e] + r[e];
                    }
                }
            },
            control_);
    }

    // Makes the pair list again when an atom has moved half its skin.
    void follow() {
        const double skin = kSkin * tolerance_;
        if (!listed_.empty()) {
            const double most = parallel_reduce(
                atoms_, 0, 0.0,
                [&](std::int64_t begin, std::int64_t end) {
                    double part = 0.0;
                    for (std::int64_t a = begin; a < end; ++a) {
                        const double d[3] = {positions_[3 * a] - listed_[3 * a],
                                             positions_[3 * a + 1] - listed_[3 * a + 1],
                                             positions_[3 * a + 2] - listed_[3 * a + 2]};
                        part = std::max(part, dot(d, d));
                    }
                    return part;
                },
                [](double a, double b) { return std::max(a, b); }, control_);
            if (most < 0.25 * skin * skin) return;
        }
        listed_.assign(positions_.begin(), positions_.begin() + 3 * atoms_);
        const auto total = static_cast<std::int64_t>(positions_.size() / 3);
        const neighbor::CellGrid grid(positions_.data(), total, space_.matrix(), space_.origin(),
                                      space_.pbc(), aim_ + skin);
        // calls each(j, shift) for the atoms of other molecules near the
        // atom in slot t, if it is one that moves
        const auto near = [&](std::int64_t t, auto&& each) {
            const std::int64_t i = grid.atom(t);
            if (i >= atoms_ || present_[owner_[i]] == 0) return;
            const std::int32_t own = owner_[i];
            grid.visit(t, [&](index_t j, const std::int32_t* shift, double) {
                if (j < atoms_) {
                    if (present_[owner_[j]] == 0) return;
                    if (owner_[j] == own && (shift[0] | shift[1] | shift[2]) == 0) return;
                }
                each(j, shift);
            });
        };
        starts_.assign(static_cast<std::size_t>(atoms_ + 1), 0);
        parallel_for(
            total, 0,
            [&](std::int64_t begin, std::int64_t end) {
                for (std::int64_t t = begin; t < end; ++t) {
                    near(t, [&](index_t, const std::int32_t*) { ++starts_[grid.atom(t) + 1]; });
                }
            },
            control_);
        prefix_sum(starts_.data(), atoms_ + 1);
        pairs_.resize(static_cast<std::size_t>(starts_.back()));
        parallel_for(
            total, 0,
            [&](std::int64_t begin, std::int64_t end) {
                for (std::int64_t t = begin; t < end; ++t) {
                    const std::int64_t i = grid.atom(t);
                    std::int64_t p = i < atoms_ ? starts_[i] : 0;
                    near(t, [&](index_t j, const std::int32_t* shift) {
                        pairs_[p++] = {.atom = j, .shift = {shift[0], shift[1], shift[2]}};
                    });
                }
            },
            control_);
    }

    void of_molecule(std::int64_t m, double* gradient) {
        std::fill_n(gradient, 6, 0.0);
        penalty_[m] = 0.0;
        stuck_[m] = 0;
        if (present_[m] == 0) return;
        const double close = tolerance_ * tolerance_;
        for (std::int64_t a = bodies_.offsets[m]; a < bodies_.offsets[m + 1]; ++a) {
            const double* x = &positions_[3 * a];
            Vec3 pull{};
            for (std::int64_t p = starts_[a]; p < starts_[a + 1]; ++p) {
                const Pair& pair = pairs_[p];
                double r[3];
                const double r2 = neighbor::pair_vector(x, &positions_[3 * static_cast<std::int64_t>(pair.atom)],
                                                        pair.shift.data(), space_.matrix(), r);
                if (r2 >= aim_ * aim_) continue;
                if (r2 < close) stuck_[m] = 1;
                const double distance = std::sqrt(r2);
                const double overlap = aim_ - distance;
                // a pair of two molecules is met from both sides
                penalty_[m] += (pair.atom < atoms_ ? 0.25 : 0.5) * overlap * overlap;
                if (distance > 0.0) {
                    for (int e = 0; e < 3; ++e) pull[e] += overlap / distance * r[e];
                }
            }
            penalty_[m] += space_.penalty(x, margin_, pull.data());
            if (!space_.holds(x)) stuck_[m] = 1;
            const double arm[3] = {x[0] - centers_[3 * m], x[1] - centers_[3 * m + 1],
                                   x[2] - centers_[3 * m + 2]};
            const Vec3 torque = cross(arm, pull.data());
            for (int e = 0; e < 3; ++e) {
                gradient[e] += pull[e];
                gradient[3 + e] += torque[e] / length_[m];
            }
        }
    }

    struct Pair {
        index_t atom;
        std::array<std::int32_t, 3> shift;
    };

    const Bodies& bodies_;
    const Space& space_;
    Control control_;  // without the monitor, which watches the whole run
    double tolerance_;
    double aim_;
    double margin_;
    std::int64_t count_;
    std::int64_t atoms_;
    std::vector<double> centers_;
    std::vector<double> turns_;
    std::vector<double> length_;  // root mean square distance of the atoms from the center
    std::vector<double> reach_;   // the largest distance, in lengths
    std::vector<std::uint8_t> present_;
    std::vector<double> penalty_;
    std::vector<std::uint8_t> stuck_;
    std::vector<std::int32_t> owner_;
    std::vector<double> positions_;  // of the molecules, then of the fixed atoms
    std::vector<double> listed_;     // where the pair list was made
    std::vector<std::int64_t> starts_;
    Buffer<Pair> pairs_;
    std::int64_t stuck_count_ = 0;
};

double product(std::span<const double> a, std::span<const double> b, const Control& control) {
    return parallel_reduce(
        static_cast<std::int64_t>(a.size()), 0, 0.0,
        [&](std::int64_t begin, std::int64_t end) {
            return std::transform_reduce(a.begin() + begin, a.begin() + end, b.begin() + begin, 0.0);
        },
        [](double x, double y) { return x + y; }, control);
}

// a += scale * b
void add(std::span<double> a, double scale, std::span<const double> b, const Control& control) {
    parallel_for(
        static_cast<std::int64_t>(a.size()), 0,
        [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t i = begin; i < end; ++i) a[i] += scale * b[i];
        },
        control);
}

// Minimizes the penalty with L-BFGS until no molecule overlaps, which returns
// true, or the penalty no longer falls.
bool minimize(Packing& packing, const Control& control) {
    struct Step {
        std::vector<double> moved, change;
        double scale;
    };
    const Control& quiet = packing.control();
    const auto size = static_cast<std::size_t>(6 * packing.molecules());
    std::vector<double> gradient(size), next(size), direction(size);
    std::deque<Step> memory;
    const auto report = [&] {
        if (control.monitor &&
            !control.monitor(packing.present() - packing.stuck(), packing.molecules())) {
            throw Cancelled();
        }
    };
    double penalty = packing.evaluate(gradient);
    double before = penalty;
    for (int step = 1; step <= kSteps; ++step) {
        report();
        if (packing.stuck() == 0) return true;
        // the two loops of L-BFGS
        std::ranges::transform(gradient, direction.begin(), std::negate{});
        std::vector<double> weights(memory.size());
        for (std::size_t k = memory.size(); k-- > 0;) {
            weights[k] = memory[k].scale * product(memory[k].moved, direction, quiet);
            add(direction, -weights[k], memory[k].change, quiet);
        }
        // one contact has a stiffness of one, and an atom has some
        const double first =
            memory.empty() ? 0.5
                           : 1.0 / (memory.back().scale *
                                    product(memory.back().change, memory.back().change, quiet));
        std::ranges::for_each(direction, [&](double& x) { x *= first; });
        for (std::size_t k = 0; k < memory.size(); ++k) {
            const double b = memory[k].scale * product(memory[k].change, direction, quiet);
            add(direction, weights[k] - b, memory[k].moved, quiet);
        }
        double slope = product(gradient, direction, quiet);
        if (!(slope < 0.0)) {  // not downhill: start again from the gradient
            memory.clear();
            std::ranges::transform(gradient, direction.begin(), [](double g) { return -0.5 * g; });
            slope = -0.5 * product(gradient, gradient, quiet);
            if (!(slope < 0.0)) return false;
        }
        const double far = packing.farthest(direction);
        double length = std::min(1.0, kLongestStep * packing.tolerance() / far);
        double placed = 0.0, reached = 0.0;
        bool lower = false;
        for (int cut = 0; cut < 12 && !lower; ++cut) {
            packing.move(direction, length - placed);
            placed = length;
            reached = packing.evaluate(next);
            lower = reached <= penalty + 1e-4 * length * slope;
            length *= 0.5;
        }
        if (!lower) return packing.stuck() == 0;
        Step taken{.moved = direction, .change = next, .scale = 0.0};
        std::ranges::for_each(taken.moved, [&](double& x) { x *= placed; });
        add(taken.change, -1.0, gradient, quiet);
        const double curvature = product(taken.moved, taken.change, quiet);
        if (curvature > 1e-10 * product(taken.change, taken.change, quiet)) {
            taken.scale = 1.0 / curvature;
            memory.push_back(std::move(taken));
            if (memory.size() > kMemory) memory.pop_front();
        }
        gradient.swap(next);
        penalty = reached;
        if (step % kWindow == 0) {
            if (penalty > kFall * before) break;
            before = penalty;
        }
    }
    return packing.stuck() == 0;
}

}  // namespace

Space::Space(std::span<const double, 9> matrix, std::span<const double, 3> origin,
             std::span<const bool, 3> pbc, const Region& region)
    : region_(region) {
    std::ranges::copy(matrix, matrix_.begin());
    std::ranges::copy(origin, origin_.begin());
    std::ranges::copy(pbc, pbc_.begin());
    const double* h = matrix_.data();
    for (int k = 0; k < 3; ++k) {
        const Vec3 n = cross(h + 3 * ((k + 1) % 3), h + 3 * ((k + 2) % 3));
        const double volume = dot(n.data(), h + 3 * k);  // negative for a left-handed box
        const double area = std::sqrt(dot(n.data(), n.data()));
        thickness_[k] = std::fabs(volume) / area;
        for (int e = 0; e < 3; ++e) {
            inverse_[3 * k + e] = n[e] / volume;
            normals_[3 * k + e] = inverse_[3 * k + e] * thickness_[k];
        }
        wall_[k] = dot(&normals_[3 * k], origin_.data());
    }
    const double* along = h + 3 * region_.axis;
    const double length = std::sqrt(dot(along, along));
    for (int e = 0; e < 3; ++e) direction_[e] = along[e] / length;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            for (int k = -1; k <= 1; ++k) {
                if ((i != 0 && !pbc_[0]) || (j != 0 && !pbc_[1]) || (k != 0 && !pbc_[2])) continue;
                steps_.push_back({i * h[0] + j * h[3] + k * h[6], i * h[1] + j * h[4] + k * h[7],
                                  i * h[2] + j * h[5] + k * h[8]});
            }
        }
    }
}

// From the center of a sphere or the axis of a cylinder to r; outside them, from
// their nearest image.
Vec3 Space::from_center(const double* r) const {
    const auto across = [&](Vec3 d) {
        if (region_.shape == Region::Shape::cylinder) {
            const double along = dot(d.data(), direction_.data());
            for (int e = 0; e < 3; ++e) d[e] -= along * direction_[e];
        }
        return d;
    };
    Vec3 d{r[0] - region_.center[0], r[1] - region_.center[1], r[2] - region_.center[2]};
    if (!region_.outside) return across(d);
    for (int k = 0; k < 3; ++k) {
        if (!pbc_[k]) continue;
        const double n = std::round(dot(d.data(), &inverse_[3 * k]));
        for (int e = 0; e < 3; ++e) d[e] -= n * matrix_[3 * k + e];
    }
    Vec3 nearest{};
    double least = std::numeric_limits<double>::infinity();
    for (const Vec3& step : steps_) {
        const Vec3 image = across({d[0] + step[0], d[1] + step[1], d[2] + step[2]});
        const double r2 = dot(image.data(), image.data());
        if (r2 < least) {
            least = r2;
            nearest = image;
        }
    }
    return nearest;
}

double Space::penalty(const double* r, double margin, double* gradient) const {
    double sum = 0.0;
    // beyond is how far r is outside along the unit vector sign * n
    const auto push = [&](double beyond, const double* n, double sign) {
        if (!(beyond > 0.0)) return;
        sum += 0.5 * beyond * beyond;
        for (int e = 0; e < 3; ++e) gradient[e] += sign * beyond * n[e];
    };
    for (int k = 0; k < 3; ++k) {
        if (pbc_[k]) continue;
        const double* n = &normals_[3 * k];
        const double s = dot(n, r) - wall_[k];
        push(margin - s, n, -1.0);
        push(s - thickness_[k] + margin, n, 1.0);
    }
    if (region_.shape == Region::Shape::whole) return sum;
    if (region_.shape == Region::Shape::block) {
        double least = std::numeric_limits<double>::infinity();
        int face = -1;
        double side = 1.0;
        for (int k = 0; k < 3; ++k) {
            const double* n = &normals_[3 * k];
            double s = dot(n, r);
            if (!region_.outside) {
                push(region_.low[k] - s + margin, n, -1.0);
                push(s - region_.high[k] + margin, n, 1.0);
                continue;
            }
            // a block from face to face does not end there
            const double half = 0.5 * (region_.high[k] - region_.low[k]);
            if (2.0 * half >= thickness_[k] * (1.0 - 1e-12)) continue;
            s -= region_.low[k] + half;
            if (pbc_[k]) s -= thickness_[k] * std::round(s / thickness_[k]);
            const double depth = half - std::fabs(s);
            if (depth < least) {
                least = depth;
                face = k;
                side = s < 0.0 ? 1.0 : -1.0;
            }
        }
        if (face >= 0) push(least + margin, &normals_[3 * face], side);
        return sum;
    }
    Vec3 d = from_center(r);
    const double distance = std::sqrt(dot(d.data(), d.data()));
    if (distance > 0.0) {
        for (double& x : d) x /= distance;
    } else {
        // at the center any direction across the axis will do
        const int k = (region_.axis + 1) % 3;
        std::copy_n(&normals_[3 * k], 3, d.begin());
    }
    if (region_.outside) {
        push(region_.radius - distance + margin, d.data(), -1.0);
    } else {
        push(distance - region_.radius + margin, d.data(), 1.0);
    }
    return sum;
}

double packing_penalty(const Bodies& bodies, std::span<const double> centers,
                       std::span<const double> turns, std::span<const double> fixed,
                       const Space& space, double tolerance, std::span<double> gradient) {
    Packing packing(bodies, centers, turns, fixed, space, tolerance, {});
    const double penalty = packing.evaluate(gradient);
    packing.to_radians(gradient);
    return penalty;
}

Packed pack(const Bodies& bodies, std::span<const double> centers, std::span<const double> turns,
            std::span<const double> fixed, std::span<const double> sites, const Space& space,
            double tolerance, std::uint64_t seed, const Control& control) {
    Packing packing(bodies, centers, turns, fixed, space, tolerance, control);
    const std::int64_t count = packing.molecules();
    bool solved = minimize(packing, control);
    for (int round = 0; round < kMoves && !solved; ++round) {
        // a few of many: room for all would have been found already
        packing.relocate(packing.worst(std::max<std::int64_t>(1, count / 20)), sites, seed,
                         static_cast<std::uint64_t>(round));
        solved = minimize(packing, control);
    }
    for (int round = 0; round < kRemovals && !solved && packing.present() > 0; ++round) {
        // few at first, when a little less fits, and up to one in 25
        const std::int64_t part = std::max(25, 200 / (round + 1));
        packing.remove(packing.worst(std::max<std::int64_t>(1, packing.present() / part)));
        solved = minimize(packing, control);
    }
    return {.positions = packing.positions(), .fitted = packing.present() - packing.stuck()};
}

}  // namespace mdapy::build
