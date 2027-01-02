// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Kinetic Monte Carlo of objects: vacancies, interstitials and their clusters with a
// place each in a periodic box or in a film. Sizes carry a sign, +n for n interstitials
// and -n for n vacancies, and radii, energies and rates are those of cluster dynamics
// (src/mdapy/simulation/_rate_theory.py).
//
// A mobile object diffuses by itself in a sphere that touches no other object and no
// other sphere. Its time of first passage through that surface and its place there are
// drawn from their exact laws (first_passage.h), however far that is: the algorithm of
// Oppelstrup, Bulatov, Gilmer, Kalos and Sadigh (2006), here with spheres of one object
// only. Where another object needs the space, the walk is interrupted: its place then is
// drawn given that it is still inside. Two objects react when the gap between them is
// below kClose of their distance of reaction.
//
// The larger of two objects takes the smaller, a sphere, in: as a sphere too, at the sum
// of the radii and the contact distance, or as a ring, at the radius of the small one and
// the contact distance from the line of the loop. Equal ones meet in the middle. An
// efficiency scales the whole shape, and so its capacity.
//
// A cluster emits the mobile size m with the rate of cluster dynamics, 4 pi C (D_m +
// D_rest) / volume exp(-E / kT), C the capacity of the rest. That rate counts those that
// escape. The emitted one is put anywhere on a sphere of radius r0 around the whole shape,
// from where it comes back with the chance C / r0, so that the rate here is larger by
// 1 / (1 - C / r0): capture and emission are then in balance.
//
// Every object has its own clock. Their events wait in a heap, ordered by time and, for
// equal times, by index. Times are sums of two doubles, as a step may be 1e-20 of the time
// that has passed. Each call of run begins with the objects in order, new cells and new
// draws, which changes no law as no process here has a memory. What follows depends on
// the objects, their order and the count of random numbers alone.

#pragma once

#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "core/parallel.h"
#include "monte_carlo/first_passage.h"

namespace mdapy::monte_carlo {

inline constexpr std::uint64_t kObjectStream = 16;  // of the random numbers
inline constexpr double kClose = 1e-3;  // of the distance of reaction, where two objects react
inline constexpr std::size_t kNodes = 3;  // temperatures over which the rates are averaged

// A time as a sum of two doubles, good to 1e-32 of itself.
struct Clock {
    double high = 0, low = 0;
    Clock plus(double step) const {
        const double sum = high + step, part = sum - high;
        const double rest = ((high - (sum - part)) + (step - part)) + low;
        const double top = sum + rest;
        return {top, rest - (top - sum)};
    }
    double since(const Clock& before) const { return (high - before.high) + (low - before.low); }
    auto operator<=>(const Clock&) const = default;
};

// Vacancies (0) or interstitials (1).
struct ObjectKind {
    std::vector<double> energies{};    // eV, of sizes 1, 2, ...; the last is the largest size
    std::vector<double> prefactors{};  // Å²/s, of the mobile sizes
    std::vector<double> barriers{};    // eV, of the same
    double burgers = 0;              // Å, 0 for spheres
    std::array<double, 2> efficiency{1, 1};  // for vacancies and for interstitials
    double lines = 0;                // 1/Å², density of dislocations times their efficiency
    std::vector<double> production{};  // clusters of each size that a displaced atom leaves
    std::vector<double> sphere{}, outer{};  // Å, radii by size: of its volume, of its shape
};

struct ObjectModel {
    std::array<double, 3> sides{};  // Å
    bool film = false;              // whether the two faces along z absorb
    double volume = 0, contact = 0, recombination = 0;
    std::array<ObjectKind, 2> kinds{};
    // events of damage, each from starts[i] to starts[i + 1]; without, `production` holds
    std::vector<std::int64_t> starts{};
    std::vector<Vector> places{};
    std::vector<std::int32_t> sizes{};
    double widest = 1;  // the largest efficiency, at least 1
    void prepare();     // computes the radii and widest from the rest
};

// A part of the history in which the rates do not change.
struct ObjectStage {
    double duration = 0;                 // s
    std::array<double, kNodes> beta{};   // 1/eV
    std::array<double, kNodes> weight{};
    double damage = 0;                   // events, or displaced atoms, per s
};

struct ObjectTally {
    std::int64_t steps = 0, hits = 0, recombined = 0;
    std::array<std::int64_t, 2> produced{};  // vacancies and interstitials
};

class ObjectBox {
public:
    // blocks and hits: of the tally of the run that this one goes on from.
    ObjectBox(std::shared_ptr<const ObjectModel> model, std::uint64_t seed, std::uint64_t run,
              std::uint64_t blocks = 0, std::int64_t hits = 0);

    // Puts an object there, with the normal of its plane if it is a loop that has one.
    void add(const Vector& place, std::int32_t size, const Vector& normal = {});
    // False when a cluster outgrew the largest size.
    bool run(const ObjectStage& stage, const std::function<bool()>& stopped);

    struct Object {
        Vector place{}, normal{};
        double radius = 0;  // of the sphere it walks in, 0 for none
        Clock begun;
        std::int64_t round = 0;  // the step at which that began
        std::int32_t size = 0;   // 0 where there is none
        std::uint32_t version = 0, seen = 0;
        enum Next : std::uint8_t { leave, emit, sink } next = leave;
    };
    // Those with size 0 are empty places.
    std::span<const Object> objects() const { return objects_; }
    const ObjectTally& tally() const { return tally_; }
    std::uint64_t blocks() const { return blocks_; }
    // Vacancies (0) or interstitials (1) and their clusters, by size, that sinks and faces took.
    std::span<const std::int64_t> absorbed(std::size_t which) const { return kinds_[which].absorbed; }
    const ObjectModel& model() const { return *model_; }

private:
    static std::size_t index(std::int64_t i) { return static_cast<std::size_t>(i); }
    static std::size_t at(std::int32_t size) { return index(size < 0 ? -size : size) - 1; }
    struct Kind {
        std::vector<double> diffusion, root;    // of the mobile sizes now, and the square root
        std::vector<std::array<double, kNodes>> at_nodes;  // the same at each temperature
        std::vector<double> emission;           // total rate by size, below 0 if not known yet
        std::vector<std::int64_t> absorbed;     // by size
    };
    struct Shape {
        double ring, reach, capacity;
    };
    struct Gap {
        double free, reach;
    };
    struct Event {
        Clock time;
        std::int32_t object;
        std::uint32_t version;
    };
    static bool later(const Event& a, const Event& b) {  // orders a heap with the first on top
        return a.time != b.time ? b.time < a.time : b.object < a.object;
    }
    struct Range {
        std::array<std::int64_t, 3> low, count;
    };

    const ObjectKind& given(std::int32_t size) const { return model_->kinds[size < 0 ? 0 : 1]; }
    const Kind& kind(std::int32_t size) const { return kinds_[size < 0 ? 0 : 1]; }
    Kind& kind(std::int32_t size) { return kinds_[size < 0 ? 0 : 1]; }
    bool mobile(std::int32_t size) const { return at(size) < given(size).barriers.size(); }
    double root(std::int32_t size) const { return mobile(size) ? kind(size).root[at(size)] : 0; }
    double extent(std::int32_t size) const;
    Shape shape(std::int32_t host, std::int32_t guest) const;
    bool meet(std::int32_t a, std::int32_t b) const;
    Vector apart(const Vector& from, const Vector& to) const;
    Gap gap(const Object& a, const Object& b) const;
    template <class Each>
    double emissions(std::int32_t size, Each&& each) const;

    void begin(const ObjectStage& stage);
    void make_cells();
    Range cells_near(const Object& object, double margin) const;
    template <class Each>
    void for_cells(const Range& range, Each&& each) const;
    void list(std::int32_t i);
    void unlist(std::int32_t i);
    std::int32_t put(Vector place, std::int32_t size, const Vector& normal);
    void drop(std::int32_t i);
    void absorb(std::int32_t size);
    void move(std::int32_t i, const Vector& place);
    void interrupt(std::int32_t i);
    void protect(std::int32_t i);
    void react(std::int32_t i, std::int32_t j);
    void release(std::int32_t i);
    void damage();

    std::shared_ptr<const ObjectModel> model_;
    std::array<double, 3> sides_;
    bool film_;
    std::array<Kind, 2> kinds_;

    std::array<double, kNodes> beta_{}, weight_{};
    Random random_;
    std::uint64_t blocks_;
    Clock now_;
    std::vector<Object> objects_;
    std::vector<std::int32_t> empty_, waiting_, near_;
    std::vector<Event> heap_;
    std::vector<std::vector<std::int32_t>> cells_;
    std::array<std::int64_t, 3> grid_{1, 1, 1};
    std::array<double, 3> width_{};
    double small_ = 0, most_ = 0;  // extent of a small object, largest sphere of a walk
    std::int64_t alive_ = 0, made_for_ = 0;
    std::uint32_t query_ = 0;
    bool outgrown_ = false;
    ObjectTally tally_;
};

// Runs each box through the stages at the same time. Gives false for one that outgrew.
std::vector<char> run_boxes(std::span<ObjectBox* const> boxes, std::span<const ObjectStage> stages,
                            const Control& control);

}  // namespace mdapy::monte_carlo
