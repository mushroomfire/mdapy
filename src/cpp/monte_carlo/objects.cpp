// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "monte_carlo/objects.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <numbers>
#include <ranges>
#include <thread>
#include <utility>

namespace mdapy::monte_carlo {

namespace {

constexpr double kInfinity = std::numeric_limits<double>::infinity();
constexpr double kSphere = 4 * std::numbers::pi;
constexpr double kSpacing = 0.5;     // width of a cell over the mean distance of the objects
constexpr double kLeastShare = 0.05;  // of the gap for the slower of two, not to drown in rounding

// As _torus_capacity of _rate_theory.py: a fit to boundary elements within 3e-4.
double torus_capacity(double ring, double tube) {
    constexpr double a = 0.59749671, b = 1.3804242, c = 0.2151563;
    const double x = ring / tube;
    const double top = std::numbers::pi * x * (1 + b * x + 8 * std::numbers::inv_pi * c * x * x);
    return std::numbers::pi * ring / std::log1p(top / (1 + a * x + c * x * x));
}

double dot(const Vector& a, const Vector& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

Vector moved(const Vector& from, const Vector& along, double distance) {
    return {from[0] + distance * along[0], from[1] + distance * along[1], from[2] + distance * along[2]};
}

}  // namespace

void ObjectModel::prepare() {
    for (ObjectKind& kind : kinds) {
        for (std::size_t n = 1; n <= kind.energies.size(); ++n) {
            const double content = static_cast<double>(n) * volume;
            kind.sphere.push_back(std::cbrt(3 * content / kSphere));
            const bool flat = kind.burgers > 0 && n > 1;
            kind.outer.push_back(flat ? std::sqrt(content * std::numbers::inv_pi / kind.burgers) : kind.sphere.back());
        }
        widest = std::max({widest, kind.efficiency[0], kind.efficiency[1]});
    }
}

ObjectBox::ObjectBox(std::shared_ptr<const ObjectModel> model, std::uint64_t seed, std::uint64_t run,
                     std::uint64_t blocks, std::int64_t hits)
    : model_(std::move(model)), sides_(model_->sides), film_(model_->film),
      random_(seed, kObjectStream, run, blocks), blocks_(blocks) {
    tally_.hits = hits;
    for (const std::int32_t sign : {-1, 1}) {
        const auto walkers = static_cast<std::int32_t>(given(sign).barriers.size());
        kind(sign).diffusion.resize(index(walkers));
        kind(sign).root.resize(index(walkers));
        kind(sign).at_nodes.resize(index(walkers));
        if (walkers > 0) small_ = std::max(small_, extent(sign * walkers));
    }
}

// The farthest that a shape and half of the distances beyond it reach.
double ObjectBox::extent(std::int32_t size) const {
    const ObjectKind& own = given(size);
    const double beyond = std::max(model_->contact, model_->recombination) / 2;
    return model_->widest * (std::max(own.sphere[at(size)], own.outer[at(size)]) + beyond);
}

ObjectBox::Shape ObjectBox::shape(std::int32_t host, std::int32_t guest) const {
    const ObjectKind& own = given(host);
    const std::size_t n = at(host);
    const double factor = n > 0 ? own.efficiency[guest < 0 ? 0 : 1] : 1;
    const double tube = given(guest).sphere[at(guest)] + model_->contact;
    const double least = (host < 0) != (guest < 0) ? model_->recombination : 0;
    const bool flat = own.burgers > 0 && n > 0;
    const double capacity = flat ? torus_capacity(own.outer[n], tube) : own.outer[n] + tube;
    if (flat && capacity >= least) return {own.outer[n] * factor, tube * factor, capacity * factor};
    const double reach = std::max(capacity, least) * factor;
    return {0, reach, reach};
}

bool ObjectBox::meet(std::int32_t a, std::int32_t b) const {
    if ((a < 0) != (b < 0)) return true;
    // two mobile ones whose sum is larger than any cluster do not react, nor two still ones
    return index(std::abs(a + b)) <= given(a).energies.size() || mobile(a) != mobile(b);
}

Vector ObjectBox::apart(const Vector& from, const Vector& to) const {
    Vector d;
    for (std::size_t k = 0; k < 3; ++k) {
        d[k] = to[k] - from[k];
        if (k < 2 || !film_) {
            if (d[k] > sides_[k] / 2) {
                d[k] -= sides_[k];
            } else if (d[k] < -sides_[k] / 2) {
                d[k] += sides_[k];
            }
        }
    }
    return d;
}

// The gap between two objects, and their distance of reaction. The gap changes by no more
// than either of them moves.
ObjectBox::Gap ObjectBox::gap(const Object& a, const Object& b) const {
    const std::int32_t n = std::abs(a.size), m = std::abs(b.size);
    const bool first = n > m || (n == m && &a < &b);
    const Object &host = first ? a : b, &guest = first ? b : a;
    const Shape form = shape(host.size, guest.size);
    if (form.reach <= 0) return {kInfinity, 0};
    const Vector d = apart(host.place, guest.place);
    const double square = dot(d, d);
    if (form.ring == 0) return {std::sqrt(square) - form.reach, form.reach};
    const double z = dot(d, host.normal), inside = std::sqrt(std::max(0.0, square - z * z)) - form.ring;
    return {std::sqrt(inside * inside + z * z) - form.reach, form.reach};
}

namespace {

// Where an emitted object is put: around the whole shape, and at twice its capacity.
double emission_radius(double ring, double reach, double capacity) {
    return std::max(2 * capacity, 1.25 * (ring + reach));
}

}  // namespace

// The rate at which a cluster emits each mobile size, each(size, rate); returns the sum.
template <class Each>
double ObjectBox::emissions(std::int32_t size, Each&& each) const {
    const Kind& own = kind(size);
    const auto& energies = given(size).energies;
    const std::int32_t n = std::abs(size), sign = size < 0 ? -1 : 1;
    const auto walkers = static_cast<std::int32_t>(own.at_nodes.size());
    double sum = 0;
    for (std::int32_t m = 1; m <= std::min(walkers, n - 1); ++m) {
        const std::int32_t rest = n - m;
        if (rest <= walkers && m > rest) break;  // the same two as before
        const Shape form = shape(sign * rest, sign * m);
        if (form.capacity <= 0) continue;
        const double energy = energies[at(m)] + energies[at(rest)] - energies[at(n)];
        double rate = 0;
        for (std::size_t k = 0; k < kNodes; ++k) {
            const double other = rest <= walkers ? own.at_nodes[at(rest)][k] : 0;
            rate += weight_[k] * (own.at_nodes[at(m)][k] + other) * std::exp(-energy * beta_[k]);
        }
        rate *= kSphere * form.capacity / model_->volume / (m == rest ? 2 : 1);
        rate /= 1 - form.capacity / emission_radius(form.ring, form.reach, form.capacity);
        sum += rate;
        each(m, rate);
    }
    return sum;
}

void ObjectBox::make_cells() {
    made_for_ = std::max<std::int64_t>(alive_, 4);
    const double space = sides_[0] * sides_[1] * sides_[2];
    const double width = kSpacing * std::cbrt(space / static_cast<double>(made_for_)) + 2 * small_;
    most_ = kInfinity;
    for (std::size_t k = 0; k < 3; ++k) {
        grid_[k] = std::max<std::int64_t>(1, static_cast<std::int64_t>(sides_[k] / width));
        width_[k] = sides_[k] / static_cast<double>(grid_[k]);
        // of up to three cells all are looked at; an image is never nearer than half a side
        if (grid_[k] > 3) most_ = std::min(most_, width_[k] / 2 - small_);
        if (k < 2 || !film_) most_ = std::min(most_, sides_[k] / 8);
    }
    cells_.assign(index(grid_[0] * grid_[1] * grid_[2]), {});
    for (std::size_t i = 0; i < objects_.size(); ++i) {
        if (objects_[i].size != 0) list(static_cast<std::int32_t>(i));
    }
}

// The cells that an object larger than the small ones touches, with so many around them.
ObjectBox::Range ObjectBox::cells_near(const Object& object, double margin) const {
    const double beyond = std::max(0.0, extent(object.size) - small_);
    Range range;
    for (std::size_t k = 0; k < 3; ++k) {
        auto low = static_cast<std::int64_t>(std::floor((object.place[k] - beyond) / width_[k]) - margin);
        auto high = static_cast<std::int64_t>(std::floor((object.place[k] + beyond) / width_[k]) + margin);
        if (k == 2 && film_) {
            low = std::clamp<std::int64_t>(low, 0, grid_[k] - 1);
            high = std::clamp<std::int64_t>(high, 0, grid_[k] - 1);
        } else if (high - low + 1 >= grid_[k]) {
            low = 0;
            high = grid_[k] - 1;
        }
        range.low[k] = low;
        range.count[k] = high - low + 1;
    }
    return range;
}

template <class Each>
void ObjectBox::for_cells(const Range& range, Each&& each) const {
    const auto wrapped = [](std::int64_t c, std::int64_t n) { return c < 0 ? c + n : c >= n ? c - n : c; };
    for (std::int64_t a = 0; a < range.count[0]; ++a) {
        const std::int64_t x = wrapped(range.low[0] + a, grid_[0]);
        for (std::int64_t b = 0; b < range.count[1]; ++b) {
            const std::int64_t y = wrapped(range.low[1] + b, grid_[1]);
            for (std::int64_t c = 0; c < range.count[2]; ++c) {
                const std::int64_t z = wrapped(range.low[2] + c, grid_[2]);
                each(index((x * grid_[1] + y) * grid_[2] + z));
            }
        }
    }
}

void ObjectBox::list(std::int32_t i) {
    for_cells(cells_near(objects_[index(i)], 0), [&](std::size_t c) { cells_[c].push_back(i); });
}

void ObjectBox::unlist(std::int32_t i) {
    for_cells(cells_near(objects_[index(i)], 0), [&](std::size_t c) {
        auto& cell = cells_[c];
        *std::ranges::find(cell, i) = cell.back();
        cell.pop_back();
    });
}

std::int32_t ObjectBox::put(Vector place, std::int32_t size, const Vector& normal) {
    if (empty_.empty()) {
        empty_.push_back(static_cast<std::int32_t>(objects_.size()));
        objects_.emplace_back();
    }
    const std::int32_t i = empty_.back();
    empty_.pop_back();
    Object& one = objects_[index(i)];
    one.size = size;
    one.radius = 0;
    one.normal = {};
    if (given(size).burgers > 0 && at(size) > 0) {
        one.normal = dot(normal, normal) > 0 ? normal : random_.direction();
    }
    for (std::size_t k = 0; k < 3; ++k) {
        if (k < 2 || !film_) place[k] -= sides_[k] * std::floor(place[k] / sides_[k]);
        one.place[k] = std::clamp(place[k], 0.0, sides_[k]);
    }
    list(i);
    ++alive_;
    waiting_.push_back(i);
    return i;
}

void ObjectBox::drop(std::int32_t i) {
    unlist(i);
    Object& one = objects_[index(i)];
    one.size = 0;
    one.radius = 0;
    ++one.version;
    empty_.push_back(i);
    --alive_;
}

void ObjectBox::absorb(std::int32_t size) {
    auto& taken = kind(size).absorbed;
    if (taken.size() <= at(size)) taken.resize(at(size) + 1);
    ++taken[at(size)];
}

void ObjectBox::move(std::int32_t i, const Vector& place) {
    Object& one = objects_[index(i)];
    unlist(i);
    for (std::size_t k = 0; k < 3; ++k) {
        double x = place[k];
        if (k < 2 || !film_) x -= sides_[k] * std::floor(x / sides_[k]);
        one.place[k] = std::clamp(x, 0.0, sides_[k]);
    }
    list(i);
}

// Ends the walk of an object where it is now.
void ObjectBox::interrupt(std::int32_t i) {
    Object& one = objects_[index(i)];
    if (one.radius <= 0) return;
    const double b = one.radius;
    const double tau = kind(one.size).diffusion[at(one.size)] * now_.since(one.begun) / (b * b);
    one.radius = 0;
    ++one.version;
    if (tau > 0) move(i, moved(one.place, random_.direction(), b * distance_inside(tau, random_)));
}

// Gives an object the sphere it walks in and its next event, or lets it react.
void ObjectBox::protect(std::int32_t i) {
    Object& one = objects_[index(i)];
    if (one.size == 0 || one.radius > 0) return;
    const double own = root(one.size);
    double room = own > 0 ? most_ : 0;
    if (own > 0 && film_) {
        const double face = std::min(one.place[2], sides_[2] - one.place[2]);
        if (face < kClose * given(one.size).sphere[0]) {
            absorb(one.size);
            drop(i);
            return;
        }
        room = std::min(room, face);
    }
    ++query_;
    one.seen = query_;
    near_.clear();
    for_cells(cells_near(one, 1), [&](std::size_t c) {
        for (const std::int32_t j : cells_[c]) {
            if (objects_[index(j)].seen != query_) {
                objects_[index(j)].seen = query_;
                near_.push_back(j);
            }
        }
    });
    std::int32_t hit = -1;
    double nearest = kInfinity;
    for (const std::int32_t j : near_) {
        Object& other = objects_[index(j)];
        if (!meet(one.size, other.size)) continue;
        auto [free, reach] = gap(one, other);
        const double close = kClose * reach;
        if (free > close && free - other.radius >= room) continue;
        const double theirs = root(other.size);
        const double share = own == 0 ? 0 : theirs == 0 ? 1 : std::clamp(own / (own + theirs), kLeastShare, 1 - kLeastShare);
        // a sphere that takes too much, unless it was made in this step and is not in the way
        const double left = free - other.radius;
        if (other.radius > 0 && left < share * free / 2 && (left <= 0 || other.round != tally_.steps)) {
            interrupt(j);
            waiting_.push_back(j);
            free = gap(one, other).free;
        }
        if (free <= close && other.radius <= 0) {
            if (free < nearest) {
                nearest = free;
                hit = j;
            }
            continue;
        }
        room = std::min(room, other.radius > 0 ? free - other.radius : share * free);
    }
    if (hit >= 0) {
        react(i, hit);
        return;
    }
    Kind& type = kind(one.size);
    double wait = kInfinity, lost = 0;
    one.next = Object::leave;
    if (own > 0) {
        const double d = type.diffusion[at(one.size)];
        one.radius = room;
        one.begun = now_;
        one.round = tally_.steps;
        wait = room * room / d * time_inside(random_.uniform());
        lost = d * given(one.size).lines;
    }
    if (type.emission.size() <= at(one.size)) type.emission.resize(2 * at(one.size) + 1, -1.0);
    double& emission = type.emission[at(one.size)];
    if (emission < 0) emission = emissions(one.size, [](std::int32_t, double) {});
    if (emission + lost > 0) {
        const double other = random_.exponential() / (emission + lost);
        if (other < wait) {
            wait = other;
            one.next = random_.uniform() * (emission + lost) < emission ? Object::emit : Object::sink;
        }
    }
    ++one.version;
    if (wait < kInfinity) {
        heap_.push_back({now_.plus(wait), i, one.version});
        std::ranges::push_heap(heap_, later);
    }
}

void ObjectBox::react(std::int32_t i, std::int32_t j) {
    const Object a = objects_[index(i)], b = objects_[index(j)];
    const std::int32_t n = std::abs(a.size), m = std::abs(b.size), sum = a.size + b.size;
    const bool same = (a.size < 0) == (b.size < 0);
    if (same && index(std::abs(sum)) > given(sum).energies.size()) {
        outgrown_ = true;
        return;
    }
    drop(i);
    drop(j);
    if (!same) tally_.recombined += std::min(n, m);
    if (sum == 0) return;
    const Object& host = n > m || (n == m && i < j) ? a : b;
    put(n == m ? moved(a.place, apart(a.place, b.place), 0.5) : host.place, sum, host.normal);
}

// Emission from a cluster that is not walking now.
void ObjectBox::release(std::int32_t i) {
    const Object one = objects_[index(i)];
    double left = random_.uniform() * kind(one.size).emission[at(one.size)];
    std::int32_t out = 0;
    emissions(one.size, [&](std::int32_t m, double rate) {
        if (out == 0 || left > 0) out = m;
        left -= rate;
    });
    if (one.size < 0) out = -out;
    const std::int32_t rest = one.size - out;
    const Shape form = shape(rest, out);
    const Vector place =
        moved(one.place, random_.direction(), emission_radius(form.ring, form.reach, form.capacity));
    drop(i);
    put(one.place, rest, one.normal);
    if (film_ && (place[2] <= 0 || place[2] >= sides_[2])) {
        absorb(out);
    } else {
        put(place, out, {});
    }
}

// One event of damage, or what one displaced atom leaves on average.
void ObjectBox::damage() {
    const auto anywhere = [&] {
        Vector x;
        for (std::size_t k = 0; k < 3; ++k) x[k] = random_.uniform() * sides_[k];
        return x;
    };
    const auto& starts = model_->starts;
    if (starts.empty()) {
        const auto before = static_cast<double>(tally_.hits);
        for (std::int32_t k = 0; k < 2; ++k) {
            const auto& production = model_->kinds[index(k)].production;
            for (std::size_t n = 0; n < production.size(); ++n) {
                const double least = std::floor(before * production[n] + 0.5);
                const auto count = static_cast<std::int64_t>(std::floor((before + 1) * production[n] + 0.5) - least);
                for (std::int64_t c = 0; c < count; ++c) {
                    put(anywhere(), (k == 0 ? -1 : 1) * static_cast<std::int32_t>(n + 1), {});
                }
                tally_.produced[index(k)] += count * static_cast<std::int64_t>(n + 1);
            }
        }
    } else {
        // turned by one of the 24 rotations of a cube
        constexpr std::array<std::array<std::size_t, 3>, 6> kOrders{
            {{0, 1, 2}, {1, 2, 0}, {2, 0, 1}, {0, 2, 1}, {2, 1, 0}, {1, 0, 2}}};
        const std::size_t event = random_.below(starts.size() - 1), order = random_.below(6);
        const std::uint64_t turn = random_.below(4);
        std::array<double, 3> sign{turn & 1 ? -1.0 : 1.0, turn & 2 ? -1.0 : 1.0, 1.0};
        sign[2] = sign[0] * sign[1] * (order < 3 ? 1 : -1);
        const Vector center = anywhere();
        for (std::size_t n = index(starts[event]); n < index(starts[event + 1]); ++n) {
            Vector x;
            for (std::size_t k = 0; k < 3; ++k) x[k] = center[k] + sign[k] * model_->places[n][kOrders[order][k]];
            const std::int32_t size = model_->sizes[n];
            tally_.produced[size < 0 ? 0 : 1] += std::abs(size);
            if (film_ && (x[2] <= 0 || x[2] >= sides_[2])) {
                absorb(size);
            } else {
                put(x, size, {});
            }
        }
    }
    ++tally_.hits;
}

void ObjectBox::add(const Vector& place, std::int32_t size, const Vector& normal) {
    // as run begins: without cells
    Object one;
    one.place = place;
    one.size = size;
    one.normal = normal;
    objects_.push_back(one);
}

void ObjectBox::begin(const ObjectStage& stage) {
    beta_ = stage.beta;
    weight_ = stage.weight;
    for (std::size_t which = 0; which < 2; ++which) {
        Kind& kind = kinds_[which];
        const ObjectKind& own = model_->kinds[which];
        for (std::size_t n = 0; n < kind.diffusion.size(); ++n) {
            double mean = 0;
            for (std::size_t k = 0; k < kNodes; ++k) {
                kind.at_nodes[n][k] = own.prefactors[n] * std::exp(-own.barriers[n] * beta_[k]);
                mean += weight_[k] * kind.at_nodes[n][k];
            }
            kind.diffusion[n] = mean;
            kind.root[n] = std::sqrt(mean);
        }
        kind.emission.clear();
    }
    now_ = {};
    heap_.clear();
    empty_.clear();
    waiting_.clear();
    std::erase_if(objects_, [](const Object& one) { return one.size == 0; });
    alive_ = static_cast<std::int64_t>(objects_.size());
    for (Object& one : objects_) {
        one.version = one.seen = 0;
        if (given(one.size).burgers > 0 && at(one.size) > 0 && dot(one.normal, one.normal) == 0) {
            one.normal = random_.direction();
        }
    }
    query_ = 0;
    make_cells();
    for (std::int64_t i = alive_; i > 0; --i) waiting_.push_back(static_cast<std::int32_t>(i - 1));
}

bool ObjectBox::run(const ObjectStage& stage, const std::function<bool()>& stopped) {
    begin(stage);
    const auto settle = [&] {
        while (!waiting_.empty() && !outgrown_) {
            const std::int32_t i = waiting_.back();
            waiting_.pop_back();
            protect(i);
        }
    };
    const Clock end = now_.plus(stage.duration);
    const auto next_damage = [&] {
        return now_.plus(stage.damage > 0 ? random_.exponential() / stage.damage : 2 * stage.duration);
    };
    Clock hit = next_damage();
    settle();
    while (!outgrown_) {
        while (!heap_.empty() && objects_[index(heap_.front().object)].version != heap_.front().version) {
            std::ranges::pop_heap(heap_, later);
            heap_.pop_back();
        }
        const Clock first = heap_.empty() ? end.plus(stage.duration) : heap_.front().time;
        if (std::min(first, hit) > end) break;
        ++tally_.steps;
        if (tally_.steps % 1024 == 0 && stopped()) throw Cancelled();
        if (hit < first) {
            now_ = hit;
            damage();
            hit = next_damage();
        } else {
            const std::int32_t i = heap_.front().object;
            std::ranges::pop_heap(heap_, later);
            heap_.pop_back();
            now_ = first;
            Object& one = objects_[index(i)];
            ++one.version;
            if (one.next == Object::leave) {
                const double b = std::exchange(one.radius, 0.0);
                move(i, moved(one.place, random_.direction(), b));
                waiting_.push_back(i);
            } else if (one.next == Object::emit) {
                interrupt(i);
                release(i);
            } else {
                absorb(one.size);
                drop(i);
            }
        }
        if (alive_ > 2 * made_for_ || 2 * alive_ < made_for_) {
            if (std::max<std::int64_t>(alive_, 4) != made_for_) {
                make_cells();
                for (std::size_t i = 0; i < objects_.size(); ++i) {
                    if (objects_[i].radius > most_) {
                        interrupt(static_cast<std::int32_t>(i));
                        waiting_.push_back(static_cast<std::int32_t>(i));
                    }
                }
            }
        }
        if (heap_.size() > 4 * objects_.size() + 1024) {
            std::erase_if(heap_, [&](const Event& e) { return objects_[index(e.object)].version != e.version; });
            std::ranges::make_heap(heap_, later);
        }
        settle();
    }
    now_ = end;
    for (std::size_t i = 0; i < objects_.size(); ++i) interrupt(static_cast<std::int32_t>(i));
    blocks_ = random_.blocks();
    return !outgrown_;
}

std::vector<char> run_boxes(std::span<ObjectBox* const> boxes, std::span<const ObjectStage> stages,
                            const Control& control) {
    std::vector<char> good(boxes.size(), 1);
    std::atomic<bool> stop{false};
    std::atomic<std::int64_t> done{0};
    const auto caller = std::this_thread::get_id();
    const auto total = static_cast<std::int64_t>(boxes.size());
    Control watched{.cancel = control.cancel, .monitor = {}};
    if (control.monitor) {
        watched.monitor = [&](std::int64_t finished, std::int64_t all) {
            if (!control.monitor(finished, all)) stop = true;
            return !stop;
        };
    }
    parallel_for(
        total, 1,
        [&](std::int64_t begin, std::int64_t) {
            const auto b = static_cast<std::size_t>(begin);
            auto shown = std::chrono::steady_clock::now();
            const auto stopped = [&] {
                // the thread that called also looks for signals while it works
                if (watched.monitor && std::this_thread::get_id() == caller) {
                    if (const auto now = std::chrono::steady_clock::now(); now - shown > std::chrono::milliseconds(50)) {
                        shown = now;
                        watched.monitor(done, total);
                    }
                }
                return stop || (control.cancel != nullptr && control.cancel->cancelled());
            };
            for (const ObjectStage& stage : stages) {
                if (!boxes[b]->run(stage, stopped)) {
                    good[b] = 0;
                    break;
                }
            }
            ++done;
        },
        watched);
    return good;
}

}  // namespace mdapy::monte_carlo
