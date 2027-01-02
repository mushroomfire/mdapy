// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The flight of an ion that slows down among atoms: the forces act between the
// ion and each atom near it, never between two atoms (the recoil interaction
// approximation). All of it, from the search of the atoms to the end, is here for
// the processor (ranges.cpp) and the GPU (cuda/ion_ranges.cu), which hold the
// arrays and keep what the ion gives away in a Book. A Team shares the loops over
// the atoms near the ion: one thread of the processor, or the lanes of a warp of
// the GPU. Each of them holds the Flight, which is small for that reason, and the
// first alone writes the Account. Nothing here allocates.
//
// The step is velocity Verlet. Its length is a part of the distance of the atom
// that the ion approaches fastest, for the distance in the middle of the step,
// so that the steps into a collision mirror those out of it and the energy
// comes back. Units: Angstrom, eV, ps; a mass is in eV ps^2 / A^2.
//
// Each image of an atom has a thermal displacement of its own, computed from the
// seed, the ion, the image and the atom when the ion comes near, so that no
// crystal is stored and no thread matters.

#pragma once

#include <cmath>
#include <cstdint>
#include <limits>

#include "core/philox.h"

#if defined(__CUDACC__) || defined(__HIP__) || defined(__HIPCC__)
#define MDAPY_IONS __host__ __device__ inline
#else
#define MDAPY_IONS inline
#endif

namespace mdapy::ions {

inline constexpr double kStepPart = 0.1;     // of the distance of an atom
inline constexpr double kLongestStep = 0.2;  // Angstrom
inline constexpr double kDensityReach = 4.0;
// An ion with no atom this near loses nothing to electrons.
inline constexpr double kMatterReach = 4.0;
// An ion below this energy over this path has stopped.
inline constexpr double kStopEnergy = 5.0;
inline constexpr double kStopPath = 0.5;
inline constexpr double kAtRest = 1e-3;  // eV
inline constexpr double kSkin = 1.0;     // Angstrom, of the list of the atoms near an ion
inline constexpr std::int64_t kMostSteps = 20'000'000;
inline constexpr int kMostLayers = 16;
inline constexpr double kEndless = std::numeric_limits<double>::infinity();

// The repulsion of a pair, charge s(r) / r + shift + slope r, zero with its
// force at the cutoff: a cubic polynomial of s in each of `count` even intervals.
struct Repulsion {
    const double* coefficients;  // (count, 4)
    int count;
    double inverse_step;
    double charge, shift, slope;
    double cutoff;
};

// Stopping powers in eV/A at rising energies, linear in between and
// proportional to the velocity below the first.
struct Stopping {
    const double* energies;
    const double* values;
    int count;
};

// The stopping relative to its mean, by the density of the electrons at the
// ion: a power of it, or a table if count is not 0.
struct Local {
    const double* densities;
    const double* factors;
    int count;
    double power;
};

// The atoms of a structure at fractional places from 0 to 1, in the order of bins.
struct FrameView {
    const double* places;  // (N, 3)
    const std::int32_t* kinds;
    const std::int32_t* first;  // of the atoms of each bin
    const std::int32_t* atoms;  // their numbers in the structure
};

struct LayerView {
    double cell[9], inverse[9];
    double slopes[3];  // the lengths of the columns of the inverse
    int shape[3];      // of the bins
    int frame_count;   // an ion meets one of them
    const FrameView* frames;
    const double* roots;  // (kinds, 3, 3) R of the mean products R R^T of the displacements
    double top, bottom;
    bool repeated;  // along the third vector
    bool shifted;   // each image along it moved sideways at random
    Stopping stopping;
    double norm;  // the mean of the local factor, which divides it
};

struct TargetView {
    const LayerView* layers;
    int layer_count;
    const Repulsion* pairs;  // of the ion and each kind
    const double* inverse_masses;
    double ion_mass, inverse_ion_mass;
    double radius;  // of the list
    double kept;    // within which an atom that was hit stays in the list
    double margin;  // of the displacements
    double end;     // the depth behind the target where an ion has left it
    bool local_on;
    Local local;
    const double* electrons;  // (kinds, points + 1) up to kDensityReach
    int points;
};

// The numbers that the displacements of an ion are drawn from.
struct Draw {
    std::uint64_t seed, ion;
};

struct Site {
    double position[3];
    std::uint64_t image;  // the key of its image and its layer
    std::int32_t atom;
    std::int32_t kind;
};

// The atoms near an ion, up to `capacity`.
struct Near {
    static constexpr int kNumbers = 12;  // of an atom
    static constexpr int kNames = 3;
    double* numbers;
    std::uint64_t* images;
    std::int32_t* names;
    int capacity;

    MDAPY_IONS double* position(int i) const { return numbers + 3 * i; }
    MDAPY_IONS double* velocity(int i) const { return numbers + 3 * (capacity + i); }
    // the push from the n-th of those in reach of the repulsion
    MDAPY_IONS double* push(int n) const { return numbers + 3 * (2 * capacity + n); }
    // in the crystal without displacement
    MDAPY_IONS double* site(int i) const { return numbers + 3 * (3 * capacity + i); }
    // the kind, and whether the atom moves
    MDAPY_IONS std::int32_t& mark(int i) const { return names[i]; }
    // the place of the n-th of those in reach
    MDAPY_IONS std::int32_t& close(int n) const { return names[capacity + n]; }
    MDAPY_IONS std::int32_t& atom(int i) const { return names[2 * capacity + i]; }
};
inline constexpr std::int32_t kMoves = 1 << 16;  // of a mark, above the kind

enum Fate : std::int32_t { kStopped = 0, kReflected = 1, kTransmitted = 2, kUnfinished = 3 };

// What an ion does next. kFull: its list is too short, kDone: it has given all away.
enum Stage : std::int32_t { kRenew = 0, kStep = 1, kSettle = 2, kDone = 3, kFull = 4 };

struct Flight {
    double position[3];
    double velocity[3];
    double center[3];  // of the list
    double step;       // the last, 0 at the start
    double owed;       // the time by which the atoms are behind the ion
    std::int32_t count;
    std::int32_t stage;
    std::int32_t slot;  // of the last energy in the table of the stopping
};

// What the steps add up, and what an ion is asked for now and then.
struct Account {
    double first, start, brought;  // the energy, the depth, the potential at the start
    double electronic, nuclear, path, slow;
    double potential;  // at the end
    std::uint64_t number;
    std::int64_t steps;
    std::int32_t recoils;
    std::int32_t fate;
};

struct Recoil {
    std::int64_t ion;
    double position[3];  // of the site
    double direction[3];
    double energy;
    std::int32_t atom;
    std::int32_t kind;
    std::int32_t layer;
    std::int32_t place;  // among those of the ion
};

struct Ion {
    double position[3];
    double direction[3];
    double energy;      // kinetic and potential
    double electronic;  // given to electrons and to atoms
    double nuclear;
    double path;
    double violation;  // of the balance of the energy, relative
    std::int32_t fate;
    std::int32_t reserved;
};

MDAPY_IONS double dot(const double* a, const double* b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

MDAPY_IONS double kinetic(const double* velocity, double mass) {
    return 0.5 * mass * dot(velocity, velocity);
}

// The energy of a pair and the force over the distance; `inverse` is 1 / r.
MDAPY_IONS double repulsion(const Repulsion& pair, double r, double inverse, double& push) {
    const double place = r * pair.inverse_step;
    int i = static_cast<int>(place);
    if (i >= pair.count) i = pair.count - 1;
    const double t = place - i;
    const double* c = pair.coefficients + 4 * i;
    const double s = (c[0] + t * (c[1] + t * (c[2] + t * c[3]))) * inverse;
    const double ds = (c[1] + t * (2.0 * c[2] + 3.0 * t * c[3])) * pair.inverse_step;
    push = (pair.charge * (s - ds) * inverse - pair.slope) * inverse;
    return pair.charge * s + pair.shift + pair.slope * r;
}

// Values of a table with rising places, linear in between, the last beyond it;
// `place` must not be below the first. The search starts with the interval `slot`.
MDAPY_IONS double between(const double* places, const double* values, int count, double place,
                          std::int32_t& slot) {
    if (place >= places[count - 1]) return values[count - 1];
    if (!(places[slot] <= place && place < places[slot + 1])) {
        int low = 0, high = count - 1;
        while (high - low > 1) {
            const int middle = (low + high) / 2;
            (places[middle] <= place ? low : high) = middle;
        }
        slot = low;
    }
    const double t = (place - places[slot]) / (places[slot + 1] - places[slot]);
    return values[slot] + t * (values[slot + 1] - values[slot]);
}

MDAPY_IONS double stopping_power(const Stopping& table, double energy, std::int32_t& slot) {
    if (energy < table.energies[0]) return table.values[0] * sqrt(energy / table.energies[0]);
    if (slot > table.count - 2) slot = 0;  // from the table of another layer
    return between(table.energies, table.values, table.count, energy, slot);
}

MDAPY_IONS double local_factor(const Local& local, double density) {
    if (local.count == 0) return pow(density, local.power);
    if (density < local.densities[0]) return local.factors[0] * density / local.densities[0];
    std::int32_t slot = 0;
    return between(local.densities, local.factors, local.count, density, slot);
}

MDAPY_IONS double distance2(const double* a, const double* b) {
    const double apart[3] = {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
    return dot(apart, apart);
}

MDAPY_IONS void copy3(const double* from, double* to) {
    for (int d = 0; d < 3; ++d) to[d] = from[d];
}

// The team of one thread. That of the GPU has the same members: a lane takes the
// places lane, lane + size, ... of a loop, and every lane comes to each of these
// calls. before(n) is the sum of the n of the lanes before this one.
struct Alone {
    static constexpr int kSize = 1;
    static constexpr int lane = 0;
    MDAPY_IONS int sum(int value) const { return value; }
    MDAPY_IONS double sum(double value) const { return value; }
    template <int N>
    MDAPY_IONS void sum(double (&)[N]) const {}
    MDAPY_IONS bool any(bool value) const { return value; }
    MDAPY_IONS double most(double value) const { return value; }
    MDAPY_IONS int before(int n, int& all) const {
        all = n;
        return 0;
    }
    MDAPY_IONS void wait() const {}
};

// ----- the atoms near a place -----

MDAPY_IONS std::uint64_t image_part(std::int64_t n) {
    constexpr std::int64_t kHalf = 1 << 19;
    return static_cast<std::uint64_t>(n + kHalf) & (2 * kHalf - 1);
}

MDAPY_IONS std::uint64_t image_key(int i, int j, int k, int layer) {
    return image_part(i) << 44 | image_part(j) << 24 | image_part(k) << 4 |
           static_cast<std::uint64_t>(layer);
}

MDAPY_IONS int layer_of(std::uint64_t image) {
    return static_cast<int>(image & static_cast<std::uint64_t>(kMostLayers - 1));
}

MDAPY_IONS int image_of(int bin, int n) { return bin >= 0 ? bin / n : -((-bin + n - 1) / n); }

MDAPY_IONS int floor_of(double x) { return static_cast<int>(floor(x)); }

// The sphere in which a search looks for sites, between two depths of a layer.
struct Ball {
    const double* center;
    double radius;
    double top, bottom;  // below that of the layer
};

// Some atoms of an image of the cell.
struct Bin {
    const LayerView& layer;
    const FrameView& frame;
    const Ball& ball;
    double side[2];
    int image[3];
    int index;                 // of the layer
    std::int32_t first, last;  // in frame.places

    // The site of one of them; false if it is not in the ball.
    MDAPY_IONS bool site(std::int32_t n, Site& out) const {
        const double* m = layer.cell;
        const double* place = frame.places + 3 * static_cast<std::int64_t>(n);
        const double f[3] = {place[0] + static_cast<double>(image[0]),
                             place[1] + static_cast<double>(image[1]),
                             place[2] + static_cast<double>(image[2])};
        out.position[0] = f[0] * m[0] + f[1] * m[3] + f[2] * m[6] + side[0];
        out.position[1] = f[0] * m[1] + f[1] * m[4] + f[2] * m[7] + side[1];
        out.position[2] = f[2] * m[8];
        if (out.position[2] < ball.top || !(out.position[2] < ball.bottom)) return false;
        out.position[2] += layer.top;
        if (!(distance2(out.position, ball.center) < ball.radius * ball.radius)) return false;
        out.image = image_key(image[0], image[1], image[2], index);
        out.atom = frame.atoms[n];
        out.kind = frame.kinds[n];
        return true;
    }
};

// Calls found(team, bin) for the bins of a layer that the ball touches.
template <class Team, class Found>
MDAPY_IONS void search(const TargetView& t, const Team& team, int layer, const Ball& ball,
                       const Draw& draw, Found& found) {
    // the places of the counter of an image that atoms do not use
    constexpr std::uint64_t kShift = ~std::uint64_t{0};
    constexpr std::uint64_t kFrame = kShift - 1;
    const LayerView& l = t.layers[layer];
    const double* m = l.cell;
    const double* inv = l.inverse;
    const double depth = ball.center[2] - l.top;
    int chosen = 0;
    if (l.frame_count > 1) {
        const random::Block words =
            random::philox({{image_key(0, 0, 0, layer), kFrame, 0, 0}}, draw.seed, draw.ion);
        chosen = static_cast<int>(words.v[0] % static_cast<std::uint64_t>(l.frame_count));
    }
    Bin bin{l, l.frames[chosen], ball, {0.0, 0.0}, {0, 0, 0}, layer, 0, 0};
    double width[3];  // of the ball, in bins
    for (int d = 0; d < 3; ++d) width[d] = ball.radius * l.slopes[d] * l.shape[d];
    const double c = depth * inv[8] * l.shape[2];
    int low = floor_of(c - width[2]), high = floor_of(c + width[2]);
    if (!l.repeated) {
        low = low > 0 ? low : 0;
        high = high < l.shape[2] - 1 ? high : l.shape[2] - 1;
    }
    double a = 0.0, b = 0.0;
    for (int k = low; k <= high; ++k) {
        const int image_k = image_of(k, l.shape[2]);
        if (k == low || image_k != bin.image[2]) {
            bin.image[2] = image_k;
            if (l.shifted) {
                const random::Block words = random::philox(
                    {{image_key(0, 0, image_k, layer), kShift, 0, 0}}, draw.seed, draw.ion);
                const double u = random::open_uniform(words.v[0]);
                const double v = random::open_uniform(words.v[1]);
                bin.side[0] = u * m[0] + v * m[3];
                bin.side[1] = u * m[1] + v * m[4];
            }
            const double x = ball.center[0] - bin.side[0], y = ball.center[1] - bin.side[1];
            a = (x * inv[0] + y * inv[3] + depth * inv[6]) * l.shape[0];
            b = (x * inv[1] + y * inv[4] + depth * inv[7]) * l.shape[1];
        }
        const int first_a = floor_of(a - width[0]), last_a = floor_of(a + width[0]);
        const int first_b = floor_of(b - width[1]), last_b = floor_of(b + width[1]);
        const int across = last_b - first_b + 1;
        const int all = (last_a - first_a + 1) * across;
        for (int from = 0; from < all; from += Team::kSize) {
            const int n = from + team.lane;
            bin.first = bin.last = 0;
            if (n < all) {
                const int i = first_a + n / across, j = first_b + n % across;
                bin.image[0] = image_of(i, l.shape[0]);
                bin.image[1] = image_of(j, l.shape[1]);
                const int place =
                    ((i - bin.image[0] * l.shape[0]) * l.shape[1] + j - bin.image[1] * l.shape[1]) *
                        l.shape[2] +
                    k - image_k * l.shape[2];
                bin.first = bin.frame.first[place];
                bin.last = bin.frame.first[place + 1];
            }
            found(team, bin);
        }
    }
}

// The same for all layers, each between its top and its bottom.
template <class Team, class Found>
MDAPY_IONS void search_all(const TargetView& t, const Team& team, const double* center,
                           double radius, const Draw& draw, Found& found) {
    for (int layer = 0; layer < t.layer_count; ++layer) {
        const LayerView& l = t.layers[layer];
        if (center[2] + radius < l.top || center[2] - radius > l.bottom) continue;
        // a film holds all its atoms, the last of them at its bottom
        const Ball ball{center, radius, l.repeated ? 0.0 : -kEndless,
                        l.repeated ? l.bottom - l.top : kEndless};
        search(t, team, layer, ball, draw, found);
    }
}

// Moves the place of a site to that of its atom.
MDAPY_IONS void displace(const TargetView& t, std::uint64_t image, int atom, int kind,
                         const Draw& draw, double* place) {
    if (t.margin == 0.0) return;
    const double* root = t.layers[layer_of(image)].roots + 9 * kind;
    double noise[3];
    random::normal3(draw.seed, draw.ion, image, static_cast<std::uint64_t>(atom), noise);
    for (int d = 0; d < 3; ++d) place[d] += dot(root + 3 * d, noise);
}

// The layer of a depth, or the number of layers outside the target.
MDAPY_IONS int layer_at(const TargetView& t, double depth) {
    if (depth < 0.0 || depth > t.layers[t.layer_count - 1].bottom) return t.layer_count;
    int layer = 0;
    while (layer < t.layer_count - 1 && depth >= t.layers[layer].bottom) ++layer;
    return layer;
}

// The electrons per A^3 that an atom at the squared distance r2 < kDensityReach^2
// adds: a table of even intervals for each kind, linear in between.
MDAPY_IONS double electrons_of(const TargetView& t, int kind, double r2) {
    const double place = sqrt(r2) * t.points / kDensityReach;
    int k = static_cast<int>(place);
    if (k >= t.points) k = t.points - 1;
    const double* values = t.electrons + kind * (t.points + 1) + k;
    return values[0] + (place - k) * (values[1] - values[0]);
}

// ----- the list -----

// A Book keeps what an ion gives away. room(team, n) tells whether it can take n
// more recoils now, which then come by hit(place, recoil), the place among the n;
// lose(depth, electronic, nuclear) adds energy given to electrons and to atoms.

MDAPY_IONS double energy_of(const TargetView& t, std::int32_t mark, const double* velocity) {
    return 0.5 / t.inverse_masses[mark % kMoves] * dot(velocity, velocity);
}

// An atom stays in the list as long as its site could be found again, so
// that one that was hit never comes back to its site beside the ion.
MDAPY_IONS bool stays(const TargetView& t, const Flight& f, const Near& near, int i) {
    if (distance2(near.site(i), f.position) < t.radius * t.radius) return true;
    if (near.mark(i) < kMoves) return false;
    return distance2(near.position(i), f.position) < t.kept * t.kept;
}

// Gives the energy of an atom that the ion has left to the book; `place` among the
// recoils that it takes now.
template <class Book>
MDAPY_IONS void leave(const Account& account, const double* velocity, const double* site,
                      std::uint64_t image, std::int32_t atom, std::int32_t mark, double energy,
                      bool hit, int place, Book& book) {
    book.lose(site[2], 0.0, energy);
    if (!hit) return;
    Recoil recoil;
    recoil.ion = static_cast<std::int64_t>(account.number);
    recoil.energy = energy;
    recoil.atom = atom;
    recoil.kind = mark % kMoves;
    recoil.layer = layer_of(image);
    recoil.place = account.recoils + place;
    const double length = sqrt(dot(velocity, velocity));
    for (int d = 0; d < 3; ++d) {
        recoil.position[d] = site[d];
        recoil.direction[d] = velocity[d] / length;
    }
    book.hit(place, recoil);
}

// Puts the sites around the ion that are not in the list there. One that is, but
// was beyond the radius before, is a stray.
struct Adder {
    const TargetView& t;
    Flight& f;
    const Near& near;
    int kept;
    bool strays, full;

    MDAPY_IONS bool is_new(const Site& site) const {
        if (distance2(site.position, f.center) < t.radius * t.radius) return false;
        if (strays) {
            for (int i = 0; i < kept; ++i) {
                if (near.atom(i) == site.atom && near.images[i] == site.image) return false;
            }
        }
        return true;
    }
    MDAPY_IONS void put(int i, const Site& site) const {
        copy3(site.position, near.site(i));
        near.images[i] = site.image;
        near.atom(i) = site.atom;
        near.mark(i) = site.kind;
    }
    template <class Team>
    MDAPY_IONS void operator()(const Team& team, const Bin& bin) {
        // the places of each lane in the order of the bins, most of which hold one atom
        Site site, last{};
        int mine = 0, all = 0;
        for (std::int32_t n = bin.first; n < bin.last; ++n) {
            if (!bin.site(n, site) || !is_new(site)) continue;
            last = site;
            ++mine;
        }
        int to = f.count + team.before(mine, all);
        full = full || f.count + all > near.capacity;
        if (full) return;
        f.count += all;
        if (mine == 1) put(to, last);
        for (std::int32_t n = bin.first; mine > 1 && n < bin.last; ++n) {
            if (bin.site(n, site) && is_new(site)) put(to++, site);
        }
    }
};

// The list of the place where the ion is now. False, with nothing changed for the
// next call, if the book has no room for the atoms that leave.
template <class Team, class Book>
MDAPY_IONS bool renew(const TargetView& t, const Team& team, std::uint64_t seed, double threshold,
                      Flight& f, Account& account, const Near& near, Book& book) {
    int leaving = 0;
    for (int i = team.lane; i < f.count; i += Team::kSize) {
        if (near.mark(i) < kMoves) continue;
        const double* velocity = near.velocity(i);
        for (int d = 0; d < 3; ++d) near.position(i)[d] += f.owed * velocity[d];
        if (!stays(t, f, near, i) && energy_of(t, near.mark(i), velocity) >= threshold) ++leaving;
    }
    f.owed = 0.0;
    team.wait();
    if (!book.room(team, team.sum(leaving))) return false;
    int kept = 0, given = 0, strays = 0;
    double nuclear = 0.0;
    for (int from = 0; from < f.count; from += Team::kSize) {
        // the lanes read their atoms, and then write them to places that all have read
        const int i = from + team.lane;
        bool stay = false, moves = false, hit = false;
        double position[3], velocity[3], site[3], energy = 0.0;
        std::uint64_t image = 0;
        std::int32_t atom = 0, mark = 0;
        if (i < f.count) {
            copy3(near.position(i), position);
            copy3(near.velocity(i), velocity);
            copy3(near.site(i), site);
            image = near.images[i];
            atom = near.atom(i);
            mark = near.mark(i);
            stay = stays(t, f, near, i);
            moves = !stay && mark >= kMoves;
            if (moves) energy = energy_of(t, mark, velocity);
            hit = moves && energy >= threshold;
        }
        int staying, hits;
        const int to = kept + team.before(stay ? 1 : 0, staying);
        const int place = given + team.before(hit ? 1 : 0, hits);
        team.wait();
        if (stay) {
            if (to != i) {
                copy3(position, near.position(to));
                copy3(velocity, near.velocity(to));
                copy3(site, near.site(to));
                near.images[to] = image;
                near.atom(to) = atom;
                near.mark(to) = mark;
            }
            if (!(distance2(site, f.center) < t.radius * t.radius)) ++strays;
        } else if (moves) {
            leave(account, velocity, site, image, atom, mark, energy, hit, place, book);
        }
        team.wait();
        nuclear += energy;
        kept += staying;
        given += hits;
    }
    nuclear = team.sum(nuclear);
    if (team.lane == 0) {
        account.nuclear += nuclear;
        account.recoils += given;
    }
    f.count = kept;
    const Draw draw{seed, account.number};
    Adder add{t, f, near, kept, team.any(strays > 0), false};
    search_all(t, team, f.position, t.radius, draw, add);
    team.wait();
    for (int i = kept + team.lane; i < f.count; i += Team::kSize) {
        double place[3];
        copy3(near.site(i), place);
        displace(t, near.images[i], near.atom(i), near.mark(i), draw, place);
        copy3(place, near.position(i));
        for (int d = 0; d < 3; ++d) near.velocity(i)[d] = 0.0;
    }
    team.wait();
    copy3(f.position, f.center);
    f.stage = add.full ? kFull : kStep;
    return true;
}

// All atoms of the list leave at the end of the flight; false as above.
template <class Team, class Book>
MDAPY_IONS bool settle(const TargetView& t, const Team& team, double threshold, Flight& f,
                       Account& account, const Near& near, Book& book) {
    int leaving = 0;
    for (int i = team.lane; i < f.count; i += Team::kSize) {
        const std::int32_t mark = near.mark(i);
        if (mark >= kMoves && energy_of(t, mark, near.velocity(i)) >= threshold) ++leaving;
    }
    if (!book.room(team, team.sum(leaving))) return false;
    int given = 0;
    double nuclear = 0.0;
    for (int from = 0; from < f.count; from += Team::kSize) {
        const int i = from + team.lane;
        const bool moves = i < f.count && near.mark(i) >= kMoves;
        const double* velocity = near.velocity(i);
        const double energy = moves ? energy_of(t, near.mark(i), velocity) : 0.0;
        const bool hit = moves && energy >= threshold;
        int hits;
        const int place = given + team.before(hit ? 1 : 0, hits);
        if (moves) {
            leave(account, velocity, near.site(i), near.images[i], near.atom(i), near.mark(i),
                  energy, hit, place, book);
        }
        nuclear += energy;
        given += hits;
    }
    nuclear = team.sum(nuclear);
    if (team.lane == 0) {
        account.nuclear += nuclear;
        account.recoils += given;
    }
    f.count = 0;
    f.stage = kDone;
    return true;
}

// ----- the step -----

struct Around {
    double force[3];  // on the ion
    double potential;
    int in_reach;      // atoms within the cutoff
    bool matter;       // an atom of the list within kMatterReach
    double electrons;  // per A^3 at the ion, if the stopping depends on them
    double rate;       // the inverse of the step that the atoms of this lane beyond reach allow
};

// The inverse of the time in which an atom on its way to the ion comes into reach and
// kLongestStep further. An ion almost at rest would otherwise, by its own speed,
// take a step in which the atom runs into it.
MDAPY_IONS double rate_of_coming(const Flight& f, const double* at, const double* velocity,
                                 double r2, double cutoff) {
    const double apart[3] = {f.position[0] - at[0], f.position[1] - at[1], f.position[2] - at[2]};
    if (!(dot(apart, velocity) > 0.0)) return 0.0;
    return sqrt(dot(velocity, velocity)) / (sqrt(r2) - cutoff + kLongestStep);
}

// Moves the atoms to the time of the ion, and takes the force on the ion and the
// push, the part of it from each atom, which acts on that atom the other way
// round, over the second half of the last step. An atom within the cutoff moves
// from then on.
template <class Team>
MDAPY_IONS Around look(const TargetView& t, const Team& team, Flight& f, const Near& near) {
    double rate = 0.0;
    double sums[5] = {0.0, 0.0, 0.0, 0.0, 0.0};  // the force, the potential, the electrons
    bool matter = false;
    Around out;
    int in_reach = 0;
    for (int from = 0; from < f.count; from += Team::kSize) {
        const int i = from + team.lane;
        bool reached = false;
        if (i < f.count) {
            double* at = near.position(i);
            const std::int32_t mark = near.mark(i);
            if (mark >= kMoves) {
                for (int d = 0; d < 3; ++d) at[d] += f.owed * near.velocity(i)[d];
            }
            const int kind = mark % kMoves;
            const double r2 = distance2(f.position, at);
            if (r2 < kMatterReach * kMatterReach) matter = true;
            if (t.local_on && r2 < kDensityReach * kDensityReach) {
                sums[4] += electrons_of(t, kind, r2);
            }
            const double cutoff = t.pairs[kind].cutoff;
            reached = r2 < cutoff * cutoff;
            if (mark >= kMoves && !reached) {
                const double coming = rate_of_coming(f, at, near.velocity(i), r2, cutoff);
                if (coming > rate) rate = coming;
            }
        }
        int all;
        const int place = in_reach + team.before(reached ? 1 : 0, all);
        if (reached) near.close(place) = i;
        in_reach += all;
    }
    f.owed = 0.0;
    team.wait();
    const double half = 0.5 * f.step;
    for (int n = team.lane; n < in_reach; n += Team::kSize) {
        const int i = near.close(n);
        const int kind = near.mark(i) % kMoves;
        double apart[3];
        for (int d = 0; d < 3; ++d) apart[d] = f.position[d] - near.position(i)[d];
        const double r = sqrt(dot(apart, apart));
        double size;
        sums[3] += repulsion(t.pairs[kind], r, 1.0 / r, size);
        const double turn = half * t.inverse_masses[kind];
        for (int d = 0; d < 3; ++d) {
            const double push = size * apart[d];
            sums[d] += push;
            near.velocity(i)[d] -= turn * push;
            near.push(n)[d] = push;
        }
        near.mark(i) = kind + kMoves;
    }
    team.sum(sums);
    copy3(sums, out.force);
    out.potential = sums[3];
    out.electrons = sums[4];
    out.in_reach = in_reach;
    out.matter = team.any(matter);
    out.rate = rate;
    return out;
}

// The inverse of the longest step that every atom near the ion allows.
template <class Team>
MDAPY_IONS double step_rate(const TargetView& t, const Team& team, const Flight& f,
                            const Around& around, const Near& near) {
    double most = sqrt(dot(f.velocity, f.velocity)) * (1.0 / kLongestStep);
    if (around.rate > most) most = around.rate;
    for (int n = team.lane; n < around.in_reach; n += Team::kSize) {
        const int i = near.close(n);
        double apart[3], past[3];
        for (int d = 0; d < 3; ++d) {
            apart[d] = f.position[d] - near.position(i)[d];
            past[d] = f.velocity[d] - near.velocity(i)[d];
        }
        const double inverse = 1.0 / sqrt(dot(apart, apart));
        // the relative speed that the two reach when they are apart
        const double masses = t.inverse_ion_mass + t.inverse_masses[near.mark(i) % kMoves];
        const double speed = sqrt(dot(past, past) + 2.0 * around.potential * masses);
        const double opening = dot(apart, past) * inverse;
        const double close = (speed * (1.0 / kStepPart) - 0.5 * opening) * inverse;
        const double free = speed * (1.0 / kLongestStep);
        const double rate = close > free ? close : free;
        if (rate > most) most = rate;
    }
    return team.most(most);
}

// Whether a search finds an atom.
struct Seen {
    bool any;

    template <class Team>
    MDAPY_IONS void operator()(const Team&, const Bin& bin) {
        Site site;
        for (std::int32_t n = bin.first; n < bin.last; ++n) any = bin.site(n, site) || any;
    }
};

// Ends the step that brought the ion here: the stopping, and whether it was the last.
template <class Team, class Book>
MDAPY_IONS void arrive(const TargetView& t, const Team& team, std::uint64_t seed, Flight& f,
                       Account& account, const Around& around, Book& book) {
    const double kick = 0.5 * f.step * t.inverse_ion_mass;
    for (int d = 0; d < 3; ++d) f.velocity[d] += kick * around.force[d];
    const double speed = sqrt(dot(f.velocity, f.velocity));
    const double gone = f.step * speed;
    double energy = 0.5 * t.ion_mass * speed * speed;
    const double depth = f.position[2];
    double lost = 0.0;
    const int here = layer_at(t, depth);
    if (here < t.layer_count) {
        bool matter = around.matter;
        if (!matter && t.radius < kMatterReach + kSkin) {  // beyond the list
            Seen seen{false};
            search_all(t, team, f.position, kMatterReach, Draw{seed, account.number}, seen);
            matter = team.any(seen.any);
        }
        if (matter && speed > 0.0) {
            double power = stopping_power(t.layers[here].stopping, energy, f.slot);
            if (t.local_on) power *= local_factor(t.local, around.electrons) / t.layers[here].norm;
            double less = power * f.step * t.inverse_ion_mass;
            if (less > speed) less = speed;
            const double left = (speed - less) / speed;
            for (int d = 0; d < 3; ++d) f.velocity[d] *= left;
            lost = 0.5 * t.ion_mass * less * (2.0 * speed - less);
            energy -= lost;
        }
    }
    bool over = false;
    if (team.lane == 0) {
        ++account.steps;
        account.path += gone;
        account.electronic += lost;
        if (lost > 0.0) book.lose(depth, lost, 0.0);
        account.slow = energy < kStopEnergy ? account.slow + gone : 0.0;
        over = true;
        if (depth < account.start - kLongestStep) {
            account.fate = kReflected;
        } else if (depth > t.end) {
            account.fate = kTransmitted;
        } else if (account.slow > kStopPath || energy + around.potential < kAtRest) {
            account.fate = kStopped;
        } else {
            over = account.steps >= kMostSteps;
        }
        account.potential = around.potential;
    }
    if (team.any(over)) f.stage = kSettle;
}

// A step of the ion; its atoms follow when it looks at them next.
template <class Team, class Book>
MDAPY_IONS void advance(const TargetView& t, const Team& team, std::uint64_t seed, Flight& f,
                        Account& account, const Near& near, Book& book) {
    const Around around = look(t, team, f, near);
    if (f.step == 0.0) {
        if (team.lane == 0) account.brought = around.potential;
    } else {
        arrive(t, team, seed, f, account, around, book);
        if (f.stage == kSettle) return;
    }
    f.step = 1.0 / step_rate(t, team, f, around, near);
    const double half = 0.5 * f.step;
    const double kick = half * t.inverse_ion_mass;
    for (int d = 0; d < 3; ++d) {
        f.velocity[d] += kick * around.force[d];
        f.position[d] += f.step * f.velocity[d];
    }
    for (int n = team.lane; n < around.in_reach; n += Team::kSize) {
        const int i = near.close(n);
        const double size = half * t.inverse_masses[near.mark(i) % kMoves];
        for (int d = 0; d < 3; ++d) near.velocity(i)[d] -= size * near.push(n)[d];
    }
    team.wait();
    f.owed = f.step;
    if (distance2(f.position, f.center) > kSkin * kSkin) f.stage = kRenew;
}

// ----- the ends -----

MDAPY_IONS Flight begin(const TargetView& t, const double* position, const double* direction,
                        double energy) {
    Flight f{};
    const double speed = sqrt(2.0 * energy / t.ion_mass);
    for (int d = 0; d < 3; ++d) {
        f.position[d] = position[d];
        f.velocity[d] = speed * direction[d];
    }
    f.center[2] = -kEndless;
    f.stage = kRenew;
    return f;
}

MDAPY_IONS Account open(std::uint64_t number, const double* position, double energy) {
    Account account{};
    account.first = energy;
    account.start = position[2];
    account.number = number;
    account.fate = kUnfinished;
    return account;
}

MDAPY_IONS Ion end(const TargetView& t, const Flight& f, const Account& account) {
    Ion ion{};
    const double length = sqrt(dot(f.velocity, f.velocity));
    for (int d = 0; d < 3; ++d) {
        ion.position[d] = f.position[d];
        ion.direction[d] = length > 0.0 ? f.velocity[d] / length : 0.0;
    }
    ion.energy = kinetic(f.velocity, t.ion_mass) + account.potential;
    ion.electronic = account.electronic;
    ion.nuclear = account.nuclear;
    ion.path = account.path;
    const double balance =
        ion.energy + ion.electronic + ion.nuclear - account.first - account.brought;
    ion.violation = fabs(balance) / account.first;
    ion.fate = account.fate;
    return ion;
}

}  // namespace mdapy::ions

#undef MDAPY_IONS
