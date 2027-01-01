// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "analysis/field_evaporation.h"

#include <algorithm>
#include <cmath>
#include <string>

#include "core/philox.h"
#include "neighbor/cell_list.h"

namespace mdapy::analysis {

namespace {

inline std::size_t at(std::int64_t i) { return static_cast<std::size_t>(i); }

// of the random numbers: 0 to 9 are those of simulations
constexpr std::uint64_t kStream = 10;
// the ions whose flights run at once; the order of the atoms does not depend on it
constexpr std::int64_t kBatch = 64;
// of the potential, when all charges are solved together
constexpr double kTolerance = 1e-8;
constexpr int kMost = 3000;

struct Bounds {
    double matrix[9] = {}, origin[3];
    bool pbc[3] = {false, false, false};
    Bounds(const double* x, std::int64_t n) {
        for (int d = 0; d < 3; ++d) {
            double low = x[d], high = x[d];
            for (std::int64_t i = 1; i < n; ++i) {
                low = std::min(low, x[3 * i + d]);
                high = std::max(high, x[3 * i + d]);
            }
            origin[d] = low - 1.0;
            matrix[4 * d] = high - low + 2.0;
        }
    }
};

// Solves the symmetric positive definite m x m matrix a times x = b in place of b,
// from the upper half of a, which is overwritten; false when it is not positive
// definite.
bool solve_dense(std::vector<double>& a, std::vector<double>& b) {
    const std::size_t m = b.size();
    for (std::size_t k = 0; k < m; ++k) {
        double* row = &a[k * m];
        if (!(row[k] > 0.0)) return false;
        const double scale = 1.0 / std::sqrt(row[k]);
        for (std::size_t j = k; j < m; ++j) row[j] *= scale;
        b[k] *= scale;
        for (std::size_t i = k + 1; i < m; ++i) {
            double* other = &a[i * m];
            const double part = row[i];
            for (std::size_t j = i; j < m; ++j) other[j] -= part * row[j];
            b[i] -= part * b[k];
        }
    }
    for (std::size_t k = m; k-- > 0;) {
        for (std::size_t j = k + 1; j < m; ++j) b[k] -= a[k * m + j] * b[j];
        b[k] /= a[k * m + k];
    }
    return true;
}

class Needle {
public:
    Needle(const EvaporationSample& s, const Control& control)
        : s_(s),
          bounds_(s.positions, s.count),
          grid_(s.positions, s.count, bounds_.matrix, bounds_.origin, bounds_.pbc, s.around),
          alive_(at(s.count), 1),
          neighbors_(at(s.count), 0),
          place_(at(s.count)),
          slot_(at(s.count), -1) {
        parallel_for(
            s.count, 0,
            [&](std::int64_t begin, std::int64_t end) {
                for (std::int64_t t = begin; t < end; ++t) {
                    const std::int64_t i = grid_.atom(t);
                    place_[at(i)] = t;
                    int near = 0;
                    grid_.visit(t, [&](index_t, const std::int32_t*, double r2) {
                        near += r2 < s_.shell * s_.shell ? 1 : 0;
                    });
                    neighbors_[at(i)] = near;
                }
            },
            control);
        one_piece();
        full_ = s.coordination > 0 ? s.coordination : most_common();
        first_surface(control);
    }

    ChargeSites sites;

    // The atom at a slot is gone. The slots of the atoms that come to the surface
    // are new at the end; returns the slots whose normal or weight is another.
    std::vector<std::int64_t> remove(std::int64_t slot) {
        const std::int64_t i = sites.atom[at(slot)];
        alive_[at(i)] = 0;
        slot_[at(i)] = -1;
        sites.weight[at(slot)] = 0.0;
        sites.atom[at(slot)] = kGone;
        std::vector<std::int64_t> changed{slot};
        std::vector<index_t> fresh, near;
        grid_.visit(place_[at(i)], [&](index_t j, const std::int32_t*, double r2) {
            const std::size_t k = at(j);
            if (!alive_[k]) return;
            if (slot_[k] >= 0) {
                near.push_back(j);
            } else if (r2 < s_.shell * s_.shell && !s_.end[k]) {
                fresh.push_back(j);
            }
        });
        for (const index_t j : near) {
            double n[3];
            // an atom without others around keeps its normal
            if (!normal(j, n)) continue;
            const std::int64_t k = slot_[at(j)];
            sites.nx[at(k)] = n[0];
            sites.ny[at(k)] = n[1];
            sites.nz[at(k)] = n[2];
            changed.push_back(k);
        }
        std::sort(fresh.begin(), fresh.end());
        for (const index_t j : fresh) {
            double n[3] = {0.0, 0.0, 0.0};
            normal(j, n);
            add(j, n);
        }
        return changed;
    }

    // The slot of the neighbor of an atom with the largest charge, -1 without.
    std::int64_t highest(std::int64_t i, const std::vector<std::int64_t>& slots,
                         const std::vector<double>& charges) const {
        std::int64_t best = -1;
        double most = 0.0;
        for (std::size_t k = 0; k < slots.size(); ++k) {
            const std::int64_t j = sites.atom[at(slots[k])];
            if (j < 0 || j == i || !(charges[k] > most)) continue;
            double r2 = 0.0;
            for (int d = 0; d < 3; ++d) {
                const double x = s_.positions[3 * i + d] - s_.positions[3 * j + d];
                r2 += x * x;
            }
            if (r2 < s_.shell * s_.shell) {
                most = charges[k];
                best = slots[k];
            }
        }
        return best;
    }

    // The slots in use, which become the only ones.
    std::vector<std::int64_t> compact() {
        std::vector<std::int64_t> kept;
        for (std::int64_t k = 0; k < sites.count; ++k) {
            if (sites.atom[at(k)] == kGone) continue;
            if (sites.atom[at(k)] >= 0) {
                slot_[at(sites.atom[at(k)])] = static_cast<std::int64_t>(kept.size());
            }
            kept.push_back(k);
        }
        sites = selected(sites, kept);
        return kept;
    }

    static constexpr std::int64_t kGone = -2;

private:
    void add(std::int64_t i, const double n[3]) {
        slot_[at(i)] = sites.count++;
        sites.x.push_back(s_.positions[3 * i]);
        sites.y.push_back(s_.positions[3 * i + 1]);
        sites.z.push_back(s_.positions[3 * i + 2]);
        sites.self.push_back(kSelfPotential / std::sqrt(s_.area));
        sites.nx.push_back(n[0]);
        sites.ny.push_back(n[1]);
        sites.nz.push_back(n[2]);
        sites.weight.push_back(s_.fixed[i] ? -s_.inverse_fields[i] : s_.inverse_fields[i]);
        sites.atom.push_back(i);
    }

    // The vector from the center of the atoms around to an atom, in n of length 1;
    // returns its length, 0 when there is none.
    double normal(std::int64_t i, double n[3]) const {
        const double* x = s_.positions;
        double sum[3] = {0.0, 0.0, 0.0};
        std::int64_t count = 1;  // with itself
        grid_.visit(place_[at(i)], [&](index_t j, const std::int32_t*, double) {
            if (!alive_[at(j)]) return;
            for (int d = 0; d < 3; ++d) sum[d] += x[3 * i + d] - x[3 * at(j) + static_cast<std::size_t>(d)];
            ++count;
        });
        const double length = std::sqrt(sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2]);
        const double offset = length / static_cast<double>(count);
        if (!(offset > 1e-6)) return 0.0;
        for (int d = 0; d < 3; ++d) n[d] = sum[d] / length;
        return offset;
    }

    void one_piece() const {
        std::vector<char> seen(at(s_.count), 0);
        std::vector<std::int64_t> queue{0};
        seen[0] = 1;
        for (std::size_t next = 0; next < queue.size(); ++next) {
            grid_.visit(place_[at(queue[next])], [&](index_t j, const std::int32_t*, double r2) {
                if (r2 < s_.shell * s_.shell && !seen[at(j)]) {
                    seen[at(j)] = 1;
                    queue.push_back(j);
                }
            });
        }
        const auto reached = static_cast<std::int64_t>(queue.size());
        if (reached < s_.count) {
            throw InvalidInput("the tip is not one piece: " + std::to_string(reached) + " of its " +
                               std::to_string(s_.count) +
                               " atoms are connected to the first by neighbors within the cutoff");
        }
    }

    int most_common() const {
        std::vector<std::int64_t> with;
        for (std::int64_t i = 0; i < s_.count; ++i) {
            const std::size_t n = at(neighbors_[at(i)]);
            if (with.size() <= n) with.resize(n + 1, 0);
            ++with[n];
        }
        return static_cast<int>(std::max_element(with.begin(), with.end()) - with.begin());
    }

    void first_surface(const Control& control) {
        std::vector<double> normals(at(3 * s_.count));
        std::vector<char> open(at(s_.count), 0);
        parallel_for(
            s_.count, 0,
            [&](std::int64_t begin, std::int64_t end) {
                for (std::int64_t i = begin; i < end; ++i) {
                    if (neighbors_[at(i)] >= full_ || s_.end[i]) continue;
                    open[at(i)] = normal(i, &normals[at(3 * i)]) > s_.exposed ? 1 : 0;
                }
            },
            control);
        for (std::int64_t i = 0; i < s_.count; ++i) {
            if (open[at(i)]) add(i, &normals[at(3 * i)]);
        }
        if (sites.count == 0) {
            throw InvalidInput("no atom is at the surface of the tip: none has fewer than " +
                               std::to_string(full_) + " neighbors, the coordination inside");
        }
        for (std::int64_t e = 0; e < s_.elements; ++e) {
            sites.x.push_back(s_.element_positions[3 * e]);
            sites.y.push_back(s_.element_positions[3 * e + 1]);
            sites.z.push_back(s_.element_positions[3 * e + 2]);
            sites.self.push_back(kSelfPotential / std::sqrt(s_.element_areas[e]));
            for (auto* n : {&sites.nx, &sites.ny, &sites.nz}) n->push_back(0.0);
            sites.weight.push_back(0.0);
            sites.atom.push_back(-1);
            ++sites.count;
        }
    }

    const EvaporationSample& s_;
    Bounds bounds_;
    neighbor::CellGrid grid_;
    int full_ = 0;  // the neighbors of an atom inside
    std::vector<char> alive_;
    std::vector<int> neighbors_;       // at the start
    std::vector<std::int64_t> place_;  // of each atom in the grid
    std::vector<std::int64_t> slot_;   // of the charge of each atom, -1 without
};

// The energy of an emission in eV: a normal distribution without its part below 0.
double drawn_energy(const EvaporationSample& s, std::uint64_t ion) {
    if (!(s.spread > 0.0)) return s.energy;
    for (std::uint64_t draw = 1;; ++draw) {
        double g[3];
        random::normal3(s.seed, kStream, ion, draw, g);
        for (const double x : g) {
            const double energy = s.energy + s.spread * x;
            if (energy >= 0.0) return energy;
        }
    }
}

// How the atom i with the normal n leaves; s is the slot of its neighbor with the
// largest charge.
IonStart start_of(const EvaporationSample& s, const ChargeSites& sites, std::int64_t i,
                  const double n[3], std::int64_t neighbor, double voltage, std::uint64_t ion,
                  double angle) {
    IonStart out{};
    for (int d = 0; d < 3; ++d) out.position[d] = s.positions[3 * i + d];
    if (s.emission == Emission::none) return out;
    double along[3];
    if (s.emission == Emission::lateral) {
        // two directions across n, the first along the axis farthest from it
        int axis = 0;
        for (int d = 1; d < 3; ++d) {
            if (std::abs(n[d]) < std::abs(n[axis])) axis = d;
        }
        double u[3] = {0.0, 0.0, 0.0};
        u[axis] = 1.0;
        double length = 0.0;
        for (int d = 0; d < 3; ++d) {
            u[d] -= n[axis] * n[d];
            length += u[d] * u[d];
        }
        const double c = std::cos(angle) / std::sqrt(length), t = std::sin(angle) / std::sqrt(length);
        for (int d = 0; d < 3; ++d) {
            const int e = (d + 1) % 3, f = (d + 2) % 3;
            along[d] = c * u[d] + t * (n[e] * u[f] - n[f] * u[e]);
        }
    } else {
        if (neighbor < 0) return out;
        const double to[3] = {sites.x[at(neighbor)], sites.y[at(neighbor)], sites.z[at(neighbor)]};
        double up = 0.0, length = 0.0;
        for (int d = 0; d < 3; ++d) up += (to[d] - out.position[d]) * n[d];
        for (int d = 0; d < 3; ++d) {
            along[d] = to[d] - out.position[d] - up * n[d];
            length += along[d] * along[d];
            out.position[d] = to[d] + s.distance * n[d];
        }
        if (!(length > 1e-12)) return out;
        for (int d = 0; d < 3; ++d) along[d] /= std::sqrt(length);
    }
    const double speed = std::sqrt(2.0 * drawn_energy(s, ion) / (s.ion_charges[i] * voltage));
    for (int d = 0; d < 3; ++d) out.velocity[d] = speed * along[d];
    return out;
}

}  // namespace

EvaporationResult evaporate(const EvaporationSample& s, std::int64_t ions, ChargeSpace& space,
                            const Control& control) {
    constexpr double kTwoPi = 6.283185307179586476925;
    EvaporationResult out;
    Control quiet;  // only to cancel
    quiet.cancel = control.cancel;
    Needle needle(s, quiet);
    ChargeSites& sites = needle.sites;
    std::vector<double> start(at(sites.count));
    for (std::size_t k = 0; k < start.size(); ++k) start[k] = 0.1 / sites.self[k];
    space.load(sites, start);
    if (space.solve(kTolerance, kMost, quiet) < 0) {
        out.converged = false;
        return out;
    }

    std::int64_t since = 0;  // the last solution of all charges
    std::vector<IonStart> batch;
    std::int64_t changes = 0;  // of the batch
    const auto finish = [&]() {
        const std::size_t first = out.directions.size();
        out.directions.resize(first + 3 * batch.size());
        space.fly(batch, s.flight, out.directions.data() + first);
        batch.clear();
        changes = 0;
        space.keep(needle.compact());
        if (since < sites.count / 4) return true;
        since = 0;
        return space.solve(kTolerance, kMost, quiet) >= 0;
    };
    for (std::int64_t ion = 0; ion < ions; ++ion) {
        if (control.cancel != nullptr && control.cancel->cancelled()) throw Cancelled();
        const auto number = static_cast<std::uint64_t>(ion);
        const random::Block words = random::philox({{number, 0, 0, 0}}, s.seed, kStream);
        const Choice next = space.choose(s.steepness, random::open_uniform(words.v[0]));
        if (next.slot < 0) break;
        if (out.first_fixed < 0 && next.held > next.largest) out.first_fixed = ion;
        const std::int64_t atom = sites.atom[at(next.slot)];
        const double normal[3] = {sites.nx[at(next.slot)], sites.ny[at(next.slot)],
                                  sites.nz[at(next.slot)]};
        const double x[3] = {sites.x[at(next.slot)], sites.y[at(next.slot)],
                             sites.z[at(next.slot)]};
        out.atoms.push_back(atom);
        out.ratios.push_back(next.largest);

        // the charges close by, the lost one first
        const std::int64_t before = sites.count;
        std::vector<std::int64_t> slots{next.slot};
        const auto close = [&](std::int64_t from) {
            constexpr std::int64_t kRun = 32;  // most runs of slots are far away
            for (std::int64_t run = from; run < sites.count; run += kRun) {
                const std::int64_t length = std::min(kRun, sites.count - run);
                double r2[kRun];
                int hits = 0;
                for (std::int64_t i = 0; i < length; ++i) {
                    const double dx = sites.x[at(run + i)] - x[0], dy = sites.y[at(run + i)] - x[1],
                                 dz = sites.z[at(run + i)] - x[2];
                    r2[i] = dx * dx + dy * dy + dz * dz;
                }
                for (std::int64_t i = 0; i < length; ++i) hits += r2[i] < s.reach * s.reach ? 1 : 0;
                if (hits == 0) continue;
                for (std::int64_t i = 0; i < length; ++i) {
                    const std::int64_t k = run + i;
                    if (k == next.slot || sites.atom[at(k)] == Needle::kGone) continue;
                    if (r2[i] < s.reach * s.reach) slots.push_back(k);
                }
            }
        };
        close(0);
        std::vector<double> charges(slots.size()), potentials(slots.size());
        std::int64_t neighbor = -1;
        if (s.emission == Emission::roll_up) {
            space.read(slots, charges.data(), potentials.data());
            neighbor = needle.highest(atom, slots, charges);
        }
        IonStart leaving =
            start_of(s, sites, atom, normal, neighbor, s.voltage > 0.0 ? s.voltage : 1.0 / next.largest,
                     number, kTwoPi * random::open_uniform(words.v[1]));

        space.renew(sites, needle.remove(next.slot));
        if (sites.count > before) space.append(sites, before);
        close(before);
        charges.resize(slots.size());
        potentials.resize(slots.size());
        space.read(slots, charges.data(), potentials.data());
        const std::size_t m = slots.size() - 1;
        std::vector<double> matrix(m * m), by(m);
        const auto inverse_distance = [&](std::int64_t a, std::int64_t b) {
            const double dx = sites.x[at(a)] - sites.x[at(b)], dy = sites.y[at(a)] - sites.y[at(b)],
                         dz = sites.z[at(a)] - sites.z[at(b)];
            return 1.0 / std::sqrt(dx * dx + dy * dy + dz * dz);
        };
        for (std::size_t i = 0; i < m; ++i) {
            const std::int64_t k = slots[i + 1];
            for (std::size_t j = i + 1; j < m; ++j) matrix[i * m + j] = inverse_distance(k, slots[j + 1]);
            matrix[i * m + i] = sites.self[at(k)];
            by[i] = 1.0 - potentials[i + 1] - sites.self[at(k)] * charges[i + 1] +
                    charges[0] * inverse_distance(k, slots[0]);
        }
        if (!solve_dense(matrix, by)) {
            out.converged = false;
            return out;
        }
        by.insert(by.begin(), -charges[0]);
        space.change(slots, by);
        changes += static_cast<std::int64_t>(slots.size());
        leaving.changes = changes;
        batch.push_back(leaving);
        ++since;
        if (static_cast<std::int64_t>(batch.size()) == kBatch) {
            if (!finish()) {
                out.converged = false;
                return out;
            }
            if (control.monitor && !control.monitor(ion + 1, ions)) throw Cancelled();
        }
    }
    if (!batch.empty() && !finish()) out.converged = false;
    if (since > 0 && space.solve(kTolerance, kMost, quiet) < 0) out.converged = false;
    if (!out.converged) return out;
    if (control.monitor && !control.monitor(ions, ions)) throw Cancelled();

    std::vector<double> q, p(at(sites.count)), e(at(3 * sites.count));
    space.charges(q);
    space.fields(p.data(), e.data());
    for (std::size_t k = 0; k < q.size(); ++k) {
        if (sites.atom[k] < 0) continue;
        out.surface.push_back(sites.atom[k]);
        out.charges.push_back(q[k]);
        out.fields.push_back(2.0 * (sites.nx[k] * e[3 * k] + sites.ny[k] * e[3 * k + 1] +
                                    sites.nz[k] * e[3 * k + 2]));
    }
    return out;
}

}  // namespace mdapy::analysis
