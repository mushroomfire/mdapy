// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Kinetic Monte Carlo of one vacancy on a lattice of one site a cell (fcc, bcc), or
// of two where what is around the second is what is around the first, inverted (hcp),
// by residence times: in a state with the rates k_d of the jumps of its neighbors
// into the vacancy, jump d comes with the probability k_d / K, K the sum of them,
// after a time drawn from the exponential distribution of mean 1 / K.
//
// The jump d of an atom of element a has the rate nu_a exp(-(Q + H) / kT), with
//
//   Q = Q_a + sum over the sites s near the jump of q[a][d][s][element at s],
//   H = the same sum of h: half the energy of the state after minus that before.
//
// q does not change and h changes its sign when the two ends of the jump are
// exchanged, so that the jump back has the barrier Q - H and both rates are in
// the ratio of the weights of their states: detailed balance. Where a barrier of
// the two would be below kLeast, Q is raised to |H| + kLeast, which is the same
// number from both ends too.
//
// The rates at a site depend on the elements around it alone. An exchange with an
// atom of the host, the element of most atoms, changes no surroundings, so the
// rates of a site are kept until another atom moves within their range. Where the
// walk meets few it knows, it computes them all for a while. Kept or not, the
// rates are the same numbers, and so are the jumps.
//
// With basins, a step from a state with one jump that takes half of the rate or more
// leaves a set of states at once (jump_tree.h). The state behind the largest exit
// joins as long as that takes half of all escapes, up to kMostStates: the rule looks
// at the present state alone. Each state is made by its jump, so that what is around
// the vacancy there is known as in any step. The exit is drawn from the exact shares
// with the first random number of the step; the time is the mean in each state, given
// the exit, times the -ln(u) of the second, which keeps the means exact and makes a
// set of one state an ordinary step.

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <vector>

#include "core/parallel.h"
#include "monte_carlo/jump_tree.h"

namespace mdapy::monte_carlo {

inline constexpr std::uint64_t kVacancyStream = 14;  // of the random numbers
inline constexpr double kLeast = 0.02;               // eV, the lowest barrier
inline constexpr std::size_t kMostStates = 8;        // of a basin
inline constexpr double kShare = 0.5;  // of the escapes, for the state behind to join

using Site = std::array<std::int64_t, 3>;  // along the vectors of the cell

// The sites of a periodic box. Its vectors, in those of the cell, are the rows of
// an upper triangular matrix of whole numbers with a positive diagonal, as every
// box can be written; a site x then has one image with 0 <= x[c] < h[c][c].
class SiteBox {
public:
    explicit SiteBox(const std::array<Site, 3>& h);  // throws std::invalid_argument
    std::int64_t size() const { return h_[0][0] * h_[1][1] * h_[2][2]; }
    std::int64_t index(const Site& x) const { return (x[0] * h_[1][1] + x[1]) * h_[2][2] + x[2]; }
    Site at(std::int64_t index) const;
    void wrap(Site& x) const;
    // Whether all images of a site have a third number that is even, or all an odd one.
    bool keeps_parity() const { return (h_[0][2] | h_[1][2] | h_[2][2]) % 2 == 0; }
    // Whether all sites within reach of x along each vector are in the box as they are.
    bool inside(const Site& x, std::int64_t reach) const {
        return x[0] >= reach && x[1] >= reach && x[2] >= reach && x[0] + reach < h_[0][0] &&
               x[1] + reach < h_[1][1] && x[2] + reach < h_[2][2];
    }

private:
    std::array<Site, 3> h_;
};

// What a jump costs, for E elements, Z jumps and S sites near them.
struct JumpTable {
    std::int64_t elements = 0;
    std::span<const std::int32_t> offsets;  // 3 S, first the Z neighbors of the vacancy
    std::span<const std::int32_t> shells;   // S, the shell of each around the vacancy, 0 beyond
    std::span<const double> saddle;         // E Z S E, q in eV
    std::span<const double> half;           // E Z S E, h in eV
    std::span<const double> barriers;       // E Z, Q_a in eV
    std::span<const double> prefactors;     // E Z, nu_a in 1/s
    bool alternate = false;  // where the third number of a site is odd, all offsets are inverted
    std::int64_t jumps() const { return static_cast<std::int64_t>(saddle.size()) / (elements * sites() * elements); }
    std::int64_t sites() const { return static_cast<std::int64_t>(shells.size()); }
};

// What has been since the walk was made.
struct WalkSums {
    double time = 0.0;           // s, of this one vacancy in the box
    double matrix_time = 0.0;    // s, while only atoms of the host were in its shells
    double time_per_site = 0.0;  // s, the same, each step over the number of such sites then
    double raised = 0.0;         // jumps with a raised barrier
    std::int64_t computed = 0;   // times the rates were computed
};

class VacancyWalk {
public:
    // occupants: the element of each site by its index, any at the vacancy. first: the
    // jumps of this seed made before, from where the random numbers go on. Throws
    // std::invalid_argument where two sites near a jump are one in this box.
    VacancyWalk(const SiteBox& box, const JumpTable& table, double beta,
                std::span<const std::uint8_t> occupants, std::int64_t vacancy, std::uint8_t host,
                bool keep, bool basins, std::uint64_t seed, std::int64_t first);

    // Steps: each a jump, or with basins a stay in a set of states and the jump out.
    void run(std::int64_t steps, const Control& control);

    // The barriers of the Z jumps now, in eV, and those of the jumps back.
    void barriers(std::span<double> forward, std::span<double> back) const;
    // The elements of the atoms that may make them.
    std::vector<std::int64_t> neighbors() const;
    // The energy in eV of pairs[shell][a][b] between atoms and vacancy[shell][a] to it.
    double energy(std::span<const double> pairs, std::span<const double> vacancy) const;

    std::size_t jumps_from_a_site() const { return index_of(z_); }
    std::size_t shells() const { return index_of(std::ranges::max(shells_)); }
    const WalkSums& sums() const { return sums_; }
    std::int64_t matrix_sites() const { return matrix_sites_; }
    std::int64_t vacancy() const { return here_; }
    // Of each element; those within basins by their mean number.
    std::span<const double> jumps() const { return made_; }
    // The site an atom was at first, for the atom now at each, and by that first site
    // how far the atom has moved, in the vectors of the cell.
    std::span<const std::int32_t> origins() const { return origins_; }
    std::span<const std::int32_t> displacements() const { return moved_; }

private:
    // 1, or -1 where the offsets are inverted.
    std::int64_t sign(const Site& x) const { return alternate_ && (x[2] & 1) != 0 ? -1 : 1; }
    void around(const Site& x, std::int64_t here, std::span<std::int64_t> out) const;
    void energies(std::span<const std::int64_t> sites, std::span<double> q,
                  std::span<double> h) const;
    void rates(std::int64_t slot, std::span<const std::int64_t> sites);
    std::int64_t slot_of(bool keep);
    template <bool Keep>
    bool steps(std::int64_t count);  // whether keeping the rates pays
    std::uint8_t move(std::size_t jump, bool kept);
    void join(int parent, std::size_t jump, std::uint8_t element, std::int64_t slot);
    void walk_to(int node, bool keep);
    void leave_basin(std::int64_t slot, const std::uint64_t* words, bool keep);
    void other_moves(std::int64_t to, const Site& target, std::uint8_t element, bool kept);
    bool counts(std::int64_t site) const { return near_[index_of(site)] == 0 && occupants_[index_of(site)] == host_; }
    static std::size_t index_of(std::int64_t i) { return static_cast<std::size_t>(i); }

    SiteBox box_;
    std::int64_t elements_, z_, s_, reach_ = 0;
    std::vector<Site> offsets_;
    std::vector<std::int64_t> strides_;  // of the index, where nothing wraps
    std::vector<std::int32_t> shells_, close_;  // close: the sites with a shell
    std::vector<double> table_;  // E Z S E pairs (q, h), less those of the host there
    std::vector<double> base_;   // E Z pairs, of the host at every site
    std::vector<double> prefactors_;  // E Z
    bool alternate_;
    double beta_;
    std::uint8_t host_;
    std::vector<std::uint8_t> occupants_, near_;  // near: atoms not of the host in the shells
    std::vector<std::int32_t> origins_, moved_;
    std::vector<double> made_;
    std::int64_t here_, matrix_sites_ = 0;
    Site x_;
    std::uint64_t seed_;
    std::int64_t number_;
    bool keep_, basins_;
    std::int64_t plain_left_ = 0, asked_ = 0;  // asked: how often rates were needed
    WalkSums sums_;
    // the rates kept: of each site the number of its slot, -1 for none; of each slot the
    // rates summed up, and which jumps have a raised barrier. Slot 0 is the one of every
    // site with only the host around it, slot 1 the one used when nothing is kept
    std::vector<std::int32_t> slots_, free_;
    std::vector<double> summed_;
    std::vector<std::uint32_t> raised_;
    // with basins: of each slot the rates one by one, as the differences of the sums
    // lose those that are small beside the largest; and the set of the present step
    std::vector<double> single_;
    std::vector<std::size_t> reverse_;  // of each jump the one that undoes it
    struct State {
        bool matrix;
        std::int64_t matrix_sites;
        std::uint32_t raised;
        std::uint8_t element;  // of the atom that jumped
    };
    JumpTree tree_;
    std::vector<State> states_;
    int node_ = 0;  // where the vacancy is in the set
};

}  // namespace mdapy::monte_carlo
