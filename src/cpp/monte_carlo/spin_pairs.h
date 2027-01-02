// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The moves of two classical spins at once that leave the total moment M along z,
// compiled by the host compiler, by nvcc and as HIP alike.
//
// The move. Spin i steps to a direction drawn uniformly from a cap about its own; spin
// j takes up what this changes of M across z, m_j e_j' = m_j e_j + m_i (e_i - e_i')
// across z, its component along z keeping its sign. No move where that is longer than
// j. It is taken with min(1, |e_jz| / |e_jz'| exp(-beta dE)).
//
// Why. Integrating delta(M_x) delta(M_y) exp(-beta E) over e_j, whose area is
// dx dy / |e_jz|, leaves a density of e_i over the sphere in proportion to
// exp(-beta E) / |e_jz|. A step in the cap is as likely as its reverse, and i, j and
// the sign are those of the reverse too: what is left is the ratio of Metropolis.
//
// What it samples. exp(-beta E) where M lies on the line of z. To hold the direction of
// M rather than its two components across z, each sample counts with the weight M_z^2,
// zero where M_z < 0: delta(M / |M| - z) = M_z^2 delta(M_x) delta(M_y). The weight is
// not in the moves (as in Asselin et al., Phys. Rev. B 82, 054415 (2010)) but in the
// averages, so that the moves depend on the two spins and their neighbors alone.
//
// Many at once. The places p of a pass, 0 to n - 1, pair with s - p modulo n, so that
// no spin is in two pairs. Pairs of one color have no bond between them. Those of two
// colors may: each then draws a number by its own and s alone, and only a pair whose
// number is above that of every pair it has a bond with moves. Two that both move have
// none between them, and which move does not depend on the spins.

#pragma once

#include "monte_carlo/spin_moves.h"

namespace mdapy::monte_carlo {

// The pairs of a pass: the spins of one color, or of two, one range after the other.
struct PairPass {
    std::int64_t first, count;    // of one color
    std::int64_t second, others;  // of the other; none for a pass in one color
    std::int64_t sum;             // s, 0 to n - 1
    std::uint64_t key;            // of the numbers of the pairs

    MDAPY_HOST_DEVICE std::int64_t places() const { return count + others; }
    // The pairs: places that add up to s, and those that add up to s + n.
    MDAPY_HOST_DEVICE std::int64_t low() const { return (sum + 1) / 2; }
    MDAPY_HOST_DEVICE std::int64_t pairs() const { return low() + (places() - 1 - sum) / 2; }
    MDAPY_HOST_DEVICE std::int64_t spin(std::int64_t place) const {
        return place < count ? first + place : second + place - count;
    }
    MDAPY_HOST_DEVICE void pair(std::int64_t k, std::int64_t* i, std::int64_t* j) const {
        const bool under = k < low();
        const std::int64_t p = under ? k : sum + 1 + k - low();
        *i = spin(p);
        *j = spin((under ? sum : sum + places()) - p);
    }
    // The pair of a spin, or -1 if it has none.
    MDAPY_HOST_DEVICE std::int64_t pair_of(std::int64_t i) const {
        std::int64_t p = -1;
        if (i >= first && i < first + count) {
            p = i - first;
        } else if (i >= second && i < second + others) {
            p = i - second + count;
        } else {
            return -1;
        }
        const bool under = p <= sum;
        const std::int64_t q = (under ? sum : sum + places()) - p;
        if (p == q) {
            return -1;
        }
        const std::int64_t less = p < q ? p : q;
        return under ? less : low() + less - sum - 1;
    }
    // The number of a pair: no two the same, as each step can be undone.
    MDAPY_HOST_DEVICE std::uint64_t number(std::int64_t k) const {
        std::uint64_t x = key + static_cast<std::uint64_t>(k) * 0x9e3779b97f4a7c15u;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9u;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebu;
        return x ^ (x >> 31);
    }
};

// The passes of a sweep: one in each color, then rounds in each of which every color
// meets another, if there is one. pass: from 0. What s and the colors are comes from
// the seed alone.
inline PairPass pair_pass(const std::int64_t* colors, std::int64_t count, std::uint64_t seed,
                          std::uint64_t sweep, std::int64_t pass) {
    const random::Block w =
        random::philox({{static_cast<std::uint64_t>(pass), sweep, 0, 2}}, seed, kSpinStream);
    const std::int64_t a = pass % count;
    PairPass out{colors[a], colors[a + 1] - colors[a], 0, 0, 0, w.v[1]};
    if (pass >= count) {
        const auto other = static_cast<std::uint64_t>(count - 1);
        const std::int64_t b = (a + 1 + static_cast<std::int64_t>(w.v[2] % other)) % count;
        out.second = colors[b];
        out.others = colors[b + 1] - colors[b];
    }
    out.sum = static_cast<std::int64_t>(w.v[0] % static_cast<std::uint64_t>(out.places()));
    return out;
}

inline std::int64_t pair_passes(std::int64_t colors, std::int64_t rounds) {
    return colors > 1 ? colors * (1 + rounds) : 1;
}

// Whether a pair with a bond to spin i, other than pair k itself, has a larger number.
MDAPY_HOST_DEVICE inline bool outbid(const SpinView& s, const PairPass& pass, std::int64_t k,
                                     std::uint64_t number, std::int64_t i) {
    const std::int64_t first = s.bonds.first(i), count = s.bonds.count(i);
    for (std::int64_t p = 0; p < count; ++p) {
        const std::int64_t rival = pass.pair_of(s.bonds.neighbors[first + p * s.bonds.stride]);
        if (rival >= 0 && rival != k && pass.number(rival) > number) {
            return true;
        }
    }
    return false;
}

// What a pass does to pair k: -1 if it waits, else whether it moves.
MDAPY_HOST_DEVICE inline int move_pair(const SpinView& s, const double* sizes, const PairPass& pass,
                                       std::int64_t k, double beta, double width,
                                       std::uint64_t seed, std::uint64_t sweep,
                                       std::uint64_t number, double* spins) {
    std::int64_t i = 0, j = 0;
    pass.pair(k, &i, &j);
    if (pass.others > 0) {
        const std::uint64_t own = pass.number(k);
        if (outbid(s, pass, k, own, i) || outbid(s, pass, k, own, j)) {
            return -1;
        }
    }
    const random::Block words = random::philox(
        {{static_cast<std::uint64_t>(s.ids[i]), sweep, number, 1}}, seed, kSpinStream);
    const std::uint64_t* w = words.v;
    if ((w[3] >> 63) != 0) {
        const std::int64_t swap = i;
        i = j;
        j = swap;
    }
    double *a = spins + 3 * i, *b = spins + 3 * j;
    double step[3], take[3], h[3];
    off_axis(a, width * random::open_uniform(w[0]), w[1], step);
    const double share = sizes[i] / sizes[j];
    take[0] = b[0] + share * (a[0] - step[0]);
    take[1] = b[1] + share * (a[1] - step[1]);
    const double left = 1.0 - take[0] * take[0] - take[1] * take[1];
    if (!(left > 0.0)) {
        return 0;
    }
    take[2] = b[2] < 0.0 ? -std::sqrt(left) : std::sqrt(left);
    // first i moves, and then j with i where it went
    spin_field(s.bonds, s.fields, spins, i, h);
    double gain = (step[0] - a[0]) * h[0] + (step[1] - a[1]) * h[1] + (step[2] - a[2]) * h[2];
    spin_field(s.bonds, s.fields, spins, j, h, i, step);
    gain += (take[0] - b[0]) * h[0] + (take[1] - b[1]) * h[1] + (take[2] - b[2]) * h[2];
    const double ratio = beta * gain + axis_ratio(s, i, beta, a, step) +
                         axis_ratio(s, j, beta, b, take) + std::log(std::fabs(b[2] / take[2]));
    if (!taken(ratio, w[2])) {
        return 0;
    }
    for (int x = 0; x < 3; ++x) {
        a[x] = step[x];
        b[x] = take[x];
    }
    return 1;
}

}  // namespace mdapy::monte_carlo
