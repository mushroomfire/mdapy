// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The sizes and the layouts of the edge block of the equivariant models, all
// known to the compiler.
//
// The rows of a block of degree l are its orders m = -l .. l. In the frame of
// an edge only the orders |m| <= M are kept, those of the Wigner matrices up
// to Md = min(M + 1, L): the generators of rotations couple m with m +- 1, so
// that these hold the derivative by the direction of the edge.
//
// Edge values (a chunk of E edges): one matrix per order m = 0 .. M, E columns
// for m = 0 and 2 E for the others, +m of an edge and then -m, each column the
// degrees l = m, m + 1, .. of its channels: before the maps to degree LI, of K
// channels, after them to L, of C. The map of an order is one product, without
// gaps.
//
// Features of the atoms: a block for each degree l, (atoms, 2 l + 1, C), one
// after the other, so that a map of a degree is one product too.
//
// Wigner matrices: the kept rows, degree after degree, row-major, the edges
// in groups of kGroup, the edge of the group the innermost index.

#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__HIP__)
#define MDAPY_BOTH __host__ __device__
#else
#define MDAPY_BOTH
#endif

namespace mdapy::cuda {

constexpr int kGroup = 4;

// L, M: the largest degree and order; C: the channels of the messages.
// Summed: the features of the two ends of an edge are two arrays (neighbor,
// centre) which are added, else those of one array side by side (2 C
// channels). OrderGains: a gain per (l, |m|) and channel, else per l and
// channel. Weights: the weights of a message, each for as many neighboring
// channels. LI: the largest degree of the features of the ends, those above
// zero, as before the first layer. Stored: the largest order of the Wigner
// matrices as stored, those of another shape of the same L, or -1.
template <int L_, int M_, int C_, bool Summed, bool OrderGains, int Weights, int LI_ = L_,
          int Stored = -1>
struct EdgeShape {
    static constexpr int L = L_, LI = LI_, M = M_, C = C_;
    static_assert(M <= LI && LI <= L, "the orders of the features");
    static constexpr int Mout = M < L ? M + 1 : L, Min = M < LI ? M + 1 : LI;
    static constexpr int Md = Stored < 0 ? Mout : Stored;
    static_assert(Md >= Mout, "the orders of the Wigner matrices");
    static constexpr bool summed = Summed, order_gains = OrderGains;
    static constexpr int K = Summed ? C : 2 * C;  // channels into the maps
    static constexpr int W = Weights;
    static_assert(W == C || (C / 4) % W == 0, "whole lanes for a weight");
    static constexpr int kLab = (L + 1) * (L + 1);  // rows of the features of an atom

    // The orders of degree l kept among those <= m.
    MDAPY_BOTH static constexpr int kept(int l, int m) { return l < m ? l : m; }
    // The rows of the edge values to degree most before those of order m >= 0.
    MDAPY_BOTH static constexpr int before(int most, int m) {
        int n = 0;
        for (int k = 0; k < m; ++k) n += (k ? 2 : 1) * (most - k + 1);
        return n;
    }
    static constexpr int kRowsIn = (LI + 1) * (LI + 1) - (LI - M) * (LI - M + 1);
    static constexpr int kRowsOut = (L + 1) * (L + 1) - (L - M) * (L - M + 1);

    // The place of (l, m) of edge e in the values of a chunk of edges.
    MDAPY_BOTH static constexpr std::int64_t place(int most, int channels, std::int64_t edges,
                                                   std::int64_t e, int l, int m) {
        const int a = m < 0 ? -m : m;
        const std::int64_t column = a ? 2 * e + (m < 0) : e;
        return channels * (before(most, a) * edges + column * (most - a + 1) + (l - a));
    }
    MDAPY_BOTH static constexpr std::int64_t place_in(std::int64_t edges, std::int64_t e, int l,
                                                      int m) {
        return place(LI, K, edges, e, l, m);
    }
    MDAPY_BOTH static constexpr std::int64_t place_out(std::int64_t edges, std::int64_t e, int l,
                                                       int m) {
        return place(L, C, edges, e, l, m);
    }
    // The place of row k = 0 .. 2 l of degree l of an atom in the features.
    MDAPY_BOTH static constexpr std::int64_t node(std::int64_t atoms, std::int64_t i, int l, int k) {
        return C * (l * l * atoms + i * (2 * l + 1) + k);
    }

    // The gains of an edge: rows, and the row of (l, m).
    MDAPY_BOTH static constexpr int gain_row(int l, int m) {
        if (!OrderGains) return l;
        const int a = m < 0 ? -m : m;
        int n = l - a;
        for (int k = 0; k < a; ++k) n += LI - k + 1;
        return n;
    }
    static constexpr int kGains =
        OrderGains ? (M + 1) * (LI + 1) - M * (M + 1) / 2 : LI + 1;

    // The numbers of the Wigner matrices of an edge before degree l.
    MDAPY_BOTH static constexpr int wigner_before(int l) {
        int n = 0;
        for (int k = 0; k < l; ++k) n += (2 * kept(k, Md) + 1) * (2 * k + 1);
        return n;
    }
    static constexpr int kWigner = [] {
        int n = 0;
        for (int k = 0; k <= L_; ++k) n += (2 * (k < Md ? k : Md) + 1) * (2 * k + 1);
        return n;
    }();
};

// Newton's root, for coefficients the compiler computes.
MDAPY_BOTH constexpr double constant_root(double x) {
    if (x <= 0) return 0;
    double r = x > 1 ? x : 1;
    for (int k = 0; k < 40; ++k) r = 0.5 * (r + x / r);
    return r;
}

// The generators G_x, G_y of the tilts of a frame, D -> (1 + q_x G_x + q_y
// G_y) D, in the real harmonics; both antisymmetric. With c = tilt(l, m),
// m >= 0:
//   G_x: (m, m+1) = c, (-m, -m-1) = c;  G_y: (m, -m-1) = c, (-m, m+1) = -c
// (at m = 0 the first of each), all others by the antisymmetry.
MDAPY_BOTH constexpr double tilt(int l, int m) {
    return 0.5 * constant_root((m == 0 ? 2.0 : 1.0) * (l - m) * (l + m + 1));
}

}  // namespace mdapy::cuda
