// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The swaps of MIRAP on the device, as monte_carlo/mirap_swaps.h explains them:
// of each atom its moments and their norms before the normalization, the inputs
// of its first layer of neurons and its energies are kept, so that of the atoms
// around the two of a swap only their pairs with the two are computed again.
//
// Most of the time goes into the nets, and a batch has too few atoms for a
// product to be worth a block of threads for each swap. So a block takes a swap
// for its pairs and for its decision only, and between the two the atoms of all
// the swaps that hold what they claimed go through the readout and the net
// together, in buffers with the atoms fastest as those of the forces:
//   find: the atoms around the two, each once; whole those with a pair with the
//     two within its angular cutoff, before the swap or after it, short the
//     others, of which only the radial moments change;
//   terms: the moments and norms after the swap, the change of the repulsion;
//   readout: the features of the whole atoms, by teams of atoms (Team) or a
//     thread for each;
//   net: the first layer of the whole atoms, that of the short ones from the
//     change of the few features that do, the other layers of all;
//   decide: the energy, the decision and, when accepted, what is kept.
// The order of the atoms and of every sum is that of the pairs of the swap, so
// that no bit depends on the threads or on how the swaps are divided.
//
// In mixed precision the readout and the net are in single precision. All that a
// swap adds to what was there before is kept, and added, in double precision,
// so that rounding does not gather: the moments, the norms, the inputs of the
// first layer and the linear term. The energies are differences of the same
// numbers before and after, which add up to the last bit.

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include "calculators/mirap.h"
#include "cuda/mirap_terms.cuh"
#include "cuda/swap.cuh"
#include "cuda/tensor_products.cuh"
#include "cuda/vendor_products.cuh"

namespace mdapy::cuda {

namespace {

constexpr int kTeam = 512;  // threads of a swap

// What a swap reaches: its pairs, those of its first atom before those of its
// second, and among them the near ones, closer than the largest angular cutoff;
// and its atoms, the whole ones with the two. No pairs, -1, for a swap that did
// not hold what it claimed or whose atoms do not trade places.
struct Found {
    int pairs_a, pairs, nears_a, nears, wholes, shorts;
};

// A swap among those computed together: its index in the batch, its first places
// in the rooms of the pairs and of the near pairs, and the rows of its first
// whole atom and of its first short one.
struct Placed {
    int index;
    std::int64_t pairs, nears, wholes, shorts;
};

struct MirapView {
    Tables<double> m;
    int w0, w1, size, harmonics, first, few;
    // Kept of an atom, stride numbers: the radial moments (w0) and the angular
    // ones (size), before their normalization; the sums of the squared
    // envelopes that normalize them, from norms on; the inputs of the first
    // layer, from inputs on; and the energies of the net and of the linear term.
    int norms, inputs, stride;
    // the radial functions of a pair: 1, those of its distance alone, or 3, of
    // the pair in the row of the swap's atom, and in that of the other atom after
    // the swap and before
    int variants;
    double nearest;     // the largest angular cutoff
    const int* parts;   // (size), of an angular moment: its harmonic, whether its
                        // degree is odd (bit 7) and its channel (from bit 8 on)
    const int* few_of;  // (few), the features that change with the radial moments
    double* kept;               // (n, stride)
    int* owner;  // (n), the first pair of a swap that reaches the atom, else kNoOwner
    int* whole;  // (n), whether a swap changes the atom as a whole, else 0
    // the room of each swap of a batch, for pairs_most pairs
    int pairs_most;
    Found* found;
    std::int32_t* atoms;        // the other atom of a pair
    double4a* vectors;          // its unit vector and distance
    std::int32_t* near_of;      // its place among the near ones, else -1
    std::int32_t* whole_pairs;  // of a whole atom but the two its first pair
    std::int32_t* short_pairs;  // of a short one
};

// Numbers of the net, in its precision.
struct Numbers {
    double* wide;   // null in mixed precision
    float* narrow;  // else null
    __device__ double operator[](std::int64_t k) const { return wide != nullptr ? wide[k] : narrow[k]; }
    __device__ void put(std::int64_t k, double value) const {
        if (wide != nullptr) {
            wide[k] = value;
        } else {
            narrow[k] = static_cast<float>(value);
        }
    }
};
__host__ inline Numbers numbers(double* p) { return {p, nullptr}; }
__host__ inline Numbers numbers(float* p) { return {nullptr, p}; }

// The atoms whose energies are computed together: whole ones in the rows up to
// wholes, short ones from shorts to rows.
struct Group {
    std::int64_t pitch, wholes, shorts, rows;
    int moved;  // the atoms that a move changes, 2 of a swap or 1
    std::int32_t* species;  // (rows)
    std::int32_t* atoms;    // (rows)
    double* moments;        // (inputs, pitch), as kept
    Numbers input;          // (dim, pitch), of a short atom the changes of few
    Numbers neurons;        // (first, pitch), the inputs of the first layer
    double* sums;           // (first, pitch), those of the short atoms to keep
    double* energies;       // (2, pitch), of the net and of the linear term
    // of each swap, or of each atom when all is computed from the species
    const Placed* places;
    double* repulsion;
    // of each pair and of each near pair of the swaps
    std::int32_t* next;  // (pairs), the next pair of the same atom, else -1
    double* radial;      // (pairs, variants, basis), the functions times the envelope
    double* angular;     // (nears, variants, basis)
    double* scalar;      // (pairs, 2, w0), what the pair gives the atom of the swap,
                         // and by how much its share of the other changes
    double* channel;     // (nears, 2, w1)
    double* harmonic;    // (nears, harmonics)
};

// The readout and the net in their precision, and the numbers of the atoms at hand.
template <class Real>
struct Net {
    Tables<Real> m;
    const Real* few_weights;  // (few, first), the first layer from the few features
    Real* input;              // of Group
    Real* neurons;            // of Group
    Real* last;               // (width of the last layer, pitch)
    Real* work;               // of the readout by a thread for each atom
};

// The sums of the first layer of the short atoms: those of before in double
// precision and the change, for the next layer in single.
struct AddToKept {
    float* z;
    double* sums;
    std::int64_t pitch;
    struct Four {
        float* z;
        double* sums;
        std::int64_t pitch;
        int count;
        __device__ void operator()(const float (&s)[4], int c) const {
            double v[4];
            float out[4];
            get_four(sums + c * pitch, count, v);
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                v[x] += s[x];
                out[x] = static_cast<float>(v[x]);
            }
            put_four(sums + c * pitch, count, v);
            put_four(z + c * pitch, count, out);
        }
    };
    __device__ Four rows(std::int64_t i, int count) const { return {z + i, sums + i, pitch, count}; }
};

// The radial functions of a pair at distance r within its cutoff, times the
// envelope, whose place is the first, as the first function is 1.
template <int K>
__device__ inline void functions_of(const MirapView& m, const double* cutoffs, int pair, double r,
                                    double* out) {
    double dq, chi, slope, f[K];
    const double rc = cutoffs[pair], irc = 1.0 / rc;
    const double seen = effective(m.m.takeover, pair, r, dq);
    envelope(seen, rc, irc, chi, slope);
    chebyshev_t<K, false>(seen, rc, irc, f, static_cast<double*>(nullptr));
#pragma unroll
    for (int k = 0; k < K; ++k) {
        if (k < m.m.basis) out[k] = chi * f[k];
    }
}

// The sum over the functions g of their coefficients, step apart.
__device__ __forceinline__ double amplitude(const double* g, const double* c, int step, int count) {
    double sum = 0.0;
#pragma unroll 4
    for (int k = 0; k < count; ++k) sum += g[k] * c[k * step];
    return sum;
}

__device__ inline const double* radial_row(const MirapView& m, int pair, int c) {
    return m.m.coef_radial + static_cast<std::int64_t>(pair) * m.m.basis * m.w0 + c;
}

__device__ inline const double* angular_row(const MirapView& m, int pair, int c) {
    return m.m.cang + static_cast<std::int64_t>(pair) * m.m.cang_stride + c;
}

// Half of the repulsion of a pair, by the table of its first species.
__device__ inline double repulsion(const MirapView& m, int pair, double r) {
    double energy = 0.0;
    if (m.m.zbl != nullptr) zbl_half(m.m, pair, r, m.m.rc_angular[pair], &energy);
    return energy;
}

__device__ inline double normalizer(double sum) { return sqrt(sum + 0.25); }

// -- what is kept, from the species -------------------------------------------

// A radial moment of an atom, of those from atom first on, on each thread; the
// first writes the norm.
template <int K>
__global__ void mirap_keep_radial(SwapView v, MirapView m, Group g, std::int64_t first) {
    const std::int64_t thread = atom_index(), row = thread / m.w0, i = first + row;
    const int c = static_cast<int>(thread % m.w0);
    if (row >= g.wholes) return;
    const int si = v.species[i];
    const SwapRow pairs = row_of(v, i);
    double sum = 0.0, norm = 0.0;
    for (std::int64_t p = pairs.begin; p < pairs.end; ++p) {
        std::int32_t j;
        double d[3], r, f[K];
        if (!vector_at(v, pairs, p, j, d, r) || !felt(v, i, j)) continue;
        const int pair = si * m.m.types + v.species[j];
        functions_of<K>(m, m.m.rc_radial, pair, r, f);
        sum += amplitude(f, radial_row(m, pair, c), m.w0, m.m.basis);
        norm += f[0] * f[0];
    }
    const Column<double> moments = column(g.moments, g.pitch, row);
    moments[c] = sum;
    if (c == 0) {
        moments[m.norms] = norm;
        g.species[row] = si;
        g.atoms[row] = static_cast<std::int32_t>(i);
    }
}

// The angular moments of a channel of an atom on each thread; the first writes
// the norm and the repulsion.
template <int L, int K>
__global__ void mirap_keep_angular(SwapView v, MirapView m, Group g, std::int64_t first) {
    constexpr int kH = (L + 1) * (L + 1);
    const int channels = m.w1 > 0 ? m.w1 : 1;
    const std::int64_t thread = atom_index(), row = thread / channels, i = first + row;
    const int c = static_cast<int>(thread % channels);
    if (row >= g.wholes) return;
    const int si = v.species[i];
    const SwapRow pairs = row_of(v, i);
    double sums[kH], norm = 0.0, energy = 0.0;
#pragma unroll
    for (int h = 0; h < kH; ++h) sums[h] = 0.0;
    for (std::int64_t p = pairs.begin; p < pairs.end; ++p) {
        std::int32_t j;
        double d[3], r, f[K];
        if (!vector_at(v, pairs, p, j, d, r) || !(r < m.nearest) || !felt(v, i, j)) continue;
        const int pair = si * m.m.types + v.species[j];
        functions_of<K>(m, m.m.rc_angular, pair, r, f);
        norm += f[0] * f[0];
        if (c < m.w1) {
            const double a = amplitude(f, angular_row(m, pair, c), m.m.cang_pitch, m.m.basis);
            harmonics_t<L, false>(d[0] / r, d[1] / r, d[2] / r,
                                  [&](int h, double y, double, double, double) {
                                      sums[h] += a * y;
                                  });
        }
        if (c == 0) energy += repulsion(m, pair, r);
    }
    const Column<double> moments = column(g.moments, g.pitch, row);
    const Program<double>& p = m.m.p;
    for (int l = 1; l <= p.l_max; ++l) {
        if (c >= p.widths[l]) continue;
        for (int q = 0; q < 2 * l + 1; ++q) {
            moments[m.w0 + p.angular_offset[l] + q * p.widths[l] + c] = sums[l * l + q];
        }
    }
    if (c == 0) {
        moments[m.norms + 1] = norm;
        g.repulsion[row] = energy;
    }
}

// Number k of what is kept of an atom, from the row where it was computed.
__device__ inline double number_of(const MirapView& m, const Group& g, std::int64_t row, int k) {
    if (k < m.inputs) return g.moments[k * g.pitch + row];
    k -= m.inputs;
    if (k < m.first) {
        const std::int64_t at = k * g.pitch + row;
        return row < g.wholes ? g.neurons[at] : g.sums[at];
    }
    return g.energies[(k - m.first) * g.pitch + row];
}

__global__ void mirap_keep(MirapView m, Group g, double* energies) {
    const std::int64_t thread = atom_index(), row = thread / m.stride;
    const int k = static_cast<int>(thread % m.stride);
    if (row >= g.wholes) return;
    const std::int64_t i = g.atoms[row];
    m.kept[i * m.stride + k] = number_of(m, g, row, k);
    if (k == 0) {
        energies[i] = m.m.e_ref[g.species[row]] +
                      (g.energies[row] + g.energies[g.pitch + row]) + g.repulsion[row];
    }
}

// The number of pairs of each atom.
__global__ void mirap_count_pairs(SwapView v, double* counts) {
    const std::int64_t i = atom_index();
    if (i >= v.n) return;
    const SwapRow row = row_of(v, i);
    int count = 0;
    for (std::int64_t p = row.begin; p < row.end; ++p) {
        std::int32_t j;
        double r;
        count += pair_at(v, row, p, j, r);
    }
    counts[i] = count;
}

// -- the energies of the atoms at hand ----------------------------------------

// The scaled features of each whole atom from its moments.
template <class Real>
__global__ void mirap_swap_readout(MirapView m, Net<Real> net, Group g) {
    const std::int64_t row = atom_index();
    if (row >= g.wholes) return;
    const Program<Real>& p = net.m.p;
    const Column<double> moments = column(g.moments, g.pitch, row);
    const Column<Real> input = column(net.input, g.pitch, row);
    const Column<Real> a0 = column(net.work, g.pitch, row), x = a0 + m.w0, z = x + m.size;
    const Column<Real> inter = z + p.z_size;
    const double s0 = normalizer(moments[m.norms]), sa = normalizer(moments[m.norms + 1]);
    for (int c = 0; c < m.w0; ++c) a0[c] = static_cast<Real>(moments[c] / s0);
    for (int k = 0; k < m.size; ++k) x[k] = static_cast<Real>(moments[m.w0 + k] / sa);
    mix_forward(p, x, z, inter);
    features_forward(p, a0, z, inter, input);
    if (p.f_s0 >= 0) {
        input[p.f_s0] = static_cast<Real>(s0);
        input[p.f_sa] = static_cast<Real>(sa);
    }
    for (int f = 0; f < p.dim; ++f) input[f] = (input[f] - net.m.q_mean[f]) * net.m.q_inv_std[f];
}

// The same by teams of Lanes atoms.
template <class Real, int Width, int Lanes>
__global__ void __launch_bounds__(kTeamThreads, team_blocks<Real>(Width))
    mirap_swap_team(MirapView m, Net<Real> net, Group g, Team<Real> tm) {
    extern __shared__ __align__(16) unsigned char shared[];
    Real* v = reinterpret_cast<Real*>(shared + team_stream_bytes<Real, Lanes>());
    const int lane = static_cast<int>(threadIdx.x) % Lanes;
    const int warp = static_cast<int>(threadIdx.x) / Lanes;
    const TeamStream<Real> st = team_stream_of<Real, Lanes>(shared, warp);
    bool here = false;
    const std::int64_t row = team_atom<Lanes>(g.wholes, lane, here);
    const Program<Real>& p = net.m.p;
    const Column<double> moments = column(g.moments, g.pitch, row);
    const Column<Real> input = column(net.input, g.pitch, row);
    const double s0 = normalizer(moments[m.norms]), sa = normalizer(moments[m.norms + 1]);
    Real* vl = v + lane;
    const auto* vb = reinterpret_cast<const unsigned char*>(vl);
    const auto put = [&](int f, Real value) {
        if (here) input[f] = (value - net.m.q_mean[f]) * net.m.q_inv_std[f];
    };
    if (warp == 0) vl[tm.one * Lanes] = Real(1);
    for (int c = warp; c < p.scalars; c += team_warps<Lanes>()) {
        put(c, static_cast<Real>(moments[c] / s0));
    }
    if (warp == 0 && p.f_s0 >= 0) {
        put(p.f_s0, static_cast<Real>(s0));
        put(p.f_sa, static_cast<Real>(sa));
    }
    team_mix<Width, Lanes>(p, v, warp, lane, [&](int k) {
        return static_cast<Real>(moments[m.w0 + k] / sa);
    });
    team_products<Lanes>(tm, 0, vb, warp, lane, st,
                         [&](int k, Real s) { vl[(p.z_size + k) * Lanes] = s; });
    MDAPY_SYNC_BLOCK();
    team_products<Lanes>(tm, 1, vb, warp, lane, st, put);
}

// The energies of each atom from its last layer of neurons and its features: a
// batch has few atoms, so kParts threads share the terms of each.
constexpr int kParts = 8, kTopRows = kBlock / kParts;

template <class Real>
__global__ void mirap_swap_top(MirapView m, Net<Real> n, Group g) {
    __shared__ Real nets[kParts][kTopRows], linears[kParts][kTopRows];
    const int thread = static_cast<int>(threadIdx.x);
    const int at = thread % kTopRows, part = thread / kTopRows;
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x) * kTopRows + at;
    const bool whole = row < g.wholes, here = whole || (row >= g.shorts && row < g.rows);
    Real net = 0, linear = 0;
    if (here) {
        const int s = g.species[row], last = m.m.neurons[m.m.layers - 1];
        const Column<Real> z = column(n.last, g.pitch, row);
        const Real* w = n.m.w_out + s * last;
#pragma unroll 4
        for (int o = part; o < last; o += kParts) net += w[o] * silu(z[o]);
        if (n.m.linear != nullptr) {
            const Real* c = n.m.linear + s * m.m.net_inputs;
            const Column<Real> x = column(n.input, g.pitch, row);
            if (whole) {
#pragma unroll 4
                for (int q = part; q < m.m.p.dim; q += kParts) linear += c[q] * x[q];
            } else {
                for (int q = part; q < m.few; q += kParts) linear += c[m.few_of[q]] * x[q];
            }
        }
    }
    nets[part][at] = net;
    linears[part][at] = linear;
    MDAPY_SYNC_BLOCK();
    if (part != 0 || !here) return;
#pragma unroll
    for (int k = 1; k < kParts; ++k) {
        net += nets[k][at];
        linear += linears[k][at];
    }
    double sum = linear;
    if (!whole) sum += m.kept[(static_cast<std::int64_t>(g.atoms[row]) + 1) * m.stride - 1];
    g.energies[row] = net;
    g.energies[g.pitch + row] = sum;
}

// -- the swaps -----------------------------------------------------------------

// The room of a swap.
struct Room {
    std::int32_t *atoms, *near_of, *whole_pairs, *short_pairs;
    double4a* vectors;
};

__device__ inline Room room_of(const MirapView& m, int index) {
    const std::int64_t at = static_cast<std::int64_t>(index) * m.pairs_most;
    return Room{m.atoms + at, m.near_of + at, m.whole_pairs + at, m.short_pairs + at,
                m.vectors + at};
}

// Of the swaps of DeviceSwapEnergy::decide, or, for Single, of the changes of
// single atoms of DeviceSwapEnergy::single: these claim nothing, so that they find
// the first pair of an atom among their own.
template <bool Single>
__global__ void mirap_find(SwapView v, MirapView m, std::uint64_t round, bool claimed) {
    constexpr int kMoved = Single ? 1 : 2;
    __shared__ unsigned masks[kTeam / kLanes];
    __shared__ int lost;
    const int index = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x);
    const std::int32_t a = v.first[index], b = Single ? -1 : v.second[index];
    if (Single && a < 0) {
        if (t == 0) m.found[index].pairs = -1;
        return;
    }
    const SwapRow rows[2] = {row_of(v, a), row_of(v, Single ? a : b)};
    const Room room = room_of(m, index);
    if (t == 0) {
        lost = 0;
        m.found[index].pairs = -1;
    }
    MDAPY_SYNC_BLOCK();
    const Word mine = monte_carlo::claim_of(round, index);
    bool missed = !Single && claimed && (v.claims[a] != mine || v.claims[b] != mine);
    Found f{0, 0, 0, 0, kMoved, 0};
    for (int side = 0; side < kMoved; ++side) {
        for (std::int64_t from = rows[side].begin; from < rows[side].end; from += kTeam) {
            std::int32_t j = 0;
            double d[3] = {0.0, 0.0, 0.0}, r = 0.0;
            const bool inside =
                from + t < rows[side].end && vector_at(v, rows[side], from + t, j, d, r) &&
                (!Single || felt_by_changing(v, a, j));
            const bool near = inside && r < m.nearest;
            const int place = listed<kTeam>(inside, masks, f.pairs);
            const int near_place = listed<kTeam>(near, masks, f.nears);
            if (inside) {
                room.atoms[place] = j;
                room.vectors[place] = double4a{d[0] / r, d[1] / r, d[2] / r, r};
                room.near_of[place] = near ? near_place : -1;
                missed = missed || (!Single && claimed && v.claims[j] != mine);
            }
        }
        if (side == 0) {
            f.pairs_a = f.pairs;
            f.nears_a = f.nears;
        }
    }
    if (missed) lost = 1;
    together();
    if (lost != 0) return;
    const int kinds[2] = {v.species[a], Single ? v.second[index] : v.species[b]};
    if constexpr (!Single) {
        if (t == 0) ++v.kept[index];
        if (v.trade[kinds[0] * v.elements + kinds[1]] == 0) return;
    }

    // each atom by its first pair, in the order of these
    const auto around = [&](std::int32_t j) { return j != a && j != b; };
    const auto within = [&](int e) {
        const int at = v.species[room.atoms[e]] * m.m.types;
        const double r = room.vectors[e].w;
        return r < m.m.rc_angular[at + kinds[0]] || r < m.m.rc_angular[at + kinds[1]];
    };
    if constexpr (!Single) {
        for (int e = t; e < f.pairs; e += kTeam) {
            const std::int32_t j = room.atoms[e];
            if (!around(j)) continue;
            atomicMin(&m.owner[j], e);
            if (within(e)) atomicMax(&m.whole[j], 1);
        }
        together();
    }
    const auto owns_pair = [&](int e) {
        if constexpr (Single) {
            return first_of(room.atoms, e);
        } else {
            return m.owner[room.atoms[e]] == e;
        }
    };
    const auto is_whole = [&](int e) {
        if constexpr (Single) {
            for (int k = e; k < f.pairs; ++k) {
                if (room.atoms[k] == room.atoms[e] && within(k)) return true;
            }
            return false;
        } else {
            return m.whole[room.atoms[e]] != 0;
        }
    };
    for (int from = 0; from < f.pairs; from += kTeam) {
        const int e = from + t;
        const std::int32_t j = e < f.pairs ? room.atoms[e] : a;
        const bool owns = around(j) && owns_pair(e);
        const bool whole = owns && is_whole(e);
        const int place = listed<kTeam>(whole, masks, f.wholes);
        const int short_place = listed<kTeam>(owns && !whole, masks, f.shorts);
        if (whole) {
            room.whole_pairs[place - kMoved] = e;
        } else if (owns) {
            room.short_pairs[short_place] = e;
        }
    }
    if (t == 0) m.found[index] = f;
    if constexpr (!Single) {
        MDAPY_SYNC_BLOCK();
        for (int e = t; e < f.pairs; e += kTeam) {
            const std::int32_t j = room.atoms[e];
            m.owner[j] = kNoOwner;
            m.whole[j] = 0;
        }
    }
}

template <int L, int K>
__global__ void mirap_terms(SwapView v, MirapView m, Group g) {
    __shared__ double parts[kTeam];
    __shared__ int shared_atoms;
    const Placed at = g.places[blockIdx.x];
    const Found f = m.found[at.index];
    const Room room = room_of(m, at.index);
    const int t = static_cast<int>(threadIdx.x), types = m.m.types, basis = m.m.basis;
    const bool alone = g.moved == 1;
    const std::int32_t a = v.first[at.index], b = alone ? -1 : v.second[at.index];
    const int kinds[2] = {v.species[a], alone ? v.second[at.index] : v.species[b]};
    const auto around = [&](std::int32_t j) { return j != a && j != b; };
    const auto after_of = [&](std::int32_t j) {
        return j == a ? kinds[1] : j == b ? kinds[0] : v.species[j];
    };
    // the tables of a pair in the row of an atom of the swap after it, and in
    // that of the other atom after it and before
    const auto tables_of = [&](int e, int* pairs) {
        const std::int32_t j = room.atoms[e];
        const int side = e >= f.pairs_a ? 1 : 0, from = kinds[side], to = kinds[1 - side];
        pairs[0] = to * types + after_of(j);
        pairs[1] = v.species[j] * types + to;
        pairs[2] = v.species[j] * types + from;
    };
    double* radial = g.radial + at.pairs * m.variants * basis;
    double* angular = g.angular + at.nears * m.variants * basis;
    double* scalar = g.scalar + at.pairs * 2 * m.w0;
    double* channel = g.channel + at.nears * 2 * m.w1;
    double* harmonic = g.harmonic + at.nears * m.harmonics;
    std::int32_t* next = g.next + at.pairs;

    // the functions and the harmonics of the pairs, and the repulsion: a pair of
    // a with b, or of either with an image of itself, is in both rows or twice in
    // one, half of it each time
    if (t == 0) shared_atoms = 0;
    MDAPY_SYNC_BLOCK();
    double energy = 0.0;
    for (int e = t; e < f.pairs; e += kTeam) {
        const std::int32_t j = room.atoms[e];
        const double4a d = room.vectors[e];
        const int near = room.near_of[e];
        int pairs[3];
        tables_of(e, pairs);
        for (int k = 0; k < (around(j) ? m.variants : 1); ++k) {
            functions_of<K>(m, m.m.rc_radial, pairs[k], d.w,
                            radial + (e * m.variants + k) * basis);
            if (near < 0) continue;
            functions_of<K>(m, m.m.rc_angular, pairs[k], d.w,
                            angular + (near * m.variants + k) * basis);
        }
        if (near >= 0) {
            harmonics_t<L, false>(d.x, d.y, d.z, [&](int h, double y, double, double, double) {
                if (h < m.harmonics) harmonic[near * m.harmonics + h] = y;
            });
            if (m.m.zbl != nullptr) {
                const int side = e >= f.pairs_a ? 1 : 0;
                energy += repulsion(m, pairs[0], d.w) -
                          repulsion(m, kinds[side] * types + v.species[j], d.w);
                if (around(j)) {
                    energy += repulsion(m, pairs[1], d.w) - repulsion(m, pairs[2], d.w);
                }
            }
        }
        next[e] = around(j) ? next_of(room.atoms, e, f.pairs) : -1;
        if (next[e] >= 0) shared_atoms = 1;
    }
    energy = block_sum<kTeam>(parts, energy);
    if (t == 0) g.repulsion[blockIdx.x] = energy;
    together();
    const bool several = shared_atoms != 0;
    const auto after = [&](int e) { return several ? next[e] : -1; };

    // the shares of the pairs in the moments, but for the harmonics
    const auto share = [&](const double* functions, auto&& table, int step, const int* pairs,
                           bool there, double* out, int width) {
        const double* own = table(pairs[0]);
        out[0] = amplitude(functions, own, step, basis);
        if (!there) return;
        const double *now = table(pairs[1]), *then = table(pairs[2]);
        double change = 0.0;
        if (m.variants == 1) {
#pragma unroll 4
            for (int k = 0; k < basis; ++k) {
                change += functions[k] * (now[k * step] - then[k * step]);
            }
        } else {
            change = amplitude(functions + basis, now, step, basis) -
                     amplitude(functions + 2 * basis, then, step, basis);
        }
        out[width] = change;
    };
    for (int task = t; task < f.pairs * m.w0; task += kTeam) {
        const int e = task / m.w0, c = task % m.w0;
        int pairs[3];
        tables_of(e, pairs);
        share(radial + e * m.variants * basis,
              [&](int pair) { return radial_row(m, pair, c); }, m.w0, pairs,
              around(room.atoms[e]), scalar + e * 2 * m.w0 + c, m.w0);
    }
    if (m.w1 > 0) {
        for (int task = t; task < f.pairs * m.w1; task += kTeam) {
            const int e = task / m.w1, c = task % m.w1, near = room.near_of[e];
            if (near < 0) continue;
            int pairs[3];
            tables_of(e, pairs);
            share(angular + near * m.variants * basis,
                  [&](int pair) { return angular_row(m, pair, c); }, m.m.cang_pitch, pairs,
                  around(room.atoms[e]), channel + near * 2 * m.w1 + c, m.w1);
        }
    }
    together();

    // the atoms, those of the swap first; their norms
    const int slots = f.wholes + f.shorts;
    const auto pair_of = [&](int slot) {
        return slot < f.wholes ? room.whole_pairs[slot - g.moved] : room.short_pairs[slot - f.wholes];
    };
    const auto atom_of = [&](int slot) {
        return slot < g.moved ? (slot == 0 ? a : b) : room.atoms[pair_of(slot)];
    };
    const auto row_at = [&](int slot) {
        return slot < f.wholes ? at.wholes + slot : at.shorts + (slot - f.wholes);
    };
    const auto kept_of = [&](int slot) {
        return m.kept + static_cast<std::int64_t>(atom_of(slot)) * m.stride;
    };
    const auto square = [](double x) { return x * x; };
    for (int slot = t; slot < slots; slot += kTeam) {
        const std::int64_t row = row_at(slot);
        const Column<double> moments = column(g.moments, g.pitch, row);
        g.atoms[row] = atom_of(slot);
        g.species[row] = slot < g.moved ? kinds[1 - slot] : v.species[atom_of(slot)];
        double norm = 0.0, near_norm = 0.0;
        if (slot < g.moved) {
            const int end = slot == 0 ? f.pairs_a : f.pairs;
            for (int e = slot == 0 ? 0 : f.pairs_a; e < end; ++e) {
                norm += square(radial[e * m.variants * basis]);
            }
            const int near_end = slot == 0 ? f.nears_a : f.nears;
            for (int e = slot == 0 ? 0 : f.nears_a; e < near_end; ++e) {
                near_norm += square(angular[e * m.variants * basis]);
            }
        } else {
            const double* kept = kept_of(slot);
            norm = kept[m.norms];
            near_norm = kept[m.norms + 1];
            if (m.variants > 1) {
                for (int e = pair_of(slot); e >= 0; e = after(e)) {
                    const double* now = radial + (e * m.variants + 1) * basis;
                    norm += square(now[0]) - square(now[basis]);
                    const int near = room.near_of[e];
                    if (near < 0) continue;
                    now = angular + (near * m.variants + 1) * basis;
                    near_norm += square(now[0]) - square(now[basis]);
                }
            }
        }
        moments[m.norms] = norm;
        if (slot < f.wholes) moments[m.norms + 1] = near_norm;
    }
    together();

    // the radial moments, and of the short atoms the changes of their features
    for (int task = t; task < slots * m.w0; task += kTeam) {
        const int slot = task / m.w0, c = task % m.w0;
        const std::int64_t row = row_at(slot);
        double sum = 0.0;
        if (slot < g.moved) {
            const int end = slot == 0 ? f.pairs_a : f.pairs;
#pragma unroll 8
            for (int e = slot == 0 ? 0 : f.pairs_a; e < end; ++e) sum += scalar[e * 2 * m.w0 + c];
        } else {
            for (int e = pair_of(slot); e >= 0; e = after(e)) {
                sum += scalar[(e * 2 + 1) * m.w0 + c];
            }
            sum += kept_of(slot)[c];
        }
        g.moments[c * g.pitch + row] = sum;
        if (slot >= f.wholes && c < m.m.p.scalars) {
            const double* kept = kept_of(slot);
            const double now = normalizer(g.moments[m.norms * g.pitch + row]);
            g.input.put(c * g.pitch + row,
                        (sum / now - kept[c] / normalizer(kept[m.norms])) * m.m.q_inv_std[c]);
        }
    }
    if (m.few > m.m.p.scalars) {
        for (int slot = f.wholes + t; slot < slots; slot += kTeam) {
            const std::int64_t row = row_at(slot);
            const double change = normalizer(g.moments[m.norms * g.pitch + row]) -
                                  normalizer(kept_of(slot)[m.norms]);
            g.input.put(m.m.p.scalars * g.pitch + row, change * m.m.q_inv_std[m.m.p.f_s0]);
        }
    }
    // the inputs of the first layer of the short atoms before the swap
    for (int task = t; task < f.shorts * m.first; task += kTeam) {
        const int slot = f.wholes + task / m.first, o = task % m.first;
        g.sums[o * g.pitch + row_at(slot)] = kept_of(slot)[m.inputs + o];
    }

    // the angular moments of the whole atoms
    for (int task = t; task < f.wholes * m.size; task += kTeam) {
        const int slot = task / m.size, x = task % m.size, part = m.parts[x];
        const int h = part & 0x7f, c = part >> 8;
        double sum = 0.0;
        if (slot < g.moved) {
            const int end = slot == 0 ? f.nears_a : f.nears;
#pragma unroll 8
            for (int e = slot == 0 ? 0 : f.nears_a; e < end; ++e) {
                sum += channel[e * 2 * m.w1 + c] * harmonic[e * m.harmonics + h];
            }
        } else {
            for (int e = pair_of(slot); e >= 0; e = after(e)) {
                const int near = room.near_of[e];
                if (near < 0) continue;
                sum += channel[(near * 2 + 1) * m.w1 + c] * harmonic[near * m.harmonics + h];
            }
            // the vectors from the atom around to those of the swap
            if ((part & 0x80) != 0) sum = -sum;
            sum += kept_of(slot)[m.w0 + x];
        }
        g.moments[(m.w0 + x) * g.pitch + row_at(slot)] = sum;
    }
}

// What is kept after a swap, or a change of a single atom, from the rows of its
// atoms.
__device__ __forceinline__ void keep_rows(const MirapView& m, const Group& g, const Placed& at,
                                          const Found& f) {
    const int t = static_cast<int>(threadIdx.x);
    const auto put = [&](std::int64_t row, int k) {
        m.kept[static_cast<std::int64_t>(g.atoms[row]) * m.stride + k] = number_of(m, g, row, k);
    };
    for (int task = t; task < f.wholes * m.stride; task += kTeam) {
        put(at.wholes + task / m.stride, task % m.stride);
    }
    // the radial moments, their norm, the inputs and the energies
    const int count = m.w0 + 1 + m.stride - m.inputs;
    for (int task = t; task < f.shorts * count; task += kTeam) {
        const int q = task % count;
        put(at.shorts + task / count, q < m.w0    ? q
                                      : q == m.w0 ? m.norms
                                                  : m.inputs + (q - m.w0 - 1));
    }
}

// The same of the changes of single atoms made.
__global__ void mirap_keep_changes(MirapView m, Group g, const std::uint8_t* made) {
    const Placed at = g.places[blockIdx.x];
    if (made[at.index] != 0) keep_rows(m, g, at, m.found[at.index]);
}

__global__ void mirap_decide(SwapView v, MirapView m, Group g, double beta) {
    __shared__ double parts[kTeam];
    const int t = static_cast<int>(threadIdx.x);
    const Placed at = g.places[blockIdx.x];
    const Found f = m.found[at.index];
    const auto row_at = [&](int slot) {
        return slot < f.wholes ? at.wholes + slot : at.shorts + (slot - f.wholes);
    };
    const auto kept_at = [&](std::int64_t row) {
        return m.kept + static_cast<std::int64_t>(g.atoms[row]) * m.stride;
    };
    // the reference energies of the elements of two that swap add up to the same
    double energy = t == 0 ? g.repulsion[blockIdx.x] : 0.0;
    for (int slot = t; slot < f.wholes + f.shorts; slot += kTeam) {
        const std::int64_t row = row_at(slot);
        const double* before = kept_at(row) + (m.stride - 2);
        energy += (g.energies[row] - before[0]) + (g.energies[g.pitch + row] - before[1]);
    }
    energy = block_sum<kTeam>(parts, energy);
    if (g.moved == 1) {
        if (t == 0) {
            v.changes[at.index] = energy + (m.m.e_ref[v.second[at.index]] -
                                            m.m.e_ref[v.species[v.first[at.index]]]);
        }
        return;
    }
    const bool accept = accepts(v, at.index, beta, energy);
    if (accept) keep_rows(m, g, at, f);
    MDAPY_SYNC_BLOCK();
    if (t == 0) settle(v, at.index, accept, energy);
}

template <class Real>
class MirapSwaps final : public DeviceSwapEnergy {
public:
    MirapSwaps(const MirapModel& model, std::int64_t at_once, int team)
        : model_(model), at_once_(std::max<std::int64_t>(at_once, 1)) {
        if (!model.messages.empty() || model.equivariant.channels > 0 ||
            model.spin.features > 0) {
            throw std::invalid_argument(
                "swaps need a MIRAP model without message layers and magnetic moments");
        }
        if (model.basis > kMaxBasis) {
            throw std::invalid_argument("MIRAP on the device takes at most " +
                                        std::to_string(kMaxBasis) + " radial functions, not " +
                                        std::to_string(model.basis));
        }
        MirapView& m = view_;
        describe(model, geometric(model), m.m, packed_);
        packed_.add(&m.m.e_ref, model.e_ref);
        m.w0 = model.widths[0];
        m.w1 = model.l_max >= 1 ? model.widths[1] : 0;
        m.size = model.angular_size;
        m.harmonics = (model.l_max + 1) * (model.l_max + 1);
        m.first = model.neurons[0];
        m.norms = m.w0 + m.size;
        m.inputs = m.norms + 2;
        m.stride = m.inputs + m.first + 2;
        m.variants = !model.per_type_cutoff && model.takeover.empty() ? 1 : 3;
        m.nearest = model.rc_angular;
        std::vector<int> parts(static_cast<std::size_t>(m.size)), few;
        for (int l = 1; l <= model.l_max; ++l) {
            for (int q = 0; q < 2 * l + 1; ++q) {
                for (int c = 0; c < model.widths[l]; ++c) {
                    const int x = model.angular_offset[l] + q * model.widths[l] + c;
                    parts[static_cast<std::size_t>(x)] = (l * l + q) | (l % 2) << 7 | c << 8;
                }
            }
        }
        for (int f = 0; f < model.scalars; ++f) few.push_back(f);
        if (model.f_s0 >= 0) few.push_back(model.f_s0);
        m.few = static_cast<int>(few.size());
        std::vector<double> weights;
        for (const int f : few) {
            const auto row = model.weights[0].begin() + static_cast<std::ptrdiff_t>(f) * m.first;
            weights.insert(weights.end(), row, row + m.first);
        }
        packed_.add(&m.parts, parts);
        packed_.add(&m.few_of, few);
        packed_.upload();
        describe(model, geometric(model), net_.m, packed_net_);
        packed_net_.add(&net_.few_weights, weights);
        packed_net_.upload();
        plan_team(team);
    }

    bool directions() const override { return true; }

    void start(const SwapView& v, double* room) override {
        const auto n = static_cast<std::size_t>(v.n);
        kept_.resize(n * static_cast<std::size_t>(view_.stride));
        view_.kept = kept_.data();
        owner_.resize(n);
        MDAPY_CUDA(cudaMemset(owner_.data(), kNoOwner & 0xff, n * sizeof(int)));
        view_.owner = owner_.data();
        whole_.resize(n);
        whole_.zero();
        view_.whole = whole_.data();
        mirap_count_pairs<<<blocks(v.n), kBlock>>>(v, room);
        MDAPY_LAUNCHED();
        pairs_most_ = std::max(1, 2 * static_cast<int>(largest(room, v.n)));
        swaps_ = 0;
    }

    void refresh(const SwapView& v, double* energies) override {
        const MirapView m = view_;
        for (std::int64_t first = 0; first < v.n; first += at_once_) {
            const std::int64_t count = std::min(at_once_, v.n - first);
            Group g = group(count, 0);
            g.repulsion = resized(repulsion_, count);
            with_bounds(model_.l_max, model_.basis, [&](auto degree, auto basis) {
                constexpr int L = decltype(degree)::value, K = decltype(basis)::value;
                mirap_keep_radial<K><<<blocks(count * m.w0), kBlock>>>(v, m, g, first);
                MDAPY_LAUNCHED();
                mirap_keep_angular<L, K>
                    <<<blocks(count * std::max(m.w1, 1)), kBlock>>>(v, m, g, first);
                MDAPY_LAUNCHED();
            });
            evaluate(g);
            mirap_keep<<<blocks(count * m.stride), kBlock>>>(m, g, energies);
            MDAPY_LAUNCHED();
        }
    }

    void decide(const SwapView& v, unsigned swaps, double beta, std::uint64_t round,
                bool claimed) override {
        make_room(swaps, 2);
        mirap_find<false><<<swaps, kTeam>>>(v, view_, round, claimed);
        MDAPY_LAUNCHED();
        compute_all(v, swaps, 2, beta, {});
    }

    void single(const SwapView& v, unsigned count, const Decisions& decided) override {
        make_room(count, 1);
        mirap_find<true><<<count, kTeam>>>(v, view_, 0, false);
        MDAPY_LAUNCHED();
        compute_all(v, count, 1, 0.0, decided);
    }

private:
    // The moves found, each of so many atoms, some at a time.
    void compute_all(const SwapView& v, unsigned swaps, int moved, double beta,
                     const Decisions& decided) {
        found_.download(host_.data(), swaps);
        for (unsigned index = 0; index < swaps;) {
            Placed all{};
            places_.clear();
            for (; index < swaps; ++index) {
                const Found& f = host_[index];
                if (f.pairs < 0) continue;
                if (!places_.empty() &&
                    all.wholes + all.shorts + f.wholes + f.shorts > at_once_) {
                    break;
                }
                all.index = static_cast<int>(index);
                places_.push_back(all);
                all.pairs += f.pairs;
                all.nears += f.nears;
                all.wholes += f.wholes;
                all.shorts += f.shorts;
            }
            if (places_.empty()) return;
            compute(v, all, moved, beta, decided);
        }
    }

    template <class T>
    static T* resized(Buffer<T>& buffer, std::int64_t size) {
        buffer.resize(static_cast<std::size_t>(size));
        return buffer.data();
    }

    // The shape of the teams of the readout, of as many atoms as fit, up to most.
    void plan_team(int most) {
        const std::size_t room = shared_room().most;
        each_team<Real>([&](auto lanes) {
            constexpr int Lanes = decltype(lanes)::value;
            if (most >= Lanes) team_readout<Real, Lanes>(model_, true, room, room, team_);
            return team_.ok;
        });
        if (!team_.ok) return;
        with_team<Real>(team_, [&](auto shape, auto lanes) {
            using Shape = decltype(shape);
            constexpr int Lanes = decltype(lanes)::value;
            allow_shared(mirap_swap_team<Real, Shape::width, Lanes>, team_.forward_bytes);
        });
    }

    // For so many swaps, or changes of so many atoms each, 2 or 1, which reach
    // half the pairs.
    void make_room(unsigned swaps, int moved) {
        if (swaps == swaps_ && moved == moved_) return;
        MirapView& m = view_;
        m.pairs_most = std::max(1, pairs_most_ * moved / 2);
        const std::int64_t pairs = static_cast<std::int64_t>(swaps) * m.pairs_most;
        m.found = resized(found_, swaps);
        m.atoms = resized(pair_atoms_, pairs);
        m.vectors = resized(vectors_, pairs);
        m.near_of = resized(near_of_, pairs);
        m.whole_pairs = resized(whole_pairs_, pairs);
        m.short_pairs = resized(short_pairs_, pairs);
        host_.resize(swaps);
        swaps_ = swaps;
        moved_ = moved;
    }

    // The buffers of so many atoms, the rows of the short ones from a multiple of
    // four on, as the products take them.
    Group group(std::int64_t wholes, std::int64_t shorts) {
        const MirapView& m = view_;
        Group g{};
        g.wholes = wholes;
        g.shorts = shorts == 0 ? wholes : product_pitch(wholes);
        g.rows = g.shorts + shorts;
        g.pitch = product_pitch(g.rows);
        std::int64_t neurons = 0;
        for (int k = 0; k < model_.layers; ++k) neurons += model_.neurons[k];
        g.species = resized(species_, g.pitch);
        species_.zero();  // the rows between the two kinds go through the net too
        g.atoms = resized(atoms_, g.pitch);
        g.moments = resized(moments_, m.inputs * g.pitch);
        net_.input = resized(input_, std::max(model_.dim, m.few) * g.pitch);
        net_.neurons = resized(neurons_, neurons * g.pitch);
        net_.last = net_.neurons + (neurons - model_.neurons[model_.layers - 1]) * g.pitch;
        g.input = numbers(net_.input);
        g.neurons = numbers(net_.neurons);
        if constexpr (std::is_same_v<Real, double>) {
            g.sums = net_.neurons;
        } else {
            // of the short atoms alone, from row g.shorts on
            g.sums = resized(sums_, m.first * g.pitch);
        }
        g.energies = resized(energies_, 2 * g.pitch);
        if (!team_.ok) {
            const std::int64_t work = m.w0 + m.size + model_.z_size + model_.inter_size;
            net_.work = resized(work_, work * g.pitch);
        }
        return g;
    }

    void readout(const Group& g) {
        if (team_.ok) {
            with_team<Real>(team_, [&](auto shape, auto lanes) {
                using Shape = decltype(shape);
                constexpr int Lanes = decltype(lanes)::value;
                launch_team<Shape::width, Lanes>(g);
            });
            return;
        }
        mirap_swap_readout<Real><<<blocks(g.wholes), kBlock>>>(view_, net_, g);
        MDAPY_LAUNCHED();
    }

    template <int Width, int Lanes>
    void launch_team(const Group& g) {
        const auto teams = static_cast<unsigned>((g.wholes + Lanes - 1) / Lanes);
        mirap_swap_team<Real, Width, Lanes>
            <<<teams, kTeamThreads, team_.forward_bytes>>>(view_, net_, g, team_.view);
        MDAPY_LAUNCHED();
    }

    // The products, whole and not in slices, whose number depends on the rows.
    template <class Load, class Store>
    void product(std::int64_t rows, std::int64_t pitch, int columns, int depth, const Real* a,
                 const Real* b, Load load, Store store) {
#if defined(MDAPY_GPU_HIP)
        if (library_) {
            // the same bits however the swaps are divided into batches
            constexpr std::int64_t kBlockRows = 2048;
            vendor_product(*library_, rows, pitch, columns, depth, a, b, load, store, parts_,
                           kBlockRows);
            return;
        }
#else
        if constexpr (std::is_same_v<Real, float>) {
            if (tensor_products()) {
                const float* from = a;
                if constexpr (std::is_same_v<Load, Activated>) {
                    from = resized(activations_, depth * pitch);
                    mirap_activate<<<blocks((rows + 3) / 4 * depth), kBlock>>>(
                        rows, pitch, depth, a, activations_.data());
                    MDAPY_LAUNCHED();
                }
                tensor_product(rows, pitch, columns, depth, from, b, store, nullptr);
                return;
            }
        }
#endif
        cuda::product(rows, pitch, columns, depth, a, b, load, store);
    }

    // The readout of the whole atoms, the net and the energies of all.
    void evaluate(const Group& g) {
        const MirapView& m = view_;
        const std::int64_t rows = g.rows, pitch = g.pitch, shorts = rows - g.shorts;
        readout(g);
        const Tables<Real>& t = net_.m;
        product(g.wholes, pitch, m.first, model_.dim, net_.input, t.weights[0], Unchanged{},
                AddBias<Real>{net_.neurons, t.biases[0], g.species, pitch, m.first, true});
        Real* first = net_.neurons + g.shorts;
        const auto from_few = [&](auto store) {
            product(shorts, pitch, m.first, m.few, net_.input + g.shorts, net_.few_weights,
                    Unchanged{}, store);
        };
        if constexpr (std::is_same_v<Real, double>) {
            from_few(AddTo<double>{first, first, pitch});
        } else {
            from_few(AddToKept{first, g.sums + g.shorts, pitch});
        }
        Real* z = net_.neurons;
        for (int k = 1; k < model_.layers; ++k) {
            Real* above = z + model_.neurons[k - 1] * pitch;
            product(rows, pitch, model_.neurons[k], model_.neurons[k - 1], z, t.weights[k],
                    Activated{},
                    AddBias<Real>{above, t.biases[k], g.species, pitch, model_.neurons[k],
                                    false});
            z = above;
        }
        mirap_swap_top<Real><<<blocks(rows * kParts), kBlock>>>(m, net_, g);
        MDAPY_LAUNCHED();
    }

    // The moves at places_, all so many pairs and atoms.
    void compute(const SwapView& v, const Placed& all, int moved, double beta,
                 const Decisions& decided) {
        const MirapView& m = view_;
        Group g = group(all.wholes, all.shorts);
        g.moved = moved;
        for (Placed& place : places_) place.shorts += g.shorts;
        device_places_.upload(places_.data(), places_.size());
        g.places = device_places_.data();
        g.repulsion = resized(repulsion_, static_cast<std::int64_t>(places_.size()));
        const std::int64_t functions = m.variants * m.m.basis;
        g.next = resized(next_, all.pairs);
        g.radial = resized(radial_, all.pairs * functions);
        g.angular = resized(angular_, all.nears * functions);
        g.scalar = resized(scalar_, all.pairs * 2 * m.w0);
        g.channel = resized(channel_, all.nears * 2 * m.w1);
        g.harmonic = resized(harmonic_, all.nears * m.harmonics);
        const auto swaps = static_cast<unsigned>(places_.size());
        with_bounds(model_.l_max, model_.basis, [&](auto degree, auto basis) {
            mirap_terms<decltype(degree)::value, decltype(basis)::value><<<swaps, kTeam>>>(v, m, g);
        });
        MDAPY_LAUNCHED();
        evaluate(g);
        mirap_decide<<<swaps, kTeam>>>(v, m, g, beta);
        MDAPY_LAUNCHED();
        if (!decided) return;
        if (const std::uint8_t* made =
                decided(static_cast<unsigned>(places_.front().index),
                        static_cast<unsigned>(places_.back().index) + 1)) {
            mirap_keep_changes<<<swaps, kTeam>>>(m, g, made);
            MDAPY_LAUNCHED();
        }
    }

    MirapModel model_;
    std::int64_t at_once_;
    MirapView view_{};
    Packed<double> packed_;
    Net<Real> net_{};
    Packed<Real> packed_net_;
    TeamReadout<Real> team_;
    unsigned swaps_ = 0;  // that the room is for
    int moved_ = 2;
    int pairs_most_ = 1;  // of two atoms
    std::vector<Found> host_;
    std::vector<Placed> places_;
    Buffer<double> kept_;
#if defined(MDAPY_GPU_HIP)
    Buffer<Real> parts_;  // of the products
    std::unique_ptr<BlasLibrary> library_ = find_product_library();
#endif
    Buffer<int> owner_, whole_;
    Buffer<Found> found_;
    Buffer<Placed> device_places_;
    Buffer<double4a> vectors_;
    Buffer<std::int32_t> pair_atoms_, near_of_, whole_pairs_, short_pairs_, next_, species_, atoms_;
    Buffer<Real> input_, neurons_, work_, activations_;
    Buffer<double> moments_, sums_, energies_, repulsion_, radial_, angular_, scalar_, channel_,
        harmonic_;
};

}  // namespace

std::unique_ptr<DeviceSwapEnergy> make_mirap_swaps(const calculators::MirapModel& model,
                                                   Precision precision, std::int64_t at_once,
                                                   int team) {
    if (precision == Precision::Mixed) {
        return std::make_unique<MirapSwaps<float>>(model, at_once, team);
    }
    return std::make_unique<MirapSwaps<double>>(model, at_once, team);
}

}  // namespace mdapy::cuda
