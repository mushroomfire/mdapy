// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The descriptor of MIRAP on the device (cuda/mirap.cu): the sums of the local
// descriptor of each atom and its pairs packed, those of the ghosts, and the
// count of the pairs that sets the places.
// Here the kernels and the functions that launch them, compiled in single
// precision by mirap_descriptor.cu and in double by mirap_descriptor_double.cu, side by side.

#pragma once

#include <cstdint>
#include <type_traits>
#include <utility>

#include "cuda/mirap_detail.cuh"

namespace mdapy::cuda {

namespace {

// The channels of the angular sums a pass of the descriptor holds.
template <class Real, int L>
constexpr int channel_block() {
    return (L <= 4 ? 4 : 2) / (sizeof(Real) == 8 ? 2 : 1);
}

// Degree LP from lp (1 <= lp <= L) for f as std::integral_constant.
template <int L, class F>
__device__ __forceinline__ void with_degree(int lp, F&& f) {
    if constexpr (L > 1) {
        if (lp < L) {
            with_degree<L - 1>(lp, f);
            return;
        }
    }
    f(std::integral_constant<int, L>{});
}

// The channels of a pass of the angular sums of degrees up to LP, at most: as
// many sums as the registers of a thread hold.
template <class Real, int LP>
constexpr int moment_channels() {
    return (LP >= 5 ? 2 : (LP >= 3 ? 4 : (LP == 2 ? 8 : 16))) / (sizeof(Real) == 8 ? 2 : 1);
}

// The channels of a pass from cb for f as std::integral_constant: C, halved
// down to CMin until the pass begins at a multiple of C, its pieces aligned,
// and ends within the row of pitch; returns C.
template <int C, int CMin, class F>
__device__ __forceinline__ int with_channels(int cb, int pitch, F&& f) {
    if constexpr (C > CMin) {
        if (cb % C != 0 || cb + C > pitch) return with_channels<C / 2, CMin>(cb, pitch, f);
    }
    f(std::integral_constant<int, C>{});
    return C;
}

// The sums of the values of the lanes of a warp in its first lane, in a fixed
// tree. (Its levels a loop: unrolled, they were half of the code of a kernel.)
template <class Real, int N, int M>
__device__ __forceinline__ void lanes_total(Real (&values)[N][M]) {
#pragma unroll 1
    for (int offset = kLanes / 2; offset > 0; offset /= 2) {
#pragma unroll
        for (int a = 0; a < N; ++a) {
#pragma unroll
            for (int b = 0; b < M; ++b) values[a][b] += MDAPY_SHUFFLE_DOWN(values[a][b], offset);
        }
    }
}
template <class Real>
__device__ __forceinline__ Real lanes_total(Real value) {
    Real values[1][1] = {{value}};
    lanes_total(values);
    return values[0][0];
}

// The angular sums that one pass over the pairs of an atom takes: of each
// harmonic y of the degrees from kFirst to kDegree the first count(y) of
// kChannels channels, from place(y) on among kSize numbers. All known to the
// compiler: with a place that it finds out late the sums stay in memory.
//
// C channels of all the degrees up to LP.
template <int LP, int C>
struct ChannelBlock {
    static constexpr int kFirst = 1, kDegree = LP, kChannels = C;
    static constexpr int kSize = C * ((LP + 1) * (LP + 1) - 1);
    __host__ __device__ static constexpr int count(int) { return C; }
    __host__ __device__ static constexpr int place(int y) { return C * (y - 1); }
};
// The channels of the degrees of a model from 1 on, known to the compiler.
template <int W1, int W2, int W3, int W4>
struct Widths {
    static constexpr int kDegree = W4 > 0 ? 4 : 3;
    __host__ __device__ static constexpr int of(int l) {
        return l == 1 ? W1 : l == 2 ? W2 : l == 3 ? W3 : l == 4 ? W4 : 0;
    }
    // the sums of the degrees below l
    __host__ __device__ static constexpr int below(int l) {
        return (l > 1 ? 3 * W1 : 0) + (l > 2 ? 5 * W2 : 0) + (l > 3 ? 7 * W3 : 0) +
               (l > 4 ? 9 * W4 : 0);
    }
};
// The last degree of the first of two passes, or of the only one: a thread holds
// about 100 sums.
template <class W>
constexpr int first_degrees() {
    return W::below(W::kDegree + 1) <= 100 ? W::kDegree : 2;
}
template <class W>
constexpr int most_channels(int la, int lz) {
    int most = 0;
    for (int l = la; l <= lz; ++l) most = W::of(l) > most ? W::of(l) : most;
    return most;
}
using Generic = Widths<0, 0, 0, 0>;
// All the channels of the degrees LA to LZ of W.
template <class W, int LA, int LZ>
struct DegreeGroup {
    static constexpr int kFirst = LA, kDegree = LZ;
    static constexpr int kChannels = (most_channels<W>(LA, LZ) + 3) / 4 * 4;
    static constexpr int kSize = W::below(LZ + 1) - W::below(LA);
    __host__ __device__ static constexpr int degree(int y) {
        return y >= 16 ? 4 : y >= 9 ? 3 : y >= 4 ? 2 : 1;
    }
    __host__ __device__ static constexpr int count(int y) { return W::of(degree(y)); }
    __host__ __device__ static constexpr int place(int y) {
        const int l = degree(y);
        return W::below(l) - W::below(LA) + (y - l * l) * W::of(l);
    }
};

// The angular sums of Sums, its channels from cb on, over the packed angular
// pairs of atom i into its column of raw; first, the first pass over them, also
// their sum chi^2 into da. The vector of each pair is read one pair ahead (in the
// first pass the neighbor's position, and the entry two ahead); PL plain. By one
// lane, G 1, or by the G = kLanes lanes of a group, each over every G-th pair,
// whose sums are added in a fixed tree (da those of the lane alone).
template <class Real, class Sums, int K, bool PL, int G>
__device__ __forceinline__ void moments_pass(const Run<Real>& r, const Tables<Real>& m,
                                             const Lists& list, const double* steps,
                                             const double4a& xi, const Real* cang,
                                             std::int64_t i, int ti, int nq, bool first, int cb,
                                             int lane, Column<Real> raw, Real& da) {
    constexpr int LP = Sums::kDegree, C = Sums::kChannels;
    const std::int64_t n = r.n;
    const Program<Real>& p = m.p;
    const int types = m.types;
    const bool uniform = uniform_of<PL>(m);
    const Real* takeover = takeover_of<PL>(m);
    Real acc[1][Sums::kSize];
#pragma unroll
    for (int k = 0; k < Sums::kSize; ++k) acc[0][k] = 0;
    constexpr int kQ = C < quad_of<Real>() ? C : quad_of<Real>();
    // the first pass: the vectors from the entries of the pairs (packed in
    // tb), stored in angular, the lanes of a warp at the same place, for the
    // passes after it and the kernels that follow
    const std::int32_t* entries = reinterpret_cast<const std::int32_t*>(r.tb);
    std::int32_t entry1 = 0, entry2 = 0;
    double4a x1{};
    Real4<Real> ahead{};
    if (first) {
        if (lane < nq) {
            entry1 = entries[lane * n + i];
            x1 = list.x[ListStream::neighbor(entry1)];
        }
        if (lane + G < nq) entry2 = entries[(lane + G) * n + i];
    } else if (lane < nq) {
        ahead = r.angular[lane * n + i];
    }
    for (int q = lane; q < nq; q += G) {
        Real4<Real> e;
        if (first) {
            const std::int32_t entry = entry1;
            const double4a xj = x1;
            if (q + G < nq) {
                entry1 = entry2;
                x1 = list.x[ListStream::neighbor(entry1)];
            }
            if (q + 2 * G < nq) entry2 = entries[(q + 2 * G) * n + i];
            e = pair_vector<Real>(steps, xi, xj, entry);
            r.angular[q * n + i] = e;
        } else {
            e = ahead;
            if (q + G < nq) ahead = r.angular[(q + G) * n + i];
        }
        const int pair = ti * types + static_cast<int>(e.w);
        const Real length = sqrt(e.x * e.x + e.y * e.y + e.z * e.z);
        const Real rc = angular_cutoff(m, pair, uniform), irc = angular_inverse(m, pair, uniform);
        Real dq, chi, slope, f[K];
        const Real re = effective(takeover, pair, length, dq);
        envelope(re, rc, irc, chi, slope);
        chebyshev_t<K, false>(re, rc, irc, f, f);
        // the block's channels, padded with zeros past wa (and the rows past
        // the basis zeros: every row read, with no condition)
        const Real* coef = cang + pair * m.cang_stride + cb;
        Real amp[C];
#pragma unroll
        for (int c = 0; c < C; ++c) amp[c] = 0;
#pragma unroll
        for (int k = 0; k < K; ++k) {
#pragma unroll
            for (int c0 = 0; c0 < C; c0 += kQ) {
                Real cq[kQ];
                load_channels(coef + k * m.cang_pitch + c0, cq);
#pragma unroll
                for (int u = 0; u < kQ; ++u) amp[c0 + u] += f[k] * cq[u];
            }
        }
#pragma unroll
        for (int c = 0; c < C; ++c) amp[c] *= chi;
        const Real inverse = Real(1) / length;
        harmonics_of<Sums::kFirst, LP>(
            e.x * inverse, e.y * inverse, e.z * inverse, [&](auto harmonic, Real value) {
                constexpr int y = decltype(harmonic)::value;
                constexpr int count = Sums::count(y), place = Sums::place(y);
#pragma unroll
                for (int c = 0; c < count; ++c) acc[0][place + c] += value * amp[c];
            });
        if (first) da += chi * chi;
    }
    if constexpr (G > 1) {
        lanes_total(acc);
        if (lane > 0) return;
    }
    each_of<LP - Sums::kFirst + 1>([&](auto above) {
        constexpr int l = Sums::kFirst + decltype(above)::value;
        const int wl = p.widths[l], xo = p.angular_offset[l];
        each_of<2 * l + 1>([&](auto order) {
            constexpr int mm = decltype(order)::value, y = l * l + mm;
            constexpr int count = Sums::count(y), place = Sums::place(y);
#pragma unroll
            for (int c = 0; c < count; ++c) {
                if (cb + c < wl) raw[xo + mm * wl + cb + c] = acc[0][place + c];
            }
        });
    });
}

// The angular sums of mirap_descriptor of atom i over its nq packed angular
// pairs, and their sum chi^2, into its column of raw; by one lane or the lanes
// of a group (G, lane as in moments_pass). W: the widths of the model, or Generic.
template <class Real, int L, int K, bool PL, int G, class W>
__device__ __forceinline__ void angular_sums(const Run<Real>& r, const Tables<Real>& m,
                                             const Lists& list, const double* steps,
                                             const double4a& xi, const Real* cang,
                                             std::int64_t i, int ti, int nq, int lane,
                                             Column<Real> raw) {
    constexpr int kC = channel_block<Real, L>();
    const std::int64_t n = r.n;
    const Program<Real>& p = m.p;
    const bool uniform = uniform_of<PL>(m);
    const Real* takeover = takeover_of<PL>(m);
    const int types = m.types;
    const int wa = p.widths[1], l_max = p.l_max;
    Real da = 0;
    if (wa == 0) {
        const std::int32_t* entries = reinterpret_cast<const std::int32_t*>(r.tb);
        for (int q = lane; q < nq; q += G) {
            const std::int32_t entry = entries[q * n + i];
            const Real4<Real> e =
                pair_vector<Real>(steps, xi, list.x[ListStream::neighbor(entry)], entry);
            r.angular[q * n + i] = e;
            const int pair = ti * types + static_cast<int>(e.w);
            const Real length = sqrt(e.x * e.x + e.y * e.y + e.z * e.z);
            Real dq, chi, slope;
            envelope(effective(takeover, pair, length, dq), angular_cutoff(m, pair, uniform),
                     angular_inverse(m, pair, uniform), chi, slope);
            da += chi * chi;
        }
    }
    if constexpr (W::of(1) > 0) {
        constexpr int kFirst = first_degrees<W>();
        moments_pass<Real, DegreeGroup<W, 1, kFirst>, K, PL, G>(
            r, m, list, steps, xi, cang, i, ti, nq, true, 0, lane, raw, da);
        if constexpr (kFirst < W::kDegree) {
            moments_pass<Real, DegreeGroup<W, kFirst + 1, W::kDegree>, K, PL, G>(
                r, m, list, steps, xi, cang, i, ti, nq, false, 0, lane, raw, da);
        }
    }
    for (int cb = 0; W::of(1) == 0 && cb < wa;) {
        int lp = 1;
        for (int l = 2; l <= L && l <= l_max; ++l) {
            if (p.widths[l] > cb) lp = l;
        }
        int block = kC;
        with_degree<L>(lp, [&](auto degree) {
            constexpr int LP = decltype(degree)::value;
            constexpr int most = moment_channels<Real, LP>() > kC ? moment_channels<Real, LP>() : kC;
            block = with_channels<most, kC>(cb, m.cang_pitch, [&](auto channels) {
                moments_pass<Real, ChannelBlock<LP, decltype(channels)::value>, K, PL, G>(
                    r, m, list, steps, xi, cang, i, ti, nq, cb == 0, cb, lane, raw, da);
            });
        });
        cb += block;
    }
    if constexpr (G > 1) da = lanes_total(da);
    if (lane == 0) raw[p.angular_size + 1] = da;
}

template <class Real, int L, int K, class W>
constexpr int descriptor_blocks() {
    return W::of(1) > 0 ? 3 : (sizeof(Real) == 4 && L <= 4 && K <= 9 ? 4 : 1);
}

// The sums of the local descriptor of each atom, its column of raw: the
// radial ones over the pairs of its list (sum chi^2 of the radial pairs and
// the radial sums of each species), whose first pass packs the entries of
// the angular pairs, up to cap, into tb (free until mirap_angular; 4 bytes
// where the vector takes 16: the lanes of a warp store at different places)
// with the places in where of their reverses (rj), writes the
// place of each pair among them in where, sets the pairs of mirap_forces in
// forced and packs the pairs of the message layers, up to capm, as the
// angular ones (mpairs, mrj, mwhere; shared, those);
// then the angular ones over the packed pairs, a block of channels at a time
// to the highest degree with channels in the block (the first block, or the
// pass without channels, packs their vectors into angular), and their sum
// chi^2. An
// atom of more pairs than places records its count in over[0] or over[1]
// (none can before the list is built again, see Mirap::size). Unrolled to
// degree L and K radial functions; PL plain; W the widths of the model or Generic.
template <class Real, int L, int K, bool PL, bool ST, class W>
__global__ void __launch_bounds__(kBlock, resident(descriptor_blocks<Real, L, K, W>())) mirap_descriptor(
    Run<Real> r, Tables<Real> m, Lists list, int* over) {
    __shared__ double steps[81];
    extern __shared__ __align__(16) unsigned char shared[];
    fill_steps(list.images, steps);
    const Real* cang = angular_coefficients<ST>(m, shared);
    const std::int64_t i = atom_index();
    if (i >= r.m) return;
    const std::int64_t n = r.n;
    const Program<Real>& p = m.p;
    const int types = m.types, kr = m.basis, size = p.angular_size;
    const bool uniform = uniform_of<PL>(m);
    const Real* takeover = takeover_of<PL>(m);
    const double4a xi = list.x[i];
    const int ti = static_cast<int>(xi.w), count = list.counts[i];
    const Column<Real> raw = column(r.raw, r.m, i);
    Real d0 = 0;
    int na = 0, nm = 0;
    std::uint32_t forced = 0;
    for (int b0 = 0; b0 < types; b0 += kTypeBlock) {
        Real g[kTypeBlock][K];
#pragma unroll
        for (int b = 0; b < kTypeBlock; ++b) {
#pragma unroll
            for (int k = 0; k < K; ++k) g[b][k] = 0;
        }
        ListStream stream(list, n, i, count);
        for (int q = 0; q < count; ++q) {
            const std::int64_t slot = static_cast<std::int64_t>(q) * n + i;
            std::int32_t j;
            const Real4<Real> e = stream.pair<Real>(q, steps, xi, j);
            const int tj = static_cast<int>(e.w), tb = tj - b0;
            const int pair = ti * types + tj;
            const Real length = sqrt(e.x * e.x + e.y * e.y + e.z * e.z);
            if (b0 == 0) {
                std::int16_t at_angular = -1;
                if (length < angular_cutoff(m, pair, uniform)) {
                    if (na < r.cap) {
                        const std::int64_t at = static_cast<std::int64_t>(na) * n + i;
                        reinterpret_cast<std::int32_t*>(r.tb)[at] = stream.entry;
                        r.rj[at] = static_cast<std::int32_t>(stream.back * n + j);
                        at_angular = static_cast<std::int16_t>(na);
                    }
                    ++na;
                }
                if (r.where != nullptr) r.where[slot] = at_angular;
                // the pairs of mirap_forces: the radial ones past the angular cutoff
                if (length < radial_cutoff(m, pair, uniform) &&
                    !(length < angular_cutoff(m, pair, uniform))) {
                    forced |= 1u << (q & 31);
                }
                if ((q & 31) == 31 || q + 1 == count) {
                    r.forced[static_cast<std::int64_t>(q >> 5) * n + i] = forced;
                    forced = 0;
                }
                if (r.nm != nullptr) {
                    // shared: the vector and the places written above
                    std::int16_t place = -1;
                    if (length < r.mcut) {
                        if (nm < r.capm) {
                            if (!r.shared) {
                                const std::int64_t at = static_cast<std::int64_t>(nm) * n + i;
                                r.mpairs[at] = e;
                                r.mrj[at] = static_cast<std::int32_t>(stream.back * n + j);
                            }
                            place = static_cast<std::int16_t>(nm);
                        }
                        ++nm;
                    }
                    if (!r.shared && r.mwhere != nullptr) r.mwhere[slot] = place;
                }
            }
            if (tb < 0 || tb >= kTypeBlock) continue;
            const Real rc = radial_cutoff(m, pair, uniform), irc = radial_inverse(m, pair, uniform);
            if (!(length < rc)) continue;
            Real dq, chi, slope, f[K];
            const Real re = effective(takeover, pair, length, dq);
            envelope(re, rc, irc, chi, slope);
            chebyshev<K>(re, rc, irc, f);
            // (a warp goes through the species of its lanes alone)
#pragma unroll
            for (int b = 0; b < kTypeBlock; ++b) {
                if (tb != b) continue;
#pragma unroll
                for (int k = 0; k < K; ++k) g[b][k] += chi * f[k];
            }
            d0 += chi * chi;
        }
#pragma unroll
        for (int b = 0; b < kTypeBlock; ++b) {
#pragma unroll
            for (int k = 0; k < K; ++k) {
                if (b0 + b < types && k < kr) {
                    raw[size + 2 + (b0 + b) * kr + k] = Real(0.5) * (g[b][k] + g[b][0]);
                }
            }
        }
    }
    raw[size] = d0;
    r.na[i] = na;
    if (na > r.cap) atomicMax(over, na);
    if (r.nm != nullptr) {
        r.nm[i] = nm;
        if (nm > r.capm) atomicMax(over + 1, nm);
    }
    angular_sums<Real, L, K, PL, 1, W>(r, m, list, steps, xi, cang, i, ti, na < r.cap ? na : r.cap, 0,
                                    raw);
}

// mirap_descriptor by a group of kLanes lanes for each atom, for few atoms, whose
// threads would leave most of the device idle: the lanes take the pairs of the
// list in turn, 32 at a time, and pack them in the order of the list, the place
// of each after those of the lanes before it; their sums are added in a fixed
// tree. (The bits of forced are those of the lanes.)
template <class Real, int L, int K, bool ST, class W>
__global__ void __launch_bounds__(kBlock) mirap_descriptor_lanes(Run<Real> r, Tables<Real> m,
                                                                 Lists list, int* over) {
    static_assert(kLanes == 32, "a word of forced");
    __shared__ double steps[81];
    extern __shared__ __align__(16) unsigned char shared[];
    fill_steps(list.images, steps);
    const Real* cang = angular_coefficients<ST>(m, shared);
    constexpr int kAtoms = kBlock / kLanes;
    const int lane = static_cast<int>(threadIdx.x) % kLanes;
    const std::int64_t i =
        static_cast<std::int64_t>(blockIdx.x) * kAtoms + static_cast<int>(threadIdx.x) / kLanes;
    // every lane takes part in the sums of the lanes; past m with no pairs
    const bool here = i < r.m;
    const std::int64_t n = r.n, at = here ? i : 0;
    const int types = m.types, kr = m.basis, size = m.p.angular_size;
    constexpr bool uniform = true;  // a plain model (see radial_cutoff)
    const double4a xi = list.x[at];
    const int ti = static_cast<int>(xi.w), count = here ? list.counts[at] : 0;
    const Column<Real> raw = column(r.raw, r.m, at);
    const unsigned before = (1u << lane) - 1u;
    Real d0 = 0;
    int na = 0, nm = 0;
    for (int b0 = 0; b0 < types; b0 += kTypeBlock) {
        Real g[kTypeBlock][K];
#pragma unroll
        for (int b = 0; b < kTypeBlock; ++b) {
#pragma unroll
            for (int k = 0; k < K; ++k) g[b][k] = 0;
        }
        for (int q0 = 0; q0 < count; q0 += kLanes) {
            const int q = q0 + lane;
            const bool there = q < count;
            const std::int64_t slot = static_cast<std::int64_t>(there ? q : q0) * n + at;
            const std::int32_t entry = list.indices[slot];
            std::int32_t j;
            const Real4<Real> e = list_pair<Real>(list, steps, xi, entry, j);
            const int tj = static_cast<int>(e.w), tb = tj - b0;
            const int pair = ti * types + tj;
            const Real length = sqrt(e.x * e.x + e.y * e.y + e.z * e.z);
            const Real rc = radial_cutoff(m, pair, uniform), irc = radial_inverse(m, pair, uniform);
            if (b0 == 0) {
                const std::int32_t back = there && list.reverse != nullptr ? list.reverse[slot] : 0;
                const bool angular = there && length < angular_cutoff(m, pair, uniform);
                const unsigned held = MDAPY_BALLOT(angular);
                const int place = na + __popc(held & before);
                std::int16_t at_angular = -1;
                if (angular && place < r.cap) {
                    const std::int64_t to = static_cast<std::int64_t>(place) * n + at;
                    reinterpret_cast<std::int32_t*>(r.tb)[to] = entry;
                    r.rj[to] = static_cast<std::int32_t>(back * n + j);
                    at_angular = static_cast<std::int16_t>(place);
                }
                na += __popc(held);
                if (there && r.where != nullptr) r.where[slot] = at_angular;
                const unsigned forced = MDAPY_BALLOT(there && length < rc && !angular);
                if (lane == 0) r.forced[static_cast<std::int64_t>(q0 >> 5) * n + at] = forced;
                if (r.nm != nullptr) {
                    const bool message = there && length < r.mcut;
                    const unsigned kept = MDAPY_BALLOT(message);
                    const int its = nm + __popc(kept & before);
                    nm += __popc(kept);
                    if (!r.shared && there) {
                        std::int16_t at_message = -1;
                        if (message && its < r.capm) {
                            const std::int64_t to = static_cast<std::int64_t>(its) * n + at;
                            r.mpairs[to] = e;
                            r.mrj[to] = static_cast<std::int32_t>(back * n + j);
                            at_message = static_cast<std::int16_t>(its);
                        }
                        if (r.mwhere != nullptr) r.mwhere[slot] = at_message;
                    }
                }
            }
            if (!there || tb < 0 || tb >= kTypeBlock || !(length < rc)) continue;
            Real chi, slope, f[K];
            envelope(length, rc, irc, chi, slope);
            chebyshev<K>(length, rc, irc, f);
#pragma unroll
            for (int b = 0; b < kTypeBlock; ++b) {
                if (tb != b) continue;
#pragma unroll
                for (int k = 0; k < K; ++k) g[b][k] += chi * f[k];
            }
            d0 += chi * chi;
        }
        lanes_total(g);
        if (!here || lane > 0) continue;
#pragma unroll
        for (int b = 0; b < kTypeBlock; ++b) {
            if (b0 + b >= types) continue;
#pragma unroll
            for (int k = 0; k < K; ++k) {
                if (k < kr) raw[size + 2 + (b0 + b) * kr + k] = Real(0.5) * (g[b][k] + g[b][0]);
            }
        }
    }
    d0 = lanes_total(d0);
    if (here && lane == 0) {
        raw[size] = d0;
        r.na[i] = na;
        if (na > r.cap) atomicMax(over, na);
        if (r.nm != nullptr) {
            r.nm[i] = nm;
            if (nm > r.capm) atomicMax(over + 1, nm);
        }
    }
    // the entries packed by a lane are there for the others
    MDAPY_SYNC_BLOCK();
    if (!here) return;
    angular_sums<Real, L, K, true, kLanes, W>(r, m, list, steps, xi, cang, i, ti,
                                           na < r.cap ? na : r.cap, lane, raw);
}

// The ghosts of a process, from atom m on, whose energies are those of other
// processes: their pairs with the atoms of the process alone, as
// mirap_descriptor packs them, so that mirap_angular writes the terms of
// these atoms at the places of the ghosts and mirap_forces gathers from them
// the forces and the virials that go back to the atoms of the ghosts. No place
// in where for the others, which nothing reads.
template <class Real>
__global__ void mirap_ghosts(Run<Real> r, Tables<Real> m, Lists list, int* over) {
    __shared__ double steps[81];
    fill_steps(list.images, steps);
    const std::int64_t i = r.m + atom_index(), n = r.n;
    if (i >= n) return;
    const double4a xi = list.x[i];
    const int ti = static_cast<int>(xi.w), count = list.counts[i];
    int na = 0, nm = 0;
    std::uint32_t forced = 0;
    for (int q = 0; q < count; ++q) {
        const std::int64_t slot = static_cast<std::int64_t>(q) * n + i;
        const std::int32_t entry = list.indices[slot];
        if (ListStream::neighbor(entry) < r.m) {
            std::int32_t j;
            const Real4<Real> e = list_pair<Real>(list, steps, xi, entry, j);
            const int pair = ti * m.types + static_cast<int>(e.w);
            const Real length = sqrt(e.x * e.x + e.y * e.y + e.z * e.z);
            std::int16_t place = -1;
            if (length < angular_cutoff(m, pair, m.uniform)) {
                if (na < r.cap) {
                    const std::int64_t at = static_cast<std::int64_t>(na) * n + i;
                    r.angular[at] = e;
                    // written by the atom of the process, unless this kernel
                    // and mirap_descriptor round a pair at the cutoff apart
                    r.tb[at] = Real4<Real>{};
                    place = static_cast<std::int16_t>(na);
                }
                ++na;
            } else if (length < radial_cutoff(m, pair, m.uniform)) {
                forced |= 1u << (q & 31);
            }
            if (r.where != nullptr) r.where[slot] = place;
            if (r.nm != nullptr) {
                std::int16_t message = -1;
                if (length < r.mcut) {
                    if (nm < r.capm) {
                        const std::int64_t at = static_cast<std::int64_t>(nm) * n + i;
                        if (!r.shared) r.mpairs[at] = e;
                        // of the reverse the neighbor alone, all that is read of a ghost's
                        r.mrj[at] = j;
                        if (r.tmb != nullptr) r.tmb[at] = Real4<Real>{};
                        message = static_cast<std::int16_t>(nm);
                    }
                    ++nm;
                }
                if (!r.shared && r.mwhere != nullptr) r.mwhere[slot] = message;
            }
        }
        if ((q & 31) == 31 || q + 1 == count) {
            r.forced[static_cast<std::int64_t>(q >> 5) * n + i] = forced;
            forced = 0;
        }
    }
    r.na[i] = na;
    if (na > r.cap) atomicMax(over, na);
    if (r.nm != nullptr) {
        r.nm[i] = nm;
        if (nm > r.capm) atomicMax(over + 1, nm);
    }
}

// The most pairs of any atom within the angular cutoff of the pair and margin,
// most[0], and within the cutoff of the message layers and margin, most[1].
template <class Real>
__global__ void mirap_count(std::int64_t n, Tables<Real> m, Lists list, Real margin, Real mcut,
                            int* most) {
    __shared__ double steps[81];
    fill_steps(list.images, steps);
    const std::int64_t i = atom_index();
    if (i >= n) return;
    const double4a xi = list.x[i];
    const int ti = static_cast<int>(xi.w), count = list.counts[i];
    int na = 0, nm = 0;
    for (int k = 0; k < count; ++k) {
        std::int32_t j;
        const Real4<Real> e =
            list_pair<Real>(list, steps, xi, list.indices[static_cast<std::int64_t>(k) * n + i], j);
        const Real length = sqrt(e.x * e.x + e.y * e.y + e.z * e.z);
        if (length < angular_cutoff(m, ti * m.types + static_cast<int>(e.w), m.uniform) + margin) {
            ++na;
        }
        if (mcut > Real(0) && length < mcut + margin) ++nm;
    }
    if (na > *reinterpret_cast<volatile int*>(most)) atomicMax(most, na);
    if (nm > *reinterpret_cast<volatile int*>(most + 1)) atomicMax(most + 1, nm);
}

// f with the widths of the angular sums of a model of the sizes S, M, L and XL,
// whose bounds are L and K: false for others, and without wanted.
template <class R, int L, int K, class F>
bool with_widths(bool wanted, const Program<R>& p, F&& f) {
    const auto one_of = [&](auto widths) {
        using W = decltype(widths);
        if (!wanted || p.l_max != W::kDegree) return false;
        for (int l = 1; l <= p.l_max; ++l) {
            if (p.widths[l] != W::of(l)) return false;
        }
        f(widths);
        return true;
    };
    if constexpr (std::is_same_v<R, float> && K == 9 && L == 3) {
        return one_of(Widths<8, 6, 4, 0>{});
    } else if constexpr (std::is_same_v<R, float> && K == 9 && L == 4) {
        return one_of(Widths<12, 10, 8, 6>{}) || one_of(Widths<16, 12, 8, 6>{});
    } else {
        return false;
    }
}

}  // namespace

namespace mirap_detail {

template <class Real>
void launch_count(std::int64_t n, const Tables<Real>& t, const Lists& list, Real margin, Real mcut,
                  int* most) {
    mirap_count<Real><<<blocks(n), kBlock>>>(n, t, list, margin, mcut, most);
    MDAPY_LAUNCHED();
}

template <class Real>
void launch_descriptor(const Run<Real>& r, const Tables<Real>& t, const Lists& list, int* over,
                       int l_max, int basis_size) {
    with_pair_bounds(plain_tables(t), l_max, basis_size, [&](auto degree, auto basis, auto plain) {
        const auto launch = [&](auto staged, auto widths) {
            using W = decltype(widths);
            constexpr int L = decltype(degree)::value, K = decltype(basis)::value;
            constexpr bool PL = decltype(plain)::value, ST = decltype(staged)::value;
#if !defined(MDAPY_GPU_HIP)
            // for the bounds of the released models only: its code is large
            if constexpr (PL && L < kMirapMaxL && K < kMaxBasis) {
                if (few(r.m)) {
                    constexpr int kAtoms = kBlock / kLanes;
                    mirap_descriptor_lanes<Real, L, K, ST, W>
                        <<<static_cast<unsigned>((r.m + kAtoms - 1) / kAtoms), kBlock,
                           staged_bytes(t)>>>(r, t, list, over);
                    return;
                }
            }
#endif
            mirap_descriptor<Real, L, K, PL, ST, W>
                <<<blocks(r.m), kBlock, staged_bytes(t)>>>(r, t, list, over);
        };
        const auto staged = [&](auto widths) { launch(std::true_type{}, widths); };
        const bool known = with_widths<Real, decltype(degree)::value, decltype(basis)::value>(
            t.cang_staged && plain, t.p, staged);
        if (!known && t.cang_staged) staged(Generic{});
        if (!t.cang_staged) launch(std::false_type{}, Generic{});
        MDAPY_LAUNCHED();
    });
}

template <class Real>
void launch_ghosts(const Run<Real>& r, const Tables<Real>& t, const Lists& list, int* over) {
    mirap_ghosts<Real><<<blocks(r.n - r.m), kBlock>>>(r, t, list, over);
    MDAPY_LAUNCHED();
}

}  // namespace mirap_detail

}  // namespace mdapy::cuda
