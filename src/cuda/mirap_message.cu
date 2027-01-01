// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The message layers of MIRAP on the device (cuda/mirap.cu): the moments of the
// atoms and their readout by a thread per atom, and backwards the derivatives
// by the vectors of the pairs and dE / dh.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "cuda/mirap_detail.cuh"

namespace mdapy::cuda {

namespace {

// The pairs a warp holds in shared memory at a time, chunk of them for
// stride numbers each (at most kLanes), and the chunks of the atom of the
// warp; all the warps of a block run as many chunks, the most any of them
// needs, so that the barriers of the lanes (those of the block under HIP)
// match.
__device__ inline int block_chunks(int count, int chunk, int* chunks_of) {
    const int warp = static_cast<int>(threadIdx.x) / kLanes;
    if (static_cast<int>(threadIdx.x) % kLanes == 0) chunks_of[warp] = (count + chunk - 1) / chunk;
    MDAPY_SYNC_BLOCK();
    int chunks = 0;
    for (int w = 0; w < kBlock / kLanes; ++w) {
        chunks = chunks_of[w] > chunks ? chunks_of[w] : chunks;
    }
    return chunks;
}

// N numbers from p, 16-byte aligned, a piece of 16 bytes at a time.
template <class Real, int N>
__device__ __forceinline__ void load_pieces(const Real* p, Real (&out)[N]) {
    constexpr int Q = quad_of<Real>();
    static_assert(N % Q == 0, "whole pieces");
#pragma unroll
    for (int k = 0; k < N; k += Q) {
        Real q[Q];
        load_channels(p + k, q);
#pragma unroll
        for (int u = 0; u < Q; ++u) out[k + u] = q[u];
    }
}

// The staged pairs of a chunk, those of mask (a bit for each), by the species
// of their neighbors: for each species there, pass(species, pairs of it),
// the species of the pair of this lane in mine. Lets the lanes hold the
// coefficients of a species in registers over its pairs.
template <class Pass>
__device__ __forceinline__ void by_species(unsigned mask, const int* species, int mine,
                                           Pass&& pass) {
    while (mask != 0u) {
        const int s = species[__ffs(static_cast<int>(mask)) - 1];
        const unsigned group = mask & MDAPY_BALLOT(mine == s);
        mask &= ~group;
        pass(s, group);
    }
}

// The coefficients C_kc of a pair of species for the CU channels c of a lane
// (lane + kLanes u), 0 past C.
template <class Real, int KB, int CU>
__device__ __forceinline__ void lane_coefficients(const Real* coef, int nb, int C, int lane,
                                                  Real (&cf)[CU][KB]) {
#pragma unroll
    for (int u = 0; u < CU; ++u) {
        const int c = lane + kLanes * u;
#pragma unroll
        for (int b = 0; b < KB; ++b) cf[u][b] = c < C && b < nb ? __ldg(coef + b * C + c) : Real(0);
    }
}

// The features h_jc of atom j (rows of features) for the CU channels c of a
// lane, 0 past C.
template <class Real, int CU>
__device__ __forceinline__ void lane_features(const Real* h, int features, int j, int C, int lane,
                                              Real (&out)[CU]) {
    const Real* row = h + static_cast<std::int64_t>(j) * features;
#pragma unroll
    for (int u = 0; u < CU; ++u) {
        const int c = lane + kLanes * u;
        out[u] = c < C ? __ldg(row + c) : Real(0);
    }
}

// N numbers from p, one load of 16 bytes with pieces (p 16-byte aligned).
template <class Real, int N>
__device__ __forceinline__ void piece_of(const Real* p, bool pieces, Real (&out)[N]) {
    if (pieces) {
        load_channels(p, out);
    } else {
#pragma unroll
        for (int u = 0; u < N; ++u) out[u] = p[u];
    }
}

// The features c0 to c0 + N of the row h of a neighbor, 0 past C; with
// pieces (rows and c0 16-byte aligned, C within the row) one load.
template <class Real, int N>
__device__ __forceinline__ void piece_features(const Real* h, int c0, int C, bool pieces,
                                               Real (&out)[N]) {
    if (pieces) {
        load_channels(h + c0, out);
        return;
    }
#pragma unroll
    for (int u = 0; u < N; ++u) out[u] = c0 + u < C ? __ldg(h + c0 + u) : Real(0);
}

// Message layer: the raw moments of each atom, sum over its pairs of
// chi sum_k C_kc f_k h_jc Y_lm, and sum chi^2, into raw: a warp per atom, its
// lanes over the channels, the radial functions and harmonics of chunk pairs
// at a time in shared memory, summed by the species of the neighbors.
// Unrolled to degree LM, KB radial functions and CU channels a lane.
template <class Real, int LM, int KB, int CU>
__global__ void __launch_bounds__(kBlock) mirap_message_moments(Run<Real> r, Tables<Real> m,
                                                                Message<Real> s, Layer<Real> layer,
                                                                int chunk) {
    constexpr int kY = (LM + 1) * (LM + 1);
    using Stage = MessageStage<LM, KB>;
    constexpr int kF = round_four(KB), kYs = round_four(kY);
    extern __shared__ __align__(16) unsigned char shared[];
    __shared__ int chunks_of[kBlock / kLanes];
    const int warp = static_cast<int>(threadIdx.x) / kLanes;
    const int lane = static_cast<int>(threadIdx.x) % kLanes;
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * (kBlock / kLanes) + warp;
    const std::int64_t n = r.n;
    const bool here = i < r.m;
    Real* stage = reinterpret_cast<Real*>(shared) + warp * chunk * Stage::stride;
    int* who = reinterpret_cast<int*>(reinterpret_cast<Real*>(shared) +
                                      (kBlock / kLanes) * chunk * Stage::stride) +
               warp * 2 * chunk;
    const Program<Real>& p = s.p;
    const int ti = here ? r.species[i] : 0, types = m.types, C = s.channels, nb = s.basis;
    const int count = here ? (r.nm[i] < r.capm ? r.nm[i] : r.capm) : 0;
    const int chunks = block_chunks(count, chunk, chunks_of);
    Real acc[CU][kY];
#pragma unroll
    for (int u = 0; u < CU; ++u) {
#pragma unroll
        for (int y = 0; y < kY; ++y) acc[u][y] = 0;
    }
    Real d2 = 0;
    for (int k = 0; k < chunks; ++k) {
        const int q0 = k * chunk, q = q0 + lane;
        int tj = 0;
        bool inside = false;
        if (lane < chunk && q < count) {
            const std::int64_t at = static_cast<std::int64_t>(q) * n + i;
            const Real4<Real> e = r.mpairs[at];
            tj = static_cast<int>(e.w);
            const Real length = sqrt(e.x * e.x + e.y * e.y + e.z * e.z);
            Real* st = stage + lane * Stage::stride;
            if (length < s.cutoff) {
                Real dq, chi, slope, f[KB];
                const Real re = effective(m.takeover, ti * types + tj, length, dq);
                envelope(re, s.cutoff, s.inverse_cutoff, chi, slope);
                chebyshev_t<KB, false>(re, s.cutoff, s.inverse_cutoff, f, f);
                st[0] = chi;
#pragma unroll
                for (int b = 0; b < KB; ++b) st[Stage::f + b] = f[b];
                const Real inverse = Real(1) / length;
                harmonics_t<LM, false>(e.x * inverse, e.y * inverse, e.z * inverse,
                                       [&](int y, Real value, Real, Real, Real) {
                                           st[Stage::y + y] = value;
                                       });
                inside = chi != Real(0);
            }
            who[lane] = r.mrj[at] % static_cast<std::int32_t>(n);
            who[chunk + lane] = tj;
        }
        const unsigned pairs = MDAPY_BALLOT(inside);
        MDAPY_SYNC_LANES();
        by_species(pairs, who + chunk, tj, [&](int species, unsigned group) {
            Real cf[CU][KB];
            const Real* coef = s.coef + static_cast<std::int64_t>(ti * types + species) * nb * C;
            lane_coefficients(coef, nb, C, lane, cf);
            // the features of the neighbor of each pair read a pair ahead
            unsigned g = group;
            int t = __ffs(static_cast<int>(g)) - 1;
            Real ahead[CU];
            lane_features(layer.h, s.features, who[t], C, lane, ahead);
            while (g != 0u) {
                const Real* st = stage + t * Stage::stride;
                Real hc[CU];
#pragma unroll
                for (int u = 0; u < CU; ++u) hc[u] = ahead[u];
                g &= g - 1u;
                if (g != 0u) {
                    t = __ffs(static_cast<int>(g)) - 1;
                    lane_features(layer.h, s.features, who[t], C, lane, ahead);
                }
                const Real chi = st[0];
                Real f[kF], yv[kYs];
                load_pieces(st + Stage::f, f);
                load_pieces(st + Stage::y, yv);
                d2 += chi * chi;
#pragma unroll
                for (int u = 0; u < CU; ++u) {
                    const int c = lane + kLanes * u;
                    if (c >= C) continue;
                    Real v = 0;
#pragma unroll
                    for (int b = 0; b < KB; ++b) v += f[b] * cf[u][b];
                    const Real amp = chi * v * hc[u];
                    acc[u][0] += amp;
#pragma unroll
                    for (int y = 1; y < kY; ++y) acc[u][y] += yv[y] * amp;
                }
            }
        });
        MDAPY_SYNC_LANES();
    }
    if (!here) return;
    const Column<Real> raw = column(layer.raw, r.m, i);
    const int w0 = p.widths[0], l_max = p.l_max;
#pragma unroll
    for (int u = 0; u < CU; ++u) {
        const int c = lane + kLanes * u;
        if (c < w0) raw[c] = acc[u][0];
#pragma unroll
        for (int l = 1; l <= LM; ++l) {
            if (l > l_max || c >= p.widths[l]) continue;
            const int wl = p.widths[l], o = w0 + p.angular_offset[l];
#pragma unroll
            for (int mm = 0; mm < 2 * l + 1; ++mm) raw[o + mm * wl + c] = acc[u][l * l + mm];
        }
    }
    if (lane == 0) raw[s.raw] = d2;
}

// Message layer: the scaled readout of the raw moments of each atom into its
// input.
template <class Real>
__global__ void mirap_message_readout(Run<Real> r, Message<Real> s, Layer<Real> layer) {
    const std::int64_t i = atom_index();
    if (i >= r.m) return;
    const std::int64_t n = r.m;
    const Program<Real>& p = s.p;
    const Layout& L = r.layout;
    const Column<Real> w = column(r.work, n, i), raw = column(layer.raw, n, i);
    const int w0 = p.widths[0];
    const Real is = Real(1) / sqrt(raw[s.raw] + Real(0.25));
    const Column<Real> a0 = w + L.a0, x = w + L.x, out = w + L.out;
    for (int c = 0; c < w0; ++c) a0[c] = raw[c] * is;
    for (int k = 0; k < p.angular_size; ++k) x[k] = raw[w0 + k] * is;
    mix_forward(p, x, w + L.z, w + L.inter);
    features_forward(p, a0, w + L.z, w + L.inter, out);
    const Column<Real> input = column(r.input, r.pitch, i) + s.offset;
    for (int k = 0; k < p.dim; ++k) input[k] = (out[k] - s.mean[k]) * s.inv_std[k];
}

// Message layer backwards, each atom i: dE / d (raw moments, sum chi^2) from
// dE / dm in its input_bar into its row of bar.
template <class Real>
__global__ void mirap_message_readout_backward(Run<Real> r, Message<Real> s, Layer<Real> layer) {
    const std::int64_t i = atom_index();
    if (i >= r.m) return;
    const std::int64_t n = r.m;
    const Program<Real>& p = s.p;
    const Layout& L = r.layout;
    const Column<Real> w = column(r.work, n, i), raw = column(layer.raw, n, i);
    const Column<Real> a0 = w + L.a0, x = w + L.x, xb = w + L.xb, out = w + L.out;
    const int w0 = p.widths[0];
    Real* bar = layer.bar + i * (s.raw + 1);
    const Real is = Real(1) / sqrt(raw[s.raw] + Real(0.25));
    for (int c = 0; c < w0; ++c) a0[c] = raw[c] * is;
    for (int k = 0; k < p.angular_size; ++k) x[k] = raw[w0 + k] * is;
    mix_forward(p, x, w + L.z, w + L.inter);
    const Column<Real> qbar = column(r.input_bar, r.pitch, i) + s.offset;
    for (int k = 0; k < p.dim; ++k) out[k] = qbar[k] * s.inv_std[k];
    features_backward(p, w + L.z, w + L.inter, out, w + L.zb, w + L.ib, xb);
    Real total = 0;
    for (int c = 0; c < w0; ++c) {
        const Real ab = c < p.scalars ? out[c] : Real(0);
        total += ab * a0[c];
        bar[c] = ab * is;
    }
    for (int k = 0; k < p.angular_size; ++k) {
        total += xb[k] * x[k];
        bar[w0 + k] = xb[k] * is;
    }
    bar[s.raw] = -Real(0.5) * total * is * is;
}

// Message layer backwards: the derivatives tij of the moments of each atom i
// by the vectors of its pairs, the features of the neighbors held, each into
// tmb at the place of the reverse pair among the pairs of j (in place, or
// added; each place written once, as mirap_angular's tb) and their sum into
// fm (in place, or added): G lanes for each atom over its pairs,
// blockDim.x / G atoms a block, its row of bar in shared memory, pitch
// apart, then the sums of the lanes, in a fixed order. The vector and the
// place of the reverse of each pair read a pair ahead, the features of the
// neighbor a piece ahead; with pieces (pieces_of) the features and the
// rows of bar a piece of 16 bytes a load. Unrolled to degree LM and KB radial
// functions; PL plain (see radial_cutoff).
template <class Real, int LM, int KB, bool PL, int G>
__global__ void __launch_bounds__(kBlock) mirap_message_pairs(Run<Real> r, Tables<Real> m,
                                                              Message<Real> s, Layer<Real> layer,
                                                              int pitch, bool add, bool pieces) {
    constexpr int kY = (LM + 1) * (LM + 1);
    const Real* takeover = takeover_of<PL>(m);
    extern __shared__ __align__(16) unsigned char shared[];
    const int group = static_cast<int>(threadIdx.x) / G;
    const int lane = static_cast<int>(threadIdx.x) % G;
    const int atoms = static_cast<int>(blockDim.x) / G;
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * atoms + group;
    const std::int64_t n = r.n;
    const bool here = i < r.m;
    Real* bar = reinterpret_cast<Real*>(shared) + group * pitch;
    // the sums of the lanes, after the rows
    double* sums = reinterpret_cast<double*>(
        shared + stage_offset(static_cast<std::size_t>(atoms) * pitch * sizeof(Real)));
    if (here) {
        const Real* row = layer.bar + i * (s.raw + 1);
        for (int k = lane; k <= s.raw; k += G) bar[k] = row[k];
    }
    MDAPY_SYNC_BLOCK();
    const Program<Real>& p = s.p;
    const int ti = here ? r.species[i] : 0, types = m.types, C = s.channels, nb = s.basis;
    const int w0 = p.widths[0], l_max = p.l_max;
    const int count = here ? (r.nm[i] < r.capm ? r.nm[i] : r.capm) : 0;
    const Real b2 = bar[s.raw];
    constexpr int kQ = quad_of<Real>();
    const auto atoms_n = static_cast<std::int32_t>(n);
    double own[3] = {0.0, 0.0, 0.0};
    Real4<Real> e1{};
    std::int32_t place1 = 0;
    if (lane < count) {
        e1 = r.mpairs[static_cast<std::int64_t>(lane) * n + i];
        place1 = r.mrj[static_cast<std::int64_t>(lane) * n + i];
    }
    for (int q = lane; q < count; q += G) {
        const Real4<Real> e = e1;
        const std::int32_t j = place1 % atoms_n;
        const int back = r.mwhere[place1];
        const Real* h = layer.h + static_cast<std::int64_t>(j) * s.features;
        if (q + G < count) {
            const std::int64_t next = static_cast<std::int64_t>(q + G) * n + i;
            e1 = r.mpairs[next];
            place1 = r.mrj[next];
        }
        const int tj = static_cast<int>(e.w), pair = ti * types + tj;
        const Real length = sqrt(e.x * e.x + e.y * e.y + e.z * e.z);
        Real g[3] = {0, 0, 0};
        if (length < s.cutoff) {
            Real ha[kQ];
            piece_features(h, 0, C, pieces, ha);
            const Real inverse = Real(1) / length;
            const Real u[3] = {e.x * inverse, e.y * inverse, e.z * inverse};
            Real dq, chi, slope, f[KB], df[KB];
            const Real re = effective(takeover, pair, length, dq);
            envelope(re, s.cutoff, s.inverse_cutoff, chi, slope);
            chebyshev_t<KB, true>(re, s.cutoff, s.inverse_cutoff, f, df);
            // over the channels, of each harmonic: b = sum_c amp h bar, sd =
            // sum_c damp h bar; then through the harmonics and their slopes
            Real b[kY], sd[kY];
#pragma unroll
            for (int k = 0; k < kY; ++k) b[k] = sd[k] = 0;
            Real de = Real(2) * b2 * chi * slope;
            const Real* coef = s.coef_q + static_cast<std::int64_t>(pair) * nb * s.coef_pitch;
            // the channels a piece of 16 bytes of coefficients at a time
            for (int c0 = 0; c0 < C; c0 += kQ) {
                Real hq[kQ];
#pragma unroll
                for (int u = 0; u < kQ; ++u) hq[u] = ha[u];
                if (c0 + kQ < C) piece_features(h, c0 + kQ, C, pieces, ha);
                Real v[kQ], dv[kQ];
#pragma unroll
                for (int u = 0; u < kQ; ++u) v[u] = dv[u] = 0;
#pragma unroll
                for (int k = 0; k < KB; ++k) {
                    if (k < nb) {
                        Real ck[kQ];
                        load_channels(coef + k * s.coef_pitch + c0, ck);
#pragma unroll
                        for (int u = 0; u < kQ; ++u) {
                            v[u] += f[k] * ck[u];
                            dv[u] += df[k] * ck[u];
                        }
                    }
                }
                // the piece's channels through each row of bar, a piece of it
                // at a time (the terms of each sum in the order of the channels)
                Real ah[kQ], dh[kQ];
#pragma unroll
                for (int u = 0; u < kQ; ++u) {
                    ah[u] = chi * v[u] * hq[u];
                    dh[u] = (slope * v[u] + chi * dv[u]) * hq[u];
                }
                const int most = C - c0;  // the piece's channels, kQ or fewer
                if (c0 < w0) {
                    Real a[kQ];
                    piece_of(bar + c0, pieces, a);
#pragma unroll
                    for (int u = 0; u < kQ; ++u) {
                        if (u < most && c0 + u < w0) de += dh[u] * a[u];
                    }
                }
#pragma unroll
                for (int l = 1; l <= LM; ++l) {
                    if (l > l_max || c0 >= p.widths[l]) continue;
                    const int wl = p.widths[l], o = w0 + p.angular_offset[l];
#pragma unroll
                    for (int mm = 0; mm < 2 * l + 1; ++mm) {
                        Real a[kQ];
                        piece_of(bar + o + mm * wl + c0, pieces, a);
#pragma unroll
                        for (int u = 0; u < kQ; ++u) {
                            if (u < most && c0 + u < wl) {
                                b[l * l + mm] += ah[u] * a[u];
                                sd[l * l + mm] += dh[u] * a[u];
                            }
                        }
                    }
                }
            }
            Real gu[3] = {0, 0, 0}, along = 0;
            // (b and sd of degree 0 are zero: its channels are in de)
            harmonics_t<LM, true>(u[0], u[1], u[2],
                                  [&](int k, Real value, Real dx, Real dy, Real dz) {
                                      if (k == 0) return;
                                      gu[0] += b[k] * dx;
                                      gu[1] += b[k] * dy;
                                      gu[2] += b[k] * dz;
                                      along += sd[k] * value;
                                  });
            de += along;
            const Real ud = gu[0] * u[0] + gu[1] * u[1] + gu[2] * u[2];
            for (int d = 0; d < 3; ++d) g[d] = (gu[d] - ud * u[d]) * inverse + de * dq * u[d];
        }
        for (int d = 0; d < 3; ++d) own[d] += static_cast<double>(g[d]);
        if (back >= 0) {
            Real4<Real>& out = r.tmb[static_cast<std::int64_t>(back) * n + j];
            Real4<Real> t;
            t.x = add ? out.x + g[0] : g[0];
            t.y = add ? out.y + g[1] : g[1];
            t.z = add ? out.z + g[2] : g[2];
            t.w = 0;
            out = t;
        }
        // a ghost has no energy here, and writes nothing at its pairs
        if (!add && j >= r.m) r.tmb[static_cast<std::int64_t>(q) * n + i] = Real4<Real>{};
    }
    for (int d = 0; d < 3; ++d) sums[3 * threadIdx.x + d] = own[d];
    MDAPY_SYNC_BLOCK();
    if (here && lane == 0) {
        const double* mine = sums + 3 * G * group;
        for (int d = 0; d < 3; ++d) {
            double total = 0.0;
            for (int k = 0; k < G; ++k) total += mine[3 * k + d];
            r.fm[d * n + i] = add ? r.fm[d * n + i] + total : total;
        }
    }
}

// Message layer: dE / dh of each atom j, the sum of dE_i / dh_j over the
// atoms i whose moments it enters, gathered by j from their rows of bar, into
// hbar (features, n); with directions (3 features, n), also g^a_j =
// sum_i (x_i - x_j)^a dE_i / dh_j. Of the ghosts too, whose sums over the
// atoms of the process go back to their atoms. A warp per atom, its lanes
// over the channels, as mirap_message_moments.
template <class Real, int LM, int KB, int CU>
__global__ void __launch_bounds__(kBlock) mirap_message_hbar(Run<Real> r, Tables<Real> m,
                                                             Message<Real> s, Layer<Real> layer,
                                                             Real* directions, int chunk) {
    constexpr int kY = (LM + 1) * (LM + 1);
    using Stage = MessageStage<LM, KB>;
    constexpr int kF = round_four(KB), kYs = round_four(kY);
    extern __shared__ __align__(16) unsigned char shared[];
    __shared__ int chunks_of[kBlock / kLanes];
    const int warp = static_cast<int>(threadIdx.x) / kLanes;
    const int lane = static_cast<int>(threadIdx.x) % kLanes;
    const std::int64_t j = static_cast<std::int64_t>(blockIdx.x) * (kBlock / kLanes) + warp;
    const std::int64_t n = r.n;
    const bool here = j < n;
    Real* stage = reinterpret_cast<Real*>(shared) + warp * chunk * Stage::stride;
    int* who = reinterpret_cast<int*>(reinterpret_cast<Real*>(shared) +
                                      (kBlock / kLanes) * chunk * Stage::stride) +
               warp * 2 * chunk;
    const Program<Real>& p = s.p;
    const int tj = here ? r.species[j] : 0, types = m.types, C = s.channels, nb = s.basis;
    const int w0 = p.widths[0], l_max = p.l_max, stride = s.raw + 1;
    const int count = here ? (r.nm[j] < r.capm ? r.nm[j] : r.capm) : 0;
    const int chunks = block_chunks(count, chunk, chunks_of);
    const bool with_directions = directions != nullptr;
    Real hb[CU], gd[CU][3];
#pragma unroll
    for (int u = 0; u < CU; ++u) hb[u] = gd[u][0] = gd[u][1] = gd[u][2] = 0;
    for (int k = 0; k < chunks; ++k) {
        const int q0 = k * chunk, q = q0 + lane;
        int ti = 0;
        bool inside = false;
        if (lane < chunk && q < count) {
            const std::int64_t at = static_cast<std::int64_t>(q) * n + j;
            const Real4<Real> e = r.mpairs[at];  // x_i - x_j
            ti = static_cast<int>(e.w);
            const Real length = sqrt(e.x * e.x + e.y * e.y + e.z * e.z);
            Real* st = stage + lane * Stage::stride;
            if (length < s.cutoff) {
                Real dq, chi, slope, f[KB];
                const Real re = effective(m.takeover, ti * types + tj, length, dq);
                envelope(re, s.cutoff, s.inverse_cutoff, chi, slope);
                chebyshev_t<KB, false>(re, s.cutoff, s.inverse_cutoff, f, f);
                st[0] = chi;
                st[1] = e.x;
                st[2] = e.y;
                st[3] = e.z;
#pragma unroll
                for (int b = 0; b < KB; ++b) st[Stage::f + b] = f[b];
                // the harmonics of r_ij = -r_ji
                const Real inverse = -Real(1) / length;
                harmonics_t<LM, false>(e.x * inverse, e.y * inverse, e.z * inverse,
                                       [&](int y, Real value, Real, Real, Real) {
                                           st[Stage::y + y] = value;
                                       });
                inside = chi != Real(0);
            }
            who[lane] = r.mrj[at] % static_cast<std::int32_t>(n);
            inside = inside && who[lane] < r.m;  // the energies of ghosts are others'
            who[chunk + lane] = ti;
        }
        const unsigned pairs = MDAPY_BALLOT(inside);
        MDAPY_SYNC_LANES();
        by_species(pairs, who + chunk, ti, [&](int species, unsigned group) {
            Real cf[CU][KB];
            const Real* coef = s.coef + static_cast<std::int64_t>(species * types + tj) * nb * C;
            lane_coefficients(coef, nb, C, lane, cf);
            for (unsigned g = group; g != 0u; g &= g - 1u) {
                const int t = __ffs(static_cast<int>(g)) - 1;
                const Real* st = stage + t * Stage::stride;
                Real head[4], f[kF], yv[kYs];
                load_pieces(st, head);
                load_pieces(st + Stage::f, f);
                load_pieces(st + Stage::y, yv);
                const Real chi = head[0];
                const Real* bar = layer.bar + static_cast<std::int64_t>(who[t]) * stride;
#pragma unroll
                for (int u = 0; u < CU; ++u) {
                    const int c = lane + kLanes * u;
                    if (c >= C) continue;
                    Real v = 0;
#pragma unroll
                    for (int b = 0; b < KB; ++b) v += f[b] * cf[u][b];
                    Real eb = c < w0 ? bar[c] : Real(0);
#pragma unroll
                    for (int l = 1; l <= LM; ++l) {
                        if (l > l_max || c >= p.widths[l]) continue;
                        const int wl = p.widths[l], o = w0 + p.angular_offset[l];
#pragma unroll
                        for (int mm = 0; mm < 2 * l + 1; ++mm) {
                            eb += bar[o + mm * wl + c] * yv[l * l + mm];
                        }
                    }
                    const Real value = eb * chi * v;
                    hb[u] += value;
                    if (with_directions) {
                        for (int a = 0; a < 3; ++a) gd[u][a] += head[1 + a] * value;
                    }
                }
            }
        });
        MDAPY_SYNC_LANES();
    }
    if (!here) return;
#pragma unroll
    for (int u = 0; u < CU; ++u) {
        const int c = lane + kLanes * u;
        if (c >= s.features) continue;
        layer.hbar[c * r.pitch + j] = c < C ? hb[u] : Real(0);
        if (with_directions) {
            for (int a = 0; a < 3; ++a) {
                directions[(a * s.features + c) * r.pitch + j] = c < C ? gd[u][a] : Real(0);
            }
        }
    }
}

#if !defined(MDAPY_GPU_HIP)
// Message layers in single precision of the shape of the released model (packs):
// the degrees to 3, at most 64 channels of degree 0, 32 of degree 1 and 16 of the
// others.

// The amplitudes G_c of the two channels of a lane for the staged pairs, kAhead
// at a time: read(k, pair) before, then body(pairs, amplitudes), the pairs -1 past
// the last. The coefficients stand in registers over the pairs of a species.
template <class CoefOf, class Read, class Body>
__device__ __forceinline__ void packed_amplitudes(const Message<float>& s, const float* stage,
                                                  int pairs, int lane, CoefOf&& coef_of, Read&& read,
                                                  Body&& body) {
    using P = PackedPair;
    const int mine = lane < pairs ? __float_as_int(stage[lane * P::stride + P::species]) : -1;
    unsigned mask = pairs < 32 ? (1u << pairs) - 1u : ~0u;
    while (mask != 0u) {
        const int species =
            __float_as_int(stage[(__ffs(static_cast<int>(mask)) - 1) * P::stride + P::species]);
        unsigned group = mask & MDAPY_BALLOT(mine == species);
        mask &= ~group;
        float cf[2][kPackedBasis];
        lane_coefficients(coef_of(species), s.basis, s.channels, lane, cf);
        while (group != 0u) {
            int at[P::kAhead];
            float g[P::kAhead][2];
#pragma unroll
            for (int k = 0; k < P::kAhead; ++k) {
                at[k] = group != 0u ? __ffs(static_cast<int>(group)) - 1 : -1;
                group &= group - 1u;
                if (at[k] >= 0) read(k, at[k]);
            }
#pragma unroll
            for (int k = 0; k < P::kAhead; ++k) {
                g[k][0] = g[k][1] = 0.0f;
                if (at[k] < 0) continue;
                float f[round_four(kPackedBasis)];
                load_pieces(stage + at[k] * P::stride + P::f, f);
#pragma unroll
                for (int b = 0; b < kPackedBasis; ++b) {
                    g[k][0] += f[b] * cf[0][b];
                    g[k][1] += f[b] * cf[1][b];
                }
            }
            body(at, g);
        }
    }
}

// (five blocks at once on a processor of the device: at most 96 registers)
__global__ void __launch_bounds__(kBlock, 5) mirap_message_moments_packed(Run<float> r, Tables<float> m,
                                                                       Message<float> s,
                                                                       Layer<float> layer) {
    using P = PackedPair;
    __shared__ __align__(16) float shared[kBlock / kLanes * P::kPairs * P::stride];
    const int warp = static_cast<int>(threadIdx.x) / kLanes;
    const int lane = static_cast<int>(threadIdx.x) % kLanes;
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * (kBlock / kLanes) + warp;
    if (i >= r.m) return;
    const std::int64_t n = r.n;
    float* stage = shared + warp * P::kPairs * P::stride;
    const Program<float>& p = s.p;
    const int ti = r.species[i], types = m.types, C = s.channels;
    const int count = r.nm[i] < r.capm ? r.nm[i] : r.capm;
    const int half_c = lane % P::kHalf;
    float scalar[2] = {0.0f, 0.0f}, vector[3] = {0.0f, 0.0f, 0.0f}, half[P::kHalfY], d2 = 0.0f;
#pragma unroll
    for (int y = 0; y < P::kHalfY; ++y) half[y] = 0.0f;
    for (int q0 = 0; q0 < count; q0 += P::kPairs) {
        // a lane a pair: its radial part and harmonics
        const int q = q0 + lane;
        bool inside = false;
        float chi = 0.0f, f[P::y - P::f] = {}, yv[P::kY + 1] = {};
        int from = 0;
        if (q < count) {
            const std::int64_t at = static_cast<std::int64_t>(q) * n + i;
            const float4 e = r.mpairs[at];
            const float length = sqrtf(e.x * e.x + e.y * e.y + e.z * e.z);
            if (length < s.cutoff) {
                float dq, slope;
                const int pair = ti * types + static_cast<int>(e.w);
                const float re = effective(m.takeover, pair, length, dq);
                envelope(re, s.cutoff, s.inverse_cutoff, chi, slope);
                chebyshev_t<kPackedBasis, false>(re, s.cutoff, s.inverse_cutoff, f, f);
#pragma unroll
                for (int b = 0; b < kPackedBasis; ++b) f[b] *= chi;
                yv[P::kY] = __int_as_float(static_cast<int>(e.w));
                from = r.mrj[at] % static_cast<std::int32_t>(n);
                const float inverse = 1.0f / length;
                harmonics_t<3, false>(e.x * inverse, e.y * inverse, e.z * inverse,
                                      [&](int y, float value, float, float, float) {
                                          if (y > 0) yv[y - 1] = value;
                                      });
                inside = chi != 0.0f;
            }
        }
        // those within the cutoff side by side
        const unsigned mask = MDAPY_BALLOT(inside);
        const int pairs = __popc(mask);
        if (inside) {
            float* st = stage + __popc(mask & ((1u << lane) - 1u)) * P::stride;
            *reinterpret_cast<float4*>(st) =
                make_float4(chi, __int_as_float(from), 0.0f, 0.0f);
#pragma unroll
            for (int b = 0; b < P::y - P::f; b += 4) {
                *reinterpret_cast<float4*>(st + P::f + b) =
                    make_float4(f[b], f[b + 1], f[b + 2], f[b + 3]);
            }
#pragma unroll
            for (int y = 0; y <= P::kY; y += 4) {
                *reinterpret_cast<float4*>(st + P::y + y) =
                    make_float4(yv[y], yv[y + 1], yv[y + 2], yv[y + 3]);
            }
        }
        __syncwarp();
        // a lane two channels: their amplitudes, the features of the neighbor,
        // read for kAhead pairs at a time
        float hc[P::kAhead][2], own[P::kAhead];
        packed_amplitudes(
            s, stage, pairs, lane,
            [&](int species) {
                return s.coef + static_cast<std::int64_t>(ti * types + species) * s.basis * C;
            },
            [&](int k, int t) {
                const float* st = stage + t * P::stride;
                own[k] = st[0];
                lane_features(layer.h, s.features, __float_as_int(st[1]), C, lane, hc[k]);
            },
            [&](const int(&at)[P::kAhead], const float(&g)[P::kAhead][2]) {
#pragma unroll
                for (int k = 0; k < P::kAhead; ++k) {
                    if (at[k] < 0) continue;
                    const float a = g[k][0] * hc[k][0];
                    scalar[0] += a;
                    scalar[1] += g[k][1] * hc[k][1];
                    d2 += own[k] * own[k];
                    float* st = stage + at[k] * P::stride;
                    float y[4];
                    load_channels(st + P::y, y);
#pragma unroll
                    for (int d = 0; d < 3; ++d) vector[d] += y[d] * a;
                    if (lane < P::kHalf) st[P::c + lane] = a;
                }
            });
        __syncwarp();
        for (int t = lane / P::kHalf; t < pairs; t += kLanes / P::kHalf) {
            const float* st = stage + t * P::stride;
            const float a = st[P::c + half_c];
            float y[P::kY + 1];
            load_pieces(st + P::y, y);
#pragma unroll
            for (int k = 0; k < P::kHalfY; ++k) half[k] += y[k + 3] * a;
        }
        __syncwarp();
    }
    // the sums of the lanes of a channel, in a fixed order
#pragma unroll
    for (int k = 0; k < P::kHalfY; ++k) stage[k * kLanes + lane] = half[k];
    __syncwarp();
    const Column<float> raw = column(layer.raw, r.m, i);
    const int w0 = p.widths[0];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        if (lane + kLanes * u < w0) raw[lane + kLanes * u] = scalar[u];
    }
#pragma unroll
    for (int l = 1; l <= 3; ++l) {
        if (l > p.l_max || lane >= p.widths[l]) continue;
        const int wl = p.widths[l], o = w0 + p.angular_offset[l];
#pragma unroll
        for (int mm = 0; mm < 2 * l + 1; ++mm) {
            float sum;
            if (l == 1) {
                sum = vector[mm];
            } else {
                const float* lanes = stage + (l * l + mm - 4) * kLanes + lane;
                sum = lanes[0] + lanes[P::kHalf];
            }
            raw[o + mm * wl + lane] = sum;
        }
    }
    if (lane == 0) raw[s.raw] = d2;
}

// mirap_message_pairs with dE / dh of the neighbors in the same go, in single
// precision: each pair gives its neighbor chi G_c sum_lm bar_i[c, lm] Y_lm, which
// mirap_message_hbar gathers from the rows of bar of all the neighbors of an atom,
// 1.4 KB a pair. Here they are those of the atom of the lanes, in shared memory,
// and the numbers for the neighbors, 64 a pair, are added to their rows of parts
// (channels, n) by atomic operations: as integers, units of kHbarUnit, so that
// their order does not matter. The lanes of a warp, a pair each, put kFlush
// channels into shared memory, those of the pairs within the cutoff side by side,
// and add them pair by pair, neighbors in memory together.
constexpr int kFlush = 16;

// (four blocks at once on a processor of the device: at most 128 registers)
template <bool PL, int G>
__global__ void __launch_bounds__(kBlock, 4) mirap_message_backward(Run<float> r, Tables<float> m,
                                                                 Message<float> s, Layer<float> layer,
                                                                 unsigned long long* parts, int pitch,
                                                                 bool add, bool pieces) {
    constexpr int LM = 3, KB = kPackedBasis, kY = (LM + 1) * (LM + 1);
    const float* takeover = takeover_of<PL>(m);
    extern __shared__ __align__(16) unsigned char shared[];
    const int group = static_cast<int>(threadIdx.x) / G, thread = static_cast<int>(threadIdx.x) % G;
    const int warp = static_cast<int>(threadIdx.x) / kLanes;
    const int lane = static_cast<int>(threadIdx.x) % kLanes;
    const int atoms = static_cast<int>(blockDim.x) / G;
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * atoms + group;
    const std::int64_t n = r.n;
    const bool here = i < r.m;
    // the rows of bar, the sums of the threads, the numbers of the pairs of the warps
    float* bar = reinterpret_cast<float*>(shared) + group * pitch;
    double* sums = reinterpret_cast<double*>(
        shared + stage_offset(static_cast<std::size_t>(atoms) * pitch * sizeof(float)));
    int* who = reinterpret_cast<int*>(sums + 3 * blockDim.x) + warp * kLanes * (1 + kFlush);
    float* held = reinterpret_cast<float*>(who + kLanes);
    if (here) {
        const float* row = layer.bar + i * (s.raw + 1);
        for (int k = thread; k <= s.raw; k += G) bar[k] = row[k];
    }
    MDAPY_SYNC_BLOCK();
    const Program<float>& p = s.p;
    const int ti = here ? r.species[i] : 0, types = m.types, C = s.channels, nb = s.basis;
    const int w0 = p.widths[0], l_max = p.l_max;
    const int count = here ? (r.nm[i] < r.capm ? r.nm[i] : r.capm) : 0;
    const float b2 = here ? bar[s.raw] : 0.0f;
    const auto atoms_n = static_cast<std::int32_t>(n);
    double own[3] = {0.0, 0.0, 0.0};
    float4 e1{};
    std::int32_t place1 = 0;
    if (thread < count) {
        e1 = r.mpairs[static_cast<std::int64_t>(thread) * n + i];
        place1 = r.mrj[static_cast<std::int64_t>(thread) * n + i];
    }
    for (int q = thread; MDAPY_BALLOT(q < count) != 0u; q += G) {
        const float4 e = e1;
        const std::int32_t place = place1, j = place % atoms_n;
        if (q + G < count) {
            const std::int64_t next = static_cast<std::int64_t>(q + G) * n + i;
            e1 = r.mpairs[next];
            place1 = r.mrj[next];
        }
        const int pair = ti * types + static_cast<int>(e.w);
        const float length = sqrtf(e.x * e.x + e.y * e.y + e.z * e.z);
        const bool inside = q < count && length < s.cutoff;
        const unsigned mask = MDAPY_BALLOT(inside);
        const int slot = __popc(mask & ((1u << lane) - 1u)), pairs = __popc(mask);
        if (inside) who[slot] = j;
        const float inverse = 1.0f / length;
        const float u[3] = {e.x * inverse, e.y * inverse, e.z * inverse};
        const float* h = layer.h + static_cast<std::int64_t>(j) * s.features;
        const float* coef = s.coef_q + static_cast<std::int64_t>(pair) * nb * s.coef_pitch;
        float dq = 0.0f, chi = 0.0f, slope = 0.0f, f[KB], df[KB], yv[kY], ha[4];
        if (inside) {
            piece_features(h, 0, C, pieces, ha);
            const float re = effective(takeover, pair, length, dq);
            envelope(re, s.cutoff, s.inverse_cutoff, chi, slope);
            chebyshev_t<KB, true>(re, s.cutoff, s.inverse_cutoff, f, df);
            harmonics_t<LM, false>(u[0], u[1], u[2],
                                   [&](int k, float value, float, float, float) { yv[k] = value; });
        }
        // b = sum_c amp h bar of each harmonic, for its slopes; de the slope along
        // the pair, sum_c damp h (sum_lm bar Y_lm)
        float b[kY], de = 2.0f * b2 * chi * slope;
        bool within = true;
#pragma unroll
        for (int k = 0; k < kY; ++k) b[k] = 0.0f;
        for (int first = 0; first < C; first += kFlush) {
            for (int c0 = first; inside && c0 < first + kFlush && c0 < C; c0 += 4) {
                float hq[4], v[4], dv[4], sum[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    hq[k] = ha[k];
                    v[k] = dv[k] = sum[k] = 0.0f;
                }
                if (c0 + 4 < C) piece_features(h, c0 + 4, C, pieces, ha);
#pragma unroll
                for (int k = 0; k < KB; ++k) {
                    if (k < nb) {
                        float ck[4];
                        load_channels(coef + k * s.coef_pitch + c0, ck);
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            v[c] += f[k] * ck[c];
                            dv[c] += df[k] * ck[c];
                        }
                    }
                }
                float ah[4];
#pragma unroll
                for (int c = 0; c < 4; ++c) ah[c] = chi * v[c] * hq[c];
                const int most = C - c0;  // the piece's channels, four or fewer
#pragma unroll
                for (int l = 0; l <= LM; ++l) {
                    if (l > l_max || c0 >= p.widths[l]) continue;
                    const int wl = p.widths[l], o = l == 0 ? 0 : w0 + p.angular_offset[l];
#pragma unroll
                    for (int mm = 0; mm < 2 * l + 1; ++mm) {
                        float a[4];
                        piece_of(bar + o + mm * wl + c0, pieces, a);
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            if (c < most && c0 + c < wl) {
                                if (l > 0) b[l * l + mm] += ah[c] * a[c];
                                sum[c] += a[c] * (l > 0 ? yv[l * l + mm] : 1.0f);
                            }
                        }
                    }
                }
                float out[4];
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    de += (slope * v[c] + chi * dv[c]) * hq[c] * sum[c];
                    out[c] = chi * v[c] * sum[c];
                    within = within && fabsf(out[c]) <= r.hbar_most;
                }
                *reinterpret_cast<float4*>(held + slot * kFlush + (c0 - first)) =
                    make_float4(out[0], out[1], out[2], out[3]);
            }
            MDAPY_SYNC_LANES();
            const int c = first + lane % kFlush;
            for (int t = lane / kFlush; c < C && t < pairs; t += kLanes / kFlush) {
                const long long value = llrintf(held[t * kFlush + lane % kFlush] *
                                                static_cast<float>(1.0 / kHbarUnit));
                atomicAdd(parts + static_cast<std::int64_t>(who[t]) * C + c,
                          static_cast<unsigned long long>(value));
            }
            MDAPY_SYNC_LANES();
        }
        if (q >= count) continue;
        if (!within) atomicExch(r.wild, 1);
        float g[3] = {0.0f, 0.0f, 0.0f};
        if (inside) {
            float gu[3] = {0.0f, 0.0f, 0.0f};
            harmonics_t<LM, true>(u[0], u[1], u[2], [&](int k, float, float dx, float dy, float dz) {
                if (k == 0) return;
                gu[0] += b[k] * dx;
                gu[1] += b[k] * dy;
                gu[2] += b[k] * dz;
            });
            const float ud = gu[0] * u[0] + gu[1] * u[1] + gu[2] * u[2];
            for (int d = 0; d < 3; ++d) g[d] = (gu[d] - ud * u[d]) * inverse + de * dq * u[d];
        }
        for (int d = 0; d < 3; ++d) own[d] += static_cast<double>(g[d]);
        if (r.pulls != nullptr) {
            if (inside) pull<float>(r, j, make_float4(g[0], g[1], g[2], 0.0f));
            if (r.keep) {
                float4& out = r.tmb[static_cast<std::int64_t>(q) * n + i];
                out = add ? make_float4(out.x + g[0], out.y + g[1], out.z + g[2], 0.0f)
                          : make_float4(g[0], g[1], g[2], 0.0f);
            }
            continue;
        }
        const int back = r.mwhere[place];
        if (back >= 0) {
            float4& out = r.tmb[static_cast<std::int64_t>(back) * n + j];
            out = add ? make_float4(out.x + g[0], out.y + g[1], out.z + g[2], 0.0f)
                      : make_float4(g[0], g[1], g[2], 0.0f);
        }
        // a ghost has no energy here, and writes nothing at its pairs
        if (!add && j >= r.m) r.tmb[static_cast<std::int64_t>(q) * n + i] = float4{};
    }
    for (int d = 0; d < 3; ++d) sums[3 * threadIdx.x + d] = own[d];
    MDAPY_SYNC_BLOCK();
    if (here && thread == 0) {
        const double* mine = sums + 3 * G * group;
        for (int d = 0; d < 3; ++d) {
            double total = 0.0;
            for (int k = 0; k < G; ++k) total += mine[3 * k + d];
            r.fm[d * n + i] = add ? r.fm[d * n + i] + total : total;
        }
    }
}

// The sums of its atomic operations, (channels, n), as hbar (features, n).
__global__ void mirap_message_sums(std::int64_t n, std::int64_t pitch, int channels, int features,
                                   const unsigned long long* parts, float* hbar) {
    const std::int64_t e = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= n * features) return;
    const std::int64_t j = e / features;
    const int c = static_cast<int>(e % features);
    hbar[c * pitch + j] =
        c < channels ? static_cast<float>(static_cast<double>(static_cast<long long>(
                                              parts[j * channels + c])) * kHbarUnit)
                     : 0.0f;
}
#endif

// Calls f(LM, KB, CU) with the bounds of a message layer as constants: its
// degree, its radial functions and the channels of a lane.
template <class F>
void with_message_bounds(const MirapMessage& s, F&& f) {
    const int widest = std::max(s.channels, s.features);
    const auto by_channels = [&](auto degree, auto basis) {
        if (widest <= 2 * kLanes) {
            f(degree, basis, std::integral_constant<int, 2>{});
        } else {
            f(degree, basis, std::integral_constant<int, kMaxChannels / kLanes>{});
        }
    };
    const auto by_basis = [&](auto degree) {
        if (s.basis <= 8) {
            by_channels(degree, std::integral_constant<int, 8>{});
        } else {
            by_channels(degree, std::integral_constant<int, kMaxBasis>{});
        }
    };
    if (s.readout.l_max <= 3) {
        by_basis(std::integral_constant<int, 3>{});
    } else if (s.readout.l_max == 4) {
        by_basis(std::integral_constant<int, 4>{});
    } else {
        by_basis(std::integral_constant<int, kMirapMaxL>{});
    }
}

// The shared memory of a block of the message kernels with a warp per atom.
constexpr std::size_t kStageBytes = 32 * 1024;

// The pairs a warp of those kernels stages at a time, stride numbers each.
template <class Real>
int chunk_of(int stride) {
    const std::size_t pair = stride * sizeof(Real) + 2 * sizeof(int);
    const auto fit = static_cast<int>(kStageBytes / ((kBlock / kLanes) * pair));
    return std::max(1, std::min(kLanes, fit));
}

template <class Real>
std::size_t stage_bytes(int stride, int chunk) {
    return static_cast<std::size_t>(kBlock / kLanes) * chunk *
           (stride * sizeof(Real) + 2 * sizeof(int));
}

// Whether mirap_message_pairs of a message layer reads the features and
// the rows of bar a piece of 16 bytes at a time: the rows of the features
// and each row of bar of whole pieces, the channels within the features.
template <class Real>
bool pieces_of(const Message<Real>& s) {
    constexpr int kQ = static_cast<int>(16 / sizeof(Real));
    bool whole = s.features % kQ == 0 && s.channels <= s.features && s.p.widths[0] % kQ == 0;
    for (int l = 1; l <= s.p.l_max; ++l) whole = whole && s.p.widths[l] % kQ == 0;
    return whole;
}

}  // namespace

namespace mirap_detail {

template <class Real>
void launch_message_moments(const Run<Real>& r, const Tables<Real>& t, const Message<Real>& s,
                            const Layer<Real>& v, const calculators::MirapMessage& source) {
    const std::int64_t n = r.m;
    constexpr int kWarps = kBlock / kLanes;
    const auto warps = static_cast<unsigned>((n + kWarps - 1) / kWarps);
    with_message_bounds(source, [&](auto degree, auto basis, auto channels) {
        constexpr int LM = decltype(degree)::value, KB = decltype(basis)::value;
#if !defined(MDAPY_GPU_HIP)
        if constexpr (std::is_same_v<Real, float>) {
            if (packs(s)) {
                mirap_message_moments_packed<<<warps, kBlock>>>(r, t, s, v);
                MDAPY_LAUNCHED();
                return;
            }
        }
#endif
        constexpr int stride = MessageStage<LM, KB>::stride;
        const int chunk = chunk_of<Real>(stride);
        mirap_message_moments<Real, LM, KB, decltype(channels)::value>
            <<<warps, kBlock, stage_bytes<Real>(stride, chunk)>>>(r, t, s, v, chunk);
        MDAPY_LAUNCHED();
    });
}

template <class Real>
void launch_message_readout(const Run<Real>& r, const Message<Real>& s, const Layer<Real>& v) {
    mirap_message_readout<Real><<<blocks(r.m), kBlock>>>(r, s, v);
    MDAPY_LAUNCHED();
}

// (MDAPY_LAUNCHED with that of the readouts by teams, in the class)
template <class Real>
void launch_message_readout_backward(const Run<Real>& r, const Message<Real>& s,
                                     const Layer<Real>& v) {
    mirap_message_readout_backward<Real><<<blocks(r.m), kBlock>>>(r, s, v);
}

template <class Real>
void launch_message_slopes(const Run<Real>& r, const Tables<Real>& t, const Message<Real>& s,
                           const Layer<Real>& v, const calculators::MirapMessage& source, bool add,
                           Real* directions,
                           [[maybe_unused]] Buffer<unsigned long long>& hbar_parts) {
    const std::int64_t n = r.m;
    // the rows of bar of the groups of a warp on other banks: an odd
    // pitch, with pieces a multiple of a piece that is not of 32 banks
    const bool pieces = pieces_of(s);
    constexpr int kQ = static_cast<int>(16 / sizeof(Real));
    int pitch = (s.raw + 1) | 1;
    if (pieces) {
        pitch = (s.raw + 1 + kQ - 1) / kQ * kQ;
        if (pitch * sizeof(Real) % 128 == 0) pitch += kQ;
    }
    const auto row_bytes = static_cast<std::size_t>(pitch) * sizeof(Real);
    const int lanes = few(n) && t.takeover == nullptr ? kManyLanes : kGroup;
    const std::size_t room = std::min<std::size_t>(kBlock / lanes, kStageBytes / row_bytes);
    const int atoms = static_cast<int>(std::max<std::size_t>(1, room));
    const auto groups = static_cast<unsigned>((n + atoms - 1) / atoms);
    // the rows, then the sums of the lanes
    const std::size_t pair_bytes = stage_offset(atoms * row_bytes) +
                                   static_cast<std::size_t>(atoms) * lanes * 3 * sizeof(double);
    constexpr int kWarps = kBlock / kLanes;
    const auto warps = static_cast<unsigned>((r.n + kWarps - 1) / kWarps);
    with_message_bounds(source, [&](auto degree, auto basis, auto channels) {
        constexpr int LM = decltype(degree)::value, KB = decltype(basis)::value;
#if !defined(MDAPY_GPU_HIP)
        if constexpr (std::is_same_v<Real, float>) {
            if (packs(s) && directions == nullptr) {
                const std::int64_t count = r.n * s.channels;
                hbar_parts.resize(static_cast<std::size_t>(count));
                hbar_parts.zero();
                // a warp more of shared memory: its numbers for the neighbors
                const std::size_t held = kLanes * (1 + kFlush) * sizeof(float);
                const std::size_t least = std::max<std::size_t>(1, kLanes / lanes);
                std::size_t most = least;
                while (2 * most * lanes <= kBlock &&
                       stage_offset(2 * most * row_bytes) +
                               2 * most * lanes * (3 * sizeof(double) + held / kLanes) <=
                           kStageBytes) {
                    most *= 2;
                }
                const std::size_t bytes = stage_offset(most * row_bytes) +
                                          most * lanes * (3 * sizeof(double) + held / kLanes);
                const auto teams = static_cast<unsigned>((n + most - 1) / most);
                const auto run = [&](auto kernel) {
                    kernel<<<teams, static_cast<unsigned>(most * lanes), bytes>>>(
                        r, t, s, v, hbar_parts.data(), pitch, add, pieces);
                };
                if (t.takeover != nullptr) {
                    run(mirap_message_backward<false, kGroup>);
                } else if (lanes == kGroup) {
                    run(mirap_message_backward<true, kGroup>);
                } else {
                    run(mirap_message_backward<true, kManyLanes>);
                }
                MDAPY_LAUNCHED();
                mirap_message_sums<<<blocks(r.n * s.features), kBlock>>>(
                    r.n, r.pitch, s.channels, s.features, hbar_parts.data(), v.hbar);
                MDAPY_LAUNCHED();
                return;
            }
        }
#endif
        // a model with a takeover with the widest bounds (see radial_cutoff)
        const auto pairs = [&](auto kernel) {
            kernel<<<groups, atoms * lanes, pair_bytes>>>(r, t, s, v, pitch, add, pieces);
        };
        if (t.takeover != nullptr) {
            pairs(mirap_message_pairs<Real, kMirapMaxL, kMaxBasis, false, kGroup>);
        } else if (lanes == kGroup) {
            pairs(mirap_message_pairs<Real, LM, KB, true, kGroup>);
        } else {
            pairs(mirap_message_pairs<Real, LM, KB, true, kManyLanes>);
        }
        MDAPY_LAUNCHED();
        constexpr int stride = MessageStage<LM, KB>::stride;
        const int chunk = chunk_of<Real>(stride);
        mirap_message_hbar<Real, LM, KB, decltype(channels)::value>
            <<<warps, kBlock, stage_bytes<Real>(stride, chunk)>>>(r, t, s, v, directions,
                                                                  chunk);
        MDAPY_LAUNCHED();
    });
}

template void launch_message_moments<float>(const Run<float>&, const Tables<float>&,
                              const Message<float>&, const Layer<float>&,
                              const calculators::MirapMessage&);
template void launch_message_moments<double>(const Run<double>&, const Tables<double>&,
                              const Message<double>&, const Layer<double>&,
                              const calculators::MirapMessage&);
template void launch_message_readout<float>(const Run<float>&, const Message<float>&,
                              const Layer<float>&);
template void launch_message_readout<double>(const Run<double>&, const Message<double>&,
                              const Layer<double>&);
template void launch_message_readout_backward<float>(const Run<float>&, const Message<float>&,
                              const Layer<float>&);
template void launch_message_readout_backward<double>(const Run<double>&, const Message<double>&,
                              const Layer<double>&);
template void launch_message_slopes<float>(const Run<float>&, const Tables<float>&,
                              const Message<float>&, const Layer<float>&,
                              const calculators::MirapMessage&, bool, float*,
                              Buffer<unsigned long long>&);
template void launch_message_slopes<double>(const Run<double>&, const Tables<double>&,
                              const Message<double>&, const Layer<double>&,
                              const calculators::MirapMessage&, bool, double*,
                              Buffer<unsigned long long>&);

}  // namespace mirap_detail

}  // namespace mdapy::cuda
