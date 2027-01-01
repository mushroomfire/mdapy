// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The class of MIRAP on the device (cuda/mirap.cu), with the kernels of the
// readouts of the local descriptor and of the fitting net, compiled in single
// precision by mirap.cu and in double by mirap_double.cu, side by side.

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "calculators/mirap.h"
#include "cuda/atoms.cuh"
#include "cuda/mirap_detail.cuh"
#include "cuda/mirap_terms.cuh"
#include "cuda/mirap_x/net.h"
#include "cuda/neighbors.cuh"
#include "cuda/products.cuh"
#include "cuda/tensor_products.cuh"
#include "cuda/vendor_products.cuh"
#include "cuda/warpgroup_products.cuh"
#if defined(MDAPY_MIRAP_READOUTS)
#include "cuda/mirap_readouts/readouts.h"
#endif

namespace mdapy::cuda {

namespace {

// The normalized moments of an atom from its sums: a0, x, s0 and sa; z and
// inter.
template <class Real>
__device__ inline void local_state(const Tables<Real>& m, int ti, Column<Real> raw,
                                   Column<Real> w, const Layout& L, Real& s0, Real& sa) {
    const Program<Real>& p = m.p;
    const int types = m.types, kr = m.basis, w0 = p.widths[0], size = p.angular_size;
    const Column<Real> sums = raw + (size + 2), a0 = w + L.a0, x = w + L.x;
    s0 = sqrt(raw[size] + Real(0.25));
    sa = sqrt(raw[size + 1] + Real(0.25));
    for (int c = 0; c < w0; ++c) {
        Real s = 0;
        for (int b = 0; b < types; ++b) {
            const Real* coef =
                m.coef_radial + static_cast<std::int64_t>(ti * types + b) * kr * w0 + c;
            for (int k = 0; k < kr; ++k) {
                const Real g = sums[b * kr + k];
                if (g != Real(0)) s += g * coef[k * w0];
            }
        }
        a0[c] = s / s0;
    }
    for (int k = 0; k < size; ++k) x[k] = raw[k] / sa;
    mix_forward(p, x, w + L.z, w + L.inter);
}

// The scaled local descriptor of each atom, the first dim columns of its
// input.
template <class Real>
__global__ void mirap_readout(Run<Real> r, Tables<Real> m) {
    const std::int64_t i = atom_index();
    if (i >= r.m) return;
    const Program<Real>& p = m.p;
    const Layout& L = r.layout;
    const Column<Real> w = column(r.work, r.m, i), input = column(r.input, r.pitch, i);
    Real s0, sa;
    local_state(m, r.species[i], column(r.raw, r.m, i), w, L, s0, sa);
    features_forward(p, w + L.a0, w + L.z, w + L.inter, input);
    if (p.f_s0 >= 0) {
        input[p.f_s0] = s0;
        input[p.f_sa] = sa;
    }
    for (int k = 0; k < p.dim; ++k) input[k] = (input[k] - m.q_mean[k]) * m.q_inv_std[k];
}

// From bar = dE / d (scaled descriptor), its first dim columns, the
// derivatives of the energy by the sums of each atom: the angular ones into
// abar, the radial ones into the row of the atom in radj, for each species b
// of neighbors dE / d (sum chi^2) then dE / d (radial sums of b), which the
// neighbors of species b read.
template <class Real>
__global__ void mirap_readout_backward(Run<Real> r, Tables<Real> m, Real* bar_of) {
    const std::int64_t i = atom_index();
    if (i >= r.m) return;
    const std::int64_t n = r.m;
    const Program<Real>& p = m.p;
    const Layout& L = r.layout;
    const int ti = r.species[i], types = m.types, kr = m.basis, w0 = p.widths[0];
    const int size = p.angular_size;
    const Column<Real> w = column(r.work, n, i), abar = column(r.abar, n, i);
    const Column<Real> bar = column(bar_of, r.pitch, i);
    Real s0, sa;
    local_state(m, ti, column(r.raw, n, i), w, L, s0, sa);
    const Column<Real> out = w + L.out, a0 = w + L.a0, a0b = w + L.a0b, x = w + L.x;
    const Column<Real> xb = w + L.xb;
    for (int k = 0; k < p.dim; ++k) out[k] = bar[k] * m.q_inv_std[k];
    features_backward(p, w + L.z, w + L.inter, out, w + L.zb, w + L.ib, xb);
    for (int c = 0; c < w0; ++c) a0b[c] = c < p.scalars ? out[c] : Real(0);
    Real s0b = p.f_s0 >= 0 ? out[p.f_s0] : Real(0);
    Real sab = p.f_sa >= 0 ? out[p.f_sa] : Real(0);
    Real t0 = 0, ta = 0;
    for (int c = 0; c < w0; ++c) t0 += a0b[c] * a0[c];
    for (int k = 0; k < size; ++k) ta += xb[k] * x[k];
    s0b -= t0 / s0;
    sab -= ta / sa;
    for (int c = 0; c < w0; ++c) a0b[c] /= s0;
    for (int k = 0; k < size; ++k) abar[k] = xb[k] / sa;
    abar[size] = Real(0.5) * sab / sa;
    const Real d0b = Real(0.5) * s0b / s0;
    const int rp = radj_pitch(kr);
    Real* radj = r.radj + i * types * rp;
    for (int b = 0; b < types; ++b) {
        const Real* coef = m.coef_radial + static_cast<std::int64_t>(ti * types + b) * kr * w0;
        Real* row = radj + b * rp;
        row[0] = d0b;
        for (int k = 0; k < kr; ++k) {
            Real s = 0;
            for (int c = 0; c < w0; ++c) s += a0b[c] * coef[k * w0 + c];
            row[1 + k] = s;
        }
    }
}

// The entries of phase phase of the slots of this warp into their sums.
template <int S, int Lanes, class Real>
__device__ __forceinline__ void team_adjoints(const Team<Real>& tm, int phase,
                                              const unsigned char* vb, int warp, int lane,
                                              const TeamStream<Real>& st, Real (&sums)[S]) {
    const int* at = tm.bwd_at + phase * team_warps<Lanes>() + warp;
    const int r0 = at[0], r1 = at[1];
    const int q = r0 == 0 ? 0 : __ldg(tm.runs + r0 - 1).y;
    const auto store = [&](int slot, Real sum) {
#pragma unroll
        for (int s = 0; s < S; ++s) {
            if (s == slot) sums[s] += sum;
        }
    };
    team_stream<true, Lanes>(tm.bwd, tm.bwd_c, tm.runs, r0, r1, q, vb, lane, st, store);
}

// The sums of this warp's slots whose rows pick takes into their rows.
template <int S, int Lanes, class Real, class Pick>
__device__ __forceinline__ void team_place(const Team<Real>& tm, Real* vl, int warp,
                                           const Real (&sums)[S], Pick&& pick) {
    const int* rows = tm.slot_row + warp * S;
#pragma unroll
    for (int s = 0; s < S; ++s) {
        const int row = rows[s];
        if (row >= 0 && pick(row)) vl[row * Lanes] = sums[s];
    }
}

// Backwards through the products, from dE / dq(f) of the lane's atom
// (feature f) to dE / dZ in the rows of Z (the values of Z and of the
// coupled components replaced), staged after the values. Ends with the
// block's barrier.
template <int S, int Lanes, class Real, class Bar>
__device__ inline void team_backward(const Program<Real>& p, const Team<Real>& tm, Real* v,
                                     int warp, int lane, const TeamStream<Real>& st, Bar&& bar) {
    constexpr int warps = team_warps<Lanes>();
    Real sums[S];
#pragma unroll
    for (int s = 0; s < S; ++s) sums[s] = 0;
    Real* vl = v + lane;
    const auto* vb = reinterpret_cast<const unsigned char*>(vl);
    Real* stage = vl + tm.rows * Lanes;
    for (int phase = 0; phase < tm.phases; ++phase) {
        const int f0 = tm.stage_at[phase], f1 = tm.stage_at[phase + 1];
#pragma unroll 4
        for (int j = f0 + warp; j < f1; j += warps) {
            stage[(j - f0) * Lanes] = bar(__ldg(tm.stage_f + j));
        }
        MDAPY_SYNC_BLOCK();
        team_adjoints<S, Lanes>(tm, phase, vb, warp, lane, st, sums);
        MDAPY_SYNC_BLOCK();
    }
    const int coupled = p.z_size;
    team_place<S, Lanes>(tm, vl, warp, sums, [&](int row) { return row >= coupled; });
    MDAPY_SYNC_BLOCK();
    team_adjoints<S, Lanes>(tm, tm.phases, vb, warp, lane, st, sums);
    MDAPY_SYNC_BLOCK();
    team_place<S, Lanes>(tm, vl, warp, sums, [&](int row) { return row < coupled; });
    MDAPY_SYNC_BLOCK();
    // through the probes into the mixed moments
    int at = 0;
    for (int l = 1; l <= p.l_max; ++l) {
        if (p.probe_identity[l]) continue;
        const int w = p.widths[l], k_count = p.ranks[l], zo = p.mixed_offset[l];
        const int po = p.probe_offset[l], items = (2 * l + 1) * w;
        const Real* probe = p.probe + p.probe_start[l];
        for (int t = team_first<Lanes>(at, warp); t < items; t += warps) {
            const int m = t / w, c = t - m * w;
            Real s = 0;
            for (int k = 0; k < k_count; ++k) {
                s += vl[(po + m * k_count + k) * Lanes] * __ldg(probe + c * k_count + k);
            }
            vl[(zo + m * w + c) * Lanes] += s;
        }
        at += items;
    }
    MDAPY_SYNC_BLOCK();
}

// Through the mix of the degrees: dE / dx(k) of the lane's atom from dE /
// d (mixed moments) in their rows, each (l, m) by a warp, to emit(k, dE /
// dx(k)).
template <int Lanes, class Real, class Emit>
__device__ inline void team_unmix(const Program<Real>& p, const Real* v, int warp, int lane,
                                  Emit&& emit) {
    constexpr int warps = team_warps<Lanes>();
    int group = 0;
    for (int l = 1; l <= p.l_max; ++l) {
        const int w = p.widths[l], zo = p.mixed_offset[l], xo = p.angular_offset[l];
        const Real* mix = p.mix + p.mix_start[l];
        for (int m = team_first<Lanes>(group, warp); m < 2 * l + 1; m += warps) {
            const Real* row = v + (zo + m * w) * Lanes + lane;
            for (int c = 0; c < w; ++c) {
                Real s = row[c * Lanes];
                const Real* mc = mix + c * w;
                for (int c2 = 0; c2 < w; ++c2) s += __ldg(mc + c2) * row[c2 * Lanes];
                emit(xo + m * w + c, s);
            }
        }
        group += 2 * l + 1;
    }
}

// The sum of a number of each warp of a team, for each lane, through the
// rows from scratch (as many). Ends with the block's barrier
// before and after.
template <int Lanes, class Real>
__device__ inline Real team_total(Real value, Real* scratch, int warp, int lane) {
    scratch[warp * Lanes + lane] = value;
    MDAPY_SYNC_BLOCK();
    Real total = 0;
    for (int w = 0; w < team_warps<Lanes>(); ++w) total += scratch[w * Lanes + lane];
    MDAPY_SYNC_BLOCK();
    return total;
}

// mirap_readout by teams.
template <class Real, int Width, int Lanes>
__global__ void __launch_bounds__(kTeamThreads, team_blocks<Real>(Width))
    mirap_team_readout(Run<Real> r, Tables<Real> m, Team<Real> tm) {
    extern __shared__ __align__(16) unsigned char shared[];
    Real* v = reinterpret_cast<Real*>(shared + team_stream_bytes<Real, Lanes>());
    const int lane = static_cast<int>(threadIdx.x) % Lanes;
    const int warp = static_cast<int>(threadIdx.x) / Lanes;
    const TeamStream<Real> st = team_stream_of<Real, Lanes>(shared, warp);
    bool here = false;
    const std::int64_t n = r.m, i = team_atom<Lanes>(n, lane, here);
    const Program<Real>& p = m.p;
    const int size = p.angular_size;
    const Column<Real> raw = column(r.raw, n, i), input = column(r.input, r.pitch, i);
    const Real s0 = sqrt(raw[size] + Real(0.25)), sa = sqrt(raw[size + 1] + Real(0.25));
    const int ti = r.species[i];
    Real* vl = v + lane;
    const auto* vb = reinterpret_cast<const unsigned char*>(vl);
    if (warp == 0) vl[tm.one * Lanes] = 1;
    for (int c = warp; c < p.scalars; c += team_warps<Lanes>()) {
        const Real a0 = radial_channel(m, ti, raw, c) / s0;
        if (here) input[c] = (a0 - m.q_mean[c]) * m.q_inv_std[c];
    }
    if (warp == 0 && here && p.f_s0 >= 0) {
        input[p.f_s0] = (s0 - m.q_mean[p.f_s0]) * m.q_inv_std[p.f_s0];
        input[p.f_sa] = (sa - m.q_mean[p.f_sa]) * m.q_inv_std[p.f_sa];
    }
    team_mix<Width, Lanes>(p, v, warp, lane, [&](int k) { return raw[k] / sa; });
    team_products<Lanes>(tm, 0, vb, warp, lane, st,
                         [&](int k, Real s) { vl[(p.z_size + k) * Lanes] = s; });
    MDAPY_SYNC_BLOCK();
    team_products<Lanes>(tm, 1, vb, warp, lane, st, [&](int f, Real s) {
        if (here) input[f] = (s - m.q_mean[f]) * m.q_inv_std[f];
    });
}

// mirap_readout_backward by teams.
template <class Real, class Shape, int Lanes>
__global__ void __launch_bounds__(kTeamThreads, team_blocks<Real>(Shape::most))
    mirap_team_readout_backward(Run<Real> r, Tables<Real> m, Team<Real> tm, Real* bar_of) {
    extern __shared__ __align__(16) unsigned char shared[];
    Real* v = reinterpret_cast<Real*>(shared + team_stream_bytes<Real, Lanes>());
    const int lane = static_cast<int>(threadIdx.x) % Lanes;
    const int warp = static_cast<int>(threadIdx.x) / Lanes;
    const TeamStream<Real> st = team_stream_of<Real, Lanes>(shared, warp);
    bool here = false;
    const std::int64_t n = r.m, i = team_atom<Lanes>(n, lane, here);
    const Program<Real>& p = m.p;
    const int size = p.angular_size, types = m.types, kr = m.basis, w0 = p.widths[0];
    const Column<Real> raw = column(r.raw, n, i), bar = column(bar_of, r.pitch, i);
    const Column<Real> abar = column(r.abar, n, i);
    const Real s0 = sqrt(raw[size] + Real(0.25)), sa = sqrt(raw[size + 1] + Real(0.25));
    const int ti = r.species[i];
    Real* vl = v + lane;
    const auto* vb = reinterpret_cast<const unsigned char*>(vl);
    if (warp == 0) vl[tm.one * Lanes] = 1;
    team_mix<Shape::width, Lanes>(p, v, warp, lane, [&](int k) { return raw[k] / sa; });
    team_products<Lanes>(tm, 0, vb, warp, lane, st,
                         [&](int k, Real s) { vl[(p.z_size + k) * Lanes] = s; });
    MDAPY_SYNC_BLOCK();
    team_backward<Shape::slots, Lanes>(p, tm, v, warp, lane, st,
                                       [&](int f) { return bar[f] * m.q_inv_std[f]; });
    Real ta = 0;
    team_unmix<Lanes>(p, v, warp, lane, [&](int k, Real xb) {
        ta += xb * (raw[k] / sa);
        if (here) abar[k] = xb / sa;
    });
    // the scalars: dE / d a0 of each channel, over s0, into rows from the
    // stage for the radial sums
    Real* scratch = v + tm.rows * Lanes;
    Real* scalars = scratch + team_warps<Lanes>() * Lanes;
    Real t0 = 0;
    for (int c = warp; c < w0; c += team_warps<Lanes>()) {
        Real a0b = 0;
        if (c < p.scalars) {
            a0b = bar[c] * m.q_inv_std[c];
            t0 += a0b * (radial_channel(m, ti, raw, c) / s0);
        }
        scalars[c * Lanes + lane] = a0b / s0;
    }
    ta = team_total<Lanes>(ta, scratch, warp, lane);
    t0 = team_total<Lanes>(t0, scratch, warp, lane);
    Real s0b = p.f_s0 >= 0 ? bar[p.f_s0] * m.q_inv_std[p.f_s0] : Real(0);
    Real sab = p.f_sa >= 0 ? bar[p.f_sa] * m.q_inv_std[p.f_sa] : Real(0);
    s0b -= t0 / s0;
    sab -= ta / sa;
    if (warp == 0 && here) abar[size] = Real(0.5) * sab / sa;
    const Real d0b = Real(0.5) * s0b / s0;
    const int rp = radj_pitch(kr);
    Real* radj = r.radj + i * types * rp;
    for (int o = warp; o < types * (kr + 1); o += team_warps<Lanes>()) {
        const int b = o / (kr + 1), k = o % (kr + 1) - 1;
        Real s = d0b;
        if (k >= 0) {
            const Real* coef =
                m.coef_radial + static_cast<std::int64_t>(ti * types + b) * kr * w0 + k * w0;
            s = 0;
            for (int c = 0; c < w0; ++c) s += scalars[c * Lanes + lane] * coef[c];
        }
        if (here) radj[b * rp + k + 1] = s;
    }
}

// mirap_message_readout by teams.
template <class Real, int Width, int Lanes>
__global__ void __launch_bounds__(kTeamThreads, team_blocks<Real>(Width))
    mirap_team_message_readout(Run<Real> r, Message<Real> s, Layer<Real> layer, Team<Real> tm) {
    extern __shared__ __align__(16) unsigned char shared[];
    Real* v = reinterpret_cast<Real*>(shared + team_stream_bytes<Real, Lanes>());
    const int lane = static_cast<int>(threadIdx.x) % Lanes;
    const int warp = static_cast<int>(threadIdx.x) / Lanes;
    const TeamStream<Real> st = team_stream_of<Real, Lanes>(shared, warp);
    bool here = false;
    const std::int64_t n = r.m, i = team_atom<Lanes>(n, lane, here);
    const Program<Real>& p = s.p;
    const int w0 = p.widths[0];
    const Column<Real> raw = column(layer.raw, n, i);
    const Column<Real> input = column(r.input, r.pitch, i) + s.offset;
    const Real is = Real(1) / sqrt(raw[s.raw] + Real(0.25));
    Real* vl = v + lane;
    const auto* vb = reinterpret_cast<const unsigned char*>(vl);
    if (warp == 0) vl[tm.one * Lanes] = 1;
    for (int c = warp; c < p.scalars; c += team_warps<Lanes>()) {
        if (here) input[c] = (raw[c] * is - s.mean[c]) * s.inv_std[c];
    }
    team_mix<Width, Lanes>(p, v, warp, lane, [&](int k) { return raw[w0 + k] * is; });
    team_products<Lanes>(tm, 0, vb, warp, lane, st,
                         [&](int k, Real sum) { vl[(p.z_size + k) * Lanes] = sum; });
    MDAPY_SYNC_BLOCK();
    team_products<Lanes>(tm, 1, vb, warp, lane, st, [&](int f, Real sum) {
        if (here) input[f] = (sum - s.mean[f]) * s.inv_std[f];
    });
}

// mirap_message_readout_backward by teams.
template <class Real, class Shape, int Lanes>
__global__ void __launch_bounds__(kTeamThreads, team_blocks<Real>(Shape::most))
    mirap_team_message_readout_backward(Run<Real> r, Message<Real> s, Layer<Real> layer,
                                        Team<Real> tm) {
    extern __shared__ __align__(16) unsigned char shared[];
    Real* v = reinterpret_cast<Real*>(shared + team_stream_bytes<Real, Lanes>());
    const int lane = static_cast<int>(threadIdx.x) % Lanes;
    const int warp = static_cast<int>(threadIdx.x) / Lanes;
    const TeamStream<Real> st = team_stream_of<Real, Lanes>(shared, warp);
    bool here = false;
    const std::int64_t n = r.m, i = team_atom<Lanes>(n, lane, here);
    const Program<Real>& p = s.p;
    const int w0 = p.widths[0];
    const Column<Real> raw = column(layer.raw, n, i);
    const Column<Real> qbar = column(r.input_bar, r.pitch, i) + s.offset;
    Real* out = layer.bar + i * (s.raw + 1);
    const Real is = Real(1) / sqrt(raw[s.raw] + Real(0.25));
    Real* vl = v + lane;
    const auto* vb = reinterpret_cast<const unsigned char*>(vl);
    if (warp == 0) vl[tm.one * Lanes] = 1;
    team_mix<Shape::width, Lanes>(p, v, warp, lane, [&](int k) { return raw[w0 + k] * is; });
    team_products<Lanes>(tm, 0, vb, warp, lane, st,
                         [&](int k, Real sum) { vl[(p.z_size + k) * Lanes] = sum; });
    MDAPY_SYNC_BLOCK();
    team_backward<Shape::slots, Lanes>(p, tm, v, warp, lane, st,
                                       [&](int f) { return qbar[f] * s.inv_std[f]; });
    Real total = 0;
    team_unmix<Lanes>(p, v, warp, lane, [&](int k, Real xb) {
        total += xb * (raw[w0 + k] * is);
        if (here) out[w0 + k] = xb * is;
    });
    for (int c = warp; c < w0; c += team_warps<Lanes>()) {
        const Real ab = c < p.scalars ? qbar[c] * s.inv_std[c] : Real(0);
        total += ab * (raw[c] * is);
        if (here) out[c] = ab * is;
    }
    total = team_total<Lanes>(total, v + tm.rows * Lanes, warp, lane);
    if (warp == 0 && here) out[s.raw] = -Real(0.5) * total * is * is;
}

// The team readout of a program: of kLanes atoms, or, where the shared memory
// does not hold their values, of fewer (least_lanes); at most largest.
// A readout that just fits stages its features in many phases, each with two
// barriers. On a V100 such models, of up to 31 phases, are still the faster the
// larger the team, and two to three times as fast as by a thread per atom at 6912
// atoms; on an RTX A2000, slow in double, at worst 7 % slower.
template <class Real>
void plan_team(const MirapProgram& p, bool local, int largest, std::size_t shared,
               std::size_t most, TeamReadout<Real>& out) {
    each_team<Real>([&](auto lanes) {
        constexpr int Lanes = decltype(lanes)::value;
        if (largest >= Lanes) team_readout<Real, Lanes>(p, local, shared, most, out);
        return out.ok;
    });
}

template <class Real>
__device__ __forceinline__ Real product_slope(Real z) {
    const Real s = product_sigmoid(z);
    return s * (Real(1) + z * (Real(1) - s));
}

// More stores of the products (products.cuh), as AddBias of mirap_terms.cuh.

// The last layer without the energies: in place of its z, dE / dz = w_out
// of the species times the slope at z (z as AddBias writes it), the output
// layer of mirap_fit_top in the store, with the same arithmetic.
template <class Real>
struct TopSlope {
    Real* z;
    const Real* bias;
    const Real* w_out;
    const std::int32_t* species;
    std::int64_t pitch;
    int width;
    bool typed;
    struct Four {
        Real* z;
        const Real* bias;
        const Real* w_out;
        SpeciesRows rows;
        std::int64_t pitch;
        int count;
        bool typed;
        __device__ void operator()(const Real (&s)[4], int c) const {
            Real out[4];
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                const Real v = s[x] + bias[(typed ? rows.at[x] : 0) + c];
                out[x] = w_out[rows.at[x] + c] * product_slope(v);
            }
            put_four(z + c * pitch, count, out);
        }
    };
    __device__ Four rows(std::int64_t i, int count) const {
        return {z + i, bias, w_out, SpeciesRows(species, i, count, width), pitch, count, typed};
    }
};

// dE / dz of the layer below, in place of its z.
template <class Real>
struct BySlope {
    Real* z;
    std::int64_t pitch;
    struct Four {
        Real* z;
        std::int64_t pitch;
        int count;
        __device__ void operator()(const Real (&s)[4], int c) const {
            Real* p = z + c * pitch;
            Real v[4];
            get_four(p, count, v);
#pragma unroll
            for (int x = 0; x < 4; ++x) v[x] = s[x] * product_slope(v[x]);
            put_four(p, count, v);
        }
    };
    __device__ Four rows(std::int64_t i, int count) const { return {z + i, pitch, count}; }
};

// dE / d input, with the linear term of the species of the atom.
template <class Real>
struct ToInputs {
    Real* xbar;
    const Real* linear;
    const std::int32_t* species;
    std::int64_t pitch;
    int inputs;
    struct Four {
        Real* xbar;
        const Real* linear;
        SpeciesRows rows;
        std::int64_t pitch;
        int count;
        __device__ void operator()(const Real (&s)[4], int c) const {
            Real out[4] = {s[0], s[1], s[2], s[3]};
            if (linear != nullptr) {
#pragma unroll
                for (int x = 0; x < 4; ++x) out[x] += linear[rows.at[x] + c];
            }
            put_four(xbar + c * pitch, count, out);
        }
    };
    __device__ Four rows(std::int64_t i, int count) const {
        return {xbar + i, linear, SpeciesRows(species, i, count, inputs), pitch, count};
    }
};

// The output layer with the energies: dE / dz of the last layer in place of
// its z (as TopSlope) and the energy of each atom, with the reference energy
// and the linear term.
template <class Real>
__global__ void mirap_fit_top(Run<Real> r, Tables<Real> m, Real* z, double* energies) {
    const std::int64_t i = atom_index();
    if (i >= r.m) return;
    const int ti = r.species[i], last = m.neurons[m.layers - 1];
    const Real* wo = m.w_out + ti * last;
    const Column<Real> row = column(z, r.pitch, i);
    Real e = 0;
    // four neurons at a time, their loads together
    int o = 0;
    for (; o + 4 <= last; o += 4) {
        Real z[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) z[u] = row[o + u];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            e += silu(z[u]) * wo[o + u];
            row[o + u] = wo[o + u] * product_slope(z[u]);
        }
    }
    for (; o < last; ++o) {
        const Real v = row[o];
        e += silu(v) * wo[o];
        row[o] = wo[o] * product_slope(v);
    }
    if (m.linear != nullptr) {
        const int inputs = m.net_inputs;
        const Real* v = m.linear + ti * inputs;
        const Column<Real> x = column(r.input, r.pitch, i);
#pragma unroll 4
        for (int q = 0; q < inputs; ++q) e += v[q] * x[q];
    }
    energies[i] = m.e_ref[ti] + static_cast<double>(e);
}

// A message layer's feature net writes h with the atoms slowest, (n, width),
// for the neighbors to read a row each: the sum, with the bias of the species
// of the atom when there is one.
template <class Real>
struct ToRows {
    Real* out;
    const Real* bias;
    const std::int32_t* species;
    int width;
    struct Four {
        Real* out;
        const Real* bias;
        SpeciesRows rows;
        int width, count;
        __device__ void operator()(const Real (&s)[4], int c) const {
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                if (x < count) {
                    out[x * width + c] = bias != nullptr ? s[x] + bias[rows.at[x] + c] : s[x];
                }
            }
        }
    };
    __device__ Four rows(std::int64_t i, int count) const {
        return {out + i * width, bias, SpeciesRows(species, i, count, width), width, count};
    }
};

// dE / dz of the hidden layer of a feature net, (width, n): the sum times the
// slope of the activation at z.
template <class Real>
struct SlopeInto {
    Real* out;
    const Real* z;
    std::int64_t pitch;
    struct Four {
        Real* out;
        const Real* z;
        std::int64_t pitch;
        int count;
        __device__ void operator()(const Real (&s)[4], int c) const {
            Real v[4];
            get_four(z + c * pitch, count, v);
#pragma unroll
            for (int x = 0; x < 4; ++x) v[x] = s[x] * product_slope(v[x]);
            put_four(out + c * pitch, count, v);
        }
    };
    __device__ Four rows(std::int64_t i, int count) const {
        return {out + i, z + i, pitch, count};
    }
};

// dE / d input of the feature net, its first columns of xbar: added, or in
// their place.
template <class Real>
struct IntoInputs {
    Real* xbar;
    std::int64_t pitch;
    bool add;
    struct Four {
        Real* xbar;
        std::int64_t pitch;
        int count;
        bool add;
        __device__ void operator()(const Real (&s)[4], int c) const {
            Real* p = xbar + c * pitch;
            Real v[4] = {s[0], s[1], s[2], s[3]};
            if (add) {
                Real was[4];
                get_four(p, count, was);
#pragma unroll
                for (int x = 0; x < 4; ++x) v[x] = was[x] + v[x];
            }
            put_four(p, count, v);
        }
    };
    __device__ Four rows(std::int64_t i, int count) const {
        return {xbar + i, pitch, count, add};
    }
};

#if defined(MDAPY_MIRAP_READOUTS)
// The checksum of the flattened feature program of a readout (basis the
// radial functions), as cuda/mirap_readouts/generate.py computes it: FNV-1a
// over the numbers of the program as 32-bit numbers, a byte at a time from
// the lowest (mirap's kokkos/tools/gen_atom.py, Program.checksum and
// message_checksum), then over the weights of its terms as float bits, which
// the generated code holds as literals.
std::uint64_t readout_checksum(const MirapProgram& p, int basis, bool message) {
    std::uint64_t h = 1469598103934665603ULL;
    const auto add = [&](std::int64_t value) {
        const auto u = static_cast<std::uint32_t>(value);
        for (int shift = 0; shift < 32; shift += 8) {
            h ^= (u >> shift) & 0xFFu;
            h *= 1099511628211ULL;
        }
    };
    if (message) add(0x6d657373);
    add(basis);
    add(p.l_max);
    for (int l = 0; l <= p.l_max; ++l) add(p.widths[l]);
    for (int l = 1; l <= p.l_max; ++l) add(p.ranks[l]);
    for (int l = 1; l <= p.l_max; ++l) add(p.probe_identity[l] ? 1 : 0);
    add(p.scalars);
    if (!message) {
        add(p.f_s0);
        add(p.f_sa);
    }
    add(p.dim);
    add(p.inter_size);
    add(p.z_size);
    add(static_cast<std::int64_t>(p.quad_f.size()));
    add(static_cast<std::int64_t>(p.cub_f.size()));
    add(static_cast<std::int64_t>(p.inter_k.size()));
    add(static_cast<std::int64_t>(p.sq_f.size()));
    for (std::size_t t = 0; t < p.quad_f.size(); ++t) {
        add(p.quad_f[t]);
        add(p.quad_u[t]);
        add(p.quad_v[t]);
    }
    for (std::size_t t = 0; t < p.cub_f.size(); ++t) {
        add(p.cub_f[t]);
        add(p.cub_u[t]);
        add(p.cub_v[t]);
        add(p.cub_w[t]);
    }
    for (std::size_t t = 0; t < p.inter_k.size(); ++t) {
        add(p.inter_k[t]);
        add(p.inter_u[t]);
        add(p.inter_v[t]);
    }
    for (std::size_t t = 0; t < p.sq_f.size(); ++t) {
        add(p.sq_f[t]);
        add(p.sq_k[t]);
    }
    const auto weight = [&](double value) {
        const float f = static_cast<float>(value);
        std::uint32_t bits = 0;
        std::memcpy(&bits, &f, sizeof bits);
        add(bits);
    };
    for (double c : p.quad_c) weight(c);
    for (double c : p.cub_c) weight(c);
    for (double c : p.inter_c) weight(c);
    return h;
}

// The coefficients of a generated readout: [mix | probes | scale | shift],
// scale the inverse deviations of the features and shift - mean * scale.
std::vector<float> readout_constants(const MirapProgram& p, const std::vector<double>& mean,
                                     const std::vector<double>& inv_std) {
    std::vector<float> c;
    for (double v : p.mix) c.push_back(static_cast<float>(v));
    for (double v : p.probe) c.push_back(static_cast<float>(v));
    for (int f = 0; f < p.dim; ++f) c.push_back(static_cast<float>(inv_std[f]));
    for (int f = 0; f < p.dim; ++f) c.push_back(static_cast<float>(-mean[f] * inv_std[f]));
    return c;
}

// Whether the driver launches the generated readouts, whose kernels take more
// than 4 KB of parameters: from CUDA 12.1. The build's guard (CMake, CUDA 12.1
// or newer) holds for the toolkit, not for the driver of the user.
bool generated_launch() {
    int driver = 0;
    MDAPY_CUDA(cudaDriverGetVersion(&driver));
    return driver >= 12010;
}

// The generated readouts of the local descriptor of model and of each of its
// message layers, null where none serves: a readout serves the layer of the
// program it was generated from, with the same weights of the terms, when its
// blocks fit the shared memory of the device and the driver launches it.
// None with MDAPY_MIRAP_READOUTS=0 in the environment, to compare them with
// the readouts they replace.
std::vector<const mirap_readouts::Readout*> generated_readouts(const MirapModel& model) {
    std::vector<const mirap_readouts::Readout*> found(1 + model.messages.size(), nullptr);
    const char* off = std::getenv("MDAPY_MIRAP_READOUTS");
    if ((off != nullptr && std::string(off) == "0") || !generated_launch()) return found;
    int device = 0, optin = 0;
    MDAPY_CUDA(cudaGetDevice(&device));
    MDAPY_CUDA(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    const auto pick = [&](std::size_t k, const MirapProgram& p, int basis, bool message) {
        const mirap_readouts::Readout* g =
            mirap_readouts::find(readout_checksum(p, basis, message), message);
        if (g == nullptr ||
            std::max(g->forward_shared, g->backward_shared) > static_cast<std::size_t>(optin)) {
            return;
        }
        if (static_cast<int>(p.mix.size() + p.probe.size()) + 2 * p.dim != g->constants) return;
        found[k] = g;
    };
    pick(0, geometric(model), model.basis, false);
    for (std::size_t k = 0; k < model.messages.size(); ++k) {
        pick(1 + k, model.messages[k].readout, model.messages[k].basis, true);
    }
    return found;
}
#endif

// The work rows of an atom.
Layout layout_of(const MirapModel& m) {
    int z_size = m.z_size, coupled = m.inter_size, angular = m.angular_size;
    int dim = m.dim, w0 = m.widths[0];
    for (const MirapMessage& message : m.messages) {
        z_size = std::max(z_size, message.readout.z_size);
        coupled = std::max(coupled, message.readout.inter_size);
        angular = std::max(angular, message.readout.angular_size);
        dim = std::max(dim, message.readout.dim);
        w0 = std::max(w0, message.readout.widths[0]);
    }
    Layout L{};
    int at = 0;
    const auto take = [&](int size) {
        const int place = at;
        at += std::max(size, 1);
        return place;
    };
    L.a0 = take(w0);
    L.a0b = take(w0);
    L.x = take(angular);
    L.xb = take(angular);
    L.z = take(z_size);
    L.zb = take(z_size);
    L.inter = take(coupled);
    L.ib = take(coupled);
    L.out = take(dim);
    L.stride = at;
    return L;
}

// The shared memory of a block at most.
constexpr std::size_t kSharedBytes = 48 * 1024;

template <class Real>
class Mirap final : public Potential {
public:
    // team as of make_mirap
    Mirap(MirapModel model, int team)
        : model_(std::move(model)), local_(geometric(model_)) {
        const MirapModel& m = model_;
        if (m.basis > kMaxBasis) {
            throw std::invalid_argument("MIRAP on the device takes at most " +
                                        std::to_string(kMaxBasis) + " radial functions, not " +
                                        std::to_string(m.basis));
        }
        cutoff_ = m.cutoff();
        layout_ = layout_of(m);
        Tables<Real>& t = tables_;
        describe(m, local_, t, packed_);
        double message_cutoff = 0.0;
        for (const MirapMessage& message : m.messages) {
            message_cutoff = std::max(message_cutoff, message.cutoff);
        }
        if (m.equivariant.channels > 0) {
            message_cutoff = m.equivariant.cutoff;
            net_ = make_equivariant<Real>(m.equivariant);
        }
        message_cutoff_ = static_cast<Real>(message_cutoff);
        angular_rows(m, t);
        e_ref_.upload(m.e_ref.data(), m.e_ref.size());
        t.e_ref = e_ref_.data();
        messages_.resize(m.messages.size());
        bar_columns_ = m.net_inputs;
        for (int k = 0; k < m.layers; ++k) bar_columns_ = std::max(bar_columns_, m.neurons[k]);
        for (std::size_t k = 0; k < m.messages.size(); ++k) {
            const MirapMessage& source = m.messages[k];
            if (std::max(source.channels, source.features) > kMaxChannels ||
                source.basis > kMaxBasis ||
                ((source.raw + 1) | 1) * sizeof(Real) > kSharedBytes) {
                throw std::invalid_argument(
                    "MIRAP on the device takes message layers of at most " +
                    std::to_string(kMaxChannels) + " channels and features and " +
                    std::to_string(kMaxBasis) + " radial functions");
            }
            Message<Real>& s = messages_[k];
            describe(source.readout, s.p, packed_);
            s.cutoff = static_cast<Real>(source.cutoff);
            s.inverse_cutoff = static_cast<Real>(1.0 / source.cutoff);
            s.basis = source.basis;
            s.channels = source.channels;
            s.raw = source.raw;
            s.hidden = source.hidden;
            s.features = source.features;
            s.inputs = source.inputs;
            bar_columns_ = std::max(bar_columns_, source.hidden);
            s.offset = source.offset;
            const int n1 = source.hidden > 0 ? source.hidden : source.features;
            packed_.add(&s.coef, source.coef);
            {
                constexpr int q = quad_of<Real>();
                const int c = source.channels, rows = m.types * m.types * source.basis;
                s.coef_pitch = (c + q - 1) / q * q;
                std::vector<double> table(static_cast<std::size_t>(rows) * s.coef_pitch, 0.0);
                for (int row = 0; row < rows; ++row) {
                    for (int a = 0; a < c; ++a) {
                        table[static_cast<std::size_t>(row) * s.coef_pitch + a] =
                            source.coef[static_cast<std::size_t>(row) * c + a];
                    }
                }
                packed_.add(&s.coef_q, table, q);
            }
            packed_.add(&s.w1, source.w1);
            packed_.add(&s.b1, source.b1);
            packed_.add(&s.w2, source.w2);
            packed_.add(&s.w1_t, transposed(source.w1, n1));
            packed_.add(&s.w2_t, transposed(source.w2, source.features));
            packed_.add(&s.mean, source.mean);
            packed_.add(&s.inv_std, source.inv_std);
        }
        if (net_) {
            const calculators::MirapEquivariant& x = m.equivariant;
            packed_.add(&init_, transposed(x.init_w, x.inputs));
            packed_.add(&init_t_, x.init_w);
            packed_.add(&init_b_, x.init_b);
        }
        moment_tables();
        packed_.upload();
        layers_ = std::make_unique<LayerBuffers[]>(m.messages.size());
        plan_teams(team);
        plan_generated();
    }

    double cutoff() const override { return cutoff_; }
    int species() const override { return model_.types; }

    // An atom of more pairs than its places, recorded by mirap_descriptor,
    // which wrote the places it has and none past them; or a number too large
    // for the sums of integers (Run::wild).
    void check() override {
        if (sized_serial_ == 0) return;
        int over[3] = {0, 0, 0};
        over_.download(over, 3);
        int moments = 0;
        if (magnetic()) spin_over_.download(&moments, 1);
        if (over[0] > 0 || over[1] > 0 || over[2] > 0 || moments > 0) {
            over_.zero();
            if (magnetic()) spin_over_.zero();
            // The geometry kept lacks those pairs: the next call places it anew.
            placed_serial_ = 0;
            still_fit_ = false;
            if (over[0] == 0 && over[1] == 0 && moments == 0) {
                throw std::runtime_error(
                    "MIRAP on the device: the force between two atoms is no number or too large "
                    "for the sums of single precision; atoms may be at the same place");
            }
            throw std::logic_error(
                "MIRAP on the device: an atom had more pairs within the cutoffs than the skin "
                "of the neighbor list allows, the list kept after the atoms moved past it; the "
                "forces since its last build are wrong");
        }
    }

    bool magnetic() const override { return model_.spin.features > 0; }

    // Under MPI the atoms of the process alone have energies, from ghosts
    // within the cutoff; the forces on the ghosts, and the virials, which each
    // atom gathers from the energies of its neighbors, go back to their atoms.
    // With message layers, in stages: each layer takes the features of the
    // ghosts from their atoms, and on the way back dE / dh of the ghosts goes
    // to them; the equivariant layers of MIRAP-X, the normalized features that
    // each reads and dE / d these. Magnetic models run on one process (fits).
    bool thin() const override { return !magnetic(); }
    void release_kept() override {
        if (net_) net_->release();
    }
    std::int64_t chunks() const override { return net_ ? net_->chunks() : 0; }
    bool reverse() const override { return thin(); }
    bool gathered() const override { return thin(); }
    int stages() const override { return thin() ? steps() : 1; }
    void compute_stage(int stage, Atoms& atoms, Neighbors& neighbors, const Box& box,
                       bool energy, bool virial, bool heat) override {
        if (stage < 0 || stage >= stages()) return;
        if (thin()) {
            step(stage, atoms, neighbors, box, energy || heat, virial || heat, heat, true);
        } else {
            evaluate(atoms, neighbors, box, energy || heat, virial || heat, heat);
        }
    }

    // After step k the features of layer k, of the atoms, to the ghosts; after
    // the steps back dE / dh, with the virials of each atom also g^a (step), from
    // the ghosts.
    // All of these arrays are allocated in the first step: none of the others
    // moves them.
    std::vector<Move> moves(int stage, bool atomic) override {
        const int layers = steps() / 2;
        if (!thin() || stage < 0 || stage >= 2 * layers) return {};
        const bool back = stage >= layers;
        const int k = back ? 2 * layers - 1 - stage : stage;
        if (net_) return {net_->move(k, back)};
        const int features = model_.messages[k].features;
        Move move{back, std::is_same_v<Real, float>, {}};
        if (back) {
            move.parts.push_back({layers_[k].hbar.data(), features, 1, run_.pitch});
            if (atomic && layers == 1) {
                move.parts.push_back({directions_.data(), 3 * features, 1, run_.pitch});
            }
        } else {
            move.parts.push_back({layers_[k].h.data(), features, features, 1});
        }
        return {move};
    }

    void compute(Atoms& atoms, Neighbors& neighbors, const Box& box, bool energy, bool virial,
                 bool atomic) override {
        evaluate(atoms, neighbors, box, energy, virial, atomic);
    }

    // All the atoms have energies, on many processes the ghosts computed whole
    // with the atoms of the process, as one system, whose energies and virials
    // are summed over these.
    void evaluate(Atoms& atoms, Neighbors& neighbors, const Box& box, bool energy, bool virial,
                  bool atomic) {
        for (int k = 0; k < steps(); ++k) {
            step(k, atoms, neighbors, box, energy, virial, atomic, false);
        }
    }

    // The steps of a computation, between which the ghosts of a process need
    // values of their atoms: up to the features of each message layer, up to
    // dE / dh of the last, of each one before it, and the forces. Of the
    // equivariant layers the features are the normalized ones that each reads.
    int steps() const {
        return 1 + 2 * (net_ ? net_->layers() : static_cast<int>(model_.messages.size()));
    }

    // One of them, the first before the others with the same arguments, whose
    // buffers and list (run_, list_, views_) they go on with. centred: the
    // first owned atoms alone have energies, else all.
    void step(int at, Atoms& atoms, Neighbors& neighbors, const Box& box, bool energy, bool virial,
              bool atomic, bool centred) {
        Atoms::Impl& a = atoms.impl();
        Neighbors::Impl& l = neighbors.impl();
        const MirapModel& m = model_;
        const int layers = static_cast<int>(m.messages.size());
        const bool centroid = virial && atomic && layers == 1;
        if (at == 0) {
            fits(a, l);
            pulls_wanted_ = pulls() && !(virial && atomic);
            keep_ = pulls_wanted_ && virial;
            const std::int64_t n = a.n, centers = centred ? a.active() : n;
            if (virial) a.virials.resize(9 * static_cast<std::size_t>(n));
            if (centers > 0) {
                list_ = lists(a, l, box);
                size(l, list_);
            }
            views_.resize(m.messages.size());
            run_ = buffers(a, l, views_, centers);
            if (centroid) {
                directions_.resize(static_cast<std::size_t>(run_.pitch) * 3 *
                                   m.messages[0].features);
            }
        }
        const Run<Real>& r = run_;
        if (r.m == 0) {
            nothing(at, a, energy, virial, atomic);
            return;
        }
        double* energies = energy ? a.energies.data() : nullptr;
        if (at == 0) local_inputs(r, a, l, box, list_);
        if (net_) {
            equivariant_step(r, at, energies);
        } else {
            message_step(r, at, energies, centroid);
        }
        if (at + 1 < steps()) return;
        double* virials = virial ? a.virials.data() : nullptr;
        local_backward(r, r.input_bar, list_, a.forces.data(), virials, energies, -1);
        if (centroid) {
            // E_i depends on h_j, h_j on the pairs (j, k): with g^a_j =
            // sum_i (x_i - x_j)^a dE_i / dh_j and Phi^a = sum_j g^a_j . h_j,
            // the virial of each atom k gains -F^a_k, F^a = -dPhi^a / dx, in
            // row a; input_bar, done with, holds dPhi^a / d input
            const Message<Real>& s = messages_[0];
            const std::int64_t pitch = r.pitch;
            for (int row = 0; row < 3; ++row) {
                feature_backward(r, s, views_[0], directions_.data() + row * s.features * pitch,
                                 false);
                if (m.net_inputs > s.inputs) {
                    MDAPY_CUDA(cudaMemset(input_bar_.data() + s.inputs * pitch, 0,
                                          (m.net_inputs - s.inputs) *
                                              static_cast<std::size_t>(pitch) * sizeof(Real)));
                }
                local_backward(r, input_bar_.data(), list_, nullptr, virials, nullptr, row);
            }
        }
        a.has_energies = energy;
        a.has_virials = virial;
        a.has_atomic_virials = virial && (atomic || (layers != 1 && !pulls()));
    }

    // The steps of a process that holds no atoms: its ghosts, which may pass on
    // those of others, get nothing from it.
    void nothing(int at, Atoms::Impl& a, bool energy, bool virial, bool atomic) {
        const int layers = static_cast<int>(model_.messages.size());
        if (net_) {
            if (at == 0) net_->ghosts_alone(a.n);
            if (at >= net_->layers() && at < 2 * net_->layers()) net_->nothing_back();
        }
        if (at >= layers && at < 2 * layers) {
            layers_[2 * layers - 1 - at].hbar.zero();
            if (virial && atomic && layers == 1) directions_.zero();
        }
        if (at + 1 < steps()) return;
        a.forces.zero();
        if (virial) a.virials.zero();
        a.has_energies = energy;
        a.has_virials = virial;
        a.has_atomic_virials = virial && (atomic || (layers != 1 && !pulls()));
    }

    void fields(Atoms& atoms, Neighbors& neighbors, const Box& box) override {
        if (!magnetic()) {
            Potential::fields(atoms, neighbors, box);
            return;
        }
        Atoms::Impl& a = atoms.impl();
        Neighbors::Impl& l = neighbors.impl();
        fits(a, l);
        a.spin_fields.resize(static_cast<std::size_t>(3 * a.n));
        if (a.n == 0) return;
        pulls_wanted_ = keep_ = false;
        const Lists list = lists(a, l, box);
        size(l, list);
        std::vector<Layer<Real>> views(model_.messages.size());
        const Run<Real> r = buffers(a, l, views, a.n);
        inputs(r, a, l, box, list, views);
        if (views.empty() && model_.layers > 1) {
            fit_moments(r);
        } else {
            fit(r, nullptr);
        }
        for (std::size_t k = views.size(); k-- > 0;) {
            message_slopes(r, k, views[k], k + 1 < views.size(), nullptr);
            feature_backward(r, messages_[k], views[k], views[k].hbar, true);
        }
        launch_spin_readout_backward<Real>(r, tables_, magnetic_, r.input_bar, false, spin_tier());
        launch_spin_pairs(r, tables_, magnetic_, false, spin_tier());
        launch_spin_fields(r.n, magnetic_, a.spin_rates.data(), a.spin_fields.data());
    }

private:
    struct LayerBuffers {
        Buffer<Real> z1, h, raw, bar, hbar, zb;
    };

    MirapModel model_;
    MirapProgram local_;  // geometric(model_)
    double cutoff_ = 0.0;
    Real message_cutoff_ = 0;
    int bar_columns_ = 0;              // of input_bar: net_inputs and the widths of the layers
    int cap_ = 1, capm_ = 1;           // the places of the pairs of an atom
    std::uint64_t sized_serial_ = 0;   // the build of the list they are for
    Layout layout_{};
    // of the computation whose steps are under way (step)
    Run<Real> run_{};
    Lists list_{};
    std::vector<Layer<Real>> views_;
    Packed<Real> packed_;
    Buffer<double> e_ref_;
    Tables<Real> tables_{};
    std::vector<Message<Real>> messages_;
    std::unique_ptr<LayerBuffers[]> layers_;
    // the team readouts: the local descriptor's, then each message layer's;
    // a readout that has none runs a thread per atom in work_
    std::unique_ptr<TeamReadout<Real>[]> teams_;
    bool threads_ = true;
#if defined(MDAPY_MIRAP_READOUTS)
    // the generated readouts, in their place in mixed precision: of the local
    // descriptor, then of each message layer; null where none matches
    std::vector<const mirap_readouts::Readout*> generated_;
    std::vector<std::vector<float>> generated_constants_;
    Buffer<float> far_constants_;  // all of them, one readout after another
#endif

    // Whether the forces are gathered in Run::pulls rather than at the reverses
    // of the pairs, so that no list of these is needed: in single precision
    // (the units of the sums are none for double), with the kernels that do so,
    // when no virials of the atoms are asked for.
    bool pulls() const {
#if defined(MDAPY_GPU_HIP)
        return false;
#else
        if (!std::is_same_v<Real, float> || net_ || magnetic()) return false;
        for (const Message<Real>& s : messages_) {
            if (!packs(s)) return false;
        }
        return true;
#endif
    }
    bool pulls_wanted_ = false, keep_ = false;  // of the computation under way (step)

    // Whether the list and, of a magnetic model, the moments are there.
    void fits(const Atoms::Impl& a, const Neighbors::Impl& l) const {
        if (l.n != a.n || l.builds == 0 || l.cutoff + 1e-12 < cutoff_) {
            throw std::logic_error("the neighbor list does not fit the atoms or the cutoff");
        }
        if (!magnetic()) return;
        if (a.owned >= 0) {
            throw std::logic_error("a magnetic MIRAP model runs on one process");
        }
        if (a.spins.size() != static_cast<std::size_t>(3 * a.n)) {
            throw std::logic_error("a magnetic MIRAP model needs the moments of the atoms");
        }
    }

    Lists lists(Atoms::Impl& a, Neighbors::Impl& l, const Box& box) const {
        return {l.local<double>(a, box), l.steps<double>(box), l.indices.data(), l.counts.data(),
                pulls_wanted_ ? nullptr : l.reversed()};
    }


    // The buffers of a computation (after size) of the energies of the first
    // centers atoms, and those of the message layers into views; for them the
    // equivariant layers give up what they keep where the memory is short.
    Run<Real> buffers(Atoms::Impl& a, Neighbors::Impl& l, std::vector<Layer<Real>>& views,
                      std::int64_t centers) {
        if (!net_) return buffers_of(a, l, views, centers);
        Run<Real> r{};
        net_->begin(centers);
        net_->necessary([&] { r = buffers_of(a, l, views, centers); });
        return r;
    }
    Run<Real> buffers_of(Atoms::Impl& a, Neighbors::Impl& l, std::vector<Layer<Real>>& views,
                         std::int64_t centers) {
        const MirapModel& m = model_;
        const std::int64_t n = a.n;
        const auto un = static_cast<std::size_t>(n), um = static_cast<std::size_t>(centers);
        const auto planes = static_cast<std::size_t>(l.most) * un;
        const bool messages = !m.messages.empty() || net_ != nullptr;
        angular_.resize(static_cast<std::size_t>(cap_) * un);
        na_.resize(un);
        rj_.resize(static_cast<std::size_t>(cap_) * un);
        if (!pulls_wanted_) where_.resize(planes);
        tb_.resize(static_cast<std::size_t>(cap_) * un);
        fa_.resize(3 * un);
        forced_.resize(static_cast<std::size_t>((l.most + 31) / 32) * un);
        if (threads_) work_.resize(um * layout_.stride);
        raw_.resize(um * (m.angular_size + 2 + m.types * m.basis));
        abar_.resize(um * (m.angular_size + 1));
        radj_.resize(un * m.types * radj_pitch(m.basis));
        // dE / dh is of the ghosts too
        const std::int64_t pitch = product_pitch(m.messages.empty() ? centers : n);
        const auto upitch = static_cast<std::size_t>(pitch);
        input_.resize(upitch * m.net_inputs);
        input_bar_.resize(upitch * bar_columns_);
        Run<Real> r{};
        r.n = n;
        r.m = centers;
        r.pitch = pitch;
        r.species = a.species.data();
        r.cap = cap_;
        r.angular = angular_.data();
        r.na = na_.data();
        r.rj = rj_.data();
        r.tb = tb_.data();
        r.where = pulls_wanted_ ? nullptr : where_.data();
        r.fa = fa_.data();
        r.forced = forced_.data();
        if (pulls_wanted_) {
            pulls_.resize(3 * un);
            pulls_.zero();
            r.pulls = pulls_.data();
            r.keep = keep_;
            // an atom is the neighbor of at most as many as it has pairs
            const int terms = cap_ + static_cast<int>(m.messages.size()) * capm_;
            r.pull_most = static_cast<Real>(most_added(kPullUnit, terms));
        }
        r.hbar_most = static_cast<Real>(most_added(kHbarUnit, capm_));
        r.wild = over_.data() + 2;
        r.raw = raw_.data();
        r.abar = abar_.data();
        r.radj = radj_.data();
        r.input = input_.data();
        r.input_bar = input_bar_.data();
        r.work = threads_ ? work_.data() : nullptr;
        r.layout = layout_;
        // before the equivariant layers give what is left to the values they keep
        if (net_) reserve_fit(pitch);
        if (messages) {
            // the pairs of the message layers those of the angular ones where
            // the cutoffs are (the same tests in mirap_descriptor and mirap_count)
            r.shared = plain() && message_cutoff_ == tables_.cut[2] && capm_ == cap_;
            if (!r.shared) {
                mpairs_.resize(static_cast<std::size_t>(capm_) * un);
                mrj_.resize(static_cast<std::size_t>(capm_) * un);
                if (!pulls_wanted_) mwhere_.resize(planes);
            }
            nm_.resize(un);
            if (!pulls_wanted_ || keep_) tmb_.resize(static_cast<std::size_t>(capm_) * un);
            fm_.resize(3 * un);
            r.mcut = message_cutoff_;
            r.capm = capm_;
            r.mpairs = r.shared ? angular_.data() : mpairs_.data();
            r.mrj = r.shared ? rj_.data() : mrj_.data();
            r.nm = nm_.data();
            r.mwhere = r.shared ? r.where : pulls_wanted_ ? nullptr : mwhere_.data();
            r.tmb = pulls_wanted_ && !keep_ ? nullptr : tmb_.data();
            r.fm = fm_.data();
        }
        for (std::size_t k = 0; k < m.messages.size(); ++k) {
            const MirapMessage& s = m.messages[k];
            const auto n1 = static_cast<std::size_t>(s.hidden > 0 ? s.hidden : s.features);
            LayerBuffers& b = layers_[k];
            b.z1.resize(upitch * n1);
            b.h.resize(un * s.features);
            b.raw.resize(um * (s.raw + 1));
            b.bar.resize(um * (s.raw + 1));
            b.hbar.resize(upitch * s.features);
            b.zb.resize(upitch * static_cast<std::size_t>(s.hidden));
            views[k] = {b.z1.data(), b.h.data(), b.raw.data(), b.bar.data(), b.hbar.data(),
                        b.zb.data()};
        }
        if (magnetic()) {
            Magnetic<Real>& s = magnetic_;
            const auto held = static_cast<std::size_t>(s.cap) * un;
            const auto resized = [](auto& buffer, std::size_t count) {
                buffer.resize(count);
                return buffer.data();
            };
            s.moments = resized(moments_, un);
            s.pairs = resized(spin_pairs_, held);
            s.neighbor = resized(spin_neighbor_, held);
            s.back = resized(spin_back_, held);
            s.where = resized(spin_where_, planes);
            s.count = resized(spin_count_, un);
            with_moments([&](auto shape, auto) {
                constexpr std::size_t row = decltype(shape)::kRow;
                s.sums = resized(spin_sums_, row * un);
                s.bar = resized(spin_bar_, row * un);
            });
            s.t = resized(spin_t_, held);
            s.f = resized(spin_f_, 3 * un);
            s.own = resized(spin_own_, 3 * un);
        }
        return r;
    }

    // The input of the fitting net: the local descriptor, then the features of
    // the message layers. That of the geometry stays while neither the atoms
    // nor the box moved, as in the turns of the moments at one place of the
    // atoms.
    void inputs(const Run<Real>& r, Atoms::Impl& a, const Neighbors::Impl& l, const Box& box,
                const Lists& list, const std::vector<Layer<Real>>& views) {
        local_inputs(r, a, l, box, list);
        for (std::size_t k = 0; k < views.size(); ++k) {
            message_features(r, k, views[k]);
            message_moments(r, k, views[k]);
        }
        for (int part = 0; net_ && part <= net_->layers(); ++part) equivariant_forward(r, part);
    }

    // Step `at` of the message layers, or of none, the fitting net between the
    // two passes.
    void message_step(const Run<Real>& r, int at, double* energies, bool centroid) {
        const int layers = static_cast<int>(model_.messages.size());
        // the layer whose dE / dh a step ends with; none in the last
        const int layer = 2 * layers - 1 - at;
        if (at > 0 && at <= layers) message_moments(r, at - 1, views_[at - 1]);
        if (at < layers) {
            message_features(r, at, views_[at]);
            return;
        }
        if (at == layers) fit(r, energies);
        if (at > layers) {
            const int k = layer + 1;
            feature_backward(r, messages_[k], views_[k], views_[k].hbar, true);
        }
        if (layer >= 0) {
            message_slopes(r, layer, views_[layer], layer + 1 < layers,
                           centroid ? directions_.data() : nullptr);
        }
    }



    // The columns before those of the message layers, and the pairs.
    void local_inputs(const Run<Real>& r, Atoms::Impl& a, const Neighbors::Impl& l,
                      const Box& box, const Lists& list) {
        const MirapModel& m = model_;
        const std::int64_t n = r.n;
        const Tables<Real>& t = tables_;
        const bool still = magnetic() && placed_serial_ == l.serial &&
                           placed_version_ == a.version &&
                           std::memcmp(&placed_box_, &box, sizeof(Box)) == 0;
        if (!still) {
            placed_serial_ = 0;
            still_fit_ = false;
            launch_descriptor(r, t, list, over_.data(), m.l_max, m.basis);
            if (r.m < n) {
                launch_ghosts(r, t, list, over_.data());
            }
            local_readout(r);
        }
        if (magnetic()) {
            const Magnetic<Real>& s = magnetic_;
            if (!still) {
                launch_spin_place(n, s, t.types, list, spin_over_.data());
                placed_serial_ = l.serial;
                placed_version_ = a.version;
                std::memcpy(&placed_box_, &box, sizeof(Box));
            }
            launch_moments<Real>(n, a.spins.data(), a.spin_sizes.data(), s.moments);
            launch_spin_inputs(r, t, s, spin_tier());
        }
    }

    // The equivariant layers: h^0 of each atom from its input, the features
    // after them into the input; and backwards, dE / d input through them added
    // to input_bar, the derivatives by the vectors of the pairs into tmb and fm.
    EquivariantPairs<Real> equivariant_pairs(const Run<Real>& r) const {
        return {r.n, r.m, r.pitch, r.species, tables_.types, r.capm, tables_.takeover, r.mpairs, r.mrj,
                r.nm, r.mwhere, r.tmb, r.fm};
    }
    // Both in the parts of EquivariantNet.
    void equivariant_forward(const Run<Real>& r, int part) {
        const calculators::MirapEquivariant& x = model_.equivariant;
        if (part == 0) {
            product(r.m, r.pitch, x.channels, x.inputs, r.input, init_, Unchanged{},
                    ToRows<Real>{net_->inputs(r.m, r.pitch), init_b_, r.species, x.channels});
        }
        net_->forward(part, equivariant_pairs(r), r.input + x.offset * r.pitch);
    }
    void equivariant_backward(const Run<Real>& r, int part) {
        const calculators::MirapEquivariant& x = model_.equivariant;
        const Real* bar = net_->backward(part, equivariant_pairs(r), r.input_bar + x.offset * r.pitch);
        if (part < net_->layers()) return;
        product(r.m, r.pitch, x.inputs, x.channels, bar, init_t_, Unchanged{},
                IntoInputs<Real>{r.input_bar, r.pitch, true});
    }
    // Step `at` of these layers, the fitting net between the two passes.
    void equivariant_step(const Run<Real>& r, int at, double* energies) {
        const int layers = net_->layers();
        if (at <= layers) equivariant_forward(r, at);
        if (at == layers) fit(r, energies);
        if (at >= layers) equivariant_backward(r, at - layers);
    }

    // Whether the bounds SpinTier of the kernels of the moments serve the model.
    bool spin_tier() const { return within<SpinTier>() && model_.basis <= 9; }

    // Their bounds for f as a SpinShape and the radial functions.
    template <class F>
    void with_moments(F&& f) const {
        with_spin_bounds(spin_tier(), f);
    }

    // Whether the moments of the model are within the bounds of a SpinShape.
    template <class S>
    bool within() const {
        const MirapSpin& s = model_.spin;
        return s.l_max <= S::kL && s.widths[0] <= S::kW0 && s.quadrupole <= S::kQ &&
               (s.l_max == 0 || s.widths[1] <= S::kW) &&
               *std::max_element(s.geometric, s.geometric + kMirapMaxL + 1) <= S::kG;
    }

    // The tables of the moments (Magnetic).
    void moment_tables() {
        const MirapModel& m = model_;
        const MirapSpin& source = m.spin;
        if (!magnetic()) return;
        if (!within<SpinWide>()) {
            throw std::invalid_argument(
                "MIRAP on the device takes magnetic moments of at most " +
                std::to_string(SpinWide::kW0) + " vectors, " + std::to_string(SpinWide::kQ) +
                " tensors, " + std::to_string(SpinWide::kW) + " angular and " +
                std::to_string(SpinWide::kG) + " geometric channels, to degree " +
                std::to_string(SpinWide::kL));
        }
        Magnetic<Real>& s = magnetic_;
        s.first = source.first;
        s.l_max = source.l_max;
        s.quadrupole = source.quadrupole;
        for (int l = 0; l <= kMirapMaxL; ++l) {
            s.widths[l] = source.widths[l];
            s.geometric[l] = source.geometric[l];
        }
        const auto pairs = static_cast<std::size_t>(m.types) * m.types;
        std::vector<double> cuts;
        for (std::size_t pair = 0; pair < pairs; ++pair) {
            const double radial = std::min(m.rc_radial_pair[pair], source.cutoff);
            const double angular =
                source.l_max > 0 ? std::min(m.rc_angular_pair[pair], source.cutoff) : 0.0;
            cuts.insert(cuts.end(), {radial, 1.0 / radial, angular,
                                     angular > 0.0 ? 1.0 / angular : 0.0});
        }
        packed_.add(&s.cuts, cuts);
        {
            // the weights of the first layer from the features of the moments
            const std::size_t width = static_cast<std::size_t>(m.neurons[0]);
            const auto from = m.weights[0].begin() +
                              static_cast<std::ptrdiff_t>(source.first * width);
            packed_.add(&moment_weights_t_,
                        transposed({from, from + static_cast<std::ptrdiff_t>(source.features * width)},
                                   m.neurons[0]));
        }
        with_moments([&](auto shape, auto basis) {
            using S = decltype(shape);
            constexpr int K = decltype(basis)::value;
            std::vector<double> radial(pairs * K * S::kChannels, 0.0);
            std::vector<double> angular(pairs * K * S::kW, 0.0);
            const int w0 = source.widths[0], channels = w0 + source.quadrupole;
            const int w = source.l_max > 0 ? source.widths[1] : 0;
            for (std::size_t pair = 0; pair < pairs; ++pair) {
                for (int k = 0; k < m.basis; ++k) {
                    const std::size_t from = pair * m.basis + k, to = pair * K + k;
                    for (int c = 0; c < channels; ++c) {
                        const int at = c < w0 ? c : S::kW0 + c - w0;
                        radial[to * S::kChannels + at] = source.coef_radial[from * channels + c];
                    }
                    for (int c = 0; c < w; ++c) {
                        angular[to * S::kW + c] = source.coef_angular[from * w + c];
                    }
                }
            }
            packed_.add(&s.radial, radial);
            packed_.add(&s.angular, angular);
        });
    }

    // The generated readouts (generated_readouts), in mixed precision only,
    // and their coefficients.
    void plan_generated() {
#if defined(MDAPY_MIRAP_READOUTS)
        const std::size_t count = 1 + model_.messages.size();
        generated_.assign(count, nullptr);
        generated_constants_.assign(count, {});
        if constexpr (std::is_same_v<Real, float>) {
            generated_ = generated_readouts(model_);
            if (generated_[0] != nullptr) {
                generated_constants_[0] =
                    readout_constants(local_, model_.q_mean, model_.q_inv_std);
            }
            for (std::size_t k = 0; k < model_.messages.size(); ++k) {
                const MirapMessage& s = model_.messages[k];
                if (generated_[1 + k] != nullptr) {
                    generated_constants_[1 + k] = readout_constants(s.readout, s.mean, s.inv_std);
                }
            }
            std::vector<float> all;
            for (const std::vector<float>& c : generated_constants_) {
                all.insert(all.end(), c.begin(), c.end());
            }
            if (!all.empty()) far_constants_.upload(all.data(), all.size());
        }
#endif
    }

#if defined(MDAPY_MIRAP_READOUTS)
    // The buffers of generated readout k of r (mixed precision).
    mirap_readouts::Args readout_args(const Run<Real>& r, std::size_t k) const {
        mirap_readouts::Args a;
        a.n = r.m;
        a.pitch = r.pitch;
        a.species = r.species;
        a.types = tables_.types;
        a.constants = far_constants_.data();
        for (std::size_t before = 0; before < k; ++before) {
            a.constants += generated_constants_[before].size();
        }
        return a;
    }
#endif

    // The team readouts that fit in the shared memory of a block of the
    // device, of at most team atoms.
    void plan_teams(int team) {
        const std::size_t count = 1 + model_.messages.size();
        teams_ = std::make_unique<TeamReadout<Real>[]>(count);
        const auto [most, shared] = shared_room();
        plan_team<Real>(local_, true, team, shared, most, teams_[0]);
        for (std::size_t k = 0; k < model_.messages.size(); ++k) {
            plan_team<Real>(model_.messages[k].readout, false, team, shared, most, teams_[1 + k]);
        }
        for (std::size_t k = 0; k < count; ++k) {
            const TeamReadout<Real>& t = teams_[k];
            if (!t.ok) continue;
            with_team<Real>(t, [&](auto shape, auto lanes) {
                using Shape = decltype(shape);
                constexpr int Lanes = decltype(lanes)::value;
                if (k == 0) {
                    allow_shared(mirap_team_readout<Real, Shape::width, Lanes>, t.forward_bytes);
                    allow_shared(mirap_team_readout_backward<Real, Shape, Lanes>,
                                 t.backward_bytes);
                } else {
                    allow_shared(mirap_team_message_readout<Real, Shape::width, Lanes>,
                                 t.forward_bytes);
                    allow_shared(mirap_team_message_readout_backward<Real, Shape, Lanes>,
                                 t.backward_bytes);
                }
            });
        }
        threads_ = false;
        for (std::size_t k = 0; k < count; ++k) threads_ = threads_ || !teams_[k].ok;
    }


    // Whether the model is plain: uniform cutoffs and no takeover (see
    // radial_cutoff).
    bool plain() const { return plain_tables(tables_); }


    // The padded rows of mirap_angular (Tables::xb_dest): the row of each
    // harmonic whole pieces of 16 bytes; the pitch an odd number of pieces,
    // so that the atoms of a block (staging) and of a warp (reading) take
    // other banks.
    void angular_rows(const MirapModel& m, Tables<Real>& t) {
        constexpr int q = quad_of<Real>();
        std::vector<int> dest(static_cast<std::size_t>(m.angular_size) + 1, 0), pad;
        int at = 0;
        for (int l = 0; l <= kMirapMaxL; ++l) t.xb_offset[l] = t.xb_width[l] = 0;
        for (int l = 1; l <= m.l_max; ++l) {
            const int w = m.widths[l], wq = (w + q - 1) / q * q;
            t.xb_offset[l] = at;
            t.xb_width[l] = wq;
            for (int mm = 0; mm < 2 * l + 1; ++mm) {
                for (int c = 0; c < wq; ++c) {
                    if (c < w) {
                        dest[static_cast<std::size_t>(m.angular_offset[l] + mm * w + c)] =
                            at + mm * wq + c;
                    } else {
                        pad.push_back(at + mm * wq + c);
                    }
                }
            }
            at += (2 * l + 1) * wq;
        }
        dest[static_cast<std::size_t>(m.angular_size)] = at;  // dE / d (sum chi^2)
        t.xb_size = at;
        int pitch = (at + 1 + q - 1) / q * q;
        if ((pitch / q) % 2 == 0) pitch += q;
        t.xb_pitch = pitch;
        t.xb_pads = static_cast<int>(pad.size());
        packed_.add(&t.xb_dest, dest);
        packed_.add(&t.xb_pad, pad);
    }

    static unsigned teams_of(std::int64_t n, int lanes) {
        return static_cast<unsigned>((n + lanes - 1) / lanes);
    }

    // The readout of the local descriptor into the input.
    void local_readout(const Run<Real>& r) {
#if defined(MDAPY_MIRAP_READOUTS)
        if constexpr (std::is_same_v<Real, float>) {
            if (generated_[0] != nullptr) {
                mirap_readouts::Args a = readout_args(r, 0);
                a.raw = r.raw;
                a.coef_radial = tables_.coef_radial;
                a.input = r.input;
                generated_[0]->forward(a, generated_constants_[0].data());
                MDAPY_LAUNCHED();
                return;
            }
        }
#endif
        const TeamReadout<Real>& t = teams_[0];
        if (t.ok) {
            with_team<Real>(t, [&](auto shape, auto lanes) {
                mirap_team_readout<Real, decltype(shape)::width, decltype(lanes)::value>
                    <<<teams_of(r.m, t.lanes), kTeamThreads, t.forward_bytes>>>(r, tables_, t.view);
            });
            MDAPY_LAUNCHED();
            return;
        }
        mirap_readout<Real><<<blocks(r.m), kBlock>>>(r, tables_);
        MDAPY_LAUNCHED();
    }

    // The places of the angular pairs and of those of the message layers of
    // an atom, once for each build of the list: the most pairs any atom has
    // within the cutoffs and the skin, which no atom passes before the list
    // is built again (Neighbors::stale); an atom that does all the same is
    // found by check, here and wherever the host waits.
    void size(const Neighbors::Impl& l, const Lists& list) {
        if (l.serial == sized_serial_) return;
        check();
        most_.resize(2);
        most_.zero();
        launch_count(l.n, tables_, list, static_cast<Real>(l.skin + 1e-4), message_cutoff_,
                     most_.data());
        int most[2] = {0, 0};
        most_.download(most, 2);
        over_.resize(3);
        over_.zero();
        cap_ = std::max(most[0], 1);
        capm_ = std::max(most[1], 1);
        if (std::max(cap_, capm_) > std::numeric_limits<std::int16_t>::max()) {
            throw std::invalid_argument("MIRAP on the device: an atom of too many pairs");
        }
        if (magnetic()) {
            most_.zero();
            launch_spin_count(l.n, magnetic_, tables_.types, list,
                              static_cast<Real>(l.skin + 1e-4), most_.data());
            most_.download(most, 1);
            spin_over_.resize(1);
            spin_over_.zero();
            magnetic_.cap = std::max(most[0], 1);
            if (magnetic_.cap > std::numeric_limits<std::int16_t>::max()) {
                throw std::invalid_argument("MIRAP on the device: an atom of too many pairs");
            }
        }
        // the places in where as 32-bit numbers (Run::rj)
        if (static_cast<double>(l.most) * static_cast<double>(l.n) >
            static_cast<double>(std::numeric_limits<std::int32_t>::max())) {
            throw std::invalid_argument("MIRAP on the device: too many atoms and pairs for one device");
        }
        sized_serial_ = l.serial;
    }

    // The products (products.cuh), in slices of their depth for few atoms; in
    // single precision on the tensor cores where there are any
    // (tensor_products.cuh, warpgroup_products.cuh), which read the activations
    // of a layer from input_bar, not in use before the products backwards; on AMD
    // GPUs by rocBLAS where it is there (vendor_products.cuh).
    template <class Load, class Store>
    void product(std::int64_t rows, std::int64_t pitch, int columns, int depth, const Real* a,
                 const Real* b, Load load, Store store) {
#if !defined(MDAPY_GPU_HIP)
        if constexpr (std::is_same_v<Real, float>) {
            if (tensor_products()) {
                const Real* from = a;
                if constexpr (std::is_same_v<Load, Activated>) {
                    from = input_bar_.data();
                    mirap_activate<<<blocks((rows + 3) / 4 * depth), kBlock>>>(rows, pitch, depth, a,
                                                                              input_bar_.data());
                    MDAPY_LAUNCHED();
                }
                if (columns > TensorShape::bn && warpgroup_products(rows)) {
                    warpgroup_product(rows, pitch, columns, depth, from, b, store, &parts_, &split_);
                    return;
                }
                tensor_product(rows, pitch, columns, depth, from, b, store, &parts_);
                return;
            }
        }
#else
        if (library_) {
            vendor_product(*library_, rows, pitch, columns, depth, a, b, load, store, parts_);
            return;
        }
#endif
        cuda::product(rows, pitch, columns, depth, a, b, load, store, &parts_);
    }

    // Message layer k forwards, its feature net: h of each atom from its input.
    void message_features(const Run<Real>& r, std::size_t k, const Layer<Real>& v) {
        const Message<Real>& s = messages_[k];
        const std::int64_t n = r.m, pitch = r.pitch;
        if (s.hidden > 0) {
            product(n, pitch, s.hidden, s.inputs, r.input, s.w1, Unchanged{},
                    AddBias<Real>{v.z1, s.b1, r.species, pitch, s.hidden, true});
            product(n, pitch, s.features, s.hidden, v.z1, s.w2, Activated{},
                    ToRows<Real>{v.h, nullptr, r.species, s.features});
        } else {
            product(n, pitch, s.features, s.inputs, r.input, s.w1, Unchanged{},
                    ToRows<Real>{v.h, s.b1, r.species, s.features});
        }
    }

    // Then the moments of h of the neighbors and their readout into the input.
    void message_moments(const Run<Real>& r, std::size_t k, const Layer<Real>& v) {
        const Message<Real>& s = messages_[k];
        const std::int64_t n = r.m;
        launch_message_moments(r, tables_, s, v, model_.messages[k]);
#if defined(MDAPY_MIRAP_READOUTS)
        if constexpr (std::is_same_v<Real, float>) {
            if (generated_[1 + k] != nullptr) {
                mirap_readouts::Args a = readout_args(r, 1 + k);
                a.raw = v.raw;
                a.input = r.input;
                a.offset = s.offset;
                generated_[1 + k]->forward(a, generated_constants_[1 + k].data());
                MDAPY_LAUNCHED();
                return;
            }
        }
#endif
        const TeamReadout<Real>& t = teams_[1 + k];
        if (t.ok) {
            with_team<Real>(t, [&](auto shape, auto lanes) {
                mirap_team_message_readout<Real, decltype(shape)::width, decltype(lanes)::value>
                    <<<teams_of(n, t.lanes), kTeamThreads, t.forward_bytes>>>(r, s, v, t.view);
            });
            MDAPY_LAUNCHED();
            return;
        }
        launch_message_readout(r, s, v);
    }

    // Message layer k backwards: dE / d (moments) of each atom, the
    // derivatives by the vectors of its pairs into tm (added to those of the
    // layers after with add), and dE / dh gathered by each atom and ghost, with
    // directions g^a too; feature_backward goes on from there.
    void message_slopes(const Run<Real>& r, std::size_t k, const Layer<Real>& v, bool add,
                        Real* directions) {
        const Message<Real>& s = messages_[k];
        const std::int64_t n = r.m;
        bool team = false;
#if defined(MDAPY_MIRAP_READOUTS)
        if constexpr (std::is_same_v<Real, float>) {
            if (generated_[1 + k] != nullptr) {
                mirap_readouts::Args a = readout_args(r, 1 + k);
                a.raw = v.raw;
                a.bar = r.input_bar;
                a.offset = s.offset;
                a.mbar = v.bar;
                a.mbar_pitch = s.raw + 1;
                generated_[1 + k]->backward(a, generated_constants_[1 + k].data());
                team = true;
            }
        }
#endif
        const TeamReadout<Real>& t = teams_[1 + k];
        if (!team && t.ok) {
            with_team<Real>(t, [&](auto shape, auto lanes) {
                mirap_team_message_readout_backward<Real, decltype(shape), decltype(lanes)::value>
                    <<<teams_of(n, t.lanes), kTeamThreads, t.backward_bytes>>>(r, s, v, t.view);
            });
            team = true;
        }
        if (!team) launch_message_readout_backward(r, s, v);
        MDAPY_LAUNCHED();
        launch_message_slopes(r, tables_, s, v, model_.messages[k], add, directions, hbar_parts_);
    }

    // The feature net of a message layer backwards: from dE / dh (features,
    // n), dE / d input into the first inputs columns of input_bar, added or in
    // their place.
    void feature_backward(const Run<Real>& r, const Message<Real>& s, const Layer<Real>& v,
                          const Real* hbar, bool add) {
        const std::int64_t n = r.m, pitch = r.pitch;
        if (s.hidden > 0) {
            product(n, pitch, s.hidden, s.features, hbar, s.w2_t, Unchanged{},
                    SlopeInto<Real>{v.zb, v.z1, pitch});
            product(n, pitch, s.inputs, s.hidden, v.zb, s.w1_t, Unchanged{},
                    IntoInputs<Real>{r.input_bar, pitch, add});
        } else {
            product(n, pitch, s.inputs, s.features, hbar, s.w1_t, Unchanged{},
                    IntoInputs<Real>{r.input_bar, pitch, add});
        }
    }

    // From bar, dE / d input (net_inputs, n), the derivatives of the local
    // descriptors by the vectors of the angular pairs (fa, tb), then the
    // forces, virials and ZBL energies of mirap_forces (row as there). The
    // ghosts of a centred computation have no terms of their own: zero in radj,
    // fa and fm.
    void local_backward(const Run<Real>& r, Real* bar, const Lists& list, double* forces,
                        double* virials, double* energies, int row) {
        if (r.m < r.n) {
            const std::int64_t ghosts = r.n - r.m;
            const std::int64_t row_size =
                static_cast<std::int64_t>(model_.types) * radj_pitch(model_.basis);
            MDAPY_CUDA(cudaMemset(r.radj + r.m * row_size, 0,
                                  static_cast<std::size_t>(ghosts * row_size) * sizeof(Real)));
            double* const sums[2] = {r.fa, r.fm};
            for (double* own : sums) {
                if (own == nullptr) continue;
                for (int k = 0; k < 3; ++k) {
                    MDAPY_CUDA(cudaMemset(own + k * r.n + r.m, 0,
                                          static_cast<std::size_t>(ghosts) * sizeof(double)));
                }
            }
        }
        bool team = false;
#if defined(MDAPY_MIRAP_READOUTS)
        if constexpr (std::is_same_v<Real, float>) {
            if (generated_[0] != nullptr) {
                mirap_readouts::Args a = readout_args(r, 0);
                a.raw = r.raw;
                a.coef_radial = tables_.coef_radial;
                a.bar = bar;
                a.abar = r.abar;
                a.radj = r.radj;
                a.radj_pitch = radj_pitch(model_.basis);
                generated_[0]->backward(a, generated_constants_[0].data());
                team = true;
            }
        }
#endif
        const TeamReadout<Real>& t = teams_[0];
        if (!team && t.ok) {
            with_team<Real>(t, [&](auto shape, auto lanes) {
                mirap_team_readout_backward<Real, decltype(shape), decltype(lanes)::value>
                    <<<teams_of(r.m, t.lanes), kTeamThreads, t.backward_bytes>>>(r, tables_, t.view,
                                                                                 bar);
            });
            team = true;
        }
        if (!team) mirap_readout_backward<Real><<<blocks(r.m), kBlock>>>(r, tables_, bar);
        MDAPY_LAUNCHED();
        if (magnetic()) {
            launch_spin_readout_backward<Real>(r, tables_, magnetic_, bar, true, spin_tier());
        }
        launch_forces(r, tables_, list, forces, virials, energies, row, model_.l_max, model_.basis);
        if (magnetic()) {
            launch_spin_pairs(r, tables_, magnetic_, true, spin_tier());
            launch_spin_forces(r.n, magnetic_, forces, virials, row);
        }
    }

    // The fitting net for the fields of the moments, of a model without message
    // layers, whose features of the moments are the last columns of the input:
    // the part of the first layer from the columns before them is kept while
    // the atoms rest, and dE / d input is that by the features alone.
    void fit_moments(const Run<Real>& r) {
        const MirapModel& m = model_;
        const Tables<Real>& t = tables_;
        const std::int64_t n = r.n, pitch = r.pitch;
        const int first = m.spin.first, features = m.spin.features, width = m.neurons[0];
        if (!still_fit_) {
            fit_geometry_.resize(static_cast<std::size_t>(pitch) * width);
            product(n, pitch, width, first, r.input, t.weights[0], Unchanged{},
                    AddBias<Real>{fit_geometry_.data(), t.biases[0], r.species, pitch, width, true});
            still_fit_ = true;
        }
        std::size_t size = 0;
        for (int k = 0; k < m.layers; ++k) size += static_cast<std::size_t>(m.neurons[k]);
        fit_.resize(static_cast<std::size_t>(pitch) * size);
        Real* z[kMirapMaxLayers];
        z[0] = fit_.data();
        for (int k = 1; k < m.layers; ++k) z[k] = z[k - 1] + pitch * m.neurons[k - 1];
        product(n, pitch, width, features, r.input + first * pitch,
                t.weights[0] + static_cast<std::int64_t>(first) * width, Unchanged{},
                AddTo<Real>{z[0], fit_geometry_.data(), pitch});
        const int last = m.layers - 1;
        for (int k = 1; k < last; ++k) {
            product(n, pitch, m.neurons[k], m.neurons[k - 1], z[k - 1], t.weights[k], Activated{},
                    AddBias<Real>{z[k], t.biases[k], r.species, pitch, m.neurons[k], false});
        }
        product(n, pitch, m.neurons[last], m.neurons[last - 1], z[last - 1], t.weights[last],
                Activated{},
                TopSlope<Real>{z[last], t.biases[last], t.w_out, r.species, pitch,
                               m.neurons[last], false});
        for (int k = last; k > 0; --k) {
            product(n, pitch, m.neurons[k - 1], m.neurons[k], z[k], t.weights_t[k], Unchanged{},
                    BySlope<Real>{z[k - 1], pitch});
        }
        product(n, pitch, features, width, z[0], moment_weights_t_, Unchanged{},
                ToInputs<Real>{r.input_bar + first * pitch,
                               t.linear == nullptr ? nullptr : t.linear + first, r.species, pitch,
                               m.net_inputs});
    }

    void reserve_fit(std::int64_t pitch) {
        std::size_t size = 0;
        for (int k = 0; k < model_.layers; ++k) size += static_cast<std::size_t>(model_.neurons[k]);
        fit_.resize(static_cast<std::size_t>(pitch) * size);
    }

    // The fitting net: z of each layer, (width, n), then dE / dz in its place;
    // the energies of the atoms and dE / d input into input_bar.
    void fit(const Run<Real>& r, double* energies) {
        const MirapModel& m = model_;
        const Tables<Real>& t = tables_;
        const std::int64_t n = r.m, pitch = r.pitch;
        reserve_fit(pitch);
        Real* z[kMirapMaxLayers];
        z[0] = fit_.data();
        for (int k = 1; k < m.layers; ++k) z[k] = z[k - 1] + pitch * m.neurons[k - 1];
        // without energies the store of the last layer writes its dE / dz
        // (TopSlope), with them mirap_fit_top after it
        const bool top = energies == nullptr;
        const auto layer = [&](int k, auto load, const Real* a, int depth) {
            const bool typed = k == 0;
            if (top && k == m.layers - 1) {
                product(n, pitch, m.neurons[k], depth, a, t.weights[k], load,
                        TopSlope<Real>{z[k], t.biases[k], t.w_out, r.species, pitch,
                                       m.neurons[k], typed});
            } else {
                product(n, pitch, m.neurons[k], depth, a, t.weights[k], load,
                        AddBias<Real>{z[k], t.biases[k], r.species, pitch, m.neurons[k], typed});
            }
        };
        layer(0, Unchanged{}, r.input, m.net_inputs);
        for (int k = 1; k < m.layers; ++k) layer(k, Activated{}, z[k - 1], m.neurons[k - 1]);
        if (!top) {
            mirap_fit_top<Real><<<blocks(n), kBlock>>>(r, t, z[m.layers - 1], energies);
            MDAPY_LAUNCHED();
        }
        for (int k = m.layers - 1; k > 0; --k) {
            product(n, pitch, m.neurons[k - 1], m.neurons[k], z[k], t.weights_t[k], Unchanged{},
                    BySlope<Real>{z[k - 1], pitch});
        }
        product(n, pitch, m.net_inputs, m.neurons[0], z[0], t.weights_t[0], Unchanged{},
                ToInputs<Real>{r.input_bar, t.linear, r.species, pitch, m.net_inputs});
    }

    // the local descriptor's
    Buffer<Real4<Real>> angular_;
    Buffer<Real4<Real>> tb_;
    Buffer<std::int32_t> rj_;
    Buffer<std::int16_t> where_;
    Buffer<std::int32_t> na_;
    Buffer<int> most_, over_;
    Buffer<double> fa_;
    Buffer<std::uint32_t> forced_;
    Buffer<Real> parts_;  // of the products
#if !defined(MDAPY_GPU_HIP)
    SplitWeights split_;
#else
    std::unique_ptr<BlasLibrary> library_ = find_product_library();
#endif
    Buffer<unsigned long long> hbar_parts_;  // of mirap_message_backward
    Buffer<Real> work_, raw_, abar_, radj_, input_, input_bar_, directions_, fit_;
    // the message layers'
    Buffer<Real4<Real>> mpairs_, tmb_;
    Buffer<std::int32_t> mrj_, nm_;
    Buffer<std::int16_t> mwhere_;
    Buffer<unsigned long long> pulls_;
    Buffer<double> fm_;
    // the equivariant layers'
    std::unique_ptr<EquivariantNet<Real>> net_;
    const Real *init_ = nullptr, *init_t_ = nullptr, *init_b_ = nullptr;
    // the moments'
    Magnetic<Real> magnetic_{};
    Buffer<Real4<Real>> moments_, spin_pairs_, spin_t_;
    Buffer<std::int32_t> spin_neighbor_, spin_back_, spin_count_;
    Buffer<std::int16_t> spin_where_;
    Buffer<int> spin_over_;
    Buffer<Real> spin_sums_, spin_bar_, spin_own_;
    Buffer<double> spin_f_;
    const Real* moment_weights_t_ = nullptr;  // (width, features) of the first layer
    Buffer<Real> fit_geometry_;  // the first layer from the columns of the geometry
    bool still_fit_ = false;     // whether it is that of input_
    // the list, the positions and the box the geometry in input_ is of
    std::uint64_t placed_serial_ = 0, placed_version_ = 0;
    Box placed_box_{};
};

}  // namespace

}  // namespace mdapy::cuda
