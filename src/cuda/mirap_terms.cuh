// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The terms of MIRAP on the device that more than one file computes: the
// model's tables, the radial functions, harmonics and ZBL term of a pair, the
// readout of an atom and of a team of atoms, the loads and stores of the
// fitting net, and on the host the copy of a model to the device. No kernels.
// All but the two types of mirap_detail of internal linkage: each file has its
// own.

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "calculators/mirap.h"
#include "cuda/device.cuh"
#include "cuda/products.cuh"

namespace mdapy::cuda {

// The types of the tables, which the translation units of MIRAP pass between
// them (cuda/mirap_detail.cuh).
namespace mirap_detail {

using calculators::kMirapMaxL;
using calculators::kMirapMaxLayers;

// A readout on the device, as MirapProgram.
template <class Real>
struct Program {
    int l_max;
    int widths[kMirapMaxL + 1], ranks[kMirapMaxL + 1], probe_identity[kMirapMaxL + 1];
    int angular_size, angular_offset[kMirapMaxL + 1];
    int z_size, mixed_offset[kMirapMaxL + 1], probe_offset[kMirapMaxL + 1];
    int mix_start[kMirapMaxL + 1], probe_start[kMirapMaxL + 1];
    int dim, scalars, f_s0, f_sa;
    int quads, cubics, inter_terms, inter_size, squares;
    const Real *mix, *probe, *quad_c, *cub_c, *inter_c;
    const int *quad_f, *quad_u, *quad_v, *cub_f, *cub_u, *cub_v, *cub_w;
    const int *inter_k, *inter_u, *inter_v, *sq_f, *sq_k;
};

// The local descriptor and the fitting net on the device; null pointers for
// the parts a model has not.
template <class Real>
struct Tables {
    Program<Real> p;
    int types, basis, net_inputs, layers;
    int neurons[kMirapMaxLayers];
    const Real *rc_radial, *rc_angular, *coef_radial, *q_mean, *q_inv_std;
    const Real *irc_radial, *irc_angular;  // the inverses of the cutoffs
    const Real* weights[kMirapMaxLayers];    // (inputs, width) of each layer
    const Real* weights_t[kMirapMaxLayers];  // (width, inputs)
    const Real* biases[kMirapMaxLayers];
    const Real *w_out, *linear, *zbl, *takeover;
    const double* e_ref;  // of total energies thousands of eV, past the digits of a float
    // the angular coefficients: (types^2, cang_stride), each pair's (K,
    // cang_pitch) for the K radial functions of the kernels over pairs (rows
    // of zeros past basis), the channels padded with zeros to read in pieces
    // of 16 bytes; cang_size numbers in all, staged in the shared memory of a
    // block when cang_staged
    const Real* cang;
    int cang_pitch, cang_stride, cang_size;
    bool cang_staged;
    // the row of dE / d (angular sums) of an atom in the shared memory of
    // mirap_angular: the row of each harmonic of degree l padded with zeros
    // to xb_width[l] (whole pieces of 16 bytes), those of degree l from
    // xb_offset[l]; dE / d (sum chi^2) at xb_size; rows xb_pitch apart.
    // xb_dest the place in the row of each entry of abar, xb_pad the xb_pads
    // places of the zeros
    const int *xb_dest, *xb_pad;
    int xb_pads, xb_size, xb_pitch;
    int xb_offset[kMirapMaxL + 1], xb_width[kMirapMaxL + 1];
    bool mirror;   // the takeover of each pair that of its reverse
    bool uniform;  // the cutoffs of every pair the same: cut
    Real cut[4];   // the radial cutoff, its inverse, the angular cutoff, its inverse
};

}  // namespace mirap_detail

namespace {

using calculators::kMirapMaxL;
using calculators::kMirapMaxLayers;
using calculators::MirapModel;
using calculators::MirapProgram;

constexpr double kPi = 3.14159265358979323846;
// The radial functions of the local descriptor and of the message layers on
// the device, at most.
constexpr int kMaxBasis = 16;

// sqrt((2 - delta_m0) (l - m)! / (l + m)!) of the harmonics, at l (l + 1) / 2
// + m, l <= 6.
__constant__ double kNormsDouble[28] = {
    1.0, 1.0, 1.0, 1.0,
    0.5773502691896257, 0.28867513459481287, 1.0, 0.408248290463863,
    0.12909944487358055, 0.05270462766947299, 1.0, 0.31622776601683794,
    0.07453559924999299, 0.019920476822239894, 0.0070429521227376385, 1.0,
    0.2581988897471611, 0.048795003647426664, 0.009960238411119947, 0.002347650707579213,
    0.0007423923386456233, 1.0, 0.21821789023599236, 0.03450327796711771,
    0.005750546327852952, 0.00104990131391452, 0.00022383971222927231, 6.461695905544936e-05};
__constant__ float kNormsSingle[28] = {
    1.0f, 1.0f, 1.0f, 1.0f,
    0.5773502588272095f, 0.28867512941360474f, 1.0f, 0.40824830532073975f,
    0.12909944355487823f, 0.05270462855696678f, 1.0f, 0.3162277638912201f,
    0.07453560084104538f, 0.019920477643609047f, 0.007042952347546816f, 1.0f,
    0.25819888710975647f, 0.048795003443956375f, 0.009960238821804523f, 0.0023476507049053907f,
    0.0007423923234455287f, 1.0f, 0.2182178944349289f, 0.0345032773911953f,
    0.005750546231865883f, 0.001049901358783245f, 0.0002238397137261927f, 6.46169573883526e-05f};
static_assert(kMirapMaxL <= 6, "the norms of the harmonics go to l = 6");

template <class Real>
__device__ inline Real harmonic_norm(int k) {
    if constexpr (std::is_same_v<Real, float>) {
        return kNormsSingle[k];
    } else {
        return kNormsDouble[k];
    }
}

using mirap_detail::Program;
using mirap_detail::Tables;

// The row of an atom in a buffer of (rows, n), the atoms fastest: entry k at
// k * n.
template <class Real>
struct Column {
    Real* p;
    std::int64_t n;
    __device__ Real& operator[](int k) const { return p[k * n]; }
    __device__ Column operator+(int k) const { return {p + k * n, n}; }
};

template <class Real>
__device__ inline Column<Real> column(Real* base, std::int64_t n, std::int64_t i) {
    return {base + i, n};
}

__device__ inline std::int64_t atom_index() {
    return static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

template <class Real>
__device__ inline Real silu(Real z) {
    return z / (Real(1) + exp(-z));
}

// The cutoffs of a pair and their inverses: with uniform (Tables::uniform,
// the model's cutoffs those of every pair) the kernel parameters cut, else
// from the tables of the pairs.
//
// The kernels of the loops over the pairs of an atom take PL, plain, when the
// cutoffs are uniform and the model has no takeover (Mirap::plain_): uniform
// and the takeover then constants, they read neither table. A load not taken
// among the loads of the next pairs, read ahead, may share their scoreboard,
// and the work of each pair would wait for the next one's.
template <class Real>
__device__ __forceinline__ Real radial_cutoff(const Tables<Real>& m, int pair, bool uniform) {
    return uniform ? m.cut[0] : m.rc_radial[pair];
}
template <class Real>
__device__ __forceinline__ Real radial_inverse(const Tables<Real>& m, int pair, bool uniform) {
    return uniform ? m.cut[1] : m.irc_radial[pair];
}
template <class Real>
__device__ __forceinline__ Real angular_cutoff(const Tables<Real>& m, int pair, bool uniform) {
    return uniform ? m.cut[2] : m.rc_angular[pair];
}
template <class Real>
__device__ __forceinline__ Real angular_inverse(const Tables<Real>& m, int pair, bool uniform) {
    return uniform ? m.cut[3] : m.irc_angular[pair];
}
template <bool PL, class Real>
__device__ __forceinline__ bool uniform_of(const Tables<Real>& m) {
    return PL || m.uniform;
}
template <bool PL, class Real>
__device__ __forceinline__ const Real* takeover_of(const Tables<Real>& m) {
    return PL ? nullptr : m.takeover;
}

// r / rc from irc, the inverse of rc rounded, and one correction (FMA): the
// rounded quotient in nearly all cases, with no division.
template <class Real>
__device__ __forceinline__ Real over_cutoff(Real r, Real rc, Real irc) {
    const Real x0 = r * irc;
    return fma(fma(-x0, rc, r), irc, x0);
}

// sin(pi x) and cos(pi x), the argument reduced exactly.
__device__ __forceinline__ void sin_cos_pi(float x, float& s, float& c) {
    sincospif(x, &s, &c);
}
__device__ __forceinline__ void sin_cos_pi(double x, double& s, double& c) {
    sincospi(x, &s, &c);
}

// The envelope chi = (cos(pi r / rc) + 1) / 2 of a pair and its slope; irc
// the inverse of rc.
template <class Real>
__device__ inline void envelope(Real r, Real rc, Real irc, Real& chi, Real& slope) {
    if (r >= rc) {
        chi = slope = 0;
        return;
    }
    Real s, c;
    sin_cos_pi(over_cutoff(r, rc, irc), s, c);
    chi = Real(0.5) * c + Real(0.5);
    slope = -Real(0.5 * kPi) * s * irc;
}

// The radial functions (T_k(2 (r / rc - 1)^2 - 1) + 1) / 2 of
// calculators/mirap.cpp, unrolled to K functions, those past the model's
// unused; the slopes with D.
template <int K, bool D, class Real>
__device__ __forceinline__ void chebyshev_t(Real r, Real rc, Real irc, Real* f, Real* df) {
    static_assert(K >= 2, "two functions at least");
    const Real t = over_cutoff(r, rc, irc) - Real(1);
    const Real y = Real(2) * t * t - Real(1);
    const Real dy = Real(4) * t * irc;
    const Real y2 = Real(2) * y, half_dy = Real(0.5) * dy;
    Real previous = 1, current = y, d_previous = 0, d_current = 1;
    f[0] = 1;
    f[1] = Real(0.5) * (y + Real(1));
    if constexpr (D) {
        df[0] = 0;
        df[1] = half_dy;
    }
#pragma unroll
    for (int k = 2; k < K; ++k) {
        const Real next = y2 * current - previous;
        f[k] = Real(0.5) * (next + Real(1));
        if constexpr (D) {
            const Real d_next = y2 * d_current + (current + current - d_previous);
            df[k] = d_next * half_dy;
            d_previous = d_current;
            d_current = d_next;
        }
        previous = current;
        current = next;
    }
}

// The polynomials T_k alone: their sums with weights give those of the functions,
// (sum w T_k + sum w) / 2, with half the work a pair.
template <int K, class Real>
__device__ __forceinline__ void chebyshev(Real r, Real rc, Real irc, Real* polynomial) {
    const Real t = over_cutoff(r, rc, irc) - Real(1);
    const Real y = Real(2) * t * t - Real(1), y2 = Real(2) * y;
    polynomial[0] = 1;
    polynomial[1] = y;
#pragma unroll
    for (int k = 2; k < K; ++k) polynomial[k] = y2 * polynomial[k - 1] - polynomial[k - 2];
}

// The distance the radial functions of a pair see under the ZBL takeover.
template <class Real>
__device__ inline Real effective(const Real* takeover, int pair, Real r, Real& dq) {
    dq = 1;
    if (takeover == nullptr) return r;
    const Real high = takeover[2 * pair + 1];
    if (r >= high) return r;
    const Real w = Real(0.5) * (high - takeover[2 * pair]), t = (high - r) / w;
    if (t >= Real(1)) {
        dq = 0;
        return high - Real(0.5) * w;
    }
    const Real t2 = t * t;
    dq = Real(1) - t2 * (Real(3) - Real(2) * t);
    return high - w * (t - t2 * (t - Real(0.5) * t2));
}

// x / d for a small constant d: in float x times 1 / d (a division by 3
// takes the slow path of the quotient where x is 0, at the pairs of a
// perfect lattice in a plane of z), in double the quotient.
template <class Real>
__device__ __forceinline__ Real quotient(Real x, int d) {
    if constexpr (std::is_same_v<Real, float>) {
        return x * (1.0f / static_cast<float>(d));
    } else {
        return x / static_cast<Real>(d);
    }
}

// f(0), ..., f(N - 1), the numbers as std::integral_constant.
template <class F, int... I>
__device__ __forceinline__ void each_of(F&& f, std::integer_sequence<int, I...>) {
    (f(std::integral_constant<int, I>{}), ...);
}
template <int N, class F>
__device__ __forceinline__ void each_of(F&& f) {
    each_of(f, std::make_integer_sequence<int, N>{});
}

// The harmonics of the degrees LA to L, as harmonics_t, each passed to
// emit(index, y), the index as std::integral_constant.
template <int LA, int L, class Real, class Emit>
__device__ __forceinline__ void harmonics_of(Real ux, Real uy, Real uz, Emit&& emit) {
    Real cm = 1, sm = 0, factorial = 1;
    each_of<L + 1>([&](auto order) {
        constexpr int m = decltype(order)::value;
        if constexpr (m > 0) {
            const Real c = ux * cm - uy * sm, s = ux * sm + uy * cm;
            cm = c;
            sm = s;
            factorial *= Real(2 * m - 1);
        }
        Real q1 = factorial, q2 = 0;
        each_of<L + 1 - m>([&](auto above) {
            constexpr int l = m + decltype(above)::value;
            Real q = q1;
            if constexpr (l == m + 1) q = Real(2 * m + 1) * uz * q1;
            if constexpr (l > m + 1) {
                q = quotient(Real(2 * l - 1) * uz * q1 - Real(l + m - 1) * q2, l - m);
            }
            if constexpr (l > m) {
                q2 = q1;
                q1 = q;
            }
            if constexpr (l >= LA) {
                const Real value = harmonic_norm<Real>(l * (l + 1) / 2 + m) * q;
                emit(std::integral_constant<int, l * l + l + m>{}, value * cm);
                if constexpr (m > 0) emit(std::integral_constant<int, l * l + l - m>{}, value * sm);
            }
        });
    });
}

// The Schmidt-normalized real harmonics of calculators/mirap.cpp, in its
// order, unrolled to degree L, each passed to emit(index, y, dy/dux, dy/duy,
// dy/duz), the index a constant (the derivatives with D).
template <int L, bool D, class Real, class Emit>
__device__ __forceinline__ void harmonics_t(Real ux, Real uy, Real uz, Emit&& emit) {
    Real cm[L + 1], sm[L + 1];
    [[maybe_unused]] Real cx[L + 1], cy[L + 1], sx[L + 1], sy[L + 1];
    cm[0] = 1;
    sm[0] = 0;
    if constexpr (D) cx[0] = cy[0] = sx[0] = sy[0] = 0;
#pragma unroll
    for (int m = 0; m < L; ++m) {
        cm[m + 1] = ux * cm[m] - uy * sm[m];
        sm[m + 1] = ux * sm[m] + uy * cm[m];
        if constexpr (D) {
            cx[m + 1] = cm[m] + ux * cx[m] - uy * sx[m];
            cy[m + 1] = ux * cy[m] - sm[m] - uy * sy[m];
            sx[m + 1] = sm[m] + ux * sx[m] + uy * cx[m];
            sy[m + 1] = ux * sy[m] + cm[m] + uy * cy[m];
        }
    }
    Real factorial = 1;  // (2m - 1)!!
#pragma unroll
    for (int m = 0; m <= L; ++m) {
        if (m > 0) factorial *= Real(2 * m - 1);
        Real q1 = factorial, q2 = 0;
        [[maybe_unused]] Real dq1 = 0, dq2 = 0;
#pragma unroll
        for (int l = m; l <= L; ++l) {
            Real q;
            [[maybe_unused]] Real dq = 0;
            if (l == m) {
                q = q1;
                if constexpr (D) dq = dq1;
            } else if (l == m + 1) {
                q = Real(2 * m + 1) * uz * q1;
                if constexpr (D) dq = Real(2 * m + 1) * (q1 + uz * dq1);
            } else {
                q = quotient(Real(2 * l - 1) * uz * q1 - Real(l + m - 1) * q2, l - m);
                if constexpr (D) {
                    dq = quotient(Real(2 * l - 1) * (q1 + uz * dq1) - Real(l + m - 1) * dq2, l - m);
                }
            }
            if (l > m) {
                q2 = q1;
                q1 = q;
                if constexpr (D) {
                    dq2 = dq1;
                    dq1 = dq;
                }
            }
            const Real norm = harmonic_norm<Real>(l * (l + 1) / 2 + m);
            if constexpr (D) {
                emit(l * l + l + m, norm * q * cm[m], norm * q * cx[m], norm * q * cy[m],
                     norm * dq * cm[m]);
                if (m > 0) {
                    emit(l * l + l - m, norm * q * sm[m], norm * q * sx[m], norm * q * sy[m],
                         norm * dq * sm[m]);
                }
            } else {
                emit(l * l + l + m, norm * q * cm[m], Real(0), Real(0), Real(0));
                if (m > 0) emit(l * l + l - m, norm * q * sm[m], Real(0), Real(0), Real(0));
            }
        }
    }
}

// The ZBL term of an atom from an angular pair of length r, half that of the
// pair, within its outer radius: dE / dr, the energy added to *energy.
template <class Real>
__device__ inline Real zbl_half(const Tables<Real>& m, int pair, Real r, Real rca,
                                double* energy) {
    const Real* z = m.zbl + 12 * pair;
    const Real outer = z[3];
    if (r >= (outer < rca ? outer : rca)) return 0;
    const Real zz = z[0], inverse_length = z[1], inner = z[2];
    const Real xr = r * inverse_length;
    Real phi = 0, dphi = 0;
    for (int b = 0; b < 4; ++b) {
        const Real beta = z[5 + 2 * b];
        const Real ex = z[4 + 2 * b] * exp(-beta * xr);
        phi += ex;
        dphi -= beta * ex;
    }
    dphi *= inverse_length;
    const Real width = Real(1) / (outer - inner);
    Real u = (r - inner) * width;
    u = u < Real(0) ? Real(0) : (u > Real(1) ? Real(1) : u);
    Real sine, cosine;
    sin_cos_pi(u, sine, cosine);
    const Real fc = Real(0.5) * cosine + Real(0.5);
    const Real dfc = -Real(0.5 * kPi) * sine * width;
    if (energy != nullptr) *energy += static_cast<double>(Real(0.5) * zz * phi * fc / r);
    return Real(0.5) * zz * (dphi * fc + phi * dfc - phi * fc / r) / r;
}

template <class Real, class V>
__device__ inline void mix_forward(const Program<Real>& p, V x, V z, V inter) {
    for (int l = 1; l <= p.l_max; ++l) {
        const int w = p.widths[l], xo = p.angular_offset[l], zo = p.mixed_offset[l];
        const Real* mix = p.mix + p.mix_start[l];
        for (int m = 0; m < 2 * l + 1; ++m) {
            const V xm = x + (xo + m * w);
            for (int c2 = 0; c2 < w; ++c2) {
                Real s = xm[c2];
                for (int c = 0; c < w; ++c) s += xm[c] * mix[c * w + c2];
                z[zo + m * w + c2] = s;
            }
        }
        if (!p.probe_identity[l]) {
            const int k_count = p.ranks[l], po = p.probe_offset[l];
            const Real* probe = p.probe + p.probe_start[l];
            for (int m = 0; m < 2 * l + 1; ++m) {
                for (int k = 0; k < k_count; ++k) {
                    Real s = 0;
                    for (int c = 0; c < w; ++c) s += z[zo + m * w + c] * probe[c * k_count + k];
                    z[po + m * k_count + k] = s;
                }
            }
        }
    }
    for (int k = 0; k < p.inter_size; ++k) inter[k] = 0;
    for (int t = 0; t < p.inter_terms; ++t) {
        inter[p.inter_k[t]] += p.inter_c[t] * z[p.inter_u[t]] * z[p.inter_v[t]];
    }
}

template <class Real, class V>
__device__ inline void features_forward(const Program<Real>& p, V a0, V z, V inter, V out) {
    for (int f = 0; f < p.dim; ++f) out[f] = 0;
    for (int f = 0; f < p.scalars; ++f) out[f] = a0[f];
    for (int t = 0; t < p.quads; ++t) {
        out[p.quad_f[t]] += p.quad_c[t] * z[p.quad_u[t]] * z[p.quad_v[t]];
    }
    for (int t = 0; t < p.cubics; ++t) {
        out[p.cub_f[t]] += p.cub_c[t] * z[p.cub_u[t]] * z[p.cub_v[t]] * z[p.cub_w[t]];
    }
    for (int t = 0; t < p.squares; ++t) {
        const Real v = inter[p.sq_k[t]];
        out[p.sq_f[t]] += v * v;
    }
}

// The readout of a team of Lanes atoms, a lane for each, by team_warps<Lanes>()
// warps that share its values in shared memory, a row of Lanes numbers
// each, entry (row, lane) at row * Lanes + lane: Z (the mixed moments, then
// the probes), the coupled components and a row of ones. The coupled
// components and the features are lists of products of three rows (Team),
// each warp summing those of the targets it owns. Backwards each warp owns
// rows of Z and of the coupled components, whose derivatives it sums in
// registers over the terms of every product they enter: by the features,
// whose derivatives are staged in shared memory after the values a phase at
// a time, then by the coupled components, whose derivatives are summed
// first. No atomics. A readout that does not fit runs a thread per atom
// (mirap_readout).
constexpr int kTeamThreads = 16 * kLanes;
// the least atoms of a team on any device: see least_lanes
#if defined(MDAPY_GPU_HIP)
constexpr int kLeastLanes = kLanes / 4;
#else
constexpr int kLeastLanes = kLanes / 2;
#endif
// A team is of kLanes atoms, or where their values are more than the shared
// memory holds, of half as many, by twice the groups of as many threads, still
// called warps.
template <int Lanes>
constexpr int team_warps() {
    static_assert(Lanes == kLanes || Lanes == kLanes / 2 || Lanes == kLeastLanes, "a warp or a part of one");
    return kTeamThreads / Lanes;
}

// The barrier of the lanes of this thread's group. Two groups that share a warp
// go through loops of their own, so each waits for its own lanes alone. On AMD
// GPUs the lanes of a group share a wavefront, which runs them together and
// its operations on shared memory in their order: the fence keeps the compiler
// from another.
template <int Lanes>
__device__ __forceinline__ void team_sync() {
#if defined(MDAPY_GPU_HIP)
    __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");
#else
    if constexpr (Lanes < kLanes) {
        const unsigned first = threadIdx.x / Lanes % (kLanes / Lanes) * Lanes;
        __syncwarp(((1u << Lanes) - 1u) << first);
        return;
    }
    MDAPY_SYNC_LANES();
#endif
}

// The least atoms of a team, for readouts whose values are more than the shared
// memory of a block holds for kLanes: in double, and on AMD GPUs, whose blocks
// have 64 kB, in float too.
template <class Real>
constexpr int least_lanes() {
#if defined(MDAPY_GPU_HIP)
    return std::is_same_v<Real, float> ? kLanes / 2 : kLeastLanes;
#else
    return std::is_same_v<Real, float> ? kLanes : kLanes / 2;
#endif
}

// Calls f(lanes) with the atoms of a team as a constant, from kLanes by halves
// to least_lanes, until f returns true.
template <class Real, int Lanes = kLanes, class F>
void each_team(F&& f) {
    if (f(std::integral_constant<int, Lanes>{})) return;
    if constexpr (Lanes > least_lanes<Real>()) each_team<Real, Lanes / 2>(f);
}

// The bounds of the kernels of a team readout: the rows a warp owns
// backwards and the channels of a degree l >= 1, at most.
template <int Slots, int Width>
struct TeamShape {
    static constexpr int slots = Slots, width = Width, most = Slots > Width ? Slots : Width;
};

// The blocks of a team readout an SM holds at least, for the bound of the
// registers of a thread: two where the numbers it keeps in registers (the
// sums of the rows a warp owns, the channels it mixes) leave room for it.
template <class Real>
constexpr int team_blocks(int numbers) {
    return numbers * static_cast<int>(sizeof(Real)) <= 64 ? 2 : 1;
}

// The shapes in the order they are tried, the first that holds a readout
// taken.
constexpr int kTeamShapes = 6;
constexpr int kTeamShapeSlots[kTeamShapes] = {8, 16, 24, 32, 32, 40};
constexpr int kTeamShapeWidth[kTeamShapes] = {16, 16, 16, 16, 32, 32};

// Whether teams of Lanes atoms have kernels of shape k. Those of a part of a warp have
// three: they own more of the rows with the slots of a shape, serve readouts of
// many, and each shape is compiled again for them.
template <int Lanes>
constexpr bool team_has_shape(int k) {
    return Lanes == kLanes || k == 1 || k == 2 || k == 4;
}

// Calls f(shape) with shape k as a type.
template <int Lanes = kLanes, class F>
void with_team_shape(int k, F&& f) {
    if constexpr (Lanes < kLanes) {
        switch (k) {
            case 1: f(TeamShape<16, 16>{}); break;
            case 2: f(TeamShape<24, 16>{}); break;
            default: f(TeamShape<32, 32>{}); break;
        }
    } else {
        switch (k) {
            case 0: f(TeamShape<8, 16>{}); break;
            case 1: f(TeamShape<16, 16>{}); break;
            case 2: f(TeamShape<24, 16>{}); break;
            case 3: f(TeamShape<32, 16>{}); break;
            case 4: f(TeamShape<32, 32>{}); break;
            default: f(TeamShape<40, 32>{}); break;
        }
    }
}

// A readout of a team on the device. An entry of its lists is four ints:
// the places in shared memory of the three rows whose product, times the
// coefficient, it adds, in bytes from the lane's first value (row * Lanes *
// sizeof(Real)), then the coefficient, a float; in double the coefficients
// are apart, at the places of the entries. Forwards the entries are in
// segments, one for each target. W is team_warps<Lanes>().
template <class Real>
struct Team {
    int rows;             // the values: Z, the coupled components, the row of ones
    int one;              // the row of ones
    int phases;           // of the features, backwards
    const int* fwd_at;    // (2, W + 1): the segments of each warp, the coupled
                          // components', then the features'
    const int2* segs;     // the target of each and the end of its entries, which begin
                          // where those of the one before end
    const int4* fwd;
    const Real* fwd_c;
    const int* stage_at;  // (phases + 1): the features each phase stages, in stage_f
    const int* stage_f;
    const int* bwd_at;    // ((phases + 1) W + 1): the runs of each warp in each
                          // phase, the last phase that of the coupled components
    const int2* runs;     // the slot of each and the end of its entries, as segs
    const int4* bwd;
    const Real* bwd_c;
    const int* slot_row;  // (W, slots): the row each slot sums, -1 for none
};

// The first of items numbered from base, dealt to the warps in turn, that
// is this warp's.
template <int Lanes = kLanes>
__device__ __forceinline__ int team_first(int base, int warp) {
    constexpr int W = team_warps<Lanes>();
    return ((warp - base) % W + W) % W;
}

// Calls f(W) with the channels w, from W to Most, as a constant.
template <int W, int Most, class F>
__device__ __forceinline__ void with_channels(int w, F&& f) {
    if constexpr (W <= Most) {
        if (w == W) {
            f(std::integral_constant<int, W>{});
        } else {
            with_channels<W + 1, Most>(w, f);
        }
    }
}

// The entries a warp reads from a list, team_batch at a time, in the
// shared memory of its block (before the values): team_batch entries a warp,
// then in double their coefficients.
template <class Real>
struct TeamStream {
    int4* e;
    Real* c;
};

template <class Real, int Lanes = kLanes>
constexpr int team_batch() {
    return std::is_same_v<Real, float> ? Lanes : Lanes / 2;
}

template <class Real, int Lanes = kLanes>
constexpr std::size_t team_stream_bytes() {
    return static_cast<std::size_t>(team_warps<Lanes>()) * team_batch<Real, Lanes>() *
           (sizeof(int4) + (std::is_same_v<Real, float> ? 0 : sizeof(Real)));
}

template <class Real, int Lanes = kLanes>
__device__ __forceinline__ TeamStream<Real> team_stream_of(unsigned char* shared, int warp) {
    constexpr int B = team_batch<Real, Lanes>();
    TeamStream<Real> st;
    st.e = reinterpret_cast<int4*>(shared) + warp * B;
    st.c = reinterpret_cast<Real*>(shared + team_warps<Lanes>() * B * sizeof(int4)) + warp * B;
    return st;
}

// The term of entry e, k in the stream, vb the values of the lane's atom.
template <class Real>
__device__ __forceinline__ Real team_term(const int4& e, const Real* coef, int k,
                                          const unsigned char* vb) {
    Real c;
    if constexpr (std::is_same_v<Real, float>) {
        c = __int_as_float(e.w);
    } else {
        c = coef[k];
    }
    const auto at = [&](int offset) { return *reinterpret_cast<const Real*>(vb + offset); };
    return c * at(e.x) * at(e.y) * at(e.z);
}

// sum and the terms of the entries [k, end) of the stream, in their order,
// four read at a time.
template <class Real>
__device__ __forceinline__ Real team_run(const TeamStream<Real>& st, int k, int end,
                                         const unsigned char* vb, Real sum) {
    for (; k + 4 <= end; k += 4) {
        const int4 e0 = st.e[k], e1 = st.e[k + 1], e2 = st.e[k + 2], e3 = st.e[k + 3];
        const Real t0 = team_term(e0, st.c, k, vb), t1 = team_term(e1, st.c, k + 1, vb);
        const Real t2 = team_term(e2, st.c, k + 2, vb), t3 = team_term(e3, st.c, k + 3, vb);
        sum += t0;
        sum += t1;
        sum += t2;
        sum += t3;
    }
    for (; k < end; ++k) sum += team_term(st.e[k], st.c, k, vb);
    return sum;
}

// The runs [r0, r1) of a list, each a target and the end of its entries
// (which begin at q for the first, where the one before ends for the rest):
// the sum of the terms of each, in their order, passed to flush(target,
// sum). The warp reads the entries into its stream team_batch at a time, the
// next ones while it sums the last; with Ahead, each run while it sums the
// one before (two registers more).
template <bool Ahead, int Lanes = kLanes, class Real, class Flush>
__device__ inline void team_stream(const int4* list, const Real* coef, const int2* runs, int r0,
                                   int r1, int q, const unsigned char* vb, int lane,
                                   const TeamStream<Real>& st, Flush&& flush) {
    constexpr int B = team_batch<Real, Lanes>();
    if (r0 == r1) return;
    const int end = __ldg(runs + r1 - 1).y;
    int r = r0;
    int2 run = __ldg(runs + r);
    [[maybe_unused]] int2 after = run;
    if (Ahead && r + 1 < r1) after = __ldg(runs + r + 1);
    int4 e{};
    [[maybe_unused]] Real c = 0;
    const auto fetch = [&](int at) {
        if (lane < B && at < end) {
            e = __ldg(list + at);
            if constexpr (!std::is_same_v<Real, float>) c = __ldg(coef + at);
        }
    };
    fetch(q + lane);
    Real sum = 0;
    for (int b = q; b < end; b += B) {
        team_sync<Lanes>();
        if (lane < B) {
            st.e[lane] = e;
            if constexpr (!std::is_same_v<Real, float>) st.c[lane] = c;
        }
        team_sync<Lanes>();
        fetch(b + B + lane);
        const int m = end - b < B ? end - b : B;
        int k = 0;
        for (;;) {
            const int stop = run.y - b < m ? run.y - b : m;
            sum = team_run(st, k, stop, vb, sum);
            k = stop;
            if (run.y > b + m) break;  // it goes on in the next entries
            flush(run.x, sum);
            sum = 0;
            if (++r == r1) break;
            if constexpr (Ahead) {
                run = after;
                if (r + 1 < r1) after = __ldg(runs + r + 1);
            } else {
                run = __ldg(runs + r);
            }
        }
    }
    for (; r < r1; ++r) flush(__ldg(runs + r).x, Real(0));  // no entries at all
}

// The W channels of a moment, rows Lanes apart from row, mixed in place.
template <int W, int Lanes = kLanes, class Real>
__device__ __forceinline__ void team_mix_group(Real* row, const Real* mix) {
    Real out[W];
#pragma unroll
    for (int c2 = 0; c2 < W; ++c2) out[c2] = row[c2 * Lanes];
#pragma unroll 1
    for (int c = 0; c < W; ++c) {
        const Real xc = row[c * Lanes];
        const Real* mc = mix + c * W;
#pragma unroll
        for (int c2 = 0; c2 < W; ++c2) out[c2] += xc * __ldg(mc + c2);
    }
#pragma unroll
    for (int c2 = 0; c2 < W; ++c2) row[c2 * Lanes] = out[c2];
}

// The normalized angular moments x(k) of the lane's atoms into the rows of
// their mixed moments (the same places), then mixed in place, each (l, m) by
// a warp, at most Width channels; then the probes. Ends with the block's
// barrier.
template <int Width, int Lanes = kLanes, class Real, class X>
__device__ inline void team_mix(const Program<Real>& p, Real* v, int warp, int lane, X&& x) {
    constexpr int warps = team_warps<Lanes>();
#pragma unroll 4
    for (int k = warp; k < p.angular_size; k += warps) v[k * Lanes + lane] = x(k);
    MDAPY_SYNC_BLOCK();
    int group = 0;
    for (int l = 1; l <= p.l_max; ++l) {
        const int w = p.widths[l], zo = p.mixed_offset[l];
        const Real* mix = p.mix + p.mix_start[l];
        for (int m = team_first<Lanes>(group, warp); m < 2 * l + 1; m += warps) {
            Real* row = v + (zo + m * w) * Lanes + lane;
            with_channels<1, Width>(w, [&](auto channels) {
                team_mix_group<decltype(channels)::value, Lanes>(row, mix);
            });
        }
        group += 2 * l + 1;
    }
    MDAPY_SYNC_BLOCK();
    int at = 0;
    for (int l = 1; l <= p.l_max; ++l) {
        if (p.probe_identity[l]) continue;
        const int w = p.widths[l], k_count = p.ranks[l], zo = p.mixed_offset[l];
        const int po = p.probe_offset[l], items = (2 * l + 1) * k_count;
        const Real* probe = p.probe + p.probe_start[l];
        for (int t = team_first<Lanes>(at, warp); t < items; t += warps) {
            const int m = t / k_count, k = t - m * k_count;
            Real s = 0;
            for (int c = 0; c < w; ++c) {
                s += v[(zo + m * w + c) * Lanes + lane] * __ldg(probe + c * k_count + k);
            }
            v[(po + m * k_count + k) * Lanes + lane] = s;
        }
        at += items;
    }
    MDAPY_SYNC_BLOCK();
}

// The products of list part (0: the coupled components, 1: the features)
// of the targets this warp owns, each sum passed to store(target, sum); vb
// the values of the lane's atom.
template <int Lanes = kLanes, class Real, class Store>
__device__ inline void team_products(const Team<Real>& tm, int part, const unsigned char* vb,
                                     int warp, int lane, const TeamStream<Real>& st,
                                     Store&& store) {
    const int* at = tm.fwd_at + part * (team_warps<Lanes>() + 1);
    const int g0 = at[warp], g1 = at[warp + 1];
    const int q = g0 == 0 ? 0 : __ldg(tm.segs + g0 - 1).y;
    team_stream<false, Lanes>(tm.fwd, tm.fwd_c, tm.segs, g0, g1, q, vb, lane, st, store);
}

// The atom of a lane of a team; lanes past the atoms compute the last one
// again and write nothing.
template <int Lanes = kLanes>
__device__ inline std::int64_t team_atom(std::int64_t n, int lane, bool& here) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * Lanes + lane;
    here = i < n;
    return here ? i : n - 1;
}

// The radial channel c of the local descriptor of an atom of species ti
// before its normalization, from its column of raw.
template <class Real>
__device__ inline Real radial_channel(const Tables<Real>& m, int ti, Column<Real> raw, int c) {
    const int types = m.types, kr = m.basis, w0 = m.p.widths[0];
    const Column<Real> sums = raw + (m.p.angular_size + 2);
    // the sums of species b, function k at b * kr + k, their coefficients
    // w0 apart (zero sums add nothing: no test, the loads run ahead)
    const Real* coef = m.coef_radial + static_cast<std::int64_t>(ti * types) * kr * w0 + c;
    const int count = types * kr;
    Real s = 0;
#pragma unroll 4
    for (int q = 0; q < count; ++q) s += sums[q] * __ldg(coef + q * w0);
    return s;
}

// The sigmoid in the products: in float by the fast exponential and
// quotient (a few ulp), for the precise quotient calls a slow path which
// spills the sums a thread holds.
template <class Real>
__device__ __forceinline__ Real product_sigmoid(Real z) {
    if constexpr (std::is_same_v<Real, float>) {
        return __fdividef(1.0f, 1.0f + __expf(-z));
    } else {
        return Real(1) / (Real(1) + exp(-z));
    }
}

// The layers of the fitting net after the first read the activations of the
// layer before (again for each tile of columns).
struct Activated {
    template <class Real>
    __device__ Real operator()(Real v) const {
        if constexpr (std::is_same_v<Real, float>) {
            return v * product_sigmoid(v);
        } else {
            return silu(v);
        }
    }
};

#if !defined(MDAPY_GPU_HIP)
// The activations a of a layer from its z, (width, pitch).
__global__ void mirap_activate(std::int64_t n, std::int64_t pitch, int width, const float* z,
                               float* a) {
    const std::int64_t fours = (n + 3) / 4;
    const std::int64_t t = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= fours * width) return;
    const std::int64_t i = t % fours * 4, at = t / fours * pitch + i;
    const int count = n - i < 4 ? static_cast<int>(n - i) : 4;
    float v[4];
    get_four(z + at, count, v);
#pragma unroll
    for (int x = 0; x < 4; ++x) v[x] = Activated{}(v[x]);
    put_four(a + at, count, v);
}
#endif

// The places of the rows of four atoms from i (count of them; the first
// again past them) in a table of rows of width numbers by species.
struct SpeciesRows {
    int at[4];
    __device__ SpeciesRows(const std::int32_t* species, std::int64_t i, int count, int width) {
#pragma unroll
        for (int x = 0; x < 4; ++x) at[x] = species[i + (x < count ? x : 0)] * width;
    }
};

// The stores of the products (products.cuh): into buffers (width, pitch), a
// column of four neighboring rows from i, count of them, at a time.

// z of a layer: the sum and the bias, that of the first layer by the species
// of the atom.
template <class Real>
struct AddBias {
    Real* z;
    const Real* bias;
    const std::int32_t* species;
    std::int64_t pitch;
    int width;
    bool typed;
    struct Four {
        Real* z;
        const Real* bias;
        SpeciesRows rows;
        std::int64_t pitch;
        int count;
        __device__ void operator()(const Real (&s)[4], int c) const {
            Real out[4];
#pragma unroll
            for (int x = 0; x < 4; ++x) out[x] = s[x] + bias[rows.at[x] + c];
            put_four(z + c * pitch, count, out);
        }
    };
    __device__ Four rows(std::int64_t i, int count) const {
        return {z + i, bias, SpeciesRows(species, i, count, typed ? width : 0), pitch, count};
    }
};

// Sums added to those of from, into z.
template <class Real>
struct AddTo {
    Real* z;
    const Real* from;
    std::int64_t pitch;
    struct Four {
        Real* z;
        const Real* from;
        std::int64_t pitch;
        int count;
        __device__ void operator()(const Real (&s)[4], int c) const {
            Real v[4];
            get_four(from + c * pitch, count, v);
#pragma unroll
            for (int x = 0; x < 4; ++x) v[x] += s[x];
            put_four(z + c * pitch, count, v);
        }
    };
    __device__ Four rows(std::int64_t i, int count) const {
        return {z + i, from + i, pitch, count};
    }
};

// The weights of a layer, (inputs, width) row-major, as (width, inputs).
std::vector<double> transposed(const std::vector<double>& w, int width) {
    if (width == 0) return {};
    const std::size_t inputs = w.size() / static_cast<std::size_t>(width);
    std::vector<double> t(w.size());
    for (std::size_t q = 0; q < inputs; ++q) {
        for (std::size_t o = 0; o < static_cast<std::size_t>(width); ++o) {
            t[o * inputs + q] = w[q * width + o];
        }
    }
    return t;
}

// The readout of the local descriptor without the features of the moments, the
// last ones, which have kernels of their own.
MirapProgram geometric(const MirapModel& m) {
    MirapProgram p = m;
    if (m.spin.features) p.dim = m.spin.first;
    return p;
}

// Device copies of the model's tables, packed into one buffer of numbers and
// one of indices, and the pointers of the views into them.
template <class Real>
class Packed {
public:
    // values at target, at a multiple of align numbers: by four, as the products read them
    void add(const Real** target, const std::vector<double>& values, std::size_t align = 4) {
        if (values.empty()) {
            *target = nullptr;
            return;
        }
        while (real_host_.size() % align != 0) real_host_.push_back(Real(0));
        reals_.push_back({target, real_host_.size()});
        real_host_.insert(real_host_.end(), values.begin(), values.end());
    }
    void add(const int** target, const std::vector<int>& values) {
        if (values.empty()) {
            *target = nullptr;
            return;
        }
        ints_.push_back({target, int_host_.size()});
        int_host_.insert(int_host_.end(), values.begin(), values.end());
    }
    void upload() {
        real_.upload(real_host_.data(), real_host_.size());
        int_.upload(int_host_.data(), int_host_.size());
        for (const auto& [target, offset] : reals_) *target = real_.data() + offset;
        for (const auto& [target, offset] : ints_) *target = int_.data() + offset;
        real_host_ = {};
        int_host_ = {};
        reals_ = {};
        ints_ = {};
    }

private:
    std::vector<Real> real_host_;
    std::vector<int> int_host_;
    std::vector<std::pair<const Real**, std::size_t>> reals_;
    std::vector<std::pair<const int**, std::size_t>> ints_;
    Buffer<Real> real_;
    Buffer<int> int_;
};

template <class Real>
void describe(const MirapProgram& source, Program<Real>& p, Packed<Real>& packed) {
    p.l_max = source.l_max;
    for (int l = 0; l <= kMirapMaxL; ++l) {
        p.widths[l] = source.widths[l];
        p.ranks[l] = source.ranks[l];
        p.probe_identity[l] = source.probe_identity[l] ? 1 : 0;
        p.angular_offset[l] = source.angular_offset[l];
        p.mixed_offset[l] = source.mixed_offset[l];
        p.probe_offset[l] = source.probe_offset[l];
        p.mix_start[l] = source.mix_start[l];
        p.probe_start[l] = source.probe_start[l];
    }
    p.angular_size = source.angular_size;
    p.z_size = source.z_size;
    p.dim = source.dim;
    p.scalars = source.scalars;
    p.f_s0 = source.f_s0;
    p.f_sa = source.f_sa;
    p.quads = static_cast<int>(source.quad_f.size());
    p.cubics = static_cast<int>(source.cub_f.size());
    p.inter_terms = static_cast<int>(source.inter_k.size());
    p.inter_size = source.inter_size;
    p.squares = static_cast<int>(source.sq_f.size());
    packed.add(&p.mix, source.mix);
    packed.add(&p.probe, source.probe);
    packed.add(&p.quad_c, source.quad_c);
    packed.add(&p.cub_c, source.cub_c);
    packed.add(&p.inter_c, source.inter_c);
    packed.add(&p.quad_f, source.quad_f);
    packed.add(&p.quad_u, source.quad_u);
    packed.add(&p.quad_v, source.quad_v);
    packed.add(&p.cub_f, source.cub_f);
    packed.add(&p.cub_u, source.cub_u);
    packed.add(&p.cub_v, source.cub_v);
    packed.add(&p.cub_w, source.cub_w);
    packed.add(&p.inter_k, source.inter_k);
    packed.add(&p.inter_u, source.inter_u);
    packed.add(&p.inter_v, source.inter_v);
    packed.add(&p.sq_f, source.sq_f);
    packed.add(&p.sq_k, source.sq_k);
}

// The numbers of a piece of 16 bytes.
template <class Real>
constexpr int quad_of() {
    return 16 / static_cast<int>(sizeof(Real));
}

// The most shared memory a block takes to stage the angular coefficients.
constexpr std::size_t kAngularStageBytes = 16 * 1024;

// The K of the kernels over pairs (with_pair_bounds) for basis radial
// functions.
constexpr int pair_basis(bool plain, int basis) { return plain && basis <= 9 ? 9 : kMaxBasis; }

// The padded table of the angular coefficients (Tables::cang).
template <class Real>
void angular_table(const MirapModel& m, Tables<Real>& t, Packed<Real>& packed) {
    const int types = m.types, kr = m.basis, wa = m.l_max >= 1 ? m.widths[1] : 0;
    t.cang = nullptr;
    t.cang_pitch = t.cang_stride = t.cang_size = 0;
    t.cang_staged = false;
    if (wa == 0 || kr == 0) return;
    // rows of whole pieces; the blocks of the pairs a piece of banks
    // apart (the 32 banks of 4 bytes), as the lanes of a warp read those
    // of their own pairs
    constexpr int q = quad_of<Real>(), banks = 128 / static_cast<int>(sizeof(Real));
    const int pitch = (wa + q - 1) / q * q;
    // the rows of every radial function of the kernels (zeros past kr),
    // which then read them all
    const int rows = pair_basis(t.uniform && m.takeover.empty(), kr);
    int stride = rows * pitch;
    while (stride % banks != q) stride += q;
    std::vector<double> table(static_cast<std::size_t>(types) * types * stride, 0.0);
    for (int pair = 0; pair < types * types; ++pair) {
        for (int k = 0; k < kr; ++k) {
            for (int c = 0; c < wa; ++c) {
                table[static_cast<std::size_t>(pair) * stride + k * pitch + c] =
                    m.coef_angular[(static_cast<std::size_t>(pair) * kr + k) * wa + c];
            }
        }
    }
    packed.add(&t.cang, table, q);
    t.cang_pitch = pitch;
    t.cang_stride = stride;
    t.cang_size = types * types * stride;
    t.cang_staged = t.cang_size * sizeof(Real) <= kAngularStageBytes;
}

// The tables of the local descriptor, whose readout is local (geometric), and
// of the fitting net of a model; not those of mirap_angular nor the reference
// energies.
template <class Real>
void describe(const MirapModel& m, const MirapProgram& local, Tables<Real>& t,
              Packed<Real>& packed) {
    describe(local, t.p, packed);
    t.types = m.types;
    t.basis = m.basis;
    t.net_inputs = m.net_inputs;
    t.layers = m.layers;
    for (int n = 0; n < kMirapMaxLayers; ++n) {
        t.neurons[n] = n < m.layers ? m.neurons[n] : 0;
        packed.add(&t.weights[n], m.weights[n]);
        packed.add(&t.weights_t[n], transposed(m.weights[n], n < m.layers ? m.neurons[n] : 0));
        packed.add(&t.biases[n], m.biases[n]);
    }
    packed.add(&t.rc_radial, m.rc_radial_pair);
    packed.add(&t.rc_angular, m.rc_angular_pair);
    const auto inverses = [](std::vector<double> v) {
        for (double& c : v) c = 1.0 / c;
        return v;
    };
    packed.add(&t.irc_radial, inverses(m.rc_radial_pair));
    packed.add(&t.irc_angular, inverses(m.rc_angular_pair));
    const auto same = [](const std::vector<double>& v) {
        return std::all_of(v.begin(), v.end(), [&](double c) { return c == v[0]; });
    };
    t.uniform = same(m.rc_radial_pair) && same(m.rc_angular_pair);
    t.cut[0] = static_cast<Real>(m.rc_radial_pair[0]);
    t.cut[1] = static_cast<Real>(1.0 / m.rc_radial_pair[0]);
    t.cut[2] = static_cast<Real>(m.rc_angular_pair[0]);
    t.cut[3] = static_cast<Real>(1.0 / m.rc_angular_pair[0]);
    packed.add(&t.coef_radial, m.coef_radial);
    angular_table(m, t, packed);
    packed.add(&t.q_mean, m.q_mean);
    packed.add(&t.q_inv_std, m.q_inv_std);
    packed.add(&t.w_out, m.w_out);
    packed.add(&t.linear, m.linear);
    packed.add(&t.zbl, m.zbl);
    packed.add(&t.takeover, m.takeover);
    // the radial functions of a pair serve both ends where its takeover
    // is that of the reverse
    t.mirror = true;
    if (!m.takeover.empty()) {
        for (int a = 0; a < m.types; ++a) {
            for (int b = 0; b < m.types; ++b) {
                const auto ab = static_cast<std::size_t>(2 * (a * m.types + b));
                const auto ba = static_cast<std::size_t>(2 * (b * m.types + a));
                t.mirror = t.mirror && m.takeover[ab] == m.takeover[ba] &&
                           m.takeover[ab + 1] == m.takeover[ba + 1];
            }
        }
    }
}

// The team readout of a program on the device (Team), when it fits: its
// shape (kTeamShapes) and the shared memory of a block of its kernels.
template <class Real>
struct TeamReadout {
    bool ok = false;
    int shape = 0, lanes = 0;  // the atoms of a team
    Team<Real> view{};
    std::size_t forward_bytes = 0, backward_bytes = 0;
    Buffer<int> ints;
    Buffer<int2> segs;
    Buffer<int4> entries;
    Buffer<Real> coefficients;
};

// Calls f(shape, lanes) with the shape and the atoms of a team as constants.
template <class Real, class F>
void with_team(const TeamReadout<Real>& t, F&& f) {
    each_team<Real>([&](auto lanes) {
        constexpr int Lanes = decltype(lanes)::value;
        if (t.lanes != Lanes) return false;
        with_team_shape<Lanes>(t.shape, [&](auto shape) { f(shape, lanes); });
        return true;
    });
}

// A product c a b d of three rows of a team's values.
struct TeamTerm {
    int a, b, d;
    double c;
};

// The entry of a product c a b d of three rows: their places in bytes (the
// coefficient in float; in double it is apart).
template <class Real, int Lanes>
int4 team_entry(int a, int b, int d, double c) {
    constexpr int row = Lanes * static_cast<int>(sizeof(Real));
    int4 e;
    e.x = a * row;
    e.y = b * row;
    e.z = d * row;
    const float f = static_cast<float>(c);
    std::memcpy(&e.w, &f, sizeof(f));
    return e;
}

// The lists of the team readout of program p into out, when it fits:
// degrees of at most the widest shape's channels whose mixed moments lie
// where their angular ones do, rows of Z and coupled components the slots of
// the warps hold, features that are products (of the local descriptor, the
// scalars and the norms are written apart) and the values with a stage of
// the features in the shared memory of a block: shared bytes where two
// blocks may share an SM (as the shape lets them), at most most. The
// derivatives of a product by each row are merged over the terms of the same
// rows.
template <class Real, int Lanes = kLanes>
void team_readout(const MirapProgram& p, bool local, std::size_t shared, std::size_t most,
                  TeamReadout<Real>& out) {
    constexpr int W = team_warps<Lanes>();
    out.ok = false;
    int wide = 0;
    for (int l = 1; l <= p.l_max; ++l) {
        if (p.mixed_offset[l] != p.angular_offset[l]) return;
        wide = std::max(wide, p.widths[l]);
    }
    const int z = p.z_size, one = z + p.inter_size, rows = one + 1;
    int shape = 0;
    while (shape < kTeamShapes &&
           (!team_has_shape<Lanes>(shape) || W * kTeamShapeSlots[shape] < one ||
            kTeamShapeWidth[shape] < wide)) {
        ++shape;
    }
    if (shape == kTeamShapes) return;
    const int S = kTeamShapeSlots[shape];
    const auto owned = [&](int f) {
        return f >= p.scalars && f < p.dim && !(local && (f == p.f_s0 || f == p.f_sa));
    };
    std::vector<std::vector<TeamTerm>> coupled(p.inter_size), features(p.dim);
    for (std::size_t t = 0; t < p.inter_k.size(); ++t) {
        coupled[p.inter_k[t]].push_back({p.inter_u[t], p.inter_v[t], one, p.inter_c[t]});
    }
    bool products = true;
    const auto add = [&](int f, TeamTerm term) {
        if (owned(f)) {
            features[f].push_back(term);
        } else {
            products = false;
        }
    };
    for (std::size_t t = 0; t < p.quad_f.size(); ++t) {
        add(p.quad_f[t], {p.quad_u[t], p.quad_v[t], one, p.quad_c[t]});
    }
    for (std::size_t t = 0; t < p.cub_f.size(); ++t) {
        add(p.cub_f[t], {p.cub_u[t], p.cub_v[t], p.cub_w[t], p.cub_c[t]});
    }
    for (std::size_t t = 0; t < p.sq_f.size(); ++t) {
        add(p.sq_f[t], {z + p.sq_k[t], z + p.sq_k[t], one, 1.0});
    }
    if (!products) return;
    // the stage of the features, after the values, in phases
    std::vector<int> used;
    for (int f = 0; f < p.dim; ++f) {
        if (!features[f].empty()) used.push_back(f);
    }
    const int nu = static_cast<int>(used.size());
    const std::size_t row_bytes = Lanes * sizeof(Real), stream = team_stream_bytes<Real, Lanes>();
    const int need = W + (local ? p.widths[0] : 0);
    const int pick = std::max(kTeamShapeSlots[shape], kTeamShapeWidth[shape]);
    const std::size_t budget = team_blocks<Real>(pick) == 2 ? std::min(shared, most) : most;
    const auto room_in = [&](std::size_t bytes) {
        return bytes < stream ? std::int64_t{-1}
                              : static_cast<std::int64_t>((bytes - stream) / row_bytes) - rows;
    };
    auto room = room_in(budget);
    if (room < need) room = room_in(most);
    if (room < need) return;
    const int phases = nu == 0 ? 0 : static_cast<int>((nu + room - 1) / room);
    const int per = phases == 0 ? 0 : (nu + phases - 1) / phases;
    const int stage = std::max(per, need);

    // forwards: the targets of each warp, by the products they sum, a segment
    // each
    std::vector<int> fwd_at(2 * (W + 1));
    std::vector<int2> segs;
    std::vector<int4> fwd;
    std::vector<Real> fwd_c;
    const auto deal = [&](const std::vector<std::vector<TeamTerm>>& of, int part) {
        std::vector<int> targets;
        for (int k = 0; k < static_cast<int>(of.size()); ++k) {
            if (part == 0 || owned(k)) targets.push_back(k);
        }
        std::stable_sort(targets.begin(), targets.end(),
                         [&](int a, int b) { return of[a].size() > of[b].size(); });
        std::vector<std::vector<int>> mine(W);
        std::vector<std::size_t> load(W, 0);
        for (int k : targets) {
            const auto w =
                static_cast<int>(std::min_element(load.begin(), load.end()) - load.begin());
            mine[w].push_back(k);
            load[w] += of[k].size() + 1;
        }
        for (int w = 0; w < W; ++w) {
            fwd_at[part * (W + 1) + w] = static_cast<int>(segs.size());
            std::sort(mine[w].begin(), mine[w].end());
            for (int k : mine[w]) {
                for (const TeamTerm& t : of[k]) {
                    fwd.push_back(team_entry<Real, Lanes>(t.a, t.b, t.d, t.c));
                    fwd_c.push_back(static_cast<Real>(t.c));
                }
                segs.push_back({k, static_cast<int>(fwd.size())});
            }
        }
        fwd_at[part * (W + 1) + W] = static_cast<int>(segs.size());
    };
    deal(coupled, 0);
    deal(features, 1);

    // backwards: dE / d (row) of each product by each of its rows, the
    // multipliers the features (by their place in used), then the coupled
    // components (nu + k)
    std::map<std::tuple<int, int, int, int>, double> terms;
    const auto derive = [&](const TeamTerm& t, int multiplier) {
        const int r[3] = {t.a, t.b, t.d};
        for (int j = 0; j < 3; ++j) {
            if (r[j] == one) continue;
            int o1 = r[(j + 1) % 3], o2 = r[(j + 2) % 3];
            if (o1 > o2) std::swap(o1, o2);
            terms[{r[j], multiplier, o1, o2}] += t.c;
        }
    };
    for (int u = 0; u < nu; ++u) {
        for (const TeamTerm& t : features[used[u]]) derive(t, u);
    }
    for (int k = 0; k < p.inter_size; ++k) {
        for (const TeamTerm& t : coupled[k]) derive(t, nu + k);
    }
    // the rows of each warp, by the terms they sum, S slots each
    std::vector<int> weight(one, 0);
    for (const auto& [key, c] : terms) ++weight[std::get<0>(key)];
    std::vector<int> order(one);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return weight[a] > weight[b]; });
    std::vector<int> slot_row(static_cast<std::size_t>(W) * S, -1), slot_of(one), count(W, 0);
    std::vector<std::int64_t> load(W, 0);
    for (int row : order) {
        int w = -1;
        for (int c = 0; c < W; ++c) {
            if (count[c] < S && (w < 0 || load[c] < load[w])) w = c;
        }
        slot_of[row] = w * S + count[w];
        slot_row[w * S + count[w]] = row;
        ++count[w];
        load[w] += weight[row];
    }
    struct Placed {
        int phase, slot;
        int4 e;
        double c;
    };
    std::vector<Placed> placed;
    placed.reserve(terms.size());
    for (const auto& [key, c] : terms) {
        const auto [target, multiplier, o1, o2] = key;
        int phase = phases, row = z + multiplier - nu;
        if (multiplier < nu) {
            phase = multiplier / per;
            row = rows + multiplier - phase * per;
        } else if (target >= z) {
            return;  // a coupled component of another
        }
        placed.push_back({phase, slot_of[target], team_entry<Real, Lanes>(row, o1, o2, c), c});
    }
    // sorted through indices: a stable sort of the 16-byte aligned entries
    // themselves does not compile with MSVC
    std::vector<std::size_t> by(placed.size());
    std::iota(by.begin(), by.end(), std::size_t{0});
    std::stable_sort(by.begin(), by.end(), [&](std::size_t a, std::size_t b) {
        const Placed &x = placed[a], &y = placed[b];
        return x.phase != y.phase ? x.phase < y.phase : x.slot < y.slot;
    });
    {
        std::vector<Placed> sorted;
        sorted.reserve(placed.size());
        for (const std::size_t i : by) sorted.push_back(placed[i]);
        placed.swap(sorted);
    }
    // a run for each slot with entries in a phase
    std::vector<int> bwd_at(static_cast<std::size_t>(phases + 1) * W + 1);
    std::vector<int2> runs;
    std::vector<int4> bwd;
    std::vector<Real> bwd_c;
    bwd.reserve(placed.size());
    std::size_t q = 0;
    for (int phase = 0; phase <= phases; ++phase) {
        for (int w = 0; w < W; ++w) {
            bwd_at[static_cast<std::size_t>(phase) * W + w] = static_cast<int>(runs.size());
            for (int s = 0; s < S; ++s) {
                const std::size_t q0 = q;
                for (; q < placed.size() && placed[q].phase == phase && placed[q].slot == w * S + s;
                     ++q) {
                    bwd.push_back(placed[q].e);
                    bwd_c.push_back(static_cast<Real>(placed[q].c));
                }
                if (q > q0) runs.push_back({s, static_cast<int>(bwd.size())});
            }
        }
    }
    bwd_at.back() = static_cast<int>(runs.size());
    if (q != placed.size()) {
        throw std::logic_error(
            "MIRAP on the device: the terms of the team readout were not placed");
    }
    std::vector<int> stage_at(phases + 1);
    for (int phase = 0; phase <= phases; ++phase) stage_at[phase] = std::min(phase * per, nu);

    // one buffer of the indices, one of the segments, one of the entries
    std::vector<int> ints;
    std::vector<std::size_t> starts;
    for (const std::vector<int>* part : {&fwd_at, &stage_at, &used, &bwd_at, &slot_row}) {
        starts.push_back(ints.size());
        ints.insert(ints.end(), part->begin(), part->end());
    }
    std::vector<int4> entries(fwd);
    entries.insert(entries.end(), bwd.begin(), bwd.end());
    out.ints.upload(ints.data(), ints.size());
    const std::size_t fwd_runs = segs.size();
    segs.insert(segs.end(), runs.begin(), runs.end());
    out.segs.upload(segs.data(), segs.size());
    out.entries.upload(entries.data(), entries.size());
    Team<Real>& t = out.view;
    t = Team<Real>{};
    t.rows = rows;
    t.one = one;
    t.phases = phases;
    t.fwd_at = out.ints.data() + starts[0];
    t.stage_at = out.ints.data() + starts[1];
    t.stage_f = out.ints.data() + starts[2];
    t.bwd_at = out.ints.data() + starts[3];
    t.slot_row = out.ints.data() + starts[4];
    t.segs = out.segs.data();
    t.runs = out.segs.data() + fwd_runs;
    t.fwd = out.entries.data();
    t.bwd = out.entries.data() + fwd.size();
    if constexpr (!std::is_same_v<Real, float>) {
        std::vector<Real> coefficients(fwd_c);
        coefficients.insert(coefficients.end(), bwd_c.begin(), bwd_c.end());
        out.coefficients.upload(coefficients.data(), coefficients.size());
        t.fwd_c = out.coefficients.data();
        t.bwd_c = out.coefficients.data() + fwd_c.size();
    }
    out.shape = shape;
    out.lanes = Lanes;
    out.forward_bytes = stream + rows * row_bytes;
    out.backward_bytes = stream + (rows + stage) * row_bytes;
    out.ok = true;
}

// The shared memory a block may take on the current device, and that of a block
// where two share a multiprocessor.
struct SharedRoom {
    std::size_t most, half;
};

inline SharedRoom shared_room() {
    int device = 0, most = 0;
    MDAPY_CUDA(cudaGetDevice(&device));
#if defined(MDAPY_GPU_HIP)
    MDAPY_CUDA(hipDeviceGetAttribute(&most, hipDeviceAttributeMaxSharedMemoryPerBlock, device));
    return {static_cast<std::size_t>(most), static_cast<std::size_t>(most / 2)};
#else
    int sm = 0, reserved = 0;
    MDAPY_CUDA(cudaDeviceGetAttribute(&most, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    MDAPY_CUDA(cudaDeviceGetAttribute(&sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, device));
    MDAPY_CUDA(cudaDeviceGetAttribute(&reserved, cudaDevAttrReservedSharedMemoryPerBlock, device));
    return {static_cast<std::size_t>(most), static_cast<std::size_t>(std::max(sm / 2 - reserved, 0))};
#endif
}

// Lets a kernel have bytes of dynamic shared memory, or the most asked for
// it on this device before: the models of a process share their kernels. AMD
// GPUs ask for no such leave.
template <class Kernel>
void allow_shared([[maybe_unused]] Kernel* kernel, [[maybe_unused]] std::size_t bytes) {
#if !defined(MDAPY_GPU_HIP)
    static std::mutex mutex;
    static std::map<std::pair<int, const void*>, std::size_t> allowed;
    int device = 0;
    MDAPY_CUDA(cudaGetDevice(&device));
    const std::lock_guard<std::mutex> lock(mutex);
    std::size_t& most = allowed[{device, reinterpret_cast<const void*>(kernel)}];
    if (bytes <= most) return;
    MDAPY_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(bytes)));
    most = bytes;
#endif
}

// Calls f(K) with the bound of the radial functions of the local descriptor
// as a constant.
template <class F>
void with_basis(int basis, F&& f) {
    if (basis <= 9) {
        f(std::integral_constant<int, 9>{});
    } else {
        f(std::integral_constant<int, kMaxBasis>{});
    }
}

// Calls f(L, K) with the bounds of the degree and of the radial functions of
// the local descriptor as constants.
template <class F>
void with_bounds(int l_max, int basis, F&& f) {
    const auto by_basis = [&](auto degree) { with_basis(basis, [&](auto k) { f(degree, k); }); };
    if (l_max <= 3) {
        by_basis(std::integral_constant<int, 3>{});
    } else if (l_max == 4) {
        by_basis(std::integral_constant<int, 4>{});
    } else {
        by_basis(std::integral_constant<int, kMirapMaxL>{});
    }
}

// Calls f(L, K, PL) for the kernels of the loops over pairs: a plain model
// (see radial_cutoff) with its bounds, the others, rare, with the widest
// (K = pair_basis).
template <class F>
void with_pair_bounds(bool plain, int l_max, int basis, F&& f) {
    if (plain) {
        with_bounds(l_max, basis, [&](auto degree, auto k) { f(degree, k, std::true_type{}); });
    } else {
        f(std::integral_constant<int, kMirapMaxL>{}, std::integral_constant<int, kMaxBasis>{},
          std::false_type{});
    }
}

}  // namespace

}  // namespace mdapy::cuda
