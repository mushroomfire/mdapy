// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// MIRAP on the device: the passes of calculators/mirap.cpp, in the precision
// Real, the energies, forces and virials summed in double. The buffers of the
// atoms are mostly laid out with the atoms fastest, entry k of atom i at
// k * n + i, so that the threads of neighboring atoms read and write
// neighboring places. The vector of a pair is the difference of the
// positions in double, with the step of the cells, rounded to Real, formed
// again by each pass over the neighbor list:
//   descriptor: each atom the sums of its local descriptor from its pairs of
//     the list, held in registers (unrolled to bounds of the degree and of
//     the radial functions), and its angular pairs packed;
//   readout: each atom its features, the input of the fitting net, and back
//     from dE / d input the derivatives of the energy by its sums;
//   fitting net: a product over all atoms for each layer
//     (cuda/products.cuh);
//   angular: a group of lanes for each atom, the derivatives of its energy by
//     the vectors of its angular pairs;
//   forces: each atom over its pairs of the list, the radial and ZBL terms of
//     each pair from both ends and the angular derivatives of the pair and
//     of its reverse, its force and its virial, no atomics.
// The message layers: the pairs within their cutoff packed by the
// descriptor; the feature nets as products; the moments of each atom from
// its pairs and the features of the neighbors, a warp per atom; backwards,
// the derivatives by the vectors of the pairs (into tm, which the forces
// gather from both ends), and dE / dh of each atom gathered from the atoms
// whose moments it enters, no atomics.

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "calculators/mirap.h"
#include "cuda/atoms.cuh"
#include "cuda/neighbors.cuh"
#include "cuda/products.cuh"

namespace mdapy::cuda {

namespace {

using calculators::kMirapMaxL;
using calculators::kMirapMaxLayers;
using calculators::MirapMessage;
using calculators::MirapModel;
using calculators::MirapProgram;

constexpr double kPi = 3.14159265358979323846;
// The radial functions of the local descriptor and of the message layers on
// the device, at most; the channels of a message layer.
constexpr int kMaxBasis = 16;
constexpr int kMaxChannels = 4 * kLanes;
// The species of neighbors whose radial sums a pass of the descriptor holds.
constexpr int kTypeBlock = 4;
// The lanes of an atom in the angular derivatives.
constexpr int kGroup = 16;
static_assert(kLanes % kGroup == 0 && kBlock % kLanes == 0, "groups within warps");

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

// (2m - 1)!!
__host__ __device__ constexpr int double_factorial(int m) {
    int f = 1;
    for (int k = 1; k < 2 * m; k += 2) f *= k;
    return f;
}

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

// A message layer on the device, as MirapMessage.
template <class Real>
struct Message {
    Program<Real> p;
    Real cutoff;
    int basis, channels, raw, hidden, features, inputs, offset;
    const Real *coef, *w1, *b1, *w2, *mean, *inv_std;
    const Real *w1_t, *w2_t;  // w1 and w2 transposed
};

// The local descriptor and the fitting net on the device; null pointers for
// the parts a model has not.
template <class Real>
struct Tables {
    Program<Real> p;
    int types, basis, net_inputs, layers;
    int neurons[kMirapMaxLayers];
    const Real *rc_radial, *rc_angular, *coef_radial, *coef_angular, *q_mean, *q_inv_std;
    const Real* weights[kMirapMaxLayers];    // (inputs, width) of each layer
    const Real* weights_t[kMirapMaxLayers];  // (width, inputs)
    const Real* biases[kMirapMaxLayers];
    const Real *w_out, *e_ref, *linear, *zbl, *takeover;
};

// The places of the work rows of an atom.
struct Layout {
    int a0, a0b, x, xb, z, zb, inter, ib, out;
    int stride;
};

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

// The atoms, their pairs and the buffers of a computation.
template <class Real>
struct Run {
    std::int64_t n;
    const std::int32_t* species;  // of the atoms
    int cap;                // the angular pairs of an atom held at most
    Real4<Real>* angular;   // (cap, n): the vector of each angular pair; w: the neighbor's species
    std::int32_t* na;       // the angular pairs of each atom, more than cap when they did not fit
    std::int16_t* where;    // (most, n): the place of each pair of the list among the angular, or -1
    Real* ta;               // (n, cap, 3): dE / d (vector of each angular pair)
    Real* raw;              // (local_raw, n): the sums of the local descriptor
    Real* abar;             // (angular_size + 1, n): dE / d (angular sums, sum chi^2 of the angular pairs)
    Real* radj;             // (n, types, basis + 1): for the neighbors of each species,
                            // dE / d (sum chi^2 of the radial pairs, their radial sums)
    Real* input;            // (net_inputs, n): the input of the fitting net
    Real* input_bar;        // (net_inputs, n): dE / d input
    Real* work;             // (layout.stride, n)
    Layout layout;
    // the message layers': their pairs, those within the largest of their
    // cutoffs, mcut, packed as the angular ones (none without, mwhere null)
    Real mcut;
    int capm;
    Real4<Real>* mpairs;    // (capm, n): the vector of each pair; w: the neighbor's species
    std::int32_t* mjs;      // (capm, n): the neighbor
    std::int32_t* nm;       // the pairs of each atom
    std::int16_t* mwhere;   // (most, n): the place of each pair of the list among them, or -1
    Real* tm;               // (n, capm, 3): dE / d (vector of each pair) through the moments
};

// The neighbor list.
struct Lists {
    const double4a* x;      // the local positions in double; w: the species
    Images<double> images;  // the steps of the cells
    const std::int32_t* indices;
    const std::int32_t* counts;
    const std::int32_t* reverse;  // (most, n): the place of the reverse of each pair
};

// The vector x_j - x_i of a pair of the list in double, with the step of the
// cells, rounded to Real (w: the species of j), and j. A vector of float
// positions and steps carries their rounding, about 1e-6 A at cells of 7 A,
// ten times that of the vector itself. The vector of the reverse is this one
// negated, to the last bit.
template <class Real>
__device__ inline Real4<Real> list_pair(const Lists& list, const double* steps, const double4a& xi,
                                        std::int32_t entry, std::int32_t& j) {
    const auto bits = static_cast<std::uint32_t>(entry);
    j = static_cast<std::int32_t>(bits & kIndexMask);
    const double4a xj = list.x[j];
    double v[3] = {xj.x - xi.x, xj.y - xi.y, xj.z - xi.z};
    add_step(steps, bits >> kIndexBits, v[0], v[1], v[2]);
    Real4<Real> e;
    e.x = static_cast<Real>(v[0]);
    e.y = static_cast<Real>(v[1]);
    e.z = static_cast<Real>(v[2]);
    e.w = static_cast<Real>(xj.w);
    return e;
}

// The buffers of a message layer: z of the hidden layer of its feature net
// (n1, n), the raw moments with sum chi^2 (raw + 1, n), dE / dh (features,
// n) and dE / dz of the hidden layer (hidden, n), the atoms fastest; the
// features h and dE / d (raw moments, sum chi^2) by atom, (n, features) and
// (n, raw + 1), which the neighbors read.
template <class Real>
struct Layer {
    Real *z1, *h, *raw, *bar, *hbar, *zb;
};

__device__ inline std::int64_t atom_index() {
    return static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

template <class Real>
__device__ inline Real silu(Real z) {
    return z / (Real(1) + exp(-z));
}

template <class Real>
__device__ inline Real silu_slope(Real z) {
    const Real s = Real(1) / (Real(1) + exp(-z));
    return s * (Real(1) + z * (Real(1) - s));
}

template <class Real>
__device__ inline void envelope(Real r, Real rc, Real& chi, Real& slope) {
    if (r >= rc) {
        chi = slope = 0;
        return;
    }
    const Real a = Real(kPi) * r / rc;
    chi = Real(0.5) * cos(a) + Real(0.5);
    slope = -Real(0.5 * kPi) * sin(a) / rc;
}

// The radial functions (T_k(2 (r / rc - 1)^2 - 1) + 1) / 2 of
// calculators/mirap.cpp, unrolled to K functions, those past the model's
// unused; the slopes with D.
template <int K, bool D, class Real>
__device__ __forceinline__ void chebyshev_t(Real r, Real rc, Real* f, Real* df) {
    static_assert(K >= 2, "two functions at least");
    const Real t = r / rc - Real(1);
    const Real y = Real(2) * t * t - Real(1);
    const Real dy = Real(4) * t / rc;
    Real previous = 1, current = y, d_previous = 0, d_current = 1;
    f[0] = 1;
    f[1] = Real(0.5) * (y + Real(1));
    if constexpr (D) {
        df[0] = 0;
        df[1] = Real(0.5) * dy;
    }
#pragma unroll
    for (int k = 2; k < K; ++k) {
        const Real next = Real(2) * y * current - previous;
        f[k] = Real(0.5) * (next + Real(1));
        if constexpr (D) {
            const Real d_next = Real(2) * current + Real(2) * y * d_current - d_previous;
            df[k] = Real(0.5) * d_next * dy;
            d_previous = d_current;
            d_current = d_next;
        }
        previous = current;
        current = next;
    }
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
#pragma unroll
    for (int m = 0; m <= L; ++m) {
        Real q1 = static_cast<Real>(double_factorial(m)), q2 = 0;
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
                q = (Real(2 * l - 1) * uz * q1 - Real(l + m - 1) * q2) / Real(l - m);
                if constexpr (D) {
                    dq = (Real(2 * l - 1) * (q1 + uz * dq1) - Real(l + m - 1) * dq2) / Real(l - m);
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

template <class Real, class V>
__device__ inline void features_backward(const Program<Real>& p, V z, V inter, V ob, V zb, V ib,
                                         V xb) {
    for (int k = 0; k < p.z_size; ++k) zb[k] = 0;
    for (int k = 0; k < p.inter_size; ++k) ib[k] = 0;
    for (int t = 0; t < p.quads; ++t) {
        const Real w = p.quad_c[t] * ob[p.quad_f[t]];
        const int u = p.quad_u[t], v = p.quad_v[t];
        const Real zu = z[u], zv = z[v];
        zb[u] += w * zv;
        zb[v] += w * zu;
    }
    for (int t = 0; t < p.cubics; ++t) {
        const Real w = p.cub_c[t] * ob[p.cub_f[t]];
        const int u = p.cub_u[t], v = p.cub_v[t], s = p.cub_w[t];
        const Real zu = z[u], zv = z[v], zs = z[s];
        zb[u] += w * zv * zs;
        zb[v] += w * zu * zs;
        zb[s] += w * zu * zv;
    }
    for (int t = 0; t < p.squares; ++t) {
        const int k = p.sq_k[t];
        ib[k] += Real(2) * ob[p.sq_f[t]] * inter[k];
    }
    for (int t = 0; t < p.inter_terms; ++t) {
        const Real w = p.inter_c[t] * ib[p.inter_k[t]];
        const int u = p.inter_u[t], v = p.inter_v[t];
        const Real zu = z[u], zv = z[v];
        zb[u] += w * zv;
        zb[v] += w * zu;
    }
    for (int l = 1; l <= p.l_max; ++l) {
        const int w = p.widths[l], xo = p.angular_offset[l], zo = p.mixed_offset[l];
        const Real* mix = p.mix + p.mix_start[l];
        if (!p.probe_identity[l]) {
            const int k_count = p.ranks[l], po = p.probe_offset[l];
            const Real* probe = p.probe + p.probe_start[l];
            for (int m = 0; m < 2 * l + 1; ++m) {
                for (int c = 0; c < w; ++c) {
                    Real s = 0;
                    for (int k = 0; k < k_count; ++k) {
                        s += zb[po + m * k_count + k] * probe[c * k_count + k];
                    }
                    zb[zo + m * w + c] += s;
                }
            }
        }
        for (int m = 0; m < 2 * l + 1; ++m) {
            const V zm = zb + (zo + m * w);
            for (int c = 0; c < w; ++c) {
                Real s = zm[c];
                for (int c2 = 0; c2 < w; ++c2) s += mix[c * w + c2] * zm[c2];
                xb[xo + m * w + c] = s;
            }
        }
    }
}

// The channels of the angular sums a pass of the descriptor holds.
template <class Real, int L>
constexpr int channel_block() {
    return (L <= 4 ? 4 : 2) / (sizeof(Real) == 8 ? 2 : 1);
}

// The sums of the local descriptor of each atom, its column of raw: the
// angular moments, sum chi^2 of the radial and of the angular pairs, the
// radial sums of each species; the radial ones over the pairs of the list,
// whose first pass packs the angular pairs, up to cap, and the pairs of the
// message layers, up to capm, and places them in where and mwhere. An atom
// of more pairs than places records its count in over[0] or over[1] (none
// can before the list is built again, see Mirap::size). Unrolled to degree L
// and K radial functions.
template <class Real, int L, int K>
__global__ void __launch_bounds__(kBlock) mirap_descriptor(Run<Real> r, Tables<Real> m,
                                                           Lists list, int* over) {
    constexpr int kY = (L + 1) * (L + 1), kC = channel_block<Real, L>();
    __shared__ double steps[81];
    fill_steps(list.images, steps);
    const std::int64_t i = atom_index();
    if (i >= r.n) return;
    const std::int64_t n = r.n;
    const Program<Real>& p = m.p;
    const int types = m.types, kr = m.basis, size = p.angular_size;
    const double4a xi = list.x[i];
    const int ti = static_cast<int>(xi.w), count = list.counts[i];
    const Column<Real> raw = column(r.raw, n, i);
    Real d0 = 0;
    int na = 0, nm = 0;
    for (int b0 = 0; b0 < types; b0 += kTypeBlock) {
        Real g[kTypeBlock][K];
#pragma unroll
        for (int b = 0; b < kTypeBlock; ++b) {
#pragma unroll
            for (int k = 0; k < K; ++k) g[b][k] = 0;
        }
        for (int q = 0; q < count; ++q) {
            const std::int64_t slot = static_cast<std::int64_t>(q) * n + i;
            std::int32_t j;
            const Real4<Real> e = list_pair<Real>(list, steps, xi, list.indices[slot], j);
            const int tj = static_cast<int>(e.w), tb = tj - b0;
            const int pair = ti * types + tj;
            const Real length = sqrt(e.x * e.x + e.y * e.y + e.z * e.z);
            if (b0 == 0) {
                std::int16_t place = -1;
                if (length < m.rc_angular[pair]) {
                    if (na < r.cap) {
                        r.angular[static_cast<std::int64_t>(na) * n + i] = e;
                        place = static_cast<std::int16_t>(na);
                    }
                    ++na;
                }
                r.where[slot] = place;
                if (r.mwhere != nullptr) {
                    place = -1;
                    if (length < r.mcut) {
                        if (nm < r.capm) {
                            const std::int64_t at = static_cast<std::int64_t>(nm) * n + i;
                            r.mpairs[at] = e;
                            r.mjs[at] = j;
                            place = static_cast<std::int16_t>(nm);
                        }
                        ++nm;
                    }
                    r.mwhere[slot] = place;
                }
            }
            if (tb < 0 || tb >= kTypeBlock) continue;
            const Real rc = m.rc_radial[pair];
            if (!(length < rc)) continue;
            Real dq, chi, slope, f[K];
            const Real re = effective(m.takeover, pair, length, dq);
            envelope(re, rc, chi, slope);
            chebyshev_t<K, false>(re, rc, f, f);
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
                if (b0 + b < types && k < kr) raw[size + 2 + (b0 + b) * kr + k] = g[b][k];
            }
        }
    }
    raw[size] = d0;
    r.na[i] = na;
    if (na > r.cap) atomicMax(over, na);
    if (r.mwhere != nullptr) {
        r.nm[i] = nm;
        if (nm > r.capm) atomicMax(over + 1, nm);
    }
    const int nq = na < r.cap ? na : r.cap;
    const int wa = p.widths[1], l_max = p.l_max;
    Real da = 0;
    if (wa == 0) {
        for (int q = 0; q < nq; ++q) {
            const Real4<Real> e = r.angular[q * n + i];
            const int pair = ti * types + static_cast<int>(e.w);
            const Real length = sqrt(e.x * e.x + e.y * e.y + e.z * e.z);
            Real dq, chi, slope;
            envelope(effective(m.takeover, pair, length, dq), m.rc_angular[pair], chi, slope);
            da += chi * chi;
        }
    }
    for (int cb = 0; cb < wa; cb += kC) {
        Real acc[kC][kY];
#pragma unroll
        for (int c = 0; c < kC; ++c) {
#pragma unroll
            for (int y = 0; y < kY; ++y) acc[c][y] = 0;
        }
        for (int q = 0; q < nq; ++q) {
            const Real4<Real> e = r.angular[q * n + i];
            const int pair = ti * types + static_cast<int>(e.w);
            const Real length = sqrt(e.x * e.x + e.y * e.y + e.z * e.z), rc = m.rc_angular[pair];
            Real dq, chi, slope, f[K];
            const Real re = effective(m.takeover, pair, length, dq);
            envelope(re, rc, chi, slope);
            chebyshev_t<K, false>(re, rc, f, f);
            const Real* coef = m.coef_angular + static_cast<std::int64_t>(pair) * kr * wa + cb;
            Real amp[kC];
#pragma unroll
            for (int c = 0; c < kC; ++c) {
                Real s = 0;
                if (cb + c < wa) {
#pragma unroll
                    for (int k = 0; k < K; ++k) {
                        if (k < kr) s += f[k] * coef[k * wa + c];
                    }
                }
                amp[c] = chi * s;
            }
            harmonics_t<L, false>(e.x / length, e.y / length, e.z / length,
                                  [&](int y, Real value, Real, Real, Real) {
                                      if (y == 0) return;
#pragma unroll
                                      for (int c = 0; c < kC; ++c) acc[c][y] += value * amp[c];
                                  });
            if (cb == 0) da += chi * chi;
        }
#pragma unroll
        for (int l = 1; l <= L; ++l) {
            if (l > l_max) continue;
            const int wl = p.widths[l], xo = p.angular_offset[l];
#pragma unroll
            for (int mm = 0; mm < 2 * l + 1; ++mm) {
#pragma unroll
                for (int c = 0; c < kC; ++c) {
                    if (cb + c < wl) raw[xo + mm * wl + cb + c] = acc[c][l * l + mm];
                }
            }
        }
    }
    raw[size + 1] = da;
}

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
    if (i >= r.n) return;
    const Program<Real>& p = m.p;
    const Layout& L = r.layout;
    const Column<Real> w = column(r.work, r.n, i), input = column(r.input, r.n, i);
    Real s0, sa;
    local_state(m, r.species[i], column(r.raw, r.n, i), w, L, s0, sa);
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
    if (i >= r.n) return;
    const std::int64_t n = r.n;
    const Program<Real>& p = m.p;
    const Layout& L = r.layout;
    const int ti = r.species[i], types = m.types, kr = m.basis, w0 = p.widths[0];
    const int size = p.angular_size;
    const Column<Real> w = column(r.work, n, i), abar = column(r.abar, n, i);
    const Column<Real> bar = column(bar_of, n, i);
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
    Real* radj = r.radj + i * types * (kr + 1);
    for (int b = 0; b < types; ++b) {
        const Real* coef = m.coef_radial + static_cast<std::int64_t>(ti * types + b) * kr * w0;
        Real* row = radj + b * (kr + 1);
        row[0] = d0b;
        for (int k = 0; k < kr; ++k) {
            Real s = 0;
            for (int c = 0; c < w0; ++c) s += a0b[c] * coef[k * w0 + c];
            row[1 + k] = s;
        }
    }
}

// From abar the derivatives of each atom's local descriptor by the vectors
// of its angular pairs into ta: kGroup lanes for each atom over its pairs,
// dE / d (angular sums, sum chi^2 of the angular pairs) of the atom in the
// shared memory, pitch apart. Unrolled to degree L and K radial functions.
template <class Real, int L, int K>
__global__ void __launch_bounds__(kBlock) mirap_angular(Run<Real> r, Tables<Real> m, int pitch) {
    constexpr int kY = (L + 1) * (L + 1);
    extern __shared__ __align__(16) unsigned char shared[];
    const int group = static_cast<int>(threadIdx.x) / kGroup;
    const int lane = static_cast<int>(threadIdx.x) % kGroup;
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * (kBlock / kGroup) + group;
    const std::int64_t n = r.n;
    const Program<Real>& p = m.p;
    const int size = p.angular_size;
    Real* xb = reinterpret_cast<Real*>(shared) + group * pitch;
    if (i < n) {
        for (int k = lane; k <= size; k += kGroup) xb[k] = r.abar[k * n + i];
    }
    MDAPY_SYNC_BLOCK();
    if (i >= n) return;
    const int ti = r.species[i], types = m.types, kr = m.basis;
    const int wa = p.widths[1], l_max = p.l_max;
    const int na = r.na[i], nq = na < r.cap ? na : r.cap;
    const Real dab = xb[size];
    for (int q = lane; q < nq; q += kGroup) {
        const Real4<Real> e = r.angular[q * n + i];
        const int pair = ti * types + static_cast<int>(e.w);
        const Real length = sqrt(e.x * e.x + e.y * e.y + e.z * e.z), rca = m.rc_angular[pair];
        const Real u[3] = {e.x / length, e.y / length, e.z / length};
        Real dq, chi, slope, f[K], df[K];
        const Real re = effective(m.takeover, pair, length, dq);
        envelope(re, rca, chi, slope);
        chebyshev_t<K, true>(re, rca, f, df);
        // b = sum_c xb amp, sd = sum_c xb damp of each harmonic
        Real b[kY], sd[kY];
#pragma unroll
        for (int y = 0; y < kY; ++y) b[y] = sd[y] = 0;
        const Real* coef = m.coef_angular + static_cast<std::int64_t>(pair) * kr * wa;
        for (int c = 0; c < wa; ++c) {
            Real s = 0, ds = 0;
#pragma unroll
            for (int k = 0; k < K; ++k) {
                if (k < kr) {
                    s += f[k] * coef[k * wa + c];
                    ds += df[k] * coef[k * wa + c];
                }
            }
            const Real amp = chi * s, damp = slope * s + chi * ds;
#pragma unroll
            for (int l = 1; l <= L; ++l) {
                if (l > l_max || c >= p.widths[l]) continue;
                const int wl = p.widths[l], xo = p.angular_offset[l];
#pragma unroll
                for (int mm = 0; mm < 2 * l + 1; ++mm) {
                    const Real xbar = xb[xo + mm * wl + c];
                    b[l * l + mm] += xbar * amp;
                    sd[l * l + mm] += xbar * damp;
                }
            }
        }
        Real gu[3] = {0, 0, 0}, along = 0;
        harmonics_t<L, true>(u[0], u[1], u[2], [&](int y, Real value, Real dx, Real dy, Real dz) {
            gu[0] += b[y] * dx;
            gu[1] += b[y] * dy;
            gu[2] += b[y] * dz;
            along += sd[y] * value;
        });
        const Real ud = gu[0] * u[0] + gu[1] * u[1] + gu[2] * u[2];
        along = (along + dab * Real(2) * chi * slope) * dq;
        Real* out = r.ta + (i * r.cap + q) * 3;
        for (int a = 0; a < 3; ++a) out[a] = (gu[a] - ud * u[a]) / length + along * u[a];
    }
}

// The radial functions of a pair at length r under the cutoff rc and the
// takeover of the pair: the envelope chi, its slope, f and df; dq of the
// takeover.
template <class Real, int K>
__device__ __forceinline__ void radial_functions(const Tables<Real>& m, int pair, Real r, Real rc,
                                                 Real& dq, Real& chi, Real& slope, Real* f,
                                                 Real* df) {
    const Real re = effective(m.takeover, pair, r, dq);
    envelope(re, rc, chi, slope);
    chebyshev_t<K, true>(re, rc, f, df);
}

// dE / dr of the radial terms of an atom from a pair: adjoint = dE / d (sum
// chi^2), dE / d (radial sums of the species of the neighbor).
template <class Real, int K>
__device__ __forceinline__ Real radial_slope(const Real* adjoint, int kr, Real dq, Real chi,
                                             Real slope, const Real* f, const Real* df) {
    Real de = Real(2) * adjoint[0] * chi * slope;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        if (k < kr) de += adjoint[1 + k] * (slope * f[k] + chi * df[k]);
    }
    return de * dq;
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
    const Real fc = Real(0.5) * cos(Real(kPi) * u) + Real(0.5);
    const Real dfc = -Real(0.5 * kPi) * sin(Real(kPi) * u) * width;
    if (energy != nullptr) *energy += static_cast<double>(Real(0.5) * zz * phi * fc / r);
    return Real(0.5) * zz * (dphi * fc + phi * dfc - phi * fc / r) / r;
}

// The force of each atom over its pairs of the list, with tij = dE_i / d r_ij
// and tji = dE_j / d r_ji of each, F_i = sum_j tij - tji: their radial and ZBL
// terms from both ends, their angular ones from ta and those of the message
// layers from tm; its virial sum_j r_ij (x) tji. Without row (-1), the forces and the virials (with
// virials), and the ZBL energies added to energies; with row, a centroid
// pass: the force taken from that row of the virials, without ZBL.
// Unrolled to K radial functions; M with message layers.
template <class Real, int K, bool M>
__global__ void __launch_bounds__(kBlock) mirap_forces(Run<Real> r, Tables<Real> m, Lists list,
                                                       double* forces, double* virials,
                                                       double* energies, int row) {
    __shared__ double steps[81];
    fill_steps(list.images, steps);
    const std::int64_t i = atom_index();
    if (i >= r.n) return;
    const std::int64_t n = r.n;
    const double4a xi = list.x[i];
    const int ti = static_cast<int>(xi.w), types = m.types, kr = m.basis;
    const int count = list.counts[i], rb = kr + 1;
    const Real* own = r.radj + i * types * rb;
    const bool zbl = m.zbl != nullptr && row < 0;
    const bool messages = M && row < 0;
    double force[3] = {0.0, 0.0, 0.0};
    double w[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double repulsion = 0.0;
    for (int k = 0; k < count; ++k) {
        const std::int64_t slot = static_cast<std::int64_t>(k) * n + i;
        std::int32_t j;
        const Real4<Real> e = list_pair<Real>(list, steps, xi, list.indices[slot], j);
        const int tj = static_cast<int>(e.w), pair = ti * types + tj, back = tj * types + ti;
        const Real length = sqrt(e.x * e.x + e.y * e.y + e.z * e.z);
        const Real rri = m.rc_radial[pair], rrj = m.rc_radial[back];
        const Real rai = m.rc_angular[pair], raj = m.rc_angular[back];
        const bool radial_i = length < rri, radial_j = length < rrj;
        const bool angular_i = length < rai, angular_j = length < raj;
        const bool message = messages && length < r.mcut;
        if (!(radial_i || radial_j || angular_i || angular_j || message)) continue;
        Real along_i = 0, along_j = 0;  // dE_i / d|r_ij|, dE_j / d|r_ji|
        if (radial_i || radial_j) {
            Real dq, chi, slope, f[K], df[K];
            radial_functions<Real, K>(m, pair, length, rri, dq, chi, slope, f, df);
            if (radial_i) along_i = radial_slope<Real, K>(own + tj * rb, kr, dq, chi, slope, f, df);
            if (radial_j) {
                // the functions of the reverse are these unless its cutoff
                // or takeover differ
                const Real* tk = m.takeover;
                if (rrj != rri || (tk != nullptr && (tk[2 * back] != tk[2 * pair] ||
                                                     tk[2 * back + 1] != tk[2 * pair + 1]))) {
                    radial_functions<Real, K>(m, back, length, rrj, dq, chi, slope, f, df);
                }
                const Real* theirs = r.radj + static_cast<std::int64_t>(j) * types * rb + ti * rb;
                along_j = radial_slope<Real, K>(theirs, kr, dq, chi, slope, f, df);
            }
        }
        if (zbl) {
            if (angular_i) along_i += zbl_half(m, pair, length, rai, &repulsion);
            if (angular_j) along_j += zbl_half(m, back, length, raj, static_cast<double*>(nullptr));
        }
        const Real v[3] = {e.x, e.y, e.z};
        Real tij[3], tji[3];
        for (int a = 0; a < 3; ++a) {
            tij[a] = along_i * v[a] / length;
            tji[a] = -along_j * v[a] / length;
        }
        if (angular_i) {
            const int mine = r.where[slot];
            if (mine >= 0) {
                const Real* d = r.ta + (i * r.cap + mine) * 3;
                for (int a = 0; a < 3; ++a) tij[a] += d[a];
            }
        }
        if (message) {
            const int mine = r.mwhere[slot];
            if (mine >= 0) {
                const Real* d = r.tm + (i * r.capm + mine) * 3;
                for (int a = 0; a < 3; ++a) tij[a] += d[a];
            }
        }
        if (angular_j || message) {
            // the place of the reverse in the list of j
            const std::int64_t there = static_cast<std::int64_t>(list.reverse[slot]) * n + j;
            if (angular_j) {
                const int theirs = r.where[there];
                if (theirs >= 0) {
                    const Real* d = r.ta + (static_cast<std::int64_t>(j) * r.cap + theirs) * 3;
                    for (int a = 0; a < 3; ++a) tji[a] += d[a];
                }
            }
            if (message) {
                const int theirs = r.mwhere[there];
                if (theirs >= 0) {
                    const Real* d = r.tm + (static_cast<std::int64_t>(j) * r.capm + theirs) * 3;
                    for (int a = 0; a < 3; ++a) tji[a] += d[a];
                }
            }
        }
        for (int a = 0; a < 3; ++a) {
            force[a] += static_cast<double>(tij[a]) - static_cast<double>(tji[a]);
        }
        if (virials != nullptr && row < 0) {
            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) {
                    w[3 * a + b] += static_cast<double>(v[a]) * static_cast<double>(tji[b]);
                }
            }
        }
    }
    if (row >= 0) {
        for (int b = 0; b < 3; ++b) virials[(3 * row + b) * n + i] -= force[b];
        return;
    }
    for (int a = 0; a < 3; ++a) forces[3 * i + a] = force[a];
    if (virials != nullptr) {
        for (int k = 0; k < 9; ++k) virials[k * n + i] = w[k];
    }
    if (zbl) energies[i] += repulsion;
}

// The layers of the fitting net after the first read the activations of the
// layer before.
struct Activated {
    template <class Real>
    __device__ Real operator()(Real v) const {
        return silu(v);
    }
};

// z of a layer, (width, n): the sum and the bias, that of the first layer by
// the species of the atom.
template <class Real>
struct AddBias {
    Real* z;
    const Real* bias;
    const std::int32_t* species;
    std::int64_t n;
    int width;
    bool typed;
    __device__ void operator()(Real s, std::int64_t i, int c) const {
        const int row = typed ? species[i] * width : 0;
        z[c * n + i] = s + bias[row + c];
    }
};

// dE / dz of the layer below, in place of its z.
template <class Real>
struct BySlope {
    Real* z;
    std::int64_t n;
    __device__ void operator()(Real s, std::int64_t i, int c) const {
        Real& v = z[c * n + i];
        v = s * silu_slope(v);
    }
};

// dE / d input, with the linear term of the species of the atom.
template <class Real>
struct ToInputs {
    Real* xbar;
    const Real* linear;
    const std::int32_t* species;
    std::int64_t n;
    int inputs;
    __device__ void operator()(Real s, std::int64_t i, int c) const {
        xbar[c * n + i] = linear != nullptr ? s + linear[species[i] * inputs + c] : s;
    }
};

// The output layer: the energy of each atom with the reference energy and
// the linear term, and dE / dz of the last layer in place of its z.
template <class Real>
__global__ void mirap_fit_top(Run<Real> r, Tables<Real> m, Real* z, double* energies) {
    const std::int64_t i = atom_index();
    if (i >= r.n) return;
    const std::int64_t n = r.n;
    const int ti = r.species[i], last = m.neurons[m.layers - 1];
    const Real* wo = m.w_out + ti * last;
    const Column<Real> row = column(z, n, i);
    Real e = 0;
    for (int o = 0; o < last; ++o) {
        const Real v = row[o];
        e += silu(v) * wo[o];
        row[o] = wo[o] * silu_slope(v);
    }
    if (m.linear != nullptr) {
        const int inputs = m.net_inputs;
        const Real* v = m.linear + ti * inputs;
        const Column<Real> x = column(r.input, n, i);
        for (int q = 0; q < inputs; ++q) e += v[q] * x[q];
    }
    energies[i] = static_cast<double>(m.e_ref[ti] + e);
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
    __device__ void operator()(Real s, std::int64_t i, int c) const {
        out[i * width + c] = bias != nullptr ? s + bias[species[i] * width + c] : s;
    }
};

// dE / dz of the hidden layer of a feature net, (width, n): the sum times the
// slope of the activation at z.
template <class Real>
struct SlopeInto {
    Real* out;
    const Real* z;
    std::int64_t n;
    __device__ void operator()(Real s, std::int64_t i, int c) const {
        out[c * n + i] = s * silu_slope(z[c * n + i]);
    }
};

// dE / d input of the feature net, its first columns of xbar: added, or in
// their place.
template <class Real>
struct IntoInputs {
    Real* xbar;
    std::int64_t n;
    bool add;
    __device__ void operator()(Real s, std::int64_t i, int c) const {
        Real& v = xbar[c * n + i];
        v = add ? v + s : s;
    }
};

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

// Message layer: the raw moments of each atom, sum over its pairs of
// chi sum_k C_kc f_k h_jc Y_lm, and sum chi^2, into raw: a warp per atom, its
// lanes over the channels, the radial functions and harmonics of chunk pairs
// at a time in shared memory. Unrolled to degree LM, KB radial functions and
// CU channels a lane.
template <class Real, int LM, int KB, int CU>
__global__ void __launch_bounds__(kBlock) mirap_message_moments(Run<Real> r, Tables<Real> m,
                                                                Message<Real> s, Layer<Real> layer,
                                                                int chunk) {
    constexpr int kY = (LM + 1) * (LM + 1), kStride = 1 + KB + kY;
    extern __shared__ __align__(16) unsigned char shared[];
    __shared__ int chunks_of[kBlock / kLanes];
    const int warp = static_cast<int>(threadIdx.x) / kLanes;
    const int lane = static_cast<int>(threadIdx.x) % kLanes;
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * (kBlock / kLanes) + warp;
    const std::int64_t n = r.n;
    const bool here = i < n;
    Real* stage = reinterpret_cast<Real*>(shared) + warp * chunk * kStride;
    int* who = reinterpret_cast<int*>(reinterpret_cast<Real*>(shared) +
                                      (kBlock / kLanes) * chunk * kStride) +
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
        if (lane < chunk && q < count) {
            const std::int64_t at = static_cast<std::int64_t>(q) * n + i;
            const Real4<Real> e = r.mpairs[at];
            const int tj = static_cast<int>(e.w);
            const Real length = sqrt(e.x * e.x + e.y * e.y + e.z * e.z);
            Real* st = stage + lane * kStride;
            Real chi = 0;
            if (length < s.cutoff) {
                Real dq, slope, f[KB];
                const Real re = effective(m.takeover, ti * types + tj, length, dq);
                envelope(re, s.cutoff, chi, slope);
                chebyshev_t<KB, false>(re, s.cutoff, f, f);
#pragma unroll
                for (int b = 0; b < KB; ++b) st[1 + b] = f[b];
                harmonics_t<LM, false>(e.x / length, e.y / length, e.z / length,
                                       [&](int y, Real value, Real, Real, Real) {
                                           st[1 + KB + y] = value;
                                       });
            }
            st[0] = chi;
            who[lane] = r.mjs[at];
            who[chunk + lane] = tj;
        }
        MDAPY_SYNC_LANES();
        const int last = count - q0 < chunk ? count - q0 : chunk;
        for (int t = 0; t < last; ++t) {
            const Real* st = stage + t * kStride;
            const Real chi = st[0];
            if (chi == Real(0)) continue;
            d2 += chi * chi;
            const std::int64_t pair = ti * types + who[chunk + t];
            const Real* coef = s.coef + pair * nb * C;
            const Real* h = layer.h + static_cast<std::int64_t>(who[t]) * s.features;
#pragma unroll
            for (int u = 0; u < CU; ++u) {
                const int c = lane + kLanes * u;
                if (c >= C) continue;
                Real v = 0;
#pragma unroll
                for (int b = 0; b < KB; ++b) {
                    if (b < nb) v += st[1 + b] * coef[b * C + c];
                }
                const Real amp = chi * v * h[c];
                acc[u][0] += amp;
#pragma unroll
                for (int y = 1; y < kY; ++y) acc[u][y] += st[1 + KB + y] * amp;
            }
        }
        MDAPY_SYNC_LANES();
    }
    if (!here) return;
    const Column<Real> raw = column(layer.raw, n, i);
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
    if (i >= r.n) return;
    const std::int64_t n = r.n;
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
    const Column<Real> input = column(r.input, n, i) + s.offset;
    for (int k = 0; k < p.dim; ++k) input[k] = (out[k] - s.mean[k]) * s.inv_std[k];
}

// Message layer backwards, each atom i: dE / d (raw moments, sum chi^2) from
// dE / dm in its input_bar into its row of bar.
template <class Real>
__global__ void mirap_message_readout_backward(Run<Real> r, Message<Real> s, Layer<Real> layer) {
    const std::int64_t i = atom_index();
    if (i >= r.n) return;
    const std::int64_t n = r.n;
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
    const Column<Real> qbar = column(r.input_bar, n, i) + s.offset;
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

// Message layer backwards: the derivatives of the moments of each atom i by
// the vectors of its pairs, the features of the neighbors held, into tm (in
// place, or added): kGroup lanes for each atom over its pairs, blockDim.x /
// kGroup atoms a block, its row of bar in shared memory, pitch apart.
// Unrolled to degree LM and KB radial functions.
template <class Real, int LM, int KB>
__global__ void __launch_bounds__(kBlock) mirap_message_pairs(Run<Real> r, Tables<Real> m,
                                                              Message<Real> s, Layer<Real> layer,
                                                              int pitch, bool add) {
    constexpr int kY = (LM + 1) * (LM + 1);
    extern __shared__ __align__(16) unsigned char shared[];
    const int group = static_cast<int>(threadIdx.x) / kGroup;
    const int lane = static_cast<int>(threadIdx.x) % kGroup;
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * (blockDim.x / kGroup) + group;
    const std::int64_t n = r.n;
    Real* bar = reinterpret_cast<Real*>(shared) + group * pitch;
    if (i < n) {
        const Real* row = layer.bar + i * (s.raw + 1);
        for (int k = lane; k <= s.raw; k += kGroup) bar[k] = row[k];
    }
    MDAPY_SYNC_BLOCK();
    if (i >= n) return;
    const Program<Real>& p = s.p;
    const int ti = r.species[i], types = m.types, C = s.channels, nb = s.basis;
    const int w0 = p.widths[0], l_max = p.l_max;
    const int count = r.nm[i] < r.capm ? r.nm[i] : r.capm;
    const Real b2 = bar[s.raw];
    for (int q = lane; q < count; q += kGroup) {
        const std::int64_t at = static_cast<std::int64_t>(q) * n + i;
        const Real4<Real> e = r.mpairs[at];
        const int tj = static_cast<int>(e.w), pair = ti * types + tj;
        const Real length = sqrt(e.x * e.x + e.y * e.y + e.z * e.z);
        Real g[3] = {0, 0, 0};
        if (length < s.cutoff) {
            const Real u[3] = {e.x / length, e.y / length, e.z / length};
            Real dq, chi, slope, f[KB], df[KB];
            const Real re = effective(m.takeover, pair, length, dq);
            envelope(re, s.cutoff, chi, slope);
            chebyshev_t<KB, true>(re, s.cutoff, f, df);
            Real y[kY], dy[kY][3];
            harmonics_t<LM, true>(u[0], u[1], u[2],
                                  [&](int k, Real value, Real dx, Real dyy, Real dz) {
                                      y[k] = value;
                                      dy[k][0] = dx;
                                      dy[k][1] = dyy;
                                      dy[k][2] = dz;
                                  });
            Real de = Real(2) * b2 * chi * slope, gu[3] = {0, 0, 0};
            const Real* coef = s.coef + static_cast<std::int64_t>(pair) * nb * C;
            const Real* h = layer.h + static_cast<std::int64_t>(r.mjs[at]) * s.features;
            for (int c = 0; c < C; ++c) {
                Real v = 0, dv = 0;
#pragma unroll
                for (int b = 0; b < KB; ++b) {
                    if (b < nb) {
                        v += f[b] * coef[b * C + c];
                        dv += df[b] * coef[b * C + c];
                    }
                }
                const Real amp = chi * v, damp = slope * v + chi * dv;
                Real eb = c < w0 ? bar[c] : Real(0), b3[3] = {0, 0, 0};
#pragma unroll
                for (int l = 1; l <= LM; ++l) {
                    if (l > l_max || c >= p.widths[l]) continue;
                    const int wl = p.widths[l], o = w0 + p.angular_offset[l];
#pragma unroll
                    for (int mm = 0; mm < 2 * l + 1; ++mm) {
                        const Real a = bar[o + mm * wl + c];
                        const int k = l * l + mm;
                        eb += a * y[k];
                        for (int d = 0; d < 3; ++d) b3[d] += a * dy[k][d];
                    }
                }
                const Real hc = h[c];
                de += eb * hc * damp;
                for (int d = 0; d < 3; ++d) gu[d] += amp * hc * b3[d];
            }
            const Real ud = gu[0] * u[0] + gu[1] * u[1] + gu[2] * u[2];
            for (int d = 0; d < 3; ++d) g[d] = (gu[d] - ud * u[d]) / length + de * dq * u[d];
        }
        Real* out = r.tm + (i * r.capm + q) * 3;
        for (int d = 0; d < 3; ++d) out[d] = add ? out[d] + g[d] : g[d];
    }
}

// Message layer: dE / dh of each atom j, the sum of dE_i / dh_j over the
// atoms i whose moments it enters, gathered by j from their rows of bar, into
// hbar (features, n); with directions (3 features, n), also g^a_j =
// sum_i (x_i - x_j)^a dE_i / dh_j. A warp per atom, its lanes over the
// channels, as mirap_message_moments.
template <class Real, int LM, int KB, int CU>
__global__ void __launch_bounds__(kBlock) mirap_message_hbar(Run<Real> r, Tables<Real> m,
                                                             Message<Real> s, Layer<Real> layer,
                                                             Real* directions, int chunk) {
    constexpr int kY = (LM + 1) * (LM + 1), kStride = 4 + KB + kY;
    extern __shared__ __align__(16) unsigned char shared[];
    __shared__ int chunks_of[kBlock / kLanes];
    const int warp = static_cast<int>(threadIdx.x) / kLanes;
    const int lane = static_cast<int>(threadIdx.x) % kLanes;
    const std::int64_t j = static_cast<std::int64_t>(blockIdx.x) * (kBlock / kLanes) + warp;
    const std::int64_t n = r.n;
    const bool here = j < n;
    Real* stage = reinterpret_cast<Real*>(shared) + warp * chunk * kStride;
    int* who = reinterpret_cast<int*>(reinterpret_cast<Real*>(shared) +
                                      (kBlock / kLanes) * chunk * kStride) +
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
        if (lane < chunk && q < count) {
            const std::int64_t at = static_cast<std::int64_t>(q) * n + j;
            const Real4<Real> e = r.mpairs[at];  // x_i - x_j
            const int ti = static_cast<int>(e.w);
            const Real length = sqrt(e.x * e.x + e.y * e.y + e.z * e.z);
            Real* st = stage + lane * kStride;
            Real chi = 0;
            if (length < s.cutoff) {
                Real dq, slope, f[KB];
                const Real re = effective(m.takeover, ti * types + tj, length, dq);
                envelope(re, s.cutoff, chi, slope);
                chebyshev_t<KB, false>(re, s.cutoff, f, f);
#pragma unroll
                for (int b = 0; b < KB; ++b) st[4 + b] = f[b];
                // the harmonics of r_ij = -r_ji
                harmonics_t<LM, false>(-e.x / length, -e.y / length, -e.z / length,
                                       [&](int y, Real value, Real, Real, Real) {
                                           st[4 + KB + y] = value;
                                       });
            }
            st[0] = chi;
            st[1] = e.x;
            st[2] = e.y;
            st[3] = e.z;
            who[lane] = r.mjs[at];
            who[chunk + lane] = ti;
        }
        MDAPY_SYNC_LANES();
        const int last = count - q0 < chunk ? count - q0 : chunk;
        for (int t = 0; t < last; ++t) {
            const Real* st = stage + t * kStride;
            const Real chi = st[0];
            if (chi == Real(0)) continue;
            const std::int64_t pair = who[chunk + t] * types + tj;
            const Real* coef = s.coef + pair * nb * C;
            const Real* bar = layer.bar + static_cast<std::int64_t>(who[t]) * stride;
#pragma unroll
            for (int u = 0; u < CU; ++u) {
                const int c = lane + kLanes * u;
                if (c >= C) continue;
                Real v = 0;
#pragma unroll
                for (int b = 0; b < KB; ++b) {
                    if (b < nb) v += st[4 + b] * coef[b * C + c];
                }
                Real eb = c < w0 ? bar[c] : Real(0);
#pragma unroll
                for (int l = 1; l <= LM; ++l) {
                    if (l > l_max || c >= p.widths[l]) continue;
                    const int wl = p.widths[l], o = w0 + p.angular_offset[l];
#pragma unroll
                    for (int mm = 0; mm < 2 * l + 1; ++mm) {
                        eb += bar[o + mm * wl + c] * st[4 + KB + l * l + mm];
                    }
                }
                const Real value = eb * chi * v;
                hb[u] += value;
                if (with_directions) {
                    for (int a = 0; a < 3; ++a) gd[u][a] += st[1 + a] * value;
                }
            }
        }
        MDAPY_SYNC_LANES();
    }
    if (!here) return;
#pragma unroll
    for (int u = 0; u < CU; ++u) {
        const int c = lane + kLanes * u;
        if (c >= s.features) continue;
        layer.hbar[c * n + j] = c < C ? hb[u] : Real(0);
        if (with_directions) {
            for (int a = 0; a < 3; ++a) {
                directions[(a * s.features + c) * n + j] = c < C ? gd[u][a] : Real(0);
            }
        }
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
        if (length < m.rc_angular[ti * m.types + static_cast<int>(e.w)] + margin) ++na;
        if (mcut > Real(0) && length < mcut + margin) ++nm;
    }
    if (na > *reinterpret_cast<volatile int*>(most)) atomicMax(most, na);
    if (nm > *reinterpret_cast<volatile int*>(most + 1)) atomicMax(most + 1, nm);
}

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

// Device copies of the model's tables, packed into one buffer of numbers and
// one of indices, and the pointers of the views into them.
template <class Real>
class Packed {
public:
    void add(const Real** target, const std::vector<double>& values) {
        if (values.empty()) {
            *target = nullptr;
            return;
        }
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
    } else {
        by_basis(std::integral_constant<int, kMirapMaxL>{});
    }
}

// The shared memory of a block of the message kernels with a warp per atom.
constexpr std::size_t kStageBytes = 32 * 1024;
// The shared memory of a block at most.
constexpr std::size_t kSharedBytes = 48 * 1024;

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

template <class Real>
class Mirap final : public Potential {
public:
    explicit Mirap(MirapModel model) : model_(std::move(model)) {
        const MirapModel& m = model_;
        if (m.basis > kMaxBasis) {
            throw std::invalid_argument("MIRAP on the device takes at most " +
                                        std::to_string(kMaxBasis) + " radial functions, not " +
                                        std::to_string(m.basis));
        }
        cutoff_ = m.cutoff();
        layout_ = layout_of(m);
        Tables<Real>& t = tables_;
        describe(m, t.p, packed_);
        t.types = m.types;
        t.basis = m.basis;
        t.net_inputs = m.net_inputs;
        t.layers = m.layers;
        for (int n = 0; n < kMirapMaxLayers; ++n) {
            t.neurons[n] = n < m.layers ? m.neurons[n] : 0;
            packed_.add(&t.weights[n], m.weights[n]);
            packed_.add(&t.weights_t[n], transposed(m.weights[n], n < m.layers ? m.neurons[n] : 0));
            packed_.add(&t.biases[n], m.biases[n]);
        }
        double message_cutoff = 0.0;
        for (const MirapMessage& message : m.messages) {
            message_cutoff = std::max(message_cutoff, message.cutoff);
        }
        message_cutoff_ = static_cast<Real>(message_cutoff);
        packed_.add(&t.rc_radial, m.rc_radial_pair);
        packed_.add(&t.rc_angular, m.rc_angular_pair);
        packed_.add(&t.coef_radial, m.coef_radial);
        packed_.add(&t.coef_angular, m.coef_angular);
        packed_.add(&t.q_mean, m.q_mean);
        packed_.add(&t.q_inv_std, m.q_inv_std);
        packed_.add(&t.w_out, m.w_out);
        packed_.add(&t.e_ref, m.e_ref);
        packed_.add(&t.linear, m.linear);
        packed_.add(&t.zbl, m.zbl);
        packed_.add(&t.takeover, m.takeover);
        messages_.resize(m.messages.size());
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
            s.basis = source.basis;
            s.channels = source.channels;
            s.raw = source.raw;
            s.hidden = source.hidden;
            s.features = source.features;
            s.inputs = source.inputs;
            s.offset = source.offset;
            const int n1 = source.hidden > 0 ? source.hidden : source.features;
            packed_.add(&s.coef, source.coef);
            packed_.add(&s.w1, source.w1);
            packed_.add(&s.b1, source.b1);
            packed_.add(&s.w2, source.w2);
            packed_.add(&s.w1_t, transposed(source.w1, n1));
            packed_.add(&s.w2_t, transposed(source.w2, source.features));
            packed_.add(&s.mean, source.mean);
            packed_.add(&s.inv_std, source.inv_std);
        }
        packed_.upload();
        layers_ = std::make_unique<LayerBuffers[]>(m.messages.size());
    }

    double cutoff() const override { return cutoff_; }
    int species() const override { return model_.types; }

    // An atom of more pairs than its places, recorded by mirap_descriptor,
    // which wrote the places it has and none past them.
    void check() override {
        if (sized_serial_ == 0) return;
        int over[2] = {0, 0};
        over_.download(over, 2);
        if (over[0] > 0 || over[1] > 0) {
            over_.zero();
            throw std::logic_error(
                "MIRAP on the device: an atom had more pairs within the cutoffs than the skin "
                "of the neighbor list allows, the list kept after the atoms moved past it; the "
                "forces since its last build are wrong");
        }
    }

    void compute(Atoms& atoms, Neighbors& neighbors, const Box& box, bool energy, bool virial,
                 bool atomic) override {
        (void)energy;  // the energies come with the forces
        (void)atomic;  // the virial of each atom is that of the processor
        Atoms::Impl& a = atoms.impl();
        Neighbors::Impl& l = neighbors.impl();
        if (l.n != a.n || l.builds == 0 || l.cutoff + 1e-12 < cutoff_) {
            throw std::logic_error("the neighbor list does not fit the atoms or the cutoff");
        }
        if (a.active() != a.n) {
            throw std::invalid_argument("MIRAP on the device takes no ghost atoms");
        }
        const MirapModel& m = model_;
        const std::int64_t n = a.n;
        if (virial) a.virials.resize(9 * static_cast<std::size_t>(n));
        if (n == 0) {
            a.has_energies = true;
            a.has_virials = virial;
            return;
        }
        const auto un = static_cast<std::size_t>(n);
        const auto planes = static_cast<std::size_t>(l.most) * un;
        const bool messages = !m.messages.empty();
        const Lists list{l.local<double>(a, box), l.steps<double>(box), l.indices.data(),
                         l.counts.data(), l.reversed()};
        size(l, list);
        angular_.resize(static_cast<std::size_t>(cap_) * un);
        where_.resize(planes);
        na_.resize(un);
        ta_.resize(3 * static_cast<std::size_t>(cap_) * un);
        work_.resize(un * layout_.stride);
        raw_.resize(un * (m.angular_size + 2 + m.types * m.basis));
        abar_.resize(un * (m.angular_size + 1));
        radj_.resize(un * m.types * (m.basis + 1));
        input_.resize(un * m.net_inputs);
        input_bar_.resize(un * m.net_inputs);
        Run<Real> r{};
        r.n = n;
        r.species = a.species.data();
        r.cap = cap_;
        r.angular = angular_.data();
        r.na = na_.data();
        r.where = where_.data();
        r.ta = ta_.data();
        r.raw = raw_.data();
        r.abar = abar_.data();
        r.radj = radj_.data();
        r.input = input_.data();
        r.input_bar = input_bar_.data();
        r.work = work_.data();
        r.layout = layout_;
        if (messages) {
            mpairs_.resize(static_cast<std::size_t>(capm_) * un);
            mjs_.resize(static_cast<std::size_t>(capm_) * un);
            nm_.resize(un);
            mwhere_.resize(planes);
            tm_.resize(3 * static_cast<std::size_t>(capm_) * un);
            r.mcut = message_cutoff_;
            r.capm = capm_;
            r.mpairs = mpairs_.data();
            r.mjs = mjs_.data();
            r.nm = nm_.data();
            r.mwhere = mwhere_.data();
            r.tm = tm_.data();
        }
        std::vector<Layer<Real>> views(m.messages.size());
        for (std::size_t k = 0; k < m.messages.size(); ++k) {
            const MirapMessage& s = m.messages[k];
            const auto n1 = static_cast<std::size_t>(s.hidden > 0 ? s.hidden : s.features);
            LayerBuffers& b = layers_[k];
            b.z1.resize(un * n1);
            b.h.resize(un * s.features);
            b.raw.resize(un * (s.raw + 1));
            b.bar.resize(un * (s.raw + 1));
            b.hbar.resize(un * s.features);
            b.zb.resize(un * static_cast<std::size_t>(s.hidden));
            views[k] = {b.z1.data(), b.h.data(), b.raw.data(), b.bar.data(), b.hbar.data(),
                        b.zb.data()};
        }
        const bool centroid = virial && m.messages.size() == 1;
        if (centroid) directions_.resize(un * 3 * m.messages[0].features);
        const unsigned g = blocks(n);
        const Tables<Real>& t = tables_;
        with_bounds(m.l_max, m.basis, [&](auto degree, auto basis) {
            mirap_descriptor<Real, decltype(degree)::value, decltype(basis)::value>
                <<<g, kBlock>>>(r, t, list, over_.data());
            MDAPY_LAUNCHED();
        });
        mirap_readout<Real><<<g, kBlock>>>(r, t);
        MDAPY_LAUNCHED();
        for (std::size_t k = 0; k < views.size(); ++k) message_forward(r, k, views[k]);
        fit(r, a.energies.data());
        for (std::size_t k = views.size(); k-- > 0;) {
            message_backward(r, k, views[k], k + 1 < views.size(),
                             centroid ? directions_.data() : nullptr);
        }
        double* virials = virial ? a.virials.data() : nullptr;
        local_backward(r, r.input_bar, list, a.forces.data(), virials, a.energies.data(), -1);
        if (centroid) {
            // E_i depends on h_j, h_j on the pairs (j, k): with g^a_j =
            // sum_i (x_i - x_j)^a dE_i / dh_j and Phi^a = sum_j g^a_j . h_j,
            // the virial of each atom k gains -F^a_k, F^a = -dPhi^a / dx, in
            // row a; input_bar, done with, holds dPhi^a / d input
            const Message<Real>& s = messages_[0];
            for (int row = 0; row < 3; ++row) {
                feature_backward(r, s, views[0], directions_.data() + row * s.features * n, false);
                if (m.net_inputs > s.inputs) {
                    MDAPY_CUDA(cudaMemset(input_bar_.data() + s.inputs * n, 0,
                                          (m.net_inputs - s.inputs) * un * sizeof(Real)));
                }
                local_backward(r, input_bar_.data(), list, nullptr, virials, nullptr, row);
            }
        }
        a.has_energies = true;
        a.has_virials = virial;
    }

private:
    struct LayerBuffers {
        Buffer<Real> z1, h, raw, bar, hbar, zb;
    };

    MirapModel model_;
    double cutoff_ = 0.0;
    Real message_cutoff_ = 0;
    int cap_ = 1, capm_ = 1;           // the places of the pairs of an atom
    std::uint64_t sized_serial_ = 0;   // the build of the list they are for
    Layout layout_{};
    Packed<Real> packed_;
    Tables<Real> tables_{};
    std::vector<Message<Real>> messages_;
    std::unique_ptr<LayerBuffers[]> layers_;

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
        mirap_count<Real><<<blocks(l.n), kBlock>>>(l.n, tables_, list,
                                                   static_cast<Real>(l.skin + 1e-4),
                                                   message_cutoff_, most_.data());
        MDAPY_LAUNCHED();
        int most[2] = {0, 0};
        most_.download(most, 2);
        over_.resize(2);
        over_.zero();
        cap_ = std::max(most[0], 1);
        capm_ = std::max(most[1], 1);
        if (std::max(cap_, capm_) > std::numeric_limits<std::int16_t>::max()) {
            throw std::invalid_argument("MIRAP on the device: an atom of too many pairs");
        }
        sized_serial_ = l.serial;
    }

    // Message layer k forwards: its feature net, h of each atom from its
    // input, then the moments and their readout into the input.
    void message_forward(const Run<Real>& r, std::size_t k, const Layer<Real>& v) {
        const Message<Real>& s = messages_[k];
        const std::int64_t n = r.n;
        if (s.hidden > 0) {
            product(n, s.hidden, s.inputs, r.input, s.w1, Unchanged{},
                    AddBias<Real>{v.z1, s.b1, r.species, n, s.hidden, true});
            product(n, s.features, s.hidden, v.z1, s.w2, Activated{},
                    ToRows<Real>{v.h, nullptr, r.species, s.features});
        } else {
            product(n, s.features, s.inputs, r.input, s.w1, Unchanged{},
                    ToRows<Real>{v.h, s.b1, r.species, s.features});
        }
        constexpr int kWarps = kBlock / kLanes;
        const auto warps = static_cast<unsigned>((n + kWarps - 1) / kWarps);
        with_message_bounds(model_.messages[k], [&](auto degree, auto basis, auto channels) {
            constexpr int LM = decltype(degree)::value, KB = decltype(basis)::value;
            constexpr int stride = 1 + KB + (LM + 1) * (LM + 1);
            const int chunk = chunk_of<Real>(stride);
            mirap_message_moments<Real, LM, KB, decltype(channels)::value>
                <<<warps, kBlock, stage_bytes<Real>(stride, chunk)>>>(r, tables_, s, v, chunk);
            MDAPY_LAUNCHED();
        });
        mirap_message_readout<Real><<<blocks(n), kBlock>>>(r, s, v);
        MDAPY_LAUNCHED();
    }

    // Message layer k backwards: dE / d (moments) of each atom, the
    // derivatives by the vectors of its pairs into tm (added to those of the
    // layers after with add), dE / dh gathered by each atom, and through the
    // feature net dE / d input added to input_bar; with directions, g^a.
    void message_backward(const Run<Real>& r, std::size_t k, const Layer<Real>& v, bool add,
                          Real* directions) {
        const Message<Real>& s = messages_[k];
        const std::int64_t n = r.n;
        mirap_message_readout_backward<Real><<<blocks(n), kBlock>>>(r, s, v);
        MDAPY_LAUNCHED();
        const int pitch = (s.raw + 1) | 1;  // the groups of a warp on other banks
        const auto row_bytes = static_cast<std::size_t>(pitch) * sizeof(Real);
        const std::size_t room = std::min<std::size_t>(kBlock / kGroup, kStageBytes / row_bytes);
        const int atoms = static_cast<int>(std::max<std::size_t>(1, room));
        const auto groups = static_cast<unsigned>((n + atoms - 1) / atoms);
        constexpr int kWarps = kBlock / kLanes;
        const auto warps = static_cast<unsigned>((n + kWarps - 1) / kWarps);
        with_message_bounds(model_.messages[k], [&](auto degree, auto basis, auto channels) {
            constexpr int LM = decltype(degree)::value, KB = decltype(basis)::value;
            mirap_message_pairs<Real, LM, KB>
                <<<groups, atoms * kGroup, atoms * row_bytes>>>(r, tables_, s, v, pitch, add);
            MDAPY_LAUNCHED();
            constexpr int stride = 4 + KB + (LM + 1) * (LM + 1);
            const int chunk = chunk_of<Real>(stride);
            mirap_message_hbar<Real, LM, KB, decltype(channels)::value>
                <<<warps, kBlock, stage_bytes<Real>(stride, chunk)>>>(r, tables_, s, v, directions,
                                                                      chunk);
            MDAPY_LAUNCHED();
        });
        feature_backward(r, s, v, v.hbar, true);
    }

    // The feature net of a message layer backwards: from dE / dh (features,
    // n), dE / d input into the first inputs columns of input_bar, added or in
    // their place.
    void feature_backward(const Run<Real>& r, const Message<Real>& s, const Layer<Real>& v,
                          const Real* hbar, bool add) {
        const std::int64_t n = r.n;
        if (s.hidden > 0) {
            product(n, s.hidden, s.features, hbar, s.w2_t, Unchanged{},
                    SlopeInto<Real>{v.zb, v.z1, n});
            product(n, s.inputs, s.hidden, v.zb, s.w1_t, Unchanged{},
                    IntoInputs<Real>{r.input_bar, n, add});
        } else {
            product(n, s.inputs, s.features, hbar, s.w1_t, Unchanged{},
                    IntoInputs<Real>{r.input_bar, n, add});
        }
    }

    // From bar, dE / d input (net_inputs, n), the derivatives of the local
    // descriptors by the vectors of the angular pairs into ta, then the
    // forces, virials and ZBL energies of mirap_forces (row as there).
    void local_backward(const Run<Real>& r, Real* bar, const Lists& list, double* forces,
                        double* virials, double* energies, int row) {
        const unsigned g = blocks(r.n);
        mirap_readout_backward<Real><<<g, kBlock>>>(r, tables_, bar);
        MDAPY_LAUNCHED();
        constexpr int kAtoms = kBlock / kGroup;
        const int pitch = (model_.angular_size + 1) | 1;  // the groups of a warp on other banks
        const auto groups = static_cast<unsigned>((r.n + kAtoms - 1) / kAtoms);
        const std::size_t shared = static_cast<std::size_t>(kAtoms) * pitch * sizeof(Real);
        with_bounds(model_.l_max, model_.basis, [&](auto degree, auto basis) {
            mirap_angular<Real, decltype(degree)::value, decltype(basis)::value>
                <<<groups, kBlock, shared>>>(r, tables_, pitch);
            MDAPY_LAUNCHED();
        });
        with_basis(model_.basis, [&](auto basis) {
            if (r.tm != nullptr) {
                mirap_forces<Real, decltype(basis)::value, true>
                    <<<g, kBlock>>>(r, tables_, list, forces, virials, energies, row);
            } else {
                mirap_forces<Real, decltype(basis)::value, false>
                    <<<g, kBlock>>>(r, tables_, list, forces, virials, energies, row);
            }
            MDAPY_LAUNCHED();
        });
    }

    // The fitting net: z of each layer, (width, n), then dE / dz in its place;
    // the energies of the atoms and dE / d input into input_bar.
    void fit(const Run<Real>& r, double* energies) {
        const MirapModel& m = model_;
        const Tables<Real>& t = tables_;
        const std::int64_t n = r.n;
        std::size_t size = 0;
        for (int k = 0; k < m.layers; ++k) size += static_cast<std::size_t>(m.neurons[k]);
        fit_.resize(static_cast<std::size_t>(n) * size);
        Real* z[kMirapMaxLayers];
        z[0] = fit_.data();
        for (int k = 1; k < m.layers; ++k) z[k] = z[k - 1] + n * m.neurons[k - 1];
        product(n, m.neurons[0], m.net_inputs, r.input, t.weights[0], Unchanged{},
                AddBias<Real>{z[0], t.biases[0], r.species, n, m.neurons[0], true});
        for (int k = 1; k < m.layers; ++k) {
            product(n, m.neurons[k], m.neurons[k - 1], z[k - 1], t.weights[k], Activated{},
                    AddBias<Real>{z[k], t.biases[k], r.species, n, m.neurons[k], false});
        }
        mirap_fit_top<Real><<<blocks(n), kBlock>>>(r, t, z[m.layers - 1], energies);
        MDAPY_LAUNCHED();
        for (int k = m.layers - 1; k > 0; --k) {
            product(n, m.neurons[k - 1], m.neurons[k], z[k], t.weights_t[k], Unchanged{},
                    BySlope<Real>{z[k - 1], n});
        }
        product(n, m.net_inputs, m.neurons[0], z[0], t.weights_t[0], Unchanged{},
                ToInputs<Real>{r.input_bar, t.linear, r.species, n, m.net_inputs});
    }

    // the local descriptor's
    Buffer<Real4<Real>> angular_;
    Buffer<std::int16_t> where_;
    Buffer<std::int32_t> na_;
    Buffer<int> most_, over_;
    Buffer<Real> work_, raw_, abar_, radj_, ta_, input_, input_bar_, directions_, fit_;
    // the message layers'
    Buffer<Real4<Real>> mpairs_;
    Buffer<std::int32_t> mjs_, nm_;
    Buffer<std::int16_t> mwhere_;
    Buffer<Real> tm_;
};

}  // namespace

std::unique_ptr<Potential> make_mirap(const calculators::MirapModel& model, Precision precision) {
    if (precision == Precision::Mixed) {
        return std::make_unique<Mirap<float>>(model);
    }
    return std::make_unique<Mirap<double>>(model);
}

}  // namespace mdapy::cuda
