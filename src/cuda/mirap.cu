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
//     from dE / d input the derivatives of the energy by its sums, by teams
//     of atoms that share their moments in shared memory (a thread for each
//     atom where they do not fit);
//   fitting net: a product over all atoms for each layer
//     (cuda/products.cuh);
//   angular: a group of lanes for each atom, the derivatives of its energy by
//     the vectors of its angular pairs, their sum and each at the place of
//     the reverse pair among the angular pairs of the neighbor;
//   forces: each atom over its pairs of the list, the radial and ZBL terms
//     of both ends, then the angular ones of its own and of the reverse
//     pairs at their places: its force and its virial, no atomics.
// The message layers: the pairs within their cutoff packed by the
// descriptor; the feature nets as products; the moments of each atom from
// its pairs and the features of the neighbors, a warp per atom; backwards,
// the derivatives by the vectors of the pairs (into tm, which the forces
// gather), and dE / dh of each atom gathered from the atoms whose moments it
// enters, no atomics.
// The magnetic moments of the atoms: kernels of their own (Magnetic).

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "calculators/mirap.h"
#include "cuda/atoms.cuh"
#include "cuda/neighbors.cuh"
#include "cuda/products.cuh"
#if defined(MDAPY_MIRAP_READOUTS)
#include "cuda/mirap_readouts/readouts.h"
#endif

namespace mdapy::cuda {

namespace {

using calculators::kMirapMaxL;
using calculators::kMirapMaxLayers;
using calculators::MirapMessage;
using calculators::MirapModel;
using calculators::MirapProgram;
using calculators::MirapSpin;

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
    Real cutoff, inverse_cutoff;
    int basis, channels, raw, hidden, features, inputs, offset;
    const Real *coef, *w1, *b1, *w2, *mean, *inv_std;
    // coef with the channels padded with zeros to read in pieces of 16
    // bytes: (types^2, basis, coef_pitch)
    const Real* coef_q;
    int coef_pitch;
    const Real *w1_t, *w2_t;  // w1 and w2 transposed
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

// The numbers of a row of radj: basis + 1, rounded up to read in pieces of
// 16 bytes.
__host__ __device__ constexpr int radj_pitch(int basis) {
    return (basis + 4) / 4 * 4;
}

// The atoms, their pairs and the buffers of a computation.
template <class Real>
struct Run {
    std::int64_t n;
    std::int64_t pitch;     // of input, input_bar and the buffers of the fitting nets:
                            // n rounded up to four (product_pitch)
    const std::int32_t* species;  // of the atoms
    int cap;                // the angular pairs of an atom held at most
    Real4<Real>* angular;   // (cap, n): the vector of each angular pair; w: the neighbor's species
    std::int32_t* na;       // the angular pairs of each atom, more than cap when they did not fit
    std::int32_t* rj;       // (cap, n): the place in where of the reverse of each angular pair
                            // (i, j), reverse * n + j
    std::int16_t* where;    // (most, n): the place of each pair of the list among the angular
                            // ones, or -1
    Real4<Real>* tb;        // (cap, n): dE_j / d r_ji of each angular pair (i, j), from j
    double* fa;             // (3, n): sum_j dE_i / d r_ij over the angular pairs of each atom
    std::uint32_t* forced;  // ((most + 31) / 32, n): the pairs of the list within a cutoff, a bit
                            // each, 32 a word
    Real* raw;              // (local_raw, n): the sums of the local descriptor
    Real* abar;             // (angular_size + 1, n): dE / d (angular sums, sum chi^2 of the angular pairs)
    Real* radj;             // (n, types, radj_pitch(basis)): for the neighbors of each species,
                            // dE / d (sum chi^2 of the radial pairs, their radial sums)
    Real* input;            // (net_inputs, pitch): the input of the fitting net
    Real* input_bar;        // (net_inputs, pitch): dE / d input
    Real* work;             // (layout.stride, n)
    Layout layout;
    // the message layers': their pairs, those within the largest of their
    // cutoffs, mcut, packed as the angular ones (none without, mwhere null)
    Real mcut;
    int capm;
    Real4<Real>* mpairs;    // (capm, n): the vector of each pair; w: the neighbor's species
    std::int32_t* mrj;      // (capm, n): the place in mwhere of the reverse of each pair (i, j),
                            // reverse * n + j
    std::int32_t* nm;       // the pairs of each atom
    std::int16_t* mwhere;   // (most, n): the place of each pair of the list among them, or -1
    Real4<Real>* tmb;       // (capm, n): dE_j / d r_ji through the moments of each pair (i, j),
                            // from j
    double* fm;             // (3, n): sum_j dE_i / d r_ij through the moments
    bool shared;            // the pairs those of the angular ones: mpairs angular, mrj rj,
                            // mwhere where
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
__device__ inline Real4<Real> pair_vector(const double* steps, const double4a& xi,
                                          const double4a& xj, std::int32_t entry) {
    const auto bits = static_cast<std::uint32_t>(entry);
    double v[3] = {xj.x - xi.x, xj.y - xi.y, xj.z - xi.z};
    add_step(steps, bits >> kIndexBits, v[0], v[1], v[2]);
    Real4<Real> e;
    e.x = static_cast<Real>(v[0]);
    e.y = static_cast<Real>(v[1]);
    e.z = static_cast<Real>(v[2]);
    e.w = static_cast<Real>(xj.w);
    return e;
}

template <class Real>
__device__ inline Real4<Real> list_pair(const Lists& list, const double* steps, const double4a& xi,
                                        std::int32_t entry, std::int32_t& j) {
    j = static_cast<std::int32_t>(static_cast<std::uint32_t>(entry) & kIndexMask);
    return pair_vector<Real>(steps, xi, list.x[j], entry);
}

// The pairs of the list of an atom in their order, as list_pair, the entry
// of each read two pairs ahead and the position of the neighbor one, so
// that the latency of the loads passes behind the work of a pair; the places
// of the reverses only with backs (0 otherwise).
struct ListStream {
    const Lists& list;
    std::int64_t n, i;
    int count;
    bool backs;
    std::int32_t entry1 = 0, entry2 = 0;  // of the next pair and the one after
    std::int32_t back = 0, back1 = 0;      // the places of the reverses of this pair and the next
    std::int32_t entry = 0;                // of this pair
    double4a x1{};

    __device__ ListStream(const Lists& l, std::int64_t atoms, std::int64_t atom, int pairs,
                          bool with_backs = true)
        : list(l), n(atoms), i(atom), count(pairs), backs(with_backs) {
        if (count > 0) {
            entry1 = list.indices[i];
            if (backs) back1 = list.reverse[i];
            x1 = list.x[neighbor(entry1)];
        }
        if (count > 1) entry2 = list.indices[n + i];
    }
    __device__ static std::int32_t neighbor(std::int32_t entry) {
        return static_cast<std::int32_t>(static_cast<std::uint32_t>(entry) & kIndexMask);
    }
    // Pair k (k = 0, 1, ... in turn): its vector and neighbor j, the place of
    // its reverse in the list of j in back, its entry in entry.
    template <class Real>
    __device__ Real4<Real> pair(int k, const double* steps, const double4a& xi, std::int32_t& j) {
        entry = entry1;
        const double4a xj = x1;
        back = back1;
        if (k + 1 < count) {
            entry1 = entry2;
            if (backs) back1 = list.reverse[static_cast<std::int64_t>(k + 1) * n + i];
            x1 = list.x[neighbor(entry1)];
        }
        if (k + 2 < count) entry2 = list.indices[static_cast<std::int64_t>(k + 2) * n + i];
        j = neighbor(entry);
        return pair_vector<Real>(steps, xi, xj, entry);
    }
};

// The words of bits of an atom that MaskStream holds in shared memory.
constexpr int kMaskWords = 8;

// The pairs of the list of an atom whose bits are set in forced, in their
// order, as ListStream: the entry of each read two pairs ahead and the
// position of the neighbor one. Its first kMaskWords words of bits read at
// once into the thread's places in held (kMaskWords * kBlock words of the
// block's shared memory), so that the scan of the bits waits for no load;
// the words past them read as the scan reaches them.
struct MaskStream {
    const Lists& list;
    const std::uint32_t* forced;
    std::uint32_t* held;
    std::int64_t n, i;
    int words, word = 0;
    std::uint32_t bits = 0;
    int k1 = -1, k2 = -1;  // the places of the next pair and of the one after
    std::int32_t entry1 = 0, entry2 = 0;
    double4a x1{};

    __device__ MaskStream(const Lists& l, const std::uint32_t* f, std::uint32_t* block,
                          std::int64_t atoms, std::int64_t atom, int pairs)
        : list(l), forced(f), held(block + threadIdx.x), n(atoms), i(atom),
          words((pairs + 31) / 32) {
        std::uint32_t w[kMaskWords];
#pragma unroll
        for (int v = 0; v < kMaskWords; ++v) {
            w[v] = v < words ? forced[static_cast<std::int64_t>(v) * n + i] : 0u;
        }
#pragma unroll
        for (int v = 1; v < kMaskWords; ++v) held[v * kBlock] = w[v];
        bits = w[0];
        k1 = advance();
        if (k1 >= 0) {
            entry1 = list.indices[static_cast<std::int64_t>(k1) * n + i];
            x1 = list.x[ListStream::neighbor(entry1)];
        }
        k2 = advance();
        if (k2 >= 0) entry2 = list.indices[static_cast<std::int64_t>(k2) * n + i];
    }
    // The place of the next set bit, -1 past the last.
    __device__ int advance() {
        while (bits == 0) {
            if (++word >= words) return -1;
            bits = word < kMaskWords ? held[word * kBlock]
                                     : forced[static_cast<std::int64_t>(word) * n + i];
        }
        const int b = __ffs(static_cast<int>(bits)) - 1;
        bits &= bits - 1;
        return word * 32 + b;
    }
    // Whether a pair is left (its neighbor's position in x1).
    __device__ bool more() const { return k1 >= 0; }
    // The next pair (more): its place k, vector and neighbor j.
    template <class Real>
    __device__ void next(const double* steps, const double4a& xi, int& k, Real4<Real>& e,
                         std::int32_t& j) {
        k = k1;
        const std::int32_t entry = entry1;
        const double4a xj = x1;
        k1 = k2;
        entry1 = entry2;
        if (k1 >= 0) x1 = list.x[ListStream::neighbor(entry1)];
        k2 = advance();
        if (k2 >= 0) entry2 = list.indices[static_cast<std::int64_t>(k2) * n + i];
        j = ListStream::neighbor(entry);
        e = pair_vector<Real>(steps, xi, xj, entry);
    }
};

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

// The numbers of a piece of 16 bytes.
template <class Real>
constexpr int quad_of() {
    return 16 / static_cast<int>(sizeof(Real));
}

// The most shared memory a block takes to stage the angular coefficients.
constexpr std::size_t kAngularStageBytes = 16 * 1024;

// The bytes of the shared memory of a block before its stage of the angular
// coefficients, rounded up to pieces of 16 bytes.
__host__ __device__ constexpr std::size_t stage_offset(std::size_t bytes) {
    return (bytes + 15) / 16 * 16;
}

// The angular coefficients (Tables::cang) for the threads of a block: copied
// to stage when staged, ST (with Sync a barrier of the block; without, the
// caller's), else where they are. ST a constant, so that the loads from them
// are those of one memory (LDS from the stage).
template <bool ST, bool Sync = true, class Real>
__device__ inline const Real* angular_coefficients(const Tables<Real>& m, unsigned char* stage) {
    if constexpr (ST) {
        const int pieces = m.cang_size / quad_of<Real>();
        const int4* from = reinterpret_cast<const int4*>(m.cang);
        int4* to = reinterpret_cast<int4*>(stage);
        for (int k = static_cast<int>(threadIdx.x); k < pieces;
             k += static_cast<int>(blockDim.x)) {
            to[k] = __ldg(from + k);
        }
        if constexpr (Sync) MDAPY_SYNC_BLOCK();
        return reinterpret_cast<const Real*>(stage);
    } else {
        return m.cang;
    }
}

// C numbers from p, aligned to their size, in one piece where they make one
// of 8 or 16 bytes.
template <class Real, int C>
__device__ __forceinline__ void load_channels(const Real* p, Real (&c)[C]) {
    constexpr int bytes = C * static_cast<int>(sizeof(Real));
    if constexpr (std::is_same_v<Real, float> && bytes == 16) {
        const float4 q = *reinterpret_cast<const float4*>(p);
        c[0] = q.x;
        c[1] = q.y;
        c[2] = q.z;
        c[3] = q.w;
    } else if constexpr (std::is_same_v<Real, float> && bytes == 8) {
        const float2 q = *reinterpret_cast<const float2*>(p);
        c[0] = q.x;
        c[1] = q.y;
    } else if constexpr (std::is_same_v<Real, double> && bytes == 16) {
        const double2 q = *reinterpret_cast<const double2*>(p);
        c[0] = q.x;
        c[1] = q.y;
    } else {
#pragma unroll
        for (int u = 0; u < C; ++u) c[u] = p[u];
    }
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

// The angular sums of channels cb to cb + C of the degrees up to LP over the
// packed angular pairs of atom i into its column of raw; with cb 0 their sum
// chi^2 into da. The vector of each pair read one pair ahead (with cb 0 the
// neighbor's position, the entry two ahead); PL plain.
template <class Real, int LP, int K, int C, bool PL>
__device__ __forceinline__ void moments_pass(const Run<Real>& r, const Tables<Real>& m,
                                             const Lists& list, const double* steps,
                                             const double4a& xi, const Real* cang,
                                             std::int64_t i, int ti, int nq, int cb,
                                             Column<Real> raw, Real& da) {
    constexpr int kY = (LP + 1) * (LP + 1);
    const std::int64_t n = r.n;
    const Program<Real>& p = m.p;
    const int types = m.types;
    const bool uniform = uniform_of<PL>(m);
    const Real* takeover = takeover_of<PL>(m);
    Real acc[C][kY];
#pragma unroll
    for (int c = 0; c < C; ++c) {
#pragma unroll
        for (int y = 0; y < kY; ++y) acc[c][y] = 0;
    }
    constexpr int kQ = C < quad_of<Real>() ? C : quad_of<Real>();
    // the first block: the vectors from the entries of the pairs (packed in
    // tb), stored in angular, the lanes of a warp at the same place, for the
    // blocks after it and the kernels that follow
    const bool first = cb == 0;
    const std::int32_t* entries = reinterpret_cast<const std::int32_t*>(r.tb);
    std::int32_t entry1 = 0, entry2 = 0;
    double4a x1{};
    Real4<Real> ahead{};
    if (first) {
        if (nq > 0) {
            entry1 = entries[i];
            x1 = list.x[ListStream::neighbor(entry1)];
        }
        if (nq > 1) entry2 = entries[n + i];
    } else if (nq > 0) {
        ahead = r.angular[i];
    }
    for (int q = 0; q < nq; ++q) {
        Real4<Real> e;
        if (first) {
            const std::int32_t entry = entry1;
            const double4a xj = x1;
            if (q + 1 < nq) {
                entry1 = entry2;
                x1 = list.x[ListStream::neighbor(entry1)];
            }
            if (q + 2 < nq) entry2 = entries[(q + 2) * n + i];
            e = pair_vector<Real>(steps, xi, xj, entry);
            r.angular[q * n + i] = e;
        } else {
            e = ahead;
            if (q + 1 < nq) ahead = r.angular[(q + 1) * n + i];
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
        harmonics_t<LP, false>(e.x * inverse, e.y * inverse, e.z * inverse,
                               [&](int y, Real value, Real, Real, Real) {
                                   if (y == 0) return;
#pragma unroll
                                   for (int c = 0; c < C; ++c) acc[c][y] += value * amp[c];
                               });
        if (cb == 0) da += chi * chi;
    }
#pragma unroll
    for (int l = 1; l <= LP; ++l) {
        const int wl = p.widths[l], xo = p.angular_offset[l];
#pragma unroll
        for (int mm = 0; mm < 2 * l + 1; ++mm) {
#pragma unroll
            for (int c = 0; c < C; ++c) {
                if (cb + c < wl) raw[xo + mm * wl + cb + c] = acc[c][l * l + mm];
            }
        }
    }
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
// degree L and K radial functions; PL plain.
template <class Real, int L, int K, bool PL, bool ST>
__global__ void __launch_bounds__(kBlock) mirap_descriptor(Run<Real> r, Tables<Real> m,
                                                           Lists list, int* over) {
    constexpr int kC = channel_block<Real, L>();
    __shared__ double steps[81];
    extern __shared__ __align__(16) unsigned char shared[];
    fill_steps(list.images, steps);
    const Real* cang = angular_coefficients<ST>(m, shared);
    const std::int64_t i = atom_index();
    if (i >= r.n) return;
    const std::int64_t n = r.n;
    const Program<Real>& p = m.p;
    const int types = m.types, kr = m.basis, size = p.angular_size;
    const bool uniform = uniform_of<PL>(m);
    const Real* takeover = takeover_of<PL>(m);
    const double4a xi = list.x[i];
    const int ti = static_cast<int>(xi.w), count = list.counts[i];
    const Column<Real> raw = column(r.raw, n, i);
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
                r.where[slot] = at_angular;
                // the pairs of mirap_forces: the radial ones past the angular cutoff
                if (length < radial_cutoff(m, pair, uniform) &&
                    !(length < angular_cutoff(m, pair, uniform))) {
                    forced |= 1u << (q & 31);
                }
                if ((q & 31) == 31 || q + 1 == count) {
                    r.forced[static_cast<std::int64_t>(q >> 5) * n + i] = forced;
                    forced = 0;
                }
                if (r.mwhere != nullptr) {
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
                    if (!r.shared) r.mwhere[slot] = place;
                }
            }
            if (tb < 0 || tb >= kTypeBlock) continue;
            const Real rc = radial_cutoff(m, pair, uniform), irc = radial_inverse(m, pair, uniform);
            if (!(length < rc)) continue;
            Real dq, chi, slope, f[K];
            const Real re = effective(takeover, pair, length, dq);
            envelope(re, rc, irc, chi, slope);
            chebyshev_t<K, false>(re, rc, irc, f, f);
            // every species of the block, zero but for that of j (the lanes of
            // a warp on one path)
#pragma unroll
            for (int b = 0; b < kTypeBlock; ++b) {
                const Real weight = tb == b ? chi : Real(0);
#pragma unroll
                for (int k = 0; k < K; ++k) g[b][k] += weight * f[k];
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
        const std::int32_t* entries = reinterpret_cast<const std::int32_t*>(r.tb);
        for (int q = 0; q < nq; ++q) {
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
    for (int cb = 0; cb < wa;) {
        int lp = 1;
        for (int l = 2; l <= L && l <= l_max; ++l) {
            if (p.widths[l] > cb) lp = l;
        }
        int block = kC;
        with_degree<L>(lp, [&](auto degree) {
            constexpr int LP = decltype(degree)::value;
            constexpr int most = moment_channels<Real, LP>() > kC ? moment_channels<Real, LP>() : kC;
            block = with_channels<most, kC>(cb, m.cang_pitch, [&](auto channels) {
                moments_pass<Real, LP, K, decltype(channels)::value, PL>(
                    r, m, list, steps, xi, cang, i, ti, nq, cb, raw, da);
            });
        });
        cb += block;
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
    const Column<Real> w = column(r.work, r.n, i), input = column(r.input, r.pitch, i);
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

// The readout of a team of kLanes atoms, a lane for each, by kTeamWarps
// warps that share its values in shared memory, a row of kLanes numbers
// each, entry (row, lane) at row * kLanes + lane: Z (the mixed moments, then
// the probes), the coupled components and a row of ones. The coupled
// components and the features are lists of products of three rows (Team),
// each warp summing those of the targets it owns. Backwards each warp owns
// rows of Z and of the coupled components, whose derivatives it sums in
// registers over the terms of every product they enter: by the features,
// whose derivatives are staged in shared memory after the values a phase at
// a time, then by the coupled components, whose derivatives are summed
// first. No atomics. A readout that does not fit runs a thread per atom
// (mirap_readout).
constexpr int kTeamWarps = 16;
constexpr int kTeamThreads = kTeamWarps * kLanes;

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

// Calls f(shape) with shape k as a type.
template <class F>
void with_team_shape(int k, F&& f) {
    switch (k) {
        case 0: f(TeamShape<8, 16>{}); break;
        case 1: f(TeamShape<16, 16>{}); break;
        case 2: f(TeamShape<24, 16>{}); break;
        case 3: f(TeamShape<32, 16>{}); break;
        case 4: f(TeamShape<32, 32>{}); break;
        default: f(TeamShape<40, 32>{}); break;
    }
}

// A readout of a team on the device. An entry of its lists is four ints:
// the places in shared memory of the three rows whose product, times the
// coefficient, it adds, in bytes from the lane's first value (row * kLanes *
// sizeof(Real)), then the coefficient, a float; in double the coefficients
// are apart, at the places of the entries. Forwards the entries are in
// segments, one for each target.
template <class Real>
struct Team {
    int rows;             // the values: Z, the coupled components, the row of ones
    int one;              // the row of ones
    int phases;           // of the features, backwards
    const int* fwd_at;    // (2, kTeamWarps + 1): the segments of each warp, the coupled
                          // components', then the features'
    const int2* segs;     // the target of each and the end of its entries, which begin
                          // where those of the one before end
    const int4* fwd;
    const Real* fwd_c;
    const int* stage_at;  // (phases + 1): the features each phase stages, in stage_f
    const int* stage_f;
    const int* bwd_at;    // ((phases + 1) kTeamWarps + 1): the runs of each warp in each
                          // phase, the last phase that of the coupled components
    const int2* runs;     // the slot of each and the end of its entries, as segs
    const int4* bwd;
    const Real* bwd_c;
    const int* slot_row;  // (kTeamWarps, slots): the row each slot sums, -1 for none
};

// The first of items numbered from base, dealt to the warps in turn, that
// is this warp's.
__device__ __forceinline__ int team_first(int base, int warp) {
    return ((warp - base) % kTeamWarps + kTeamWarps) % kTeamWarps;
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

template <class Real>
constexpr int team_batch() {
    return std::is_same_v<Real, float> ? kLanes : kLanes / 2;
}

template <class Real>
constexpr std::size_t team_stream_bytes() {
    return static_cast<std::size_t>(kTeamWarps) * team_batch<Real>() *
           (sizeof(int4) + (std::is_same_v<Real, float> ? 0 : sizeof(Real)));
}

template <class Real>
__device__ __forceinline__ TeamStream<Real> team_stream_of(unsigned char* shared, int warp) {
    constexpr int B = team_batch<Real>();
    TeamStream<Real> st;
    st.e = reinterpret_cast<int4*>(shared) + warp * B;
    st.c = reinterpret_cast<Real*>(shared + kTeamWarps * B * sizeof(int4)) + warp * B;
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
template <bool Ahead, class Real, class Flush>
__device__ inline void team_stream(const int4* list, const Real* coef, const int2* runs, int r0,
                                   int r1, int q, const unsigned char* vb, int lane,
                                   const TeamStream<Real>& st, Flush&& flush) {
    constexpr int B = team_batch<Real>();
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
        MDAPY_SYNC_LANES();
        if (lane < B) {
            st.e[lane] = e;
            if constexpr (!std::is_same_v<Real, float>) st.c[lane] = c;
        }
        MDAPY_SYNC_LANES();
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

// The W channels of a moment, rows kLanes apart from row, mixed in place.
template <int W, class Real>
__device__ __forceinline__ void team_mix_group(Real* row, const Real* mix) {
    Real out[W];
#pragma unroll
    for (int c2 = 0; c2 < W; ++c2) out[c2] = row[c2 * kLanes];
#pragma unroll 1
    for (int c = 0; c < W; ++c) {
        const Real xc = row[c * kLanes];
        const Real* mc = mix + c * W;
#pragma unroll
        for (int c2 = 0; c2 < W; ++c2) out[c2] += xc * __ldg(mc + c2);
    }
#pragma unroll
    for (int c2 = 0; c2 < W; ++c2) row[c2 * kLanes] = out[c2];
}

// The normalized angular moments x(k) of the lane's atoms into the rows of
// their mixed moments (the same places), then mixed in place, each (l, m) by
// a warp, at most Width channels; then the probes. Ends with the block's
// barrier.
template <int Width, class Real, class X>
__device__ inline void team_mix(const Program<Real>& p, Real* v, int warp, int lane, X&& x) {
#pragma unroll 4
    for (int k = warp; k < p.angular_size; k += kTeamWarps) v[k * kLanes + lane] = x(k);
    MDAPY_SYNC_BLOCK();
    int group = 0;
    for (int l = 1; l <= p.l_max; ++l) {
        const int w = p.widths[l], zo = p.mixed_offset[l];
        const Real* mix = p.mix + p.mix_start[l];
        for (int m = team_first(group, warp); m < 2 * l + 1; m += kTeamWarps) {
            Real* row = v + (zo + m * w) * kLanes + lane;
            with_channels<1, Width>(w, [&](auto channels) {
                team_mix_group<decltype(channels)::value>(row, mix);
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
        for (int t = team_first(at, warp); t < items; t += kTeamWarps) {
            const int m = t / k_count, k = t - m * k_count;
            Real s = 0;
            for (int c = 0; c < w; ++c) {
                s += v[(zo + m * w + c) * kLanes + lane] * __ldg(probe + c * k_count + k);
            }
            v[(po + m * k_count + k) * kLanes + lane] = s;
        }
        at += items;
    }
    MDAPY_SYNC_BLOCK();
}

// The products of list part (0: the coupled components, 1: the features)
// of the targets this warp owns, each sum passed to store(target, sum); vb
// the values of the lane's atom.
template <class Real, class Store>
__device__ inline void team_products(const Team<Real>& tm, int part, const unsigned char* vb,
                                     int warp, int lane, const TeamStream<Real>& st,
                                     Store&& store) {
    const int* at = tm.fwd_at + part * (kTeamWarps + 1);
    const int g0 = at[warp], g1 = at[warp + 1];
    const int q = g0 == 0 ? 0 : __ldg(tm.segs + g0 - 1).y;
    team_stream<false>(tm.fwd, tm.fwd_c, tm.segs, g0, g1, q, vb, lane, st, store);
}

// The entries of phase phase of the slots of this warp into their sums.
template <int S, class Real>
__device__ __forceinline__ void team_adjoints(const Team<Real>& tm, int phase,
                                              const unsigned char* vb, int warp, int lane,
                                              const TeamStream<Real>& st, Real (&sums)[S]) {
    const int* at = tm.bwd_at + phase * kTeamWarps + warp;
    const int r0 = at[0], r1 = at[1];
    const int q = r0 == 0 ? 0 : __ldg(tm.runs + r0 - 1).y;
    team_stream<true>(tm.bwd, tm.bwd_c, tm.runs, r0, r1, q, vb, lane, st, [&](int slot, Real sum) {
#pragma unroll
        for (int s = 0; s < S; ++s) {
            if (s == slot) sums[s] += sum;
        }
    });
}

// The sums of this warp's slots whose rows pick takes into their rows.
template <int S, class Real, class Pick>
__device__ __forceinline__ void team_place(const Team<Real>& tm, Real* vl, int warp,
                                           const Real (&sums)[S], Pick&& pick) {
    const int* rows = tm.slot_row + warp * S;
#pragma unroll
    for (int s = 0; s < S; ++s) {
        const int row = rows[s];
        if (row >= 0 && pick(row)) vl[row * kLanes] = sums[s];
    }
}

// Backwards through the products, from dE / dq(f) of the lane's atom
// (feature f) to dE / dZ in the rows of Z (the values of Z and of the
// coupled components replaced), staged after the values. Ends with the
// block's barrier.
template <int S, class Real, class Bar>
__device__ inline void team_backward(const Program<Real>& p, const Team<Real>& tm, Real* v,
                                     int warp, int lane, const TeamStream<Real>& st, Bar&& bar) {
    Real sums[S];
#pragma unroll
    for (int s = 0; s < S; ++s) sums[s] = 0;
    Real* vl = v + lane;
    const auto* vb = reinterpret_cast<const unsigned char*>(vl);
    Real* stage = vl + tm.rows * kLanes;
    for (int phase = 0; phase < tm.phases; ++phase) {
        const int f0 = tm.stage_at[phase], f1 = tm.stage_at[phase + 1];
#pragma unroll 4
        for (int j = f0 + warp; j < f1; j += kTeamWarps) {
            stage[(j - f0) * kLanes] = bar(__ldg(tm.stage_f + j));
        }
        MDAPY_SYNC_BLOCK();
        team_adjoints(tm, phase, vb, warp, lane, st, sums);
        MDAPY_SYNC_BLOCK();
    }
    const int coupled = p.z_size;
    team_place(tm, vl, warp, sums, [&](int row) { return row >= coupled; });
    MDAPY_SYNC_BLOCK();
    team_adjoints(tm, tm.phases, vb, warp, lane, st, sums);
    MDAPY_SYNC_BLOCK();
    team_place(tm, vl, warp, sums, [&](int row) { return row < coupled; });
    MDAPY_SYNC_BLOCK();
    // through the probes into the mixed moments
    int at = 0;
    for (int l = 1; l <= p.l_max; ++l) {
        if (p.probe_identity[l]) continue;
        const int w = p.widths[l], k_count = p.ranks[l], zo = p.mixed_offset[l];
        const int po = p.probe_offset[l], items = (2 * l + 1) * w;
        const Real* probe = p.probe + p.probe_start[l];
        for (int t = team_first(at, warp); t < items; t += kTeamWarps) {
            const int m = t / w, c = t - m * w;
            Real s = 0;
            for (int k = 0; k < k_count; ++k) {
                s += vl[(po + m * k_count + k) * kLanes] * __ldg(probe + c * k_count + k);
            }
            vl[(zo + m * w + c) * kLanes] += s;
        }
        at += items;
    }
    MDAPY_SYNC_BLOCK();
}

// Through the mix of the degrees: dE / dx(k) of the lane's atom from dE /
// d (mixed moments) in their rows, each (l, m) by a warp, to emit(k, dE /
// dx(k)).
template <class Real, class Emit>
__device__ inline void team_unmix(const Program<Real>& p, const Real* v, int warp, int lane,
                                  Emit&& emit) {
    int group = 0;
    for (int l = 1; l <= p.l_max; ++l) {
        const int w = p.widths[l], zo = p.mixed_offset[l], xo = p.angular_offset[l];
        const Real* mix = p.mix + p.mix_start[l];
        for (int m = team_first(group, warp); m < 2 * l + 1; m += kTeamWarps) {
            const Real* row = v + (zo + m * w) * kLanes + lane;
            for (int c = 0; c < w; ++c) {
                Real s = row[c * kLanes];
                const Real* mc = mix + c * w;
                for (int c2 = 0; c2 < w; ++c2) s += __ldg(mc + c2) * row[c2 * kLanes];
                emit(xo + m * w + c, s);
            }
        }
        group += 2 * l + 1;
    }
}

// The sum of a number of each warp of a team, for each lane, through the
// rows from scratch (kTeamWarps of them). Ends with the block's barrier
// before and after.
template <class Real>
__device__ inline Real team_total(Real value, Real* scratch, int warp, int lane) {
    scratch[warp * kLanes + lane] = value;
    MDAPY_SYNC_BLOCK();
    Real total = 0;
    for (int w = 0; w < kTeamWarps; ++w) total += scratch[w * kLanes + lane];
    MDAPY_SYNC_BLOCK();
    return total;
}

// The atom of a lane of a team; lanes past the atoms compute the last one
// again and write nothing.
__device__ inline std::int64_t team_atom(std::int64_t n, int lane, bool& here) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * kLanes + lane;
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

// mirap_readout by teams.
template <class Real, int Width>
__global__ void __launch_bounds__(kTeamThreads, team_blocks<Real>(Width))
    mirap_team_readout(Run<Real> r, Tables<Real> m, Team<Real> tm) {
    extern __shared__ __align__(16) unsigned char shared[];
    Real* v = reinterpret_cast<Real*>(shared + team_stream_bytes<Real>());
    const int lane = static_cast<int>(threadIdx.x) % kLanes;
    const int warp = static_cast<int>(threadIdx.x) / kLanes;
    const TeamStream<Real> st = team_stream_of<Real>(shared, warp);
    bool here = false;
    const std::int64_t n = r.n, i = team_atom(n, lane, here);
    const Program<Real>& p = m.p;
    const int size = p.angular_size;
    const Column<Real> raw = column(r.raw, n, i), input = column(r.input, r.pitch, i);
    const Real s0 = sqrt(raw[size] + Real(0.25)), sa = sqrt(raw[size + 1] + Real(0.25));
    const int ti = r.species[i];
    Real* vl = v + lane;
    const auto* vb = reinterpret_cast<const unsigned char*>(vl);
    if (warp == 0) vl[tm.one * kLanes] = 1;
    for (int c = warp; c < p.scalars; c += kTeamWarps) {
        const Real a0 = radial_channel(m, ti, raw, c) / s0;
        if (here) input[c] = (a0 - m.q_mean[c]) * m.q_inv_std[c];
    }
    if (warp == 0 && here && p.f_s0 >= 0) {
        input[p.f_s0] = (s0 - m.q_mean[p.f_s0]) * m.q_inv_std[p.f_s0];
        input[p.f_sa] = (sa - m.q_mean[p.f_sa]) * m.q_inv_std[p.f_sa];
    }
    team_mix<Width>(p, v, warp, lane, [&](int k) { return raw[k] / sa; });
    team_products(tm, 0, vb, warp, lane, st,
                  [&](int k, Real s) { vl[(p.z_size + k) * kLanes] = s; });
    MDAPY_SYNC_BLOCK();
    team_products(tm, 1, vb, warp, lane, st, [&](int f, Real s) {
        if (here) input[f] = (s - m.q_mean[f]) * m.q_inv_std[f];
    });
}

// mirap_readout_backward by teams.
template <class Real, class Shape>
__global__ void __launch_bounds__(kTeamThreads, team_blocks<Real>(Shape::most))
    mirap_team_readout_backward(Run<Real> r, Tables<Real> m, Team<Real> tm, Real* bar_of) {
    extern __shared__ __align__(16) unsigned char shared[];
    Real* v = reinterpret_cast<Real*>(shared + team_stream_bytes<Real>());
    const int lane = static_cast<int>(threadIdx.x) % kLanes;
    const int warp = static_cast<int>(threadIdx.x) / kLanes;
    const TeamStream<Real> st = team_stream_of<Real>(shared, warp);
    bool here = false;
    const std::int64_t n = r.n, i = team_atom(n, lane, here);
    const Program<Real>& p = m.p;
    const int size = p.angular_size, types = m.types, kr = m.basis, w0 = p.widths[0];
    const Column<Real> raw = column(r.raw, n, i), bar = column(bar_of, r.pitch, i);
    const Column<Real> abar = column(r.abar, n, i);
    const Real s0 = sqrt(raw[size] + Real(0.25)), sa = sqrt(raw[size + 1] + Real(0.25));
    const int ti = r.species[i];
    Real* vl = v + lane;
    const auto* vb = reinterpret_cast<const unsigned char*>(vl);
    if (warp == 0) vl[tm.one * kLanes] = 1;
    team_mix<Shape::width>(p, v, warp, lane, [&](int k) { return raw[k] / sa; });
    team_products(tm, 0, vb, warp, lane, st,
                  [&](int k, Real s) { vl[(p.z_size + k) * kLanes] = s; });
    MDAPY_SYNC_BLOCK();
    team_backward<Shape::slots>(p, tm, v, warp, lane, st,
                                [&](int f) { return bar[f] * m.q_inv_std[f]; });
    Real ta = 0;
    team_unmix(p, v, warp, lane, [&](int k, Real xb) {
        ta += xb * (raw[k] / sa);
        if (here) abar[k] = xb / sa;
    });
    // the scalars: dE / d a0 of each channel, over s0, into rows from the
    // stage for the radial sums
    Real* scratch = v + tm.rows * kLanes;
    Real* scalars = scratch + kTeamWarps * kLanes;
    Real t0 = 0;
    for (int c = warp; c < w0; c += kTeamWarps) {
        Real a0b = 0;
        if (c < p.scalars) {
            a0b = bar[c] * m.q_inv_std[c];
            t0 += a0b * (radial_channel(m, ti, raw, c) / s0);
        }
        scalars[c * kLanes + lane] = a0b / s0;
    }
    ta = team_total(ta, scratch, warp, lane);
    t0 = team_total(t0, scratch, warp, lane);
    Real s0b = p.f_s0 >= 0 ? bar[p.f_s0] * m.q_inv_std[p.f_s0] : Real(0);
    Real sab = p.f_sa >= 0 ? bar[p.f_sa] * m.q_inv_std[p.f_sa] : Real(0);
    s0b -= t0 / s0;
    sab -= ta / sa;
    if (warp == 0 && here) abar[size] = Real(0.5) * sab / sa;
    const Real d0b = Real(0.5) * s0b / s0;
    const int rp = radj_pitch(kr);
    Real* radj = r.radj + i * types * rp;
    for (int o = warp; o < types * (kr + 1); o += kTeamWarps) {
        const int b = o / (kr + 1), k = o % (kr + 1) - 1;
        Real s = d0b;
        if (k >= 0) {
            const Real* coef =
                m.coef_radial + static_cast<std::int64_t>(ti * types + b) * kr * w0 + k * w0;
            s = 0;
            for (int c = 0; c < w0; ++c) s += scalars[c * kLanes + lane] * coef[c];
        }
        if (here) radj[b * rp + k + 1] = s;
    }
}

// mirap_message_readout by teams.
template <class Real, int Width>
__global__ void __launch_bounds__(kTeamThreads, team_blocks<Real>(Width))
    mirap_team_message_readout(Run<Real> r, Message<Real> s, Layer<Real> layer, Team<Real> tm) {
    extern __shared__ __align__(16) unsigned char shared[];
    Real* v = reinterpret_cast<Real*>(shared + team_stream_bytes<Real>());
    const int lane = static_cast<int>(threadIdx.x) % kLanes;
    const int warp = static_cast<int>(threadIdx.x) / kLanes;
    const TeamStream<Real> st = team_stream_of<Real>(shared, warp);
    bool here = false;
    const std::int64_t n = r.n, i = team_atom(n, lane, here);
    const Program<Real>& p = s.p;
    const int w0 = p.widths[0];
    const Column<Real> raw = column(layer.raw, n, i);
    const Column<Real> input = column(r.input, r.pitch, i) + s.offset;
    const Real is = Real(1) / sqrt(raw[s.raw] + Real(0.25));
    Real* vl = v + lane;
    const auto* vb = reinterpret_cast<const unsigned char*>(vl);
    if (warp == 0) vl[tm.one * kLanes] = 1;
    for (int c = warp; c < p.scalars; c += kTeamWarps) {
        if (here) input[c] = (raw[c] * is - s.mean[c]) * s.inv_std[c];
    }
    team_mix<Width>(p, v, warp, lane, [&](int k) { return raw[w0 + k] * is; });
    team_products(tm, 0, vb, warp, lane, st,
                  [&](int k, Real sum) { vl[(p.z_size + k) * kLanes] = sum; });
    MDAPY_SYNC_BLOCK();
    team_products(tm, 1, vb, warp, lane, st, [&](int f, Real sum) {
        if (here) input[f] = (sum - s.mean[f]) * s.inv_std[f];
    });
}

// mirap_message_readout_backward by teams.
template <class Real, class Shape>
__global__ void __launch_bounds__(kTeamThreads, team_blocks<Real>(Shape::most))
    mirap_team_message_readout_backward(Run<Real> r, Message<Real> s, Layer<Real> layer,
                                        Team<Real> tm) {
    extern __shared__ __align__(16) unsigned char shared[];
    Real* v = reinterpret_cast<Real*>(shared + team_stream_bytes<Real>());
    const int lane = static_cast<int>(threadIdx.x) % kLanes;
    const int warp = static_cast<int>(threadIdx.x) / kLanes;
    const TeamStream<Real> st = team_stream_of<Real>(shared, warp);
    bool here = false;
    const std::int64_t n = r.n, i = team_atom(n, lane, here);
    const Program<Real>& p = s.p;
    const int w0 = p.widths[0];
    const Column<Real> raw = column(layer.raw, n, i);
    const Column<Real> qbar = column(r.input_bar, r.pitch, i) + s.offset;
    Real* out = layer.bar + i * (s.raw + 1);
    const Real is = Real(1) / sqrt(raw[s.raw] + Real(0.25));
    Real* vl = v + lane;
    const auto* vb = reinterpret_cast<const unsigned char*>(vl);
    if (warp == 0) vl[tm.one * kLanes] = 1;
    team_mix<Shape::width>(p, v, warp, lane, [&](int k) { return raw[w0 + k] * is; });
    team_products(tm, 0, vb, warp, lane, st,
                  [&](int k, Real sum) { vl[(p.z_size + k) * kLanes] = sum; });
    MDAPY_SYNC_BLOCK();
    team_backward<Shape::slots>(p, tm, v, warp, lane, st,
                                [&](int f) { return qbar[f] * s.inv_std[f]; });
    Real total = 0;
    team_unmix(p, v, warp, lane, [&](int k, Real xb) {
        total += xb * (raw[w0 + k] * is);
        if (here) out[w0 + k] = xb * is;
    });
    for (int c = warp; c < w0; c += kTeamWarps) {
        const Real ab = c < p.scalars ? qbar[c] * s.inv_std[c] : Real(0);
        total += ab * (raw[c] * is);
        if (here) out[c] = ab * is;
    }
    total = team_total(total, v + tm.rows * kLanes, warp, lane);
    if (warp == 0 && here) out[s.raw] = -Real(0.5) * total * is * is;
}

// The radial functions of a pair at length r under the cutoff rc and the
// takeover of the pair (the table, none null): the envelope chi, its slope, f
// and df; dq of the takeover.
template <class Real, int K>
__device__ __forceinline__ void radial_functions(const Real* takeover, int pair, Real r, Real rc,
                                                 Real irc, Real& dq, Real& chi, Real& slope,
                                                 Real* f, Real* df) {
    const Real re = effective(takeover, pair, r, dq);
    envelope(re, rc, irc, chi, slope);
    chebyshev_t<K, true>(re, rc, irc, f, df);
}

// A row of radj (rp numbers, 16-byte aligned) into a, in pieces of 16 bytes.
template <class Real, int P>
__device__ __forceinline__ void radj_row(const Real* row, int rp, Real (&a)[P]) {
    constexpr int per = 16 / static_cast<int>(sizeof(Real));
#pragma unroll
    for (int v = 0; v < P / per; ++v) {
        if (v * per < rp) {
            if constexpr (std::is_same_v<Real, float>) {
                const float4 q = __ldg(reinterpret_cast<const float4*>(row) + v);
                a[4 * v] = q.x;
                a[4 * v + 1] = q.y;
                a[4 * v + 2] = q.z;
                a[4 * v + 3] = q.w;
            } else {
                const double2 q = __ldg(reinterpret_cast<const double2*>(row) + v);
                a[2 * v] = q.x;
                a[2 * v + 1] = q.y;
            }
        } else {
#pragma unroll
            for (int u = 0; u < per; ++u) a[v * per + u] = 0;
        }
    }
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
    Real sine, cosine;
    sin_cos_pi(u, sine, cosine);
    const Real fc = Real(0.5) * cosine + Real(0.5);
    const Real dfc = -Real(0.5 * kPi) * sine * width;
    if (energy != nullptr) *energy += static_cast<double>(Real(0.5) * zz * phi * fc / r);
    return Real(0.5) * zz * (dphi * fc + phi * dfc - phi * fc / r) / r;
}

// The terms tij = dE_i / d r_ij of the angular pairs of each atom: through
// its angular sums from abar, its radial sums from radj and, with zbl, its
// half of the ZBL energy of the pair, that added to energies if any. kGroup lanes for
// each atom over its pairs, dE / d (angular sums, sum chi^2 of the angular
// pairs) of the atom in the shared memory, pitch apart. Their sum into fa,
// the sums of the lanes added in a fixed tree, and each tij into tb at the
// place of the reverse pair among the angular pairs of j (each place written
// once: the reverse has the same cutoff and its vector this one negated, so
// it is there). Unrolled to degree L and K radial functions; PL plain; ST the
// coefficients staged in shared memory.
template <class Real, int L, int K, bool PL, bool ST>
__global__ void __launch_bounds__(kBlock) mirap_angular(Run<Real> r, Tables<Real> m,
                                                        double* energies, int pitch, bool zbl) {
    constexpr int kY = (L + 1) * (L + 1);
    const bool uniform = uniform_of<PL>(m);
    const Real* takeover = takeover_of<PL>(m);
    extern __shared__ __align__(16) unsigned char shared[];
    const int group = static_cast<int>(threadIdx.x) / kGroup;
    const int lane = static_cast<int>(threadIdx.x) % kGroup;
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * (kBlock / kGroup) + group;
    const std::int64_t n = r.n;
    const Program<Real>& p = m.p;
    const int size = p.angular_size;
    Real* xb = reinterpret_cast<Real*>(shared) + group * pitch;
    {
        // the padded rows of the atoms of the block (Tables::xb_dest), the
        // entries of neighboring atoms together (a piece of 32 bytes for each
        // entry in float), then the zeros of the pads
        constexpr int kAtoms = kBlock / kGroup;
        const std::int64_t i0 = static_cast<std::int64_t>(blockIdx.x) * kAtoms;
        Real* rows = reinterpret_cast<Real*>(shared);
        for (int t = static_cast<int>(threadIdx.x); t < kAtoms * (size + 1); t += kBlock) {
            const int k = t / kAtoms, a = t % kAtoms;
            if (i0 + a < n) rows[a * pitch + __ldg(m.xb_dest + k)] = r.abar[k * n + i0 + a];
        }
        for (int t = static_cast<int>(threadIdx.x); t < kAtoms * m.xb_pads; t += kBlock) {
            rows[(t % kAtoms) * pitch + __ldg(m.xb_pad + t / kAtoms)] = Real(0);
        }
    }
    // (the barrier below for both stages)
    const Real* cang = angular_coefficients<ST, false>(
        m, shared + stage_offset(static_cast<std::size_t>(kBlock / kGroup) * pitch * sizeof(Real)));
    MDAPY_SYNC_BLOCK();
    // every lane takes part in the sums of the lanes; past n with no pairs
    const bool here = i < n;
    const int ti = here ? r.species[i] : 0, types = m.types, kr = m.basis;
    const int wa = p.widths[1], l_max = p.l_max;
    const int na = here ? r.na[i] : 0, nq = na < r.cap ? na : r.cap;
    const int rp = radj_pitch(kr);
    constexpr int P = radj_pitch(K);
    const Real* radj = r.radj + (here ? i : 0) * types * rp;
    const Real dab = xb[m.xb_size];
    double own[3] = {0.0, 0.0, 0.0}, repulsion = 0.0;
    // the vector of each pair read one pair of the lane ahead
    Real4<Real> ahead{};
    if (lane < nq) ahead = r.angular[lane * n + i];
    for (int q = lane; q < nq; q += kGroup) {
        // the place of the reverse, its loads ahead of the work of the pair
        const std::int32_t place = __ldg(r.rj + q * n + i);
        const std::int32_t j = place % static_cast<std::int32_t>(n);
        const int back = __ldg(r.where + place);
        const Real4<Real> e = ahead;
        {
            // (the last pair again past the end: no condition on the load)
            const int next = q + kGroup < nq ? q + kGroup : q;
            ahead = r.angular[next * n + i];
        }
        const int tj = static_cast<int>(e.w), pair = ti * types + tj;
        const Real length = sqrt(e.x * e.x + e.y * e.y + e.z * e.z);
        const Real rca = angular_cutoff(m, pair, uniform);
        const Real inverse = Real(1) / length, irca = angular_inverse(m, pair, uniform);
        const Real u[3] = {e.x * inverse, e.y * inverse, e.z * inverse};
        Real dq, chi, slope, f[K], df[K];
        const Real re = effective(takeover, pair, length, dq);
        envelope(re, rca, irca, chi, slope);
        chebyshev_t<K, true>(re, rca, irca, f, df);
        // b = sum_c xb amp, sd = sum_c xb damp of each harmonic
        Real b[kY], sd[kY];
#pragma unroll
        for (int y = 0; y < kY; ++y) b[y] = sd[y] = 0;
        // the channels a piece of 16 bytes at a time, padded with zeros past wa
        // (every row of the table read, those past the basis zeros)
        constexpr int kQ = quad_of<Real>();
        const Real* coef = cang + pair * m.cang_stride;
        for (int c0 = 0; c0 < wa; c0 += kQ) {
            Real s[kQ], ds[kQ];
#pragma unroll
            for (int u = 0; u < kQ; ++u) s[u] = ds[u] = 0;
#pragma unroll
            for (int k = 0; k < K; ++k) {
                Real cq[kQ];
                load_channels(coef + k * m.cang_pitch + c0, cq);
#pragma unroll
                for (int u = 0; u < kQ; ++u) {
                    s[u] += f[k] * cq[u];
                    ds[u] += df[k] * cq[u];
                }
            }
            Real amp[kQ], damp[kQ];
#pragma unroll
            for (int u = 0; u < kQ; ++u) {
                amp[u] = chi * s[u];
                damp[u] = slope * s[u] + chi * ds[u];
            }
            // a piece of each row of the degrees with channels here (zeros
            // past the channels of the degree)
#pragma unroll
            for (int l = 1; l <= L; ++l) {
                const int xw = m.xb_width[l];
                if (l > l_max || c0 >= xw) continue;
#pragma unroll
                for (int mm = 0; mm < 2 * l + 1; ++mm) {
                    Real x[kQ];
                    load_channels(xb + m.xb_offset[l] + mm * xw + c0, x);
#pragma unroll
                    for (int u = 0; u < kQ; ++u) {
                        b[l * l + mm] += x[u] * amp[u];
                        sd[l * l + mm] += x[u] * damp[u];
                    }
                }
            }
        }
        Real gu[3] = {0, 0, 0}, along = 0;
        // (b and sd of degree 0 are zero)
        harmonics_t<L, true>(u[0], u[1], u[2], [&](int y, Real value, Real dx, Real dy, Real dz) {
            if (y == 0) return;
            gu[0] += b[y] * dx;
            gu[1] += b[y] * dy;
            gu[2] += b[y] * dz;
            along += sd[y] * value;
        });
        const Real ud = gu[0] * u[0] + gu[1] * u[1] + gu[2] * u[2];
        along = (along + dab * Real(2) * chi * slope) * dq;
        // the radial term of the pair, the functions again where the radial
        // cutoff is another, and the ZBL half
        const Real rc = radial_cutoff(m, pair, uniform);
        if (length < rc) {
            Real a[P];
            radj_row(radj + tj * rp, rp, a);
            if (rc != rca) {
                radial_functions<Real, K>(takeover, pair, length, rc,
                                          radial_inverse(m, pair, uniform), dq, chi, slope, f, df);
            }
            along += radial_slope<Real, K>(a, kr, dq, chi, slope, f, df);
        }
        if (zbl) along += zbl_half(m, pair, length, rca, &repulsion);
        Real4<Real> t;
        t.x = (gu[0] - ud * u[0]) * inverse + along * u[0];
        t.y = (gu[1] - ud * u[1]) * inverse + along * u[1];
        t.z = (gu[2] - ud * u[2]) * inverse + along * u[2];
        t.w = 0;
        own[0] += static_cast<double>(t.x);
        own[1] += static_cast<double>(t.y);
        own[2] += static_cast<double>(t.z);
        if (back >= 0) r.tb[static_cast<std::int64_t>(back) * n + j] = t;
    }
#pragma unroll
    for (int offset = kGroup / 2; offset > 0; offset /= 2) {
#pragma unroll
        for (int a = 0; a < 3; ++a) own[a] += MDAPY_SHUFFLE_DOWN(own[a], offset);
        if (zbl) repulsion += MDAPY_SHUFFLE_DOWN(repulsion, offset);
    }
    if (here && lane == 0) {
        for (int a = 0; a < 3; ++a) r.fa[a * n + i] = own[a];
        if (zbl && energies != nullptr) energies[i] += repulsion;
    }
}

// The force of each atom over the pairs of its list, F_i = sum_j tij - tji,
// tij = dE_i / d r_ij: those of its angular pairs from mirap_angular (the sum
// of i's own in fa, tji in tb), those of the message layers from
// mirap_message_pairs (fm, tmb) and, over the pairs set in forced, the radial
// terms of both ends past the angular cutoff (the rows of radj of i and of
// j); with V its virial sum_j r_ij (x) tji. Without row (-1) the forces; with
// row, a centroid pass: radial and angular terms only, the force taken from
// that row of the virials. Unrolled to K radial functions; M with message
// layers; PL plain.
template <class Real, int K, bool M, bool V, bool PL>
__global__ void __launch_bounds__(kBlock) mirap_forces(Run<Real> r, Tables<Real> m, Lists list,
                                                       double* forces, double* virials, int row) {
    __shared__ double steps[81];
    __shared__ std::uint32_t held[kMaskWords * kBlock];  // MaskStream's
    fill_steps(list.images, steps);
    const std::int64_t i = atom_index();
    if (i >= r.n) return;
    const std::int64_t n = r.n;
    const bool uniform = uniform_of<PL>(m);
    const Real* takeover = takeover_of<PL>(m);
    const double4a xi = list.x[i];
    const int ti = static_cast<int>(xi.w), types = m.types, kr = m.basis;
    const int count = list.counts[i], rp = radj_pitch(kr);
    constexpr int P = radj_pitch(K);
    const Real* own = r.radj + i * types * rp;
    double force[3] = {0.0, 0.0, 0.0};
    [[maybe_unused]] double w[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    MaskStream stream(list, r.forced, held, n, i, count);
    int k;
    Real4<Real> e;
    std::int32_t j;
    while (stream.more()) {
        // i's row for the species of j (in the position of j, read a pair
        // ahead): its loads ahead of those of the stream
        const int tj = static_cast<int>(stream.x1.w), pair = ti * types + tj;
        const int back = tj * types + ti;
        Real a[P];
        radj_row(own + tj * rp, rp, a);
        stream.next<Real>(steps, xi, k, e, j);
        const Real length = sqrt(e.x * e.x + e.y * e.y + e.z * e.z);
        const Real rc = radial_cutoff(m, pair, uniform);
        const Real irc = radial_inverse(m, pair, uniform);
        Real dq, chi, slope, f[K], df[K];
        radial_functions<Real, K>(takeover, pair, length, rc, irc, dq, chi, slope, f, df);
        // dE_i / d|r_ij|, dE_j / d|r_ij|
        const Real mine = radial_slope<Real, K>(a, kr, dq, chi, slope, f, df);
        if (!PL && !m.mirror) {
            radial_functions<Real, K>(takeover, back, length, rc, irc, dq, chi, slope, f, df);
        }
        radj_row(r.radj + (static_cast<std::int64_t>(j) * types + ti) * rp, rp, a);
        const Real theirs = radial_slope<Real, K>(a, kr, dq, chi, slope, f, df);
        const Real inverse = Real(1) / length;
        const Real u[3] = {e.x * inverse, e.y * inverse, e.z * inverse};
        Real tij[3], tji[3];
        for (int a = 0; a < 3; ++a) {
            tij[a] = mine * u[a];
            tji[a] = -theirs * u[a];
        }
        for (int a = 0; a < 3; ++a) {
            force[a] += static_cast<double>(tij[a]) - static_cast<double>(tji[a]);
        }
        if constexpr (V) {
            const Real v[3] = {e.x, e.y, e.z};
            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) {
                    w[3 * a + b] += static_cast<double>(v[a]) * static_cast<double>(tji[b]);
                }
            }
        }
    }
    // the angular pairs: i's own terms summed, tji at the places of the pairs
    const int na = r.na[i], nq = na < r.cap ? na : r.cap;
    for (int a = 0; a < 3; ++a) force[a] += r.fa[a * n + i];
    for (int q = 0; q < nq; ++q) {
        const std::int64_t at = static_cast<std::int64_t>(q) * n + i;
        const Real4<Real> t = r.tb[at];
        const Real tji[3] = {t.x, t.y, t.z};
        for (int a = 0; a < 3; ++a) force[a] -= static_cast<double>(tji[a]);
        if constexpr (V) {
            const Real4<Real> e = r.angular[at];
            const Real v[3] = {e.x, e.y, e.z};
            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) {
                    w[3 * a + b] += static_cast<double>(v[a]) * static_cast<double>(tji[b]);
                }
            }
        }
    }
    // the pairs of the message layers, as the angular ones
    if (M && row < 0) {
        const int nm = r.nm[i], nq = nm < r.capm ? nm : r.capm;
        for (int a = 0; a < 3; ++a) force[a] += r.fm[a * n + i];
        for (int q = 0; q < nq; ++q) {
            const std::int64_t at = static_cast<std::int64_t>(q) * n + i;
            const Real4<Real> t = r.tmb[at];
            const Real tji[3] = {t.x, t.y, t.z};
            for (int a = 0; a < 3; ++a) force[a] -= static_cast<double>(tji[a]);
            if constexpr (V) {
                const Real4<Real> e = r.mpairs[at];
                const Real v[3] = {e.x, e.y, e.z};
                for (int a = 0; a < 3; ++a) {
                    for (int b = 0; b < 3; ++b) {
                        w[3 * a + b] += static_cast<double>(v[a]) * static_cast<double>(tji[b]);
                    }
                }
            }
        }
    }
    if (row >= 0) {
        for (int b = 0; b < 3; ++b) virials[(3 * row + b) * n + i] -= force[b];
        return;
    }
    for (int a = 0; a < 3; ++a) forces[3 * i + a] = force[a];
    if constexpr (V) {
        for (int k = 0; k < 9; ++k) virials[k * n + i] = w[k];
    }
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

template <class Real>
__device__ __forceinline__ Real product_slope(Real z) {
    const Real s = product_sigmoid(z);
    return s * (Real(1) + z * (Real(1) - s));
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
    if (i >= r.n) return;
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

// A pair of the message kernels with a warp per atom in shared memory, in
// pieces of 16 bytes: chi (and the vector of the pair), the radial
// functions, the harmonics.
__host__ __device__ constexpr int round_four(int k) {
    return (k + 3) / 4 * 4;
}

template <int LM, int KB>
struct MessageStage {
    static constexpr int f = 4, y = 4 + round_four(KB);
    static constexpr int stride = y + round_four((LM + 1) * (LM + 1));
};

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
    const bool here = i < n;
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
    const Column<Real> input = column(r.input, r.pitch, i) + s.offset;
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
// fm (in place, or added): kGroup lanes for each atom over its pairs,
// blockDim.x / kGroup atoms a block, its row of bar in shared memory, pitch
// apart, then the sums of the lanes, in a fixed order. The vector and the
// place of the reverse of each pair read a pair ahead, the features of the
// neighbor a piece ahead; with pieces (Mirap::pieces) the features and the
// rows of bar a piece of 16 bytes a load. Unrolled to degree LM and KB radial
// functions; PL plain (see radial_cutoff).
template <class Real, int LM, int KB, bool PL>
__global__ void __launch_bounds__(kBlock) mirap_message_pairs(Run<Real> r, Tables<Real> m,
                                                              Message<Real> s, Layer<Real> layer,
                                                              int pitch, bool add, bool pieces) {
    constexpr int kY = (LM + 1) * (LM + 1);
    const Real* takeover = takeover_of<PL>(m);
    extern __shared__ __align__(16) unsigned char shared[];
    const int group = static_cast<int>(threadIdx.x) / kGroup;
    const int lane = static_cast<int>(threadIdx.x) % kGroup;
    const int atoms = static_cast<int>(blockDim.x) / kGroup;
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * atoms + group;
    const std::int64_t n = r.n;
    const bool here = i < n;
    Real* bar = reinterpret_cast<Real*>(shared) + group * pitch;
    // the sums of the lanes, after the rows
    double* sums = reinterpret_cast<double*>(
        shared + stage_offset(static_cast<std::size_t>(atoms) * pitch * sizeof(Real)));
    if (here) {
        const Real* row = layer.bar + i * (s.raw + 1);
        for (int k = lane; k <= s.raw; k += kGroup) bar[k] = row[k];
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
    for (int q = lane; q < count; q += kGroup) {
        const Real4<Real> e = e1;
        const std::int32_t j = place1 % atoms_n;
        const int back = r.mwhere[place1];
        const Real* h = layer.h + static_cast<std::int64_t>(j) * s.features;
        if (q + kGroup < count) {
            const std::int64_t next = static_cast<std::int64_t>(q + kGroup) * n + i;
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
    }
    for (int d = 0; d < 3; ++d) sums[3 * threadIdx.x + d] = own[d];
    MDAPY_SYNC_BLOCK();
    if (here && lane == 0) {
        const double* mine = sums + 3 * kGroup * group;
        for (int d = 0; d < 3; ++d) {
            double total = 0.0;
            for (int k = 0; k < kGroup; ++k) total += mine[3 * k + d];
            r.fm[d * n + i] = add ? r.fm[d * n + i] + total : total;
        }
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

// The magnetic moments of a model (calculators/mirap.h, MirapSpin), in
// kernels of their own beside those of the geometry, which do not know them:
//   pack: each atom its pairs within the cutoffs of the moments, and the place
//     of the reverse of each among the pairs of the neighbor;
//   sums: a group of lanes for each atom, its sums over them;
//   readout: its features, into their columns of the input of the fitting net,
//     and back from dE / d input the derivatives by its sums, by the
//     normalized geometric moments (added to abar and radj) and by its moment;
//   pairs: a group of lanes for each atom, the derivatives of its energy by
//     the vectors of its pairs, or by the moments of its neighbors, each at
//     the place of the reverse;
//   gather: each atom its force and virial, or its field.
// The fields alone, with the atoms where they were, need none of the kernels
// of the geometry.

// The bounds the kernels are unrolled to: W0 channels of the vectors, Q of the
// tensors, W of the angular sums, G of the geometric moments they multiply,
// the degree L. The sums of an atom, those past the sizes of the model unused:
// the vectors at [c][a], the tensors at tensor(c) [xx yy zz yz xz xy], the
// angular ones at angular(y, c) [a], y = l^2 + M >= 1.
template <int W0, int Q, int W, int G, int L>
struct SpinShape {
    static constexpr int kW0 = W0, kQ = Q, kW = W, kG = G, kL = L;
    static constexpr int kChannels = W0 + Q, kY = (L + 1) * (L + 1);
    static constexpr int kTensors = 3 * W0, kAngular = kTensors + 6 * Q;
    static constexpr int kRow = kAngular + 3 * W * (kY - 1);
    __host__ __device__ static constexpr int tensor(int c) { return kTensors + 6 * c; }
    __host__ __device__ static constexpr int angular(int y, int c) {
        return kAngular + 3 * ((y - 1) * W + c);
    }
};
using SpinTier = SpinShape<8, 2, 4, 4, 2>;    // the sizes of mirap's models
using SpinWide = SpinShape<12, 4, 6, 8, 3>;   // the most

// The part of the moments of a model and its buffers.
template <class Real>
struct Magnetic {
    int first, l_max, quadrupole;
    int widths[kMirapMaxL + 1], geometric[kMirapMaxL + 1];
    // (types^2, 4): the cutoff of the radial sums of each pair, its inverse,
    // that of the angular ones (0 without), its inverse
    const Real* cuts;
    // (types^2, K, kChannels) and (types^2, K, kW), zeros past the model's
    const Real *radial, *angular;
    int cap;                // the pairs of an atom held at most
    Real4<Real>* moments;   // (n): the moment of each atom
    Real4<Real>* pairs;     // (cap, n): the vector of each pair; w: the neighbor's species
    std::int32_t* neighbor;  // (cap, n)
    std::int32_t* back;     // (cap, n): the place in t of the reverse of each pair, or -1
    std::int16_t* where;    // (most, n): the place of each pair of the list among them, or -1
    std::int32_t* count;    // (n)
    Real* sums;             // (kRow, n)
    Real* bar;              // (kRow, n): dE / d sums
    Real4<Real>* t;         // (cap, n): from the neighbor j of each pair (i, j), dE_j / d r_ji or
                            // dE_j / d m_i
    double* f;              // (3, n): sum_j dE_i / d r_ij
    Real* own;              // (3, n): the part of dE_i / d m_i through the moment of i
};

// The cutoff of the pairs of the moments between two species.
template <class Real>
__device__ __forceinline__ Real spin_reach(const Magnetic<Real>& s, int pair) {
    const Real a = s.cuts[4 * pair], b = s.cuts[4 * pair + 2];
    return a > b ? a : b;
}

// The most pairs of any atom within the cutoffs of the moments and margin.
template <class Real>
__global__ void mirap_spin_count(std::int64_t n, Magnetic<Real> s, int types, Lists list,
                                 Real margin, int* most) {
    __shared__ double steps[81];
    fill_steps(list.images, steps);
    const std::int64_t i = atom_index();
    if (i >= n) return;
    const double4a xi = list.x[i];
    const int ti = static_cast<int>(xi.w), count = list.counts[i];
    int found = 0;
    for (int k = 0; k < count; ++k) {
        std::int32_t j;
        const Real4<Real> e =
            list_pair<Real>(list, steps, xi, list.indices[static_cast<std::int64_t>(k) * n + i], j);
        const Real length = sqrt(e.x * e.x + e.y * e.y + e.z * e.z);
        if (length < spin_reach(s, ti * types + static_cast<int>(e.w)) + margin) ++found;
    }
    if (found > *reinterpret_cast<volatile int*>(most)) atomicMax(most, found);
}

// The pairs of each atom within the cutoffs of the moments, up to cap; the
// place in where of the reverse of each into back, for mirap_spin_link. An
// atom of more pairs records its count in over.
template <class Real>
__global__ void mirap_spin_pack(std::int64_t n, Magnetic<Real> s, int types, Lists list,
                                int* over) {
    __shared__ double steps[81];
    fill_steps(list.images, steps);
    const std::int64_t i = atom_index();
    if (i >= n) return;
    const double4a xi = list.x[i];
    const int ti = static_cast<int>(xi.w), count = list.counts[i];
    int found = 0;
    ListStream stream(list, n, i, count);
    for (int q = 0; q < count; ++q) {
        std::int32_t j;
        const Real4<Real> e = stream.pair<Real>(q, steps, xi, j);
        const Real length = sqrt(e.x * e.x + e.y * e.y + e.z * e.z);
        std::int16_t place = -1;
        if (length < spin_reach(s, ti * types + static_cast<int>(e.w))) {
            if (found < s.cap) {
                const std::int64_t at = static_cast<std::int64_t>(found) * n + i;
                s.pairs[at] = e;
                s.neighbor[at] = j;
                s.back[at] = static_cast<std::int32_t>(stream.back * n + j);
                place = static_cast<std::int16_t>(found);
            }
            ++found;
        }
        s.where[static_cast<std::int64_t>(q) * n + i] = place;
    }
    s.count[i] = found < s.cap ? found : s.cap;
    if (found > s.cap) atomicMax(over, found);
}

// The places in where of the reverses to those in t.
template <class Real>
__global__ void mirap_spin_link(std::int64_t n, Magnetic<Real> s) {
    const std::int64_t i = atom_index();
    if (i >= n) return;
    for (int q = 0; q < s.count[i]; ++q) {
        const std::int64_t at = static_cast<std::int64_t>(q) * n + i;
        const int place = s.where[s.back[at]];
        s.back[at] =
            place < 0 ? -1 : static_cast<std::int32_t>(static_cast<std::int64_t>(place) * n +
                                                       s.neighbor[at]);
    }
}

// The moments as vectors in Real.
template <class Real>
__global__ void mirap_moments(std::int64_t n, const double* directions, const double* sizes,
                              Real4<Real>* moments) {
    const std::int64_t i = atom_index();
    if (i >= n) return;
    Real4<Real> m;
    m.x = static_cast<Real>(directions[3 * i] * sizes[i]);
    m.y = static_cast<Real>(directions[3 * i + 1] * sizes[i]);
    m.z = static_cast<Real>(directions[3 * i + 2] * sizes[i]);
    m.w = 0;
    moments[i] = m;
}

// The amplitudes chi sum_k C_kc f_k of C channels of a pair, and with D their
// slopes.
template <int K, int C, bool D, class Real>
__device__ __forceinline__ void spin_amplitudes(const Real* coef, Real r, const Real* cut,
                                                Real (&amp)[C], Real (&damp)[C]) {
    Real chi, slope, f[K], df[K];
    envelope(r, cut[0], cut[1], chi, slope);
    chebyshev_t<K, D>(r, cut[0], cut[1], f, df);
    Real s[C], ds[C];
#pragma unroll
    for (int c = 0; c < C; ++c) s[c] = ds[c] = 0;
#pragma unroll
    for (int k = 0; k < K; ++k) {
#pragma unroll
        for (int c = 0; c < C; ++c) {
            const Real w = __ldg(coef + k * C + c);
            s[c] += f[k] * w;
            if constexpr (D) ds[c] += df[k] * w;
        }
    }
#pragma unroll
    for (int c = 0; c < C; ++c) {
        amp[c] = chi * s[c];
        damp[c] = D ? slope * s[c] + chi * ds[c] : Real(0);
    }
}

// The products m^a m^b: xx yy zz yz xz xy.
template <class Real>
__device__ __forceinline__ void spin_squares(const Real* m, Real* q) {
    q[0] = m[0] * m[0];
    q[1] = m[1] * m[1];
    q[2] = m[2] * m[2];
    q[3] = m[1] * m[2];
    q[4] = m[0] * m[2];
    q[5] = m[0] * m[1];
}

// The sums of the moments of the neighbors of each atom, kGroup lanes for
// each over its pairs, theirs added in a fixed tree.
template <class Real, class S, int K>
__global__ void __launch_bounds__(kBlock) mirap_spin_sums(Run<Real> r, Tables<Real> m,
                                                          Magnetic<Real> s) {
    const int group = static_cast<int>(threadIdx.x) / kGroup;
    const int lane = static_cast<int>(threadIdx.x) % kGroup;
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * (kBlock / kGroup) + group;
    const std::int64_t n = r.n;
    const bool here = i < n;
    const int ti = here ? r.species[i] : 0, count = here ? s.count[i] : 0;
    Real sum[S::kRow];
#pragma unroll
    for (int k = 0; k < S::kRow; ++k) sum[k] = 0;
    for (int q = lane; q < count; q += kGroup) {
        const std::int64_t at = static_cast<std::int64_t>(q) * n + i;
        const Real4<Real> e = s.pairs[at], mj = s.moments[s.neighbor[at]];
        const Real v[3] = {mj.x, mj.y, mj.z};
        const int pair = ti * m.types + static_cast<int>(e.w);
        const Real* cut = s.cuts + 4 * pair;
        const Real length = sqrt(e.x * e.x + e.y * e.y + e.z * e.z);
        Real dq;
        const Real re = effective(m.takeover, pair, length, dq);
        if (re < cut[0]) {
            Real amp[S::kChannels], none[S::kChannels], mm[6];
            spin_amplitudes<K, S::kChannels, false>(s.radial + pair * K * S::kChannels, re, cut,
                                                    amp, none);
#pragma unroll
            for (int c = 0; c < S::kW0; ++c) {
#pragma unroll
                for (int a = 0; a < 3; ++a) sum[3 * c + a] += amp[c] * v[a];
            }
            spin_squares(v, mm);
#pragma unroll
            for (int c = 0; c < S::kQ; ++c) {
#pragma unroll
                for (int k = 0; k < 6; ++k) sum[S::tensor(c) + k] += amp[S::kW0 + c] * mm[k];
            }
        }
        if (re < cut[2]) {
            Real amp[S::kW], none[S::kW];
            spin_amplitudes<K, S::kW, false>(s.angular + pair * K * S::kW, re, cut + 2, amp, none);
            Real am[S::kW][3];
#pragma unroll
            for (int c = 0; c < S::kW; ++c) {
#pragma unroll
                for (int a = 0; a < 3; ++a) am[c][a] = amp[c] * v[a];
            }
            const Real inverse = Real(1) / length;
            harmonics_t<S::kL, false>(e.x * inverse, e.y * inverse, e.z * inverse,
                                      [&](int y, Real value, Real, Real, Real) {
                                          if (y == 0) return;
#pragma unroll
                                          for (int c = 0; c < S::kW; ++c) {
#pragma unroll
                                              for (int a = 0; a < 3; ++a) {
                                                  sum[S::angular(y, c) + a] += value * am[c][a];
                                              }
                                          }
                                      });
        }
    }
#pragma unroll
    for (int k = 0; k < S::kRow; ++k) {
#pragma unroll
        for (int offset = kGroup / 2; offset > 0; offset /= 2) {
            sum[k] += MDAPY_SHUFFLE_DOWN(sum[k], offset);
        }
        if (here && lane == 0) s.sums[k * n + i] = sum[k];
    }
}

// sqrt(2) off the diagonal of a symmetric matrix of products, 1 on it.
template <class Real>
__device__ __forceinline__ Real spin_weight(int c, int d) {
    return c == d ? Real(1) : Real(1.4142135623730951);
}

// The scaled features of the moments of each atom into their columns of the
// input.
template <class Real, class S>
__global__ void mirap_spin_readout(Run<Real> r, Tables<Real> m, Magnetic<Real> s) {
    const std::int64_t i = atom_index();
    if (i >= r.n) return;
    const Program<Real>& p = m.p;
    const Column<Real> raw = column(r.raw, r.n, i), sums = column(s.sums, r.n, i);
    const Column<Real> input = column(r.input, r.pitch, i) + s.first;
    const Real is0 = Real(1) / sqrt(raw[p.angular_size] + Real(0.25));
    const Real isa = Real(1) / sqrt(raw[p.angular_size + 1] + Real(0.25));
    const Real4<Real> mi = s.moments[i];
    const Real v[3] = {mi.x, mi.y, mi.z};
    int f = 0;
    const auto emit = [&](Real value) {
        input[f] = (value - m.q_mean[s.first + f]) * m.q_inv_std[s.first + f];
        ++f;
    };
    const Real m2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    emit(m2);
    emit(m2 * m2);
    {
        const int w0 = s.widths[0];
        Real b[S::kW0][3];
#pragma unroll
        for (int c = 0; c < S::kW0; ++c) {
#pragma unroll
            for (int a = 0; a < 3; ++a) b[c][a] = sums[3 * c + a] * is0;
            if (c < w0) emit(v[0] * b[c][0] + v[1] * b[c][1] + v[2] * b[c][2]);
        }
#pragma unroll
        for (int c = 0; c < S::kW0; ++c) {
#pragma unroll
            for (int d = c; d < S::kW0; ++d) {
                if (d < w0) {
                    emit(spin_weight<Real>(c, d) *
                         (b[c][0] * b[d][0] + b[c][1] * b[d][1] + b[c][2] * b[d][2]));
                }
            }
        }
    }
    {
        Real along[S::kQ], mm[6];
        spin_squares(v, mm);
#pragma unroll
        for (int c = 0; c < S::kQ; ++c) {
            Real q[6];
#pragma unroll
            for (int k = 0; k < 6; ++k) q[k] = sums[S::tensor(c) + k] * is0;
            along[c] = q[0] * mm[0] + q[1] * mm[1] + q[2] * mm[2] +
                       Real(2) * (q[3] * mm[3] + q[4] * mm[4] + q[5] * mm[5]);
            if (c < s.quadrupole) emit(q[0] + q[1] + q[2]);
        }
#pragma unroll
        for (int c = 0; c < S::kQ; ++c) {
            if (c < s.quadrupole) emit(along[c]);
        }
    }
#pragma unroll
    for (int l = 1; l <= S::kL; ++l) {
        if (l > s.l_max) break;
        const int orders = 2 * l + 1, w = s.widths[l], wa = p.widths[l], xo = p.angular_offset[l];
        Real x[S::kW][2 * S::kL + 1][3], b[S::kW][2 * S::kL + 1];
#pragma unroll
        for (int c = 0; c < S::kW; ++c) {
#pragma unroll
            for (int k = 0; k < orders; ++k) {
#pragma unroll
                for (int a = 0; a < 3; ++a) x[c][k][a] = sums[S::angular(l * l + k, c) + a] * isa;
                b[c][k] = x[c][k][0] * v[0] + x[c][k][1] * v[1] + x[c][k][2] * v[2];
            }
        }
#pragma unroll
        for (int c = 0; c < S::kW; ++c) {
#pragma unroll
            for (int d = c; d < S::kW; ++d) {
                Real t = 0;
#pragma unroll
                for (int k = 0; k < orders; ++k) {
                    t += x[c][k][0] * x[d][k][0] + x[c][k][1] * x[d][k][1] + x[c][k][2] * x[d][k][2];
                }
                if (d < w) emit(spin_weight<Real>(c, d) * t);
            }
        }
#pragma unroll
        for (int c = 0; c < S::kW; ++c) {
#pragma unroll
            for (int d = c; d < S::kW; ++d) {
                Real t = 0;
#pragma unroll
                for (int k = 0; k < orders; ++k) t += b[c][k] * b[d][k];
                if (d < w) emit(spin_weight<Real>(c, d) * t);
            }
        }
        for (int c = 0; c < w; ++c) {
            for (int d = 0; d < s.geometric[l]; ++d) {
                Real t = 0;
#pragma unroll
                for (int k = 0; k < orders; ++k) t += b[c][k] * raw[xo + k * wa + d];
                emit(t * isa);
            }
        }
    }
}

// From bar = dE / d (scaled descriptor), the columns of the moments: the
// derivatives by the sums of each atom into s.bar and the part of dE / dm
// through its own moment into s.own; with geometry those through the
// normalized geometric moments and the normalizers, added to abar and to the
// rows of radj that mirap_readout_backward left.
template <class Real, class S>
__global__ void mirap_spin_readout_backward(Run<Real> r, Tables<Real> m, Magnetic<Real> s,
                                            const Real* bar_of, bool geometry) {
    const std::int64_t i = atom_index();
    if (i >= r.n) return;
    const std::int64_t n = r.n;
    const Program<Real>& p = m.p;
    const Column<Real> raw = column(r.raw, n, i), sums = column(s.sums, n, i);
    const Column<Real> out = column(s.bar, n, i), abar = column(r.abar, n, i);
    const Real* bar = bar_of + s.first * r.pitch + i;
    const Real is0 = Real(1) / sqrt(raw[p.angular_size] + Real(0.25));
    const Real isa = Real(1) / sqrt(raw[p.angular_size + 1] + Real(0.25));
    const Real4<Real> mi = s.moments[i];
    const Real v[3] = {mi.x, mi.y, mi.z};
    int f = 0;
    const auto take = [&]() {
        const Real value = bar[f * r.pitch] * m.q_inv_std[s.first + f];
        ++f;
        return value;
    };
    const Real m2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    Real mb[3];
    {
        const Real f0 = take(), f1 = take();
        const Real own = Real(2) * f0 + Real(4) * m2 * f1;
#pragma unroll
        for (int a = 0; a < 3; ++a) mb[a] = own * v[a];
    }
    // sum of (dE / d normalized sums) . (the sums), of each normalizer
    Real t0 = 0, ta = 0;
    {
        const int w0 = s.widths[0];
        Real x[S::kW0][3], xb[S::kW0][3];
#pragma unroll
        for (int c = 0; c < S::kW0; ++c) {
            const Real g = c < w0 ? take() : Real(0);
#pragma unroll
            for (int a = 0; a < 3; ++a) {
                x[c][a] = sums[3 * c + a] * is0;
                xb[c][a] = g * v[a];
                mb[a] += g * x[c][a];
            }
        }
#pragma unroll
        for (int c = 0; c < S::kW0; ++c) {
#pragma unroll
            for (int d = c; d < S::kW0; ++d) {
                const Real g = d < w0 ? spin_weight<Real>(c, d) * take() : Real(0);
#pragma unroll
                for (int a = 0; a < 3; ++a) {
                    xb[c][a] += g * x[d][a];
                    xb[d][a] += g * x[c][a];
                }
            }
        }
#pragma unroll
        for (int c = 0; c < S::kW0; ++c) {
#pragma unroll
            for (int a = 0; a < 3; ++a) {
                t0 += xb[c][a] * x[c][a];
                out[3 * c + a] = xb[c][a] * is0;
            }
        }
    }
    {
        Real trace[S::kQ], mm[6];
        spin_squares(v, mm);
#pragma unroll
        for (int c = 0; c < S::kQ; ++c) trace[c] = c < s.quadrupole ? take() : Real(0);
#pragma unroll
        for (int c = 0; c < S::kQ; ++c) {
            const Real along = c < s.quadrupole ? take() : Real(0);
            Real q[6];
#pragma unroll
            for (int k = 0; k < 6; ++k) q[k] = sums[S::tensor(c) + k] * is0;
            mb[0] += Real(2) * along * (q[0] * v[0] + q[5] * v[1] + q[4] * v[2]);
            mb[1] += Real(2) * along * (q[5] * v[0] + q[1] * v[1] + q[3] * v[2]);
            mb[2] += Real(2) * along * (q[4] * v[0] + q[3] * v[1] + q[2] * v[2]);
#pragma unroll
            for (int k = 0; k < 6; ++k) {
                const Real qb = k < 3 ? trace[c] + along * mm[k] : Real(2) * along * mm[k];
                t0 += qb * q[k];
                out[S::tensor(c) + k] = qb * is0;
            }
        }
    }
#pragma unroll
    for (int l = 1; l <= S::kL; ++l) {
        const int orders = 2 * l + 1;
        if (l > s.l_max) {
            for (int k = S::angular(l * l, 0); k < S::kRow; ++k) out[k] = 0;
            break;
        }
        const int w = s.widths[l], wa = p.widths[l], xo = p.angular_offset[l];
        Real x[S::kW][2 * S::kL + 1][3], xb[S::kW][2 * S::kL + 1][3];
        Real b[S::kW][2 * S::kL + 1], bb[S::kW][2 * S::kL + 1];
#pragma unroll
        for (int c = 0; c < S::kW; ++c) {
#pragma unroll
            for (int k = 0; k < orders; ++k) {
#pragma unroll
                for (int a = 0; a < 3; ++a) {
                    x[c][k][a] = sums[S::angular(l * l + k, c) + a] * isa;
                    xb[c][k][a] = 0;
                }
                b[c][k] = x[c][k][0] * v[0] + x[c][k][1] * v[1] + x[c][k][2] * v[2];
                bb[c][k] = 0;
            }
        }
#pragma unroll
        for (int c = 0; c < S::kW; ++c) {
#pragma unroll
            for (int d = c; d < S::kW; ++d) {
                const Real g = d < w ? spin_weight<Real>(c, d) * take() : Real(0);
#pragma unroll
                for (int k = 0; k < orders; ++k) {
#pragma unroll
                    for (int a = 0; a < 3; ++a) {
                        xb[c][k][a] += g * x[d][k][a];
                        xb[d][k][a] += g * x[c][k][a];
                    }
                }
            }
        }
#pragma unroll
        for (int c = 0; c < S::kW; ++c) {
#pragma unroll
            for (int d = c; d < S::kW; ++d) {
                const Real g = d < w ? spin_weight<Real>(c, d) * take() : Real(0);
#pragma unroll
                for (int k = 0; k < orders; ++k) {
                    bb[c][k] += g * b[d][k];
                    bb[d][k] += g * b[c][k];
                }
            }
        }
        // the products with the geometric moments, whose derivatives a warp
        // of rows holds until the last of them
        const int wg = s.geometric[l];
        Real ab[S::kG][2 * S::kL + 1];
#pragma unroll
        for (int d = 0; d < S::kG; ++d) {
#pragma unroll
            for (int k = 0; k < orders; ++k) ab[d][k] = 0;
        }
#pragma unroll
        for (int c = 0; c < S::kW; ++c) {
#pragma unroll
            for (int d = 0; d < S::kG; ++d) {
                if (c >= w || d >= wg) continue;
                const Real g = take();
#pragma unroll
                for (int k = 0; k < orders; ++k) {
                    bb[c][k] += g * raw[xo + k * wa + d] * isa;
                    ab[d][k] += g * b[c][k];
                }
            }
        }
        if (geometry) {
#pragma unroll
            for (int d = 0; d < S::kG; ++d) {
                if (d >= wg) continue;
#pragma unroll
                for (int k = 0; k < orders; ++k) {
                    const int at = xo + k * wa + d;
                    ta += ab[d][k] * raw[at] * isa;
                    abar[at] += ab[d][k] * isa;
                }
            }
        }
#pragma unroll
        for (int c = 0; c < S::kW; ++c) {
#pragma unroll
            for (int k = 0; k < orders; ++k) {
#pragma unroll
                for (int a = 0; a < 3; ++a) {
                    const Real g = xb[c][k][a] + bb[c][k] * v[a];
                    mb[a] += bb[c][k] * x[c][k][a];
                    ta += g * x[c][k][a];
                    out[S::angular(l * l + k, c) + a] = g * isa;
                }
            }
        }
    }
#pragma unroll
    for (int a = 0; a < 3; ++a) s.own[a * n + i] = mb[a];
    if (geometry) {
        abar[p.angular_size] -= Real(0.5) * ta * isa * isa;
        const int rp = radj_pitch(m.basis);
        Real* radj = r.radj + i * m.types * rp;
        for (int b = 0; b < m.types; ++b) radj[b * rp] -= Real(0.5) * t0 * is0 * is0;
    }
}

// The terms of each atom i with its pairs, from s.bar: with F the derivatives
// dE_i / d r_ij, their sum into s.f, else dE_i / d m_j; each at the place of
// the reverse pair in s.t (written once each, as in mirap_angular).
template <class Real, class S, int K, bool F>
__global__ void __launch_bounds__(kBlock) mirap_spin_pairs(Run<Real> r, Tables<Real> m,
                                                           Magnetic<Real> s) {
    constexpr int kAtoms = kBlock / kGroup, kPitch = S::kRow | 1;
    __shared__ Real rows[kAtoms * kPitch];
    const int group = static_cast<int>(threadIdx.x) / kGroup;
    const int lane = static_cast<int>(threadIdx.x) % kGroup;
    const std::int64_t i0 = static_cast<std::int64_t>(blockIdx.x) * kAtoms, i = i0 + group;
    const std::int64_t n = r.n;
    for (int t = static_cast<int>(threadIdx.x); t < kAtoms * S::kRow; t += kBlock) {
        const int k = t / kAtoms, a = t % kAtoms;
        if (i0 + a < n) rows[a * kPitch + k] = s.bar[k * n + i0 + a];
    }
    MDAPY_SYNC_BLOCK();
    const Real* row = rows + group * kPitch;
    const bool here = i < n;
    const int ti = here ? r.species[i] : 0, count = here ? s.count[i] : 0;
    double own[3] = {0.0, 0.0, 0.0};
    for (int q = lane; q < count; q += kGroup) {
        const std::int64_t at = static_cast<std::int64_t>(q) * n + i;
        const Real4<Real> e = s.pairs[at], mj = s.moments[s.neighbor[at]];
        const std::int32_t back = s.back[at];
        const Real v[3] = {mj.x, mj.y, mj.z};
        const int pair = ti * m.types + static_cast<int>(e.w);
        const Real* cut = s.cuts + 4 * pair;
        const Real length = sqrt(e.x * e.x + e.y * e.y + e.z * e.z);
        const Real inverse = Real(1) / length;
        const Real u[3] = {e.x * inverse, e.y * inverse, e.z * inverse};
        Real dq;
        const Real re = effective(m.takeover, pair, length, dq);
        // with F dE_i / dr and the part across the pair, else dE_i / dm_j
        Real along = 0, g[3] = {0, 0, 0};
        if (re < cut[0]) {
            Real amp[S::kChannels], damp[S::kChannels], mm[6];
            spin_amplitudes<K, S::kChannels, F>(s.radial + pair * K * S::kChannels, re, cut, amp,
                                                damp);
#pragma unroll
            for (int c = 0; c < S::kW0; ++c) {
                const Real* b = row + 3 * c;
                if constexpr (F) {
                    along += damp[c] * (b[0] * v[0] + b[1] * v[1] + b[2] * v[2]);
                } else {
#pragma unroll
                    for (int a = 0; a < 3; ++a) g[a] += amp[c] * b[a];
                }
            }
            if constexpr (F) spin_squares(v, mm);
#pragma unroll
            for (int c = 0; c < S::kQ; ++c) {
                const Real* b = row + S::tensor(c);
                if constexpr (F) {
                    Real t = 0;
#pragma unroll
                    for (int k = 0; k < 6; ++k) t += b[k] * mm[k];
                    along += damp[S::kW0 + c] * t;
                } else {
                    const Real w = amp[S::kW0 + c];
                    g[0] += w * (Real(2) * b[0] * v[0] + b[5] * v[1] + b[4] * v[2]);
                    g[1] += w * (b[5] * v[0] + Real(2) * b[1] * v[1] + b[3] * v[2]);
                    g[2] += w * (b[4] * v[0] + b[3] * v[1] + Real(2) * b[2] * v[2]);
                }
            }
        }
        if (re < cut[2]) {
            Real amp[S::kW], damp[S::kW];
            spin_amplitudes<K, S::kW, F>(s.angular + pair * K * S::kW, re, cut + 2, amp, damp);
            harmonics_t<S::kL, F>(u[0], u[1], u[2], [&](int y, Real value, Real dx, Real dy,
                                                         Real dz) {
                if (y == 0) return;
                if constexpr (F) {
                    Real b = 0, d = 0;
#pragma unroll
                    for (int c = 0; c < S::kW; ++c) {
                        const Real* x = row + S::angular(y, c);
                        const Real t = x[0] * v[0] + x[1] * v[1] + x[2] * v[2];
                        b += amp[c] * t;
                        d += damp[c] * t;
                    }
                    along += d * value;
                    g[0] += b * dx;
                    g[1] += b * dy;
                    g[2] += b * dz;
                } else {
#pragma unroll
                    for (int a = 0; a < 3; ++a) {
                        Real t = 0;
#pragma unroll
                        for (int c = 0; c < S::kW; ++c) t += amp[c] * row[S::angular(y, c) + a];
                        g[a] += value * t;
                    }
                }
            });
        }
        if constexpr (F) {
            const Real ud = g[0] * u[0] + g[1] * u[1] + g[2] * u[2];
#pragma unroll
            for (int a = 0; a < 3; ++a) {
                g[a] = (g[a] - ud * u[a]) * inverse + along * dq * u[a];
                own[a] += static_cast<double>(g[a]);
            }
        }
        if (back >= 0) {
            Real4<Real> t;
            t.x = g[0];
            t.y = g[1];
            t.z = g[2];
            t.w = 0;
            s.t[back] = t;
        }
    }
    if constexpr (F) {
#pragma unroll
        for (int offset = kGroup / 2; offset > 0; offset /= 2) {
#pragma unroll
            for (int a = 0; a < 3; ++a) own[a] += MDAPY_SHUFFLE_DOWN(own[a], offset);
        }
        if (here && lane == 0) {
            for (int a = 0; a < 3; ++a) s.f[a * n + i] = own[a];
        }
    }
}

// The terms of the moments added to the force of each atom and, if any, to
// its virial; row as in mirap_forces.
template <class Real>
__global__ void mirap_spin_forces(std::int64_t n, Magnetic<Real> s, double* forces,
                                  double* virials, int row) {
    const std::int64_t i = atom_index();
    if (i >= n) return;
    double force[3] = {s.f[i], s.f[n + i], s.f[2 * n + i]};
    double w[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    const int count = s.count[i];
    for (int q = 0; q < count; ++q) {
        const std::int64_t at = static_cast<std::int64_t>(q) * n + i;
        const Real4<Real> t = s.t[at];
        const double tji[3] = {static_cast<double>(t.x), static_cast<double>(t.y),
                               static_cast<double>(t.z)};
        for (int a = 0; a < 3; ++a) force[a] -= tji[a];
        if (virials != nullptr && row < 0) {
            const Real4<Real> e = s.pairs[at];
            const double v[3] = {static_cast<double>(e.x), static_cast<double>(e.y),
                                 static_cast<double>(e.z)};
            for (int k = 0; k < 9; ++k) w[k] += v[k / 3] * tji[k % 3];
        }
    }
    if (row >= 0) {
        for (int b = 0; b < 3; ++b) virials[(3 * row + b) * n + i] -= force[b];
        return;
    }
    for (int a = 0; a < 3; ++a) forces[3 * i + a] += force[a];
    if (virials != nullptr) {
        for (int k = 0; k < 9; ++k) virials[k * n + i] += w[k];
    }
}

// The field -dE / dm on the moment of each atom, 0 for one whose moment has
// no rate.
template <class Real>
__global__ void mirap_spin_fields(std::int64_t n, Magnetic<Real> s, const double* rates,
                                  double* fields) {
    const std::int64_t i = atom_index();
    if (i >= n) return;
    double sum[3] = {0.0, 0.0, 0.0};
    if (rates[i] != 0.0) {
        for (int a = 0; a < 3; ++a) sum[a] = static_cast<double>(s.own[a * n + i]);
        const int count = s.count[i];
        for (int q = 0; q < count; ++q) {
            const Real4<Real> t = s.t[static_cast<std::int64_t>(q) * n + i];
            sum[0] += static_cast<double>(t.x);
            sum[1] += static_cast<double>(t.y);
            sum[2] += static_cast<double>(t.z);
        }
    }
    for (int a = 0; a < 3; ++a) fields[3 * i + a] = -sum[a];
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

// Device copies of the model's tables, packed into one buffer of numbers and
// one of indices, and the pointers of the views into them.
template <class Real>
class Packed {
public:
    // values at target; with align, at a multiple of align numbers
    void add(const Real** target, const std::vector<double>& values, std::size_t align = 1) {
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

// The team readout of a program on the device (Team), when it fits: its
// shape (kTeamShapes) and the shared memory of a block of its kernels.
template <class Real>
struct TeamReadout {
    bool ok = false;
    int shape = 0;
    Team<Real> view{};
    std::size_t forward_bytes = 0, backward_bytes = 0;
    Buffer<int> ints;
    Buffer<int2> segs;
    Buffer<int4> entries;
    Buffer<Real> coefficients;
};

// A product c a b d of three rows of a team's values.
struct TeamTerm {
    int a, b, d;
    double c;
};

// The entry of a product c a b d of three rows: their places in bytes (the
// coefficient in float; in double it is apart).
template <class Real>
int4 team_entry(int a, int b, int d, double c) {
    constexpr int row = kLanes * static_cast<int>(sizeof(Real));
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
template <class Real>
void team_readout(const MirapProgram& p, bool local, std::size_t shared, std::size_t most,
                  TeamReadout<Real>& out) {
    constexpr int W = kTeamWarps;
    out.ok = false;
    int wide = 0;
    for (int l = 1; l <= p.l_max; ++l) {
        if (p.mixed_offset[l] != p.angular_offset[l]) return;
        wide = std::max(wide, p.widths[l]);
    }
    const int z = p.z_size, one = z + p.inter_size, rows = one + 1;
    int shape = 0;
    while (shape < kTeamShapes &&
           (W * kTeamShapeSlots[shape] < one || kTeamShapeWidth[shape] < wide)) {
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
    const std::size_t row_bytes = kLanes * sizeof(Real), stream = team_stream_bytes<Real>();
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
                    fwd.push_back(team_entry<Real>(t.a, t.b, t.d, t.c));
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
        placed.push_back({phase, slot_of[target], team_entry<Real>(row, o1, o2, c), c});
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
    out.forward_bytes = stream + rows * row_bytes;
    out.backward_bytes = stream + (rows + stage) * row_bytes;
    out.ok = true;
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

// The K of the kernels over pairs (with_pair_bounds) for basis radial
// functions.
constexpr int pair_basis(bool plain, int basis) { return plain && basis <= 9 ? 9 : kMaxBasis; }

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
    explicit Mirap(MirapModel model)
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
        describe(local_, t.p, packed_);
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
        const auto inverses = [](std::vector<double> v) {
            for (double& c : v) c = 1.0 / c;
            return v;
        };
        packed_.add(&t.irc_radial, inverses(m.rc_radial_pair));
        packed_.add(&t.irc_angular, inverses(m.rc_angular_pair));
        const auto same = [](const std::vector<double>& v) {
            return std::all_of(v.begin(), v.end(), [&](double c) { return c == v[0]; });
        };
        t.uniform = same(m.rc_radial_pair) && same(m.rc_angular_pair);
        t.cut[0] = static_cast<Real>(m.rc_radial_pair[0]);
        t.cut[1] = static_cast<Real>(1.0 / m.rc_radial_pair[0]);
        t.cut[2] = static_cast<Real>(m.rc_angular_pair[0]);
        t.cut[3] = static_cast<Real>(1.0 / m.rc_angular_pair[0]);
        packed_.add(&t.coef_radial, m.coef_radial);
        angular_table(m, t);
        angular_rows(m, t);
        packed_.add(&t.q_mean, m.q_mean);
        packed_.add(&t.q_inv_std, m.q_inv_std);
        packed_.add(&t.w_out, m.w_out);
        e_ref_.upload(m.e_ref.data(), m.e_ref.size());
        t.e_ref = e_ref_.data();
        packed_.add(&t.linear, m.linear);
        packed_.add(&t.zbl, m.zbl);
        packed_.add(&t.takeover, m.takeover);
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
            s.inverse_cutoff = static_cast<Real>(1.0 / source.cutoff);
            s.basis = source.basis;
            s.channels = source.channels;
            s.raw = source.raw;
            s.hidden = source.hidden;
            s.features = source.features;
            s.inputs = source.inputs;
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
        moment_tables();
        packed_.upload();
        layers_ = std::make_unique<LayerBuffers[]>(m.messages.size());
        plan_teams();
        plan_generated();
    }

    double cutoff() const override { return cutoff_; }
    int species() const override { return model_.types; }

    // An atom of more pairs than its places, recorded by mirap_descriptor,
    // which wrote the places it has and none past them.
    void check() override {
        if (sized_serial_ == 0) return;
        int over[2] = {0, 0};
        over_.download(over, 2);
        int moments = 0;
        if (magnetic()) spin_over_.download(&moments, 1);
        if (over[0] > 0 || over[1] > 0 || moments > 0) {
            over_.zero();
            if (magnetic()) spin_over_.zero();
            // The geometry kept lacks those pairs: the next call places it anew.
            placed_serial_ = 0;
            still_fit_ = false;
            throw std::logic_error(
                "MIRAP on the device: an atom had more pairs within the cutoffs than the skin "
                "of the neighbor list allows, the list kept after the atoms moved past it; the "
                "forces since its last build are wrong");
        }
    }

    bool magnetic() const override { return model_.spin.features > 0; }

    void compute(Atoms& atoms, Neighbors& neighbors, const Box& box, bool energy, bool virial,
                 bool atomic) override {
        (void)atomic;  // the virial of each atom is that of the processor
        Atoms::Impl& a = atoms.impl();
        Neighbors::Impl& l = neighbors.impl();
        fits(a, l);
        // on many processes the atoms of the process and the ghosts, computed
        // whole as one system (simulation/_domain.py, _mirap_reach); the
        // energies and virials are summed over the atoms of the process
        const MirapModel& m = model_;
        const std::int64_t n = a.n;
        if (virial) a.virials.resize(9 * static_cast<std::size_t>(n));
        if (n == 0) {
            a.has_energies = energy;
            a.has_virials = virial;
            return;
        }
        const Lists list = lists(a, l, box);
        size(l, list);
        std::vector<Layer<Real>> views(m.messages.size());
        const Run<Real> r = buffers(a, l, views);
        const std::int64_t pitch = r.pitch;
        const auto upitch = static_cast<std::size_t>(pitch);
        const bool centroid = virial && m.messages.size() == 1;
        if (centroid) directions_.resize(upitch * 3 * m.messages[0].features);
        inputs(r, a, l, box, list, views);
        double* energies = energy ? a.energies.data() : nullptr;
        fit(r, energies);
        for (std::size_t k = views.size(); k-- > 0;) {
            message_backward(r, k, views[k], k + 1 < views.size(),
                             centroid ? directions_.data() : nullptr);
        }
        double* virials = virial ? a.virials.data() : nullptr;
        local_backward(r, r.input_bar, list, a.forces.data(), virials, energies, -1);
        if (centroid) {
            // E_i depends on h_j, h_j on the pairs (j, k): with g^a_j =
            // sum_i (x_i - x_j)^a dE_i / dh_j and Phi^a = sum_j g^a_j . h_j,
            // the virial of each atom k gains -F^a_k, F^a = -dPhi^a / dx, in
            // row a; input_bar, done with, holds dPhi^a / d input
            const Message<Real>& s = messages_[0];
            for (int row = 0; row < 3; ++row) {
                feature_backward(r, s, views[0], directions_.data() + row * s.features * pitch,
                                 false);
                if (m.net_inputs > s.inputs) {
                    MDAPY_CUDA(cudaMemset(input_bar_.data() + s.inputs * pitch, 0,
                                          (m.net_inputs - s.inputs) * upitch * sizeof(Real)));
                }
                local_backward(r, input_bar_.data(), list, nullptr, virials, nullptr, row);
            }
        }
        a.has_energies = energy;
        a.has_virials = virial;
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
        const Lists list = lists(a, l, box);
        size(l, list);
        std::vector<Layer<Real>> views(model_.messages.size());
        const Run<Real> r = buffers(a, l, views);
        inputs(r, a, l, box, list, views);
        if (views.empty() && model_.layers > 1) {
            fit_moments(r);
        } else {
            fit(r, nullptr);
        }
        for (std::size_t k = views.size(); k-- > 0;) {
            message_backward(r, k, views[k], k + 1 < views.size(), nullptr);
        }
        with_moments([&](auto shape, auto basis) {
            using S = decltype(shape);
            const Magnetic<Real>& s = magnetic_;
            mirap_spin_readout_backward<Real, S><<<blocks(r.n), kBlock>>>(r, tables_, s,
                                                                         r.input_bar, false);
            MDAPY_LAUNCHED();
            mirap_spin_pairs<Real, S, decltype(basis)::value, false><<<groups(r.n), kBlock>>>(
                r, tables_, s);
            MDAPY_LAUNCHED();
        });
        mirap_spin_fields<Real><<<blocks(r.n), kBlock>>>(r.n, magnetic_, a.spin_rates.data(),
                                                         a.spin_fields.data());
        MDAPY_LAUNCHED();
    }

private:
    struct LayerBuffers {
        Buffer<Real> z1, h, raw, bar, hbar, zb;
    };

    MirapModel model_;
    MirapProgram local_;  // geometric(model_)
    double cutoff_ = 0.0;
    Real message_cutoff_ = 0;
    int cap_ = 1, capm_ = 1;           // the places of the pairs of an atom
    std::uint64_t sized_serial_ = 0;   // the build of the list they are for
    Layout layout_{};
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
#endif

    // Whether the list and, of a magnetic model, the moments are there.
    void fits(const Atoms::Impl& a, const Neighbors::Impl& l) const {
        if (l.n != a.n || l.builds == 0 || l.cutoff + 1e-12 < cutoff_) {
            throw std::logic_error("the neighbor list does not fit the atoms or the cutoff");
        }
        if (!magnetic()) return;
        if (a.owned > 0) {
            throw std::logic_error("a magnetic MIRAP model runs on one process");
        }
        if (a.spins.size() != static_cast<std::size_t>(3 * a.n)) {
            throw std::logic_error("a magnetic MIRAP model needs the moments of the atoms");
        }
    }

    static Lists lists(Atoms::Impl& a, Neighbors::Impl& l, const Box& box) {
        return {l.local<double>(a, box), l.steps<double>(box), l.indices.data(), l.counts.data(),
                l.reversed()};
    }

    static unsigned groups(std::int64_t n) {
        constexpr int kAtoms = kBlock / kGroup;
        return static_cast<unsigned>((n + kAtoms - 1) / kAtoms);
    }

    // The buffers of a computation (after size), and those of the message
    // layers into views.
    Run<Real> buffers(Atoms::Impl& a, Neighbors::Impl& l, std::vector<Layer<Real>>& views) {
        const MirapModel& m = model_;
        const std::int64_t n = a.n;
        const auto un = static_cast<std::size_t>(n);
        const auto planes = static_cast<std::size_t>(l.most) * un;
        const bool messages = !m.messages.empty();
        angular_.resize(static_cast<std::size_t>(cap_) * un);
        na_.resize(un);
        rj_.resize(static_cast<std::size_t>(cap_) * un);
        where_.resize(planes);
        tb_.resize(static_cast<std::size_t>(cap_) * un);
        fa_.resize(3 * un);
        forced_.resize(static_cast<std::size_t>((l.most + 31) / 32) * un);
        if (threads_) work_.resize(un * layout_.stride);
        raw_.resize(un * (m.angular_size + 2 + m.types * m.basis));
        abar_.resize(un * (m.angular_size + 1));
        radj_.resize(un * m.types * radj_pitch(m.basis));
        const std::int64_t pitch = product_pitch(n);
        const auto upitch = static_cast<std::size_t>(pitch);
        input_.resize(upitch * m.net_inputs);
        input_bar_.resize(upitch * m.net_inputs);
        Run<Real> r{};
        r.n = n;
        r.pitch = pitch;
        r.species = a.species.data();
        r.cap = cap_;
        r.angular = angular_.data();
        r.na = na_.data();
        r.rj = rj_.data();
        r.tb = tb_.data();
        r.where = where_.data();
        r.fa = fa_.data();
        r.forced = forced_.data();
        r.raw = raw_.data();
        r.abar = abar_.data();
        r.radj = radj_.data();
        r.input = input_.data();
        r.input_bar = input_bar_.data();
        r.work = threads_ ? work_.data() : nullptr;
        r.layout = layout_;
        if (messages) {
            // the pairs of the message layers those of the angular ones where
            // the cutoffs are (the same tests in mirap_descriptor and mirap_count)
            r.shared = plain() && message_cutoff_ == tables_.cut[2] && capm_ == cap_;
            if (!r.shared) {
                mpairs_.resize(static_cast<std::size_t>(capm_) * un);
                mrj_.resize(static_cast<std::size_t>(capm_) * un);
                mwhere_.resize(planes);
            }
            nm_.resize(un);
            tmb_.resize(static_cast<std::size_t>(capm_) * un);
            fm_.resize(3 * un);
            r.mcut = message_cutoff_;
            r.capm = capm_;
            r.mpairs = r.shared ? angular_.data() : mpairs_.data();
            r.mrj = r.shared ? rj_.data() : mrj_.data();
            r.nm = nm_.data();
            r.mwhere = r.shared ? where_.data() : mwhere_.data();
            r.tmb = tmb_.data();
            r.fm = fm_.data();
        }
        for (std::size_t k = 0; k < m.messages.size(); ++k) {
            const MirapMessage& s = m.messages[k];
            const auto n1 = static_cast<std::size_t>(s.hidden > 0 ? s.hidden : s.features);
            LayerBuffers& b = layers_[k];
            b.z1.resize(upitch * n1);
            b.h.resize(un * s.features);
            b.raw.resize(un * (s.raw + 1));
            b.bar.resize(un * (s.raw + 1));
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
        const MirapModel& m = model_;
        const std::int64_t n = r.n;
        const unsigned g = blocks(n);
        const Tables<Real>& t = tables_;
        const bool still = magnetic() && placed_serial_ == l.serial &&
                           placed_version_ == a.version &&
                           std::memcmp(&placed_box_, &box, sizeof(Box)) == 0;
        if (!still) {
            placed_serial_ = 0;
            still_fit_ = false;
            with_pair_bounds(plain(), m.l_max, m.basis, [&](auto degree, auto basis, auto plain) {
                const auto launch = [&](auto staged) {
                    mirap_descriptor<Real, decltype(degree)::value, decltype(basis)::value,
                                     decltype(plain)::value, decltype(staged)::value>
                        <<<g, kBlock, staged_bytes()>>>(r, t, list, over_.data());
                };
                if (t.cang_staged) launch(std::true_type{});
                if (!t.cang_staged) launch(std::false_type{});
                MDAPY_LAUNCHED();
            });
            local_readout(r);
        }
        if (magnetic()) {
            const Magnetic<Real>& s = magnetic_;
            if (!still) {
                mirap_spin_pack<Real><<<g, kBlock>>>(n, s, t.types, list, spin_over_.data());
                MDAPY_LAUNCHED();
                mirap_spin_link<Real><<<g, kBlock>>>(n, s);
                MDAPY_LAUNCHED();
                placed_serial_ = l.serial;
                placed_version_ = a.version;
                std::memcpy(&placed_box_, &box, sizeof(Box));
            }
            mirap_moments<Real><<<g, kBlock>>>(n, a.spins.data(), a.spin_sizes.data(), s.moments);
            MDAPY_LAUNCHED();
            with_moments([&](auto shape, auto basis) {
                using S = decltype(shape);
                mirap_spin_sums<Real, S, decltype(basis)::value><<<groups(n), kBlock>>>(r, t, s);
                MDAPY_LAUNCHED();
                mirap_spin_readout<Real, S><<<g, kBlock>>>(r, t, s);
                MDAPY_LAUNCHED();
            });
        }
        for (std::size_t k = 0; k < views.size(); ++k) message_forward(r, k, views[k]);
    }

    // The bounds of the kernels of the moments for f as a SpinShape and the
    // radial functions.
    template <class F>
    void with_moments(F&& f) const {
        if (within<SpinTier>() && model_.basis <= 9) {
            f(SpinTier{}, std::integral_constant<int, 9>{});
        } else {
            f(SpinWide{}, std::integral_constant<int, kMaxBasis>{});
        }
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
        }
#endif
    }

#if defined(MDAPY_MIRAP_READOUTS)
    // The buffers of a generated readout of r (mixed precision).
    mirap_readouts::Args readout_args(const Run<Real>& r) const {
        mirap_readouts::Args a;
        a.n = r.n;
        a.pitch = r.pitch;
        a.species = r.species;
        a.types = tables_.types;
        return a;
    }
#endif

    // The team readouts that fit in the shared memory of a block of the
    // device; none on HIP.
    void plan_teams() {
        const std::size_t count = 1 + model_.messages.size();
        teams_ = std::make_unique<TeamReadout<Real>[]>(count);
#if !defined(MDAPY_GPU_HIP)
        int device = 0, optin = 0, sm = 0, reserved = 0;
        MDAPY_CUDA(cudaGetDevice(&device));
        MDAPY_CUDA(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
        MDAPY_CUDA(
            cudaDeviceGetAttribute(&sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, device));
        MDAPY_CUDA(
            cudaDeviceGetAttribute(&reserved, cudaDevAttrReservedSharedMemoryPerBlock, device));
        const auto most = static_cast<std::size_t>(optin);
        const auto shared = static_cast<std::size_t>(std::max(sm / 2 - reserved, 0));
        team_readout<Real>(local_, true, shared, most, teams_[0]);
        for (std::size_t k = 0; k < model_.messages.size(); ++k) {
            team_readout<Real>(model_.messages[k].readout, false, shared, most, teams_[1 + k]);
        }
        // the shared memory of each kernel: the most of the readouts it runs
        std::map<const void*, std::size_t> bytes;
        const auto need = [&](const void* kernel, std::size_t size) {
            std::size_t& b = bytes[kernel];
            b = std::max(b, size);
        };
        for (std::size_t k = 0; k < count; ++k) {
            const TeamReadout<Real>& t = teams_[k];
            if (!t.ok) continue;
            with_team_shape(t.shape, [&](auto shape) {
                using Shape = decltype(shape);
                if (k == 0) {
                    need(reinterpret_cast<const void*>(mirap_team_readout<Real, Shape::width>),
                         t.forward_bytes);
                    need(reinterpret_cast<const void*>(mirap_team_readout_backward<Real, Shape>),
                         t.backward_bytes);
                } else {
                    need(reinterpret_cast<const void*>(
                             mirap_team_message_readout<Real, Shape::width>),
                         t.forward_bytes);
                    need(reinterpret_cast<const void*>(
                             mirap_team_message_readout_backward<Real, Shape>),
                         t.backward_bytes);
                }
            });
        }
        for (const auto& [kernel, size] : bytes) {
            MDAPY_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(size)));
        }
#endif
        threads_ = false;
        for (std::size_t k = 0; k < count; ++k) threads_ = threads_ || !teams_[k].ok;
    }

    // The shared memory of a block for the stage of the angular coefficients.
    std::size_t staged_bytes() const {
        return tables_.cang_staged ? tables_.cang_size * sizeof(Real) : 0;
    }

    // Whether the model is plain: uniform cutoffs and no takeover (see
    // radial_cutoff).
    bool plain() const { return tables_.uniform && tables_.takeover == nullptr; }

    // Whether mirap_message_pairs of a message layer reads the features and
    // the rows of bar a piece of 16 bytes at a time: the rows of the features
    // and each row of bar of whole pieces, the channels within the features.
    static bool pieces(const Message<Real>& s) {
        constexpr int kQ = static_cast<int>(16 / sizeof(Real));
        bool whole = s.features % kQ == 0 && s.channels <= s.features && s.p.widths[0] % kQ == 0;
        for (int l = 1; l <= s.p.l_max; ++l) whole = whole && s.p.widths[l] % kQ == 0;
        return whole;
    }

    // The padded table of the angular coefficients (Tables::cang).
    void angular_table(const MirapModel& m, Tables<Real>& t) {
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
        packed_.add(&t.cang, table, q);
        t.cang_pitch = pitch;
        t.cang_stride = stride;
        t.cang_size = types * types * stride;
        t.cang_staged = t.cang_size * sizeof(Real) <= kAngularStageBytes;
    }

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

    static unsigned teams_of(std::int64_t n) {
        return static_cast<unsigned>((n + kLanes - 1) / kLanes);
    }

    // The readout of the local descriptor into the input.
    void local_readout(const Run<Real>& r) {
#if defined(MDAPY_MIRAP_READOUTS)
        if constexpr (std::is_same_v<Real, float>) {
            if (generated_[0] != nullptr) {
                mirap_readouts::Args a = readout_args(r);
                a.raw = r.raw;
                a.coef_radial = tables_.coef_radial;
                a.input = r.input;
                generated_[0]->forward(a, generated_constants_[0].data());
                MDAPY_LAUNCHED();
                return;
            }
        }
#endif
#if !defined(MDAPY_GPU_HIP)
        const TeamReadout<Real>& t = teams_[0];
        if (t.ok) {
            with_team_shape(t.shape, [&](auto shape) {
                mirap_team_readout<Real, decltype(shape)::width>
                    <<<teams_of(r.n), kTeamThreads, t.forward_bytes>>>(r, tables_, t.view);
            });
            MDAPY_LAUNCHED();
            return;
        }
#endif
        mirap_readout<Real><<<blocks(r.n), kBlock>>>(r, tables_);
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
        if (magnetic()) {
            most_.zero();
            mirap_spin_count<Real><<<blocks(l.n), kBlock>>>(l.n, magnetic_, tables_.types, list,
                                                            static_cast<Real>(l.skin + 1e-4),
                                                            most_.data());
            MDAPY_LAUNCHED();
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

    // Message layer k forwards: its feature net, h of each atom from its
    // input, then the moments and their readout into the input.
    void message_forward(const Run<Real>& r, std::size_t k, const Layer<Real>& v) {
        const Message<Real>& s = messages_[k];
        const std::int64_t n = r.n, pitch = r.pitch;
        if (s.hidden > 0) {
            product(n, pitch, s.hidden, s.inputs, r.input, s.w1, Unchanged{},
                    AddBias<Real>{v.z1, s.b1, r.species, pitch, s.hidden, true});
            product(n, pitch, s.features, s.hidden, v.z1, s.w2, Activated{},
                    ToRows<Real>{v.h, nullptr, r.species, s.features});
        } else {
            product(n, pitch, s.features, s.inputs, r.input, s.w1, Unchanged{},
                    ToRows<Real>{v.h, s.b1, r.species, s.features});
        }
        constexpr int kWarps = kBlock / kLanes;
        const auto warps = static_cast<unsigned>((n + kWarps - 1) / kWarps);
        with_message_bounds(model_.messages[k], [&](auto degree, auto basis, auto channels) {
            constexpr int LM = decltype(degree)::value, KB = decltype(basis)::value;
            constexpr int stride = MessageStage<LM, KB>::stride;
            const int chunk = chunk_of<Real>(stride);
            mirap_message_moments<Real, LM, KB, decltype(channels)::value>
                <<<warps, kBlock, stage_bytes<Real>(stride, chunk)>>>(r, tables_, s, v, chunk);
            MDAPY_LAUNCHED();
        });
#if defined(MDAPY_MIRAP_READOUTS)
        if constexpr (std::is_same_v<Real, float>) {
            if (generated_[1 + k] != nullptr) {
                mirap_readouts::Args a = readout_args(r);
                a.raw = v.raw;
                a.input = r.input;
                a.offset = s.offset;
                generated_[1 + k]->forward(a, generated_constants_[1 + k].data());
                MDAPY_LAUNCHED();
                return;
            }
        }
#endif
#if !defined(MDAPY_GPU_HIP)
        const TeamReadout<Real>& t = teams_[1 + k];
        if (t.ok) {
            with_team_shape(t.shape, [&](auto shape) {
                mirap_team_message_readout<Real, decltype(shape)::width>
                    <<<teams_of(n), kTeamThreads, t.forward_bytes>>>(r, s, v, t.view);
            });
            MDAPY_LAUNCHED();
            return;
        }
#endif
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
        bool team = false;
#if defined(MDAPY_MIRAP_READOUTS)
        if constexpr (std::is_same_v<Real, float>) {
            if (generated_[1 + k] != nullptr) {
                mirap_readouts::Args a = readout_args(r);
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
#if !defined(MDAPY_GPU_HIP)
        const TeamReadout<Real>& t = teams_[1 + k];
        if (!team && t.ok) {
            with_team_shape(t.shape, [&](auto shape) {
                mirap_team_message_readout_backward<Real, decltype(shape)>
                    <<<teams_of(n), kTeamThreads, t.backward_bytes>>>(r, s, v, t.view);
            });
            team = true;
        }
#endif
        if (!team) mirap_message_readout_backward<Real><<<blocks(n), kBlock>>>(r, s, v);
        MDAPY_LAUNCHED();
        // the rows of bar of the groups of a warp on other banks: an odd
        // pitch, with pieces a multiple of a piece that is not of 32 banks
        const bool pieces = this->pieces(s);
        constexpr int kQ = static_cast<int>(16 / sizeof(Real));
        int pitch = (s.raw + 1) | 1;
        if (pieces) {
            pitch = (s.raw + 1 + kQ - 1) / kQ * kQ;
            if (pitch * sizeof(Real) % 128 == 0) pitch += kQ;
        }
        const auto row_bytes = static_cast<std::size_t>(pitch) * sizeof(Real);
        const std::size_t room = std::min<std::size_t>(kBlock / kGroup, kStageBytes / row_bytes);
        const int atoms = static_cast<int>(std::max<std::size_t>(1, room));
        const auto groups = static_cast<unsigned>((n + atoms - 1) / atoms);
        // the rows, then the sums of the lanes
        const std::size_t pair_bytes = stage_offset(atoms * row_bytes) +
                                       static_cast<std::size_t>(atoms) * kGroup * 3 * sizeof(double);
        constexpr int kWarps = kBlock / kLanes;
        const auto warps = static_cast<unsigned>((n + kWarps - 1) / kWarps);
        with_message_bounds(model_.messages[k], [&](auto degree, auto basis, auto channels) {
            constexpr int LM = decltype(degree)::value, KB = decltype(basis)::value;
            // a model with a takeover with the widest bounds (see radial_cutoff)
            if (tables_.takeover == nullptr) {
                mirap_message_pairs<Real, LM, KB, true><<<groups, atoms * kGroup, pair_bytes>>>(
                    r, tables_, s, v, pitch, add, pieces);
            } else {
                mirap_message_pairs<Real, kMirapMaxL, kMaxBasis, false>
                    <<<groups, atoms * kGroup, pair_bytes>>>(r, tables_, s, v, pitch, add, pieces);
            }
            MDAPY_LAUNCHED();
            constexpr int stride = MessageStage<LM, KB>::stride;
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
        const std::int64_t n = r.n, pitch = r.pitch;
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
    // forces, virials and ZBL energies of mirap_forces (row as there).
    void local_backward(const Run<Real>& r, Real* bar, const Lists& list, double* forces,
                        double* virials, double* energies, int row) {
        const unsigned g = blocks(r.n);
        bool team = false;
#if defined(MDAPY_MIRAP_READOUTS)
        if constexpr (std::is_same_v<Real, float>) {
            if (generated_[0] != nullptr) {
                mirap_readouts::Args a = readout_args(r);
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
#if !defined(MDAPY_GPU_HIP)
        const TeamReadout<Real>& t = teams_[0];
        if (!team && t.ok) {
            with_team_shape(t.shape, [&](auto shape) {
                mirap_team_readout_backward<Real, decltype(shape)>
                    <<<teams_of(r.n), kTeamThreads, t.backward_bytes>>>(r, tables_, t.view, bar);
            });
            team = true;
        }
#endif
        if (!team) mirap_readout_backward<Real><<<g, kBlock>>>(r, tables_, bar);
        MDAPY_LAUNCHED();
        if (magnetic()) {
            with_moments([&](auto shape, auto) {
                mirap_spin_readout_backward<Real, decltype(shape)><<<g, kBlock>>>(
                    r, tables_, magnetic_, bar, true);
            });
            MDAPY_LAUNCHED();
        }
        constexpr int kAtoms = kBlock / kGroup;
        const int pitch = tables_.xb_pitch;  // (the padded rows, Tables::xb_dest)
        const auto groups = static_cast<unsigned>((r.n + kAtoms - 1) / kAtoms);
        const std::size_t shared =
            stage_offset(static_cast<std::size_t>(kAtoms) * pitch * sizeof(Real)) + staged_bytes();
        const bool zbl = tables_.zbl != nullptr && row < 0;
        with_pair_bounds(plain(), model_.l_max, model_.basis, [&](auto degree, auto basis, auto plain) {
            constexpr int L = decltype(degree)::value, K = decltype(basis)::value;
            constexpr bool PL = decltype(plain)::value;
            const auto launch = [&](auto kernel) {
                kernel<<<groups, kBlock, shared>>>(r, tables_, energies, pitch, zbl);
            };
            if (tables_.cang_staged) launch(mirap_angular<Real, L, K, PL, true>);
            if (!tables_.cang_staged) launch(mirap_angular<Real, L, K, PL, false>);
            MDAPY_LAUNCHED();
        });
        const bool messages = r.tmb != nullptr, vectors = virials != nullptr && row < 0;
        // the degree is not the forces' (one kernel for each K and PL)
        with_pair_bounds(plain(), model_.l_max, model_.basis, [&](auto, auto basis, auto plain) {
            constexpr int K = decltype(basis)::value;
            constexpr bool PL = decltype(plain)::value;
            const auto launch = [&](auto kernel) {
                kernel<<<g, kBlock>>>(r, tables_, list, forces, virials, row);
            };
            if (messages && vectors) launch(mirap_forces<Real, K, true, true, PL>);
            if (messages && !vectors) launch(mirap_forces<Real, K, true, false, PL>);
            if (!messages && vectors) launch(mirap_forces<Real, K, false, true, PL>);
            if (!messages && !vectors) launch(mirap_forces<Real, K, false, false, PL>);
            MDAPY_LAUNCHED();
        });
        if (magnetic()) {
            with_moments([&](auto shape, auto basis) {
                mirap_spin_pairs<Real, decltype(shape), decltype(basis)::value, true>
                    <<<this->groups(r.n), kBlock>>>(r, tables_, magnetic_);
            });
            MDAPY_LAUNCHED();
            mirap_spin_forces<Real><<<g, kBlock>>>(r.n, magnetic_, forces, virials, row);
            MDAPY_LAUNCHED();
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

    // The fitting net: z of each layer, (width, n), then dE / dz in its place;
    // the energies of the atoms and dE / d input into input_bar.
    void fit(const Run<Real>& r, double* energies) {
        const MirapModel& m = model_;
        const Tables<Real>& t = tables_;
        const std::int64_t n = r.n, pitch = r.pitch;
        std::size_t size = 0;
        for (int k = 0; k < m.layers; ++k) size += static_cast<std::size_t>(m.neurons[k]);
        fit_.resize(static_cast<std::size_t>(pitch) * size);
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
    Buffer<Real> work_, raw_, abar_, radj_, input_, input_bar_, directions_, fit_;
    // the message layers'
    Buffer<Real4<Real>> mpairs_, tmb_;
    Buffer<std::int32_t> mrj_, nm_;
    Buffer<std::int16_t> mwhere_;
    Buffer<double> fm_;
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

std::unique_ptr<Potential> make_mirap(const calculators::MirapModel& model, Precision precision) {
    if (precision == Precision::Mixed) {
        return std::make_unique<Mirap<float>>(model);
    }
    return std::make_unique<Mirap<double>>(model);
}

std::vector<std::string> mirap_generated_readouts(const calculators::MirapModel& model) {
    std::vector<std::string> names;
#if defined(MDAPY_MIRAP_READOUTS)
    if (!generated_launch()) return names;
    for (const mirap_readouts::Readout* g : generated_readouts(model)) {
        names.emplace_back(g != nullptr ? g->name : "");
    }
#else
    (void)model;
#endif
    return names;
}

}  // namespace mdapy::cuda
