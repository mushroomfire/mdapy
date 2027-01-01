// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// What the translation units of MIRAP on the device share (cuda/mirap.cu, which
// says what the passes are, and cuda/mirap_{double,descriptor,forces,message,spin}.cu):
// the types and constants, the helpers that more than one of them uses, and
// the host functions that launch the kernels of the units for the class of
// mirap.cu. The types are in mdapy::cuda::mirap_detail; the helpers, as those
// of mirap_terms.cuh, are of internal linkage: each unit has its own. No
// kernels.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>

#include "calculators/mirap.h"
#include "cuda/atoms.cuh"
#include "cuda/mirap_terms.cuh"
#include "cuda/neighbors.cuh"

namespace mdapy::cuda {

namespace mirap_detail {

using calculators::MirapMessage;
using calculators::MirapSpin;

// The channels of a message layer at most.
constexpr int kMaxChannels = 4 * kLanes;
// The species of neighbors whose radial sums a pass of the descriptor holds.
constexpr int kTypeBlock = 4;
// The lanes of an atom in the angular derivatives.
constexpr int kGroup = 16;
static_assert(kLanes % kGroup == 0 && kBlock % kLanes == 0, "groups within warps");
// Those of an atom in the pairs of a message layer where the atoms are few for
// the device (few): blocks of fewer atoms, enough of them for it.
constexpr int kManyLanes = 64;
static_assert(kBlock % kManyLanes == 0, "groups within blocks");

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

// The places of the work rows of an atom.
struct Layout {
    int a0, a0b, x, xb, z, zb, inter, ib, out;
    int stride;
};

// The numbers of a row of radj: basis + 1, rounded up to read in pieces of
// 16 bytes.
__host__ __device__ constexpr int radj_pitch(int basis) {
    return (basis + 4) / 4 * 4;
}

// The atoms, their pairs and the buffers of a computation.
template <class Real>
struct Run {
    std::int64_t n;
    std::int64_t m;         // the atoms that have energies, the first; n but for those of a
                            // process whose ghosts are others' to compute (Mirap::thin)
    std::int64_t pitch;     // of input, input_bar and the buffers of the fitting nets: m,
                            // or n with the message layers of XL, rounded up to four
                            // (product_pitch)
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
    Real* raw;              // (local_raw, m): the sums of the local descriptor
    Real* abar;             // (angular_size + 1, m): dE / d (angular sums, sum chi^2 of the angular pairs)
    Real* radj;             // (n, types, radj_pitch(basis)): for the neighbors of each species,
                            // dE / d (sum chi^2 of the radial pairs, their radial sums)
    Real* input;            // (net_inputs, pitch): the input of the fitting net
    Real* input_bar;        // (net_inputs, pitch): dE / d input
    Real* work;             // (layout.stride, m)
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
    // (3, n), or null: the sums over the angular pairs (i, j) and those of the message
    // layers of dE_i / d r_ij at each j, by atomic operations (pull), in place of tb and
    // tmb at the reverses of the pairs: rj and mrj are the neighbors alone, where and
    // mwhere null. With keep tb and tmb hold dE_i / d r_ij at the pairs themselves.
    unsigned long long* pulls;
    bool keep;
    // The most of a number added to pulls and to those of mirap_message_backward
    // (most_added), and where a larger one, or none, is recorded for check.
    Real pull_most, hbar_most;
    int* wild;
};

// Sums by atomic operations are of integers, multiples of a unit, so that they
// do not depend on the order of the additions: those of Run::pulls (eV / A)
// and dE / dh of mirap_message_backward (eV).
constexpr double kPullUnit = 0x1p-28, kHbarUnit = 0x1p-32;

// A sum of at most count numbers no larger than this is below 2^63 units: it is
// at most 2^62 units, and half a unit for the rounding of each number. (That a
// part of the sum passes 2^63 on the way does no harm.)
constexpr double most_added(double unit, int count) { return 0x1p62 * unit / count; }

// The neighbor list.
struct Lists {
    const double4a* x;      // the local positions in double; w: the species
    Images<double> images;  // the steps of the cells
    const std::int32_t* indices;
    const std::int32_t* counts;
    const std::int32_t* reverse;  // (most, n): the place of the reverse of each pair, or null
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

// The bytes of the shared memory of a block before its stage of the angular
// coefficients, rounded up to pieces of 16 bytes.
__host__ __device__ constexpr std::size_t stage_offset(std::size_t bytes) {
    return (bytes + 15) / 16 * 16;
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

#if !defined(MDAPY_GPU_HIP)
// Of mirap_message_moments_packed. A lane over the channels alone would idle through the
// harmonics of the degrees 2 and 3, most of them, half of the time: there the
// lanes go through two pairs at once.
constexpr int kPackedBasis = 10;

// A pair held: chi and the neighbor, the radial functions times chi, the
// harmonics from the first on, the species of the neighbor, and a number for each
// channel of the degrees 2 and 3.
struct PackedPair {
    static constexpr int kPairs = kLanes, kHalf = kLanes / 2;  // pairs held, channels of 2 and 3
    static constexpr int kY = 15, kHalfY = 12;                 // harmonics 1 to 15, 4 to 15
    static constexpr int kAhead = 4;                           // pairs whose features are read at once
    static constexpr int f = 4, y = f + round_four(kPackedBasis), species = y + kY;
    static constexpr int c = species + 1, stride = c + kHalf;
};
#endif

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

// The blocks a processor of the device is to hold at once at least, which bounds
// the registers of a thread (four blocks: 128, three: 168), for the kernels that
// are faster so. On a V100 they are not, where the compiler takes what it likes.
constexpr int resident(int blocks) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return blocks;
#else
    static_cast<void>(blocks);
    return 1;
#endif
}

// The kernels of the units, each launched by its unit: these functions are
// defined there, in single and double precision.

// cuda/mirap_double.cu: the potential in double precision (cuda/mirap_class.cuh)
std::unique_ptr<Potential> make_mirap_double(const calculators::MirapModel& model, int team);

// cuda/mirap_descriptor.cuh
template <class Real>
void launch_count(std::int64_t n, const Tables<Real>& t, const Lists& list, Real margin, Real mcut,
                  int* most);
template <class Real>
void launch_descriptor(const Run<Real>& r, const Tables<Real>& t, const Lists& list, int* over,
                       int l_max, int basis_size);
template <class Real>
void launch_ghosts(const Run<Real>& r, const Tables<Real>& t, const Lists& list, int* over);

// cuda/mirap_forces.cu: mirap_angular, then mirap_forces
template <class Real>
void launch_forces(const Run<Real>& r, const Tables<Real>& t, const Lists& list, double* forces,
                   double* virials, double* energies, int row, int l_max, int basis_size);

// cuda/mirap_message.cu
template <class Real>
void launch_message_moments(const Run<Real>& r, const Tables<Real>& t, const Message<Real>& s,
                            const Layer<Real>& v, const calculators::MirapMessage& source);
template <class Real>
void launch_message_readout(const Run<Real>& r, const Message<Real>& s, const Layer<Real>& v);
template <class Real>
void launch_message_readout_backward(const Run<Real>& r, const Message<Real>& s,
                                     const Layer<Real>& v);
template <class Real>
void launch_message_slopes(const Run<Real>& r, const Tables<Real>& t, const Message<Real>& s,
                           const Layer<Real>& v, const calculators::MirapMessage& source, bool add,
                           Real* directions, Buffer<unsigned long long>& hbar_parts);

// cuda/mirap_spin.cu; tier: the bounds SpinTier serve the model, else SpinWide
template <class Real>
void launch_spin_count(std::int64_t n, const Magnetic<Real>& s, int types, const Lists& list,
                       Real margin, int* most);
template <class Real>
void launch_spin_place(std::int64_t n, const Magnetic<Real>& s, int types, const Lists& list,
                       int* over);
template <class Real>
void launch_moments(std::int64_t n, const double* directions, const double* sizes,
                    Real4<Real>* moments);
template <class Real>
void launch_spin_inputs(const Run<Real>& r, const Tables<Real>& t, const Magnetic<Real>& s,
                        bool tier);
template <class Real>
void launch_spin_readout_backward(const Run<Real>& r, const Tables<Real>& t,
                                  const Magnetic<Real>& s, const Real* bar, bool geometry,
                                  bool tier);
// with forces the derivatives by the vectors of the pairs, else by the moments
template <class Real>
void launch_spin_pairs(const Run<Real>& r, const Tables<Real>& t, const Magnetic<Real>& s,
                       bool forces, bool tier);
template <class Real>
void launch_spin_forces(std::int64_t n, const Magnetic<Real>& s, double* forces, double* virials,
                        int row);
template <class Real>
void launch_spin_fields(std::int64_t n, const Magnetic<Real>& s, const double* rates,
                        double* fields);

}  // namespace mirap_detail

namespace {

using namespace mirap_detail;

// dE_i / d r_ij to the sums of j in Run::pulls.
template <class Real>
__device__ __forceinline__ void pull(const Run<Real>& r, std::int32_t j, const Real4<Real>& t) {
    const Real parts[3] = {t.x, t.y, t.z};
    bool within = true;
#pragma unroll
    for (int d = 0; d < 3; ++d) {
        within = within && fabs(parts[d]) <= r.pull_most;  // false for no number
        const long long value = llrint(parts[d] * static_cast<Real>(1.0 / kPullUnit));
        atomicAdd(r.pulls + 3 * static_cast<std::int64_t>(j) + d,
                  static_cast<unsigned long long>(value));
    }
    if (!within) atomicExch(r.wild, 1);
}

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
// of the reverses only with backs and where the list has them (0 otherwise).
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
        : list(l), n(atoms), i(atom), count(pairs), backs(with_backs && l.reverse != nullptr) {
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

template <class Real>
__device__ inline Real silu_slope(Real z) {
    const Real s = Real(1) / (Real(1) + exp(-z));
    return s * (Real(1) + z * (Real(1) - s));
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

#if !defined(MDAPY_GPU_HIP)
template <class Real>
bool packs(const Message<Real>& s) {
    bool fits = s.basis <= kPackedBasis && s.p.l_max <= 3 && s.p.widths[0] <= 2 * kLanes &&
                s.channels <= 2 * kLanes && s.features <= 2 * kLanes;
    for (int l = 1; l <= s.p.l_max; ++l) {
        fits = fits && s.p.widths[l] <= (l == 1 ? kLanes : PackedPair::kHalf);
    }
    return fits;
}
#endif

// Whether n atoms are few for the device: a thread for each would leave
// most of it idle. (Diamond on a V100: with mirap_descriptor_lanes faster
// up to about 70 atoms a multiprocessor.)
inline bool few(std::int64_t n) {
#if defined(MDAPY_GPU_HIP)
    static_cast<void>(n);
    return false;
#else
    return n <= 64 * static_cast<std::int64_t>(multiprocessors());
#endif
}

// The blocks of n atoms, a group of kGroup lanes each.
inline unsigned groups(std::int64_t n) {
    constexpr int kAtoms = kBlock / kGroup;
    return static_cast<unsigned>((n + kAtoms - 1) / kAtoms);
}

// Whether the model of the tables is plain: uniform cutoffs and no takeover
// (see radial_cutoff).
template <class Real>
bool plain_tables(const Tables<Real>& t) {
    return t.uniform && t.takeover == nullptr;
}

// The shared memory of a block for the stage of the angular coefficients.
template <class Real>
std::size_t staged_bytes(const Tables<Real>& t) {
    return t.cang_staged ? t.cang_size * sizeof(Real) : 0;
}

// The bounds of the kernels of the moments for f as a SpinShape and the
// radial functions.
template <class F>
void with_spin_bounds(bool tier, F&& f) {
    if (tier) {
        f(SpinTier{}, std::integral_constant<int, 9>{});
    } else {
        f(SpinWide{}, std::integral_constant<int, kMaxBasis>{});
    }
}

}  // namespace

}  // namespace mdapy::cuda
