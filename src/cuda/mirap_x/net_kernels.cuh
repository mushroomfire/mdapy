// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The pointwise kernels of the equivariant message layers, between their
// matrix products (maps.cuh) and their edge block (edge_block.cuh): those of
// the edges (net_*) and those of the features of the atoms (node_*). Each
// forward with its reverse. Features: EdgeShape::node.
//
// A bias enters the products as the weights of an input that is one: the
// hidden values of a net are stored with four more, 1 0 0 0 (hidden_pitch).
//
// With Jets the reverse kernels also write what the gradient by the parameters
// needs: the scores of the attention, and of each atom its part, the derivative
// alone, of those by the scales and by the weights of the products.

#pragma once

#include <cstdint>

#include "cuda/mirap_terms.cuh"
#include "cuda/mirap_x/edge_frame.cuh"
#include "cuda/mirap_x/edge_kernels.cuh"
#include "cuda/mirap_x/edge_shape.h"
#include "cuda/mirap_x/net.h"
#include "cuda/mirap_x/numbers.cuh"

namespace mdapy::cuda {

constexpr double kNormEpsilon = 1e-6;  // under the root of the mean square
constexpr int kMaxHeads = 8;

template <class T>
__device__ __forceinline__ T sigmoid(T z) {
    return T(1) / (T(1) + exp(-z));
}
// d (z sigmoid(z)) / dz
template <class T>
__device__ __forceinline__ T silu_slope_at(T z) {
    using R = Plain<T>;
    const T s = sigmoid(z);
    return s * (R(1) + z * (R(1) - s));
}

constexpr int hidden_pitch(int width) { return width + 4; }

// ---------------------------------------------------------------------------
// The edges

// The edges of all atoms, one after the other: atom i's from first[i] on.
template <class T>
struct NetEdges {
    const int* first;
    int *i, *j;
    int* back;     // the place of the reverse in to_reverse, or -1
    Out<T> rij;        // (edges, 3)
    Out<T> radial;     // (edges, basis_pitch): chi f_k
    Out<T> chi;        // (edges)
    Out<T> norm;       // of each atom: 1 / sqrt(sum chi^2 + 1/4)
    Out<T> g_radial;   // dE / d radial, summed over the layers, as those below;
    Out<T> g_chi;      // none of the four with Jets
    Out<T> g_norm;     // of each atom
    Out<T> tilts;      // (edges, 2)
    int basis, basis_pitch;
    Plain<T> cutoff, inverse_cutoff;
};

template <class T>
__global__ void net_edges(EquivariantPairs<T> p, NetEdges<T> e) {
    const std::int64_t i = atom_index();
    if (i >= p.atoms) return;
    T sum = 0;
    for (int k = 0; k < p.count[i] && k < p.cap; ++k) {
        const Real4<T> v = p.pairs[k * p.n + i];
        const std::int32_t reverse = p.reverse[k * p.n + i];
        const std::int32_t j = static_cast<std::int32_t>(reverse % p.n);
        const std::int64_t at = e.first[i] + k;
        e.i[at] = static_cast<int>(i);
        e.j[at] = j;
        // (none: a ghost whose kernel rounds a pair at the cutoff apart)
        const std::int64_t place = p.where[reverse];
        e.back[at] = place < 0 ? -1 : static_cast<int>(place * p.n + j);
        e.rij[3 * at] = v.x;
        e.rij[3 * at + 1] = v.y;
        e.rij[3 * at + 2] = v.z;
        T dq, chi, slope, f[kMaxBasis];
        const T r = effective(p.takeover, p.species[i] * p.types + static_cast<int>(v.w),
                              sqrt(v.x * v.x + v.y * v.y + v.z * v.z), dq);
        envelope(r, e.cutoff, e.inverse_cutoff, chi, slope);
        chebyshev_t<kMaxBasis, false>(r, e.cutoff, e.inverse_cutoff, f, static_cast<T*>(nullptr));
        for (int b = 0; b < e.basis_pitch; ++b) {
            e.radial[at * e.basis_pitch + b] = b < e.basis ? chi * f[b] : T(0);
        }
        e.chi[at] = chi;
        sum += chi * chi;
    }
    e.norm[i] = T(1) / sqrt(sum + T(0.25));
}

// The derivatives by the vectors of the pairs, from those by the radial
// numbers and the tilts of the frames. A ghost has no energy here: zero at the
// place where the edge from it would write.
template <class T>
__global__ void net_pairs(EquivariantPairs<T> p, NetEdges<T> e) {
    const std::int64_t i = atom_index();
    if (i >= p.atoms) return;
    const T norm = e.norm[i];
    const T own = -e.g_norm[i] * norm * norm * norm;  // dE / d (sum chi^2), twice
    double sum[3] = {0, 0, 0};
    for (std::int64_t at = e.first[i]; at < e.first[i + 1]; ++at) {
        const T x = e.rij[3 * at], y = e.rij[3 * at + 1], z = e.rij[3 * at + 2];
        const T length = sqrt(x * x + y * y + z * z), s = T(1) / length;
        T dq, chi, slope, f[kMaxBasis], df[kMaxBasis];
        const int pair = p.species[i] * p.types + p.species[e.j[at]];
        const T r = effective(p.takeover, pair, length, dq);
        envelope(r, e.cutoff, e.inverse_cutoff, chi, slope);
        chebyshev_t<kMaxBasis, true>(r, e.cutoff, e.inverse_cutoff, f, df);
        T g = (e.g_chi[at] + own * chi) * slope;
        for (int b = 0; b < e.basis; ++b) {
            g += e.g_radial[at * e.basis_pitch + b] * (df[b] * chi + f[b] * slope);
        }
        g *= dq * s;
        T R[3][3];
        edge_frame<T>(x * s, y * s, z * s, R);
        const T a = e.tilts[2 * at] * s, b = e.tilts[2 * at + 1] * s;
        Real4<T> t;
        t.x = g * x + a * R[0][0] + b * R[1][0];
        t.y = g * y + a * R[0][1] + b * R[1][1];
        t.z = g * z + a * R[0][2] + b * R[1][2];
        t.w = 0;
        if (e.back[at] >= 0) p.to_reverse[e.back[at]] = t;
        if (e.j[at] >= p.atoms) p.to_reverse[(at - e.first[i]) * p.n + i] = Real4<T>{};
        sum[0] += t.x;
        sum[1] += t.y;
        sum[2] += t.z;
    }
    for (int c = 0; c < 3; ++c) p.sums[c * p.n + i] = sum[c];
}

// The bias of the hidden values of the edges from begin on: that of the
// species of the atom and that of the neighbor's.
template <class T>
struct EdgeBias {
    const int *i, *j;
    const std::int32_t* species;
    const T *of_i, *of_j;
    int width;
    __device__ __forceinline__ Quad<T> at(std::int64_t row, int q) const {
        Quad<T> a = load_four(of_i + species[i[row]] * width + 4 * q);
        const Quad<T> b = load_four(of_j + species[j[row]] * width + 4 * q);
#pragma unroll
        for (int k = 0; k < 4; ++k) a[k] += b[k];
        return a;
    }
};
// That of the hidden values of the atoms.
template <class T>
struct OneBias {
    const T* b;
    __device__ __forceinline__ Quad<T> at(std::int64_t, int q) const { return load_four(b + 4 * q); }
};

// z (rows, width) += bias; out (rows, hidden_pitch(width)) = silu(z), 1 0 0 0.
template <class T, class Bias>
__global__ void hidden_values(std::int64_t rows, int width, Bias bias, Out<T> z, Out<T> out) {
    const int quads = width / 4;
    const std::int64_t all = rows * quads;
    for (std::int64_t at = atom_index(); at < all;
         at += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const std::int64_t row = at / quads;
        const int q = static_cast<int>(at % quads);
        Quad<T> v = load_four(z + 4 * at);
        const auto b = bias.at(row, q);
#pragma unroll
        for (int k = 0; k < 4; ++k) v[k] += b[k];
        store_four(z + 4 * at, v);
#pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = v[k] * sigmoid(v[k]);
        const Out<T> p = out + row * hidden_pitch(width);
        store_four(p + 4 * q, v);
        if (q == 0) store_four(p + width, Quad<T>{{T(1), T(0), T(0), T(0)}});
    }
}

// g (rows, width) = dE / d silu(z) into dE / dz.
template <class T>
__global__ void hidden_slopes(std::int64_t rows, int width, In<T> z, Out<T> g) {
    const std::int64_t all = rows * (width / 4);
    for (std::int64_t at = atom_index(); at < all;
         at += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        Quad<T> v = load_four(g + 4 * at);
        const Quad<T> s = load_four(z + 4 * at);
#pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = v[k] * silu_slope_at(s[k]);
        store_four(g + 4 * at, v);
    }
}

// The attention net of the edges of a chunk, from edge begin on.
template <class T>
struct Attention {
    std::int64_t begin;
    int edges, hidden, heads;
    const Plain<T>*w, *b;     // (heads, hidden), (heads)
    In<T> part_i, part_j;     // (atoms, hidden): the parts of the features of the ends
    Out<T> z;                 // (edges, hidden) of the chunk
};

// z += the parts of the ends and the weights (heads) of each edge: attention
// chi norm_i. 32 lanes an edge.
template <class T>
__global__ void net_weights(Attention<T> a, NetEdges<T> e, Out<T> weights) {
    const int thread = static_cast<int>(threadIdx.x), lane = thread % kLanes;
    const int row = static_cast<int>(blockIdx.x) * kEdgeGroups + thread / kLanes;
    if (row >= a.edges) return;
    const std::int64_t at = a.begin + row;
    const int i = e.i[at], j = e.j[at];
    T sum[kMaxHeads];
#pragma unroll
    for (int h = 0; h < kMaxHeads; ++h) sum[h] = 0;
    for (int q = lane; q < a.hidden / 4; q += kLanes) {
        const Out<T> p = a.z + static_cast<std::int64_t>(row) * a.hidden + 4 * q;
        Quad<T> v = load_four(p);
        const Quad<T> x = load_four(a.part_i + static_cast<std::int64_t>(i) * a.hidden + 4 * q);
        const Quad<T> y = load_four(a.part_j + static_cast<std::int64_t>(j) * a.hidden + 4 * q);
#pragma unroll
        for (int k = 0; k < 4; ++k) v[k] += x[k] + y[k];
        store_four(p, v);
#pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = v[k] * sigmoid(v[k]);
        for (int h = 0; h < a.heads; ++h) sum[h] += dot(v, load_four(a.w + h * a.hidden + 4 * q));
    }
    const T chi = e.chi[at], norm = e.norm[i], scale = chi * norm;
    for (int h = 0; h < a.heads; ++h) {
        const T s = sum_lanes<kLanes>(sum[h]);
        if (lane == 0) weights[at * a.heads + h] = sigmoid(s + a.b[h]) * scale;
    }
}

// From dE / d weights: gz = dE / dz, those by the parts of the ends added to
// g_i and g_j, those by chi and the norm to theirs. With Jets not these last, but
// scores (edges, heads) = dE / d of the sums under the sigmoids, and the hidden
// values (edges, hidden_pitch) of the net.
template <class T>
__global__ void net_weights_reverse(Attention<T> a, NetEdges<T> e, In<T> gweights, Out<T> gz,
                                    Out<T> g_i, Out<T> g_j, Out<T> scores, Out<T> values) {
    using R = Plain<T>;
    const int thread = static_cast<int>(threadIdx.x), lane = thread % kLanes;
    const int row = static_cast<int>(blockIdx.x) * kEdgeGroups + thread / kLanes;
    if (row >= a.edges) return;
    const std::int64_t at = a.begin + row;
    const int i = e.i[at], j = e.j[at];
    T sum[kMaxHeads];
#pragma unroll
    for (int h = 0; h < kMaxHeads; ++h) sum[h] = 0;
    for (int q = lane; q < a.hidden / 4; q += kLanes) {
        Quad<T> v = load_four(a.z + static_cast<std::int64_t>(row) * a.hidden + 4 * q);
#pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = v[k] * sigmoid(v[k]);
        for (int h = 0; h < a.heads; ++h) sum[h] += dot(v, load_four(a.w + h * a.hidden + 4 * q));
        if constexpr (kIsJet<T>) {
            const Out<T> p = values + static_cast<std::int64_t>(row) * hidden_pitch(a.hidden);
            store_four(p + 4 * q, v);
            if (q == 0) store_four(p + a.hidden, Quad<T>{{T(1), T(0), T(0), T(0)}});
        }
    }
    const T chi = e.chi[at], norm = e.norm[i];
    T g_scale = 0;
    for (int h = 0; h < a.heads; ++h) {
        // every lane takes the sum of the first
        const T s = shuffle_from(sum_lanes<kLanes>(sum[h]), 0);
        const T value = sigmoid(s + a.b[h]), g = gweights[at * a.heads + h];
        g_scale += g * value;
        sum[h] = g * chi * norm * value * (R(1) - value);
        if constexpr (kIsJet<T>) {
            if (lane == 0) scores[static_cast<std::int64_t>(row) * a.heads + h] = sum[h];
        }
    }
    if constexpr (!kIsJet<T>) {
        if (lane == 0) {
            e.g_chi[at] += g_scale * norm;
            add_atomic(e.g_norm + i, g_scale * chi);
        }
    }
    for (int q = lane; q < a.hidden / 4; q += kLanes) {
        Quad<T> v = zero_four<T>();
        for (int h = 0; h < a.heads; ++h) {
            add_scaled(v, sum[h], load_four(a.w + h * a.hidden + 4 * q));
        }
        const Quad<T> s = load_four(a.z + static_cast<std::int64_t>(row) * a.hidden + 4 * q);
#pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = v[k] * silu_slope_at(s[k]);
        store_four(gz + static_cast<std::int64_t>(row) * a.hidden + 4 * q, v);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            add_atomic(g_i + static_cast<std::int64_t>(i) * a.hidden + 4 * q + k, v[k]);
            add_atomic(g_j + static_cast<std::int64_t>(j) * a.hidden + 4 * q + k, v[k]);
        }
    }
}

// g (rows, width) of the edges added to the sums of their atoms and of their
// neighbors, (atoms, width); and those of the atoms to the sums of the species.
template <class R>
__global__ void edge_ends(std::int64_t rows, int width, const int* i, const int* j, const R* g,
                          R* to_i, R* to_j) {
    for (std::int64_t at = atom_index(); at < rows * width;
         at += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const std::int64_t row = at / width, k = at % width;
        const R x = g[at];
        atomicAdd(to_i + static_cast<std::int64_t>(i[row]) * width + k, x);
        atomicAdd(to_j + static_cast<std::int64_t>(j[row]) * width + k, x);
    }
}
template <class R>
__global__ void species_sums(std::int64_t atoms, int width, const std::int32_t* species, const R* g,
                             R* to) {
    for (std::int64_t at = atom_index(); at < atoms * width;
         at += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        atomicAdd(to + static_cast<std::int64_t>(species[at / width]) * width + at % width, g[at]);
    }
}

// ---------------------------------------------------------------------------
// The atoms: a block for each, a thread for each channel

// The sum of a number of each thread of a block, for all of them.
template <int Threads, class T>
__device__ __forceinline__ T block_total(T value, T* room) {
    value = sum_lanes<kLanes>(value);
    const int thread = static_cast<int>(threadIdx.x);
    if (thread % kLanes == 0) room[thread / kLanes] = value;
    MDAPY_SYNC_BLOCK();
    T sum = 0;
#pragma unroll
    for (int w = 0; w < Threads / kLanes; ++w) sum += room[w];
    MDAPY_SYNC_BLOCK();
    return sum;
}

// The features h of an atom's channel (rows l^2 + k) and 1 / rms of the atom.
template <class S, class T>
__device__ __forceinline__ T node_load(std::int64_t atoms, std::int64_t i, int c, In<T> h, T* x,
                                       T* room) {
    using R = Plain<T>;
    T mean = 0;
    each_degree<S::L>([&](auto degree) {
        constexpr int l = decltype(degree)::value;
        T square = 0;
#pragma unroll
        for (int k = 0; k <= 2 * l; ++k) {
            const T v = h[S::node(atoms, i, l, k) + c];
            x[l * l + k] = v;
            square += v * v;
        }
        constexpr double share = 1.0 / ((2 * l + 1) * S::C * (S::L + 1));
        mean += square * R(share);
    });
    return R(1) / sqrt(block_total<S::C>(mean, room) + R(kNormEpsilon));
}

// n = h scale / rms, the scales by degree and channel. n has rows atoms, the others
// after these.
template <class S, class T>
__global__ void node_normalize(std::int64_t atoms, In<T> h, const Plain<T>* scale, std::int64_t rows,
                               Out<T> n) {
    __shared__ T room[S::C / kLanes];
    const int c = static_cast<int>(threadIdx.x);
    const std::int64_t i = blockIdx.x;
    T x[S::kLab];
    const T inverse = node_load<S, T>(atoms, i, c, h, x, room);
    each_degree<S::L>([&](auto degree) {
        constexpr int l = decltype(degree)::value;
        const T s = inverse * scale[l * S::C + c];
#pragma unroll
        for (int k = 0; k <= 2 * l; ++k) n[S::node(rows, i, l, k) + c] = x[l * l + k] * s;
    });
}

// The derivatives g by n of an atom's channel into those by h; with Jets the
// atom's part of the gradient by the scales to bar (L + 1, C).
template <class S, class T>
__device__ __forceinline__ void node_through(const T* x, T inverse, const Plain<T>* scale, int c,
                                             T* g, T* room, Plain<T>* bar) {
    using R = Plain<T>;
    T along = 0;
    each_degree<S::L>([&](auto degree) {
        constexpr int l = decltype(degree)::value;
        const R s = scale[l * S::C + c];
        if constexpr (kIsJet<T>) {
            T sum = 0;
#pragma unroll
            for (int k = 0; k <= 2 * l; ++k) sum += g[l * l + k] * x[l * l + k];
            bar[l * S::C + c] = (sum * inverse).d[0];
        }
#pragma unroll
        for (int k = 0; k <= 2 * l; ++k) {
            g[l * l + k] *= s;
            along += g[l * l + k] * x[l * l + k];
        }
    });
    along = block_total<S::C>(along, room) * inverse * inverse * inverse;
    each_degree<S::L>([&](auto degree) {
        constexpr int l = decltype(degree)::value;
        constexpr double share = 1.0 / ((2 * l + 1) * S::C * (S::L + 1));
        const T s = along * R(share);
#pragma unroll
        for (int k = 0; k <= 2 * l; ++k) {
            g[l * l + k] = g[l * l + k] * inverse - s * x[l * l + k];
        }
    });
}

// gh += from gn = dE / dn, of rows atoms as n.
template <class S, class T>
__global__ void node_normalize_reverse(std::int64_t atoms, In<T> h, const Plain<T>* scale,
                                       std::int64_t rows, In<T> gn, Out<T> gh, Plain<T>* bar) {
    __shared__ T room[S::C / kLanes];
    const int c = static_cast<int>(threadIdx.x);
    const std::int64_t i = blockIdx.x;
    T x[S::kLab], g[S::kLab];
    const T inverse = node_load<S, T>(atoms, i, c, h, x, room);
    each_degree<S::L>([&](auto degree) {
        constexpr int l = decltype(degree)::value;
#pragma unroll
        for (int k = 0; k <= 2 * l; ++k) g[l * l + k] = gn[S::node(rows, i, l, k) + c];
    });
    node_through<S>(x, inverse, scale, c, g, room, bar + i * ((S::L + 1) * S::C));
    each_degree<S::L>([&](auto degree) {
        constexpr int l = decltype(degree)::value;
#pragma unroll
        for (int k = 0; k <= 2 * l; ++k) gh[S::node(atoms, i, l, k) + c] += g[l * l + k];
    });
}

// The products of the features: terms (path, a, b, k), rows of the atom, and
// their coefficients.
template <class T>
struct NodeProducts {
    const int* terms;         // (count, 4), path after path
    const Plain<T>* gaunt;    // (count)
    const Plain<T>* weights;  // (paths, C)
    int count, paths;
};

// The rows of the features that a thread, one channel, takes by their index: in
// shared memory, or where these numbers are too large for it on its own.
template <class S, class T>
constexpr bool kOwnRows = sizeof(T) > 8;
template <class S, class T>
using SharedRows = T[kOwnRows<S, T> ? 1 : S::kLab][kOwnRows<S, T> ? 1 : S::C];
template <class S, class T>
struct NodeRows {
    T own[kOwnRows<S, T> ? S::kLab : 1];
    T* shared;
    int c;
    __device__ __forceinline__ NodeRows(SharedRows<S, T>& room, int channel)
        : shared(&room[0][0]), c(channel) {}
    __device__ __forceinline__ T& operator[](int k) {
        if constexpr (kOwnRows<S, T>) {
            return own[k];
        } else {
            return shared[k * S::C + c];
        }
    }
};

// to = h + the products of the normalized h.
template <class S, class T>
__global__ void node_products(std::int64_t atoms, In<T> h, const Plain<T>* scale, NodeProducts<T> p,
                              Out<T> to) {
    __shared__ SharedRows<S, T> x_room, sum_room;
    __shared__ T room[S::C / kLanes];
    const int c = static_cast<int>(threadIdx.x);
    NodeRows<S, T> x(x_room, c), sum(sum_room, c);
    const std::int64_t i = blockIdx.x;
    T own[S::kLab];
    const T inverse = node_load<S, T>(atoms, i, c, h, own, room);
    each_degree<S::L>([&](auto degree) {
        constexpr int l = decltype(degree)::value;
        const T s = inverse * scale[l * S::C + c];
#pragma unroll
        for (int k = 0; k <= 2 * l; ++k) {
            x[l * l + k] = own[l * l + k] * s;
            sum[l * l + k] = own[l * l + k];
        }
    });
    for (int t = 0; t < p.count; ++t) {
        const int* e = p.terms + 4 * t;
        sum[e[3]] += p.gaunt[t] * p.weights[e[0] * S::C + c] * x[e[1]] * x[e[2]];
    }
    each_degree<S::L>([&](auto degree) {
        constexpr int l = decltype(degree)::value;
#pragma unroll
        for (int k = 0; k <= 2 * l; ++k) to[S::node(atoms, i, l, k) + c] = sum[l * l + k];
    });
}

// g = dE / d to into dE / dh, in place.
template <class S, class T>
__global__ void node_products_reverse(std::int64_t atoms, In<T> h, const Plain<T>* scale,
                                      NodeProducts<T> p, Out<T> g, Plain<T>* bar, Plain<T>* path_bar) {
    __shared__ SharedRows<S, T> x_room, sum_room, from_room;
    __shared__ T room[S::C / kLanes];
    const int c = static_cast<int>(threadIdx.x);
    NodeRows<S, T> x(x_room, c), sum(sum_room, c), from(from_room, c);
    const std::int64_t i = blockIdx.x;
    T own[S::kLab], by[S::kLab];
    const T inverse = node_load<S, T>(atoms, i, c, h, own, room);
    each_degree<S::L>([&](auto degree) {
        constexpr int l = decltype(degree)::value;
        const T s = inverse * scale[l * S::C + c];
#pragma unroll
        for (int k = 0; k <= 2 * l; ++k) {
            x[l * l + k] = own[l * l + k] * s;
            from[l * l + k] = g[S::node(atoms, i, l, k) + c];
            sum[l * l + k] = 0;
        }
    });
    [[maybe_unused]] Plain<T> along = 0;  // of the path of the term
    for (int t = 0; t < p.count; ++t) {
        const int* e = p.terms + 4 * t;
        const T a = x[e[1]], b = x[e[2]];
        if constexpr (kIsJet<T>) {
            along += (p.gaunt[t] * from[e[3]] * a * b).d[0];
            if (t + 1 == p.count || e[4] != e[0]) {
                path_bar[(i * p.paths + e[0]) * S::C + c] = along;
                along = 0;
            }
        }
        const T w = p.gaunt[t] * p.weights[e[0] * S::C + c] * from[e[3]];
        sum[e[1]] += w * b;
        sum[e[2]] += w * a;
    }
#pragma unroll
    for (int k = 0; k < S::kLab; ++k) by[k] = sum[k];
    node_through<S>(own, inverse, scale, c, by, room, bar + i * ((S::L + 1) * S::C));
    each_degree<S::L>([&](auto degree) {
        constexpr int l = decltype(degree)::value;
#pragma unroll
        for (int k = 0; k <= 2 * l; ++k) {
            g[S::node(atoms, i, l, k) + c] = from[l * l + k] + by[l * l + k];
        }
    });
}

// The degrees above 0: to = h + v sigmoid(gate), gate (atoms, L, C); degree 0
// as it is.
template <class S, class T>
__global__ void node_gate(std::int64_t atoms, In<T> h, In<T> v, In<T> gate, Out<T> to) {
    const int c = static_cast<int>(threadIdx.x);
    const std::int64_t i = blockIdx.x;
    each_degree<S::L>([&](auto degree) {
        constexpr int l = decltype(degree)::value;
        const T s = l > 0 ? sigmoid(gate[(i * S::L + l - 1) * S::C + c]) : T(0);
#pragma unroll
        for (int k = 0; k <= 2 * l; ++k) {
            const std::int64_t at = S::node(atoms, i, l, k) + c;
            to[at] = l > 0 ? h[at] + v[at] * s : h[at];
        }
    });
}

// From g = dE / d to: gv = dE / dv and ggate = dE / d gate.
template <class S, class T>
__global__ void node_gate_reverse(std::int64_t atoms, In<T> g, In<T> v, In<T> gate, Out<T> gv,
                                  Out<T> ggate) {
    const int c = static_cast<int>(threadIdx.x);
    const std::int64_t i = blockIdx.x;
    each_degree<S::L>([&](auto degree) {
        constexpr int l = decltype(degree)::value;
        if constexpr (l > 0) {
            const std::int64_t place = (i * S::L + l - 1) * S::C + c;
            const T s = sigmoid(gate[place]);
            T sum = 0;
#pragma unroll
            for (int k = 0; k <= 2 * l; ++k) {
                const std::int64_t at = S::node(atoms, i, l, k) + c;
                gv[at] = g[at] * s;
                sum += g[at] * v[at];
            }
            ggate[place] = sum * s * (Plain<T>(1) - s);
        }
    });
}

// Where the features of the output are: channel c of atom i at i by_atom +
// c by_channel.
struct OutputPlace {
    std::int64_t by_atom, by_channel;
};

// Degree 0 of the normalized h, and backwards, gh written.
template <class S, class T>
__global__ void node_output(std::int64_t atoms, OutputPlace place, In<T> h, const Plain<T>* scale,
                            Out<T> out) {
    __shared__ T room[S::C / kLanes];
    const int c = static_cast<int>(threadIdx.x);
    const std::int64_t i = blockIdx.x;
    T x[S::kLab];
    const T inverse = node_load<S, T>(atoms, i, c, h, x, room);
    out[i * place.by_atom + c * place.by_channel] = x[0] * inverse * scale[c];
}
template <class S, class T>
__global__ void node_output_reverse(std::int64_t atoms, OutputPlace place, In<T> h,
                                    const Plain<T>* scale, In<T> out_bar, Out<T> gh, Plain<T>* bar) {
    __shared__ T room[S::C / kLanes];
    const int c = static_cast<int>(threadIdx.x);
    const std::int64_t i = blockIdx.x;
    T x[S::kLab], g[S::kLab];
    const T inverse = node_load<S, T>(atoms, i, c, h, x, room);
#pragma unroll
    for (int k = 0; k < S::kLab; ++k) g[k] = 0;
    g[0] = out_bar[i * place.by_atom + c * place.by_channel];
    node_through<S>(x, inverse, scale, c, g, room, bar + i * ((S::L + 1) * S::C));
    each_degree<S::L>([&](auto degree) {
        constexpr int l = decltype(degree)::value;
#pragma unroll
        for (int k = 0; k <= 2 * l; ++k) gh[S::node(atoms, i, l, k) + c] = g[l * l + k];
    });
}

// (atoms, width) as (width, pitch).
template <class T>
__global__ void node_columns(std::int64_t atoms, std::int64_t pitch, int width, const T* rows,
                             T* columns) {
    for (std::int64_t at = atom_index(); at < atoms * width;
         at += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        columns[at % width * pitch + at / width] = rows[at];
    }
}

// degree 0 += bias
template <class S, class T>
__global__ void node_bias(std::int64_t atoms, const Plain<T>* bias, Out<T> h) {
    const int c = static_cast<int>(threadIdx.x);
    h[S::node(atoms, blockIdx.x, 0, 0) + c] += bias[c];
}

}  // namespace mdapy::cuda
