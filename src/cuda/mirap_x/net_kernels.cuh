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

#pragma once

#include <cstdint>

#include "cuda/mirap_terms.cuh"
#include "cuda/mirap_x/edge_frame.cuh"
#include "cuda/mirap_x/edge_kernels.cuh"
#include "cuda/mirap_x/edge_shape.h"
#include "cuda/mirap_x/net.h"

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
    const T s = sigmoid(z);
    return s * (T(1) + z * (T(1) - s));
}

constexpr int hidden_pitch(int width) { return width + 4; }

// ---------------------------------------------------------------------------
// The edges

// The edges of all atoms, one after the other: atom i's from first[i] on.
template <class T>
struct NetEdges {
    const int* first;
    int *i, *j;
    int* back;     // the place of the reverse in to_reverse
    T* rij;        // (edges, 3)
    T* radial;     // (edges, basis_pitch): chi f_k
    T* chi;        // (edges)
    T* norm;       // of each atom: 1 / sqrt(sum chi^2 + 1/4)
    T* g_radial;   // dE / d radial, summed over the layers, as those below
    T* g_chi;
    T* g_norm;     // of each atom
    T* tilts;      // (edges, 2)
    int basis, basis_pitch;
    T cutoff, inverse_cutoff;
};

template <class T>
__global__ void net_edges(EquivariantPairs<T> p, NetEdges<T> e) {
    const std::int64_t i = atom_index();
    if (i >= p.n) return;
    T sum = 0;
    for (int k = 0; k < p.count[i] && k < p.cap; ++k) {
        const Real4<T> v = p.pairs[k * p.n + i];
        const std::int32_t reverse = p.reverse[k * p.n + i];
        const std::int32_t j = static_cast<std::int32_t>(reverse % p.n);
        const std::int64_t at = e.first[i] + k;
        e.i[at] = static_cast<int>(i);
        e.j[at] = j;
        e.back[at] = static_cast<int>(p.where[reverse] * p.n + j);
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
// numbers and the tilts of the frames.
template <class T>
__global__ void net_pairs(EquivariantPairs<T> p, NetEdges<T> e) {
    const std::int64_t i = atom_index();
    if (i >= p.n) return;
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
        p.to_reverse[e.back[at]] = t;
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
__global__ void hidden_values(std::int64_t rows, int width, Bias bias, T* z, T* out) {
    const int quads = width / 4;
    const std::int64_t all = rows * quads;
    for (std::int64_t at = atom_index(); at < all;
         at += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const std::int64_t row = at / quads;
        const int q = static_cast<int>(at % quads);
        Quad<T> v = load_four(z + 4 * at);
        const Quad<T> b = bias.at(row, q);
#pragma unroll
        for (int k = 0; k < 4; ++k) v[k] += b[k];
        store_four(z + 4 * at, v);
#pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = v[k] * sigmoid(v[k]);
        T* p = out + row * hidden_pitch(width);
        store_four(p + 4 * q, v);
        if (q == 0) store_four(p + width, Quad<T>{{T(1), T(0), T(0), T(0)}});
    }
}

// g (rows, width) = dE / d silu(z) into dE / dz.
template <class T>
__global__ void hidden_slopes(std::int64_t rows, int width, const T* z, T* g) {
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
    const T *w, *b;           // (heads, hidden), (heads)
    const T *part_i, *part_j;  // (atoms, hidden): the parts of the features of the ends
    T* z;                     // (edges, hidden) of the chunk
};

// z += the parts of the ends and the weights (heads) of each edge: attention
// chi norm_i. 32 lanes an edge.
template <class T>
__global__ void net_weights(Attention<T> a, NetEdges<T> e, T* weights) {
    const int thread = static_cast<int>(threadIdx.x), lane = thread % kLanes;
    const int row = static_cast<int>(blockIdx.x) * kEdgeGroups + thread / kLanes;
    if (row >= a.edges) return;
    const std::int64_t at = a.begin + row;
    const int i = e.i[at], j = e.j[at];
    T sum[kMaxHeads];
#pragma unroll
    for (int h = 0; h < kMaxHeads; ++h) sum[h] = 0;
    for (int q = lane; q < a.hidden / 4; q += kLanes) {
        T* p = a.z + static_cast<std::int64_t>(row) * a.hidden + 4 * q;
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
    const T scale = e.chi[at] * e.norm[i];
    for (int h = 0; h < a.heads; ++h) {
        const T s = sum_lanes<kLanes>(sum[h]);
        if (lane == 0) weights[at * a.heads + h] = sigmoid(s + a.b[h]) * scale;
    }
}

// From dE / d weights: gz = dE / dz, those by the parts of the ends added to
// g_i and g_j, those by chi and the norm to theirs.
template <class T>
__global__ void net_weights_reverse(Attention<T> a, NetEdges<T> e, const T* gweights, T* gz,
                                    T* g_i, T* g_j) {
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
    }
    const T chi = e.chi[at], norm = e.norm[i];
    T g_scale = 0;
    for (int h = 0; h < a.heads; ++h) {
        // every lane takes the sum of the first
        const T s = MDAPY_SHUFFLE_FROM(sum_lanes<kLanes>(sum[h]), 0);
        const T value = sigmoid(s + a.b[h]), g = gweights[at * a.heads + h];
        g_scale += g * value;
        sum[h] = g * chi * norm * value * (T(1) - value);
    }
    if (lane == 0) {
        e.g_chi[at] += g_scale * norm;
        add_atomic(e.g_norm + i, g_scale * chi);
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
__device__ __forceinline__ T node_load(std::int64_t atoms, std::int64_t i, int c, const T* h, T* x,
                                       T* room) {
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
        mean += square * T(share);
    });
    return T(1) / sqrt(block_total<S::C>(mean, room) + T(kNormEpsilon));
}

// n = h scale / rms, the scales by degree and channel.
template <class S, class T>
__global__ void node_normalize(std::int64_t atoms, const T* h, const T* scale, T* n) {
    __shared__ T room[S::C / kLanes];
    const int c = static_cast<int>(threadIdx.x);
    const std::int64_t i = blockIdx.x;
    T x[S::kLab];
    const T inverse = node_load<S>(atoms, i, c, h, x, room);
    each_degree<S::L>([&](auto degree) {
        constexpr int l = decltype(degree)::value;
        const T s = inverse * scale[l * S::C + c];
#pragma unroll
        for (int k = 0; k <= 2 * l; ++k) n[S::node(atoms, i, l, k) + c] = x[l * l + k] * s;
    });
}

// The derivatives g by n of an atom's channel into those by h.
template <class S, class T>
__device__ __forceinline__ void node_through(const T* x, T inverse, const T* scale, int c, T* g,
                                             T* room) {
    T along = 0;
    each_degree<S::L>([&](auto degree) {
        constexpr int l = decltype(degree)::value;
        const T s = scale[l * S::C + c];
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
        const T s = along * T(share);
#pragma unroll
        for (int k = 0; k <= 2 * l; ++k) {
            g[l * l + k] = g[l * l + k] * inverse - s * x[l * l + k];
        }
    });
}

// gh += from gn = dE / dn.
template <class S, class T>
__global__ void node_normalize_reverse(std::int64_t atoms, const T* h, const T* scale, const T* gn,
                                       T* gh) {
    __shared__ T room[S::C / kLanes];
    const int c = static_cast<int>(threadIdx.x);
    const std::int64_t i = blockIdx.x;
    T x[S::kLab], g[S::kLab];
    const T inverse = node_load<S>(atoms, i, c, h, x, room);
    each_degree<S::L>([&](auto degree) {
        constexpr int l = decltype(degree)::value;
#pragma unroll
        for (int k = 0; k <= 2 * l; ++k) g[l * l + k] = gn[S::node(atoms, i, l, k) + c];
    });
    node_through<S>(x, inverse, scale, c, g, room);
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
    const int* terms;  // (count, 4)
    const T* gaunt;    // (count)
    const T* weights;  // (paths, C)
    int count;
};

// to = h + the products of the normalized h.
template <class S, class T>
__global__ void node_products(std::int64_t atoms, const T* h, const T* scale, NodeProducts<T> p,
                              T* to) {
    __shared__ T x[S::kLab][S::C], sum[S::kLab][S::C], room[S::C / kLanes];
    const int c = static_cast<int>(threadIdx.x);
    const std::int64_t i = blockIdx.x;
    T own[S::kLab];
    const T inverse = node_load<S>(atoms, i, c, h, own, room);
    each_degree<S::L>([&](auto degree) {
        constexpr int l = decltype(degree)::value;
        const T s = inverse * scale[l * S::C + c];
#pragma unroll
        for (int k = 0; k <= 2 * l; ++k) {
            x[l * l + k][c] = own[l * l + k] * s;
            sum[l * l + k][c] = own[l * l + k];
        }
    });
    for (int t = 0; t < p.count; ++t) {
        const int* e = p.terms + 4 * t;
        sum[e[3]][c] += p.gaunt[t] * p.weights[e[0] * S::C + c] * x[e[1]][c] * x[e[2]][c];
    }
    each_degree<S::L>([&](auto degree) {
        constexpr int l = decltype(degree)::value;
#pragma unroll
        for (int k = 0; k <= 2 * l; ++k) to[S::node(atoms, i, l, k) + c] = sum[l * l + k][c];
    });
}

// g = dE / d to into dE / dh, in place.
template <class S, class T>
__global__ void node_products_reverse(std::int64_t atoms, const T* h, const T* scale,
                                      NodeProducts<T> p, T* g) {
    __shared__ T x[S::kLab][S::C], sum[S::kLab][S::C], room[S::C / kLanes];
    const int c = static_cast<int>(threadIdx.x);
    const std::int64_t i = blockIdx.x;
    T own[S::kLab], by[S::kLab];
    const T inverse = node_load<S>(atoms, i, c, h, own, room);
    __shared__ T from[S::kLab][S::C];
    each_degree<S::L>([&](auto degree) {
        constexpr int l = decltype(degree)::value;
        const T s = inverse * scale[l * S::C + c];
#pragma unroll
        for (int k = 0; k <= 2 * l; ++k) {
            x[l * l + k][c] = own[l * l + k] * s;
            from[l * l + k][c] = g[S::node(atoms, i, l, k) + c];
            sum[l * l + k][c] = 0;
        }
    });
    for (int t = 0; t < p.count; ++t) {
        const int* e = p.terms + 4 * t;
        const T w = p.gaunt[t] * p.weights[e[0] * S::C + c] * from[e[3]][c];
        const T a = x[e[1]][c], b = x[e[2]][c];
        sum[e[1]][c] += w * b;
        sum[e[2]][c] += w * a;
    }
#pragma unroll
    for (int k = 0; k < S::kLab; ++k) by[k] = sum[k][c];
    node_through<S>(own, inverse, scale, c, by, room);
    each_degree<S::L>([&](auto degree) {
        constexpr int l = decltype(degree)::value;
#pragma unroll
        for (int k = 0; k <= 2 * l; ++k) {
            g[S::node(atoms, i, l, k) + c] = from[l * l + k][c] + by[l * l + k];
        }
    });
}

// The degrees above 0: to = h + v sigmoid(gate), gate (atoms, L, C); degree 0
// as it is.
template <class S, class T>
__global__ void node_gate(std::int64_t atoms, const T* h, const T* v, const T* gate, T* to) {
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
__global__ void node_gate_reverse(std::int64_t atoms, const T* g, const T* v, const T* gate, T* gv,
                                  T* ggate) {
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
            ggate[place] = sum * s * (T(1) - s);
        }
    });
}

// Degree 0 of the normalized h, (C, pitch), and backwards, gh written.
template <class S, class T>
__global__ void node_output(std::int64_t atoms, std::int64_t pitch, const T* h, const T* scale,
                            T* out) {
    __shared__ T room[S::C / kLanes];
    const int c = static_cast<int>(threadIdx.x);
    const std::int64_t i = blockIdx.x;
    T x[S::kLab];
    const T inverse = node_load<S>(atoms, i, c, h, x, room);
    out[c * pitch + i] = x[0] * inverse * scale[c];
}
template <class S, class T>
__global__ void node_output_reverse(std::int64_t atoms, std::int64_t pitch, const T* h,
                                    const T* scale, const T* bar, T* gh) {
    __shared__ T room[S::C / kLanes];
    const int c = static_cast<int>(threadIdx.x);
    const std::int64_t i = blockIdx.x;
    T x[S::kLab], g[S::kLab];
    const T inverse = node_load<S>(atoms, i, c, h, x, room);
#pragma unroll
    for (int k = 0; k < S::kLab; ++k) g[k] = 0;
    g[0] = bar[c * pitch + i];
    node_through<S>(x, inverse, scale, c, g, room);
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
__global__ void node_bias(std::int64_t atoms, const T* bias, T* h) {
    const int c = static_cast<int>(threadIdx.x);
    h[S::node(atoms, blockIdx.x, 0, 0) + c] += bias[c];
}

}  // namespace mdapy::cuda
