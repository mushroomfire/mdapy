// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The rotations of the edge block, forward and in reverse, fused with the
// reads of the atoms' features and the sums over the neighbors:
//
//   gather_rotate           o = gains * D n        (both ends of the edge)
//   rotate_sum              a = sum over the edges of weight * D^T y
//   rotate_sum_reverse      from ga: gy, the weights' derivatives, the tilts'
//   gather_rotate_reverse   from go: gn, the gains' derivatives, the tilts'
//
// Between the two of each direction stand the maps of the orders
// (edge_block.cuh). Layouts: EdgeShape. The Wigner matrices d are those of the
// edges from d0 on; gains and weights of all edges.
//
// Lanes: a lane holds four neighboring channels, so that a number of a Wigner
// matrix is read once for four products. The 32 lanes of a group take one, two
// or four edges, by the channels.
//
// T is the type of the numbers (numbers.cuh). With Jets, for the derivatives by
// the parameters, those by the vectors of the pairs (tilts) are left out.

#pragma once

#include <cstdint>
#include <type_traits>
#include <utility>

#include "cuda/mirap_x/edge_shape.h"
#include "cuda/mirap_x/numbers.cuh"
#include "cuda/portable.cuh"

namespace mdapy::cuda {

constexpr int kEdgeThreads = 128;
constexpr int kEdgeGroups = kEdgeThreads / kLanes;

// Four neighboring channels.
template <class T>
struct Quad {
    T v[4];
    __device__ __forceinline__ T& operator[](int k) { return v[k]; }
    __device__ __forceinline__ const T& operator[](int k) const { return v[k]; }
};

template <class T>
__device__ __forceinline__ Quad<T> zero_four() {
    return {{T(0), T(0), T(0), T(0)}};
}

template <class T>
__device__ __forceinline__ Quad<T> load_four(const T* p) {
    if constexpr (std::is_same_v<T, float>) {
        const float4 q = *reinterpret_cast<const float4*>(p);
        return {{q.x, q.y, q.z, q.w}};
    } else {
        return {{p[0], p[1], p[2], p[3]}};
    }
}

template <class R>
__device__ __forceinline__ Quad<Jet<R, 1>> load_four(const JetsIn<R>& p) {
    const Quad<R> v = load_four(p.v), d = load_four(p.d);
    Quad<Jet<R, 1>> out;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        out[k].v = v[k];
        out[k].d[0] = d[k];
    }
    return out;
}
template <class R>
__device__ __forceinline__ Quad<Jet<R, 1>> load_four(const JetsOut<R>& p) {
    return load_four(JetsIn<R>(p));
}

template <class T>
__device__ __forceinline__ void store_four(T* p, const Quad<T>& a) {
    if constexpr (std::is_same_v<T, float>) {
        *reinterpret_cast<float4*>(p) = make_float4(a[0], a[1], a[2], a[3]);
    } else {
        for (int k = 0; k < 4; ++k) p[k] = a[k];
    }
}

template <class R>
__device__ __forceinline__ void store_four(const JetsOut<R>& p, const Quad<Jet<R, 1>>& a) {
    store_four(p.v, Quad<R>{{a[0].v, a[1].v, a[2].v, a[3].v}});
    store_four(p.d, Quad<R>{{a[0].d[0], a[1].d[0], a[2].d[0], a[3].d[0]}});
}

// a += s b, and a += b c, channel by channel; b plain where it is of parameters.
template <class T, class U>
__device__ __forceinline__ void add_scaled(Quad<T>& a, const T& s, const Quad<U>& b) {
#pragma unroll
    for (int k = 0; k < 4; ++k) a[k] += s * b[k];
}
template <class T>
__device__ __forceinline__ void add_product(Quad<T>& a, const Quad<T>& b, const Quad<T>& c) {
#pragma unroll
    for (int k = 0; k < 4; ++k) a[k] += b[k] * c[k];
}
template <class T>
__device__ __forceinline__ Quad<T> times(const Quad<T>& b, const Quad<T>& c) {
    return {{b[0] * c[0], b[1] * c[1], b[2] * c[2], b[3] * c[3]}};
}
template <class T, class U>
__device__ __forceinline__ T dot(const Quad<T>& b, const Quad<U>& c) {
    return b[0] * c[0] + b[1] * c[1] + b[2] * c[2] + b[3] * c[3];
}

// The sum over the lanes of an edge, count of them (a power of two), in the
// first of them.
template <int count, class T>
__device__ __forceinline__ T sum_lanes(T a) {
    if constexpr (count > 1) {
        a = a + shuffle_down(a, count / 2);
        return sum_lanes<count / 2>(a);
    } else {
        return a;
    }
}

// Runs f with std::integral_constant l = 0 .. L.
template <class F, int... l>
__device__ __forceinline__ void each_degree(F&& f, std::integer_sequence<int, l...>) {
    (f(std::integral_constant<int, l>{}), ...);
}
template <int L, class F>
__device__ __forceinline__ void each_degree(F&& f) {
    each_degree(static_cast<F&&>(f), std::make_integer_sequence<int, L + 1>{});
}

// The Wigner matrices of an edge.
template <class S, class T>
struct EdgeWigner {
    In<T> p;
    __device__ __forceinline__ EdgeWigner(In<T> d, std::int64_t e)
        : p(d + e / kGroup * (S::kWigner * kGroup) + e % kGroup) {}
    // row m, column k of degree l
    template <int l>
    __device__ __forceinline__ T at(int m, int k) const {
        constexpr int start = S::wigner_before(l), keep = S::kept(l, S::Md);
        return p[kGroup * (start + (m + keep) * (2 * l + 1) + k)];
    }
};

// tx, ty += g . G_x z, g . G_y z of degree l: g has the orders |m| <= kg, z
// those <= kz, m = 0 at the middle of each.
template <int l, int kg, int kz, int m, class T>
__device__ __forceinline__ void add_tilt(const Quad<T>* g, const Quad<T>* z, T& tx, T& ty) {
    if constexpr (m <= kg && m < kz) {
        constexpr double coefficient = tilt(l, m);
        const auto c = Plain<T>(coefficient);
        const Quad<T>*g0 = g + kg, *z0 = z + kz;
        T x = dot(g0[m], z0[m + 1]), y = dot(g0[m], z0[-m - 1]);
        if constexpr (m < kg) {
            x += -dot(g0[m + 1], z0[m]);
            y += -dot(g0[-m - 1], z0[m]);
        }
        if constexpr (m > 0) {
            x += dot(g0[-m], z0[-m - 1]);
            y += -dot(g0[-m], z0[m + 1]);
            if constexpr (m < kg) {
                x += -dot(g0[-m - 1], z0[-m]);
                y += dot(g0[m + 1], z0[-m]);
            }
        }
        tx += c * x;
        ty += c * y;
        add_tilt<l, kg, kz, m + 1>(g, z, tx, ty);
    }
}

// The features of the ends of an edge that a lane reads, its channels from 4
// quad on: side by side, those of one end, or the sum of both.
template <class S, class T>
struct EndFeatures {
    In<T> n;
    std::int64_t atoms;
    int a, b, at;
    __device__ __forceinline__ EndFeatures(In<T> n_, std::int64_t atoms_, int i, int j, int quad)
        : n(n_), atoms(atoms_) {
        const bool centre = !S::summed && quad >= S::C / 4;
        a = centre ? i : j;
        b = i;
        at = 4 * (centre ? quad - S::C / 4 : quad);
    }
    __device__ __forceinline__ Quad<T> row(int l, int k) const {
        Quad<T> x = load_four(n + S::node(atoms, a, l, k) + at);
        if constexpr (S::summed) {
            const Quad<T> y =
                load_four(n + atoms * (S::kLab * S::C) + S::node(atoms, b, l, k) + at);
#pragma unroll
            for (int c = 0; c < 4; ++c) x[c] += y[c];
        }
        return x;
    }
};

// The weights of an edge for the four channels of a lane.
template <class S, class T>
__device__ __forceinline__ Quad<T> lane_weights(In<T> weights, std::int64_t at, int quad) {
    if constexpr (S::W == S::C) {
        return load_four(weights + at * S::W + 4 * quad);
    } else {
        const T one = weights[at * S::W + quad / (S::C / 4 / S::W)];
        return {{one, one, one, one}};
    }
}

// Edges a lane takes after each other. One: its reads wait for each other, so that
// many blocks at once keep the device busy, not long ones.
constexpr int kEdgeRounds = 1;

// Edges begin .. begin + edges - 1, whose values o are.
template <class S, class T>
__global__ void gather_rotate(std::int64_t begin, int edges, std::int64_t atoms,
                              const int* __restrict__ ei, const int* __restrict__ ej,
                              OnlyIn<T> d, std::int64_t d0,
                              OnlyIn<T> gains, OnlyIn<T> n,
                              OnlyOut<T> o) {
    constexpr int share = S::K / 4, slots = kLanes / share;
    static_assert(share * slots == kLanes);
    const int thread = static_cast<int>(threadIdx.x);
    const int group = thread / kLanes, lane = thread % kLanes;
    const int slot = lane / share, quad = lane % share;
    const int e0 = static_cast<int>(blockIdx.x) * (kEdgeRounds * kEdgeGroups * slots);
    for (int round = 0; round < kEdgeRounds; ++round) {
        const int e = e0 + (round * kEdgeGroups + group) * slots + slot;
        if (e >= edges) break;
        const std::int64_t at = begin + e;
        const EndFeatures<S, T> ends(n, atoms, ei[at], ej[at], quad);
        const EdgeWigner<S, T> D(d, at - d0);
        const In<T> g = gains + at * (S::kGains * S::K) + 4 * quad;
        each_degree<S::LI>([&](auto degree) {
            constexpr int l = decltype(degree)::value, keep = S::kept(l, S::M);
            Quad<T> x[2 * l + 1];
#pragma unroll
            for (int k = 0; k <= 2 * l; ++k) x[k] = ends.row(l, k);
            Quad<T> scale[keep + 1];
#pragma unroll
            for (int m = 0; m <= (S::order_gains ? keep : 0); ++m) {
                scale[m] = load_four(g + S::gain_row(l, m) * S::K);
            }
#pragma unroll
            for (int m = -keep; m <= keep; ++m) {
                Quad<T> z = zero_four<T>();
#pragma unroll
                for (int k = 0; k <= 2 * l; ++k) add_scaled(z, D.template at<l>(m, k), x[k]);
                store_four(o + S::place_in(edges, e, l, m) + 4 * quad,
                           times(z, scale[S::order_gains ? (m < 0 ? -m : m) : 0]));
            }
        });
    }
}

// The sums of the threads of a block: rows of four channels, each thread one
// set of them; quads: the sets of channels, threads t with the same t % share
// - skip (where not negative) hold the same. put(row, quad, sum) for each. The
// shared memory has room for sum_rows of them at a time.
template <class T>
constexpr int sum_rows(int rows) {
    constexpr int most = 45056 / static_cast<int>(sizeof(Quad<T>) * kEdgeThreads);
    return rows < most ? rows : most;
}
template <int rows, int share, int skip, class T, class Put>
__device__ __forceinline__ void sum_block(Quad<T> (*shared)[kEdgeThreads], const Quad<T>* mine,
                                          Put&& put) {
    const int thread = static_cast<int>(threadIdx.x);
    constexpr int quads = share - skip, room = sum_rows<T>(rows);
#pragma unroll
    for (int begin = 0; begin < rows; begin += room) {
#pragma unroll
        for (int k = 0; k < room; ++k) {
            if (begin + k < rows) shared[k][thread] = mine[begin + k];
        }
        MDAPY_SYNC_BLOCK();
        const int count = rows - begin < room ? rows - begin : room;
        for (int task = thread; task < count * quads; task += kEdgeThreads) {
            const int k = task / quads, quad = task % quads;
            Quad<T> sum = zero_four<T>();
#pragma unroll
            for (int t = 0; t < kEdgeThreads / share; ++t) {
                const Quad<T> part = shared[k][t * share + skip + quad];
#pragma unroll
                for (int c = 0; c < 4; ++c) sum[c] += part[c];
            }
            put(begin + k, quad, sum);
        }
        MDAPY_SYNC_BLOCK();
    }
}

// Atoms first_atom + blockIdx.x, whose edges first[i] .. first[i + 1] - 1 are
// among those of the chunk. Writes the rows of a.
template <class S, class T>
__global__ void rotate_sum(std::int64_t begin, int edges, std::int64_t atoms, int first_atom,
                           const int* __restrict__ first, OnlyIn<T> d,
                           std::int64_t d0, OnlyIn<T> weights, OnlyIn<T> y,
                           OnlyOut<T> a) {
    constexpr int share = S::C / 4, slots = kLanes / share;
    static_assert(share * slots == kLanes);
    __shared__ __align__(16) char room[sizeof(Quad<T>) * sum_rows<T>(2 * S::L + 1) * kEdgeThreads];
    const auto shared = reinterpret_cast<Quad<T>(*)[kEdgeThreads]>(room);
    const int thread = static_cast<int>(threadIdx.x);
    const int quad = thread % share;
    const int i = first_atom + static_cast<int>(blockIdx.x);
    const int from = first[i] + thread / share, to = first[i + 1];
    each_degree<S::L>([&](auto degree) {
        constexpr int l = decltype(degree)::value, keep = S::kept(l, S::M);
        Quad<T> sum[2 * l + 1];
#pragma unroll
        for (int k = 0; k <= 2 * l; ++k) sum[k] = zero_four<T>();
        for (int at = from; at < to; at += kEdgeGroups * slots) {
            const std::int64_t e = at - begin;
            const EdgeWigner<S, T> D(d, at - d0);
            const Quad<T> w = lane_weights<S, T>(weights, at, quad);
#pragma unroll
            for (int m = -keep; m <= keep; ++m) {
                const Quad<T> v =
                    times(load_four(y + S::place_out(edges, e, l, m) + 4 * quad), w);
#pragma unroll
                for (int k = 0; k <= 2 * l; ++k) add_scaled(sum[k], D.template at<l>(m, k), v);
            }
        }
        sum_block<2 * l + 1, share, 0>(shared, sum, [&](int k, int q, const Quad<T>& s) {
            store_four(a + S::node(atoms, i, l, k) + 4 * q, s);
        });
    });
}

// From ga = dE / da: gy = dE / dy and gweights are written, tilts added to. gy is not y:
// stores to lines a kernel has just read cost five times the kernel on an A100.
template <class S, class T>
__global__ void rotate_sum_reverse(std::int64_t begin, int edges, std::int64_t atoms,
                                   const int* __restrict__ ei, OnlyIn<T> d,
                                   std::int64_t d0, OnlyIn<T> weights,
                                   OnlyIn<T> ga, OnlyIn<T> y,
                                   OnlyOut<T> gy, OnlyOut<T> gweights,
                                   OnlyOut<T> tilts) {
    constexpr int share = S::C / 4, slots = kLanes / share;
    const int thread = static_cast<int>(threadIdx.x);
    const int group = thread / kLanes, lane = thread % kLanes;
    const int slot = lane / share, quad = lane % share;
    const int e0 = static_cast<int>(blockIdx.x) * (kEdgeRounds * kEdgeGroups * slots);
    for (int round = 0; round < kEdgeRounds; ++round) {
        const int e = e0 + (round * kEdgeGroups + group) * slots + slot;
        // all lanes stay to the shuffles below
        const bool in = e < edges;
        if (e - slot >= edges) break;
        T tx = T(0), ty = T(0);
        Quad<T> gw = zero_four<T>();
        const std::int64_t at = begin + e;
        if (in) {
            const int i = ei[at];
            const EdgeWigner<S, T> D(d, at - d0);
            const Quad<T> w = lane_weights<S, T>(weights, at, quad);
            each_degree<S::L>([&](auto degree) {
                constexpr int l = decltype(degree)::value;
                constexpr int keep = S::kept(l, S::M), all = S::kept(l, S::Mout);
                Quad<T> x[2 * l + 1], z[2 * all + 1], v[2 * keep + 1];
#pragma unroll
                for (int k = 0; k <= 2 * l; ++k) {
                    x[k] = load_four(ga + S::node(atoms, i, l, k) + 4 * quad);
                }
#pragma unroll
                for (int m = -all; m <= all; ++m) {
                    z[m + all] = zero_four<T>();
#pragma unroll
                    for (int k = 0; k <= 2 * l; ++k) {
                        add_scaled(z[m + all], D.template at<l>(m, k), x[k]);
                    }
                }
#pragma unroll
                for (int m = -keep; m <= keep; ++m) {
                    const std::int64_t p = S::place_out(edges, e, l, m) + 4 * quad;
                    v[m + keep] = load_four(y + p);
                    add_product(gw, v[m + keep], z[m + all]);
                    v[m + keep] = times(v[m + keep], w);
                    store_four(gy + p, times(z[m + all], w));
                }
                if constexpr (!kIsJet<T>) add_tilt<l, keep, all, 0>(v, z, tx, ty);
            });
        }
        if constexpr (!kIsJet<T>) {
            tx = sum_lanes<share>(tx);
            ty = sum_lanes<share>(ty);
        }
        if constexpr (S::W != S::C) {
            constexpr int lanes = share / S::W;  // of a weight
            const T sum = sum_lanes<lanes>(gw[0] + gw[1] + gw[2] + gw[3]);
            if (in && quad % lanes == 0) gweights[at * S::W + quad / lanes] = sum;
        } else if (in) {
            store_four(gweights + at * S::W + 4 * quad, gw);
        }
        if constexpr (!kIsJet<T>) {
            if (in && quad == 0) {
                tilts[2 * at] += tx;
                tilts[2 * at + 1] += ty;
            }
        }
    }
}

// From go = dE / do: added to gn (atomic) and to tilts, ggains written. The
// atoms as in rotate_sum: the sum of the centre is made in its block. The edges
// of an atom in runs of kEdgeRun, whose tilts are summed over the degrees in
// shared memory (see rotate_sum_reverse for why not where they go).
constexpr int kEdgeRun = 256;
template <class S, class T>
__global__ void gather_rotate_reverse(std::int64_t begin, int edges, std::int64_t atoms,
                                      int first_atom, const int* __restrict__ first,
                                      const int* __restrict__ ej, OnlyIn<T> d,
                                      std::int64_t d0, OnlyIn<T> gains,
                                      OnlyIn<T> n,
                                      OnlyIn<T> go, OnlyOut<T> gn,
                                      OnlyOut<T> ggains, OnlyOut<T> tilts) {
    constexpr int share = S::K / 4, slots = kLanes / share;
    // the lanes from this one on hold the channels of the centre
    constexpr int centre = S::summed ? 0 : S::C / 4;
    __shared__ __align__(16) char room[sizeof(Quad<T>) * sum_rows<T>(2 * S::LI + 1) * kEdgeThreads];
    const auto shared = reinterpret_cast<Quad<T>(*)[kEdgeThreads]>(room);
    const int thread = static_cast<int>(threadIdx.x);
    const int quad = thread % share, slot = thread % kLanes / share;
    const int i = first_atom + static_cast<int>(blockIdx.x);
    const bool to_neighbor = S::summed || quad < centre, to_centre = quad >= centre;
    __shared__ T turned[2][kIsJet<T> ? 1 : kEdgeRun];
    for (int run = first[i]; run < first[i + 1]; run += kEdgeRun) {
        const int from = run + thread / share;
        const int to = first[i + 1] - run < kEdgeRun ? first[i + 1] : run + kEdgeRun;
        each_degree<S::LI>([&](auto degree) {
            constexpr int l = decltype(degree)::value;
            constexpr int keep = S::kept(l, S::M), all = S::kept(l, S::Min);
            Quad<T> sum[2 * l + 1];
#pragma unroll
            for (int k = 0; k <= 2 * l; ++k) sum[k] = zero_four<T>();
            // all lanes of a group stay to the shuffles below
            for (int at = from; at - slot < to; at += kEdgeGroups * slots) {
                const std::int64_t e = at - begin;
                const bool in = at < to;
                T tx = T(0), ty = T(0);
                if (in) {
                    const int j = ej[at];
                    const EndFeatures<S, T> ends(n, atoms, i, j, quad);
                    const EdgeWigner<S, T> D(d, at - d0);
                    Quad<T> z[2 * all + 1], g[2 * keep + 1];
                    {
                        Quad<T> x[2 * l + 1];
#pragma unroll
                        for (int k = 0; k <= 2 * l; ++k) x[k] = ends.row(l, k);
#pragma unroll
                        for (int m = -all; m <= all; ++m) {
                            z[m + all] = zero_four<T>();
#pragma unroll
                            for (int k = 0; k <= 2 * l; ++k) {
                                add_scaled(z[m + all], D.template at<l>(m, k), x[k]);
                            }
                        }
                    }
                    const std::int64_t gain = std::int64_t(at) * (S::kGains * S::K) + 4 * quad;
#pragma unroll
                    for (int a = 0; a <= (S::order_gains ? keep : 0); ++a) {
                        const std::int64_t p = gain + S::gain_row(l, a) * S::K;
                        const Quad<T> scale = load_four(gains + p);
                        Quad<T> gg = zero_four<T>();
#pragma unroll
                        for (int m = -keep; m <= keep; ++m) {
                            if (S::order_gains && m != a && m != -a) continue;
                            const Quad<T> v =
                                load_four(go + S::place_in(edges, e, l, m) + 4 * quad);
                            add_product(gg, v, z[m + all]);
                            g[m + keep] = times(v, scale);
                        }
                        store_four(ggains + p, gg);
                    }
                    if constexpr (!kIsJet<T>) add_tilt<l, keep, all, 0>(g, z, tx, ty);
#pragma unroll
                    for (int k = 0; k <= 2 * l; ++k) {
                        Quad<T> x = zero_four<T>();
#pragma unroll
                        for (int m = -keep; m <= keep; ++m) {
                            add_scaled(x, D.template at<l>(m, k), g[m + keep]);
                        }
                        if (to_centre) {
#pragma unroll
                            for (int c = 0; c < 4; ++c) sum[k][c] += x[c];
                        }
                        if (to_neighbor) {
#pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                add_atomic(gn + S::node(atoms, j, l, k) + 4 * quad + c, x[c]);
                            }
                        }
                    }
                }
                if constexpr (l > 0 && !kIsJet<T>) {
                    tx = sum_lanes<share>(tx);
                    ty = sum_lanes<share>(ty);
                    if (in && quad == 0) {
                        turned[0][at - run] = l > 1 ? turned[0][at - run] + tx : tx;
                        turned[1][at - run] = l > 1 ? turned[1][at - run] + ty : ty;
                    }
                }
            }
            sum_block<2 * l + 1, share, centre>(shared, sum, [&](int k, int q, const Quad<T>& s) {
                const Out<T> p = gn + (S::summed ? atoms * (S::kLab * S::C) : 0) + S::node(atoms, i, l, k) + 4 * q;
#pragma unroll
                for (int c = 0; c < 4; ++c) add_atomic(p + c, s[c]);
            });
        });
        if constexpr (S::LI > 0 && !kIsJet<T>) {
            for (int at = run + thread; at < to; at += kEdgeThreads) {
                tilts[2 * static_cast<std::int64_t>(at)] += turned[0][at - run];
                tilts[2 * static_cast<std::int64_t>(at) + 1] += turned[1][at - run];
            }
        }
        MDAPY_SYNC_BLOCK();
    }
}

}  // namespace mdapy::cuda
