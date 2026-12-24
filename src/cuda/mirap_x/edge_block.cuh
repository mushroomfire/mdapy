// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The edge block of a message layer, forward and in reverse: the rotations of
// edge_kernels.cuh and between them the maps of the orders, products of
// matrices. The edges go through in chunks of whole atoms; the results do not
// depend on the chunks, except the order of the sums over the edges to a
// neighbor.
//
// The reverse needs the outputs y of the maps: kept from the forward pass, or
// computed again chunk by chunk.

#pragma once

#include <cstdint>
#include <vector>

#include "cuda/mirap_x/edge_kernels.cuh"
#include "cuda/mirap_x/edge_shape.h"
#include "cuda/mirap_x/maps.cuh"

namespace mdapy::cuda {

// A run of whole atoms and their edges.
struct EdgeChunk {
    int first_atom, atoms;
    int begin, edges;
};

// Chunks of at most limit edges, more only where one atom has more.
inline std::vector<EdgeChunk> edge_chunks(const int* first, int atoms, int limit) {
    std::vector<EdgeChunk> chunks;
    for (int i = 0; i < atoms;) {
        int k = i + 1;
        while (k < atoms && first[k + 1] - first[i] <= limit) ++k;
        chunks.push_back({i, k - i, first[i], first[k] - first[i]});
        i = k;
    }
    return chunks;
}

// What a chunk reads: gains and weights of the edges (their pointers those of
// edge 0, whether or not the edges before the chunk are there), the maps of
// the orders, of the model's degrees.
template <class T>
struct EdgeInputs {
    std::int64_t atoms;
    const int *first, *i, *j;  // the edges of atom a: first[a] .. first[a + 1] - 1
    const T* wigner;           // edge_wigner of the edges from wigner_begin on
    std::int64_t wigner_begin;
    const T *n, *gains, *weights;
    const LinearMap<T>* maps;
    T* o;   // room, (edges, kRowsIn, K)
    T* gy;  // room, (edges, kRowsOut, C), of the reverse
};

// The maps of the orders on the values of a chunk, o to y, or in reverse gy to
// go. Mark: called with the name of each part as it is launched.
template <class S, class T, class Products, class Mark>
void edge_maps(const EdgeChunk& c, const LinearMap<T>* maps, T* o, T* y, bool reverse,
               Products& products, Mark& mark) {
    if (c.edges == 0) return;
    const std::int64_t edges = c.edges;
    for (int m = 0; m <= S::M; ++m) {
        const int inputs = (S::LI - m + 1) * S::K, outputs = (S::L - m + 1) * S::C;
        const std::int64_t columns = m ? 2 * edges : edges;
        T* a = o + S::before(S::LI, m) * S::K * edges;
        T* b = y + S::before(S::L, m) * S::C * edges;
        if (reverse) {
            products.reverse(maps[m], inputs, columns, b, outputs, a, inputs, false);
        } else {
            products.forward(maps[m], inputs, columns, a, inputs, b, outputs, false);
        }
    }
    mark(reverse ? "maps reverse" : "maps");
}

// y (edges, kRowsOut, C) of a chunk.
template <class S, class T, class Products, class Mark>
void edge_values(const EdgeChunk& c, const EdgeInputs<T>& in, T* y, Products& products,
                 Mark& mark) {
    if (c.edges == 0) return;
    constexpr int per_block = kEdgeRounds * kEdgeGroups * kLanes / (S::K / 4);
    gather_rotate<S, T><<<(c.edges + per_block - 1) / per_block, kEdgeThreads>>>(
        c.begin, c.edges, in.atoms, in.i, in.j, in.wigner, in.wigner_begin, in.gains, in.n, in.o);
    mark("gather_rotate");
    edge_maps<S>(c, in.maps, in.o, y, false, products, mark);
}

// The summed messages of the atoms of a chunk into a.
template <class S, class T, class Mark>
void edge_sums(const EdgeChunk& c, const EdgeInputs<T>& in, const T* y, T* a, Mark& mark) {
    rotate_sum<S, T><<<c.atoms, kEdgeThreads>>>(c.begin, c.edges, in.atoms, c.first_atom, in.first,
                                                in.wigner, in.wigner_begin, in.weights, y, a);
    mark("rotate_sum");
}

// From ga = dE / da the derivatives by the gains and the weights of the edges
// of a chunk; those by the features and by the tilts of the frames (edges, 2)
// are added to gn and tilts.
template <class S, class T, class Products, class Mark>
void edge_reverse(const EdgeChunk& c, const EdgeInputs<T>& in, const T* y, const T* ga, T* gn,
                  T* ggains, T* gweights, T* tilts, Products& products, Mark& mark) {
    if (c.edges == 0) return;
    constexpr int per_block = kEdgeRounds * kEdgeGroups * kLanes / (S::C / 4);
    rotate_sum_reverse<S, T><<<(c.edges + per_block - 1) / per_block, kEdgeThreads>>>(
        c.begin, c.edges, in.atoms, in.i, in.wigner, in.wigner_begin, in.weights, ga, y, in.gy,
        gweights, tilts);
    mark("rotate_sum reverse");
    edge_maps<S>(c, in.maps, in.o, in.gy, true, products, mark);
    gather_rotate_reverse<S, T><<<c.atoms, kEdgeThreads>>>(
        c.begin, c.edges, in.atoms, c.first_atom, in.first, in.j, in.wigner, in.wigner_begin,
        in.gains, in.n, in.o, gn, ggains, tilts);
    mark("gather_rotate reverse");
}

}  // namespace mdapy::cuda
