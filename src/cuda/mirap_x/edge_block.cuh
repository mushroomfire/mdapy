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
#include "cuda/mirap_x/numbers.cuh"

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
    std::int64_t atoms;        // of the sums a and ga
    std::int64_t rows;         // of the features n and gn: the atoms, then their ghosts
    const int *first, *i, *j;  // the edges of atom a: first[a] .. first[a + 1] - 1
    In<T> wigner;              // edge_wigner of the edges from wigner_begin on
    std::int64_t wigner_begin;
    In<T> n, gains, weights;
    const LinearMap<Plain<T>>* maps;
    Out<T> o;   // room, (edges, kRowsIn, K)
    Out<T> gy;  // room, (edges, kRowsOut, C), of the reverse
};

// The maps of the orders on the values of a chunk, o to y, or in reverse gy to
// go. Mark: called with the name of each part as it is launched.
template <class S, class T, class Products, class Mark>
void edge_maps(const EdgeChunk& c, const LinearMap<Plain<T>>* maps, Out<T> o, Out<T> y, bool reverse,
               Products& products, Mark& mark) {
    if (c.edges == 0) return;
    const std::int64_t edges = c.edges;
    for (int m = 0; m <= S::M; ++m) {
        const int inputs = (S::LI - m + 1) * S::K, outputs = (S::L - m + 1) * S::C;
        const std::int64_t columns = m ? 2 * edges : edges;
        const Out<T> a = o + S::before(S::LI, m) * S::K * edges;
        const Out<T> b = y + S::before(S::L, m) * S::C * edges;
        if (reverse) {
            products.reverse(maps[m], inputs, columns, b, outputs, a, inputs, false);
        } else {
            products.forward(maps[m], inputs, columns, a, inputs, b, outputs, false);
        }
    }
    mark(reverse ? "maps reverse" : "maps");
}

// The inputs o of the maps of a chunk.
template <class S, class T, class Mark>
void edge_inputs(const EdgeChunk& c, const EdgeInputs<T>& in, Mark& mark) {
    if (c.edges == 0) return;
    constexpr int per_block = kEdgeRounds * kEdgeGroups * kLanes / (S::K / 4);
    gather_rotate<S, T><<<(c.edges + per_block - 1) / per_block, kEdgeThreads>>>(
        c.begin, c.edges, in.rows, in.i, in.j, in.wigner, in.wigner_begin, in.gains, in.n, in.o);
    mark("gather_rotate");
}

// Their outputs y (edges, kRowsOut, C).
template <class S, class T, class Products, class Mark>
void edge_values(const EdgeChunk& c, const EdgeInputs<T>& in, Out<T> y, Products& products,
                 Mark& mark) {
    edge_inputs<S, T>(c, in, mark);
    edge_maps<S, T>(c, in.maps, in.o, y, false, products, mark);
}

// The summed messages of the atoms of a chunk into a.
template <class S, class T, class Mark>
void edge_sums(const EdgeChunk& c, const EdgeInputs<T>& in, In<T> y, Out<T> a, Mark& mark) {
    rotate_sum<S, T><<<c.atoms, kEdgeThreads>>>(c.begin, c.edges, in.atoms, c.first_atom, in.first,
                                                in.wigner, in.wigner_begin, in.weights, y, a);
    mark("rotate_sum");
}

// From ga = dE / da the derivatives gy by the outputs of the maps and those by the
// weights of the edges of a chunk; those by the tilts of the frames (edges, 2)
// are added to tilts, not with Jets.
template <class S, class T, class Mark>
void edge_reverse_sums(const EdgeChunk& c, const EdgeInputs<T>& in, In<T> y, In<T> ga,
                       Out<T> gweights, Out<T> tilts, Mark& mark) {
    if (c.edges == 0) return;
    constexpr int per_block = kEdgeRounds * kEdgeGroups * kLanes / (S::C / 4);
    rotate_sum_reverse<S, T><<<(c.edges + per_block - 1) / per_block, kEdgeThreads>>>(
        c.begin, c.edges, in.atoms, in.i, in.wigner, in.wigner_begin, in.weights, ga, y, in.gy,
        gweights, tilts);
    mark("rotate_sum reverse");
}

// From the derivatives go by the inputs of the maps those by the gains; those by the
// features and by the tilts are added to gn and tilts.
template <class S, class T, class Mark>
void edge_reverse_inputs(const EdgeChunk& c, const EdgeInputs<T>& in, In<T> go, Out<T> gn,
                         Out<T> ggains, Out<T> tilts, Mark& mark) {
    if (c.edges == 0) return;
    gather_rotate_reverse<S, T><<<c.atoms, kEdgeThreads>>>(
        c.begin, c.edges, in.rows, c.first_atom, in.first, in.j, in.wigner, in.wigner_begin,
        in.gains, in.n, go, gn, ggains, tilts);
    mark("gather_rotate reverse");
}

// The same from gy. The room o is written over.
template <class S, class T, class Products, class Mark>
void edge_reverse_values(const EdgeChunk& c, const EdgeInputs<T>& in, Out<T> gn, Out<T> ggains,
                         Out<T> tilts, Products& products, Mark& mark) {
    edge_maps<S, T>(c, in.maps, in.o, in.gy, true, products, mark);
    edge_reverse_inputs<S, T>(c, in, in.o, gn, ggains, tilts, mark);
}

// Both.
template <class S, class T, class Products, class Mark>
void edge_reverse(const EdgeChunk& c, const EdgeInputs<T>& in, In<T> y, In<T> ga, Out<T> gn,
                  Out<T> ggains, Out<T> gweights, Out<T> tilts, Products& products, Mark& mark) {
    edge_reverse_sums<S, T>(c, in, y, ga, gweights, tilts, mark);
    edge_reverse_values<S, T>(c, in, gn, ggains, tilts, products, mark);
}

}  // namespace mdapy::cuda
