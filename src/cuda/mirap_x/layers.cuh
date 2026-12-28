// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The equivariant message layers of MIRAP-X (calculators/mirap.h,
// MirapEquivariant) over the numbers T of numbers.cuh: forward from the
// features h^0 of the atoms to those of the fitting net, and in reverse. With
// float and double, energies' derivatives by h^0 and by the edges; with Jets,
// along a direction of the atoms, those by h^0 and by the parameters.
//
// Memory: of each layer the features after its messages are kept (h1), the
// rest is computed again from them. The edges go through in chunks of whole
// atoms. The outputs of the maps of the orders, the most of the work, are kept
// for as many chunks as the room for them holds (Kept) and computed again in the
// reverse for the others; so are the Wigner matrices, for all edges or for none.
// The results do not depend on what is kept. Where the memory is short all the same, as
// others take it too, less is kept: what a computation cannot do without comes first
// (Kept::necessary).
//
// The two passes of a training share what is kept: the values of the Jets of the
// second are the numbers of the first. Its outputs of the maps, and in the reverse
// those of their transposes, are computed once where they are kept.
//
// Both passes are cut where a layer reads the normalized features n of the neighbors:
// forward into parts, each of which ends with those of the next layer, backward into
// parts that end with dE / dn of one. There, and only there, an atom needs numbers of
// others. Of a process with ghosts (edges), whose atoms alone go through the layers, the
// ghosts' n come from their atoms after each part forward, and their dE / dn go to these
// after each part backward: moved. n and dE / dn have rows for them, after the atoms.
//
// The first layer reads features of degree 0 alone, the others being zero: its
// edge block has the one map that is left of those (EdgeShape::LI).

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "calculators/mirap.h"
#include "cuda/mirap_x/blas.h"
#include "cuda/mirap_x/edge_block.cuh"
#include "cuda/mirap_x/edge_frame.cuh"
#include "cuda/mirap_x/maps.cuh"
#include "cuda/mirap_x/net_kernels.cuh"
#include "cuda/mirap_x/numbers.cuh"

namespace mdapy::cuda {

constexpr int kChunkEdges = 32768;  // of a chunk, where the memory allows
constexpr int kLeastEdges = 2048;

// A number of the environment, or otherwise.
inline double environment(const char* name, double otherwise) {
    const char* text = std::getenv(name);
    return text == nullptr || *text == '\0' ? otherwise : std::atof(text);
}

constexpr int padded(int n) { return (n + 3) / 4 * 4; }

// The products by cuBLAS where it is there, else by MDAPY's own; those of Jets
// two, of the values and of the derivatives.
template <class R>
struct Maps {
    BlasLibrary* blas = nullptr;
    void forward(const LinearMap<R>& map, int inputs, std::int64_t columns, const R* x,
                 std::int64_t ldx, R* y, std::int64_t ldy, bool add) {
        if (blas != nullptr) {
            BlasMaps<R>{*blas}.forward(map, inputs, columns, x, ldx, y, ldy, add);
        } else {
            TiledMaps<R>{}.forward(map, inputs, columns, x, ldx, y, ldy, add);
        }
    }
    void reverse(const LinearMap<R>& map, int inputs, std::int64_t columns, const R* gy,
                 std::int64_t ldy, R* gx, std::int64_t ldx, bool add) {
        if (blas != nullptr) {
            BlasMaps<R>{*blas}.reverse(map, inputs, columns, gy, ldy, gx, ldx, add);
        } else {
            TiledMaps<R>{}.reverse(map, inputs, columns, gy, ldy, gx, ldx, add);
        }
    }
    void forward(const LinearMap<R>& map, int inputs, std::int64_t columns, JetsIn<R> x,
                 std::int64_t ldx, JetsOut<R> y, std::int64_t ldy, bool add) {
        forward(map, inputs, columns, x.v, ldx, y.v, ldy, add);
        forward(map, inputs, columns, x.d, ldx, y.d, ldy, add);
    }
    void reverse(const LinearMap<R>& map, int inputs, std::int64_t columns, JetsIn<R> gy,
                 std::int64_t ldy, JetsOut<R> gx, std::int64_t ldx, bool add) {
        reverse(map, inputs, columns, gy.v, ldy, gx.v, ldx, add);
        reverse(map, inputs, columns, gy.d, ldy, gx.d, ldx, add);
    }
    // bar (outputs, pitch) += the derivative of sum gy x^T over the columns:
    // the gradient by the weights of y = W x, by the gemm alone.
    void gradient(int inputs, int outputs, std::int64_t columns, JetsIn<R> x, std::int64_t ldx,
                  JetsIn<R> gy, std::int64_t ldy, R* bar, int pitch) {
        if (columns == 0) return;
        const int n = static_cast<int>(columns), lx = static_cast<int>(ldx), ly = static_cast<int>(ldy);
        BlasMaps<R> by{*blas};
        by.gemm(0, 1, inputs, outputs, n, x.v, lx, gy.d, ly, bar, pitch, true);
        by.gemm(0, 1, inputs, outputs, n, x.d, lx, gy.v, ly, bar, pitch, true);
    }
    // bar (outputs) += the sums of the columns of g, ones: a row of ones, ldo
    // apart.
    void sums(int outputs, std::int64_t columns, const R* ones, std::int64_t ldo, const R* g,
              std::int64_t ldg, R* bar) {
        if (columns == 0) return;
        BlasMaps<R>{*blas}.gemm(0, 1, 1, outputs, static_cast<int>(columns), ones, static_cast<int>(ldo),
                                g, static_cast<int>(ldg), bar, 1, true);
    }
};

// The parameters on the device, or their gradient in the same places.
template <class S, class R>
struct LayerWeights {
    LinearMap<R> radial, gains, att_edge, att_i, att_j, maps[S::M + 1], mix[S::L + 1],
        vec[S::L + 1], ffn1, ffn2, gate;
    const R *radial_i, *radial_j, *att_w, *att_b, *mix_b, *pre, *prod, *norm, *path_w, *ffn1_b;
};
template <class S, class R>
struct NetWeights {
    std::vector<LayerWeights<S, R>> layers;
    const R* out = nullptr;
    // the products: the terms of a path that differ by the order of two
    // features of one degree as one
    const int* term_places = nullptr;
    const R* term_values = nullptr;
    int terms = 0, paths = 0;
    int basis = 0, hidden = 0, ffn = 0;

    // The numbers of x to packed.add(place, numbers, alignment) and
    // packed.add(place, indices); each matrix a second time transposed where
    // MDAPY's own products need it.
    template <class Packed>
    void describe(const calculators::MirapEquivariant& x, Packed& packed, bool transposed = true) {
        layers.assign(x.layers.size(), {});
        basis = x.basis;
        hidden = x.hidden;
        ffn = x.ffn;
        constexpr int C = S::C, L = S::L;
        const int H = hidden, F = ffn;
        const auto map = [&](LinearMap<R>& to, const std::vector<double>& w, int out, int in,
                             const std::vector<double>* bias = nullptr) {
            // (out, in), the bias one input more, padded to whole quads
            const int all = bias != nullptr ? hidden_pitch(in) : padded(in);
            std::vector<double> a(static_cast<std::size_t>(out) * all, 0.0), t(a.size());
            for (int o = 0; o < out; ++o) {
                for (int i = 0; i < all; ++i) {
                    const auto at = static_cast<std::size_t>(o);
                    const double v = i < in ? w[at * in + i]
                                     : bias != nullptr && i == in ? (*bias)[at]
                                                                  : 0.0;
                    a[at * all + i] = v;
                    t[static_cast<std::size_t>(i) * out + o] = v;
                }
            }
            to.in = all;
            to.out = out;
            to.w_t = nullptr;
            packed.add(&to.w, a, 4);
            if (transposed) packed.add(&to.w_t, t, 4);
        };
        const auto numbers = [&](const R** to, const std::vector<double>& v) { packed.add(to, v, 4); };
        const auto top = [](const std::vector<double>& v, std::size_t n) {
            return std::vector<double>(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(n));
        };
        for (std::size_t k = 0; k < layers.size(); ++k) {
            const calculators::MirapEquivariant::Layer& from = x.layers[k];
            LayerWeights<S, R>& to = layers[k];
            map(to.radial, from.radial_w, H, basis);
            numbers(&to.radial_i, from.radial_i);
            numbers(&to.radial_j, from.radial_j);
            if (k == 0) {  // the gains of degree 0 alone
                const auto rows = static_cast<std::size_t>(2 * C);
                const std::vector<double> bias = top(from.gains_b, rows);
                map(to.gains, top(from.gains_w, rows * H), 2 * C, H, &bias);
            } else {
                map(to.gains, from.gains_w, (L + 1) * 2 * C, H, &from.gains_b);
            }
            map(to.att_edge, from.att_edge, H, H, &from.att_b);
            map(to.att_i, from.att_i, H, C);
            map(to.att_j, from.att_j, H, C);
            numbers(&to.att_w, from.att_w);
            numbers(&to.att_b, from.att_wb);
            for (int m = 0; m <= S::M; ++m) {
                map(to.maps[m], from.maps[static_cast<std::size_t>(m)], (L - m + 1) * C,
                    (L - m + 1) * 2 * C);
            }
            for (int l = 0; l <= L; ++l) {
                map(to.mix[l], from.mix[static_cast<std::size_t>(l)], C, C);
                if (l > 0) map(to.vec[l], from.vec[static_cast<std::size_t>(l)], C, C);
            }
            numbers(&to.mix_b, from.mix_b);
            numbers(&to.pre, from.pre);
            numbers(&to.prod, from.prod);
            numbers(&to.norm, from.norm);
            numbers(&to.path_w, from.path_w);
            map(to.ffn1, from.ffn1_w, F, C);
            numbers(&to.ffn1_b, from.ffn1_b);
            map(to.ffn2, from.ffn2_w, C, F, &from.ffn2_b);
            map(to.gate, from.gate_w, L * C, F, &from.gate_b);
        }
        numbers(&out, x.out);
        paths = static_cast<int>(x.paths.size() / 3);
    }
    template <class Packed>
    void describe_products(const calculators::MirapEquivariant& x, Packed& packed) {
        std::map<std::vector<int>, double> sums;
        for (std::size_t t = 0; t < x.gaunt.size(); ++t) {
            const int p = x.gaunt_at[4 * t];
            const int* l = &x.paths[static_cast<std::size_t>(3 * p)];
            int a = l[0] * l[0] + x.gaunt_at[4 * t + 1], b = l[1] * l[1] + x.gaunt_at[4 * t + 2];
            if (a > b) std::swap(a, b);
            sums[{p, a, b, l[2] * l[2] + x.gaunt_at[4 * t + 3]}] += x.gaunt[t];
        }
        std::vector<int> places;
        std::vector<double> values;
        for (const auto& [at, value] : sums) {
            places.insert(places.end(), at.begin(), at.end());
            values.push_back(value);
        }
        terms = static_cast<int>(values.size());
        packed.add(&term_places, places);
        packed.add(&term_values, values);
    }
};

// Whether there are kernels for layers of these sizes; else the reason.
inline std::string equivariant_refusal(int channels, int l_max, int orders, int heads, int basis,
                                       int hidden, int ffn) {
    if (basis > kMaxBasis || hidden % 4 != 0 || ffn % 4 != 0) {
        return "MIRAP-X on the device takes at most " + std::to_string(kMaxBasis) +
               " radial functions and hidden widths that are multiples of 4";
    }
    if (channels == 64 && l_max == 4 && orders == 4 && heads == 4) return "";
    return "MIRAP-X on the device has kernels for 64 channels to degree and order 4 with 4 heads, not " +
           std::to_string(channels) + " channels to degree " + std::to_string(l_max) + " and order " +
           std::to_string(orders) + " with " + std::to_string(heads) + " heads";
}
using EquivariantShape = EdgeShape<4, 4, 64, false, false, 4>;

// Whether there was memory for n numbers in b, whose contents are lost.
template <class T>
bool offered(Store<T>& b, std::size_t n) {
    b.release();
    try {
        b.resize(n);
    } catch (const OutOfMemory&) {
        return false;
    }
    return true;
}

// What is kept to save time: the outputs of the maps of the orders, for each layer
// and chunk of edges, and the Wigner matrices of the edges, those of the Jets too.
template <class R>
struct Kept {
    // the outputs, their derivatives (Jets), and the outputs of the transposes
    enum Kind { kValues, kSlopes, kTransposed, kKinds };
    // A layer: the numbers of an edge in its outputs and in its inputs, and the
    // multiplications of a map or its transpose.
    struct Sizes {
        std::size_t outputs, inputs;
        double work;
    };

    std::vector<EdgeChunk> chunks;
    std::vector<std::vector<std::int64_t>> at[kKinds];  // the place, or -1
    // whether the first pass of a training has left them for the second
    bool values = false, transposed = false;

    Store<R> wigner;
    Store<Jet<R, 1>> wigner_jets;
    bool all_wigner = true;  // may be kept, those of all edges
    bool turned = false;     // are kept, of one pass at least
    int yields = 0;          // how often what was kept had to go

    // Before a computation of n atoms: in another run, or of another system, as much
    // may be kept as at first.
    void begin(std::int64_t run, std::int64_t n) {
        if (run == run_ && 8 * n <= 9 * atoms_ && 9 * n >= 8 * atoms_) return;
        run_ = run;
        atoms_ = n;
        most_ = std::numeric_limits<std::size_t>::max();
        all_wigner = true;
        yielded_ = false;
    }

    // Makes the room that the computation cannot do without. Where the memory is
    // short, what is kept goes, and half of it is kept from then on, nothing after a
    // second time: else each step would keep as much and fail again.
    template <class F>
    void necessary(F make) {
        try {
            make();
        } catch (const OutOfMemory&) {
            if (memory_.size() == 0 && !turned) throw;
            const bool again = std::exchange(yielded_, true);
            if (again || memory_.size() == 0) all_wigner = false;
            most_ = again ? 0 : memory_.size() / 2;
            ++yields;
            forget();
            make();
        }
    }

    // Gives back the outputs, or all that is kept.
    void release() {
        memory_.release();
        for (auto& of : at) of.clear();
        values = transposed = false;
    }
    void forget() {
        release();
        wigner.release();
        wigner_jets.release();
        turned = false;
    }
    bool has(Kind kind, std::size_t layer, std::size_t chunk) const {
        return !at[kind].empty() && at[kind][layer][chunk] >= 0;
    }
    R* place(Kind kind, std::size_t layer, std::size_t chunk) {
        return memory_.data() + at[kind][layer][chunk];
    }

    // The places in at most room numbers of new memory, for a share keep of all.
    // Of a training (two passes) what saves the most work for its memory comes
    // first. An output saves its product in the reverse of the first pass and in
    // both directions of the second; its derivative and a transposed one save one.
    void plan(const std::vector<Sizes>& layers, bool two_passes, double keep, std::size_t room) {
        struct Part {
            Kind kind;
            std::size_t layer, numbers;
            double worth;
        };
        std::vector<Part> parts;
        std::size_t all = 0, edges = 0;
        for (const EdgeChunk& c : chunks) edges += static_cast<std::size_t>(c.edges);
        for (std::size_t k = 0; k < layers.size(); ++k) {
            const Sizes& s = layers[k];
            const double work = s.work, y = static_cast<double>(s.outputs), o = static_cast<double>(s.inputs);
            parts.push_back({kValues, k, s.outputs, 3 * work / y});
            if (!two_passes) continue;
            parts.push_back({kSlopes, k, s.outputs, work / y});
            parts.push_back({kTransposed, k, s.inputs, work / o});
        }
        for (const Part& part : parts) all += edges * part.numbers;
        if (two_passes) {
            std::stable_sort(parts.begin(), parts.end(),
                             [](const Part& a, const Part& b) { return a.worth > b.worth; });
        }
        const std::size_t wanted =
            std::min(static_cast<std::size_t>(std::min(keep, 1.0) * static_cast<double>(all)), most_);
        if (keep > 0.0 && wanted > memory_.size()) {
            // with some more, as the pairs come and go
            const std::size_t most = std::min({wanted + wanted / 32, memory_.size() + room, most_});
            if (most > memory_.size() + memory_.size() / 32 && !offered(memory_, most)) {
                // refused though it seemed free: half of it, or none
                most_ = offered(memory_, most / 2) ? most / 2 : 0;
            }
        }
        const std::size_t limit = std::min(wanted, memory_.size());
        for (auto& of : at) of.assign(layers.size(), std::vector<std::int64_t>(chunks.size(), -1));
        std::size_t used = 0;
        for (const Part& part : parts) {
            for (std::size_t c = 0; c < chunks.size(); ++c) {
                const std::size_t size = static_cast<std::size_t>(chunks[c].edges) * part.numbers;
                if (used + size > limit) continue;
                at[part.kind][part.layer][c] = static_cast<std::int64_t>(used);
                used += size;
            }
        }
        values = transposed = false;
    }

private:
    Store<R> memory_;
    // the run and its atoms, the most outputs to keep, whether all had to go once
    std::int64_t run_ = -1, atoms_ = 0;
    std::size_t most_ = std::numeric_limits<std::size_t>::max();
    bool yielded_ = false;
};

template <class S, class T>
class Layers {
    using R = Plain<T>;
    static constexpr bool kJets = kIsJet<T>;
    // the shape of the first layer
    using First = EdgeShape<S::L, 0, S::C, false, false, S::W, 0, S::Md>;
    static constexpr int kFeatures = S::kLab * S::C;  // of an atom
    static constexpr int kScales = (S::L + 1) * S::C;
    static_assert(S::C % kLanes == 0);
    using Kind = typename Kept<R>::Kind;

public:
    using Weights = NetWeights<S, R>;
    Maps<R> maps;
    double keep = 1.0;    // the share of the outputs of the maps to keep
    int chunk = kChunkEdges;
    Kept<R>* kept = &own_kept_;  // that of both passes in a training

    // The lists of the edges of n atoms, those of atom i first[i] .. first[i + 1] -
    // 1, and room for their numbers, for the caller to fill: i, j, rij, radial, chi
    // and norm (and back, its own). ghosts: the atoms after them that are neighbors alone.
    const NetEdges<T>& edges(std::int64_t n, std::vector<int>& first, int basis, double cutoff,
                             std::int64_t ghosts = 0) {
        host_first_.swap(first);
        ghosts_ = ghosts;
        rows_ = n + ghosts;
        edges_ = host_first_[static_cast<std::size_t>(n)];
        const auto un = static_cast<std::size_t>(n), e = static_cast<std::size_t>(edges_);
        const int pitch = padded(basis);
        const std::size_t rows = un + static_cast<std::size_t>(ghosts);
        if (un > planned_atoms_ || rows > planned_rows_ || e > planned_edges_) {
            // more of all else than when what is kept was given what was free
            kept->release();
            planned_atoms_ = un;
            planned_rows_ = rows + static_cast<std::size_t>(ghosts) / 32;
            planned_edges_ = e + e / 32;
        }
        kept->necessary([&] {
            first_.resize(un + 1);
            for (Buffer<int>* b : {&i_, &j_, &back_}) b->resize(e);
            rij_.resize(3 * e);
            radial_.resize(e * pitch);
            chi_.resize(e);
            norm_.resize(un);
            if constexpr (!kJets) {
                g_radial_.resize(e * pitch);
                g_chi_.resize(e);
                g_norm_.resize(un);
                tilts_.resize(2 * e);
            }
            weights_.resize(e * S::W);
        });
        first_.upload(host_first_.data(), un + 1);
        view_ = {first_.data(), i_.data(), j_.data(), back_.data(), rij_.data(), radial_.data(),
                 chi_.data(), norm_.data(), g_radial_.data(), g_chi_.data(), g_norm_.data(),
                 tilts_.data(), basis, pitch, static_cast<R>(cutoff), static_cast<R>(1.0 / cutoff)};
        return view_;
    }

    // Room for the features h^0 of n atoms, (n, C), which forward reads and
    // backward again.
    Out<T> inputs(std::int64_t n) {
        kept->necessary([&] { first_h_.resize(static_cast<std::size_t>(n) * S::C); });
        return first_h_.data();
    }

    // Gives back what is kept and the rooms of the chunks, whose size the next plan
    // chooses anew.
    void release() {
        kept->forget();
        for (Store<T>* b : {&o_, &y_, &gy_, &gains_, &ggains_, &gweights_, &ez_, &eh_, &az_, &gez_, &gaz_,
                            &scores_, &ah_}) {
            b->release();
        }
        rooms_ = planned_atoms_ = planned_rows_ = planned_edges_ = 0;
    }

    // Before forward, all rooms: of these layers alone, or with those of the second
    // pass of a training, whose edges must be there too.
    void plan(const Weights& w, std::int64_t n) {
        kept->necessary([&] {
            reserve(w, n);
            reserve_chunks(cut(n, 1, rooms_));
        });
        std::size_t room = free_memory().room / sizeof(R);
        hold_wigner(room);
        kept->plan(sizes(), false, keep, room);
    }
    template <class Second>
    void plan(const Weights& w, std::int64_t n, Second& second) {
        kept->necessary([&] {
            reserve(w, n);
            second.reserve(w, n);
            // (a Jet is two numbers)
            const int limit = cut(n, 3, rooms_ + 2 * second.rooms_);
            reserve_chunks(limit);
            second.reserve_chunks(limit);
        });
        std::size_t room = 0;
        int yields = 0;
        do {  // again where the matrices of the first pass had to go for the second
            yields = kept->yields;
            room = free_memory().room / sizeof(R);
            hold_wigner(room);
            second.hold_wigner(room);
        } while (kept->yields != yields);
        kept->plan(sizes(), true, keep, room);
    }

    // The features n that layer k reads, or dE / dn, of the atoms and then the ghosts: for
    // each degree l to degrees_read(k), those above it zero, (rows_, 2 l + 1, C).
    static constexpr int degrees_read(int k) { return k == 0 ? 0 : S::L; }
    Out<T> moved(bool back, int l) {
        return (back ? gn_ : n_).data() + S::node(rows_, 0, l, 0);
    }

    // Of a process that has ghosts alone, which may be passed on: in place of edges and
    // plan the room for that, and in place of each part of backward zeros.
    void ghosts_alone(std::int64_t ghosts) {
        rows_ = ghosts;
        kept->necessary([&] {
            n_.resize(numbers(ghosts));
            gn_.resize(numbers(ghosts));
        });
    }
    void nothing_back() { gn_.zero(); }

    // After plan.
    void forward(std::int64_t n, const std::int32_t* species, OutputPlace place, Out<T> out) {
        const std::size_t layers = w_->layers.size();
        for (std::size_t part = 0; part <= layers; ++part) forward(part, n, species, place, out);
    }

    // One of its parts, 0 .. layers, one after the other: the messages of the layer
    // before and what follows them, then the normalized features that layer `part`
    // reads, or after the last layer the output.
    void forward(std::size_t part, std::int64_t n, const std::int32_t* species, OutputPlace place,
                 Out<T> out) {
        const Weights& w = *w_;
        if (part == 0) {
            species_ = species;
            if (keep_wigner_) wigner(0, edges_);
        } else {
            const std::size_t k = part - 1;
            const LayerWeights<S, R>& y = w.layers[k];
            const Out<T> a = sums(k, n);
            ghost_features(k, n, true);
            messages(n, k, false);
            const Out<T> h1 = features(k, n);
            copy_numbers(h1, In<T>(h_.data()), numbers(n));
            for (int l = 0; l <= S::L; ++l) {
                const std::int64_t at = S::node(n, 0, l, 0);
                maps.forward(y.mix[l], S::C, n * (2 * l + 1), a + at, S::C, h1 + at, S::C, true);
            }
            node_bias<S, T><<<atoms(n), S::C>>>(n, y.mix_b, h1);
            MDAPY_LAUNCHED();
        }
        features_before(part, n);
        if (part < w.layers.size()) {
            node_normalize<S, T><<<atoms(n), S::C>>>(n, h_.data(), w.layers[part].pre, rows_,
                                                     n_.data());
            MDAPY_LAUNCHED();
            return;
        }
        node_output<S, T><<<atoms(n), S::C>>>(n, place, h_.data(), w.out, out);
        MDAPY_LAUNCHED();
        checked();
        if constexpr (!kJets) kept->values = true;
    }

    // After forward, from dE / d out: dE / d h^0, (n, C), its address; and the
    // derivatives by the edges into those of their view, or with Jets those by the
    // parameters added to bar.
    Out<T> backward(std::int64_t n, OutputPlace place, In<T> out_bar, const Weights* bar = nullptr) {
        const std::size_t layers = w_->layers.size();
        for (std::size_t part = 0; part <= layers; ++part) backward(part, n, place, out_bar, bar);
        return gh_.data();
    }

    // One of its parts, 0 .. layers, one after the other: from dE / d out, or from
    // dE / dn of the layer of the part before, to dE / dn of the layer before that,
    // or after the first layer to dE / d h^0, the address returned.
    Out<T> backward(std::size_t part, std::int64_t n, OutputPlace place, In<T> out_bar,
                    const Weights* bar = nullptr) {
        const Weights& w = *w_;
        const std::size_t layers = w.layers.size();
        if (part == 0) {
            if constexpr (!kJets) {
                g_radial_.zero();
                g_chi_.zero();
                g_norm_.zero();
                tilts_.zero();
            }
            node_output_reverse<S, T><<<atoms(n), S::C>>>(n, place, h_.data(), w.out, out_bar,
                                                          gh_.data(), scale_bar_.data());
            MDAPY_LAUNCHED();
            if constexpr (kJets) atom_sums(n, kScales, scale_bar_.data(), bar->out);
            // h2_, v_, gate_, z_ and hid_ are those of the last layer
        } else {
            const std::size_t k = layers - part;
            node_normalize_reverse<S, T><<<atoms(n), S::C>>>(n, h_.data(), w.layers[k].pre, rows_,
                                                             gn_.data(), gh_.data(), scale_bar_.data());
            MDAPY_LAUNCHED();
            if constexpr (kJets) atom_sums(n, kScales, scale_bar_.data(), bar->layers[k].pre);
            // gh_ = dE / d (the features before layer k) from here on
        }
        if (part == layers) {
            checked();
            kept->transposed = !kJets;
            if constexpr (kJets) kept->values = false;
            return gh_.data();
        }
        const std::size_t k = layers - 1 - part;
        const LayerWeights<S, R>& y = w.layers[k];
        update_reverse(k, n, bar);
        if constexpr (kJets) {
            const LayerWeights<S, R>& to = bar->layers[k];
            for (int l = 0; l <= S::L; ++l) {
                const std::int64_t at = S::node(n, 0, l, 0);
                maps.gradient(S::C, S::C, n * (2 * l + 1), sums(k, n) + at, S::C, gh_.data() + at,
                              S::C, out_of(to.mix[l].w), to.mix[l].in);
            }
            atom_sums(n, S::C, gh_.data().d, to.mix_b);
        }
        for (int l = 0; l <= S::L; ++l) {
            const std::int64_t at = S::node(n, 0, l, 0);
            maps.reverse(y.mix[l], S::C, n * (2 * l + 1), gh_.data() + at, S::C, ga_.data() + at,
                         S::C, false);
        }
        features_before(k, n);
        node_normalize<S, T><<<atoms(n), S::C>>>(n, h_.data(), y.pre, rows_, n_.data());
        MDAPY_LAUNCHED();
        ghost_features(k, n, false);
        messages(n, k, true, bar);
        return gh_.data();
    }

    // The parts of plan. The room of the atoms.
    void reserve(const Weights& w, std::int64_t n) {
        w_ = &w;
        const auto un = static_cast<std::size_t>(n);
        const std::size_t all = numbers(n), count = w_->layers.size();
        const auto more = static_cast<std::size_t>(ghosts_);
        const int hidden = w_->hidden, ffn = w_->ffn;
        first_h_.resize(un * S::C);
        h1_.resize(all * count);
        for (Store<T>* b : {&h_, &h2_, &v_, &gh_, &ga_}) b->resize(all);
        for (Store<T>* b : {&n_, &gn_}) b->resize(all + more * kFeatures);
        ghost_n_.resize(more * (S::C + (count - 1) * kFeatures));
        a_.resize(kJets ? all * count : all);
        z_.resize(un * ffn);
        gz_.resize(un * ffn);
        hid_.resize(un * hidden_pitch(ffn));
        gate_.resize(un * S::L * S::C);
        ggate_.resize(un * S::L * S::C);
        for (Store<T>* b : {&part_i_, &g_i_}) b->resize(un * hidden);
        for (Store<T>* b : {&part_j_, &g_j_}) b->resize((un + more) * hidden);
        if constexpr (kJets) {
            scale_bar_.resize(un * kScales);
            path_bar_.resize(un * std::max(w_->paths, 1) * S::C);
            for (Buffer<R>* b : {&e_i_, &e_j_}) b->resize(un * hidden);
            if (ones_.size() < un) {
                const std::vector<R> ones(un, R(1));
                ones_.upload(ones.data(), un);
            }
        }
    }

    // The room of a chunk of those of kept, cut for limit edges.
    void reserve_chunks(int limit) {
        const int hidden = w_->hidden;
        const std::size_t most = largest_chunk();
        const std::size_t before = std::exchange(rooms_, 0);  // until all have theirs
        o_.resize(most * S::kRowsIn * S::K);
        y_.resize(most * S::kRowsOut * S::C);
        gy_.resize(most * S::kRowsOut * S::C);
        gains_.resize(most * S::kGains * S::K);
        ggains_.resize(most * S::kGains * S::K);
        gweights_.resize(most * S::W);
        ez_.resize(most * hidden);
        eh_.resize(most * hidden_pitch(hidden));
        az_.resize(most * hidden);
        gez_.resize(most * hidden);
        gaz_.resize(most * hidden);
        if constexpr (kJets) {
            scores_.resize(most * S::W);
            ah_.resize(most * hidden_pitch(hidden));
        }
        rooms_ = std::max(before, std::min(static_cast<std::size_t>(limit), planned_edges_));
    }

    // The Wigner matrices of all edges where room numbers R hold them, taken from
    // it; else those of a chunk.
    void hold_wigner(std::size_t& room) {
        const std::size_t groups = (static_cast<std::size_t>(edges_) + kGroup - 1) / kGroup;
        const std::size_t turned = groups * kGroup * S::kWigner;
        const std::size_t one = (largest_chunk() + kGroup) * S::kWigner;
        const std::size_t each = sizeof(T) / sizeof(R);
        Store<T>& held = matrices();
        keep_wigner_ = keep > 0.0 && kept->all_wigner &&
                       (turned <= held.size() || (turned + turned / 8) * each < room);
        if (keep_wigner_ && turned > held.size()) {
            kept->all_wigner = keep_wigner_ = offered(held, turned);
            if (keep_wigner_) room -= turned * each;
        }
        if (keep_wigner_) {
            kept->turned = true;
        } else {
            kept->necessary([&] { held.resize(std::max(one, held.size())); });
        }
    }

private:
    template <class, class>
    friend class Layers;  // the second pass

    Store<T>& matrices() {
        if constexpr (kJets) {
            return kept->wigner_jets;
        } else {
            return kept->wigner;
        }
    }
    static unsigned atoms(std::int64_t n) { return static_cast<unsigned>(n); }
    static std::size_t numbers(std::int64_t n) { return static_cast<std::size_t>(n) * kFeatures; }
    Out<T> features(std::size_t k, std::int64_t n) {
        return h1_.data() + static_cast<std::int64_t>(k) * n * kFeatures;
    }
    // the sums of the messages of layer k: with Jets each layer has its own
    Out<T> sums(std::size_t k, std::int64_t n) {
        return a_.data() + (kJets ? static_cast<std::int64_t>(k) * n * kFeatures : 0);
    }
    // The n of the ghosts that layer k reads, which came after the part before: kept for
    // the reverse, or back in n_, whose room update takes meanwhile.
    void ghost_features(std::size_t k, std::int64_t n, bool keep_them) {
        if (ghosts_ == 0) return;
        const std::int64_t before = k == 0 ? 0 : S::C + (static_cast<std::int64_t>(k) - 1) * kFeatures;
        const Out<T> held = ghost_n_.data() + ghosts_ * before;
        for (int l = 0; l <= degrees_read(static_cast<int>(k)); ++l) {
            const Out<T> there = held + S::node(ghosts_, 0, l, 0);
            const Out<T> here = n_.data() + S::node(rows_, n, l, 0);
            const auto count = static_cast<std::size_t>(ghosts_) * (2 * l + 1) * S::C;
            copy_numbers(keep_them ? there : here, In<T>(keep_them ? here : there), count);
        }
    }
    // the places of a gradient are its own
    static R* out_of(const R* p) { return const_cast<R*>(p); }

    void checked() {
        if (maps.blas != nullptr && maps.blas->failed != 0) {
            const int status = maps.blas->failed;
            maps.blas->failed = 0;
            throw std::runtime_error("cuBLAS failed with status " + std::to_string(status));
        }
    }

    // to += the sums over the atoms of g (n, width)
    void atom_sums(std::int64_t n, int width, const R* g, const R* to) {
        maps.sums(width, n, ones_.data(), 1, g, width, out_of(to));
    }

    // h_ = the features layer k reads, from what is kept of the layer before it:
    // the one place between two layers, in forward and again in backward, whose
    // derivatives are complete in gh_ at the end of the layer in backward.
    void features_before(std::size_t k, std::int64_t n) {
        if (k > 0) {
            update(k - 1, n);
        } else {
            first_features(n);
        }
    }

    // h_ = h^0, the degrees above it zero.
    void first_features(std::int64_t n) {
        const auto count = static_cast<std::size_t>(n) * S::C;
        copy_numbers(h_.data(), In<T>(first_h_.data()), count);
        zero_numbers(h_.data() + count, numbers(n) - count);
    }

    // The chunks, and the most edges of one: half as large while the room of one is
    // more than a quarter of what is free and the rooms there are. passes: the numbers R
    // in the rooms for each T here; rooms: the edges of those there are, of all numbers.
    // These count for all the edges they were planned for, not those of the largest
    // chunk, a few less: where the kept values leave nothing free, the chunks would
    // else get smaller at every step.
    int cut(std::int64_t n, std::size_t passes, std::size_t rooms) {
        const std::size_t free = free_memory().free;
        int limit = chunk;
        while (limit > kLeastEdges &&
               static_cast<std::size_t>(std::min<std::int64_t>(limit, edges_)) * kChunkNumbers *
                       sizeof(T) * passes > free / 4 + rooms * kChunkNumbers * sizeof(T)) {
            limit /= 2;
        }
        kept->chunks = edge_chunks(host_first_.data(), static_cast<int>(n), limit);
        return limit;
    }
    std::size_t largest_chunk() const {
        std::size_t most = 0;
        for (const EdgeChunk& c : kept->chunks) most = std::max(most, static_cast<std::size_t>(c.edges));
        return most;
    }

    // What the maps of the orders read, write and take, of an edge in each layer.
    template <class E>
    static typename Kept<R>::Sizes sizes_of() {
        double work = 0.0;
        for (int m = 0; m <= E::M; ++m) {
            work += (m ? 2.0 : 1.0) * ((E::LI - m + 1) * E::K) * ((E::L - m + 1) * E::C);
        }
        return {static_cast<std::size_t>(E::kRowsOut * E::C), static_cast<std::size_t>(E::kRowsIn * E::K), work};
    }
    std::vector<typename Kept<R>::Sizes> sizes() const {
        std::vector<typename Kept<R>::Sizes> of(w_->layers.size(), sizes_of<S>());
        of[0] = sizes_of<First>();
        return of;
    }
    // the numbers of an edge in the room of a chunk, about
    static constexpr std::size_t kChunkNumbers =
        S::kRowsIn * S::K + 2 * S::kRowsOut * S::C + 2 * S::kGains * S::K + 5 * 64;

    void wigner(std::int64_t begin, std::int64_t count) {
        if (count == 0) return;
        edge_wigner<S, T><<<blocks(count), kBlock>>>(static_cast<int>(count),
                                                    rij_.data() + 3 * begin, matrices().data());
        MDAPY_LAUNCHED();
    }

    // The messages of layer k of the normalized features n_ into sums(k); in
    // reverse, from ga_: gn_, and the derivatives of the edges, or of the
    // parameters, added to theirs.
    void messages(std::int64_t n, std::size_t k, bool reverse, const Weights* bar = nullptr) {
        if (k == 0) {
            messages_of<First>(n, k, reverse, bar);
        } else {
            messages_of<S>(n, k, reverse, bar);
        }
    }

    template <class E>
    void messages_of(std::int64_t n, std::size_t k, bool reverse, const Weights* bar) {
        const LayerWeights<S, R>& y = w_->layers[k];
        const int H = w_->hidden;
        const auto nothing = [](const char*) {};
        // degree 0 of n_ is its first (n, C)
        maps.forward(y.att_i, S::C, n, n_.data(), S::C, part_i_.data(), H, false);
        maps.forward(y.att_j, S::C, rows_, n_.data(), S::C, part_j_.data(), H, false);
        if (reverse) {
            gn_.zero();
            g_i_.zero();
            g_j_.zero();
            e_i_.zero();
            e_j_.zero();
        }
        for (std::size_t q = 0; q < kept->chunks.size(); ++q) {
            const EdgeChunk& c = kept->chunks[q];
            const std::int64_t begin = c.begin, count = c.edges;
            if (count > 0 && !keep_wigner_) wigner(begin, count);
            constexpr std::int64_t gain = E::kGains * E::K;
            EdgeInputs<T> in{n, rows_, first_.data(), i_.data(), j_.data(), matrices().data(),
                             keep_wigner_ ? 0 : begin, n_.data(), gains_.data() - begin * gain,
                             weights_.data(), y.maps, o_.data(), gy_.data()};
            const Attention<T> attention{begin, c.edges, H, S::W, y.att_w, y.att_b,
                                         part_i_.data(), part_j_.data(), az_.data()};
            const auto lanes = static_cast<unsigned>((count + kEdgeGroups - 1) / kEdgeGroups);
            const auto quads = blocks(count * (H / 4));
            const int bp = view_.basis_pitch;
            if (count > 0) {
                maps.forward(y.radial, bp, count, radial_.data() + begin * bp, bp, ez_.data(), H, false);
                hidden_values<T><<<quads, kBlock>>>(
                    count, H,
                    EdgeBias<R>{i_.data() + begin, j_.data() + begin, species_, y.radial_i, y.radial_j, H},
                    ez_.data(), eh_.data());
                MDAPY_LAUNCHED();
                maps.forward(y.gains, y.gains.in, count, eh_.data(), hidden_pitch(H), gains_.data(),
                             gain, false);
                maps.forward(y.att_edge, y.att_edge.in, count, eh_.data(), hidden_pitch(H),
                             az_.data(), H, false);
                net_weights<T><<<lanes, kEdgeThreads>>>(attention, view_, weights_.data());
                MDAPY_LAUNCHED();
            }
            // the outputs y of the maps, and the derivatives go by their inputs
            Out<T> values = y_.data(), go = o_.data();
            bool transposed = false;  // go, or the values of its Jets, is there
            if constexpr (kJets) {
                const bool there = kept->values && kept->has(Kind::kValues, k, q);
                const bool slopes = kept->has(Kind::kSlopes, k, q);
                transposed = kept->transposed && kept->has(Kind::kTransposed, k, q);
                if (there) values.v = kept->place(Kind::kValues, k, q);
                if (slopes) values.d = kept->place(Kind::kSlopes, k, q);
                if (transposed) go.v = kept->place(Kind::kTransposed, k, q);
                // the inputs o of the maps are part of the gradient by them
                edge_inputs<E, T>(c, in, nothing);
                if (!there) edge_maps<E, R>(c, y.maps, in.o.v, values.v, false, maps, nothing);
                if (!reverse || !slopes) edge_maps<E, R>(c, y.maps, in.o.d, values.d, false, maps, nothing);
            } else {
                const bool there = kept->has(Kind::kValues, k, q);
                if (there) values = kept->place(Kind::kValues, k, q);
                if (kept->has(Kind::kTransposed, k, q)) go = kept->place(Kind::kTransposed, k, q);
                if (!reverse || !there) edge_values<E, T>(c, in, values, maps, nothing);
            }
            if (!reverse) {
                edge_sums<E, T>(c, in, values, sums(k, n), nothing);
                MDAPY_LAUNCHED();
                continue;
            }
            if (count == 0) continue;
            edge_reverse_sums<E, T>(c, in, values, ga_.data(), gweights_.data() - begin * S::W,
                                    tilts_.data(), nothing);
            MDAPY_LAUNCHED();
            if constexpr (kJets) maps_gradient<E>(c, bar->layers[k]);
            if constexpr (kJets) {
                if (!transposed) edge_maps<E, R>(c, y.maps, go.v, in.gy.v, true, maps, nothing);
                edge_maps<E, R>(c, y.maps, go.d, in.gy.d, true, maps, nothing);
            } else {
                edge_maps<E, T>(c, y.maps, go, in.gy, true, maps, nothing);
            }
            edge_reverse_inputs<E, T>(c, in, go, gn_.data(), ggains_.data() - begin * gain,
                                      tilts_.data(), nothing);
            MDAPY_LAUNCHED();
            net_weights_reverse<T><<<lanes, kEdgeThreads>>>(
                attention, view_, gweights_.data() - begin * S::W, gaz_.data(), g_i_.data(),
                g_j_.data(), scores_.data(), ah_.data());
            MDAPY_LAUNCHED();
            maps.reverse(y.gains, H, count, ggains_.data(), gain, gez_.data(), H, false);
            maps.reverse(y.att_edge, H, count, gaz_.data(), H, gez_.data(), H, true);
            hidden_slopes<T><<<quads, kBlock>>>(count, H, ez_.data(), gez_.data());
            MDAPY_LAUNCHED();
            if constexpr (kJets) {
                edge_net_gradient(c, bar->layers[k], gain);
            } else {
                maps.reverse(y.radial, bp, count, gez_.data(), H, g_radial_.data() + begin * bp, bp, true);
            }
        }
        if (!reverse) return;
        if constexpr (kJets) {
            const LayerWeights<S, R>& to = bar->layers[k];
            maps.gradient(S::C, H, n, n_.data(), S::C, g_i_.data(), H, out_of(to.att_i.w), to.att_i.in);
            maps.gradient(S::C, H, n, n_.data(), S::C, g_j_.data(), H, out_of(to.att_j.w), to.att_j.in);
            species_sums<R><<<blocks(n), kBlock>>>(n, H, species_, e_i_.data(), out_of(to.radial_i));
            MDAPY_LAUNCHED();
            species_sums<R><<<blocks(n), kBlock>>>(n, H, species_, e_j_.data(), out_of(to.radial_j));
            MDAPY_LAUNCHED();
        }
        maps.reverse(y.att_i, S::C, n, g_i_.data(), H, gn_.data(), S::C, true);
        maps.reverse(y.att_j, S::C, rows_, g_j_.data(), H, gn_.data(), S::C, true);
    }

    // The gradient by the maps of the orders, from o and gy of a chunk.
    template <class E>
    void maps_gradient(const EdgeChunk& c, const LayerWeights<S, R>& to) {
        const std::int64_t edges = c.edges;
        for (int m = 0; m <= E::M; ++m) {
            const int inputs = (E::LI - m + 1) * E::K, outputs = (E::L - m + 1) * E::C;
            maps.gradient(inputs, outputs, m ? 2 * edges : edges,
                          o_.data() + E::before(E::LI, m) * E::K * edges, inputs,
                          gy_.data() + E::before(E::L, m) * E::C * edges, outputs,
                          out_of(to.maps[m].w), to.maps[m].in);
        }
    }

    // That by the net of the edges and its attention.
    void edge_net_gradient(const EdgeChunk& c, const LayerWeights<S, R>& to, std::int64_t gain) {
        const std::int64_t count = c.edges;
        const int H = w_->hidden, bp = view_.basis_pitch, pitch = hidden_pitch(H);
        maps.gradient(bp, H, count, radial_.data() + std::int64_t(c.begin) * bp, bp, gez_.data(), H,
                      out_of(to.radial.w), to.radial.in);
        maps.gradient(H + 1, to.gains.out, count, eh_.data(), pitch, ggains_.data(), gain,
                      out_of(to.gains.w), to.gains.in);
        maps.gradient(H + 1, H, count, eh_.data(), pitch, gaz_.data(), H, out_of(to.att_edge.w),
                      to.att_edge.in);
        maps.gradient(H, S::W, count, ah_.data(), pitch, scores_.data(), S::W, out_of(to.att_w), H);
        maps.sums(S::W, count, JetsIn<R>(ah_.data()).v + H, pitch, JetsIn<R>(scores_.data()).d, S::W,
                  out_of(to.att_b));
        edge_ends<R><<<blocks(count * H), kBlock>>>(count, H, i_.data() + c.begin, j_.data() + c.begin,
                                                    JetsIn<R>(gez_.data()).d, e_i_.data(), e_j_.data());
        MDAPY_LAUNCHED();
    }

    NodeProducts<T> products(const LayerWeights<S, R>& y) const {
        return {w_->term_places, w_->term_values, y.path_w, w_->terms, w_->paths};
    }

    // From h1 of layer k the features h_ after it; h2_, v_, gate_, z_ and hid_
    // stay for its reverse.
    void update(std::size_t k, std::int64_t n) {
        const LayerWeights<S, R>& y = w_->layers[k];
        const int ffn = w_->ffn;
        node_products<S, T><<<atoms(n), S::C>>>(n, features(k, n), y.prod, products(y), h2_.data());
        MDAPY_LAUNCHED();
        node_normalize<S, T><<<atoms(n), S::C>>>(n, h2_.data(), y.norm, n, n_.data());
        MDAPY_LAUNCHED();
        maps.forward(y.ffn1, S::C, n, n_.data(), S::C, z_.data(), ffn, false);
        hidden_values<T><<<blocks(n * (ffn / 4)), kBlock>>>(n, ffn, OneBias<R>{y.ffn1_b}, z_.data(),
                                                          hid_.data());
        MDAPY_LAUNCHED();
        maps.forward(y.gate, y.gate.in, n, hid_.data(), hidden_pitch(ffn), gate_.data(), S::L * S::C,
                     false);
        for (int l = 1; l <= S::L; ++l) {
            const std::int64_t at = S::node(n, 0, l, 0);
            maps.forward(y.vec[l], S::C, n * (2 * l + 1), n_.data() + at, S::C, v_.data() + at, S::C,
                         false);
        }
        node_gate<S, T><<<atoms(n), S::C>>>(n, h2_.data(), v_.data(), gate_.data(), h_.data());
        MDAPY_LAUNCHED();
        maps.forward(y.ffn2, y.ffn2.in, n, hid_.data(), hidden_pitch(ffn), h_.data(), S::C, true);
    }

    // gh_ = dE / d (the features after layer k) into dE / d h1.
    void update_reverse(std::size_t k, std::int64_t n, const Weights* bar) {
        const LayerWeights<S, R>& y = w_->layers[k];
        const int ffn = w_->ffn;
        // gn_ from degree 1 on; ga_ holds dE / dv meanwhile
        node_gate_reverse<S, T><<<atoms(n), S::C>>>(n, gh_.data(), v_.data(), gate_.data(),
                                                    ga_.data(), ggate_.data());
        MDAPY_LAUNCHED();
        for (int l = 1; l <= S::L; ++l) {
            const std::int64_t at = S::node(n, 0, l, 0);
            maps.reverse(y.vec[l], S::C, n * (2 * l + 1), ga_.data() + at, S::C, gn_.data() + at,
                         S::C, false);
        }
        maps.reverse(y.ffn2, ffn, n, gh_.data(), S::C, gz_.data(), ffn, false);
        maps.reverse(y.gate, ffn, n, ggate_.data(), S::L * S::C, gz_.data(), ffn, true);
        hidden_slopes<T><<<blocks(n * (ffn / 4)), kBlock>>>(n, ffn, z_.data(), gz_.data());
        MDAPY_LAUNCHED();
        if constexpr (kJets) {
            // n_ again, what the net of the atoms read
            node_normalize<S, T><<<atoms(n), S::C>>>(n, h2_.data(), y.norm, n, n_.data());
            MDAPY_LAUNCHED();
            const LayerWeights<S, R>& to = bar->layers[k];
            for (int l = 1; l <= S::L; ++l) {
                const std::int64_t at = S::node(n, 0, l, 0);
                maps.gradient(S::C, S::C, n * (2 * l + 1), n_.data() + at, S::C, ga_.data() + at, S::C,
                              out_of(to.vec[l].w), to.vec[l].in);
            }
            maps.gradient(ffn + 1, S::C, n, hid_.data(), hidden_pitch(ffn), gh_.data(), S::C,
                          out_of(to.ffn2.w), to.ffn2.in);
            maps.gradient(ffn + 1, S::L * S::C, n, hid_.data(), hidden_pitch(ffn), ggate_.data(),
                          S::L * S::C, out_of(to.gate.w), to.gate.in);
            maps.gradient(S::C, ffn, n, n_.data(), S::C, gz_.data(), ffn, out_of(to.ffn1.w), to.ffn1.in);
            atom_sums(n, ffn, JetsIn<R>(gz_.data()).d, to.ffn1_b);
        }
        maps.reverse(y.ffn1, S::C, n, gz_.data(), ffn, gn_.data(), S::C, false);
        node_normalize_reverse<S, T><<<atoms(n), S::C>>>(n, h2_.data(), y.norm, n, gn_.data(),
                                                         gh_.data(), scale_bar_.data());
        MDAPY_LAUNCHED();
        if constexpr (kJets) atom_sums(n, kScales, scale_bar_.data(), bar->layers[k].norm);
        node_products_reverse<S, T><<<atoms(n), S::C>>>(n, features(k, n), y.prod, products(y),
                                                        gh_.data(), scale_bar_.data(), path_bar_.data());
        MDAPY_LAUNCHED();
        if constexpr (kJets) {
            atom_sums(n, kScales, scale_bar_.data(), bar->layers[k].prod);
            if (w_->paths > 0) atom_sums(n, w_->paths * S::C, path_bar_.data(), bar->layers[k].path_w);
        }
    }

    const Weights* w_ = nullptr;
    const std::int32_t* species_ = nullptr;
    std::int64_t ghosts_ = 0, rows_ = 0;  // rows_: the atoms and the ghosts

    // the edges
    std::int64_t edges_ = 0;
    std::vector<int> host_first_;
    NetEdges<T> view_{};
    Buffer<int> first_, i_, j_, back_;
    Store<T> rij_, radial_, chi_, norm_, g_radial_, g_chi_, g_norm_, tilts_, weights_;
    // the atoms
    Store<T> first_h_, h1_, h_, h2_, n_, v_, a_, gh_, ga_, gn_;
    Store<T> z_, gz_, hid_, gate_, ggate_, part_i_, part_j_, g_i_, g_j_;
    Store<T> ghost_n_;  // those of ghost_features, layer after layer
    // a chunk
    Store<T> o_, y_, gy_, gains_, ggains_, gweights_, ez_, eh_, az_, gez_, gaz_, scores_, ah_;
    std::size_t rooms_ = 0;  // the edges these were planned for
    // the parts of the gradient by the atoms, of the derivative alone
    Buffer<R> scale_bar_, path_bar_, e_i_, e_j_, ones_;
    // kept
    bool keep_wigner_ = true;
    std::size_t planned_atoms_ = 0, planned_rows_ = 0, planned_edges_ = 0;
    Kept<R> own_kept_;
};

}  // namespace mdapy::cuda
