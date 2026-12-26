// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The layers of cuda/mirap_x/layers.cuh in the two passes of a Gradient
// (calculators/mirap_gradient.h): on Real for the forces, on Jets for the
// gradient by the parameters.
//
// The kernels read the parameters as the calculator does, in matrices padded and
// with their biases (NetWeights): a table gives the parameter of each number of
// that pack, by which it is filled before a step and its gradient brought back
// after it. What the calculator has folded, the embedding of the elements in the
// biases of the elements, is computed from the parameters here before that, and
// its gradient taken through the same products in reverse.

// first: with HIP it gives the names of CUDA to the templates of mirap_gradient.h
#include "dft/core/portable.h"

#include "train/mirap_x.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cuda/mirap_x/blas.h"
#include "cuda/mirap_x/layers.cuh"

namespace mdapy::train {
namespace {

namespace training = calculators::training;
using namespace cuda;  // NOLINT: the kernels are of it
using calculators::MirapEquivariant;

// The edges of all atoms from their vectors; with Jets along the direction
// r' = v_i - v_j - r Q.
template <class T>
__global__ void batch_edges(training::EquivariantBatch<Plain<T>> b, NetEdges<T> e) {
    using R = Plain<T>;
    const std::int64_t i = atom_index();
    if (i >= b.atoms) return;
    T sum = 0;
    for (std::int64_t at = e.first[i]; at < e.first[i + 1]; ++at) {
        const std::int64_t j = b.neighbors[at];
        const R* d = b.vectors + 3 * at;
        T x[3], f[training::kMaxBasis];
        for (int a = 0; a < 3; ++a) {
            x[a] = T(d[a]);
            if constexpr (kIsJet<T>) {
                const R* q = b.q + 9 * static_cast<std::int64_t>(b.frame[i]);
                x[a].d[0] = b.v[3 * i + a] - b.v[3 * j + a] - (d[0] * q[a] + d[1] * q[3 + a] + d[2] * q[6 + a]);
            }
            e.rij[3 * at + a] = x[a];
        }
        e.i[at] = static_cast<int>(i);
        e.j[at] = static_cast<int>(j);
        const T r = training::root(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
        const T chi = training::envelope(r, e.cutoff);
        training::radial_functions(r, e.cutoff, e.basis, f);
        for (int k = 0; k < e.basis_pitch; ++k) {
            e.radial[at * e.basis_pitch + k] = k < e.basis ? chi * f[k] : T(0);
        }
        e.chi[at] = chi;
        sum += chi * chi;
    }
    e.norm[i] = training::inverse(training::root(sum + R(0.25)));
}

// The forces and the virials -sum r^T dE/dr of the edges of the atoms, added.
template <class R>
__global__ void batch_forces(std::int64_t atoms, NetEdges<R> e, training::ForceSums<R> forces, R* virials) {
    using Radial = Jet<R, 1>;
    const std::int64_t i = atom_index();
    if (i >= atoms) return;
    const R norm = e.norm[i], own = -e.g_norm[i] * norm * norm * norm;  // dE / d (sum chi^2), twice
    R force[3] = {0, 0, 0}, virial[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (std::int64_t at = e.first[i]; at < e.first[i + 1]; ++at) {
        const R d[3] = {e.rij[3 * at], e.rij[3 * at + 1], e.rij[3 * at + 2]};
        Radial r(training::root(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])), f[training::kMaxBasis];
        r.d[0] = 1;
        const R one = R(1) / r.v;
        const Radial chi = training::envelope(r, e.cutoff);
        training::radial_functions(r, e.cutoff, e.basis, f);
        R along = (e.g_chi[at] + own * chi.v) * chi.d[0];
        for (int k = 0; k < e.basis; ++k) along += e.g_radial[at * e.basis_pitch + k] * (chi * f[k]).d[0];
        R frame[3][3], g[3];
        edge_frame<R>(d[0] * one, d[1] * one, d[2] * one, frame);
        for (int a = 0; a < 3; ++a) {
            g[a] = (along * d[a] + e.tilts[2 * at] * frame[0][a] + e.tilts[2 * at + 1] * frame[1][a]) * one;
        }
        for (int a = 0; a < 3; ++a) {
            force[a] += g[a];
            forces.add(3 * static_cast<std::int64_t>(e.j[at]) + a, -g[a]);
            for (int c = 0; c < 3; ++c) virial[3 * a + c] -= d[a] * g[c];
        }
    }
    for (int a = 0; a < 3; ++a) forces.add(3 * i + a, force[a]);
    for (int a = 0; a < 9; ++a) virials[9 * i + a] += virial[a];
}

// h (atoms, width) += the numbers of the species of each atom
template <class R>
__global__ void add_species(std::int64_t atoms, int width, const std::int32_t* species, const R* of, R* h) {
    for (std::int64_t at = atom_index(); at < atoms * width;
         at += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        h[at] += of[static_cast<std::int64_t>(species[at / width]) * width + at % width];
    }
}

// Number k of the pack is number table[k] - 1 of the parameters and what is
// computed from them, or 0 where table[k] is.
template <class R>
__global__ void fill_pack(std::int64_t n, const int* table, const R* values, R* pack) {
    const std::int64_t k = atom_index();
    if (k < n) pack[k] = table[k] > 0 ? values[table[k] - 1] : R(0);
}
// Its reverse: added to the gradient of the first count of them and to that of
// the others.
template <class R>
__global__ void spread_pack(std::int64_t n, const int* table, const R* pack, int count, R* gradient,
                            R* others) {
    const std::int64_t k = atom_index();
    if (k >= n || table[k] == 0) return;
    const int at = table[k] - 1;
    if (at < count) {
        gradient[at] += pack[k];
    } else {
        others[at - count] += pack[k];
    }
}

// Where NetWeights puts its numbers, for memory that is given later.
template <class R>
class PackPlaces {
public:
    void add(const R** target, const std::vector<double>& values, std::size_t align) {
        numbers.resize((numbers.size() + align - 1) / align * align, 0.0);
        targets_.push_back({target, numbers.size()});
        numbers.insert(numbers.end(), values.begin(), values.end());
    }
    void point(const R* memory) {
        for (const auto& [target, offset] : targets_) *target = memory + offset;
    }
    std::vector<double> numbers;

private:
    std::vector<std::pair<const R**, std::size_t>> targets_;
};

template <class S, class R>
class Training final : public training::EquivariantTraining<R> {
    using J = Jet<R, 1>;

public:
    Training(const training::Architecture& a, const training::Layout& at, const MatrixProducts& products)
        : x_(a.equivariant),
          at_(at.equivariant),
          parameters_(at.size),
          types_(a.types),
          features_(a.features()),
          inputs_(a.net_features() + a.embedding) {
        blas_.handle = products.handle;
        blas_.sgemm = products.sgemm;
        blas_.dgemm = products.dgemm;
        const MirapEquivariant places = describe();
        if (parameters_ + folded_size_ >= (std::int64_t{1} << 31)) {
            throw std::invalid_argument("MIRAP-X: too many parameters");
        }
        PackPlaces<R> bars;
        weights_.describe(places, pack_places_, false);
        weights_.describe_products(places, products_);
        products_.upload();
        bars_.describe(places, bars, false);
        const std::vector<int> table(pack_places_.numbers.begin(), pack_places_.numbers.end());
        // spread_pack adds without atomics: no number may stand twice
        std::vector<bool> placed(static_cast<std::size_t>(parameters_ + folded_size_) + 1);
        for (const int at : table) {
            if (at > 0 && placed[static_cast<std::size_t>(at)]) {
                throw std::logic_error("MIRAP-X: a parameter stands twice among those of the kernels");
            }
            placed[static_cast<std::size_t>(at)] = true;
        }
        size_ = static_cast<std::int64_t>(table.size());
        table_.upload(table.data(), table.size());
        pack_.resize(table.size());
        pack_bar_.resize(table.size());
        pack_places_.point(pack_.data());
        bars.point(pack_bar_.data());
        values_.resize(static_cast<std::size_t>(parameters_ + folded_size_));
        folded_bar_.resize(static_cast<std::size_t>(folded_size_));
        const std::vector<R> ones(static_cast<std::size_t>(types_), R(1));
        ones_.upload(ones.data(), ones.size());
        const auto set = [&](auto& layers) {
            layers.maps.blas = &blas_;
            layers.keep = environment("MDAPY_MIRAP_KEEP", 1.0);
            layers.chunk = std::max(1, static_cast<int>(environment("MDAPY_MIRAP_CHUNK", kChunkEdges)));
        };
        set(real_);
        set(dual_);
        real_.kept = dual_.kept = &kept_;
    }

    void load(const training::EquivariantBatch<R>& batch) override {
        batch_ = batch;
        const std::int64_t edges = batch.first->back();
        if (batch.atoms > most_atoms_ || edges > most_edges_) {
            // the rooms grow: what is kept is given what is left after them
            kept_.release();
            most_atoms_ = std::max(most_atoms_, batch.atoms);
            most_edges_ = std::max(most_edges_, edges);
        }
    }

    void expect_second(bool second) override { second_ = second; }

    void set_parameters(const R* parameters) override {
        copy_numbers(values_.data(), parameters, static_cast<std::size_t>(parameters_));
        const R *p = values_.data(), *emb = p + at_.emb;
        const int E = x_.type_dim;
        for (const Folded& f : folded_) {
            // (types, out) = emb W^T + b
            R* to = values_.data() + parameters_ + f.at;
            gemm(1, 0, f.out, types_, E, p + f.weight, f.row, emb, E, to, f.out, false);
            if (f.bias >= 0) gemm(0, 0, f.out, types_, 1, p + f.bias, f.out, ones_.data(), 1, to, f.out, true);
        }
        fill_pack<R><<<blocks(size_), kBlock>>>(size_, table_.data(), values_.data(), pack_.data());
        MDAPY_LAUNCHED();
    }

    void forward(bool second, const training::Pair<R>& input) override {
        if (second) {
            forward_of(dual_, input);
        } else {
            forward_of(real_, input);
        }
    }

    void reverse(bool second, const training::Pair<R>& input, const training::Pair<R>& input_bar,
                 R* gradient) override {
        const std::int64_t n = batch_.atoms;
        const R* w = values_.data() + at_.init_w;
        const int row = features_ + x_.type_dim, columns = static_cast<int>(n);
        if (!second) {
            const R* gh = real_.backward(n, place(), input_bar.p + features_);
            gemm(0, 0, features_, columns, S::C, w, row, gh, S::C, input_bar.p, inputs_, true);
            check_products();
            return;
        }
        pack_bar_.zero();
        folded_bar_.zero();
        const JetsIn<R> bar{input_bar.p + features_, input_bar.p + input_bar.half + features_};
        const JetsIn<R> gh = dual_.backward(n, place(), bar, &bars_);
        gemm(0, 0, features_, columns, S::C, w, row, gh.d, S::C, input_bar.p + input_bar.half, inputs_, true);
        R* w_bar = gradient + at_.init_w;
        gemm(0, 1, features_, S::C, columns, input.p, inputs_, gh.d, S::C, w_bar, row, true);
        gemm(0, 1, features_, S::C, columns, input.p + input.half, inputs_, gh.v, S::C, w_bar, row, true);
        species_sums<R><<<blocks(n * S::C), kBlock>>>(n, S::C, batch_.species, gh.d,
                                                      folded_bar_.data() + folded_.front().at);
        MDAPY_LAUNCHED();
        spread_pack<R><<<blocks(size_), kBlock>>>(size_, table_.data(), pack_bar_.data(),
                                                  static_cast<int>(parameters_), gradient, folded_bar_.data());
        MDAPY_LAUNCHED();
        const R *p = values_.data(), *emb = p + at_.emb;
        const int E = x_.type_dim;
        for (const Folded& f : folded_) {
            const R* g = folded_bar_.data() + f.at;
            gemm(0, 1, E, f.out, types_, emb, E, g, f.out, gradient + f.weight, f.row, true);
            gemm(0, 0, E, types_, f.out, p + f.weight, f.row, g, f.out, gradient + at_.emb, E, true);
            if (f.bias >= 0) gemm(0, 0, f.out, 1, types_, g, f.out, ones_.data(), types_, gradient + f.bias, f.out, true);
        }
        check_products();
    }

    void forces(const training::ForceSums<R>& forces, R* virials) override {
        batch_forces<R><<<blocks(batch_.atoms), kBlock>>>(batch_.atoms, edges_, forces, virials);
        MDAPY_LAUNCHED();
    }

private:
    // Numbers (types, out) computed from the parameters: emb W^T + b, W the columns
    // of a matrix of rows `row` long, from the number `weight` on.
    struct Folded {
        std::int64_t weight;
        int row, out;
        std::int64_t bias;  // or -1
        std::int64_t at;    // among those of all
    };

    OutputPlace place() const { return {inputs_, 1}; }

    void gemm(int ta, int tb, int m, int n, int k, const R* a, int lda, const R* b, int ldb, R* c, int ldc,
              bool add) {
        BlasMaps<R>{blas_}.gemm(ta, tb, m, n, k, a, lda, b, ldb, c, ldc, add);
    }
    void check_products() {
        if (blas_.failed == 0) return;
        const int status = std::exchange(blas_.failed, 0);
        throw std::runtime_error("a matrix product of cuBLAS failed: status " + std::to_string(status));
    }

    template <class T>
    void forward_of(Layers<S, T>& layers, const training::Pair<R>& input) {
        const std::int64_t n = batch_.atoms;
        // the first pass makes the rooms of both, where the second follows
        const auto lists = [&](auto& of) {
            std::vector<int> first = *batch_.first;
            return of.edges(n, first, x_.basis, x_.cutoff);
        };
        if constexpr (!kIsJet<T>) {
            edges_ = lists(real_);
            if (second_) {
                dual_edges_ = lists(dual_);
                real_.plan(weights_, n, dual_);
            } else {
                real_.plan(weights_, n);
            }
        }
        const NetEdges<T> edges = [&] {
            if constexpr (kIsJet<T>) {
                return dual_edges_;
            } else {
                return edges_;
            }
        }();
        batch_edges<T><<<blocks(n), kBlock>>>(batch_, edges);
        MDAPY_LAUNCHED();
        const Out<T> h = layers.inputs(n);
        const R* w = values_.data() + at_.init_w;
        const auto init = [&](const R* q, R* to) {
            gemm(1, 0, S::C, static_cast<int>(n), features_, w, features_ + x_.type_dim, q, inputs_, to, S::C, false);
        };
        const auto bias = [&](R* to) {
            add_species<R><<<blocks(n * S::C), kBlock>>>(
                n, S::C, batch_.species, values_.data() + parameters_ + folded_.front().at, to);
            MDAPY_LAUNCHED();
        };
        if constexpr (kIsJet<T>) {
            init(input.p, h.v);
            init(input.p + input.half, h.d);
            bias(h.v);
            layers.forward(n, batch_.species, place(),
                           JetsOut<R>{input.p + features_, input.p + input.half + features_});
        } else {
            init(input.p, h);
            bias(h);
            layers.forward(n, batch_.species, place(), input.p + features_);
        }
    }

    // The layers with, for each number, its place among the parameters and what is
    // computed from them, from 1 on.
    MirapEquivariant describe() {
        const int C = x_.channels, L = x_.l_max, H = x_.hidden, K = x_.basis, E = x_.type_dim, F = x_.ffn;
        const auto range = [](std::int64_t from, std::int64_t count) {
            std::vector<double> v(static_cast<std::size_t>(count));
            for (std::size_t k = 0; k < v.size(); ++k) v[k] = static_cast<double>(from + 1) + static_cast<double>(k);
            return v;
        };
        // columns first .. first + count - 1 of a matrix of rows `row` long
        const auto block = [](std::int64_t from, int rows, int row, int first, int count) {
            std::vector<double> v;
            for (int o = 0; o < rows; ++o) {
                for (int k = 0; k < count; ++k) {
                    v.push_back(static_cast<double>(from + static_cast<std::int64_t>(o) * row + first + k + 1));
                }
            }
            return v;
        };
        const auto fold = [&](std::int64_t weight, int row, int out, std::int64_t bias) {
            folded_.push_back({weight, row, out, bias, folded_size_});
            folded_size_ += static_cast<std::int64_t>(types_) * out;
            return range(parameters_ + folded_.back().at, static_cast<std::int64_t>(types_) * out);
        };
        MirapEquivariant x;
        x.channels = C;
        x.l_max = L;
        x.orders = x_.orders;
        x.basis = K;
        x.hidden = H;
        x.heads = x_.heads;
        x.ffn = F;
        x.cutoff = x_.cutoff;
        x.paths = x_.paths;
        x.gaunt_at = x_.gaunt_at;
        x.gaunt = x_.gaunt;
        x.init_b = fold(at_.init_w + features_, features_ + E, C, at_.init_b);  // the first of folded_
        for (const auto& from : at_.layers) {
            MirapEquivariant::Layer y;
            const int row = K + 2 * E, wide = H + 2 * C;
            y.radial_w = block(from.rad1_w, H, row, 0, K);
            y.radial_i = fold(from.rad1_w + K, row, H, from.rad1_b);
            y.radial_j = fold(from.rad1_w + K + E, row, H, -1);
            y.gains_w = range(from.rad2_w, static_cast<std::int64_t>(L + 1) * 2 * C * H);
            y.gains_b = range(from.rad2_b, static_cast<std::int64_t>(L + 1) * 2 * C);
            y.att_edge = block(from.att1_w, H, wide, 0, H);
            y.att_i = block(from.att1_w, H, wide, H, C);
            y.att_j = block(from.att1_w, H, wide, H + C, C);
            y.att_b = range(from.att1_b, H);
            y.att_w = range(from.att2_w, static_cast<std::int64_t>(x_.heads) * H);
            y.att_wb = range(from.att2_b, x_.heads);
            for (int m = 0; m <= x_.orders; ++m) {
                const std::int64_t side = static_cast<std::int64_t>(L - m + 1) * C;
                y.maps.push_back(range(from.maps[static_cast<std::size_t>(m)], 2 * side * side));
            }
            for (int l = 0; l <= L; ++l) {
                const auto k = static_cast<std::size_t>(l);
                y.mix.push_back(range(from.mix[k], static_cast<std::int64_t>(C) * C));
                y.vec.push_back(l > 0 ? range(from.vec[k], static_cast<std::int64_t>(C) * C) : std::vector<double>());
            }
            y.mix_b = range(from.mix_b, C);
            y.pre = range(from.pre, static_cast<std::int64_t>(L + 1) * C);
            y.prod = range(from.prod, static_cast<std::int64_t>(L + 1) * C);
            y.norm = range(from.norm, static_cast<std::int64_t>(L + 1) * C);
            y.path_w = range(from.path_w, static_cast<std::int64_t>(x_.paths.size() / 3) * C);
            y.ffn1_w = range(from.ffn1_w, static_cast<std::int64_t>(F) * C);
            y.ffn1_b = range(from.ffn1_b, F);
            y.ffn2_w = range(from.ffn2_w, static_cast<std::int64_t>(C) * F);
            y.ffn2_b = range(from.ffn2_b, C);
            y.gate_w = range(from.gate_w, static_cast<std::int64_t>(L) * C * F);
            y.gate_b = range(from.gate_b, static_cast<std::int64_t>(L) * C);
            x.layers.push_back(std::move(y));
        }
        x.out = range(at_.out, static_cast<std::int64_t>(L + 1) * C);
        return x;
    }

    const training::EquivariantSizes x_;
    const training::Layout::Equivariant at_;
    std::int64_t parameters_;
    int types_, features_, inputs_;
    std::vector<Folded> folded_;
    std::int64_t folded_size_ = 0, size_ = 0;
    BlasLibrary blas_;
    Buffer<int> table_;
    Buffer<R> values_, folded_bar_, pack_, pack_bar_, ones_;  // values_: the parameters, then those computed
    PackPlaces<R> pack_places_;
    Packed<R> products_;
    NetWeights<S, R> weights_, bars_;
    Kept<R> kept_;
    Layers<S, R> real_;
    Layers<S, J> dual_;
    training::EquivariantBatch<R> batch_;
    NetEdges<R> edges_{};
    NetEdges<J> dual_edges_{};
    bool second_ = true;
    std::int64_t most_atoms_ = 0, most_edges_ = 0;
};

}  // namespace

template <class Real>
std::unique_ptr<training::EquivariantTraining<Real>> equivariant(const training::Architecture& a,
                                                                 const training::Layout& at,
                                                                 const MatrixProducts& products) {
    const training::EquivariantSizes& x = a.equivariant;
    const std::string refusal =
        equivariant_refusal(x.channels, x.l_max, x.orders, x.heads, x.basis, x.hidden, x.ffn);
    if (!refusal.empty()) throw std::invalid_argument(refusal);
    return std::make_unique<Training<EquivariantShape, Real>>(a, at, products);
}

template std::unique_ptr<training::EquivariantTraining<float>> equivariant<float>(const training::Architecture&,
                                                                                 const training::Layout&,
                                                                                 const MatrixProducts&);
template std::unique_ptr<training::EquivariantTraining<double>> equivariant<double>(const training::Architecture&,
                                                                                   const training::Layout&,
                                                                                   const MatrixProducts&);

}  // namespace mdapy::train
