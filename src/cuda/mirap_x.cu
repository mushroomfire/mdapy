// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The equivariant message layers of MIRAP-X (calculators/mirap.h,
// MirapEquivariant): energies' features forward, derivatives backward.
//
// Memory: of each layer the features after its messages are kept (h1), the
// rest is computed again from them. The edges go through in chunks of whole
// atoms. The outputs of the maps of the orders, the most of the work, are kept
// for as many chunks as the free memory holds (Net::plan) and computed again
// in the reverse for the others; so are the Wigner matrices, for all edges or
// for none. The results do not depend on what is kept. Where the memory is short
// all the same, as other processes take it too, less is kept: what a computation
// cannot do without comes first (Net::necessary).
//
// The first layer reads features of degree 0 alone, the others being zero: its
// edge block has the one map that is left of those (EdgeShape::LI).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "cuda/mirap_x/blas.h"
#include "cuda/mirap_x/edge_block.cuh"
#include "cuda/mirap_x/edge_frame.cuh"
#include "cuda/mirap_x/net.h"
#include "cuda/mirap_x/net_kernels.cuh"

namespace mdapy::cuda {

namespace {

using calculators::MirapEquivariant;

constexpr int kChunkEdges = 32768;   // of a chunk, where the memory allows
constexpr int kLeastEdges = 2048;

// The products by cuBLAS where it is there, else by MDAPY's own.
template <class T>
struct Maps {
    BlasLibrary* blas = nullptr;
    void forward(const LinearMap<T>& map, int inputs, std::int64_t columns, const T* x,
                 std::int64_t ldx, T* y, std::int64_t ldy, bool add) {
        if (blas != nullptr) {
            BlasMaps<T>{*blas}.forward(map, inputs, columns, x, ldx, y, ldy, add);
        } else {
            TiledMaps<T>{}.forward(map, inputs, columns, x, ldx, y, ldy, add);
        }
    }
    void reverse(const LinearMap<T>& map, int inputs, std::int64_t columns, const T* gy,
                 std::int64_t ldy, T* gx, std::int64_t ldx, bool add) {
        if (blas != nullptr) {
            BlasMaps<T>{*blas}.reverse(map, inputs, columns, gy, ldy, gx, ldx, add);
        } else {
            TiledMaps<T>{}.reverse(map, inputs, columns, gy, ldy, gx, ldx, add);
        }
    }
};

// A number of the environment, or otherwise.
double setting(const char* name, double otherwise) {
    const char* text = std::getenv(name);
    return text == nullptr || *text == '\0' ? otherwise : std::atof(text);
}

constexpr int padded(int n) { return (n + 3) / 4 * 4; }

template <class S, class T>
class Net final : public EquivariantNet<T> {
    // the shape of the first layer
    using First = EdgeShape<S::L, 0, S::C, false, false, S::W, 0, S::Md>;
    static constexpr int kFeatures = S::kLab * S::C;  // of an atom
    static_assert(S::C % kLanes == 0);

public:
    explicit Net(const MirapEquivariant& x) : layers_(x.layers.size()) {
        basis_ = x.basis;
        hidden_ = x.hidden;
        ffn_ = x.ffn;
        cutoff_ = x.cutoff;
        constexpr int C = S::C, L = S::L;
        const int H = hidden_, F = ffn_;
        const auto map = [&](LinearMap<T>& to, const std::vector<double>& w, int out, int in,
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
            packed_.add(&to.w, a, 4);
            packed_.add(&to.w_t, t, 4);
        };
        const auto numbers = [&](const T** to, const std::vector<double>& v) { packed_.add(to, v, 4); };
        const auto top = [](const std::vector<double>& v, std::size_t n) {
            return std::vector<double>(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(n));
        };
        for (std::size_t k = 0; k < layers_.size(); ++k) {
            const MirapEquivariant::Layer& from = x.layers[k];
            Layer& to = layers_[k];
            map(to.radial, from.radial_w, H, basis_);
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
        numbers(&out_, x.out);
        // the products: the terms of a path that differ by the order of two
        // features of one degree as one
        std::map<std::vector<int>, double> terms;
        for (std::size_t t = 0; t < x.gaunt.size(); ++t) {
            const int p = x.gaunt_at[4 * t];
            const int* l = &x.paths[static_cast<std::size_t>(3 * p)];
            int a = l[0] * l[0] + x.gaunt_at[4 * t + 1], b = l[1] * l[1] + x.gaunt_at[4 * t + 2];
            if (a > b) std::swap(a, b);
            terms[{p, a, b, l[2] * l[2] + x.gaunt_at[4 * t + 3]}] += x.gaunt[t];
        }
        std::vector<int> places;
        std::vector<double> values;
        for (const auto& [at, value] : terms) {
            places.insert(places.end(), at.begin(), at.end());
            values.push_back(value);
        }
        terms_ = static_cast<int>(values.size());
        packed_.add(&term_places_, places);
        packed_.add(&term_values_, values);
        packed_.upload();
        if (setting("MDAPY_MIRAP_BLAS", 1.0) != 0.0) blas_ = find_blas();
        maps_.blas = blas_.get();
        if (blas_ && setting("MDAPY_MIRAP_TF32", 0.0) != 0.0) blas_->tensor_cores(true);
        keep_ = setting("MDAPY_MIRAP_KEEP", 1.0);
        chunk_ = static_cast<int>(setting("MDAPY_MIRAP_CHUNK", kChunkEdges));
        if (chunk_ < 1) chunk_ = kChunkEdges;
    }

    T* inputs(std::int64_t n) override {
        // another run or system: as much may be kept as at first
        const std::int64_t run = memory_run();
        if (run != run_ || 8 * n > 9 * run_atoms_ || 9 * n < 8 * run_atoms_) {
            run_ = run;
            run_atoms_ = n;
            most_kept_ = std::numeric_limits<std::size_t>::max();
            all_wigner_ = true;
            yielded_ = false;
        }
        necessary([&] { first_h_.resize(static_cast<std::size_t>(n) * S::C); });
        return first_h_.data();
    }

    void release() override {
        forget();
        for (Buffer<T>* b : {&o_, &y_, &gy_, &gains_, &ggains_, &gweights_, &ez_, &eh_, &az_, &gez_, &gaz_}) {
            Buffer<T>().swap(*b);
        }
        rooms_ = planned_atoms_ = planned_edges_ = 0;
    }
    std::int64_t chunks() const override { return static_cast<std::int64_t>(chunks_.size()); }

    void forward(const EquivariantPairs<T>& p, T* out) override {
        const std::int64_t n = p.n;
        edges(p);
        plan(n);
        if (keep_wigner_) wigner(0, edges_);
        for (std::size_t k = 0; k < layers_.size(); ++k) {
            const Layer& y = layers_[k];
            features_before(k, n);
            node_normalize<S, T><<<atoms(n), S::C>>>(n, h_.data(), y.pre, n_.data());
            MDAPY_LAUNCHED();
            messages(p, k, false);
            T* h1 = features(k, n);
            MDAPY_CUDA(cudaMemcpy(h1, h_.data(), bytes(n), cudaMemcpyDeviceToDevice));
            for (int l = 0; l <= S::L; ++l) {
                const std::int64_t at = S::node(n, 0, l, 0);
                maps_.forward(y.mix[l], S::C, n * (2 * l + 1), a_.data() + at, S::C, h1 + at, S::C,
                              true);
            }
            node_bias<S, T><<<atoms(n), S::C>>>(n, y.mix_b, h1);
            MDAPY_LAUNCHED();
        }
        update(layers_.size() - 1, n);
        node_output<S, T><<<atoms(n), S::C>>>(n, p.pitch, h_.data(), out_, out);
        MDAPY_LAUNCHED();
        checked();
    }

    void backward(const EquivariantPairs<T>& p, const T* out_bar, T* bar) override {
        const std::int64_t n = p.n;
        g_radial_.zero();
        g_chi_.zero();
        g_norm_.zero();
        tilts_.zero();
        node_output_reverse<S, T><<<atoms(n), S::C>>>(n, p.pitch, h_.data(), out_, out_bar,
                                                      gh_.data());
        MDAPY_LAUNCHED();
        // h2_, v_, gate_, z_ and hid_ are those of the last layer
        for (std::size_t k = layers_.size(); k-- > 0;) {
            const Layer& y = layers_[k];
            update_reverse(k, n);
            for (int l = 0; l <= S::L; ++l) {
                const std::int64_t at = S::node(n, 0, l, 0);
                maps_.reverse(y.mix[l], S::C, n * (2 * l + 1), gh_.data() + at, S::C, ga_.data() + at,
                              S::C, false);
            }
            features_before(k, n);
            node_normalize<S, T><<<atoms(n), S::C>>>(n, h_.data(), y.pre, n_.data());
            MDAPY_LAUNCHED();
            messages(p, k, true);
            node_normalize_reverse<S, T><<<atoms(n), S::C>>>(n, h_.data(), y.pre, gn_.data(),
                                                             gh_.data());
            MDAPY_LAUNCHED();
            // gh_ = dE / d (the features before layer k) from here on
        }
        node_columns<T><<<blocks(n * S::C), kBlock>>>(n, p.pitch, S::C, gh_.data(), bar);
        MDAPY_LAUNCHED();
        net_pairs<T><<<blocks(n), kBlock>>>(p, view_);
        MDAPY_LAUNCHED();
        checked();
    }

private:
    struct Layer {
        LinearMap<T> radial, gains, att_edge, att_i, att_j, maps[S::M + 1], mix[S::L + 1],
            vec[S::L + 1], ffn1, ffn2, gate;
        const T *radial_i, *radial_j, *att_w, *att_b, *mix_b, *pre, *prod, *norm, *path_w, *ffn1_b;
    };

    static unsigned atoms(std::int64_t n) { return static_cast<unsigned>(n); }
    static std::size_t bytes(std::int64_t n) {
        return static_cast<std::size_t>(n) * kFeatures * sizeof(T);
    }
    T* features(std::size_t k, std::int64_t n) { return h1_.data() + static_cast<std::int64_t>(k) * n * kFeatures; }

    void checked() {
        if (maps_.blas != nullptr && maps_.blas->failed != 0) {
            const int status = maps_.blas->failed;
            maps_.blas->failed = 0;
            throw std::runtime_error("cuBLAS failed with status " + std::to_string(status));
        }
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
        MDAPY_CUDA(cudaMemcpy(h_.data(), first_h_.data(), count * sizeof(T),
                              cudaMemcpyDeviceToDevice));
        MDAPY_CUDA(cudaMemset(h_.data() + count, 0, bytes(n) - count * sizeof(T)));
    }

    void forget() {
        Buffer<T>().swap(kept_);
        Buffer<T>().swap(wigner_);
    }

    // Makes the room that the computation cannot do without. Where the memory is
    // short, what is kept to save time goes, and half of it is kept from then on,
    // nothing after a second time: else each step would keep as much and fail again.
    template <class F>
    void necessary(F make) {
        try {
            make();
        } catch (const OutOfMemory&) {
            const bool turned = keep_wigner_ && wigner_.size() > 0;
            if (kept_.size() == 0 && !turned) throw;
            const bool again = std::exchange(yielded_, true);
            if (again || kept_.size() == 0) all_wigner_ = false;
            most_kept_ = again ? 0 : kept_.size() / 2;
            forget();
            make();
        }
    }
    // Whether there was memory for n numbers in b, whose contents are lost.
    static bool offered(Buffer<T>& b, std::size_t n) {
        Buffer<T>().swap(b);
        try {
            b.resize(n);
        } catch (const OutOfMemory&) {
            return false;
        }
        return true;
    }

    // The list of the edges, their radial numbers.
    void edges(const EquivariantPairs<T>& p) {
        const auto n = static_cast<std::size_t>(p.n);
        host_first_.resize(n + 1);
        MDAPY_CUDA(cudaMemcpy(host_first_.data() + 1, p.count, n * sizeof(int),
                              cudaMemcpyDeviceToHost));
        host_first_[0] = 0;
        std::int64_t sum = 0;
        for (std::size_t i = 1; i <= n; ++i) {
            sum += std::min(host_first_[i], p.cap);  // (more: found by Mirap::check)
            if (sum > (std::int64_t{1} << 30)) {
                throw std::invalid_argument("MIRAP-X on the device: too many pairs for one device");
            }
            host_first_[i] = static_cast<int>(sum);
        }
        edges_ = sum;
        const auto e = static_cast<std::size_t>(sum);
        const int pitch = padded(basis_);
        if (n > planned_atoms_ || e > planned_edges_) {
            // more of all else than when the values were given what was free
            Buffer<T>().swap(kept_);
            planned_atoms_ = n;
            planned_edges_ = e + e / 32;
        }
        necessary([&] {
            first_.resize(n + 1);
            for (Buffer<int>* b : {&i_, &j_, &back_}) b->resize(e);
            rij_.resize(3 * e);
            radial_.resize(e * pitch);
            chi_.resize(e);
            norm_.resize(n);
            g_radial_.resize(e * pitch);
            g_chi_.resize(e);
            g_norm_.resize(n);
            tilts_.resize(2 * e);
            weights_.resize(e * S::W);
        });
        first_.upload(host_first_.data(), n + 1);
        view_ = {first_.data(), i_.data(), j_.data(), back_.data(), rij_.data(), radial_.data(),
                 chi_.data(), norm_.data(), g_radial_.data(), g_chi_.data(), g_norm_.data(),
                 tilts_.data(), basis_, pitch, static_cast<T>(cutoff_), static_cast<T>(1.0 / cutoff_)};
        net_edges<T><<<blocks(p.n), kBlock>>>(p, view_);
        MDAPY_LAUNCHED();
    }

    // The room of the atoms and of a chunk; the edges of the largest chunk.
    std::size_t reserve(std::int64_t n) {
        const auto un = static_cast<std::size_t>(n);
        const std::size_t all = un * kFeatures;
        h1_.resize(all * layers_.size());
        for (Buffer<T>* b : {&h_, &h2_, &n_, &v_, &a_, &gh_, &ga_, &gn_}) b->resize(all);
        z_.resize(un * ffn_);
        gz_.resize(un * ffn_);
        hid_.resize(un * hidden_pitch(ffn_));
        gate_.resize(un * S::L * S::C);
        ggate_.resize(un * S::L * S::C);
        for (Buffer<T>* b : {&part_i_, &part_j_, &g_i_, &g_j_}) b->resize(un * hidden_);
        // the chunks: half as large while the room of one is more than a
        // quarter of what is free and that of the last computation. This counts
        // for all the edges it was planned for, not those of its largest chunk, a
        // few less: where the kept values leave nothing free, the chunks would
        // else get smaller at every step.
        const std::size_t free = free_memory().free;
        int limit = chunk_;
        while (limit > kLeastEdges &&
               static_cast<std::size_t>(std::min<std::int64_t>(limit, edges_)) * kChunkNumbers *
                       sizeof(T) > free / 4 + rooms_ * kChunkNumbers * sizeof(T)) {
            limit /= 2;
        }
        chunks_ = edge_chunks(host_first_.data(), static_cast<int>(n), limit);
        std::size_t most = 0;
        for (const EdgeChunk& c : chunks_) most = std::max(most, static_cast<std::size_t>(c.edges));
        rooms_ = 0;  // until all have theirs
        o_.resize(most * S::kRowsIn * S::K);
        y_.resize(most * S::kRowsOut * S::C);
        gy_.resize(most * S::kRowsOut * S::C);
        gains_.resize(most * S::kGains * S::K);
        ggains_.resize(most * S::kGains * S::K);
        gweights_.resize(most * S::W);
        ez_.resize(most * hidden_);
        eh_.resize(most * hidden_pitch(hidden_));
        az_.resize(most * hidden_);
        gez_.resize(most * hidden_);
        gaz_.resize(most * hidden_);
        rooms_ = std::min(static_cast<std::size_t>(limit), planned_edges_);
        return most;
    }

    // All rooms, and what is kept.
    void plan(std::int64_t n) {
        std::size_t most = 0;
        necessary([&] { most = reserve(n); });
        // the Wigner matrices, then the values of the chunks, layer after
        // layer; a part of the memory stays free
        const std::size_t groups = (static_cast<std::size_t>(edges_) + kGroup - 1) / kGroup;
        const std::size_t turned = groups * kGroup * S::kWigner;
        const std::size_t one = (most + kGroup) * S::kWigner;
        std::size_t values = 0;
        for (std::size_t k = 0; k < layers_.size(); ++k) {
            values += static_cast<std::size_t>(edges_) * row(k);
        }
        std::size_t room = free_memory().room / sizeof(T);
        keep_wigner_ = keep_ > 0.0 && all_wigner_ &&
                       (turned <= wigner_.size() || turned + turned / 8 < room);
        if (keep_wigner_ && turned > wigner_.size()) {
            all_wigner_ = keep_wigner_ = offered(wigner_, turned);
            if (keep_wigner_) room -= turned;
        }
        if (!keep_wigner_) necessary([&] { wigner_.resize(std::max(one, wigner_.size())); });
        const std::size_t wanted = std::min(
            static_cast<std::size_t>(std::min(keep_, 1.0) * static_cast<double>(values)), most_kept_);
        if (keep_ > 0.0 && wanted > kept_.size()) {
            // with some more, as the pairs come and go
            const std::size_t most_now = std::min({wanted + wanted / 32, kept_.size() + room, most_kept_});
            if (most_now > kept_.size() + kept_.size() / 32 && !offered(kept_, most_now)) {
                // refused though it seemed free: half of it, or none
                most_kept_ = offered(kept_, most_now / 2) ? most_now / 2 : 0;
            }
        }
        std::size_t used = 0;
        const std::size_t limit_kept = std::min(wanted, kept_.size());
        kept_at_.assign(layers_.size(), std::vector<std::int64_t>(chunks_.size(), -1));
        for (std::size_t k = 0; k < layers_.size(); ++k) {
            for (std::size_t c = 0; c < chunks_.size(); ++c) {
                const std::size_t size = static_cast<std::size_t>(chunks_[c].edges) * row(k);
                if (used + size > limit_kept) continue;
                kept_at_[k][c] = static_cast<std::int64_t>(used);
                used += size;
            }
        }
    }
    static constexpr std::size_t row(std::size_t k) {
        return static_cast<std::size_t>(k == 0 ? First::kRowsOut : S::kRowsOut) * S::C;
    }
    // the numbers of an edge in the room of a chunk, about
    static constexpr std::size_t kChunkNumbers =
        S::kRowsIn * S::K + 2 * S::kRowsOut * S::C + 2 * S::kGains * S::K + 5 * 64;

    void wigner(std::int64_t begin, std::int64_t count) {
        if (count == 0) return;
        edge_wigner<S, T><<<blocks(count), kBlock>>>(static_cast<int>(count),
                                                    rij_.data() + 3 * begin, wigner_.data());
        MDAPY_LAUNCHED();
    }

    // The messages of layer k of the normalized features n_ into a_; in
    // reverse, from ga_: gn_, and the derivatives of the edges added to theirs.
    void messages(const EquivariantPairs<T>& p, std::size_t k, bool reverse) {
        if (k == 0) {
            messages_of<First>(p, k, reverse);
        } else {
            messages_of<S>(p, k, reverse);
        }
    }

    template <class E>
    void messages_of(const EquivariantPairs<T>& p, std::size_t k, bool reverse) {
        const Layer& y = layers_[k];
        const std::int64_t n = p.n;
        const int H = hidden_;
        const auto nothing = [](const char*) {};
        // degree 0 of n_ is its first (n, C)
        maps_.forward(y.att_i, S::C, n, n_.data(), S::C, part_i_.data(), H, false);
        maps_.forward(y.att_j, S::C, n, n_.data(), S::C, part_j_.data(), H, false);
        if (reverse) {
            gn_.zero();
            g_i_.zero();
            g_j_.zero();
        }
        for (std::size_t q = 0; q < chunks_.size(); ++q) {
            const EdgeChunk& c = chunks_[q];
            const std::int64_t begin = c.begin, count = c.edges;
            if (count > 0 && !keep_wigner_) wigner(begin, count);
            constexpr std::int64_t gain = E::kGains * E::K;
            EdgeInputs<T> in{n, first_.data(), i_.data(), j_.data(), wigner_.data(),
                             keep_wigner_ ? 0 : begin, n_.data(), gains_.data() - begin * gain,
                             weights_.data(), y.maps, o_.data(), gy_.data()};
            const Attention<T> attention{begin, c.edges, H, S::W, y.att_w, y.att_b,
                                         part_i_.data(), part_j_.data(), az_.data()};
            const auto lanes = static_cast<unsigned>((count + kEdgeGroups - 1) / kEdgeGroups);
            const auto quads = blocks(count * (H / 4));
            const int bp = padded(basis_);
            if (count > 0) {
                maps_.forward(y.radial, bp, count, radial_.data() + begin * bp, bp, ez_.data(), H,
                              false);
                hidden_values<T><<<quads, kBlock>>>(
                    count, H,
                    EdgeBias<T>{i_.data() + begin, j_.data() + begin, p.species, y.radial_i,
                                y.radial_j, H},
                    ez_.data(), eh_.data());
                MDAPY_LAUNCHED();
                maps_.forward(y.gains, y.gains.in, count, eh_.data(), hidden_pitch(H), gains_.data(),
                              gain, false);
                maps_.forward(y.att_edge, y.att_edge.in, count, eh_.data(), hidden_pitch(H),
                              az_.data(), H, false);
                net_weights<T><<<lanes, kEdgeThreads>>>(attention, view_, weights_.data());
                MDAPY_LAUNCHED();
            }
            const std::int64_t kept = kept_at_[k][q];
            T* values = kept >= 0 ? kept_.data() + kept : y_.data();
            if (!reverse || kept < 0) edge_values<E>(c, in, values, maps_, nothing);
            if (!reverse) {
                edge_sums<E>(c, in, values, a_.data(), nothing);
                MDAPY_LAUNCHED();
                continue;
            }
            if (count == 0) continue;
            edge_reverse<E>(c, in, values, ga_.data(), gn_.data(), ggains_.data() - begin * gain,
                            gweights_.data() - begin * S::W, tilts_.data(), maps_, nothing);
            MDAPY_LAUNCHED();
            net_weights_reverse<T><<<lanes, kEdgeThreads>>>(attention, view_,
                                                          gweights_.data() - begin * S::W,
                                                          gaz_.data(), g_i_.data(), g_j_.data());
            MDAPY_LAUNCHED();
            maps_.reverse(y.gains, H, count, ggains_.data(), gain, gez_.data(), H, false);
            maps_.reverse(y.att_edge, H, count, gaz_.data(), H, gez_.data(), H, true);
            hidden_slopes<T><<<quads, kBlock>>>(count, H, ez_.data(), gez_.data());
            MDAPY_LAUNCHED();
            maps_.reverse(y.radial, bp, count, gez_.data(), H, g_radial_.data() + begin * bp, bp,
                          true);
        }
        if (reverse) {
            maps_.reverse(y.att_i, S::C, n, g_i_.data(), H, gn_.data(), S::C, true);
            maps_.reverse(y.att_j, S::C, n, g_j_.data(), H, gn_.data(), S::C, true);
        }
    }

    NodeProducts<T> products(const Layer& y) const {
        return {term_places_, term_values_, y.path_w, terms_};
    }

    // From h1 of layer k the features h_ after it; h2_, v_, gate_, z_ and hid_
    // stay for its reverse.
    void update(std::size_t k, std::int64_t n) {
        const Layer& y = layers_[k];
        node_products<S, T><<<atoms(n), S::C>>>(n, features(k, n), y.prod, products(y), h2_.data());
        MDAPY_LAUNCHED();
        node_normalize<S, T><<<atoms(n), S::C>>>(n, h2_.data(), y.norm, n_.data());
        MDAPY_LAUNCHED();
        maps_.forward(y.ffn1, S::C, n, n_.data(), S::C, z_.data(), ffn_, false);
        hidden_values<T><<<blocks(n * (ffn_ / 4)), kBlock>>>(n, ffn_, OneBias<T>{y.ffn1_b}, z_.data(),
                                                           hid_.data());
        MDAPY_LAUNCHED();
        maps_.forward(y.gate, y.gate.in, n, hid_.data(), hidden_pitch(ffn_), gate_.data(),
                      S::L * S::C, false);
        for (int l = 1; l <= S::L; ++l) {
            const std::int64_t at = S::node(n, 0, l, 0);
            maps_.forward(y.vec[l], S::C, n * (2 * l + 1), n_.data() + at, S::C, v_.data() + at, S::C,
                          false);
        }
        node_gate<S, T><<<atoms(n), S::C>>>(n, h2_.data(), v_.data(), gate_.data(), h_.data());
        MDAPY_LAUNCHED();
        maps_.forward(y.ffn2, y.ffn2.in, n, hid_.data(), hidden_pitch(ffn_), h_.data(), S::C, true);
    }

    // gh_ = dE / d (the features after layer k) into dE / d h1.
    void update_reverse(std::size_t k, std::int64_t n) {
        const Layer& y = layers_[k];
        // gn_ from degree 1 on; ga_ holds dE / dv meanwhile
        node_gate_reverse<S, T><<<atoms(n), S::C>>>(n, gh_.data(), v_.data(), gate_.data(),
                                                    ga_.data(), ggate_.data());
        MDAPY_LAUNCHED();
        for (int l = 1; l <= S::L; ++l) {
            const std::int64_t at = S::node(n, 0, l, 0);
            maps_.reverse(y.vec[l], S::C, n * (2 * l + 1), ga_.data() + at, S::C, gn_.data() + at,
                          S::C, false);
        }
        maps_.reverse(y.ffn2, ffn_, n, gh_.data(), S::C, gz_.data(), ffn_, false);
        maps_.reverse(y.gate, ffn_, n, ggate_.data(), S::L * S::C, gz_.data(), ffn_, true);
        hidden_slopes<T><<<blocks(n * (ffn_ / 4)), kBlock>>>(n, ffn_, z_.data(), gz_.data());
        MDAPY_LAUNCHED();
        maps_.reverse(y.ffn1, S::C, n, gz_.data(), ffn_, gn_.data(), S::C, false);
        node_normalize_reverse<S, T><<<atoms(n), S::C>>>(n, h2_.data(), y.norm, gn_.data(),
                                                         gh_.data());
        MDAPY_LAUNCHED();
        node_products_reverse<S, T><<<atoms(n), S::C>>>(n, features(k, n), y.prod, products(y),
                                                        gh_.data());
        MDAPY_LAUNCHED();
    }

    std::vector<Layer> layers_;
    int basis_ = 0, hidden_ = 0, ffn_ = 0, terms_ = 0;
    double cutoff_ = 0.0, keep_ = 1.0;
    int chunk_ = kChunkEdges;
    const T *out_ = nullptr, *term_values_ = nullptr;
    const int* term_places_ = nullptr;
    Packed<T> packed_;
    std::unique_ptr<BlasLibrary> blas_;
    Maps<T> maps_;

    // the edges
    std::int64_t edges_ = 0;
    std::vector<int> host_first_;
    std::vector<EdgeChunk> chunks_;
    NetEdges<T> view_{};
    Buffer<int> first_, i_, j_, back_;
    Buffer<T> rij_, radial_, chi_, norm_, g_radial_, g_chi_, g_norm_, tilts_, weights_;
    // the atoms
    Buffer<T> first_h_, h1_, h_, h2_, n_, v_, a_, gh_, ga_, gn_;
    Buffer<T> z_, gz_, hid_, gate_, ggate_, part_i_, part_j_, g_i_, g_j_;
    // a chunk
    Buffer<T> o_, y_, gy_, gains_, ggains_, gweights_, ez_, eh_, az_, gez_, gaz_;
    std::size_t rooms_ = 0;  // the edges these were planned for
    // kept
    bool keep_wigner_ = true;
    std::size_t planned_atoms_ = 0, planned_edges_ = 0;
    // of this run: its number and atoms, the most to keep, whether all the Wigner
    // matrices may be, and whether what was kept had to go once
    std::int64_t run_ = -1, run_atoms_ = 0;
    std::size_t most_kept_ = 0;
    bool all_wigner_ = true, yielded_ = false;
    Buffer<T> wigner_, kept_;
    std::vector<std::vector<std::int64_t>> kept_at_;  // of each layer and chunk, or -1
};

}  // namespace

template <class Real>
std::unique_ptr<EquivariantNet<Real>> make_equivariant(const MirapEquivariant& x) {
    if (x.basis > kMaxBasis || x.hidden % 4 != 0 || x.ffn % 4 != 0) {
        throw std::invalid_argument("MIRAP-X on the device takes at most " +
                                    std::to_string(kMaxBasis) +
                                    " radial functions and hidden widths that are multiples of 4");
    }
    if (x.channels == 64 && x.l_max == 4 && x.orders == 4 && x.heads == 4) {
        return std::make_unique<Net<EdgeShape<4, 4, 64, false, false, 4>, Real>>(x);
    }
    throw std::invalid_argument(
        "MIRAP-X on the device has kernels for 64 channels to degree and order 4 with 4 heads, not " +
        std::to_string(x.channels) + " channels to degree " + std::to_string(x.l_max) + " and order " +
        std::to_string(x.orders) + " with " + std::to_string(x.heads) + " heads");
}

template std::unique_ptr<EquivariantNet<float>> make_equivariant<float>(const MirapEquivariant&);
template std::unique_ptr<EquivariantNet<double>> make_equivariant<double>(const MirapEquivariant&);

}  // namespace mdapy::cuda
