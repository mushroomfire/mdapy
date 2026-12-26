// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The equivariant message layers of MIRAP-X in the calculator: those of
// cuda/mirap_x/layers.cuh over the packed pairs of cuda/mirap.cu.

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

#include "cuda/mirap_x/blas.h"
#include "cuda/mirap_x/layers.cuh"
#include "cuda/mirap_x/net.h"

namespace mdapy::cuda {

namespace {

using calculators::MirapEquivariant;

template <class S, class T>
class Net final : public EquivariantNet<T> {
public:
    explicit Net(const MirapEquivariant& x) : basis_(x.basis), cutoff_(x.cutoff) {
        weights_.describe(x, packed_);
        weights_.describe_products(x, packed_);
        packed_.upload();
        if (environment("MDAPY_MIRAP_BLAS", 1.0) != 0.0) blas_ = find_blas();
        layers_.maps.blas = blas_.get();
        if (blas_ && environment("MDAPY_MIRAP_TF32", 0.0) != 0.0) blas_->tensor_cores(true);
        layers_.keep = environment("MDAPY_MIRAP_KEEP", 1.0);
        layers_.chunk = static_cast<int>(environment("MDAPY_MIRAP_CHUNK", kChunkEdges));
        if (layers_.chunk < 1) layers_.chunk = kChunkEdges;
    }

    int layers() const override { return static_cast<int>(weights_.layers.size()); }

    T* inputs(std::int64_t n, std::int64_t pitch) override {
        layers_.kept->begin(memory_run(), n);
        layers_.kept->necessary([&] { bar_.resize(static_cast<std::size_t>(pitch) * S::C); });
        return layers_.inputs(n);
    }

    void release() override { layers_.release(); }
    std::int64_t chunks() const override { return static_cast<std::int64_t>(layers_.kept->chunks.size()); }

    void forward(int part, const EquivariantPairs<T>& p, T* out) override {
        if (part == 0) prepare(p);
        layers_.forward(static_cast<std::size_t>(part), p.n, p.species, {1, p.pitch}, out);
    }

    const T* backward(int part, const EquivariantPairs<T>& p, const T* out_bar) override {
        const T* rows = layers_.backward(static_cast<std::size_t>(part), p.n, {1, p.pitch}, out_bar);
        if (part < layers()) return bar_.data();
        node_columns<T><<<blocks(p.n * S::C), kBlock>>>(p.n, p.pitch, S::C, rows, bar_.data());
        MDAPY_LAUNCHED();
        net_pairs<T><<<blocks(p.n), kBlock>>>(p, edges_);
        MDAPY_LAUNCHED();
        return bar_.data();
    }

private:
    // The edges, and all room.
    void prepare(const EquivariantPairs<T>& p) {
        const auto n = static_cast<std::size_t>(p.n);
        first_.resize(n + 1);
        MDAPY_CUDA(cudaMemcpy(first_.data() + 1, p.count, n * sizeof(int), cudaMemcpyDeviceToHost));
        first_[0] = 0;
        std::int64_t sum = 0;
        for (std::size_t i = 1; i <= n; ++i) {
            sum += std::min(first_[i], p.cap);  // (more: found by Mirap::check)
            if (sum > (std::int64_t{1} << 30)) {
                throw std::invalid_argument("MIRAP-X on the device: too many pairs for one device");
            }
            first_[i] = static_cast<int>(sum);
        }
        edges_ = layers_.edges(p.n, first_, basis_, cutoff_);
        net_edges<T><<<blocks(p.n), kBlock>>>(p, edges_);
        MDAPY_LAUNCHED();
        layers_.plan(weights_, p.n);
    }

    int basis_;
    double cutoff_;
    Packed<T> packed_;
    NetWeights<S, T> weights_;
    std::unique_ptr<BlasLibrary> blas_;
    Layers<S, T> layers_;
    NetEdges<T> edges_{};
    Buffer<T> bar_;  // dE / d h^0 (C, pitch)
    std::vector<int> first_;
};

}  // namespace

template <class Real>
std::unique_ptr<EquivariantNet<Real>> make_equivariant(const MirapEquivariant& x) {
    const std::string refusal =
        equivariant_refusal(x.channels, x.l_max, x.orders, x.heads, x.basis, x.hidden, x.ffn);
    if (!refusal.empty()) throw std::invalid_argument(refusal);
    return std::make_unique<Net<EquivariantShape, Real>>(x);
}

template std::unique_ptr<EquivariantNet<float>> make_equivariant<float>(const MirapEquivariant&);
template std::unique_ptr<EquivariantNet<double>> make_equivariant<double>(const MirapEquivariant&);

}  // namespace mdapy::cuda
