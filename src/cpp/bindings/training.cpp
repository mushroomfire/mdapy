// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Bindings of the frames of a training set and their batches, and of the models
// of files for the sessions that take them.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <charconv>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "bindings/control.h"
#include "bindings/frames.h"
#include "calculators/mirap_batch.h"
#include "calculators/mirap_session.h"

namespace mdapy::bindings {
namespace {

namespace training = calculators::training;

template <class T>
using Array = nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
template <class T>
using Vectors = nb::ndarray<const T, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;

// A NumPy array that owns the memory of a vector, without copying it.
template <class T, class A>
nb::object to_array(std::vector<T, A>&& values, std::initializer_list<std::size_t> shape) {
    auto* owned = new std::vector<T, A>(std::move(values));
    nb::capsule owner(owned, [](void* p) noexcept { delete static_cast<std::vector<T, A>*>(p); });
    return nb::ndarray<nb::numpy, T>(owned->data(), shape.size(), shape.begin(), owner).cast();
}
template <class T, class A>
nb::object to_array(std::vector<T, A>&& values) {
    const std::size_t size = values.size();
    return to_array(std::move(values), {size});
}

template <class Real>
nb::tuple pairs(const neighbor::Frames& frames, double cutoff, nb::handle progress, const CancelToken* cancel) {
    training::FramePairs<Real> found;
    run_released(
        [&](const Control& control) { found = training::frame_pairs<Real>(frames, cutoff, control); }, progress,
        cancel);
    const std::size_t count = found.neighbors.size();
    return nb::make_tuple(to_array(std::move(found.offsets)), to_array(std::move(found.neighbors)),
                          to_array(std::move(found.vectors), {count, 3}));
}

nb::tuple frame_pairs(frames::Starts starts, frames::Positions positions, frames::Matrices matrices,
                      frames::Origins origins, frames::Flags pbc, double cutoff, bool single, nb::handle progress,
                      const CancelToken* cancel) {
    const neighbor::Frames all = frames::of(starts, positions, matrices, origins, pbc);
    return single ? pairs<float>(all, cutoff, progress, cancel) : pairs<double>(all, cutoff, progress, cancel);
}

template <class Real>
nb::dict frame_batch(Array<std::int64_t> frames, Array<std::int32_t> species, Array<std::int64_t> offsets,
                     Array<std::int32_t> neighbors, Vectors<Real> vectors, const std::vector<std::int64_t>& chosen,
                     int types, double cutoff_angular) {
    training::FrameSet<Real> set;
    const std::size_t atoms = species.shape(0), pairs = neighbors.shape(0);
    if (frames.shape(0) < 1 || frames.data()[frames.shape(0) - 1] != static_cast<std::int64_t>(atoms) ||
        offsets.shape(0) != atoms + 1 || offsets.data()[atoms] != static_cast<std::int64_t>(pairs) ||
        vectors.shape(0) != pairs) {
        throw std::invalid_argument("the arrays of the frames do not match");
    }
    set.count = static_cast<std::int64_t>(frames.shape(0)) - 1;
    set.frames = frames.data();
    set.species = species.data();
    set.offsets = offsets.data();
    set.neighbors = neighbors.data();
    set.vectors = vectors.data();
    training::FrameBatch<Real> batch;
    {
        nb::gil_scoped_release release;
        batch = training::frame_batch(set, chosen, types, cutoff_angular);
    }
    nb::dict out;
    out["slots"] = batch.slots;
    out["most"] = batch.most;
    out["most_near"] = batch.most_near;
    out["frames"] = to_array(std::move(batch.frames));
    out["atoms"] = to_array(std::move(batch.atoms));
    out["species"] = to_array(std::move(batch.species));
    out["first"] = to_array(std::move(batch.first));
    out["near"] = to_array(std::move(batch.near));
    const std::size_t count = batch.neighbors.size();
    out["neighbors"] = to_array(std::move(batch.neighbors));
    out["vectors"] = to_array(std::move(batch.vectors), {count, 3});
    return out;
}

// The numbers as mirap writes those of a model, "%.10e" or with other digits, with
// spaces between.
nb::bytes model_numbers(Array<double> numbers, int digits) {
    if (digits < 0 || digits > 16) throw std::invalid_argument("digits must be 0 to 16");
    const auto n = static_cast<std::int64_t>(numbers.shape(0));
    const double* x = numbers.data();
    constexpr std::int64_t kPart = 1 << 14;
    std::vector<std::string> parts(static_cast<std::size_t>((n + kPart - 1) / kPart));
    std::string text;
    {
        nb::gil_scoped_release release;
        parallel_for(n, kPart, [&](std::int64_t begin, std::int64_t end) {
            std::string& part = parts[static_cast<std::size_t>(begin / kPart)];
            char buffer[32];
            for (std::int64_t i = begin; i < end; ++i) {
                if (i > 0) part += ' ';
                part.append(buffer,
                            std::to_chars(buffer, buffer + sizeof(buffer), x[i], std::chars_format::scientific, digits).ptr);
            }
        });
        for (const std::string& part : parts) text += part;
    }
    return nb::bytes(text.data(), text.size());
}

nb::dict invariants(const training::Invariants& a) {
    nb::dict d;
    d["widths"] = a.widths;
    d["ranks"] = a.ranks;
    d["features"] = a.features;
    d["inter_size"] = a.inter_size;
    d["quad"] = a.quad;
    d["cubic"] = a.cubic;
    d["inter"] = a.inter;
    d["square"] = a.square;
    d["quad_c"] = a.quad_c;
    d["cubic_c"] = a.cubic_c;
    d["inter_c"] = a.inter_c;
    return d;
}

// The architecture as mlip/_trainer.py gives it, and the arguments of
// MirapSession.set_model; None for a model that no session computes.
nb::object session_model(const calculators::MirapModel& model, const std::vector<int>& keep) {
    auto found = training::session_model(model, keep);
    if (!found) return nb::none();
    const training::Architecture& a = found->architecture;
    nb::dict d;
    d["types"] = a.types;
    d["basis"] = a.basis;
    d["modes"] = a.modes;
    d["embedding"] = a.embedding;
    d["neurons"] = a.neurons;
    d["experts"] = a.experts;
    d["gate_embedding"] = a.gate_embedding;
    d["gate_hidden"] = a.gate_hidden;
    d["rc_radial"] = a.rc_radial;
    d["rc_angular"] = a.rc_angular;
    d["zbl"] = a.zbl;
    d["takeover"] = a.takeover;
    d["features"] = a.net_features();
    d["local"] = invariants(a.local);
    d["messages"] = nb::none();
    if (a.message_basis > 0) {
        nb::dict messages = invariants(a.messages);
        messages["basis"] = a.message_basis;
        messages["hidden"] = a.message_hidden;
        d["messages"] = messages;
    }
    return nb::make_tuple(d, nb::make_tuple(to_array(std::move(found->parameters)), to_array(std::move(found->e_ref)),
                                            to_array(std::move(found->q_mean)), to_array(std::move(found->q_inv_std))));
}

template <class Real>
void bind_batch(nb::module_& m) {
    m.def("frame_batch", &frame_batch<Real>, nb::arg("frames"), nb::arg("species"), nb::arg("offsets"),
          nb::arg("neighbors"), nb::arg("vectors").noconvert(), nb::arg("chosen"), nb::arg("types"),
          nb::arg("cutoff_angular"));
}

}  // namespace

void bind_training(nb::module_& m) {
    m.def("frame_pairs", &frame_pairs, nb::arg("starts"), nb::arg("positions"), nb::arg("matrices"),
          nb::arg("origins"), nb::arg("pbc"), nb::arg("cutoff"), nb::arg("single"),
          nb::arg("progress") = nb::none(), nb::arg("cancel").none() = nullptr);
    m.def("session_model", &session_model, nb::arg("model"), nb::arg("keep"));
    m.def("model_numbers", &model_numbers, nb::arg("numbers"), nb::arg("digits") = 10);
    bind_batch<float>(m);
    bind_batch<double>(m);
}

}  // namespace mdapy::bindings
