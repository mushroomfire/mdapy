// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The gradient of the training of MIRAP models for Python: of the module _train
// on the GPU, and of _core.testing on the processor.

#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "calculators/mirap_gradient.h"

namespace mdapy::bindings {

namespace nb = nanobind;
namespace training = calculators::training;

template <class T>
using TrainingArray = nb::ndarray<const T, nb::c_contig, nb::device::cpu>;

// the architecture as mlip/_trainer.py gives it
inline training::Architecture training_architecture(const nb::dict& d) {
    training::Architecture a;
    const auto read = [&](const char* name, auto& to) {
        to = nb::cast<std::decay_t<decltype(to)>>(d[name]);
    };
    read("types", a.types);
    read("basis", a.basis);
    read("modes", a.modes);
    read("l_max", a.l_max);
    read("widths", a.widths);
    read("ranks", a.ranks);
    read("embedding", a.embedding);
    read("neurons", a.neurons);
    read("experts", a.experts);
    read("gate_embedding", a.gate_embedding);
    read("gate_hidden", a.gate_hidden);
    read("rc_radial", a.rc_radial);
    read("rc_angular", a.rc_angular);
    read("features", a.features);
    read("inter_size", a.inter_size);
    read("quad", a.quad);
    read("cubic", a.cubic);
    read("inter", a.inter);
    read("square", a.square);
    read("quad_c", a.quad_c);
    read("cubic_c", a.cubic_c);
    read("inter_c", a.inter_c);
    read("zbl", a.zbl);
    a.complete();
    return a;
}

// the name and the shape of each parameter, in their order in the flat vector
inline std::vector<std::tuple<std::string, std::vector<std::int64_t>>> training_parameters(
    const nb::dict& architecture) {
    std::vector<std::tuple<std::string, std::vector<std::int64_t>>> out;
    for (const training::Parameter& p : training::Layout(training_architecture(architecture)).list) {
        out.emplace_back(p.name, p.shape);
    }
    return out;
}

inline nb::object training_array(const std::vector<double>& x) {
    auto* data = new double[x.size()];
    std::copy(x.begin(), x.end(), data);
    nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<double*>(p); });
    return nb::ndarray<nb::numpy, double, nb::ndim<1>>(data, {x.size()}, owner).cast();
}

// loss, energies, forces, virials and gradient; batch: the arrays of
// training::Batch by name
template <class Compute>
nb::tuple training_gradient(Compute compute, const nb::dict& architecture,
                            const TrainingArray<double>& parameters, const TrainingArray<double>& e_ref,
                            const TrainingArray<double>& q_mean, const TrainingArray<double>& q_inv_std,
                            const nb::dict& batch, const std::vector<double>& weights) {
    const training::Architecture a = training_architecture(architecture);
    const auto sized = [](std::size_t size, std::size_t expected, const char* name) {
        if (size != expected) throw std::invalid_argument(std::string("the size of ") + name);
    };
    const auto types = static_cast<std::size_t>(a.types);
    const auto features = static_cast<std::size_t>(a.features);
    sized(parameters.size(), static_cast<std::size_t>(training::Layout(a).size), "parameters");
    sized(e_ref.size(), types, "e_ref");
    sized(q_mean.size(), features, "q_mean");
    sized(q_inv_std.size(), features, "q_inv_std");
    sized(weights.size(), 3, "weights");
    const auto species = nb::cast<TrainingArray<std::int32_t>>(batch["species"]);
    const auto frames = nb::cast<TrainingArray<std::int64_t>>(batch["frames"]);
    const auto offsets = nb::cast<TrainingArray<std::int64_t>>(batch["offsets"]);
    const auto neighbors = nb::cast<TrainingArray<std::int64_t>>(batch["neighbors"]);
    const auto vectors = nb::cast<TrainingArray<double>>(batch["vectors"]);
    const auto energy = nb::cast<TrainingArray<double>>(batch["energy"]);
    const auto forces = nb::cast<TrainingArray<double>>(batch["forces"]);
    const auto virial = nb::cast<TrainingArray<double>>(batch["virial"]);
    const auto weight = nb::cast<TrainingArray<double>>(batch["weight"]);
    const auto has_energy = nb::cast<TrainingArray<std::uint8_t>>(batch["has_energy"]);
    const auto has_forces = nb::cast<TrainingArray<std::uint8_t>>(batch["has_forces"]);
    const auto has_virial = nb::cast<TrainingArray<std::uint8_t>>(batch["has_virial"]);
    const std::size_t n = species.size(), count = weight.size(), pairs = neighbors.size();
    sized(frames.size(), count + 1, "frames");
    sized(offsets.size(), n + 1, "offsets");
    sized(static_cast<std::size_t>(offsets.data()[n]), pairs, "neighbors");
    sized(vectors.size(), 3 * pairs, "vectors");
    sized(energy.size(), count, "energy");
    sized(forces.size(), 3 * n, "forces");
    sized(virial.size(), 9 * count, "virial");
    sized(has_energy.size(), count, "has_energy");
    sized(has_forces.size(), n, "has_forces");
    sized(has_virial.size(), count, "has_virial");
    training::Batch b;
    b.atoms = static_cast<std::int64_t>(n);
    b.frames_count = static_cast<std::int64_t>(count);
    b.species = species.data();
    b.frames = frames.data();
    b.offsets = offsets.data();
    b.neighbors = neighbors.data();
    b.vectors = vectors.data();
    b.energy = energy.data();
    b.forces = forces.data();
    b.virial = virial.data();
    b.weight = weight.data();
    b.has_energy = has_energy.data();
    b.has_forces = has_forces.data();
    b.has_virial = has_virial.data();
    b.lambda_e = weights[0];
    b.lambda_f = weights[1];
    b.lambda_v = weights[2];
    training::Outcome out;
    {
        nb::gil_scoped_release release;
        out = compute(a, training::Numbers{parameters.data(), e_ref.data(), q_mean.data(), q_inv_std.data()}, b);
    }
    return nb::make_tuple(out.loss, training_array(out.energies), training_array(out.forces),
                          training_array(out.virials), training_array(out.gradient));
}

template <class Compute>
void bind_training_gradient(nb::module_& m, Compute compute) {
    m.def("mirap_parameters", &training_parameters, nb::arg("architecture"));
    m.def(
        "mirap_gradient",
        [compute](const nb::dict& architecture, const TrainingArray<double>& parameters,
                  const TrainingArray<double>& e_ref, const TrainingArray<double>& q_mean,
                  const TrainingArray<double>& q_inv_std, const nb::dict& batch,
                  const std::vector<double>& weights) {
            return training_gradient(compute, architecture, parameters, e_ref, q_mean, q_inv_std, batch,
                                     weights);
        },
        nb::arg("architecture"), nb::arg("parameters"), nb::arg("e_ref"), nb::arg("q_mean"),
        nb::arg("q_inv_std"), nb::arg("batch"), nb::arg("weights"));
}

}  // namespace mdapy::bindings
