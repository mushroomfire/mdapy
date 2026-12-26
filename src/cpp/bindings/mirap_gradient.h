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
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "calculators/mirap_gradient.h"

namespace mdapy::bindings {

namespace nb = nanobind;
namespace training = calculators::training;

template <class T>
using TrainingArray = nb::ndarray<const T, nb::c_contig, nb::device::cpu>;

// the architecture as mlip/_trainer.py gives it
template <class T>
void training_read(const nb::dict& d, const char* name, T& to) {
    to = nb::cast<T>(d[name]);
}

inline void training_invariants(const nb::dict& d, training::Invariants& a) {
    training_read(d, "widths", a.widths);
    training_read(d, "ranks", a.ranks);
    training_read(d, "features", a.features);
    training_read(d, "inter_size", a.inter_size);
    training_read(d, "quad", a.quad);
    training_read(d, "cubic", a.cubic);
    training_read(d, "inter", a.inter);
    training_read(d, "square", a.square);
    training_read(d, "quad_c", a.quad_c);
    training_read(d, "cubic_c", a.cubic_c);
    training_read(d, "inter_c", a.inter_c);
}

inline training::Architecture training_architecture(const nb::dict& d) {
    training::Architecture a;
    const auto read = [&](const char* name, auto& to) { training_read(d, name, to); };
    read("types", a.types);
    read("basis", a.basis);
    read("modes", a.modes);
    read("embedding", a.embedding);
    read("neurons", a.neurons);
    read("experts", a.experts);
    read("gate_embedding", a.gate_embedding);
    read("gate_hidden", a.gate_hidden);
    read("rc_radial", a.rc_radial);
    read("rc_angular", a.rc_angular);
    read("zbl", a.zbl);
    read("takeover", a.takeover);
    training_invariants(nb::cast<nb::dict>(d["local"]), a.local);
    if (!d["messages"].is_none()) {
        const auto messages = nb::cast<nb::dict>(d["messages"]);
        training_read(messages, "basis", a.message_basis);
        training_read(messages, "hidden", a.message_hidden);
        training_invariants(messages, a.messages);
    }
    if (d.contains("equivariant") && !d["equivariant"].is_none()) {
        const auto from = nb::cast<nb::dict>(d["equivariant"]);
        training::EquivariantSizes& x = a.equivariant;
        training_read(from, "channels", x.channels);
        training_read(from, "l_max", x.l_max);
        training_read(from, "orders", x.orders);
        training_read(from, "layers", x.layers);
        training_read(from, "basis", x.basis);
        training_read(from, "hidden", x.hidden);
        training_read(from, "heads", x.heads);
        training_read(from, "ffn", x.ffn);
        training_read(from, "type_dim", x.type_dim);
        training_read(from, "cutoff", x.cutoff);
        training_read(from, "paths", x.paths);
        training_read(from, "gaunt_at", x.gaunt_at);
        training_read(from, "gaunt", x.gaunt);
    }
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

inline void training_size(std::size_t size, std::size_t expected, const char* name) {
    if (size != expected) throw std::invalid_argument(std::string("the size of ") + name);
}

// A batch in the memory of a session, until it is loaded.
template <class Module>
struct PreparedBatch {
    std::unique_ptr<training::Prepared> batch;
};

// A training::Session with the sizes of what Python gives it checked. Module: a
// type of the module it is for, since nanobind knows a type once.
template <class Module>
class TrainingSession {
public:
    TrainingSession(const training::Architecture& a, bool single, std::unique_ptr<training::Session> session)
        : types_(static_cast<std::size_t>(a.types)),
          features_(static_cast<std::size_t>(a.net_features())),
          parameters_(static_cast<std::size_t>(training::Layout(a).size)),
          single_(single),
          session_(std::move(session)) {}

    void set_model(const TrainingArray<double>& parameters, const TrainingArray<double>& e_ref,
                   const TrainingArray<double>& q_mean, const TrainingArray<double>& q_inv_std) {
        training_size(parameters.size(), parameters_, "parameters");
        training_size(e_ref.size(), types_, "e_ref");
        training_size(q_mean.size(), features_, "q_mean");
        training_size(q_inv_std.size(), features_, "q_inv_std");
        const training::Numbers numbers{parameters.data(), e_ref.data(), q_mean.data(), q_inv_std.data()};
        nb::gil_scoped_release release;
        session_->set_model(numbers);
        model_ = true;
    }

    // the arrays of training::Batch by name; the weights of the energies, the
    // forces and the virials
    std::unique_ptr<PreparedBatch<Module>> prepare(const nb::dict& batch, const std::vector<double>& weights) {
        training_size(weights.size(), 3, "weights");
        const auto species = nb::cast<TrainingArray<std::int32_t>>(batch["species"]);
        const auto frames = nb::cast<TrainingArray<std::int64_t>>(batch["frames"]);
        const auto first = nb::cast<TrainingArray<std::int64_t>>(batch["first"]);
        const auto near = nb::cast<TrainingArray<std::int64_t>>(batch["near"]);
        const auto neighbors = nb::cast<TrainingArray<std::int32_t>>(batch["neighbors"]);
        const auto vectors = nb::cast<nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>>(batch["vectors"]);
        const auto energy = nb::cast<TrainingArray<double>>(batch["energy"]);
        const auto forces = nb::cast<TrainingArray<double>>(batch["forces"]);
        const auto virial = nb::cast<TrainingArray<double>>(batch["virial"]);
        const auto weight = nb::cast<TrainingArray<double>>(batch["weight"]);
        const auto has_energy = nb::cast<TrainingArray<std::uint8_t>>(batch["has_energy"]);
        const auto has_forces = nb::cast<TrainingArray<std::uint8_t>>(batch["has_forces"]);
        const auto has_virial = nb::cast<TrainingArray<std::uint8_t>>(batch["has_virial"]);
        training::Batch b;
        b.slots = nb::cast<int>(batch["slots"]);
        b.most = nb::cast<std::int64_t>(batch["most"]);
        b.most_near = nb::cast<std::int64_t>(batch["most_near"]);
        const std::size_t n = species.size(), count = weight.size(), pairs = neighbors.size();
        const std::size_t slots = static_cast<std::size_t>(b.slots);
        if (n < 1 || count < 1 || b.slots < 1) throw std::invalid_argument("a batch without atoms");
        training_size(frames.size(), count + 1, "frames");
        training_size(static_cast<std::size_t>(frames.data()[count]), n, "species");
        training_size(first.size(), n * slots + 1, "first");
        training_size(near.size(), n * slots, "near");
        training_size(static_cast<std::size_t>(first.data()[n * slots]), pairs, "neighbors");
        training_size(vectors.size(), 3 * pairs, "vectors");
        if (vectors.dtype() != (single_ ? nb::dtype<float>() : nb::dtype<double>())) {
            throw std::invalid_argument("the precision of the vectors is not that of the session");
        }
        training_size(energy.size(), count, "energy");
        training_size(forces.size(), 3 * n, "forces");
        training_size(virial.size(), 9 * count, "virial");
        training_size(has_energy.size(), count, "has_energy");
        training_size(has_forces.size(), n, "has_forces");
        training_size(has_virial.size(), count, "has_virial");
        b.atoms = static_cast<std::int64_t>(n);
        b.frames_count = static_cast<std::int64_t>(count);
        b.species = species.data();
        b.frames = frames.data();
        b.first = first.data();
        b.near = near.data();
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
        auto out = std::make_unique<PreparedBatch<Module>>();
        nb::gil_scoped_release release;
        out->batch = session_->prepare(b);
        return out;
    }

    void load(PreparedBatch<Module>& batch) {
        if (batch.batch == nullptr) throw std::invalid_argument("a batch is loaded once");
        nb::gil_scoped_release release;
        loaded_ = false;
        session_->load(std::move(batch.batch));
        loaded_ = true;
    }

    // the loss, once the gradient is ready too
    double step() {
        check();
        nb::gil_scoped_release release;
        const double loss = session_->step();
        session_->wait();
        return loss;
    }

    // the loss alone
    double evaluate() {
        check();
        nb::gil_scoped_release release;
        return session_->evaluate();
    }

    double update(double rate, double decay) {
        nb::gil_scoped_release release;
        const double norm = session_->update(rate, decay);
        session_->wait();
        return norm;
    }

    nb::object parameters() {
        if (!model_) throw std::invalid_argument("a session without a model");
        return training_array(session_->parameters());
    }

    void set_references(const TrainingArray<double>& e_ref) {
        training_size(e_ref.size(), types_, "e_ref");
        session_->set_references(e_ref.data());
    }

    // three arrays in the places of the parameters, and the steps done
    nb::tuple optimizer_state() {
        const training::OptimizerState s = session_->optimizer_state();
        return nb::make_tuple(training_array(s.states[0]), training_array(s.states[1]), training_array(s.states[2]),
                              s.steps);
    }
    void set_optimizer_state(const TrainingArray<double>& first, const TrainingArray<double>& second,
                             const TrainingArray<double>& highest, std::int64_t steps) {
        for (const auto* x : {&first, &second, &highest}) training_size(x->size(), parameters_, "the state");
        const double* states[3] = {first.data(), second.data(), highest.data()};
        session_->set_optimizer_state(states, steps);
    }

    // mean, least and largest value of each feature over the atoms of the batch
    nb::tuple feature_ranges() {
        check();
        const training::FeatureRanges r = session_->feature_ranges();
        return nb::make_tuple(training_array(r.mean), training_array(r.least), training_array(r.most));
    }

    // the last hidden layer and the features of each atom, one after the other
    nb::object rows() {
        check();
        std::vector<double> rows;
        {
            nb::gil_scoped_release release;
            rows = session_->rows();
        }
        return training_array(rows);
    }

    // of the frames, in the last step
    nb::object energies() {
        check();
        return training_array(session_->energies());
    }

    // loss, energies, forces, virials and gradient of the last step, the
    // gradient empty where there is none
    nb::tuple outcome() {
        check();
        training::Outcome out;
        {
            nb::gil_scoped_release release;
            out = session_->outcome();
        }
        return nb::make_tuple(out.loss, training_array(out.energies), training_array(out.forces),
                              training_array(out.virials), training_array(out.gradient));
    }

private:
    void check() const {
        if (!model_ || !loaded_) throw std::invalid_argument("a step needs a model and a batch");
    }

    std::size_t types_, features_, parameters_;
    bool single_;
    std::unique_ptr<training::Session> session_;
    bool model_ = false, loaded_ = false;
};

using MakeTrainingSession = std::unique_ptr<training::Session> (*)(const training::Architecture&, bool);

template <class Module>
void bind_training_gradient(nb::module_& m, MakeTrainingSession make) {
    m.def("mirap_parameters", &training_parameters, nb::arg("architecture"));
    using Session = TrainingSession<Module>;
    nb::class_<PreparedBatch<Module>>(m, "MirapBatch");
    nb::class_<Session>(m, "MirapSession")
        .def("set_model", &Session::set_model, nb::arg("parameters"), nb::arg("e_ref"),
             nb::arg("q_mean"), nb::arg("q_inv_std"))
        .def("prepare", &Session::prepare, nb::arg("batch"), nb::arg("weights"))
        .def("load", &Session::load, nb::arg("batch"))
        .def("step", &Session::step)
        .def("evaluate", &Session::evaluate)
        .def("update", &Session::update, nb::arg("rate"), nb::arg("decay"))
        .def("parameters", &Session::parameters)
        .def("set_references", &Session::set_references, nb::arg("e_ref"))
        .def("optimizer_state", &Session::optimizer_state)
        .def("set_optimizer_state", &Session::set_optimizer_state, nb::arg("first"), nb::arg("second"),
             nb::arg("highest"), nb::arg("steps"))
        .def("feature_ranges", &Session::feature_ranges)
        .def("rows", &Session::rows)
        .def("energies", &Session::energies)
        .def("outcome", &Session::outcome);
    m.def(
        "mirap_session",
        [make](const nb::dict& architecture, bool single) {
            const training::Architecture a = training_architecture(architecture);
            return std::make_unique<Session>(a, single, make(a, single));
        },
        nb::arg("architecture"), nb::arg("single") = false);
}

}  // namespace mdapy::bindings
