// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// _train: the training of MIRAP models on the GPU, in the GPU part beside _dft
// (cmake/train.cmake).

#include <nanobind/nanobind.h>
#include <nanobind/stl/pair.h>

#include <utility>

#include "bindings/mirap_gradient.h"
#include "cuda/cuda.h"
#include "dft/core/check.h"
#include "train/gradient.h"

NB_MODULE(_train, m) {
    m.doc() = "The training of MIRAP models on the GPU (internal; use the Python API).";
    m.def("device_count", &mdapy::dft::device_count);
    m.def("memory_peak", &mdapy::train::memory_peak, nanobind::arg("reset") = false);
    // for tests, of the layers of MIRAP-X: the bytes they hold and the allocations
    // refused to them; the refusals of cuda.h
    m.def("_layers_memory", [] {
        const mdapy::cuda::DeviceMemory memory = mdapy::cuda::device_memory();
        return std::pair(memory.held, memory.refused);
    });
    m.def("_refuse_beyond", &mdapy::cuda::refuse_beyond, nanobind::arg("bytes"));
    m.def("_refuse_some", &mdapy::cuda::refuse_some, nanobind::arg("after"), nanobind::arg("count"));
    mdapy::bindings::bind_training_gradient<struct OnGpu>(m, &mdapy::train::session);
}
