// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// _train: the training of MIRAP models on the GPU, in the GPU part beside _dft
// (cmake/train.cmake).

#include <nanobind/nanobind.h>

#include "bindings/mirap_gradient.h"
#include "dft/core/check.h"
#include "train/gradient.h"

NB_MODULE(_train, m) {
    m.doc() = "The training of MIRAP models on the GPU (internal; use the Python API).";
    m.def("device_count", &mdapy::dft::device_count);
    m.def("memory_peak", &mdapy::train::memory_peak, nanobind::arg("reset") = false);
    mdapy::bindings::bind_training_gradient<struct OnGpu>(m, &mdapy::train::session);
}
