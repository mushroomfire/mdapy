// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The equivariant layers of MIRAP-X in the training on the GPU.

#pragma once

#include <memory>

#include "calculators/mirap_gradient.h"

namespace mdapy::train {

// The gemm of cuBLAS (hipBLAS) as gradient.cu has it loaded, column-major;
// transposed or not: 1 or 0. They return the status, 0 where all is well.
struct MatrixProducts {
    void* handle = nullptr;
    int (*sgemm)(void*, int, int, int, int, int, const float*, const float*, int, const float*, int,
                 const float*, float*, int) = nullptr;
    int (*dgemm)(void*, int, int, int, int, int, const double*, const double*, int, const double*, int,
                 const double*, double*, int) = nullptr;
};

// Throws std::invalid_argument for layers of sizes without kernels.
template <class Real>
std::unique_ptr<calculators::training::EquivariantTraining<Real>> equivariant(
    const calculators::training::Architecture& a, const calculators::training::Layout& at,
    const MatrixProducts& products);

}  // namespace mdapy::train
