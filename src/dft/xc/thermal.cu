// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "dft/xc/thermal.h"

#include <stdexcept>

#include "dft/core/check.h"

namespace mdapy::dft {

namespace {

constexpr unsigned kThermalThreads = 128;  // of a block of the kernel below

__global__ void MDAPY_BOUNDS(kThermalThreads) thermal_lda_kernel(std::size_t count, const double* rho, double kt,
                                                                 double threshold, double* f, double* v, double* tf) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= count) return;
    const double n = rho[2 * i] + rho[2 * i + 1], sign = n < 0.0 ? -1.0 : 1.0;
    f[i] = v[2 * i] = v[2 * i + 1] = tf[i] = 0.0;
    if (!(fabs(n) > threshold)) return;
    using D = Dual<3>;
    const D e = xc::thermal::lda(D::input(sign * rho[2 * i], 0), D::input(sign * rho[2 * i + 1], 1), D::input(kt, 2));
    f[i] = sign * e.v;
    v[2 * i] = e.d[0];
    v[2 * i + 1] = e.d[1];
    tf[i] = sign * kt * e.d[2];
}

}  // namespace

void evaluate_thermal(Functional functional, std::size_t count, const double* rho, double kt, double threshold,
                      double* f, double* v, double* tf) {
    if (!xc::thermal_functional(functional)) throw std::invalid_argument("a functional of the ground state");
    if (!(kt > 0.0)) throw std::invalid_argument("a free energy of exchange and correlation takes a temperature");
    if (count == 0) return;
    const unsigned threads = kThermalThreads;
    const unsigned blocks = static_cast<unsigned>((count + threads - 1) / threads);
    thermal_lda_kernel<<<blocks, threads>>>(count, rho, kt, threshold, f, v, tf);
    check_cuda(cudaGetLastError(), "the kernel of the free energy of exchange and correlation");
}

}  // namespace mdapy::dft
