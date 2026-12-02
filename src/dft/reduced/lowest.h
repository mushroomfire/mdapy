// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

// The lowest eigenvalues of many small Hermitian matrices on the GPU, one
// block of threads a matrix: Householder's reduction to a real tridiagonal
// matrix (as LAPACK's zhetd2), then bisection by Sturm counts for each of the
// lowest eigenvalues. No eigenvectors.
#pragma once

#include "dft/core/portable.h"

#include <cstddef>

#include "dft/core/device.h"

namespace mdapy::dft {

// a: count Hermitian matrices (count, n, n) row by row on the device, both
// triangles, overwritten; values (count, lowest) on the device, ascending.
// n at most 1024, lowest at most n.
void lowest_eigenvalues(std::size_t count, int n, Complex* a, int lowest, double* values);

// The same of generalized problems a x = e b x, b positive definite (count,
// n, n), both overwritten: b by its Cholesky factor, a by L^-1 a L^-H.
// Throws when a b is not positive definite.
void lowest_generalized(std::size_t count, int n, Complex* a, Complex* b, int lowest, double* values);

}  // namespace mdapy::dft
