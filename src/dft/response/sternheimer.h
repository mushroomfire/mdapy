// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The linear equations of the first-order bands (Sternheimer's) at one
// k-point, on the GPU:
//   (H - e_j + alpha P_v) x_j = b_j,  j < count,
// P_v = sum_v |psi_v><psi_v| over the occupied bands psi (plane waves,
// occupied), e_j the eigenvalue of the occupied band band_of[j], alpha larger
// than the width of the occupied bands, so that the operator is positive on
// the whole space; with b_j in the space of the empty bands, so is x_j. By
// conjugate gradients, preconditioned by 1 / max(1, T_G / (1.35 <psi|T|psi>))
// of the band, as Quantum ESPRESSO's h_diag, every column until the norm of
// its residual is below the tolerance; x holds the first guess and the
// solution. Whole complex bands of one component, norm-conserving.
#pragma once

#include <vector>

#include "dft/core/device.h"
#include "dft/hamiltonian/hamiltonian.h"

namespace mdapy::dft {

struct SternheimerStats {
    int iterations = 0;     // of the slowest column
    double residual = 0.0;  // the largest norm of a residual at the end
};

// P_c b = b - psi (psi^H b) of count columns in place, psi (n, occupied)
void project_empty(Blas& blas, const Complex* psi, std::size_t n, int occupied, Complex* b, int count);

// x = a + s b of n values
void combine(std::size_t n, const Complex* a, double s, const Complex* b, Complex* x);

// out_j = Re sum_G conj(a_jG) b_jG of count columns of n, into out on the host
void column_dots(std::size_t n, int count, const Complex* a, const Complex* b, std::vector<double>& out);

// out_j = sum_G T_G |psi_jG|^2 of count bands at the k-point of h, on the host
void kinetic_energies(Hamiltonian& h, const Complex* psi, int count, std::vector<double>& out);

// The same equations with the shift -e_j and the scale of the preconditioner
// (1.35 times a kinetic energy) of each column given: of a perturbation of
// wave vector q, psi the bands of k+q that P_v projects on and e_j the
// eigenvalues of the bands of k.
SternheimerStats solve_sternheimer(Hamiltonian& h, Blas& blas, const Complex* psi, int occupied,
                                   const std::vector<double>& shifts, const std::vector<double>& scales,
                                   const Complex* b, Complex* x, int count, double alpha, double tolerance,
                                   int max_iterations);

SternheimerStats solve_sternheimer(Hamiltonian& h, Blas& blas, const Complex* psi, int occupied,
                                   const std::vector<double>& eigenvalues, const std::vector<int>& band_of,
                                   const Complex* b, Complex* x, int count, double alpha, double tolerance,
                                   int max_iterations);

}  // namespace mdapy::dft
