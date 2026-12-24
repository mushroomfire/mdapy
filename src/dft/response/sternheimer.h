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
// with an overlap, spsi = S psi: b - S psi (psi^H b)
void project_empty(Blas& blas, const Complex* psi, std::size_t n, int occupied, Complex* b, int count,
                   const Complex* spsi = nullptr);

// x = a + s b of n values
void combine(std::size_t n, const Complex* a, double s, const Complex* b, Complex* x);

// out_j = Re sum_G conj(a_jG) b_jG of count columns of n, into out on the host
void column_dots(std::size_t n, int count, const Complex* a, const Complex* b, std::vector<double>& out);

// out_j = sum_G T_G |psi_jG|^2 of count bands at the k-point of h, on the host
void kinetic_energies(Hamiltonian& h, const Complex* psi, int count, std::vector<double>& out);

// The same equations with the shift -e_j and the scale of the preconditioner
// (1.35 times a kinetic energy) of each column given: of a perturbation of
// wave vector q, psi the bands of k+q that P_v projects on and e_j the
// eigenvalues of the bands of k. With an overlap S of h (ultrasoft), spsi =
// S psi on the device: (H - e_j S + alpha S P_v S) x_j = b_j, b_j with no
// part along the S psi.
SternheimerStats solve_sternheimer(Hamiltonian& h, Blas& blas, const Complex* psi, int occupied,
                                   const std::vector<double>& shifts, const std::vector<double>& scales,
                                   const Complex* b, Complex* x, int count, double alpha, double tolerance,
                                   int max_iterations, const Complex* spsi = nullptr);

SternheimerStats solve_sternheimer(Hamiltonian& h, Blas& blas, const Complex* psi, int occupied,
                                   const std::vector<double>& eigenvalues, const std::vector<int>& band_of,
                                   const Complex* b, Complex* x, int count, double alpha, double tolerance,
                                   int max_iterations, const Complex* spsi = nullptr);

// The same equations at several k-points in one launch, for k-points whose
// columns do not fill the GPU one at a time: the columns of every k-point one
// after the other, each of rows values, the plane waves of its k-point and
// zeros after them (pad_columns, unpad_columns). Whole complex bands of one
// component, norm-conserving, the potential of h on its whole grid.
class SternheimerBatch {
public:
    // rows: the most plane waves of a k-point; most: the most occupied bands
    // of one
    SternheimerBatch(Hamiltonian& h, std::size_t rows, int kpoints, int most);
    // The k-point set in h, the next one: its occupied bands psi (plane
    // waves, occupied) and of each of its columns the shift and the scale,
    // as solve_sternheimer takes them.
    void add(const Complex* psi, int occupied, const std::vector<double>& shifts, const std::vector<double>& scales);
    int columns() const noexcept { return static_cast<int>(shifts_.size()); }
    std::size_t rows() const noexcept { return rows_; }
    // b and x (rows, columns()) on the device; x holds the first guess and
    // the solution. The iterations are those of the slowest column.
    SternheimerStats solve(const Complex* b, Complex* x, double alpha, double tolerance, int max_iterations);

private:
    void apply(const Complex* y, Complex* out, double alpha);

    Hamiltonian& h_;
    std::size_t rows_;
    int kpoints_, most_, added_ = 0;
    std::vector<double> shifts_, scales_;
    std::vector<int> owner_;  // the k-point of each column
    DeviceArray<double> kinetic_;       // (k-points, rows)
    DeviceArray<std::int64_t> box_;     // (k-points, rows), -1 after the plane waves
    DeviceArray<Complex> beta_, psi_;   // (k-points, projectors, rows) and (k-points, most, rows)
    DeviceArray<int> owner_d_;
    DeviceArray<double> shifts_d_, scales_d_;
    DeviceArray<Complex> boxes_, projections_, scaled_, overlaps_, r_, z_, p_, ap_;
};

// count columns of n values into columns of rows values, zeros after the n,
// and back
void pad_columns(const Complex* in, std::size_t n, int count, Complex* out, std::size_t rows);
void unpad_columns(const Complex* in, std::size_t rows, int count, Complex* out, std::size_t n);

}  // namespace mdapy::dft
