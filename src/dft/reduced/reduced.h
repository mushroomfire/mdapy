// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

// The reduced (Shirley) Hamiltonian of a fixed set of plane waves: a basis B
// of r functions on the plane waves of a Hamiltonian in fixed-sphere mode,
// orthonormal, and at each k (fractions of the reciprocal vectors, k_c its
// Cartesian vector)
//   H_B(k) = A0 + sum_a k_c,a A1_a + |k_c|^2 / 2 + P(k)^H D P(k),
//   S_B(k) = 1 + P(k)^H q P(k)       (with an overlap),
// A0 = B^H (|G|^2 / 2 + V) B, A1_a = B^H G_a B, P(k) = <beta(k)|B>: the
// Galerkin image of H(k) and S(k) on B exp(ik.r), exact to rounding.
#pragma once

#include "dft/core/portable.h"

#include <array>
#include <complex>
#include <cstddef>
#include <vector>

#include "dft/blas/blas.h"
#include "dft/core/device.h"
#include "dft/hamiltonian/hamiltonian.h"

namespace mdapy::dft {

class Reduced {
public:
    // h: in fixed-sphere mode, its potential and strengths (and overlaps) set;
    // basis: r functions on its plane waves at Gamma, (r, n) by rows on the
    // host (the plane waves of a function the fastest), orthonormal; n must
    // be the number of those plane waves.
    Reduced(Hamiltonian& h, const std::complex<double>* basis, int rank, std::size_t n);
    int rank() const noexcept { return r_; }
    std::size_t plane_waves() const noexcept { return n_; }
    bool overlap() const noexcept { return h_.has_overlap(); }
    // H_B(k) of each k into h (count, r, r) row by row on the host, and S_B(k)
    // into s when the Hamiltonian has an overlap (else s is not touched; it
    // may be null); the matrices of the first `rank` functions alone when
    // rank (<= r) is given, (count, rank, rank).
    void matrices(const std::vector<Vec3>& kpoints, std::complex<double>* h, std::complex<double>* s, int rank = 0);
    // The lowest `bands` eigenvalues of H_B(k) at each k into values (count,
    // bands) on the host, solved on the GPU (dft/reduced/lowest.h); of the
    // first `rank` functions when given; with an overlap, of H_B x = e S_B x.
    void eigenvalues(const std::vector<Vec3>& kpoints, int bands, double* values, int rank = 0);
    // The first rank left singular vectors of count vectors of n plane waves
    // (count, n) by rows on the host, into basis (rank, n) by rows, and their
    // singular values (rank), descending: the eigenvectors of the largest
    // eigenvalues of U U^H on the GPU (dft/lapack).
    static void basis(const std::complex<double>* vectors, std::size_t count, std::size_t n, int rank,
                      Kernels kernels, std::complex<double>* basis, double* singular);

private:
    // the matrices of batches of the k-points: downloaded into h (and s), or
    // their lowest eigenvalues into values
    void run(const std::vector<Vec3>& kpoints, int rank, std::complex<double>* h, std::complex<double>* s, int bands,
             double* values);
    Hamiltonian& h_;
    int r_;
    std::size_t n_;
    Blas blas_;
    DeviceArray<Complex> basis_, a0_, a1_, work_, beta_, p_, dp_, m_, out_, sout_;
    DeviceArray<double> values_;
    std::array<std::array<double, 3>, 3> b_{};  // the reciprocal vectors (rows), 1/bohr
};

}  // namespace mdapy::dft
