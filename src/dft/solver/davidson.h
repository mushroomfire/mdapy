// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The lowest eigenpairs of H psi = e S psi of a k-point by block Davidson, on
// the GPU: an orthonormal basis grown by the preconditioned residuals of the
// bands not yet converged (as many as fit), Rayleigh-Ritz in it with cuSOLVER,
// and a restart from the Ritz vectors once the basis is full. The residual of
// a band of eigenvalue e is preconditioned by 1 / (H_GG - e), the difference
// bounded below by a smooth maximum with one rydberg (Davidson's diagonal
// preconditioner). New vectors are scaled to unit norm, made orthogonal to the
// basis and among themselves by Cholesky QR, twice; when the factor is ill
// conditioned, by the eigenvectors of their overlap, dropping the directions of
// eigenvalues below 1e-10. The matrix of H in the basis grows by the columns of
// the new vectors. With an overlap the projections <beta|basis> follow the
// basis through every linear step, so that S never has to be applied: the
// metric is a^H b + (beta^H a)^H q (beta^H b), and H w adds beta D (beta^H w).
// A guess that is orthonormal already, as the bands of the step before, is
// taken as it is; at a restart H in the basis of the Ritz vectors is
// diag(e). Only the bands still open have their residuals computed; a
// band that converges is checked again with all the others before a restart
// and at the end, and opened again if it no longer is. With the real bands of
// Gamma (Hamiltonian::gamma) the products, the subspace and the projections
// are real (dft/hamiltonian/gamma.h). With a band group of several processes
// (dft/core/group.h), each holds the rows of its part of the plane waves of
// the basis: the products over the plane waves are summed over the group, H
// is applied to whole columns after a transpose and back, and the small
// eigenproblems and Cholesky factors are those of rank 0, except the
// eigenvectors of a large Rayleigh-Ritz, of which each rank makes a part
// where all found the same eigenvalues (Lapack::Part); the bands come in
// and go out as the rows of each process (BandGroup::first and rows of
// Hamiltonian::rows).

#pragma once

#include "dft/core/portable.h"

#include <vector>

#include "dft/blas/blas.h"
#include "dft/core/device.h"
#include "dft/core/group.h"
#include "dft/hamiltonian/hamiltonian.h"
#include "dft/lapack/lapack.h"

namespace mdapy::dft {

// The smallest subspace whose eigenvectors the ranks of a band group make in
// parts, negative for MDAPY's choice (384), and how many Rayleigh-Ritz the
// process has made in parts. Of the process, for the tests.
void set_eigh_parts(int smallest);
long long eigh_parts_made();

struct DavidsonResult {
    int iterations = 0;    // of the subspace
    int converged = 0;     // bands of residual norm below the tolerance
    double residual = 0.0;  // the largest residual norm of the bands
};

class Davidson {
public:
    // kernels: MDAPY's own linear algebra, or that of the library of the vendor
    explicit Davidson(Kernels kernels = Kernels::Mdapy);
    ~Davidson();
    Davidson(const Davidson&) = delete;
    Davidson& operator=(const Davidson&) = delete;

    // The band group of the solves from now on, or none; it must outlive them.
    void set_group(const BandGroup* group) noexcept { group_ = group; }

    // Gives the memory of the work of the solves back to the pool (the bases
    // of an SCF of 250 tungsten atoms hold 39 GB); a next solve takes it again.
    void release();

    // The count lowest eigenpairs of h: psi (plane waves, count) on the
    // device, of a band group (rows of this process, count), the guess in,
    // the eigenvectors out; eigenvalues on the host.
    // A band is converged when the norm of its residual H psi - e psi is
    // below tolerance; the first tight bands take tolerance, the others
    // loose_tolerance (empty bands of metals).
    DavidsonResult solve(Hamiltonian& h, Complex* psi, int count, std::vector<double>& eigenvalues,
                         double tolerance, int tight, double loose_tolerance, int max_iterations,
                         int largest_basis);
    // the same with a tolerance for each band; the highest buffer bands may be
    // left open when every other has converged (the empty bands at the top of
    // the window of an SCF, which converge the slowest and change nothing, as
    // ABINIT's nbdbuf), and count as converged
    DavidsonResult solve(Hamiltonian& h, Complex* psi, int count, std::vector<double>& eigenvalues,
                         const std::vector<double>& tolerances, int max_iterations, int largest_basis,
                         int buffer = 0);

private:
    // makes the m columns of w orthonormal to the n columns of v and among
    // themselves; returns how many independent columns are left, moved first.
    // With h, in the metric of S, a^H b + (pa)^H q pb, pw and pv the
    // projections <beta|w> and <beta|v>, which follow w; else the plain one
    int orthonormalize(Hamiltonian* h, const Complex* v, const Complex* pv, int n, Complex* w, Complex* pw, int m,
                       int rows);
    // out (ka, kb) = a^H b, plus pa^H q pb with h
    void gram(Hamiltonian* h, const Complex* a, const Complex* pa, int ka, const Complex* b, const Complex* pb,
              int kb, int rows, Complex* out);
    // the eigenvalues (ascending, into eigenvalues_) and eigenvectors (into a) of
    // the Hermitian n x n matrix a, of which the upper triangle is read; with
    // count not negative only the first count eigenvectors are asked for
    void eigh(Complex* a, int n, int count = -1);
    // the same of a real symmetric matrix, at Gamma
    void eigh_real(double* a, int n, int count = -1);
    // the Rayleigh-Ritz of subspace_ (n, n): its eigenvalues and its first
    // count eigenvectors, the same on every rank of a group; of a large
    // subspace each rank makes a part of the eigenvectors and the group adds
    // them, else every rank takes those of rank 0
    void ritz(int n, int count);
    // column c of the projections p, Complex or real
    Complex* projection(Complex* p, std::size_t c) const;
    // p = <beta|w> of m columns, summed over the group
    void project(Hamiltonian& h, const Complex* w, int m, Complex* p);
    // sums over the group of the parts of out (ka, kb), or the decisions of
    // rank 0 (eigenpairs, factors) on every process; nothing without a group
    void sum(void* device, std::size_t rows, std::size_t columns, std::size_t ld) const;
    void share(void* device, std::size_t elements) const;
    std::size_t element() const noexcept { return gamma_ ? sizeof(double) : sizeof(Complex); }

    bool gamma_ = false;  // real bands of Gamma
    int projectors_ = 0;
    // the band group, and of the solve: whether it is shared, the first row of
    // this process and whether its rows hold G = 0
    const BandGroup* group_ = nullptr;
    bool shared_ = false, zero_ = true;
    std::size_t first_row_ = 0;
    DeviceArray<Complex> whole_, hwhole_, pscratch_;  // whole columns; projections of H w
    // of a band group by NCCL: the second half of the whole columns of two
    // blocks in turn, the stream of the transposes and the events between it
    // and this thread's (made at their first use)
    DeviceArray<Complex> whole2_, hwhole2_;
    cudaStream_t transposes_ = nullptr;
    cudaEvent_t start_ = nullptr, in_[2] = {}, local_[2] = {}, back_[2] = {};
    void pipelined_local(Hamiltonian& h, const Complex* w, Complex* hw, std::size_t n, std::size_t plane,
                         std::size_t total, std::size_t components, std::size_t columns);

    Blas blas_;
    Lapack lapack_;
    std::vector<double> eigenvalues_;  // of the last eigh
    DeviceArray<Complex> basis_, hbasis_, subspace_, vectors_, work_, residual_, overlap_;
    DeviceArray<Complex> hsub_, chol_, diagonal_r_;  // basis^H H basis; Cholesky factors
    DeviceArray<Complex> pbasis_, pvectors_, qp_;     // <beta|basis>, <beta|X>, q P, with an overlap
    DeviceArray<Complex> picked_;                     // the eigenvectors of the open bands
    DeviceArray<double> overlap_diagonal_;
    DeviceArray<double> sums_, energies_, scale_, diagonal_;
    DeviceArray<int> index_;
};

}  // namespace mdapy::dft
