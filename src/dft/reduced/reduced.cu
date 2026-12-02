// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "dft/reduced/reduced.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "dft/core/check.h"
#include "dft/lapack/lapack.h"
#include "dft/reduced/lowest.h"

namespace mdapy::dft {

namespace {

constexpr int kThreads = 256;

unsigned blocks(std::size_t n) { return static_cast<unsigned>((n + kThreads - 1) / kThreads); }

// out(g, i) = x_g b(g, i) of r columns of n
__global__ void scale_rows_kernel(std::size_t n, int r, const double* x, const Complex* b, Complex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n * static_cast<std::size_t>(r)) return;
    const double s = x[i % n];
    out[i] = make_cuDoubleComplex(s * b[i].x, s * b[i].y);
}

// out = A0 + sum_a k_a A1_a + (|k|^2 / 2) 1 + m on the first `rank` rows and
// columns of matrices of size r (column-major), written row by row and made
// Hermitian, out[i rank + j] = (X_ij + conj(X_ji)) / 2, for count matrices m
// (count, r, r) and Cartesian k-points (count, 3), into out (count, rank, rank)
__global__ void assemble_batched_kernel(int r, int rank, int count, const Complex* a0, const Complex* a1,
                                        const double* k, const Complex* m, Complex* out) {
    const std::size_t kept = static_cast<std::size_t>(rank) * rank;
    const std::size_t e = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (e >= kept * count) return;
    const std::size_t q = e / kept, f = e % kept;
    const int i = static_cast<int>(f / rank), j = static_cast<int>(f % rank);
    const std::size_t rr = static_cast<std::size_t>(r) * r;
    const double kx = k[3 * q], ky = k[3 * q + 1], kz = k[3 * q + 2];
    const Complex* mq = m + q * rr;
    auto at = [&](int row, int col) {
        const std::size_t c = static_cast<std::size_t>(col) * r + row;
        Complex v = a0[c];
        v.x += kx * a1[c].x + ky * a1[rr + c].x + kz * a1[2 * rr + c].x + mq[c].x;
        v.y += kx * a1[c].y + ky * a1[rr + c].y + kz * a1[2 * rr + c].y + mq[c].y;
        return v;
    };
    const Complex x = at(i, j), y = at(j, i);
    Complex v = make_cuDoubleComplex(0.5 * (x.x + y.x), 0.5 * (x.y - y.y));
    if (i == j) v.x += 0.5 * (kx * kx + ky * ky + kz * kz);
    out[e] = v;
}

// out = 1 + m on the first `rank` rows and columns, row by row, Hermitian, for
// count matrices
__global__ void overlap_batched_kernel(int r, int rank, int count, const Complex* m, Complex* out) {
    const std::size_t kept = static_cast<std::size_t>(rank) * rank;
    const std::size_t e = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (e >= kept * count) return;
    const std::size_t q = e / kept, f = e % kept;
    const int i = static_cast<int>(f / rank), j = static_cast<int>(f % rank);
    const Complex* mq = m + q * static_cast<std::size_t>(r) * r;
    const Complex x = mq[static_cast<std::size_t>(j) * r + i], y = mq[static_cast<std::size_t>(i) * r + j];
    Complex v = make_cuDoubleComplex(0.5 * (x.x + y.x), 0.5 * (x.y - y.y));
    if (i == j) v.x += 1.0;
    out[e] = v;
}


}  // namespace

Reduced::Reduced(Hamiltonian& h, const std::complex<double>* basis, int rank, std::size_t n)
    : h_(h), r_(rank), n_(0), blas_(h.kernels()) {
    if (!h.fixed_sphere()) throw std::invalid_argument("the reduced Hamiltonian takes a Hamiltonian of a fixed sphere");
    if (rank < 1) throw std::invalid_argument("the rank must be 1 or more");
    for (int i = 0; i < 3; ++i)
        for (int d = 0; d < 3; ++d)
            b_[static_cast<std::size_t>(i)][static_cast<std::size_t>(d)] =
                h.lattice().b[static_cast<std::size_t>(i)][static_cast<std::size_t>(d)];
    h_.set_k(Vec3{0.0, 0.0, 0.0});
    n_ = h_.plane_waves();
    if (n != n_) throw std::invalid_argument("the basis is (rank, plane waves of the fixed sphere)");
    const std::size_t nr = n_ * static_cast<std::size_t>(r_), rr = static_cast<std::size_t>(r_) * r_;
    basis_.upload(reinterpret_cast<const Complex*>(basis), nr);
    work_.resize(nr);
    a0_.resize(rr);
    a1_.resize(3 * rr);
    const Complex one = make_cuDoubleComplex(1.0, 0.0), zero = make_cuDoubleComplex(0.0, 0.0);
    const int nn = static_cast<int>(n_);
    // A0 = B^H (T + V) B at Gamma, the kinetic energy |G|^2 / 2
    h_.apply_local(basis_.data(), work_.data(), r_);
    blas_.gemm(Op::C, Op::N, r_, r_, nn, one, basis_.data(), nn, work_.data(), nn, zero, a0_.data(), r_);
    // A1_a = B^H G_a B
    std::vector<double> g(n_);
    DeviceArray<double> gd(n_);
    const auto& sphere = h_.sphere();
    for (int d = 0; d < 3; ++d) {
        for (std::size_t i = 0; i < n_; ++i) {
            double x = 0.0;
            for (int j = 0; j < 3; ++j)
                x += sphere.miller[i][static_cast<std::size_t>(j)] *
                     b_[static_cast<std::size_t>(j)][static_cast<std::size_t>(d)];
            g[i] = x;
        }
        gd.upload(g.data(), n_);
        scale_rows_kernel<<<blocks(nr), kThreads>>>(n_, r_, gd.data(), basis_.data(), work_.data());
        check_cuda(cudaGetLastError(), "the reduced Hamiltonian");
        blas_.gemm(Op::C, Op::N, r_, r_, nn, one, basis_.data(), nn, work_.data(), nn, zero,
                   a1_.data() + static_cast<std::size_t>(d) * rr, r_);
    }
}

void Reduced::matrices(const std::vector<Vec3>& kpoints, std::complex<double>* h, std::complex<double>* s, int rank) {
    run(kpoints, rank, h, s, 0, nullptr);
}

void Reduced::eigenvalues(const std::vector<Vec3>& kpoints, int bands, double* values, int rank) {
    run(kpoints, rank, nullptr, nullptr, bands, values);
}

void Reduced::basis(const std::complex<double>* vectors, std::size_t count, std::size_t n, int rank, Kernels kernels,
                    std::complex<double>* basis, double* singular) {
    if (rank < 1 || static_cast<std::size_t>(rank) > std::min(count, n))
        throw std::invalid_argument("the rank exceeds the vectors or their plane waves");
    DeviceArray<Complex> u, g(n * n);
    u.upload(reinterpret_cast<const Complex*>(vectors), count * n);  // U (n, count), a vector a column
    Blas blas(kernels);
    const int nn = static_cast<int>(n), cc = static_cast<int>(count);
    blas.gemm(Op::N, Op::C, nn, nn, cc, make_cuDoubleComplex(-1.0, 0.0), u.data(), nn, u.data(), nn,
              make_cuDoubleComplex(0.0, 0.0), g.data(), nn);  // -U U^H
    Lapack lapack(kernels);
    std::vector<double> values;
    lapack.eigh(g.data(), nn, values, rank);
    for (int i = 0; i < rank; ++i) singular[i] = std::sqrt(std::max(-values[static_cast<std::size_t>(i)], 0.0));
    g.download(reinterpret_cast<Complex*>(basis), static_cast<std::size_t>(rank) * n);
}

void Reduced::run(const std::vector<Vec3>& kpoints, int rank, std::complex<double>* h, std::complex<double>* s,
                  int bands, double* values) {
    if (rank <= 0) rank = r_;
    if (rank > r_) throw std::invalid_argument("rank above that of the basis");
    if (kpoints.empty()) return;
    const std::size_t rr = static_cast<std::size_t>(r_) * r_, kept = static_cast<std::size_t>(rank) * rank;
    const int np = h_.projections();
    const bool overlap = h_.has_overlap() && (s != nullptr || values != nullptr);
    const Complex one = make_cuDoubleComplex(1.0, 0.0), zero = make_cuDoubleComplex(0.0, 0.0);
    const std::size_t pr = static_cast<std::size_t>(np) * r_;
    // k-points a batch: their projectors, projections and matrices within ~512 MiB
    const std::size_t each = 16 * (n_ * static_cast<std::size_t>(np) + 2 * pr + rr + kept);
    const std::size_t batch = std::max<std::size_t>(1, std::min<std::size_t>(kpoints.size(), (512u << 20) / each));
    if (np > 0) {
        beta_.resize(batch * n_ * static_cast<std::size_t>(np));
        p_.resize(batch * pr);
        dp_.resize(batch * pr);
    }
    m_.resize(batch * rr);
    out_.resize(batch * kept);
    std::vector<double> cart(3 * batch);
    DeviceArray<double> kd(3 * batch);
    const int nn = static_cast<int>(n_);
    for (std::size_t first = 0; first < kpoints.size(); first += batch) {
        const std::size_t count = std::min(batch, kpoints.size() - first);
        const std::vector<Vec3> ks(kpoints.begin() + static_cast<std::ptrdiff_t>(first),
                                   kpoints.begin() + static_cast<std::ptrdiff_t>(first + count));
        for (std::size_t q = 0; q < count; ++q)
            for (int d = 0; d < 3; ++d) {
                double x = 0.0;
                for (int j = 0; j < 3; ++j)
                    x += ks[q][static_cast<std::size_t>(j)] * b_[static_cast<std::size_t>(j)][static_cast<std::size_t>(d)];
                cart[3 * q + static_cast<std::size_t>(d)] = x;
            }
        kd.upload(cart.data(), 3 * count);
        if (np > 0) {  // P = beta(k)^H B, then P^H D P
            h_.fixed_projectors(ks, beta_.data());
            for (std::size_t q = 0; q < count; ++q)
                blas_.gemm(Op::C, Op::N, np, r_, nn, one, beta_.data() + q * n_ * static_cast<std::size_t>(np), nn,
                           basis_.data(), nn, zero, p_.data() + q * pr, np);
            h_.apply_strengths(p_.data(), static_cast<int>(count) * r_, dp_.data());
            for (std::size_t q = 0; q < count; ++q)
                blas_.gemm(Op::C, Op::N, r_, r_, np, one, p_.data() + q * pr, np, dp_.data() + q * pr, np, zero,
                           m_.data() + q * rr, r_);
        } else {
            m_.zero();
        }
        assemble_batched_kernel<<<blocks(count * kept), kThreads>>>(r_, rank, static_cast<int>(count), a0_.data(),
                                                                     a1_.data(), kd.data(), m_.data(), out_.data());
        check_cuda(cudaGetLastError(), "the reduced Hamiltonian");
        if (overlap) {  // 1 + P^H q P
            h_.overlap_projections(p_.data(), static_cast<int>(count) * r_, dp_.data());
            for (std::size_t q = 0; q < count; ++q)
                blas_.gemm(Op::C, Op::N, r_, r_, np, one, p_.data() + q * pr, np, dp_.data() + q * pr, np, zero,
                           m_.data() + q * rr, r_);
            sout_.resize(batch * kept);
            overlap_batched_kernel<<<blocks(count * kept), kThreads>>>(r_, rank, static_cast<int>(count), m_.data(),
                                                                        sout_.data());
            check_cuda(cudaGetLastError(), "the reduced overlap");
        }
        if (values != nullptr) {
            if (bands < 1 || bands > rank) throw std::invalid_argument("from 1 to rank bands");
            values_.resize(batch * static_cast<std::size_t>(bands));
            if (overlap)
                lowest_generalized(count, rank, out_.data(), sout_.data(), bands, values_.data());
            else
                lowest_eigenvalues(count, rank, out_.data(), bands, values_.data());
            values_.download(values + first * static_cast<std::size_t>(bands), count * static_cast<std::size_t>(bands));
            continue;
        }
        out_.download(reinterpret_cast<Complex*>(h) + first * kept, count * kept);
        if (overlap) sout_.download(reinterpret_cast<Complex*>(s) + first * kept, count * kept);
    }
}

}  // namespace mdapy::dft
