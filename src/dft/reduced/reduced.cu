// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "dft/reduced/reduced.h"

#include <stdexcept>

#include "dft/core/check.h"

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

// out = A0 + sum_a k_a A1_a + (|k|^2 / 2) 1 + m, the first `rank` rows and
// columns of matrices of size r (column-major), written row by row and made
// Hermitian: out[i rank + j] = (X_ij + conj(X_ji)) / 2
__global__ void assemble_kernel(int r, int rank, const Complex* a0, const Complex* a1, double kx, double ky, double kz,
                                const Complex* m, Complex* out) {
    const std::size_t e = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (e >= static_cast<std::size_t>(rank) * rank) return;
    const int i = static_cast<int>(e / rank), j = static_cast<int>(e % rank);
    const std::size_t rr = static_cast<std::size_t>(r) * r;
    auto at = [&](int row, int col) {
        const std::size_t c = static_cast<std::size_t>(col) * r + row;
        Complex v = a0[c];
        v.x += kx * a1[c].x + ky * a1[rr + c].x + kz * a1[2 * rr + c].x + m[c].x;
        v.y += kx * a1[c].y + ky * a1[rr + c].y + kz * a1[2 * rr + c].y + m[c].y;
        return v;
    };
    const Complex x = at(i, j), y = at(j, i);
    Complex v = make_cuDoubleComplex(0.5 * (x.x + y.x), 0.5 * (x.y - y.y));
    if (i == j) v.x += 0.5 * (kx * kx + ky * ky + kz * kz);
    out[e] = v;
}

// out = 1 + m on the first `rank` rows and columns, row by row, Hermitian
__global__ void overlap_kernel(int r, int rank, const Complex* m, Complex* out) {
    const std::size_t e = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (e >= static_cast<std::size_t>(rank) * rank) return;
    const int i = static_cast<int>(e / rank), j = static_cast<int>(e % rank);
    const Complex x = m[static_cast<std::size_t>(j) * r + i], y = m[static_cast<std::size_t>(i) * r + j];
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
    if (rank <= 0) rank = r_;
    if (rank > r_) throw std::invalid_argument("rank above that of the basis");
    const std::size_t rr = static_cast<std::size_t>(r_) * r_, kept = static_cast<std::size_t>(rank) * rank;
    const int np = h_.projections();
    const bool overlap = h_.has_overlap() && s != nullptr;
    const Complex one = make_cuDoubleComplex(1.0, 0.0), zero = make_cuDoubleComplex(0.0, 0.0);
    p_.resize(static_cast<std::size_t>(np > 0 ? np : 1) * r_);
    dp_.resize(static_cast<std::size_t>(np > 0 ? np : 1) * r_);
    DeviceArray<Complex> m(rr);
    out_.resize(kept);
    for (std::size_t q = 0; q < kpoints.size(); ++q) {
        const Vec3& k = kpoints[q];
        Vec3 c{};
        for (int d = 0; d < 3; ++d)
            for (int j = 0; j < 3; ++j)
                c[static_cast<std::size_t>(d)] +=
                    k[static_cast<std::size_t>(j)] * b_[static_cast<std::size_t>(j)][static_cast<std::size_t>(d)];
        h_.set_k(k);
        if (h_.plane_waves() != n_) throw std::logic_error("the fixed sphere changed its plane waves");
        if (np > 0) {  // P^H D P with P = <beta(k)|B>
            h_.project(basis_.data(), r_, p_.data());
            h_.apply_strengths(p_.data(), r_, dp_.data());
            blas_.gemm(Op::C, Op::N, r_, r_, np, one, p_.data(), np, dp_.data(), np, zero, m.data(), r_);
        } else {
            m.zero();
        }
        assemble_kernel<<<blocks(kept), kThreads>>>(r_, rank, a0_.data(), a1_.data(), c[0], c[1], c[2], m.data(),
                                                     out_.data());
        check_cuda(cudaGetLastError(), "the reduced Hamiltonian");
        out_.download(reinterpret_cast<Complex*>(h) + q * kept, kept);
        if (overlap) {  // 1 + P^H q P
            h_.overlap_projections(p_.data(), r_, dp_.data());
            blas_.gemm(Op::C, Op::N, r_, r_, np, one, p_.data(), np, dp_.data(), np, zero, m.data(), r_);
            overlap_kernel<<<blocks(kept), kThreads>>>(r_, rank, m.data(), out_.data());
            check_cuda(cudaGetLastError(), "the reduced overlap");
            out_.download(reinterpret_cast<Complex*>(s) + q * kept, kept);
        }
    }
}

}  // namespace mdapy::dft
