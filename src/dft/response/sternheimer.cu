// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "dft/core/check.h"
#include "dft/response/sternheimer.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace mdapy::dft {

namespace {

constexpr int kThreads = 256;

unsigned blocks(std::size_t work) { return static_cast<unsigned>((work + kThreads - 1) / kThreads); }

// out_j = sum_G w_G Re(conj(a_jG) b_jG), w 1 when null: a block a column, the
// sums of the threads added in their order
__global__ void column_dot_kernel(std::size_t n, const double* w, const Complex* a, const Complex* b, double* out) {
    const Complex* x = a + static_cast<std::size_t>(blockIdx.x) * n;
    const Complex* y = b + static_cast<std::size_t>(blockIdx.x) * n;
    double sum = 0.0;
    for (std::size_t g = threadIdx.x; g < n; g += blockDim.x) {
        const double v = x[g].x * y[g].x + x[g].y * y[g].y;
        sum += w ? w[g] * v : v;
    }
    __shared__ double partial[kThreads];
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (int k = kThreads / 2; k > 0; k >>= 1) {
        if (static_cast<int>(threadIdx.x) < k) partial[threadIdx.x] += partial[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = partial[0];
}

// z = r / max(1, T_G / e_j)
__global__ void precondition_kernel(std::size_t n, int count, const double* kinetic, const double* e,
                                    const Complex* r, Complex* z) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n * static_cast<std::size_t>(count)) return;
    const double x = kinetic[i % n] / e[i / n];
    const double f = x > 1.0 ? 1.0 / x : 1.0;
    z[i] = make_cuDoubleComplex(f * r[i].x, f * r[i].y);
}

// y_j += c_j x_j
__global__ void axpy_columns(std::size_t n, int count, const double* c, const Complex* x, Complex* y) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n * static_cast<std::size_t>(count)) return;
    const double s = c[i / n];
    y[i] = make_cuDoubleComplex(y[i].x + s * x[i].x, y[i].y + s * x[i].y);
}

// p_j = z_j + c_j p_j
__global__ void xpby_columns(std::size_t n, int count, const double* c, const Complex* z, Complex* p) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n * static_cast<std::size_t>(count)) return;
    const double s = c[i / n];
    p[i] = make_cuDoubleComplex(z[i].x + s * p[i].x, z[i].y + s * p[i].y);
}

// c_j = sign num_j / den_j of the active columns with den_j > 0, else 0
__global__ void ratio_kernel(int count, const double* num, const double* den, const int* active, double sign,
                             double* c) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= count) return;
    c[j] = active[j] && den[j] > 0.0 ? sign * num[j] / den[j] : 0.0;
}

__global__ void combine_kernel(std::size_t n, const Complex* a, double s, const Complex* b, Complex* x) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    x[i] = make_cuDoubleComplex(a[i].x + s * b[i].x, a[i].y + s * b[i].y);
}

void dots(std::size_t n, int count, const double* w, const Complex* a, const Complex* b, DeviceArray<double>& work,
          std::vector<double>& out) {
    work.reserve(static_cast<std::size_t>(count));
    out.resize(static_cast<std::size_t>(count));
    if (count == 0) return;
    column_dot_kernel<<<static_cast<unsigned>(count), kThreads>>>(n, w, a, b, work.data());
    check_cuda(cudaGetLastError(), "the column dots");
    work.download(out.data(), out.size());
}

}  // namespace

void project_empty(Blas& blas, const Complex* psi, std::size_t n, int occupied, Complex* b, int count) {
    if (occupied == 0 || count == 0 || n == 0) return;
    DeviceArray<Complex> t(static_cast<std::size_t>(occupied) * static_cast<std::size_t>(count));
    const Complex one = make_cuDoubleComplex(1.0, 0.0), zero = make_cuDoubleComplex(0.0, 0.0),
                  minus = make_cuDoubleComplex(-1.0, 0.0);
    const int nn = static_cast<int>(n);
    blas.gemm(Op::C, Op::N, occupied, count, nn, one, psi, nn, b, nn, zero, t.data(), occupied);
    blas.gemm(Op::N, Op::N, nn, count, occupied, minus, psi, nn, t.data(), occupied, one, b, nn);
}

void combine(std::size_t n, const Complex* a, double s, const Complex* b, Complex* x) {
    if (n == 0) return;
    combine_kernel<<<blocks(n), kThreads>>>(n, a, s, b, x);
    check_cuda(cudaGetLastError(), "a combination of bands");
}

void column_dots(std::size_t n, int count, const Complex* a, const Complex* b, std::vector<double>& out) {
    DeviceArray<double> work;
    dots(n, count, nullptr, a, b, work, out);
}

void kinetic_energies(Hamiltonian& h, const Complex* psi, int count, std::vector<double>& out) {
    DeviceArray<double> work;
    dots(h.plane_waves(), count, h.kinetic().data(), psi, psi, work, out);
}

SternheimerStats solve_sternheimer(Hamiltonian& h, Blas& blas, const Complex* psi, int occupied,
                                   const std::vector<double>& eigenvalues, const std::vector<int>& band_of,
                                   const Complex* b, Complex* x, int count, double alpha, double tolerance,
                                   int max_iterations) {
    const std::size_t n = h.plane_waves();
    if (count == 0 || n == 0) return SternheimerStats();
    if (band_of.size() != static_cast<std::size_t>(count)) throw std::invalid_argument("a band for every column");
    // the preconditioner: 1.35 times the kinetic energy of each occupied band
    std::vector<double> kinetic;
    kinetic_energies(h, psi, occupied, kinetic);
    std::vector<double> scale(static_cast<std::size_t>(count)), shift(static_cast<std::size_t>(count));
    for (int j = 0; j < count; ++j) {
        const int v = band_of[static_cast<std::size_t>(j)];
        if (v < 0 || v >= occupied) throw std::invalid_argument("a column of an occupied band");
        scale[static_cast<std::size_t>(j)] = 1.35 * kinetic[static_cast<std::size_t>(v)];
        shift[static_cast<std::size_t>(j)] = -eigenvalues[static_cast<std::size_t>(v)];
    }
    return solve_sternheimer(h, blas, psi, occupied, shift, scale, b, x, count, alpha, tolerance, max_iterations);
}

SternheimerStats solve_sternheimer(Hamiltonian& h, Blas& blas, const Complex* psi, int occupied,
                                   const std::vector<double>& shift, const std::vector<double>& scale,
                                   const Complex* b, Complex* x, int count, double alpha, double tolerance,
                                   int max_iterations) {
    SternheimerStats stats;
    const std::size_t n = h.plane_waves(), size = n * static_cast<std::size_t>(count);
    if (count == 0 || n == 0) return stats;
    if (shift.size() != static_cast<std::size_t>(count) || scale.size() != shift.size())
        throw std::invalid_argument("a shift and a scale for every column");
    DeviceArray<double> scale_d, coefficients(static_cast<std::size_t>(count)), shift_d;
    scale_d.assign(scale.data(), scale.size());
    shift_d.assign(shift.data(), shift.size());
    DeviceArray<Complex> r(size), z(size), p(size), ap(size), t(static_cast<std::size_t>(occupied) * count);
    const Complex one = make_cuDoubleComplex(1.0, 0.0), zero = make_cuDoubleComplex(0.0, 0.0),
                  a_pv = make_cuDoubleComplex(alpha, 0.0);
    const int nn = static_cast<int>(n);
    const unsigned few = static_cast<unsigned>((count + kThreads - 1) / kThreads);
    // out = (H - e_j + alpha P_v) y
    auto apply = [&](const Complex* y, Complex* out) {
        h.apply(y, out, count);
        axpy_columns<<<blocks(size), kThreads>>>(n, count, shift_d.data(), y, out);
        check_cuda(cudaGetLastError(), "the shifted Hamiltonian");
        if (occupied > 0) {
            blas.gemm(Op::C, Op::N, occupied, count, nn, one, psi, nn, y, nn, zero, t.data(), occupied);
            blas.gemm(Op::N, Op::N, nn, count, occupied, a_pv, psi, nn, t.data(), occupied, one, out, nn);
        }
    };
    // the sums of the columns on the device: one block a column
    auto sums = [&](const double* w, const Complex* a, const Complex* b, double* out) {
        column_dot_kernel<<<static_cast<unsigned>(count), kThreads>>>(n, w, a, b, out);
        check_cuda(cudaGetLastError(), "the column dots");
    };
    auto precondition = [&]() {
        precondition_kernel<<<blocks(size), kThreads>>>(n, count, h.kinetic().data(), scale_d.data(), r.data(),
                                                        z.data());
        check_cuda(cudaGetLastError(), "the preconditioner");
    };
    DeviceArray<double> rz(static_cast<std::size_t>(count)), rz_next(static_cast<std::size_t>(count)),
        pap(static_cast<std::size_t>(count)), norms_d(static_cast<std::size_t>(count));
    DeviceArray<int> active_d(static_cast<std::size_t>(count));
    std::vector<double> norms(static_cast<std::size_t>(count));
    std::vector<int> active(static_cast<std::size_t>(count), 1);
    // r = b - A x
    apply(x, ap.data());
    combine(size, b, -1.0, ap.data(), r.data());
    sums(nullptr, r.data(), r.data(), norms_d.data());
    precondition();
    sums(nullptr, r.data(), z.data(), rz.data());
    check_cuda(cudaMemcpy(p.data(), z.data(), size * sizeof(Complex), cudaMemcpyDeviceToDevice), "the first step");
    // the columns whose residual is below the tolerance stop: one download a step
    auto update_active = [&]() {
        norms_d.download(norms.data(), norms.size());
        bool any = false, changed = false;
        for (std::size_t j = 0; j < norms.size(); ++j) {
            if (active[j] && std::sqrt(norms[j]) < tolerance) {
                active[j] = 0;
                changed = true;
            }
            any = any || active[j];
        }
        if (changed || !active_d.size()) active_d.upload(active.data(), active.size());
        return any;
    };
    active_d.upload(active.data(), active.size());
    bool any = update_active();
    int iteration = 0;
    while (any && iteration < max_iterations) {
        ++iteration;
        apply(p.data(), ap.data());
        sums(nullptr, p.data(), ap.data(), pap.data());
        ratio_kernel<<<few, kThreads>>>(count, rz.data(), pap.data(), active_d.data(), 1.0, coefficients.data());
        axpy_columns<<<blocks(size), kThreads>>>(n, count, coefficients.data(), p.data(), x);
        ratio_kernel<<<few, kThreads>>>(count, rz.data(), pap.data(), active_d.data(), -1.0, coefficients.data());
        axpy_columns<<<blocks(size), kThreads>>>(n, count, coefficients.data(), ap.data(), r.data());
        check_cuda(cudaGetLastError(), "a step of conjugate gradients");
        sums(nullptr, r.data(), r.data(), norms_d.data());
        any = update_active();
        precondition();
        sums(nullptr, r.data(), z.data(), rz_next.data());
        ratio_kernel<<<few, kThreads>>>(count, rz_next.data(), rz.data(), active_d.data(), 1.0, coefficients.data());
        xpby_columns<<<blocks(size), kThreads>>>(n, count, coefficients.data(), z.data(), p.data());
        check_cuda(cudaGetLastError(), "the next direction");
        std::swap(rz, rz_next);
    }
    stats.iterations = iteration;
    for (double v : norms) stats.residual = std::max(stats.residual, std::sqrt(v));
    return stats;
}

}  // namespace mdapy::dft
