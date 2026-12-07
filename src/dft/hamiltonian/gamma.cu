// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "dft/hamiltonian/gamma.h"

#include "dft/core/profile.h"

#include <new>
#include <stdexcept>
#include <string>

namespace mdapy::dft {

namespace {

constexpr int kThreads = 256;

__global__ void clean_kernel(std::size_t n, int count, Complex* c) {
    const int b = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b < count) c[static_cast<std::size_t>(b) * n].y = 0.0;
}

// one block per column: 2 sum_G Re conj(a) b - a_0 b_0; from g = start, 0
// for rows without G = 0
__global__ void dots_kernel(std::size_t n, const Complex* a, const Complex* b, double* out, std::size_t start = 1) {
    const std::size_t base = static_cast<std::size_t>(blockIdx.x) * n;
    double s = 0.0;
    for (std::size_t g = threadIdx.x + start; g < n; g += blockDim.x)
        s += a[base + g].x * b[base + g].x + a[base + g].y * b[base + g].y;
    __shared__ double partial[kThreads];
    partial[threadIdx.x] = s;
    MDAPY_SYNC_BLOCK();
    for (int k = kThreads / 2; k > 0; k >>= 1) {
        if (static_cast<int>(threadIdx.x) < k) partial[threadIdx.x] += partial[threadIdx.x + k];
        MDAPY_SYNC_BLOCK();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = 2.0 * partial[0] + (n > 0 && start == 1 ? a[base].x * b[base].x : 0.0);
}

__global__ void clean_single_kernel(std::size_t n, int count, cuComplex* c) {
    const int b = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b < count) c[static_cast<std::size_t>(b) * n].y = 0.0f;
}

// as dots_kernel of single-precision columns, summed in double
__global__ void dots_single_kernel(std::size_t n, const cuComplex* a, const cuComplex* b, double* out) {
    const std::size_t base = static_cast<std::size_t>(blockIdx.x) * n;
    double s = 0.0;
    for (std::size_t g = threadIdx.x + 1; g < n; g += blockDim.x)
        s += static_cast<double>(a[base + g].x) * b[base + g].x + static_cast<double>(a[base + g].y) * b[base + g].y;
    __shared__ double partial[kThreads];
    partial[threadIdx.x] = s;
    MDAPY_SYNC_BLOCK();
    for (int k = kThreads / 2; k > 0; k >>= 1) {
        if (static_cast<int>(threadIdx.x) < k) partial[threadIdx.x] += partial[threadIdx.x + k];
        MDAPY_SYNC_BLOCK();
    }
    if (threadIdx.x == 0)
        out[blockIdx.x] = 2.0 * partial[0] + (n > 0 ? static_cast<double>(a[base].x) * b[base].x : 0.0);
}

}  // namespace

void gamma_inner(Blas& blas, std::size_t n, const Complex* a, int ka, const Complex* b, int kb,
                 double* out, int ldo, double scale, bool zero) {
    MDAPY_SPAN("gamma_inner");
    if (ka == 0 || kb == 0) return;
    const int rows = static_cast<int>(2 * n);
    const double two = 2.0, one = 1.0;
    const double* x = reinterpret_cast<const double*>(a);
    const double* y = reinterpret_cast<const double*>(b);
    if (!zero) {  // no G = 0 among the rows
        if (n > 0) {
            blas.gemm(Op::T, Op::N, ka, kb, rows, two, x, rows, y, rows, scale, out, ldo);
        } else if (scale != 1.0) {
            for (int c = 0; c < kb; ++c)
                blas.scal(ka, scale, out + static_cast<std::size_t>(c) * ldo);
        }
        return;
    }
    if (n > 1) {
        blas.gemm(Op::T, Op::N, ka, kb, rows - 2, two, x + 2, rows, y + 2, rows, scale, out, ldo);
    } else if (scale != 1.0) {
        // only G = 0: out = scale out before the term of G = 0
        for (int c = 0; c < kb; ++c)
            blas.scal(ka, scale, out + static_cast<std::size_t>(c) * ldo);
    }
    if (n > 0)
        blas.ger(ka, kb, one, x, rows, y, rows, out, ldo);
}

void gamma_combine(Blas& blas, std::size_t n, const Complex* a, int k, const double* y, int ldy, int m,
                   double alpha, double beta, Complex* out) {
    MDAPY_SPAN("gamma_combine");
    if (m == 0 || n == 0) return;
    const int rows = static_cast<int>(2 * n);
    blas.gemm(Op::N, Op::N, rows, m, k, alpha, reinterpret_cast<const double*>(a), rows, y, ldy, beta, reinterpret_cast<double*>(out), rows);
}

void gamma_solve(Blas& blas, std::size_t n, int m, const double* r, Complex* out) {
    MDAPY_SPAN("gamma_solve");
    if (m == 0 || n == 0) return;
    const int rows = static_cast<int>(2 * n);
    blas.trsm(rows, m, r, m, reinterpret_cast<double*>(out), rows);
}

void gamma_clean(std::size_t n, int count, Complex* c) {
    MDAPY_SPAN("gamma_clean");
    if (count == 0 || n == 0) return;
    clean_kernel<<<static_cast<unsigned>((count + kThreads - 1) / kThreads), kThreads>>>(n, count, c);
    check_cuda(cudaGetLastError(), "Im c_0 of Gamma");
}

void gamma_dots(std::size_t n, int count, const Complex* a, const Complex* b, double* out, bool zero) {
    MDAPY_SPAN("gamma_dots");
    if (count == 0) return;
    dots_kernel<<<static_cast<unsigned>(count), kThreads>>>(n, a, b, out, zero ? 1 : 0);
    check_cuda(cudaGetLastError(), "the products of Gamma");
}

void gamma_inner(Blas& blas, std::size_t n, const cuComplex* a, int ka, const cuComplex* b, int kb,
                 float* out, int ldo, float scale) {
    MDAPY_SPAN("gamma_inner");
    if (ka == 0 || kb == 0) return;
    const int rows = static_cast<int>(2 * n);
    const float two = 2.0f, one = 1.0f;
    const float* x = reinterpret_cast<const float*>(a);
    const float* y = reinterpret_cast<const float*>(b);
    if (n > 1) {
        blas.gemm(Op::T, Op::N, ka, kb, rows - 2, two, x + 2, rows, y + 2, rows, scale, out, ldo);
    } else if (scale != 1.0f) {
        for (int c = 0; c < kb; ++c)
            blas.scal(ka, scale, out + static_cast<std::size_t>(c) * ldo);
    }
    if (n > 0)
        blas.ger(ka, kb, one, x, rows, y, rows, out, ldo);
}

void gamma_combine(Blas& blas, std::size_t n, const cuComplex* a, int k, const float* y, int ldy, int m,
                   float alpha, float beta, cuComplex* out) {
    MDAPY_SPAN("gamma_combine");
    if (m == 0 || n == 0) return;
    const int rows = static_cast<int>(2 * n);
    blas.gemm(Op::N, Op::N, rows, m, k, alpha, reinterpret_cast<const float*>(a), rows, y, ldy, beta, reinterpret_cast<float*>(out), rows);
}

void gamma_solve(Blas& blas, std::size_t n, int m, const float* r, cuComplex* out) {
    MDAPY_SPAN("gamma_solve");
    if (m == 0 || n == 0) return;
    const int rows = static_cast<int>(2 * n);
    blas.trsm(rows, m, r, m, reinterpret_cast<float*>(out), rows);
}

void gamma_clean(std::size_t n, int count, cuComplex* c) {
    MDAPY_SPAN("gamma_clean");
    if (count == 0 || n == 0) return;
    clean_single_kernel<<<static_cast<unsigned>((count + kThreads - 1) / kThreads), kThreads>>>(n, count, c);
    check_cuda(cudaGetLastError(), "Im c_0 of Gamma");
}

void gamma_dots(std::size_t n, int count, const cuComplex* a, const cuComplex* b, double* out) {
    MDAPY_SPAN("gamma_dots");
    if (count == 0) return;
    dots_single_kernel<<<static_cast<unsigned>(count), kThreads>>>(n, a, b, out);
    check_cuda(cudaGetLastError(), "the products of Gamma");
}

}  // namespace mdapy::dft
