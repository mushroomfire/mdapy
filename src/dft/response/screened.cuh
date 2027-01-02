// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// What the response of a mesh (rpa.h) and the real one of Gamma alone
// (gamma_rpa.h) do alike: the inverse of 1 + X within a cutoff, at q = 0
// averaged over the directions, and its elements between pairs of bands. T is
// Complex or double.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "dft/blas/blas.h"
#include "dft/core/check.h"
#include "dft/core/device.h"
#include "dft/lapack/lapack.h"

namespace mdapy::dft::screened {

constexpr int kThreads = 256;

inline unsigned blocks(std::size_t work) { return static_cast<unsigned>((work + kThreads - 1) / kThreads); }

template <class T>
concept Scalar = std::is_same_v<T, Complex> || std::is_same_v<T, double>;

__host__ __device__ inline void set(Complex& out, double re, double im) { out = make_cuDoubleComplex(re, im); }
__host__ __device__ inline void set(double& out, double re, double) { out = re; }
__host__ __device__ inline double re_of(const Complex& x) { return x.x; }
__host__ __device__ inline double re_of(double x) { return x; }
__host__ __device__ inline double im_of(const Complex& x) { return x.y; }
__host__ __device__ inline double im_of(double) { return 0.0; }
template <Scalar T>
T of(double x) {
    T out;
    set(out, x, 0.0);
    return out;
}

// the identity (n, n)
template <Scalar T>
__global__ void identity_kernel(std::size_t n, T* out) {
    const std::size_t k = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (k >= n * n) return;
    set(out[k], k % n == k / n ? 1.0 : 0.0, 0.0);
}

// out (m, m) = 1 + t_i t_j x(extra + i, extra + j)
template <Scalar T>
__global__ void windowed_kernel(std::size_t m, std::size_t extra, std::size_t rows, const double* t, const T* x, T* out) {
    const std::size_t k = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (k >= m * m) return;
    const std::size_t i = k % m, j = k / m;
    const T v = x[(extra + j) * rows + extra + i];
    const double f = t[i] * t[j];
    set(out[k], f * re_of(v) + (i == j ? 1.0 : 0.0), f * im_of(v));
}

// out (3, m) = t_j x(i, 3 + j)
template <Scalar T>
__global__ void wings_kernel(std::size_t m, std::size_t rows, const double* t, const T* x, T* out) {
    const std::size_t k = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (k >= 3 * m) return;
    const std::size_t i = k % 3, j = k / 3;
    const T v = x[(3 + j) * rows + i];
    set(out[k], t[j] * re_of(v), t[j] * im_of(v));
}

// out (m, 3) = t_i x(3 + i, j), the wings on the other side
template <Scalar T>
__global__ void sides_kernel(std::size_t m, std::size_t rows, const double* t, const T* x, T* out) {
    const std::size_t k = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (k >= 3 * m) return;
    const std::size_t i = k % m, j = k / m;
    const T v = x[j * rows + 3 + i];
    set(out[k], t[i] * re_of(v), t[i] * im_of(v));
}

// each of the sums of matrices (n, n) += c_s t_i t_j (a(i, j) - 1), a (m, m),
// or of its real part
template <Scalar T, Scalar Out>
__global__ void combine_kernel(std::size_t m, std::size_t n, std::size_t sums, const double* c, const double* t,
                               const T* a, Out* out) {
    const std::size_t k = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (k >= m * m) return;
    const std::size_t i = k % m, j = k / m;
    const double f = t[i] * t[j], re = f * (re_of(a[k]) - (i == j ? 1.0 : 0.0)), im = f * im_of(a[k]);
    for (std::size_t s = 0; s < sums; ++s) {
        Out& x = out[(s * n + j) * n + i];
        set(x, re_of(x) + c[s] * re, im_of(x) + c[s] * im);
    }
}

// sum_i v_i Re(conj(a_i) b_i) of a part of a column, a block each: parts
// beyond one another, the columns the slower
template <Scalar T>
__global__ void sums_kernel(std::size_t rows, std::size_t parts, std::size_t length, const T* a, const T* b,
                            const double* v, double* out) {
    __shared__ double shares[kThreads];
    const std::size_t column = blockIdx.x / parts, from = blockIdx.x % parts * length;
    const std::size_t to = from + length < rows ? from + length : rows;
    const T *x = a + column * rows, *y = b + column * rows;
    double sum = 0.0;
    for (std::size_t i = from + threadIdx.x; i < to; i += kThreads) {
        double product = re_of(x[i]) * re_of(y[i]);
        if constexpr (std::is_same_v<T, Complex>) product += x[i].y * y[i].y;
        sum += v == nullptr ? product : v[i] * product;
    }
    shares[threadIdx.x] = sum;
    __syncthreads();
    if (threadIdx.x != 0) return;
    for (int t = 1; t < kThreads; ++t) sum += shares[t];
    out[blockIdx.x] = sum;
}

// sum_i v_i Re(conj(a_i) b_i) of columns (rows, columns), on the host; v may be
// null
template <Scalar T>
std::vector<double> sums(std::size_t rows, int columns, const T* a, const T* b, const double* v) {
    constexpr std::size_t length = std::size_t{kThreads} * 64;
    const std::size_t parts = (rows + length - 1) / length, count = parts * static_cast<std::size_t>(columns);
    DeviceArray<double> found(count);
    sums_kernel<T><<<static_cast<unsigned>(count), kThreads>>>(rows, parts, length, a, b, v, found.data());
    check_cuda(cudaGetLastError(), "the sums of the columns");
    std::vector<double> shares(count), out(static_cast<std::size_t>(columns), 0.0);
    found.download(shares.data(), count);
    for (std::size_t i = 0; i < count; ++i) out[i / parts] += shares[i];
    return out;
}

// The inverse of 1 + t x t within a cutoff, of a response x (rows, rows) whose
// first three rows are the limits of q = 0 where extra is 3. A real x is one of
// an imaginary frequency, symmetric and positive; a complex one is any.
template <Scalar T>
class Inverter {
public:
    Inverter(Blas& blas, Lapack& lapack, std::size_t most)
        : blas_(blas), lapack_(lapack), matrix_(most * most), back_(most * most), inverse_(most * most),
          unit_(most * most) {
        if constexpr (std::is_same_v<T, Complex>) square_.resize(most * most);
    }

    // the components m of the next ones, and their windows
    void within(std::size_t m, std::span<const double> t) {
        m_ = m;
        t_.assign(t.data(), m);
        identity_kernel<T><<<blocks(m * m), kThreads>>>(m, unit_.data());
        check_cuda(cudaGetLastError(), "the unit vectors");
    }

    // the inverse, (m, m); at q = 0 its average over directions (d, 4), and
    // tensor is 1 + x of the three first rows less what the wings screen, by
    // columns
    const T* invert(const T* x, std::size_t rows, std::size_t extra, std::span<const double> directions,
                    std::array<Complex, 9>& tensor) {
        constexpr Op adjoint = std::is_same_v<T, Complex> ? Op::C : Op::T;
        const T one = of<T>(1.0), zero = of<T>(0.0);
        const std::size_t m = m_;
        const int mm = static_cast<int>(m);
        const auto copy_unit = [&] {
            check_cuda(cudaMemcpy(back_.data(), unit_.data(), m * m * sizeof(T), cudaMemcpyDeviceToDevice),
                       "cudaMemcpy of the unit vectors");
        };
        windowed_kernel<T><<<blocks(m * m), kThreads>>>(m, extra, rows, t_.data(), x, matrix_.data());
        check_cuda(cudaGetLastError(), "the response within a cutoff");
        if constexpr (std::is_same_v<T, Complex>) {
            // A = 1 + X is not Hermitian off the imaginary axis: A^H A = R^H R,
            // and A^-1 = R^-1 (A R^-1)^H
            blas_.gemm(adjoint, Op::N, mm, mm, mm, one, matrix_.data(), mm, matrix_.data(), mm, zero, square_.data(), mm);
            if (lapack_.potrf(square_.data(), mm) != 0)
                throw std::runtime_error("the dielectric matrix of the bands has no inverse");
            copy_unit();
            blas_.trsm(mm, mm, square_.data(), mm, back_.data(), mm);
            blas_.trsm(mm, mm, square_.data(), mm, matrix_.data(), mm);
            blas_.gemm(Op::N, adjoint, mm, mm, mm, one, back_.data(), mm, matrix_.data(), mm, zero, inverse_.data(), mm);
        } else {
            if (lapack_.potrf(matrix_.data(), mm) != 0)
                throw std::runtime_error("the response of the bands is not positive");
            copy_unit();
            blas_.trsm(mm, mm, matrix_.data(), mm, back_.data(), mm);
            blas_.gemm(Op::N, adjoint, mm, mm, mm, one, back_.data(), mm, back_.data(), mm, zero, inverse_.data(), mm);
        }
        if (extra == 0) return inverse_.data();
        // of the whole matrix [H U'; U A] along q the block of its inverse is
        // A^-1 + A^-1 U q (q.L.q)^-1 q U' A^-1, L = H - U' A^-1 U
        rights_.reserve(3 * m);
        lefts_.reserve(3 * m);
        after_.reserve(3 * m);
        before_.reserve(3 * m);
        turned_.reserve(3 * m);
        corner_.reserve(9);
        wings_kernel<T><<<blocks(3 * m), kThreads>>>(m, rows, t_.data(), x, lefts_.data());
        sides_kernel<T><<<blocks(3 * m), kThreads>>>(m, rows, t_.data(), x, rights_.data());
        check_cuda(cudaGetLastError(), "the wings of the response");
        blas_.gemm(Op::N, Op::N, mm, 3, mm, one, inverse_.data(), mm, rights_.data(), mm, zero, after_.data(), mm);
        blas_.gemm(Op::N, Op::N, 3, mm, mm, one, lefts_.data(), 3, inverse_.data(), mm, zero, before_.data(), 3);
        blas_.gemm(Op::N, Op::N, 3, 3, mm, one, lefts_.data(), 3, after_.data(), mm, zero, corner_.data(), 3);
        std::array<T, 9> first{}, part{}, over_all{};
        corner_.download(part.data(), 9);
        for (std::size_t j = 0; j < 3; ++j)
            check_cuda(cudaMemcpy(first.data() + 3 * j, x + j * rows, 3 * sizeof(T), cudaMemcpyDeviceToHost),
                       "cudaMemcpy from the GPU");
        for (std::size_t i = 0; i < 9; ++i)
            tensor[i] = make_cuDoubleComplex(re_of(first[i]) - re_of(part[i]) + (i % 4 == 0 ? 1.0 : 0.0),
                                             im_of(first[i]) - im_of(part[i]));
        std::array<Complex, 9> average{};
        for (std::size_t d = 0; d < directions.size(); d += 4) {
            const auto q = directions.subspan(d, 4);
            Complex along = make_cuDoubleComplex(0.0, 0.0);
            for (std::size_t i = 0; i < 9; ++i) {
                along.x += q[i % 3] * q[i / 3] * tensor[i].x;
                along.y += q[i % 3] * q[i / 3] * tensor[i].y;
            }
            const Complex over = cuCdiv(make_cuDoubleComplex(q[3], 0.0), along);
            for (std::size_t i = 0; i < 9; ++i) {
                average[i].x += q[i % 3] * q[i / 3] * over.x;
                average[i].y += q[i % 3] * q[i / 3] * over.y;
            }
        }
        for (std::size_t i = 0; i < 9; ++i) set(over_all[i], average[i].x, average[i].y);
        corner_.upload(over_all.data(), 9);
        blas_.gemm(Op::N, Op::N, mm, 3, 3, one, after_.data(), mm, corner_.data(), 3, zero, turned_.data(), mm);
        blas_.gemm(Op::N, Op::N, mm, mm, 3, one, turned_.data(), mm, before_.data(), 3, one, inverse_.data(), mm);
        return inverse_.data();
    }

    // out (n, n, sums) += the sums c_s t (inverse - 1) t of the last one
    template <Scalar Out>
    void combine(std::span<const double> c, std::size_t n, Out* out) {
        c_.assign(c.data(), c.size());
        combine_kernel<T, Out><<<blocks(m_ * m_), kThreads>>>(m_, n, c.size(), c_.data(), t_.data(), inverse_.data(), out);
        check_cuda(cudaGetLastError(), "the screened interaction");
    }

private:
    Blas& blas_;
    Lapack& lapack_;
    std::size_t m_ = 0;
    DeviceArray<T> matrix_, square_, back_, inverse_, unit_;
    DeviceArray<T> rights_, lefts_, after_, before_, turned_, corner_;
    DeviceArray<double> t_, c_;
};

// The elements w_p^H W w_p of pairs of bands, kept on the host by frequency, sum,
// band and state: of the ni first matrices those of all bands m, of the others
// those of the bands [low, high). W: (n, n, sums, frequencies).
template <Scalar T>
class Contraction {
public:
    Contraction(Blas& blas, std::size_t n, const T* screened, std::size_t sums, std::size_t ni, std::size_t nf, int all,
                int low, int high, std::size_t states)
        : imaginary(ni * sums * static_cast<std::size_t>(all) * states),
          others((nf - ni) * sums * static_cast<std::size_t>(high - low) * states), blas_(blas), n_(n),
          screened_(screened), sums_(sums), ni_(ni), nf_(nf), all_(all), low_(low), high_(high), states_(states) {}

    // the pairs of the states [state, state + ca), the faster, with the bands [j, j + cb)
    void add(const T* columns, std::size_t state, int ca, int j, int cb) {
        const std::size_t wide = static_cast<std::size_t>(ca);
        product_.reserve(n_ * wide * static_cast<std::size_t>(cb));
        // the bands of this block that a frequency takes, and where its sums start
        struct Part {
            int from = 0, to = 0;
            std::size_t at = 0;
        };
        std::vector<Part> parts(nf_);
        std::size_t total = 0;
        for (std::size_t f = 0; f < nf_; ++f) {
            const int from = f < ni_ ? j : std::max(low_, j), to = f < ni_ ? j + cb : std::min(high_, j + cb);
            parts[f] = {.from = from, .to = std::max(from, to), .at = total};
            total += sums_ * wide * static_cast<std::size_t>(parts[f].to - from);
        }
        device_.reserve(total);
        const int nn = static_cast<int>(n_);
        for (std::size_t f = 0; f < nf_; ++f) {
            const int here = (parts[f].to - parts[f].from) * ca;
            if (here == 0) continue;
            const T* w = columns + n_ * wide * static_cast<std::size_t>(parts[f].from - j);
            for (std::size_t s = 0; s < sums_; ++s) {
                blas_.gemm(Op::N, Op::N, nn, here, nn, of<T>(1.0), screened_ + (f * sums_ + s) * n_ * n_, nn, w, nn,
                           of<T>(0.0), product_.data(), nn);
                sums_kernel<T><<<static_cast<unsigned>(here), kThreads>>>(
                    n_, 1, n_, w, product_.data(), nullptr,
                    device_.data() + parts[f].at + s * static_cast<std::size_t>(here));
                check_cuda(cudaGetLastError(), "the elements of the screened interaction");
            }
        }
        host_.resize(total);
        device_.download(host_.data(), total);
        const double* next = host_.data();
        for (std::size_t f = 0; f < nf_; ++f) {
            const bool moving = f >= ni_;
            const std::size_t bands = static_cast<std::size_t>(moving ? high_ - low_ : all_);
            std::vector<double>& to = moving ? others : imaginary;
            for (std::size_t s = 0; s < sums_; ++s)
                for (int m = parts[f].from; m < parts[f].to; ++m, next += wide)
                    std::copy_n(next, wide,
                                to.data() + (((moving ? f - ni_ : f) * sums_ + s) * bands +
                                             static_cast<std::size_t>(m - (moving ? low_ : 0))) * states_ + state);
        }
    }

    std::vector<double> imaginary, others;

private:
    Blas& blas_;
    std::size_t n_;
    const T* screened_;
    std::size_t sums_, ni_, nf_;
    int all_, low_, high_;
    std::size_t states_;
    DeviceArray<T> product_;
    DeviceArray<double> device_;
    std::vector<double> host_;
};

}  // namespace mdapy::dft::screened
