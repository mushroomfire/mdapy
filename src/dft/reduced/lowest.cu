// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "dft/reduced/lowest.h"

#include <cfloat>
#include <stdexcept>
#include <vector>

#include "dft/core/check.h"

namespace mdapy::dft {

namespace {

constexpr int kTridiagonalThreads = 256;
constexpr int kLargest = 1024;

__device__ inline Complex cmul(Complex a, Complex b) {
    return make_cuDoubleComplex(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// Householder's reduction of the Hermitian matrix of this block (n, n, row by
// row, both triangles) to a real tridiagonal one, d its diagonal and e its
// off-diagonal (n - 1 values), as LAPACK's zhetd2 on the lower triangle:
// at step i, H = 1 - tau v v^H with v = (1, x / (alpha - beta)) zeroes the
// column below the subdiagonal, and the trailing block takes A - v w^H - w v^H,
// w = p - (tau / 2)(p^H v) v, p = tau A v.
__global__ void tridiagonal_kernel(int n, Complex* matrices, double* d, double* e) {
    extern __shared__ Complex shared[];
    Complex* v = shared;
    Complex* p = shared + n;
    __shared__ double sum_x[kTridiagonalThreads], sum_y[kTridiagonalThreads];
    __shared__ Complex tau_s, scale_s;
    __shared__ double beta_s;
    const int t = threadIdx.x, threads = blockDim.x;
    Complex* a = matrices + static_cast<std::size_t>(blockIdx.x) * n * n;
    double* dd = d + static_cast<std::size_t>(blockIdx.x) * n;
    double* ee = e + static_cast<std::size_t>(blockIdx.x) * n;
    for (int i = 0; i + 1 < n; ++i) {
        const int m = n - i - 1;
        for (int r = t; r < m; r += threads) v[r] = a[static_cast<std::size_t>(i + 1 + r) * n + i];
        MDAPY_SYNC_BLOCK();
        double s = 0.0;
        for (int r = 1 + t; r < m; r += threads) s += v[r].x * v[r].x + v[r].y * v[r].y;
        sum_x[t] = s;
        MDAPY_SYNC_BLOCK();
        for (int w = threads / 2; w > 0; w >>= 1) {
            if (t < w) sum_x[t] += sum_x[t + w];
            MDAPY_SYNC_BLOCK();
        }
        if (t == 0) {
            const double xnorm2 = sum_x[0], ar = v[0].x, ai = v[0].y;
            if (xnorm2 == 0.0 && ai == 0.0) {
                tau_s = make_cuDoubleComplex(0.0, 0.0);
                beta_s = ar;
            } else {
                const double norm = sqrt(ar * ar + ai * ai + xnorm2);
                const double beta = ar >= 0.0 ? -norm : norm;
                tau_s = make_cuDoubleComplex((beta - ar) / beta, -ai / beta);
                const double xr = ar - beta, xi = ai, den = xr * xr + xi * xi;
                scale_s = make_cuDoubleComplex(xr / den, -xi / den);  // 1 / (alpha - beta)
                beta_s = beta;
            }
            dd[i] = a[static_cast<std::size_t>(i) * n + i].x;
            ee[i] = beta_s;
        }
        MDAPY_SYNC_BLOCK();
        const Complex tau = tau_s, scale = scale_s;
        if (tau.x == 0.0 && tau.y == 0.0) continue;
        for (int r = t; r < m; r += threads) v[r] = r == 0 ? make_cuDoubleComplex(1.0, 0.0) : cmul(v[r], scale);
        MDAPY_SYNC_BLOCK();
        {  // p = tau A v on the trailing block: a warp a row, its lanes along the row
            const int lane = t & 31, warp = t >> 5, warps = threads >> 5;
            for (int r = warp; r < m; r += warps) {
                const Complex* row = a + static_cast<std::size_t>(i + 1 + r) * n + (i + 1);
                double sx = 0.0, sy = 0.0;
                for (int c = lane; c < m; c += 32) {
                    const Complex x = row[c], y = v[c];
                    sx += x.x * y.x - x.y * y.y;
                    sy += x.x * y.y + x.y * y.x;
                }
                for (int offset = 16; offset > 0; offset >>= 1) {
                    sx += MDAPY_SHUFFLE_DOWN(sx, offset);
                    sy += MDAPY_SHUFFLE_DOWN(sy, offset);
                }
                if (lane == 0) p[r] = cmul(tau, make_cuDoubleComplex(sx, sy));
            }
        }
        MDAPY_SYNC_BLOCK();
        double sx = 0.0, sy = 0.0;  // p^H v
        for (int r = t; r < m; r += threads) {
            sx += p[r].x * v[r].x + p[r].y * v[r].y;
            sy += p[r].x * v[r].y - p[r].y * v[r].x;
        }
        sum_x[t] = sx;
        sum_y[t] = sy;
        MDAPY_SYNC_BLOCK();
        for (int w = threads / 2; w > 0; w >>= 1) {
            if (t < w) {
                sum_x[t] += sum_x[t + w];
                sum_y[t] += sum_y[t + w];
            }
            MDAPY_SYNC_BLOCK();
        }
        const Complex alpha = cmul(make_cuDoubleComplex(-0.5 * tau.x, -0.5 * tau.y), make_cuDoubleComplex(sum_x[0], sum_y[0]));
        MDAPY_SYNC_BLOCK();
        for (int r = t; r < m; r += threads) {  // w = p + alpha v, into p
            const Complex av = cmul(alpha, v[r]);
            p[r] = make_cuDoubleComplex(p[r].x + av.x, p[r].y + av.y);
        }
        MDAPY_SYNC_BLOCK();
        const std::size_t mm = static_cast<std::size_t>(m) * m;
        for (std::size_t idx = t; idx < mm; idx += threads) {  // A -= v w^H + w v^H
            const int r = static_cast<int>(idx / m), c = static_cast<int>(idx % m);
            Complex& x = a[static_cast<std::size_t>(i + 1 + r) * n + (i + 1 + c)];
            const Complex vr = v[r], wr = p[r], vc = v[c], wc = p[c];
            x.x -= (vr.x * wc.x + vr.y * wc.y) + (wr.x * vc.x + wr.y * vc.y);
            x.y -= (vr.y * wc.x - vr.x * wc.y) + (wr.y * vc.x - wr.x * vc.y);
        }
        MDAPY_SYNC_BLOCK();
    }
    if (t == 0) dd[n - 1] = a[static_cast<std::size_t>(n - 1) * n + (n - 1)].x;
}

// the eigenvalues of the tridiagonal matrix (d, e) below x: the negative
// pivots of the factorization of T - x
__device__ int below(int n, const double* d, const double* e, double x) {
    int count = 0;
    double q = d[0] - x;
    if (q < 0.0) ++count;
    for (int i = 1; i < n; ++i) {
        if (q == 0.0) q = DBL_MIN;
        q = d[i] - x - e[i - 1] * e[i - 1] / q;
        if (q < 0.0) ++count;
    }
    return count;
}

// the lowest eigenvalues of each tridiagonal matrix by bisection, one thread
// an eigenvalue
__global__ void bisection_kernel(int n, const double* d, const double* e, int lowest, double* values) {
    const double* dd = d + static_cast<std::size_t>(blockIdx.x) * n;
    const double* ee = e + static_cast<std::size_t>(blockIdx.x) * n;
    double lo = dd[0], hi = dd[0];
    for (int i = 0; i < n; ++i) {  // Gershgorin's circles
        const double radius = (i > 0 ? fabs(ee[i - 1]) : 0.0) + (i + 1 < n ? fabs(ee[i]) : 0.0);
        lo = fmin(lo, dd[i] - radius);
        hi = fmax(hi, dd[i] + radius);
    }
    const double spread = fmax(fabs(lo), fabs(hi));
    lo -= 1e-12 * spread + DBL_MIN;
    hi += 1e-12 * spread + DBL_MIN;
    for (int k = threadIdx.x; k < lowest; k += blockDim.x) {
        double a = lo, b = hi;
        for (int it = 0; it < 200 && b - a > 4.0 * DBL_EPSILON * spread; ++it) {
            const double mid = 0.5 * (a + b);
            if (below(n, dd, ee, mid) >= k + 1)
                b = mid;
            else
                a = mid;
        }
        values[static_cast<std::size_t>(blockIdx.x) * lowest + k] = 0.5 * (a + b);
    }
}

// L L^H = b of the matrix of this block (row by row, the lower triangle
// replaced by L); failed[block] = 1 where b is not positive definite
__global__ void cholesky_kernel(int n, Complex* matrices, int* failed) {
    __shared__ double sums[kTridiagonalThreads];
    __shared__ double pivot;
    const int t = threadIdx.x, threads = blockDim.x;
    Complex* a = matrices + static_cast<std::size_t>(blockIdx.x) * n * n;
    for (int j = 0; j < n; ++j) {
        double s = 0.0;
        for (int k = t; k < j; k += threads) {
            const Complex x = a[static_cast<std::size_t>(j) * n + k];
            s += x.x * x.x + x.y * x.y;
        }
        sums[t] = s;
        MDAPY_SYNC_BLOCK();
        for (int w = threads / 2; w > 0; w >>= 1) {
            if (t < w) sums[t] += sums[t + w];
            MDAPY_SYNC_BLOCK();
        }
        if (t == 0) {
            const double d = a[static_cast<std::size_t>(j) * n + j].x - sums[0];
            if (!(d > 0.0)) failed[blockIdx.x] = 1;
            pivot = sqrt(fmax(d, DBL_MIN));
            a[static_cast<std::size_t>(j) * n + j] = make_cuDoubleComplex(pivot, 0.0);
        }
        MDAPY_SYNC_BLOCK();
        for (int i = j + 1 + t; i < n; i += threads) {  // L_ij = (b_ij - sum_k L_ik conj(L_jk)) / L_jj
            Complex v = a[static_cast<std::size_t>(i) * n + j];
            for (int k = 0; k < j; ++k) {
                const Complex x = a[static_cast<std::size_t>(i) * n + k], y = a[static_cast<std::size_t>(j) * n + k];
                v.x -= x.x * y.x + x.y * y.y;
                v.y -= x.y * y.x - x.x * y.y;
            }
            a[static_cast<std::size_t>(i) * n + j] = make_cuDoubleComplex(v.x / pivot, v.y / pivot);
        }
        MDAPY_SYNC_BLOCK();
    }
}

// a <- L^-1 a L^-H of the pair of this block, L the lower triangle of l: x =
// L^-1 a by columns into a, then y = L^-1 x^H by columns into work, and a =
// y^H
__global__ void reduce_kernel(int n, Complex* matrices, const Complex* factors, Complex* work) {
    const int t = threadIdx.x, threads = blockDim.x;
    Complex* a = matrices + static_cast<std::size_t>(blockIdx.x) * n * n;
    const Complex* l = factors + static_cast<std::size_t>(blockIdx.x) * n * n;
    Complex* y = work + static_cast<std::size_t>(blockIdx.x) * n * n;
    for (int c = t; c < n; c += threads) {  // L x = a, column c
        for (int i = 0; i < n; ++i) {
            Complex v = a[static_cast<std::size_t>(i) * n + c];
            for (int k = 0; k < i; ++k) {
                const Complex x = l[static_cast<std::size_t>(i) * n + k], z = a[static_cast<std::size_t>(k) * n + c];
                v.x -= x.x * z.x - x.y * z.y;
                v.y -= x.x * z.y + x.y * z.x;
            }
            const double d = l[static_cast<std::size_t>(i) * n + i].x;
            a[static_cast<std::size_t>(i) * n + c] = make_cuDoubleComplex(v.x / d, v.y / d);
        }
    }
    MDAPY_SYNC_BLOCK();
    for (int c = t; c < n; c += threads) {  // L y = x^H, column c of x^H the conjugate of row c of x
        for (int i = 0; i < n; ++i) {
            const Complex xr = a[static_cast<std::size_t>(c) * n + i];
            Complex v = make_cuDoubleComplex(xr.x, -xr.y);
            for (int k = 0; k < i; ++k) {
                const Complex x = l[static_cast<std::size_t>(i) * n + k], z = y[static_cast<std::size_t>(k) * n + c];
                v.x -= x.x * z.x - x.y * z.y;
                v.y -= x.x * z.y + x.y * z.x;
            }
            const double d = l[static_cast<std::size_t>(i) * n + i].x;
            y[static_cast<std::size_t>(i) * n + c] = make_cuDoubleComplex(v.x / d, v.y / d);
        }
    }
    MDAPY_SYNC_BLOCK();
    for (std::size_t e = t; e < static_cast<std::size_t>(n) * n; e += threads) {  // a = y^H
        const std::size_t i = e / n, j = e % n;
        const Complex v = y[j * n + i];
        a[e] = make_cuDoubleComplex(v.x, -v.y);
    }
}

}  // namespace

void lowest_generalized(std::size_t count, int n, Complex* a, Complex* b, int lowest, double* values) {
    if (n < 1 || n > kLargest) throw std::invalid_argument("matrices of 1 to 1024 rows");
    if (lowest < 1 || lowest > n) throw std::invalid_argument("from 1 to n of the lowest eigenvalues");
    if (count == 0) return;
    DeviceArray<int> failed(count);
    failed.zero();
    cholesky_kernel<<<static_cast<unsigned>(count), kTridiagonalThreads>>>(n, b, failed.data());
    check_cuda(cudaGetLastError(), "the Cholesky factors");
    std::vector<int> host(count);
    failed.download(host.data(), count);
    for (int f : host)
        if (f != 0) throw std::invalid_argument("a matrix of the overlap is not positive definite");
    DeviceArray<Complex> work(count * static_cast<std::size_t>(n) * n);
    reduce_kernel<<<static_cast<unsigned>(count), kTridiagonalThreads>>>(n, a, b, work.data());
    check_cuda(cudaGetLastError(), "the reduction to a standard problem");
    lowest_eigenvalues(count, n, a, lowest, values);
}

void lowest_eigenvalues(std::size_t count, int n, Complex* a, int lowest, double* values) {
    if (n < 1 || n > kLargest) throw std::invalid_argument("matrices of 1 to 1024 rows");
    if (lowest < 1 || lowest > n) throw std::invalid_argument("from 1 to n of the lowest eigenvalues");
    if (count == 0) return;
    DeviceArray<double> d(count * static_cast<std::size_t>(n)), e(count * static_cast<std::size_t>(n));
    const std::size_t shared = 2 * static_cast<std::size_t>(n) * sizeof(Complex);
    tridiagonal_kernel<<<static_cast<unsigned>(count), kTridiagonalThreads, shared>>>(n, a, d.data(), e.data());
    check_cuda(cudaGetLastError(), "the tridiagonal reduction");
    bisection_kernel<<<static_cast<unsigned>(count), 128>>>(n, d.data(), e.data(), lowest, values);
    check_cuda(cudaGetLastError(), "the bisection of the tridiagonal matrices");
}

}  // namespace mdapy::dft
