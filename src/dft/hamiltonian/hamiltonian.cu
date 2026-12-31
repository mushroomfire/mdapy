// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "dft/hamiltonian/hamiltonian.h"

#include "dft/core/profile.h"
#include "dft/core/sums.cuh"
#include "dft/hamiltonian/gamma.h"
#include "dft/lapack/lapack.h"
#include "dft/xc/dual.h"

#include <algorithm>
#include <atomic>
#include <complex>
#include <cstdlib>
#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace mdapy::dft {

namespace {

constexpr int kThreads = 256;
constexpr double kPi = 3.14159265358979323846264338327950288;

unsigned blocks(std::size_t work) {
    return static_cast<unsigned>((work + kThreads - 1) / kThreads);
}

// c = alpha op(a) op(b) + beta c, real, column-major
void dgemm(Blas& blas, Op ta, Op tb, int m, int n, int k, double alpha,
           const double* a, int lda, const double* b, int ldb, double beta, double* c, int ldc) {
    blas.gemm(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

std::vector<double> real_parts(const std::vector<Complex>& c) {
    std::vector<double> out(c.size());
    for (std::size_t i = 0; i < c.size(); ++i) out[i] = c[i].x;
    return out;
}

double* real(Complex* p) { return reinterpret_cast<double*>(p); }
const double* real(const Complex* p) { return reinterpret_cast<const double*>(p); }
float* real(cuComplex* p) { return reinterpret_cast<float*>(p); }
const float* real(const cuComplex* p) { return reinterpret_cast<const float*>(p); }

// The real spherical harmonics Y_lm of the direction of (x, y, z), l up to 3
// and m from -l to l: the sines of m < 0 and the cosines of m > 0; at the
// origin Y_00 and zero for l > 0.
__device__ double ylm(int l, int m, double x, double y, double z) {
    const double r2 = x * x + y * y + z * z;
    if (l == 0) return 0.28209479177387814347;  // 1 / (2 sqrt(pi))
    if (r2 < 1e-24) return 0.0;
    const double r = ::sqrt(r2);
    x /= r;
    y /= r;
    z /= r;
    if (l == 1) {
        const double c = 0.48860251190291992159;  // sqrt(3 / 4 pi)
        return c * (m == -1 ? y : (m == 0 ? z : x));
    }
    if (l == 2) {
        switch (m) {
            case -2: return 1.0925484305920790705 * x * y;
            case -1: return 1.0925484305920790705 * y * z;
            case 0: return 0.31539156525252000603 * (3.0 * z * z - 1.0);
            case 1: return 1.0925484305920790705 * x * z;
            default: return 0.54627421529603953527 * (x * x - y * y);
        }
    }
    switch (m) {
        case -3: return 0.59004358992664351035 * y * (3.0 * x * x - y * y);
        case -2: return 2.8906114426405540554 * x * y * z;
        case -1: return 0.45704579946446573616 * y * (5.0 * z * z - 1.0);
        case 0: return 0.37317633259011539141 * z * (5.0 * z * z - 3.0);
        case 1: return 0.45704579946446573616 * x * (5.0 * z * z - 1.0);
        case 2: return 1.4453057213202770277 * z * (x * x - y * y);
        default: return 0.59004358992664351035 * x * (x * x - 3.0 * y * y);
    }
}

// ylm of any number type (the duals of the stress), as ylm
template <class T>
__device__ T ylm_of(int l, int m, T x, T y, T z) {
    if (l == 0) return T(0.28209479177387814347);
    const T r = sqrt(x * x + y * y + z * z);
    x = x / r;
    y = y / r;
    z = z / r;
    if (l == 1) return 0.48860251190291992159 * (m == -1 ? y : (m == 0 ? z : x));
    if (l == 2) {
        switch (m) {
            case -2: return 1.0925484305920790705 * x * y;
            case -1: return 1.0925484305920790705 * y * z;
            case 0: return 0.31539156525252000603 * (3.0 * z * z - 1.0);
            case 1: return 1.0925484305920790705 * x * z;
            default: return 0.54627421529603953527 * (x * x - y * y);
        }
    }
    switch (m) {
        case -3: return 0.59004358992664351035 * y * (3.0 * x * x - y * y);
        case -2: return 2.8906114426405540554 * x * y * z;
        case -1: return 0.45704579946446573616 * y * (5.0 * z * z - 1.0);
        case 0: return 0.37317633259011539141 * z * (5.0 * z * z - 3.0);
        case 1: return 0.45704579946446573616 * x * (5.0 * z * z - 1.0);
        case 2: return 1.4453057213202770277 * z * (x * x - y * y);
        default: return 0.59004358992664351035 * x * (x * x - 3.0 * y * y);
    }
}

using Column = detail::ProjectorColumn;
using Reciprocal = detail::ReciprocalCell;

__global__ void projector_kernel(std::size_t n, int columns, const int* miller, Reciprocal rc,
                                 const Column* cols, const double* tables, Complex* beta) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n * columns) return;
    const std::size_t g = i % n;
    const int c = static_cast<int>(i / n);
    const Column col = cols[c];
    const double f0 = rc.k[0] + miller[3 * g], f1 = rc.k[1] + miller[3 * g + 1],
                 f2 = rc.k[2] + miller[3 * g + 2];
    const double x = f0 * rc.b[0] + f1 * rc.b[3] + f2 * rc.b[6] - col.velocity[0];
    const double y = f0 * rc.b[1] + f1 * rc.b[4] + f2 * rc.b[7] - col.velocity[1];
    const double z = f0 * rc.b[2] + f1 * rc.b[5] + f2 * rc.b[8] - col.velocity[2];
    const double q = ::sqrt(x * x + y * y + z * z);
    // Lagrange polynomials of four points from the one at or below q
    const double s = q / rc.dq;
    int i0 = static_cast<int>(floor(s));
    if (i0 > rc.points - 4) i0 = rc.points - 4;
    const double p = s - i0, u = 1.0 - p, v = 2.0 - p, w = 3.0 - p;
    const double* t = tables + col.table + i0;
    const double radial = t[0] * u * v * w / 6.0 + t[1] * p * v * w / 2.0 -
                          t[2] * p * u * w / 2.0 + t[3] * p * u * v / 6.0;
    const double amplitude = radial * ylm(col.l, col.m, x, y, z);
    // exp(-i (k+G).tau) times (-i)^l
    const double phase = -2.0 * kPi * (f0 * col.tau[0] + f1 * col.tau[1] + f2 * col.tau[2]);
    double re = cos(phase), im = sin(phase);
    for (int k = 0; k < col.l; ++k) {  // times -i
        const double old = re;
        re = im;
        im = -old;
    }
    beta[static_cast<std::size_t>(c) * n + g] = make_cuDoubleComplex(amplitude * re, amplitude * im);
}

// d beta / d epsilon_ab at a fixed set of plane waves, symmetrized:
//   -1/2 delta_ab beta - 1/2 (q_b du/dq_a + q_a du/dq_b) (-i)^l exp(-i q.tau),
// u = t(|q|) Y_lm(q), the derivatives by duals
__global__ void projector_strain_kernel(std::size_t n, int columns, const int* miller, Reciprocal rc,
                                        const Column* cols, const double* tables, int a, int b,
                                        Complex* dbeta) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n * columns) return;
    const std::size_t g = i % n;
    const int c = static_cast<int>(i / n);
    const Column col = cols[c];
    const double f0 = rc.k[0] + miller[3 * g], f1 = rc.k[1] + miller[3 * g + 1],
                 f2 = rc.k[2] + miller[3 * g + 2];
    const double q[3] = {f0 * rc.b[0] + f1 * rc.b[3] + f2 * rc.b[6], f0 * rc.b[1] + f1 * rc.b[4] + f2 * rc.b[7],
                         f0 * rc.b[2] + f1 * rc.b[5] + f2 * rc.b[8]};
    const double modulus = ::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]);
    using D = Dual<3>;
    double u = 0.0, du[3] = {0.0, 0.0, 0.0};
    const double* t = tables + col.table;
    if (modulus < 1e-12) {  // q = 0: only l = 0 holds a value, and q_b du/dq_a vanishes
        u = col.l == 0 ? t[0] * 0.28209479177387814347 : 0.0;
    } else {
        const D x = D::input(q[0], 0), y = D::input(q[1], 1), z = D::input(q[2], 2);
        const D s = sqrt(x * x + y * y + z * z) / rc.dq;
        int i0 = static_cast<int>(floor(s.v));
        if (i0 > rc.points - 4) i0 = rc.points - 4;
        const D p = s - static_cast<double>(i0), uu = 1.0 - p, v = 2.0 - p, w = 3.0 - p;
        const D radial = t[i0] * uu * v * w / 6.0 + t[i0 + 1] * p * v * w / 2.0 -
                         t[i0 + 2] * p * uu * w / 2.0 + t[i0 + 3] * p * uu * v / 6.0;
        const D value = radial * ylm_of(col.l, col.m, x, y, z);
        u = value.v;
        for (int d = 0; d < 3; ++d) du[d] = value.d[d];
    }
    const double strain = -(a == b ? 0.5 * u : 0.0) - 0.5 * (q[b] * du[a] + q[a] * du[b]);
    const double phase = -2.0 * kPi * (f0 * col.tau[0] + f1 * col.tau[1] + f2 * col.tau[2]);
    double re = cos(phase), im = sin(phase);
    for (int k = 0; k < col.l; ++k) {
        const double old = re;
        re = im;
        im = -old;
    }
    dbeta[static_cast<std::size_t>(c) * n + g] = make_cuDoubleComplex(strain * re, strain * im);
}

// d beta / d k_d at a fixed phase, du/dq_d (-i)^l exp(-i q.tau), u = t(|q|)
// Y_lm(q) by duals: the derivative of the phase cancels between the projector
// and its conjugate in V_nl. At q = 0 that of the interpolated u along d.
__global__ void projector_gradient_kernel(std::size_t n, int columns, const int* miller, Reciprocal rc,
                                          const Column* cols, const double* tables, int d, Complex* dbeta) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n * columns) return;
    const std::size_t g = i % n;
    const int c = static_cast<int>(i / n);
    const Column col = cols[c];
    const double f0 = rc.k[0] + miller[3 * g], f1 = rc.k[1] + miller[3 * g + 1],
                 f2 = rc.k[2] + miller[3 * g + 2];
    const double q[3] = {f0 * rc.b[0] + f1 * rc.b[3] + f2 * rc.b[6] - col.velocity[0],
                         f0 * rc.b[1] + f1 * rc.b[4] + f2 * rc.b[7] - col.velocity[1],
                         f0 * rc.b[2] + f1 * rc.b[5] + f2 * rc.b[8] - col.velocity[2]};
    const double modulus = ::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]);
    const double* t = tables + col.table;
    double du = 0.0;
    if (modulus < 1e-12) {
        // u of odd l is odd along each line through q = 0, of even l even:
        // the derivative of the interpolation along d is its slope at the
        // first point times Y_lm(e_d), or zero
        if (col.l % 2 == 1) {
            const double slope = (-11.0 * t[0] + 18.0 * t[1] - 9.0 * t[2] + 2.0 * t[3]) / (6.0 * rc.dq);
            du = slope * ylm(col.l, col.m, d == 0 ? 1.0 : 0.0, d == 1 ? 1.0 : 0.0, d == 2 ? 1.0 : 0.0);
        }
    } else {
        using D = Dual<3>;
        const D x = D::input(q[0], 0), y = D::input(q[1], 1), z = D::input(q[2], 2);
        const D s = sqrt(x * x + y * y + z * z) / rc.dq;
        int i0 = static_cast<int>(floor(s.v));
        if (i0 > rc.points - 4) i0 = rc.points - 4;
        const D p = s - static_cast<double>(i0), uu = 1.0 - p, v = 2.0 - p, w = 3.0 - p;
        const D radial = t[i0] * uu * v * w / 6.0 + t[i0 + 1] * p * v * w / 2.0 -
                         t[i0 + 2] * p * uu * w / 2.0 + t[i0 + 3] * p * uu * v / 6.0;
        du = (radial * ylm_of(col.l, col.m, x, y, z)).d[d];
    }
    const double phase = -2.0 * kPi * (f0 * col.tau[0] + f1 * col.tau[1] + f2 * col.tau[2]);
    double re = cos(phase), im = sin(phase);
    for (int k = 0; k < col.l; ++k) {
        const double old = re;
        re = im;
        im = -old;
    }
    dbeta[static_cast<std::size_t>(c) * n + g] = make_cuDoubleComplex(du * re, du * im);
}

// per band b: sum_G |psi|^2 q_a q_b for the six pairs (xx yy zz yz xz xy)
__global__ void kinetic_stress_kernel(std::size_t n, const double* q, const Complex* psi, double* out) {
    const Complex* column = psi + static_cast<std::size_t>(blockIdx.x) * n;
    double sum[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (std::size_t g = threadIdx.x; g < n; g += blockDim.x) {
        const double m = column[g].x * column[g].x + column[g].y * column[g].y;
        const double* x = q + 3 * g;
        sum[0] += m * x[0] * x[0];
        sum[1] += m * x[1] * x[1];
        sum[2] += m * x[2] * x[2];
        sum[3] += m * x[1] * x[2];
        sum[4] += m * x[0] * x[2];
        sum[5] += m * x[0] * x[1];
    }
    __shared__ double partial[6][kThreads];
    for (int d = 0; d < 6; ++d) partial[d][threadIdx.x] = sum[d];
    MDAPY_SYNC_BLOCK();
    for (int k = kThreads / 2; k > 0; k >>= 1) {
        if (static_cast<int>(threadIdx.x) < k)
            for (int d = 0; d < 6; ++d) partial[d][threadIdx.x] += partial[d][threadIdx.x + k];
        MDAPY_SYNC_BLOCK();
    }
    if (threadIdx.x == 0)
        for (int d = 0; d < 6; ++d) out[6 * blockIdx.x + d] = partial[d][0];
}

// s_j = sum_b w_b Re(conj(a_jb) c_jb)
__global__ void projector_real_sums(int projectors, int count, const double* w, const Complex* a, const Complex* c,
                                    double* s) {
    const int j = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (j >= projectors) return;
    double sum = 0.0;
    for (int b = 0; b < count; ++b) {
        const std::size_t i = static_cast<std::size_t>(b) * projectors + j;
        sum += w[b] * (a[i].x * c[i].x + a[i].y * c[i].y);
    }
    s[j] = sum;
}

__global__ void kinetic_kernel(std::size_t n, int count, const double* kinetic, const Complex* psi,
                               Complex* hpsi) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n * count) return;
    const double t = kinetic[i % n];
    hpsi[i] = make_cuDoubleComplex(t * psi[i].x, t * psi[i].y);
}

__global__ void kinetic_single_kernel(std::size_t n, int count, const float* kinetic, const cuComplex* psi,
                                      cuComplex* hpsi) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n * count) return;
    const float t = kinetic[i % n];
    hpsi[i] = make_cuComplex(t * psi[i].x, t * psi[i].y);
}

// x (rows, count) times the mask of each row
__global__ void mask_kernel(std::size_t rows, int count, const double* mask, Complex* x) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= rows * count) return;
    const double m = mask[i % rows];
    x[i] = make_cuDoubleComplex(m * x[i].x, m * x[i].y);
}

// Of a spin spiral, count spinors psi (2 n, count): their projections p (2 P,
// count), those of the spin up on the projectors up, then those of the spin
// down on the projectors down
void spiral_project(Blas& blas, const Complex* up, const Complex* down, int n, int projectors, const Complex* psi,
                    int count, Complex* p) {
    const Complex one = make_cuDoubleComplex(1.0, 0.0), zero = make_cuDoubleComplex(0.0, 0.0);
    blas.gemm(Op::C, Op::N, projectors, count, n, one, up, n, psi, 2 * n, zero, p, 2 * projectors);
    blas.gemm(Op::C, Op::N, projectors, count, n, one, down, n, psi + n, 2 * n, zero, p + projectors,
              2 * projectors);
}

// and out (2 n, count) += (up m_up, down m_down) of m (2 P, count)
void spiral_combine(Blas& blas, const Complex* up, const Complex* down, int n, int projectors, const Complex* m,
                    int count, Complex* out) {
    const Complex one = make_cuDoubleComplex(1.0, 0.0);
    blas.gemm(Op::N, Op::N, n, count, projectors, one, up, n, m, 2 * projectors, one, out, 2 * n);
    blas.gemm(Op::N, Op::N, n, count, projectors, one, down, n, m + projectors, 2 * projectors, one, out + n, 2 * n);
}

__global__ void multiply_real_single_kernel(std::size_t points, int count, const float* potential, float* values) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= points * count) return;
    values[i] *= potential[i % points];
}

// spinor_potential_kernel in single precision
__global__ void spinor_potential_single_kernel(std::size_t points, int count, const float* potential, cuComplex* boxes) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= points * count) return;
    const std::size_t b = i / points, r = i % points;
    cuComplex& up = boxes[2 * b * points + r];
    cuComplex& down = boxes[(2 * b + 1) * points + r];
    const float v = potential[r], x = potential[points + r], y = potential[2 * points + r],
                z = potential[3 * points + r];
    const cuComplex u = up, d = down;
    up = make_cuComplex((v + z) * u.x + x * d.x + y * d.y, (v + z) * u.y + x * d.y - y * d.x);
    down = make_cuComplex(x * u.x - y * u.y + (v - z) * d.x, x * u.y + y * u.x + (v - z) * d.y);
}

__global__ void round_real_kernel(std::size_t n, const double* in, float* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i < n) out[i] = static_cast<float>(in[i]);
}

__global__ void round_complex_kernel(std::size_t n, const Complex* in, cuComplex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i < n) out[i] = make_cuComplex(static_cast<float>(in[i].x), static_cast<float>(in[i].y));
}

// partial[a n + g] = sum_ij d_ij Re(b_i(g) conj(b_j(g))) over the projectors of
// atom a, d packed (offset of each row): a thread to each plane wave and atom,
// so that the GPU has work enough
__global__ void diagonal_atoms_kernel(std::size_t n, const int* blocks, const std::size_t* offset,
                                      const Complex* beta, const Complex* d, double* partial) {
    const std::size_t g = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (g >= n) return;
    const int a = static_cast<int>(blockIdx.y), first = blocks[2 * a], width = blocks[2 * a + 1];
    if (width == 0) {
        partial[static_cast<std::size_t>(a) * n + g] = 0.0;
        return;
    }
    const Complex* block = d + offset[first];  // (width, width) by columns
    double sum = 0.0;
    for (int j = first; j < first + width; ++j) {
        const Complex bj = beta[static_cast<std::size_t>(j) * n + g];
        for (int i = first; i < first + width; ++i) {
            const double dij = block[static_cast<std::size_t>(j - first) * width + (i - first)].x;
            if (dij == 0.0) continue;
            const Complex bi = beta[static_cast<std::size_t>(i) * n + g];
            sum += dij * (bi.x * bj.x + bi.y * bj.y);  // Re(b_i conj(b_j))
        }
    }
    partial[static_cast<std::size_t>(a) * n + g] = sum;
}

// out = kinetic + mean + the sum of the atoms of partial, in their order
__global__ void diagonal_sum_kernel(std::size_t n, int atoms, const double* kinetic, double scale, double mean,
                                    const double* partial, double* out) {
    const std::size_t g = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (g >= n) return;
    double sum = (kinetic == nullptr ? 0.0 : scale * kinetic[g]) + mean;
    for (int a = 0; a < atoms; ++a) sum += partial[static_cast<std::size_t>(a) * n + g];
    out[g] = sum;
}

// rho += sum_b w_b |box_b|^2 / Omega
__global__ void density_kernel(std::size_t points, int count, const Complex* boxes, const double* w,
                               double inverse_volume, double* rho) {
    const std::size_t r = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (r >= points) return;
    double sum = 0.0;
    for (int b = 0; b < count; ++b) {
        const Complex v = boxes[static_cast<std::size_t>(b) * points + r];
        sum += w[b] * (v.x * v.x + v.y * v.y);
    }
    rho[r] += sum * inverse_volume;
}

// out_pb = V_p in_b of periods potentials V on the grid, complex, and count
// boxes: periods count boxes, those of a potential together
__global__ void multiply_complex_kernel(std::size_t points, int count, int periods, const Complex* potentials,
                                        const Complex* in, Complex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    const std::size_t each = points * static_cast<std::size_t>(count);
    if (i >= each * static_cast<std::size_t>(periods)) return;
    const std::size_t rest = i % each;
    const Complex v = potentials[(i / each) * points + rest % points], x = in[rest];
    out[i] = make_cuDoubleComplex(v.x * x.x - v.y * x.y, v.x * x.y + v.y * x.x);
}

// dn_p += sum_b w_b conj(a_b) c_pb / Omega of count boxes a and periods count
// boxes c, those of a period together
__global__ void transition_kernel(std::size_t points, int count, int periods, const Complex* a, const Complex* c,
                                  const double* w, double inverse_volume, Complex* dn) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= points * static_cast<std::size_t>(periods)) return;
    const std::size_t r = i % points, first = (i / points) * static_cast<std::size_t>(count);
    double re = 0.0, im = 0.0;
    for (int b = 0; b < count; ++b) {
        const Complex x = a[static_cast<std::size_t>(b) * points + r],
                      y = c[(first + static_cast<std::size_t>(b)) * points + r];
        re += w[b] * (x.x * y.x + x.y * y.y);
        im += w[b] * (x.x * y.y - x.y * y.x);
    }
    dn[i] = make_cuDoubleComplex(dn[i].x + re * inverse_volume, dn[i].y + im * inverse_volume);
}

// out = q_d * psi, q (n, 3) the Cartesian k+G
__global__ void times_q_kernel(std::size_t n, int count, int d, const double* q, const Complex* psi, Complex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n * count) return;
    const double x = q[3 * (i % n) + static_cast<std::size_t>(d)];
    out[i] = make_cuDoubleComplex(x * psi[i].x, x * psi[i].y);
}

// s_j = sum_b w_b Im(conj(a_jb) c_jb), a and c (projectors, count)
__global__ void projector_sums(int projectors, int count, const double* w, const Complex* a, const Complex* c,
                               double* s) {
    const int j = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (j >= projectors) return;
    double sum = 0.0;
    for (int b = 0; b < count; ++b) {
        const std::size_t i = static_cast<std::size_t>(b) * projectors + j;
        sum += w[b] * (a[i].x * c[i].y - a[i].y * c[i].x);
    }
    s[j] = sum;
}

// the pair (i, j >= i) of the k-th packed pair of a block of width, in order
__device__ inline void pair_of(int k, int width, int& i, int& j) {
    i = 0;
    while (k >= width - i) {
        k -= width - i;
        ++i;
    }
    j = i + k;
}

__device__ inline double re_conj(double a, double b) { return a * b; }
__device__ inline double re_conj(const Complex& a, const Complex& b) { return a.x * b.x + a.y * b.y; }

// out of the packed pairs (i, j >= i) of each atom, a block to each, +=
// sum_b w_b Re(p_ib conj(p_jb)), twice off the diagonal: c = P W P^H of the
// blocks alone, p (projectors, count) real or complex
template <class T>
__global__ void becsum_kernel(const int* blocks, const std::size_t* offsets, int projectors, int count,
                              const double* w, const T* p, double* out) {
    const int a = static_cast<int>(blockIdx.x), first = blocks[2 * a], width = blocks[2 * a + 1];
    const std::size_t np = static_cast<std::size_t>(projectors);
    for (int k = static_cast<int>(threadIdx.x); k < width * (width + 1) / 2; k += static_cast<int>(blockDim.x)) {
        int i, j;
        pair_of(k, width, i, j);
        const T* pi = p + first + i;
        const T* pj = p + first + j;
        double sum = 0.0;
        for (int b = 0; b < count; ++b) {
            const std::size_t at = static_cast<std::size_t>(b) * np;
            sum += w[b] * re_conj(pi[at], pj[at]);
        }
        out[offsets[a] + static_cast<std::size_t>(k)] += (i == j ? 1.0 : 2.0) * sum;
    }
}

// the occupations of the projectors of spinors, p (2 P, count) of each band
// its projections up then down, c^{ss'}_ab = sum_n w_n P^s_an conj(P^s'_bn) of
// the blocks alone, into out (n, x, y, z), each the pairs of every atom as
// becsum_kernel: n = Re(c^uu + c^dd), z = Re(c^uu - c^dd), x = Re(c^ud +
// c^du), y = Im(c^du) - Im(c^ud), of psi^+ (1, sigma) psi
// With imaginary, Im of the same c (uu = u_i conj(u_j) and so on) of each
// pair into out[(4 + c) pairs + at]: n = Im(uu + dd), x = Im(ud + du),
// y = Re(ud) - Re(du), z = Im(uu - dd), zero on the diagonal.
__global__ void becsum_spinor_kernel(const int* blocks, const std::size_t* offsets, int projectors, int count,
                                     std::size_t pairs, const double* w, const Complex* p, double* out,
                                     bool imaginary) {
    const int a = static_cast<int>(blockIdx.x), first = blocks[2 * a], width = blocks[2 * a + 1];
    const std::size_t np = static_cast<std::size_t>(projectors), two = 2 * np;
    for (int k = static_cast<int>(threadIdx.x); k < width * (width + 1) / 2; k += static_cast<int>(blockDim.x)) {
        int i, j;
        pair_of(k, width, i, j);
        double n = 0.0, x = 0.0, y = 0.0, z = 0.0, in = 0.0, ix = 0.0, iy = 0.0, iz = 0.0;
        for (int b = 0; b < count; ++b) {
            const Complex* column = p + static_cast<std::size_t>(b) * two;
            const Complex ui = column[first + i], uj = column[first + j];
            const Complex di = column[np + first + i], dj = column[np + first + j];
            const double uu = ui.x * uj.x + ui.y * uj.y, dd = di.x * dj.x + di.y * dj.y;
            // ud = u_i conj(d_j), du = d_i conj(u_j)
            const double ud_re = ui.x * dj.x + ui.y * dj.y, ud_im = ui.y * dj.x - ui.x * dj.y;
            const double du_re = di.x * uj.x + di.y * uj.y, du_im = di.y * uj.x - di.x * uj.y;
            n += w[b] * (uu + dd);
            x += w[b] * (ud_re + du_re);
            y += w[b] * (du_im - ud_im);
            z += w[b] * (uu - dd);
            if (imaginary) {
                const double uu_im = ui.y * uj.x - ui.x * uj.y, dd_im = di.y * dj.x - di.x * dj.y;
                in += w[b] * (uu_im + dd_im);
                ix += w[b] * (ud_im + du_im);
                iy += w[b] * (ud_re - du_re);
                iz += w[b] * (uu_im - dd_im);
            }
        }
        const double factor = i == j ? 1.0 : 2.0;
        const std::size_t at = offsets[a] + static_cast<std::size_t>(k);
        out[at] += factor * n;
        out[pairs + at] += factor * x;
        out[2 * pairs + at] += factor * y;
        out[3 * pairs + at] += factor * z;
        if (imaginary && i != j) {
            out[4 * pairs + at] += factor * in;
            out[5 * pairs + at] += factor * ix;
            out[6 * pairs + at] += factor * iy;
            out[7 * pairs + at] += factor * iz;
        }
    }
}

// dp[:, b] -= e_b qp[:, b]
__global__ void shift_kernel(int projectors, int count, const double* e, const Complex* qp, Complex* dp) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= static_cast<std::size_t>(projectors) * count) return;
    const double x = e[i / static_cast<std::size_t>(projectors)];
    dp[i] = make_cuDoubleComplex(dp[i].x - x * qp[i].x, dp[i].y - x * qp[i].y);
}

// the sum of the x a block takes, total[block]
__global__ void sum_kernel(std::size_t count, const double* x, double* total) {
    __shared__ double partial[kThreads];
    double s = 0.0;
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < count;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x)
        s += x[i];
    partial[threadIdx.x] = s;
    MDAPY_SYNC_BLOCK();
    for (int k = kThreads / 2; k > 0; k >>= 1) {
        if (static_cast<int>(threadIdx.x) < k) partial[threadIdx.x] += partial[threadIdx.x + k];
        MDAPY_SYNC_BLOCK();
    }
    if (threadIdx.x == 0) total[blockIdx.x] = partial[0];
}

__global__ void multiply_real_kernel(std::size_t points, int count, const double* potential, double* values) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= points * count) return;
    values[i] *= potential[i % points];
}

// pairs of boxes, up 2b and down 2b+1 of spinor b, times [[V + Bz, Bx - i By],
// [Bx + i By, V - Bz]], the four functions of potential one after the other
__global__ void spinor_potential_kernel(std::size_t points, int count, const double* potential, Complex* boxes) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= points * count) return;
    const std::size_t b = i / points, r = i % points;
    Complex& up = boxes[2 * b * points + r];
    Complex& down = boxes[(2 * b + 1) * points + r];
    const double v = potential[r], x = potential[points + r], y = potential[2 * points + r],
                 z = potential[3 * points + r];
    const Complex u = up, d = down;
    up = make_cuDoubleComplex((v + z) * u.x + x * d.x + y * d.y, (v + z) * u.y + x * d.y - y * d.x);
    down = make_cuDoubleComplex(x * u.x - y * u.y + (v - z) * d.x, x * u.y + y * u.x + (v - z) * d.y);
}

// rho (n, mx, my, mz, each of points) += sum_b w_b psi_b^+ (1, sigma) psi_b /
// Omega of spinors in pairs of boxes
__global__ void density_spinor_kernel(std::size_t points, int count, const Complex* boxes, const double* w,
                                      double inverse_volume, double* rho) {
    const std::size_t r = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (r >= points) return;
    double n = 0.0, mx = 0.0, my = 0.0, mz = 0.0;
    for (int b = 0; b < count; ++b) {
        const Complex u = boxes[2 * static_cast<std::size_t>(b) * points + r];
        const Complex d = boxes[(2 * static_cast<std::size_t>(b) + 1) * points + r];
        const double uu = u.x * u.x + u.y * u.y, dd = d.x * d.x + d.y * d.y;
        n += w[b] * (uu + dd);
        mx += w[b] * 2.0 * (u.x * d.x + u.y * d.y);
        my += w[b] * 2.0 * (u.x * d.y - u.y * d.x);
        mz += w[b] * (uu - dd);
    }
    rho[r] += n * inverse_volume;
    rho[points + r] += mx * inverse_volume;
    rho[2 * points + r] += my * inverse_volume;
    rho[3 * points + r] += mz * inverse_volume;
}

// rho += sum_b w_b psi_b(r)^2 / Omega of real bands
__global__ void density_real_kernel(std::size_t points, int count, const double* values, const double* w,
                                    double inverse_volume, double* rho) {
    const std::size_t r = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (r >= points) return;
    double sum = 0.0;
    for (int b = 0; b < count; ++b) {
        const double v = values[static_cast<std::size_t>(b) * points + r];
        sum += w[b] * v * v;
    }
    rho[r] += sum * inverse_volume;
}

// out = i q_d psi, q (n, 3) the Cartesian G
__global__ void times_iq_kernel(std::size_t n, int count, int d, const double* q, const Complex* psi, Complex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n * count) return;
    const double x = q[3 * (i % n) + static_cast<std::size_t>(d)];
    out[i] = make_cuDoubleComplex(-x * psi[i].y, x * psi[i].x);
}

// likewise in single precision
__global__ void times_iq_single_kernel(std::size_t n, int count, int d, const double* q, const cuComplex* psi,
                                       cuComplex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n * count) return;
    const float x = static_cast<float>(q[3 * (i % n) + static_cast<std::size_t>(d)]);
    out[i] = make_cuComplex(-x * psi[i].y, x * psi[i].x);
}

// out (n, m) = the columns cols of a (n, .)
__global__ void gather_columns_kernel(std::size_t n, int m, const int* cols, const Complex* a, Complex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n * static_cast<std::size_t>(m)) return;
    out[i] = a[static_cast<std::size_t>(cols[i / n]) * n + i % n];
}

// the columns cols of a (n, .) = in (n, m)
__global__ void scatter_columns_kernel(std::size_t n, int m, const int* cols, const Complex* in, Complex* a) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n * static_cast<std::size_t>(m)) return;
    a[static_cast<std::size_t>(cols[i / n]) * n + i % n] = in[i];
}

// out (m, count) = w_b a_(cols[c], b) of a (projectors, count)
template <typename T>
__global__ void weighted_rows_kernel(int projectors, int count, int m, const int* cols, const double* w,
                                     const T* a, T* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= static_cast<std::size_t>(m) * count) return;
    const std::size_t c = i % static_cast<std::size_t>(m), b = i / static_cast<std::size_t>(m);
    const T x = a[b * static_cast<std::size_t>(projectors) + static_cast<std::size_t>(cols[c])];
    if constexpr (std::is_same_v<T, double>)
        out[i] = w[b] * x;
    else
        out[i] = make_cuDoubleComplex(w[b] * x.x, w[b] * x.y);
}

// h (projectors, m) = part(x_jc y_cj + s u_jc v_cj) of x, u (projectors, m) and
// y, v (m, projectors): the imaginary part with imaginary, else the real one
__global__ void hubbard_terms_kernel(int projectors, int m, const Complex* x, const Complex* y, const Complex* u,
                                     const Complex* v, double s, bool imaginary, double* h) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    const std::size_t np = static_cast<std::size_t>(projectors);
    if (i >= np * static_cast<std::size_t>(m)) return;
    const std::size_t j = i % np, c = i / np, t = c + j * static_cast<std::size_t>(m);
    const Complex a = x[i], b = y[t], c2 = u[i], d = v[t];
    const double xr = a.x * b.x - a.y * b.y, xi = a.x * b.y + a.y * b.x;
    const double ur = c2.x * d.x - c2.y * d.y, ui = c2.x * d.y + c2.y * d.x;
    h[i] = imaginary ? xi + s * ui : xr + s * ur;
}

// the same of real matrices: h = x_jc y_cj + u_jc v_cj
__global__ void hubbard_real_terms_kernel(int projectors, int m, const double* x, const double* y, const double* u,
                                          const double* v, double* h) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    const std::size_t np = static_cast<std::size_t>(projectors);
    if (i >= np * static_cast<std::size_t>(m)) return;
    const std::size_t j = i % np, c = i / np, t = c + j * static_cast<std::size_t>(m);
    h[i] = x[i] * y[t] + u[i] * v[t];
}

// of exact exchange: out_k = scale u_p u_q of the pairs k of real boxes u,
// p = pairs[k].x and q = pairs[k].y; T float or double
template <class T>
__global__ void pair_kernel(std::size_t points, int count, const int2* pairs, const T* u, T scale, T* out) {
    const std::size_t r = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (r >= points) return;
    int q = -1;
    T uq = 0;
    for (int k = 0; k < count; ++k) {
        const int2 pair = pairs[k];
        if (pair.y != q) {  // the pairs of one q follow one another
            q = pair.y;
            uq = scale * u[static_cast<std::size_t>(q) * points + r];
        }
        out[static_cast<std::size_t>(k) * points + r] = u[static_cast<std::size_t>(pair.x) * points + r] * uq;
    }
}
// spectra times the kernel and scale
template <class T, class C>
__global__ void kernel_times_kernel(std::size_t spectrum, int count, const double* kernel, double scale, C* spectra) {
    const std::size_t g = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (g >= spectrum) return;
    const T f = static_cast<T>(kernel[g] * scale);
    for (int k = 0; k < count; ++k) {
        C& x = spectra[static_cast<std::size_t>(k) * spectrum + g];
        x.x *= f;
        x.y *= f;
    }
}
// partial sums of each block of sum_j w_j sum_q k_p(q) |s_j(q)|^2 for the six
// p, of count spectra s and the kernels k (6, spectrum)
__global__ void exchange_strain_kernel(std::size_t spectrum, int count, const Complex* spectra, const double* kernels,
                                       const double* w, double* partial) {
    double sum[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (std::size_t q = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; q < spectrum;
         q += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
        double s2 = 0.0;
        for (int j = 0; j < count; ++j) {
            const Complex c = spectra[static_cast<std::size_t>(j) * spectrum + q];
            s2 += w[j] * (c.x * c.x + c.y * c.y);
        }
        for (int p = 0; p < 6; ++p) sum[p] += kernels[static_cast<std::size_t>(p) * spectrum + q] * s2;
    }
    __shared__ double shared[6][kThreads];
    for (int p = 0; p < 6; ++p) shared[p][threadIdx.x] = sum[p];
    MDAPY_SYNC_BLOCK();
    for (int k = kThreads / 2; k > 0; k >>= 1) {
        if (static_cast<int>(threadIdx.x) < k)
            for (int p = 0; p < 6; ++p) shared[p][threadIdx.x] += shared[p][threadIdx.x + k];
        MDAPY_SYNC_BLOCK();
    }
    if (threadIdx.x == 0)
        for (int p = 0; p < 6; ++p) partial[6 * blockIdx.x + p] = shared[p][0];
}

// of the potential v_k of each pair of real boxes u what both its bands take:
// acc_q -= w_k.x u_p v_k and, of two different bands, acc_p -= w_k.y u_q v_k
template <class T>
__global__ void exchange_sum_kernel(std::size_t points, int count, const int2* pairs, const double2* w, const T* u,
                                    const T* v, double* acc) {
    const std::size_t r = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (r >= points) return;
    int q = -1;
    double uq = 0.0, sum = 0.0;
    for (int k = 0; k < count; ++k) {
        const int2 pair = pairs[k];
        if (pair.y != q) {
            if (q >= 0) acc[static_cast<std::size_t>(q) * points + r] -= sum;
            q = pair.y;
            uq = u[static_cast<std::size_t>(q) * points + r];
            sum = 0.0;
        }
        const double vk = v[static_cast<std::size_t>(k) * points + r];
        const std::size_t at = static_cast<std::size_t>(pair.x) * points + r;
        if (w[k].x != 0.0) sum += w[k].x * u[at] * vk;
        if (pair.x != q) acc[at] -= w[k].y * uq * vk;
    }
    if (q >= 0) acc[static_cast<std::size_t>(q) * points + r] -= sum;
}

// y += a x of size complex values
__global__ void add_scaled_kernel(std::size_t size, double a, const Complex* x, Complex* y) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= size) return;
    y[i].x += a * x[i].x;
    y[i].y += a * x[i].y;
}

// of exact exchange on k-points: out_j = conj(a_j) b scale of count complex boxes a and one b
__global__ void pair_complex_kernel(std::size_t points, int count, const Complex* a, const Complex* b, double scale,
                                    Complex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= points * count) return;
    const Complex x = a[i], y = b[i % points];
    out[i] = make_cuDoubleComplex(scale * (x.x * y.x + x.y * y.y), scale * (x.x * y.y - x.y * y.x));
}
// the frame of the screened kernel at q + G on a complex box
struct KernelFrame {
    double b[9];  // the reciprocal vectors, rows
    double q[3];  // Cartesian
    int n[3];
    double screening, cutoff;  // the kinetic energy of the sphere, |q + G|^2 / 2 <= cutoff
    const unsigned char* mask;  // else the points of the sphere, 1 (ExchangeAugmentation::mask)
};
// the kernel at q + G of point at, its slope dv/d|q+G|^2 and q + G
__device__ double screened_kernel(const KernelFrame& f, std::size_t at, double* slope, double* qg) {
    const int k3 = static_cast<int>(at % f.n[2]);
    const int k2 = static_cast<int>((at / f.n[2]) % f.n[1]);
    const int k1 = static_cast<int>(at / (static_cast<std::size_t>(f.n[2]) * f.n[1]));
    const int m1 = k1 <= f.n[0] / 2 ? k1 : k1 - f.n[0], m2 = k2 <= f.n[1] / 2 ? k2 : k2 - f.n[1],
              m3 = k3 <= f.n[2] / 2 ? k3 : k3 - f.n[2];
    double g2 = 0.0;
    for (int d = 0; d < 3; ++d) {
        qg[d] = f.q[d] + m1 * f.b[d] + m2 * f.b[3 + d] + m3 * f.b[6 + d];
        g2 += qg[d] * qg[d];
    }
    *slope = 0.0;
    if (f.mask != nullptr ? f.mask[at] == 0 : 0.5 * g2 > f.cutoff) return 0.0;
    const double w4 = 4.0 * f.screening * f.screening, pi = 3.14159265358979323846;
    if (g2 < 1e-12) return pi / (f.screening * f.screening);
    const double e = ::exp(-g2 / w4);
    *slope = 4.0 * pi * (e * g2 / w4 - (1.0 - e)) / (g2 * g2);
    return 4.0 * pi / g2 * (1.0 - e);
}
__global__ void kernel_q_kernel(std::size_t points, int count, KernelFrame f, double scale, Complex* boxes) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= points * count) return;
    double slope, qg[3];
    const double v = screened_kernel(f, i % points, &slope, qg) * scale;
    boxes[i].x *= v;
    boxes[i].y *= v;
}
// acc -= sum_j w_j a_j v_j of count complex boxes
__global__ void exchange_sum_complex(std::size_t points, int count, const Complex* a, const Complex* v, const double* w,
                                     Complex* acc) {
    const std::size_t r = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (r >= points) return;
    double re = 0.0, im = 0.0;
    for (int j = 0; j < count; ++j) {
        const std::size_t at = static_cast<std::size_t>(j) * points + r;
        const Complex x = a[at], y = v[at];
        re += w[j] * (x.x * y.x - x.y * y.y);
        im += w[j] * (x.x * y.y + x.y * y.x);
    }
    acc[r].x -= re;
    acc[r].y -= im;
}
// of spinors, each box two components (up, then down): out_j = sum_s conj(a_js) b_s scale of count boxes a
__global__ void pair_spinor_kernel(std::size_t points, int count, const Complex* a, const Complex* b, double scale,
                                   Complex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= points * count) return;
    const std::size_t j = i / points, r = i % points;
    const Complex x = a[2 * j * points + r], y = b[r], u = a[(2 * j + 1) * points + r], v = b[points + r];
    out[i] = make_cuDoubleComplex(scale * (x.x * y.x + x.y * y.y + u.x * v.x + u.y * v.y),
                                  scale * (x.x * y.y - x.y * y.x + u.x * v.y - u.y * v.x));
}
// of spinors, acc_s -= sum_j w_j a_js v_j of count boxes a of two components and v of one
__global__ void exchange_sum_spinor(std::size_t points, int count, const Complex* a, const Complex* v, const double* w,
                                    Complex* acc) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= 2 * points) return;
    const std::size_t s = i / points, r = i % points;
    double re = 0.0, im = 0.0;
    for (int j = 0; j < count; ++j) {
        const Complex x = a[(2 * static_cast<std::size_t>(j) + s) * points + r],
                      y = v[static_cast<std::size_t>(j) * points + r];
        re += w[j] * (x.x * y.x - x.y * y.y);
        im += w[j] * (x.x * y.y + x.y * y.x);
    }
    acc[i].x -= re;
    acc[i].y -= im;
}
// partial sums of each block of sum_j w_j |s_j(q+G)|^2 dv/d|q+G|^2 (q+G)_a (q+G)_b (xx yy zz yz xz xy)
__global__ void exchange_strain_q_kernel(std::size_t points, int count, KernelFrame f, const Complex* spectra,
                                         const double* w, double* partial) {
    double sum[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (std::size_t at = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; at < points;
         at += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
        double slope, qg[3];
        screened_kernel(f, at, &slope, qg);
        if (slope == 0.0) continue;
        double s2 = 0.0;
        for (int j = 0; j < count; ++j) {
            const Complex c = spectra[static_cast<std::size_t>(j) * points + at];
            s2 += w[j] * (c.x * c.x + c.y * c.y);
        }
        const double t = slope * s2;
        sum[0] += t * qg[0] * qg[0];
        sum[1] += t * qg[1] * qg[1];
        sum[2] += t * qg[2] * qg[2];
        sum[3] += t * qg[1] * qg[2];
        sum[4] += t * qg[0] * qg[2];
        sum[5] += t * qg[0] * qg[1];
    }
    __shared__ double shared[6][kThreads];
    for (int p = 0; p < 6; ++p) shared[p][threadIdx.x] = sum[p];
    MDAPY_SYNC_BLOCK();
    for (int k = kThreads / 2; k > 0; k >>= 1) {
        if (static_cast<int>(threadIdx.x) < k)
            for (int p = 0; p < 6; ++p) shared[p][threadIdx.x] += shared[p][threadIdx.x + k];
        MDAPY_SYNC_BLOCK();
    }
    if (threadIdx.x == 0)
        for (int p = 0; p < 6; ++p) partial[6 * blockIdx.x + p] = shared[p][0];
}

__device__ inline double block_madd(double acc, double a, double b) { return acc + a * b; }
__device__ inline float block_madd(float acc, float a, float b) { return acc + a * b; }
__device__ inline Complex block_madd(Complex acc, Complex a, Complex b) {
    return make_cuDoubleComplex(acc.x + (a.x * b.x - a.y * b.y), acc.y + (a.x * b.y + a.y * b.x));
}
__device__ inline cuComplex block_madd(cuComplex acc, cuComplex a, cuComplex b) {
    return make_cuComplex(acc.x + (a.x * b.x - a.y * b.y), acc.y + (a.x * b.y + a.y * b.x));
}

// out = m p of m (projectors, projectors) block diagonal by atoms, as D and q
// are, packed: the row r of the block of its atom, its sum over that block
// alone; p and out (projectors, count)
template <class T>
__global__ void block_times_kernel(int projectors, int count, detail::RowBlocks b, const T* m, const T* p, T* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    const std::size_t np = static_cast<std::size_t>(projectors);
    if (i >= np * static_cast<std::size_t>(count)) return;
    const std::size_t r = i % np, c = i / np;
    const int f = b.first[r], w = b.width[r];
    const T* row = m + b.offset[r] + (r - static_cast<std::size_t>(f));  // (r, j) at row + (j - f) w
    T acc{};
    for (int j = f; j < f + w; ++j) acc = block_madd(acc, row[static_cast<std::size_t>(j - f) * w], p[c * np + j]);
    out[i] = acc;
}

template <class T>
void block_times(int projectors, int count, detail::RowBlocks b, const T* m, const T* p, T* out) {
    const std::size_t total = static_cast<std::size_t>(projectors) * static_cast<std::size_t>(count);
    if (total == 0) return;
    block_times_kernel<<<blocks(total), kThreads>>>(projectors, count, b, m, p, out);
    check_cuda(cudaGetLastError(), "a block diagonal matrix on the projections");
}

// out = m p of D on spinors, m of each atom a block (2 w, 2 w) by columns, its
// (spin, row of the atom) at spin w + row, at 4 times the offset of the atom's
// block of D; p and out (2 projectors, count), the projections of each column
// up then down
template <class T>
__global__ void spinor_block_times_kernel(int projectors, int count, detail::RowBlocks b, const T* m, const T* p,
                                          T* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    const std::size_t np = static_cast<std::size_t>(projectors), two = 2 * np;
    if (i >= two * static_cast<std::size_t>(count)) return;
    const std::size_t row = i % two, c = i / two, s = row / np, r = row % np;
    const int f = b.first[r], w = b.width[r];
    const std::size_t w2 = 2 * static_cast<std::size_t>(w);
    const T* line = m + 4 * b.offset[r] + s * static_cast<std::size_t>(w) + (r - static_cast<std::size_t>(f));
    const T* column = p + c * two;
    T acc{};
    for (int t = 0; t < 2; ++t)
        for (int j = f; j < f + w; ++j)
            acc = block_madd(acc, line[(static_cast<std::size_t>(t) * w + static_cast<std::size_t>(j - f)) * w2],
                             column[static_cast<std::size_t>(t) * np + j]);
    out[i] = acc;
}

template <class T>
void spinor_block_times(int projectors, int count, detail::RowBlocks b, const T* m, const T* p, T* out) {
    const std::size_t total = 2 * static_cast<std::size_t>(projectors) * static_cast<std::size_t>(count);
    if (total == 0) return;
    spinor_block_times_kernel<<<blocks(total), kThreads>>>(projectors, count, b, m, p, out);
    check_cuda(cudaGetLastError(), "D on spinors on the projections");
}

__device__ inline double real_product(const Complex& a, const Complex& b) { return a.x * b.x + a.y * b.y; }
__device__ inline double real_product(double a, double b) { return a * b; }

// out += scale i q_d in, of count bands of n
__global__ void add_iq_kernel(std::size_t n, int count, int d, const double* q, double scale, const Complex* in,
                              Complex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n * count) return;
    const double x = scale * q[3 * (i % n) + static_cast<std::size_t>(d)];
    out[i].x -= x * in[i].y;
    out[i].y += x * in[i].x;
}

// likewise in single precision
__global__ void add_iq_single_kernel(std::size_t n, int count, int d, const double* q, float scale,
                                     const cuComplex* in, cuComplex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n * count) return;
    const float x = scale * static_cast<float>(q[3 * (i % n) + static_cast<std::size_t>(d)]);
    out[i].x -= x * in[i].y;
    out[i].y += x * in[i].x;
}

// the six sums over the grid of V sum_b w_b Re(conj(a_b) c_b) of the
// components of the gradients of count bands, a, c in xx yy zz yz xz xy,
// complex boxes (three of points for each band, the components in turn) or
// real ones, partial sums of each block
template <class T>
__global__ void meta_strain_kernel(std::size_t points, int count, const T* boxes, const double* w, const double* v,
                                   double* partial) {
    double sum[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    const int pa[6] = {0, 1, 2, 1, 0, 0}, pb[6] = {0, 1, 2, 2, 2, 1};
    for (std::size_t r = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; r < points;
         r += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
        const double vr = v[r];
        for (int b = 0; b < count; ++b) {
            const T* g = boxes + 3 * points * static_cast<std::size_t>(b);
            for (int p = 0; p < 6; ++p) sum[p] += vr * w[b] * real_product(g[pa[p] * points + r], g[pb[p] * points + r]);
        }
    }
    __shared__ double shared[6][kThreads];
    for (int p = 0; p < 6; ++p) shared[p][threadIdx.x] = sum[p];
    MDAPY_SYNC_BLOCK();
    for (int k = kThreads / 2; k > 0; k >>= 1) {
        if (static_cast<int>(threadIdx.x) < k)
            for (int p = 0; p < 6; ++p) shared[p][threadIdx.x] += shared[p][threadIdx.x + k];
        MDAPY_SYNC_BLOCK();
    }
    if (threadIdx.x == 0)
        for (int p = 0; p < 6; ++p) partial[6 * blockIdx.x + p] = shared[p][0];
}

// s_j = sum_b w_b a_jb c_jb, real (projectors, count)
__global__ void real_sums_kernel(int projectors, int count, const double* w, const double* a, const double* c,
                                 double* s) {
    const int j = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (j >= projectors) return;
    double sum = 0.0;
    for (int b = 0; b < count; ++b) {
        const std::size_t i = static_cast<std::size_t>(b) * projectors + j;
        sum += w[b] * a[i] * c[i];
    }
    s[j] = sum;
}

// dp[:, b] -= e_b qp[:, b], real
__global__ void shift_real_kernel(int projectors, int count, const double* e, const double* qp, double* dp) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= static_cast<std::size_t>(projectors) * count) return;
    dp[i] -= e[i / static_cast<std::size_t>(projectors)] * qp[i];
}

}  // namespace

Hamiltonian::Hamiltonian(const Lattice& lattice, const Int3& grid, double cutoff,
                         std::vector<SpeciesProjectors> species, std::vector<Atom> atoms, const Lattice* basis,
                         Kernels kernels)
    : lattice_(lattice),
      has_basis_(basis != nullptr),
      basis_(basis != nullptr ? *basis : lattice),
      grid_(grid),
      cutoff_(cutoff),
      species_(std::move(species)),
      atoms_(std::move(atoms)),
      fft_(grid, kernels),
      blas_(kernels) {
    // the tables of every species, one after the other
    std::vector<double> all;
    for (const auto& s : species_) {
        if (s.angular.size() * static_cast<std::size_t>(s.points) != s.tables.size() ||
            s.dij.size() != s.angular.size() * s.angular.size())
            throw std::invalid_argument("the tables, angular momenta and D of a species disagree");
        for (const int l : s.angular)
            if (l < 0 || l > 3) throw std::invalid_argument("projectors of l from 0 to 3 only");
        if (!s.angular.empty() && s.points < 4)
            throw std::invalid_argument("a table needs four points or more");
        all.insert(all.end(), s.tables.begin(), s.tables.end());
    }
    tables_.upload(all.data(), all.size());
    // the pseudo-orbitals, likewise
    std::vector<double> orbitals;
    for (const auto& s : species_) {
        if (s.orbital_angular.size() * static_cast<std::size_t>(s.points) != s.orbital_tables.size())
            throw std::invalid_argument("the tables and angular momenta of the orbitals of a species disagree");
        for (const int l : s.orbital_angular)
            if (l < 0 || l > 3) throw std::invalid_argument("orbitals of l from 0 to 3 only");
        orbitals.insert(orbitals.end(), s.orbital_tables.begin(), s.orbital_tables.end());
    }
    orbital_tables_.upload(orbitals.data(), orbitals.size());
    for (const Atom& a : atoms_)
        if (a.species >= 0 && a.species < static_cast<int>(species_.size()))
            for (const int l : species_[static_cast<std::size_t>(a.species)].orbital_angular) atomic_ += 2 * l + 1;
    // the projectors of every atom and D, block diagonal
    for (const Atom& a : atoms_) {
        if (a.species < 0 || a.species >= static_cast<int>(species_.size()))
            throw std::invalid_argument("an atom of a species not given");
        for (const int l : species_[static_cast<std::size_t>(a.species)].angular) projectors_ += 2 * l + 1;
    }
    // the blocks of the atoms, (first, width), and where each starts packed
    std::vector<std::size_t> offsets;
    {
        int start = 0;
        for (const Atom& a : atoms_) {
            int width = 0;
            for (const int l : species_[static_cast<std::size_t>(a.species)].angular) width += 2 * l + 1;
            blocks_.push_back(start);
            blocks_.push_back(width);
            offsets.push_back(packed_);
            packed_ += static_cast<std::size_t>(width) * static_cast<std::size_t>(width);
            start += width;
        }
    }
    std::vector<Complex> d(packed_, make_cuDoubleComplex(0.0, 0.0));
    for (std::size_t a = 0; a < atoms_.size(); ++a) {
        const auto& s = species_[static_cast<std::size_t>(atoms_[a].species)];
        const int count = static_cast<int>(s.angular.size());
        const std::size_t width = static_cast<std::size_t>(blocks_[2 * a + 1]);
        std::vector<int> first(static_cast<std::size_t>(count));  // of each projector function, in the block
        for (int p = 0, at = 0; p < count; ++p) {
            first[static_cast<std::size_t>(p)] = at;
            at += 2 * s.angular[static_cast<std::size_t>(p)] + 1;
        }
        for (int p = 0; p < count; ++p)
            for (int q = 0; q < count; ++q) {
                const int l = s.angular[static_cast<std::size_t>(p)];
                if (l != s.angular[static_cast<std::size_t>(q)]) continue;
                const double value = s.dij[static_cast<std::size_t>(p * count + q)];
                for (int m = 0; m < 2 * l + 1; ++m) {
                    const std::size_t row = static_cast<std::size_t>(first[static_cast<std::size_t>(p)] + m);
                    const std::size_t column = static_cast<std::size_t>(first[static_cast<std::size_t>(q)] + m);
                    d[offsets[a] + column * width + row] = make_cuDoubleComplex(value, 0.0);
                }
            }
    }
    dmatrix_.upload(d.data(), d.size());
    const auto dr = real_parts(d);
    dreal_.upload(dr.data(), dr.size());
    blocks_device_.upload(blocks_.data(), blocks_.size());
    {  // of each row of D and q, the block of its atom
        std::vector<int> first(static_cast<std::size_t>(projectors_)), width(first.size());
        std::vector<std::size_t> offset(first.size());
        for (std::size_t a = 0; 2 * a < blocks_.size(); ++a)
            for (int j = blocks_[2 * a]; j < blocks_[2 * a] + blocks_[2 * a + 1]; ++j) {
                first[static_cast<std::size_t>(j)] = blocks_[2 * a];
                width[static_cast<std::size_t>(j)] = blocks_[2 * a + 1];
                offset[static_cast<std::size_t>(j)] = offsets[a];
            }
        row_first_.upload(first.data(), first.size());
        row_width_.upload(width.data(), width.size());
        row_offset_.upload(offset.data(), offset.size());
    }
    for (const auto& s : species_) has_spin_orbit_ = has_spin_orbit_ || !s.spin_orbit.empty();
    if (has_spin_orbit_) {
        // D on spinors: of each atom the block of its species, or D alike on
        // both spins
        std::vector<Complex> so(4 * packed_, make_cuDoubleComplex(0.0, 0.0));
        for (std::size_t a = 0; a < atoms_.size(); ++a) {
            const auto& s = species_[static_cast<std::size_t>(atoms_[a].species)];
            const std::size_t width = static_cast<std::size_t>(blocks_[2 * a + 1]), two = 2 * width;
            if (!s.spin_orbit.empty() && s.spin_orbit.size() != 8 * width * width)
                throw std::invalid_argument("D on spinors of a species is (2 w, 2 w) complex");
            Complex* block = so.data() + 4 * offsets[a];
            for (std::size_t sr = 0; sr < 2; ++sr)
                for (std::size_t sc = 0; sc < 2; ++sc)
                    for (std::size_t i = 0; i < width; ++i)
                        for (std::size_t j = 0; j < width; ++j) {
                            const std::size_t r = sr * width + i, c = sc * width + j;
                            Complex v = make_cuDoubleComplex(0.0, 0.0);
                            if (!s.spin_orbit.empty())
                                v = make_cuDoubleComplex(s.spin_orbit[2 * (c * two + r)],
                                                         s.spin_orbit[2 * (c * two + r) + 1]);
                            else if (sr == sc)
                                v = d[offsets[a] + j * width + i];
                            block[c * two + r] = v;
                        }
        }
        spin_orbit_.upload(so.data(), so.size());
        spin_blocks_ = true;
        spin_bare_ = so;
        // F of each atom, the identity of a species without one
        std::vector<Complex> f(4 * packed_, make_cuDoubleComplex(0.0, 0.0));
        for (std::size_t a = 0; a < atoms_.size(); ++a) {
            const auto& s = species_[static_cast<std::size_t>(atoms_[a].species)];
            const std::size_t width = static_cast<std::size_t>(blocks_[2 * a + 1]), two = 2 * width;
            if (!s.spin_angle.empty() && s.spin_angle.size() != 8 * width * width)
                throw std::invalid_argument("F of a species is (2 w, 2 w) complex");
            Complex* block = f.data() + 4 * offsets[a];
            for (std::size_t c = 0; c < two; ++c)
                for (std::size_t r = 0; r < two; ++r)
                    block[c * two + r] = s.spin_angle.empty()
                                             ? make_cuDoubleComplex(r == c ? 1.0 : 0.0, 0.0)
                                             : make_cuDoubleComplex(s.spin_angle[2 * (c * two + r)],
                                                                    s.spin_angle[2 * (c * two + r) + 1]);
        }
        spin_angle_host_ = f;
        spin_angle_.upload(f.data(), f.size());
    }
}

namespace {
// out = F M F of one atom's blocks (two, two) by columns, complex; F
// Hermitian and block diagonal by projector, so that the products go over
// its non-zero entries alone
void add_sandwich(std::size_t two, const Complex* f, const Complex* m, Complex* out) {
    std::vector<std::complex<double>> fm(two * two, 0.0);  // F M by columns
    for (std::size_t c = 0; c < two; ++c)
        for (std::size_t k = 0; k < two; ++k) {
            const Complex mk = m[c * two + k];
            if (mk.x == 0.0 && mk.y == 0.0) continue;
            const std::complex<double> v(mk.x, mk.y);
            for (std::size_t r = 0; r < two; ++r) {
                const Complex fr = f[k * two + r];
                if (fr.x != 0.0 || fr.y != 0.0) fm[c * two + r] += std::complex<double>(fr.x, fr.y) * v;
            }
        }
    for (std::size_t c = 0; c < two; ++c)
        for (std::size_t k = 0; k < two; ++k) {
            const Complex fk = f[c * two + k];
            if (fk.x == 0.0 && fk.y == 0.0) continue;
            const std::complex<double> v(fk.x, fk.y);
            for (std::size_t r = 0; r < two; ++r) {
                const std::complex<double> x = fm[k * two + r] * v;
                out[c * two + r].x += x.real();
                out[c * two + r].y += x.imag();
            }
        }
}
}  // namespace

void Hamiltonian::strengths_times(const Complex* p, int count, Complex* dp) {
    if (component_columns_ && spin_blocks_) {  // each band's pair of columns, up then down, as one of 2 P
        if (count % 2 != 0) throw std::logic_error("the columns of spinors come in pairs");
        spinor_block_times(projectors_, count / 2, row_blocks(), spin_orbit_.data(), p, dp);
        return;
    }
    block_times(projectors_, count, row_blocks(), dmatrix_.data(), p, dp);
}

void Hamiltonian::overlaps_times(const Complex* p, int count, Complex* qp) {
    if (component_columns_ && spin_overlaps_) {  // as strengths_times
        if (count % 2 != 0) throw std::logic_error("the columns of spinors come in pairs");
        spinor_block_times(projectors_, count / 2, row_blocks(), spin_overlap_.data(), p, qp);
        return;
    }
    block_times(projectors_, count, row_blocks(), qmatrix_.data(), p, qp);
}

Hamiltonian::~Hamiltonian() = default;

void Hamiltonian::set_k(const Vec3& k) {
    MDAPY_SPAN("set_k");
    if (gamma_mode_ && (k[0] != 0.0 || k[1] != 0.0 || k[2] != 0.0))
        throw std::invalid_argument("real bands are those of Gamma only");
    // the k-point it holds already: nothing to make again (a run at Gamma, or
    // of one k-point, sets it twice a step)
    if (k_set_ && k == k_) return;
    k_set_ = false;
    gamma_ = gamma_mode_;
    single_stale_ = true;
    // made once for each k-point: its plane waves sorted on the host took
    // milliseconds, at each of the k-points of each step
    const Sphere* known = nullptr;
    for (const auto& [at, s] : spheres_)
        if (at == k) {
            known = &s;
            break;
        }
    if (known == nullptr) {
        spheres_.emplace_back(k, spiral_ ? spiral_sphere(k)
                                         : make_sphere(lattice_, has_basis_ ? &basis_ : nullptr, k, cutoff_, grid_,
                                                       gamma_));
        known = &spheres_.back().second;
    }
    sphere_ = *known;
    const std::size_t n = sphere_.size();
    window_ = 0;
    for (const auto& m : sphere_.miller) window_ = std::max(window_, std::abs(m[0]));
    // of a spiral, the kinetic energy of each component, and the largest of
    // the rows within the cutoff, which the tables must reach
    double reached = n > 0 ? *std::max_element(sphere_.kinetic.begin(), sphere_.kinetic.end()) : 0.0;
    if (spiral_) {
        if (split()) throw std::invalid_argument("a spin spiral needs whole bands, not a band group");
        std::vector<double> kinetic(2 * n), mask(2 * n), down(3 * n);
        const Lattice& select = has_basis_ ? basis_ : lattice_;
        reached = 0.0;
        for (std::size_t c = 0; c < 2; ++c) {
            const double sign = c == 0 ? -0.5 : 0.5;
            const Vec3 kc{k[0] + sign * spiral_q_[0], k[1] + sign * spiral_q_[1], k[2] + sign * spiral_q_[2]};
            for (std::size_t g = 0; g < n; ++g) {
                const Vec3 x = lattice_.cartesian(kc, sphere_.miller[g]);
                const Vec3 y = select.cartesian(spiral_centred_ ? k : kc, sphere_.miller[g]);
                const double t = 0.5 * (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
                const bool within = 0.5 * (y[0] * y[0] + y[1] * y[1] + y[2] * y[2]) <= cutoff_;
                kinetic[c * n + g] = t;
                mask[c * n + g] = within ? 1.0 : 0.0;
                if (within) reached = std::max(reached, t);
                if (c == 1)
                    for (std::size_t d = 0; d < 3; ++d) down[3 * g + d] = x[d];
            }
        }
        kinetic_.assign(kinetic.data(), 2 * n);
        mask_.assign(mask.data(), 2 * n);
        q_down_.assign(down.data(), down.size());
    } else {
        kinetic_.assign(sphere_.kinetic.data(), n);
    }
    box_.assign(sphere_.box.data(), n);
    if (gamma_) partner_.assign(sphere_.partner.data(), n);
    if (split()) {  // the rows of this process of the plane waves
        if (n < static_cast<std::size_t>(group_->size()))
            throw std::invalid_argument("fewer plane waves than processes in the band group");
        part_first_ = group_->first(n);
        part_rows_ = group_->rows(n);
    }
    const std::size_t held = part_rows();
    beta_.reserve(held * static_cast<std::size_t>(projectors_));
    // the Cartesian k+G of the plane waves
    std::vector<double> q(3 * n);
    for (std::size_t g = 0; g < n; ++g)
        for (int d = 0; d < 3; ++d) {
            double x = 0.0;
            for (int j = 0; j < 3; ++j)
                x += (k[static_cast<std::size_t>(j)] + sphere_.miller[g][static_cast<std::size_t>(j)]) *
                     lattice_.b[static_cast<std::size_t>(j)][static_cast<std::size_t>(d)];
            q[3 * g + static_cast<std::size_t>(d)] = x;
        }
    if (spiral_) {  // that of the spin up, k - q/2 + G
        for (std::size_t g = 0; g < n; ++g) {
            const Vec3 x = lattice_.cartesian(Vec3{k[0] - 0.5 * spiral_q_[0], k[1] - 0.5 * spiral_q_[1],
                                                   k[2] - 0.5 * spiral_q_[2]},
                                              sphere_.miller[g]);
            for (std::size_t d = 0; d < 3; ++d) q[3 * g + d] = x[d];
        }
    }
    const Vec3& field = vector_potential_;
    const bool in_field = field != Vec3{};
    if (in_field) {
        if (spiral_ || gamma_ || spinor_) throw std::logic_error("a vector potential on complex bands of one component");
        std::vector<double> kinetic(n);
        for (std::size_t g = 0; g < n; ++g) {
            double* x = q.data() + 3 * g;
            for (std::size_t d = 0; d < 3; ++d) x[d] += field[d];
            kinetic[g] = 0.5 * (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
        }
        kinetic_.assign(kinetic.data(), n);
    }
    q_.assign(q.data(), q.size());
    std::vector<int> miller(3 * n);
    for (std::size_t g = 0; g < n; ++g)
        for (int i = 0; i < 3; ++i) miller[3 * g + i] = sphere_.miller[g][i];
    DeviceArray<int>& m = miller_;
    m.assign(miller.data(), miller.size());
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j)
            reciprocal_.b[3 * i + j] = lattice_.b[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
        reciprocal_.k[i] = k[static_cast<std::size_t>(i)];
    }
    if (!species_.empty()) {
        reciprocal_.dq = species_.front().dq;
        reciprocal_.points = species_.front().points;
    }
    if (projectors_ == 0 || n == 0) {
        k_ = k;
        k_set_ = true;
        return;
    }
    std::vector<Column> columns;
    std::vector<std::int64_t> starts;  // of the tables of each species
    std::int64_t offset = 0;
    for (const auto& s : species_) {
        starts.push_back(offset);
        offset += static_cast<std::int64_t>(s.tables.size());
    }
    for (const Atom& a : atoms_) {
        const auto& s = species_[static_cast<std::size_t>(a.species)];
        for (std::size_t p = 0; p < s.angular.size(); ++p) {
            const int l = s.angular[p];
            for (int mm = -l; mm <= l; ++mm)
                columns.push_back({starts[static_cast<std::size_t>(a.species)] +
                                       static_cast<std::int64_t>(p) * s.points,
                                   l, mm, {a.position[0], a.position[1], a.position[2]}});
        }
    }
    if (!velocities_.empty()) {
        std::size_t c = 0;
        double fastest = 0.0;
        for (std::size_t i = 0; i < atoms_.size(); ++i) {
            const Vec3& v = velocities_[i];
            fastest = std::max(fastest, std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]));
            for (const int l : species_[static_cast<std::size_t>(atoms_[i].species)].angular)
                for (int mm = -l; mm <= l; ++mm, ++c)
                    for (std::size_t d = 0; d < 3; ++d) columns[c].velocity[d] = v[d];
        }
        const double most = std::sqrt(2.0 * reached) + fastest;
        reached = 0.5 * most * most;
    }
    if (in_field) {
        for (Column& c : columns)
            for (std::size_t d = 0; d < 3; ++d) c.velocity[d] -= field[d];
        const double most = std::sqrt(2.0 * reached) +
                            std::sqrt(field[0] * field[0] + field[1] * field[1] + field[2] * field[2]);
        reached = 0.5 * most * most;
    }
    DeviceArray<Column>& cols = columns_;
    cols.assign(columns.data(), columns.size());
    Reciprocal rc{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) rc.b[3 * i + j] = lattice_.b[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
        rc.k[i] = k[static_cast<std::size_t>(i)];
    }
    // every species shares dq and the number of points of its tables
    rc.dq = species_.front().dq;
    rc.points = species_.front().points;
    for (const auto& s : species_)
        if (s.dq != rc.dq || (!s.angular.empty() && s.points != rc.points))
            throw std::invalid_argument("every species needs tables of the same steps and points");
    // the tables reach every |k+G| of the sphere
    const double reach = (rc.points - 4) * rc.dq;
    if (!(std::sqrt(2.0 * reached) <= reach))
        throw std::invalid_argument("the tables of the projectors stop short of the sphere");
    if (spiral_) {  // those of each component at its wave vectors, zero beyond its cutoff
        Reciprocal up = rc, down = rc;
        for (int i = 0; i < 3; ++i) {
            up.k[i] = k[static_cast<std::size_t>(i)] - 0.5 * spiral_q_[static_cast<std::size_t>(i)];
            down.k[i] = k[static_cast<std::size_t>(i)] + 0.5 * spiral_q_[static_cast<std::size_t>(i)];
        }
        beta_down_.reserve(n * static_cast<std::size_t>(projectors_));
        const int nc = static_cast<int>(columns.size());
        projector_kernel<<<blocks(n * columns.size()), kThreads>>>(n, nc, m.data(), up, cols.data(), tables_.data(),
                                                                   beta_.data());
        projector_kernel<<<blocks(n * columns.size()), kThreads>>>(n, nc, m.data(), down, cols.data(),
                                                                   tables_.data(), beta_down_.data());
        mask_kernel<<<blocks(n * columns.size()), kThreads>>>(n, nc, mask_.data(), beta_.data());
        mask_kernel<<<blocks(n * columns.size()), kThreads>>>(n, nc, mask_.data() + n, beta_down_.data());
    } else {
        projector_kernel<<<blocks(held * columns.size()), kThreads>>>(held, static_cast<int>(columns.size()),
                                                                      m.data() + 3 * part_first(), rc, cols.data(),
                                                                      tables_.data(), beta_.data());
    }
    check_cuda(cudaGetLastError(), "the projectors");
    if (hubbard_overlap()) {
        if (spiral_) throw std::invalid_argument("DFT+U is not of a spin spiral");
        make_hubbard_overlap();
    }
    reciprocal_ = rc;
    k_ = k;
    k_set_ = true;
}

Sphere Hamiltonian::spiral_sphere(const Vec3& k) const {
    // the plane waves within the cutoff of k - q/2 or of k + q/2, of the cell
    // that chooses them: those of the sphere of k widened by |q| / 2
    if (spiral_centred_) return make_sphere(lattice_, has_basis_ ? &basis_ : nullptr, k, cutoff_, grid_, false);
    const Lattice& select = has_basis_ ? basis_ : lattice_;
    const Vec3 half = select.cartesian(Vec3{0.5 * spiral_q_[0], 0.5 * spiral_q_[1], 0.5 * spiral_q_[2]}, Int3{0, 0, 0});
    const double reach = std::sqrt(2.0 * cutoff_) + std::sqrt(half[0] * half[0] + half[1] * half[1] + half[2] * half[2]);
    const Sphere wide = make_sphere(lattice_, has_basis_ ? &basis_ : nullptr, k, 0.5 * reach * reach, grid_, false);
    Sphere s;
    for (std::size_t g = 0; g < wide.size(); ++g) {
        bool within = false;
        for (const double sign : {-0.5, 0.5}) {
            const Vec3 y = select.cartesian(
                Vec3{k[0] + sign * spiral_q_[0], k[1] + sign * spiral_q_[1], k[2] + sign * spiral_q_[2]},
                wide.miller[g]);
            within = within || 0.5 * (y[0] * y[0] + y[1] * y[1] + y[2] * y[2]) <= cutoff_;
        }
        if (!within) continue;
        s.miller.push_back(wide.miller[g]);
        s.kinetic.push_back(wide.kinetic[g]);
        s.box.push_back(wide.box[g]);
    }
    return s;
}

void Hamiltonian::set_spiral(const Vec3& q, bool centred) {
    const bool on = q[0] != 0.0 || q[1] != 0.0 || q[2] != 0.0;
    if (on && !spinor_) throw std::invalid_argument("a spin spiral is of spinors");
    if (on && (gamma_mode_ || has_spin_orbit_))
        throw std::invalid_argument("a spin spiral is neither of Gamma alone nor with spin-orbit coupling");
    if (on && split()) throw std::invalid_argument("a spin spiral needs whole bands of each k-point");
    centred = centred && on;
    if (on != spiral_ || q != spiral_q_ || centred != spiral_centred_) {  // the spheres kept are of another spiral
        spheres_.clear();
        k_set_ = false;
        single_stale_ = true;
    }
    spiral_ = on;
    spiral_q_ = on ? q : Vec3{};
    spiral_centred_ = centred;
}

void Hamiltonian::atomic(Complex* out) const {
    MDAPY_SPAN("atomic");
    if (sphere_.size() == 0) return;
    atomic_of(reciprocal_, *std::max_element(sphere_.kinetic.begin(), sphere_.kinetic.end()), out);
}

void Hamiltonian::atomic(Complex* out, int component) const {
    MDAPY_SPAN("atomic");
    if (!spiral_) {
        atomic(out);
        return;
    }
    if (component != 0 && component != 1) throw std::invalid_argument("component 0 (up) or 1 (down)");
    const std::size_t n = sphere_.size();
    if (atomic_ == 0 || n == 0) return;
    Reciprocal rc = reciprocal_;
    const double sign = component == 0 ? -0.5 : 0.5;
    for (int i = 0; i < 3; ++i)
        rc.k[i] = k_[static_cast<std::size_t>(i)] + sign * spiral_q_[static_cast<std::size_t>(i)];
    // the tables reach the rows within the cutoff; those beyond are zeroed
    std::vector<double> kinetic(n), mask(n);
    const std::size_t at = static_cast<std::size_t>(component) * n;
    check_cuda(cudaMemcpy(kinetic.data(), kinetic_.data() + at, n * sizeof(double), cudaMemcpyDeviceToHost),
               "cudaMemcpy");
    check_cuda(cudaMemcpy(mask.data(), mask_.data() + at, n * sizeof(double), cudaMemcpyDeviceToHost), "cudaMemcpy");
    double reached = 0.0;
    for (std::size_t g = 0; g < n; ++g)
        if (mask[g] > 0.0) reached = std::max(reached, kinetic[g]);
    atomic_of(rc, reached, out);
    mask_kernel<<<blocks(n * static_cast<std::size_t>(atomic_)), kThreads>>>(
        n, atomic_, mask_.data() + static_cast<std::size_t>(component) * n, out);
    check_cuda(cudaGetLastError(), "the atomic orbitals of a component");
}

void Hamiltonian::atomic_of(const Reciprocal& rc, double kinetic, Complex* out) const {
    const std::size_t n = sphere_.size();
    if (atomic_ == 0 || n == 0) return;
    std::vector<Column> columns;
    std::vector<std::int64_t> starts;
    std::int64_t offset = 0;
    for (const auto& s : species_) {
        starts.push_back(offset);
        offset += static_cast<std::int64_t>(s.orbital_tables.size());
    }
    for (const Atom& a : atoms_) {
        const auto& s = species_[static_cast<std::size_t>(a.species)];
        for (std::size_t o = 0; o < s.orbital_angular.size(); ++o) {
            const int l = s.orbital_angular[o];
            for (int mm = -l; mm <= l; ++mm)
                columns.push_back({starts[static_cast<std::size_t>(a.species)] + static_cast<std::int64_t>(o) * s.points,
                                   l, mm, {a.position[0], a.position[1], a.position[2]}});
        }
    }
    const double reach = (rc.points - 4) * rc.dq;
    if (!(std::sqrt(2.0 * kinetic) <= reach))
        throw std::invalid_argument("the tables of the orbitals stop short of the sphere");
    DeviceArray<Column> cols;
    cols.assign(columns.data(), columns.size());
    const std::size_t rows = part_rows();  // of a band group, those of this process
    projector_kernel<<<blocks(rows * columns.size()), kThreads>>>(rows, static_cast<int>(columns.size()),
                                                                 miller_.data() + 3 * part_first(), rc,
                                                                 cols.data(), orbital_tables_.data(), out);
    check_cuda(cudaGetLastError(), "the atomic orbitals");
}

void Hamiltonian::set_spinor(bool on) {
    if (on && gamma_mode_) throw std::invalid_argument("spinors are not real: not at Gamma alone");
    if (on != spinor_) potential_.resize(0);  // of the other kind
    spinor_ = on;
}

void Hamiltonian::move_atoms(const std::vector<Vec3>& positions) {
    if (positions.size() != atoms_.size()) throw std::invalid_argument("a position for every atom");
    for (std::size_t i = 0; i < atoms_.size(); ++i) atoms_[i].position = positions[i];
    k_set_ = false;
}

void Hamiltonian::set_velocities(const std::vector<Vec3>& velocities) {
    if (velocities.size() != atoms_.size()) throw std::invalid_argument("a velocity for every atom");
    velocities_ = velocities;
    k_set_ = false;
}

void Hamiltonian::set_vector_potential(const Vec3& a) {
    if (a == vector_potential_) return;
    vector_potential_ = a;
    k_set_ = false;
}

void Hamiltonian::set_potential(const double* potential) {
    MDAPY_SPAN("set_potential");
    single_stale_ = true;
    const std::size_t points = fft_.points();
    potential_.resize(spinor_ ? 4 * points : points);
    check_cuda(cudaMemcpy(potential_.data(), potential, potential_.size() * sizeof(double),
                          cudaMemcpyDeviceToDevice),
               "cudaMemcpy of the potential");
    const unsigned grid = std::min<unsigned>(blocks(points), 1024u);
    DeviceArray<double>& total = total_;
    total.reserve(static_cast<std::size_t>(grid) + 1);
    sum_kernel<<<grid, kThreads>>>(points, potential_.data(), total.data());
    check_cuda(cudaGetLastError(), "the mean potential");
    ordered_sums<1>(static_cast<int>(grid), total.data(), &mean_potential_);
    mean_potential_ /= static_cast<double>(points);
}

void Hamiltonian::add_density(const Complex* psi, int count, const double* weights, double* rho) {
    MDAPY_SPAN("add_density");
    const std::size_t n = sphere_.size(), points = fft_.points();
    if (n == 0 || count == 0) return;
    if (spinor_) {  // two boxes a band
        const int step = std::max(1, std::min(batch() / 2, count));
        boxes_.reserve(2 * points * static_cast<std::size_t>(step));
        weights_.assign(weights, static_cast<std::size_t>(count));
        const int window = fft_.window_of(window_);
        for (int first = 0; first < count; first += step) {
            const int m = std::min(step, count - first);
            scatter_window(psi + 2 * n * static_cast<std::size_t>(first), n, box_.data(), nullptr, 2 * m,
                           boxes_.data(), fft_.grid(), window);
            fft_.to_real(boxes_.data(), 2 * m, window);
            density_spinor_kernel<<<blocks(points), kThreads>>>(points, m, boxes_.data(), weights_.data() + first,
                                                                1.0 / lattice_.volume, rho);
            check_cuda(cudaGetLastError(), "the density of the spinors");
        }
        return;
    }
    const int step = std::min(batch(), count);
    boxes_.reserve(points * static_cast<std::size_t>(step));
    weights_.assign(weights, static_cast<std::size_t>(count));
    if (gamma_) {  // real bands: rho += w psi(r)^2
        const int window = fft_.window_of(window_);
        values_.reserve(points * static_cast<std::size_t>(step));
        for (int first = 0; first < count; first += step) {
            const int m = std::min(step, count - first);
            scatter_window(psi + n * static_cast<std::size_t>(first), n, box_.data(), partner_.data(), m,
                           boxes_.data(), spectrum_grid(), window);
            fft_.to_real(boxes_.data(), values_.data(), m, window);
            density_real_kernel<<<blocks(points), kThreads>>>(points, m, values_.data(), weights_.data() + first,
                                                              1.0 / lattice_.volume, rho);
            check_cuda(cudaGetLastError(), "the density of the bands");
        }
        return;
    }
    const int window = fft_.window_of(window_);
    for (int first = 0; first < count; first += step) {
        const int m = std::min(step, count - first);
        scatter_window(psi + n * static_cast<std::size_t>(first), n, box_.data(), nullptr, m, boxes_.data(), fft_.grid(),
                       window);
        fft_.to_real(boxes_.data(), m, window);
        density_kernel<<<blocks(points), kThreads>>>(points, m, boxes_.data(), weights_.data() + first,
                                                     1.0 / lattice_.volume, rho);
        check_cuda(cudaGetLastError(), "the density of the bands");
    }
}

namespace {
// the components of count spinors as 2 count bands of n: the weights (and
// eigenvalues) of each band on both, and the spinor mode off while the
// collinear code runs on them
struct AsColumns {
    bool& spinor;
    bool& components;
    std::vector<double> weights, eigenvalues;
    AsColumns(bool& on, bool& pairs, int count, const double* w, const double* e) : spinor(on), components(pairs) {
        spinor = false;
        components = true;
        weights.resize(2 * static_cast<std::size_t>(count));
        if (e != nullptr) eigenvalues.resize(weights.size());
        for (int b = 0; b < count; ++b) {
            const std::size_t i = static_cast<std::size_t>(b);
            weights[2 * i] = weights[2 * i + 1] = w[i];
            if (e != nullptr) eigenvalues[2 * i] = eigenvalues[2 * i + 1] = e[i];
        }
    }
    ~AsColumns() {
        spinor = true;
        components = false;
    }
    AsColumns(const AsColumns&) = delete;
    AsColumns& operator=(const AsColumns&) = delete;
    const double* e() const { return eigenvalues.empty() ? nullptr : eigenvalues.data(); }
};
}  // namespace

void Hamiltonian::add_exchange_strengths(int count, Complex* dp) {
    // of a hybrid with augmentation, the strengths of its exchange on these
    // bands, those of the slot in use: H holds -fraction beta d
    if (exchange_count_ == 0 || exchange_slot_ < 0) return;
    const auto& d = slot_strengths_[static_cast<std::size_t>(exchange_slot_)];
    const std::size_t size = static_cast<std::size_t>(projectors_) * static_cast<std::size_t>(count);
    if (d.size() == 0) return;
    if (d.size() != size) throw std::invalid_argument("the forces and stress of the bands whose exchange was made");
    add_scaled_kernel<<<blocks(size), kThreads>>>(size, -exchange_fraction_, d.data(), dp);
    check_cuda(cudaGetLastError(), "the strengths of the exchange");
}

void Hamiltonian::mask(Complex* x, int count) const {
    if (!spiral_ || count <= 0) return;
    const std::size_t rows = 2 * sphere_.size();
    mask_kernel<<<blocks(rows * static_cast<std::size_t>(count)), kThreads>>>(rows, count, mask_.data(), x);
    check_cuda(cudaGetLastError(), "the rows of a spiral beyond the cutoff");
}

template <class F>
void Hamiltonian::each_component(const Complex* psi, int count, F&& f) {
    const std::size_t n = sphere_.size();
    DeviceArray<Complex> part(n * static_cast<std::size_t>(count));
    const Reciprocal saved = reciprocal_;
    for (int c = 0; c < 2; ++c) {
        if (n > 0 && count > 0)
            check_cuda(cudaMemcpy2D(part.data(), n * sizeof(Complex), psi + static_cast<std::size_t>(c) * n,
                                    2 * n * sizeof(Complex), n * sizeof(Complex), static_cast<std::size_t>(count),
                                    cudaMemcpyDeviceToDevice),
                       "cudaMemcpy2D");
        // the members of the component, and back
        auto swap = [&] {
            if (c == 1) {
                std::swap(beta_, beta_down_);
                std::swap(q_, q_down_);
            }
        };
        swap();
        for (int i = 0; i < 3; ++i)
            reciprocal_.k[i] = k_[static_cast<std::size_t>(i)] +
                               (c == 0 ? -0.5 : 0.5) * spiral_q_[static_cast<std::size_t>(i)];
        spinor_ = false;
        try {
            f(static_cast<const Complex*>(part.data()));
        } catch (...) {
            spinor_ = true;
            reciprocal_ = saved;
            swap();
            throw;
        }
        spinor_ = true;
        reciprocal_ = saved;
        swap();
    }
}

void Hamiltonian::nonlocal_forces(const Complex* psi, int count, const double* weights, std::vector<double>& forces,
                                  const double* eigenvalues) {
    if (spiral_ && spinor_) {  // D and S alike on both spins: the sum of the components, each as a band
        if (spin_blocks_ || spin_overlaps_) throw std::logic_error("the forces of a spin spiral of ultrasoft spinors");
        each_component(psi, count, [&](const Complex* part) {
            nonlocal_forces(part, count, weights, forces, eigenvalues);
        });
        return;
    }
    if (spinor_) {  // each component as a band, D on spinors on pairs; S alike on both
        const AsColumns columns(spinor_, component_columns_, count, weights, eigenvalues);
        nonlocal_forces(psi, 2 * count, columns.weights.data(), forces, columns.e());
        return;
    }
    // of a band group, the rows of this process; the projections summed
    const std::size_t n = part_rows(), np = static_cast<std::size_t>(projectors_);
    if (n == 0 || count == 0 || projectors_ == 0) return;
    const bool zero = part_first() == 0;
    const double* q = q_.data() + 3 * part_first();
    if (forces.size() != 3 * atoms_.size()) throw std::invalid_argument("forces are (atoms, 3)");
    const std::size_t m = static_cast<std::size_t>(count);
    if (gamma_) {
        // real projections; <beta|i q psi> is minus the imaginary part of
        // <beta|q psi> over the whole sphere, so that s_j = -sum_b w_b dp qp
        DeviceArray<double> p(np * m), dp(np * m), qp(np * m), w(m), s(np);
        DeviceArray<Complex> qpsi(n * m);
        w.upload(weights, m);
        gamma_inner(blas_, n, beta_.data(), projectors_, psi, count, p.data(), projectors_, 0.0, zero);
        sum_parts(p.data(), np * m * sizeof(double));
        block_times(projectors_, count, row_blocks(), dreal_.data(), p.data(), dp.data());
        if (has_overlap_) {
            if (eigenvalues == nullptr)
                throw std::invalid_argument("the forces of ultrasoft bands need their eigenvalues");
            DeviceArray<double> qpp(np * m), e;
            block_times(projectors_, count, row_blocks(), qreal_.data(), p.data(), qpp.data());
            e.upload(eigenvalues, m);
            shift_real_kernel<<<blocks(np * m), kThreads>>>(projectors_, count, e.data(), qpp.data(), dp.data());
            check_cuda(cudaGetLastError(), "D - e q");
        }
        std::vector<double> sums(np);
        for (int d = 0; d < 3; ++d) {
            times_iq_kernel<<<blocks(n * m), kThreads>>>(n, count, d, q, psi, qpsi.data());
            check_cuda(cudaGetLastError(), "i G times the bands");
            gamma_inner(blas_, n, beta_.data(), projectors_, qpsi.data(), count, qp.data(), projectors_, 0.0, zero);
            sum_parts(qp.data(), np * m * sizeof(double));
            real_sums_kernel<<<blocks(np), kThreads>>>(projectors_, count, w.data(), dp.data(), qp.data(), s.data());
            check_cuda(cudaGetLastError(), "the sums of the projectors");
            s.download(sums.data(), np);
            for (std::size_t a = 0; a < atoms_.size(); ++a) {
                double total = 0.0;
                for (int j = blocks_[2 * a]; j < blocks_[2 * a] + blocks_[2 * a + 1]; ++j)
                    total += sums[static_cast<std::size_t>(j)];
                forces[3 * a + static_cast<std::size_t>(d)] -= 2.0 * total;
            }
        }
        if (hubbard_overlap()) hubbard_forces(psi, count, weights, p.data(), dp.data(), forces);
        return;
    }
    DeviceArray<Complex> p(np * m), dp(np * m), qpsi(n * m), qp(np * m);
    DeviceArray<double> w, s(np);
    w.upload(weights, m);
    const Complex one = make_cuDoubleComplex(1.0, 0.0), none = make_cuDoubleComplex(0.0, 0.0);
    const int nn = static_cast<int>(n);
    blas_.gemm(Op::C, Op::N, projectors_, count, nn, one, beta_.data(), nn, psi, nn, none, p.data(), projectors_);
    sum_parts(p.data(), np * m * sizeof(Complex));
    strengths_times(p.data(), count, dp.data());
    if (has_overlap_) {
        // (D - e q) P
        if (eigenvalues == nullptr) throw std::invalid_argument("the forces of ultrasoft bands need their eigenvalues");
        DeviceArray<Complex> qpp(np * m);
        overlaps_times(p.data(), count, qpp.data());
        DeviceArray<double> e;
        e.upload(eigenvalues, m);
        shift_kernel<<<blocks(np * m), kThreads>>>(projectors_, count, e.data(), qpp.data(), dp.data());
        check_cuda(cudaGetLastError(), "D - e q");
    }
    add_exchange_strengths(count, dp.data());
    std::vector<double> sums(np);
    for (int d = 0; d < 3; ++d) {
        times_q_kernel<<<blocks(n * m), kThreads>>>(n, count, d, q, psi, qpsi.data());
        check_cuda(cudaGetLastError(), "k+G times the bands");
        blas_.gemm(Op::C, Op::N, projectors_, count, nn, one, beta_.data(), nn, qpsi.data(), nn, none, qp.data(), projectors_);
        sum_parts(qp.data(), np * m * sizeof(Complex));
        projector_sums<<<blocks(np), kThreads>>>(projectors_, count, w.data(), dp.data(), qp.data(), s.data());
        check_cuda(cudaGetLastError(), "the sums of the projectors");
        s.download(sums.data(), np);
        // F = -dE/dtau = 2 sum_j of the atom s_j
        for (std::size_t a = 0; a < atoms_.size(); ++a) {
            double total = 0.0;
            for (int j = blocks_[2 * a]; j < blocks_[2 * a] + blocks_[2 * a + 1]; ++j)
                total += sums[static_cast<std::size_t>(j)];
            forces[3 * a + static_cast<std::size_t>(d)] += 2.0 * total;
        }
    }
    if (hubbard_overlap()) hubbard_forces(psi, count, weights, p.data(), dp.data(), forces);
}

void Hamiltonian::strain_derivative(const Complex* psi, int count, const double* weights,
                                    std::array<double, 6>& out, const double* eigenvalues) {
    if (spiral_ && spinor_) {  // as the forces, at a fixed q in fractions of the reciprocal vectors
        if (spin_blocks_ || spin_overlaps_) throw std::logic_error("the stress of a spin spiral of ultrasoft spinors");
        each_component(psi, count, [&](const Complex* part) {
            strain_derivative(part, count, weights, out, eigenvalues);
        });
        return;
    }
    if (spinor_) {  // each component as a band, D on spinors on pairs; S alike on both
        const AsColumns columns(spinor_, component_columns_, count, weights, eigenvalues);
        strain_derivative(psi, 2 * count, columns.weights.data(), out, columns.e());
        return;
    }
    // of a band group, the rows of this process; the sums over the plane
    // waves summed over the group
    const std::size_t n = part_rows(), np = static_cast<std::size_t>(projectors_), m = static_cast<std::size_t>(count);
    if (n == 0 || count == 0) return;
    const bool zero = part_first() == 0;
    const int* miller = miller_.data() + 3 * part_first();
    // the kinetic energy: -sum_b w_b sum_G |psi|^2 q_a q_b
    DeviceArray<double> sums(6 * m);
    kinetic_stress_kernel<<<static_cast<unsigned>(count), kThreads>>>(n, q_.data() + 3 * part_first(), psi,
                                                                     sums.data());
    check_cuda(cudaGetLastError(), "the kinetic stress");
    sum_parts(sums.data(), 6 * m * sizeof(double));
    std::vector<double> host(6 * m);
    sums.download(host.data(), host.size());
    // the half sphere at Gamma counts twice, G = 0 holding nothing here
    const double half = gamma_ ? 2.0 : 1.0;
    for (std::size_t b = 0; b < m; ++b)
        for (int d = 0; d < 6; ++d)
            out[static_cast<std::size_t>(d)] -= half * weights[b] * host[6 * b + static_cast<std::size_t>(d)];
    if (projectors_ == 0) return;
    if (gamma_) {
        DeviceArray<double> p(np * m), dp(np * m), dpsi(np * m), w(m), s(np);
        DeviceArray<Complex> dbeta(n * np);
        w.upload(weights, m);
        gamma_inner(blas_, n, beta_.data(), projectors_, psi, count, p.data(), projectors_, 0.0, zero);
        sum_parts(p.data(), np * m * sizeof(double));
        block_times(projectors_, count, row_blocks(), dreal_.data(), p.data(), dp.data());
        if (has_overlap_) {
            if (eigenvalues == nullptr)
                throw std::invalid_argument("the stress of ultrasoft bands needs their eigenvalues");
            DeviceArray<double> qpp(np * m), e;
            block_times(projectors_, count, row_blocks(), qreal_.data(), p.data(), qpp.data());
            e.upload(eigenvalues, m);
            shift_real_kernel<<<blocks(np * m), kThreads>>>(projectors_, count, e.data(), qpp.data(), dp.data());
            check_cuda(cudaGetLastError(), "D - e q");
        }
        const int pairs[6][2] = {{0, 0}, {1, 1}, {2, 2}, {1, 2}, {0, 2}, {0, 1}};
        std::vector<double> values(np);
        // DFT+U with an overlap: the change of S phi, q <beta|phi>, through
        // that of the projectors and of phi
        const bool hub = hubbard_overlap();
        const int mh = static_cast<int>(hubbard_columns_.size());
        const std::size_t h = static_cast<std::size_t>(mh);
        DeviceArray<double> wr(hub ? h * m : 0), z2(hub ? h * np : 0), y1(hub ? h * np : 0), e(hub ? np * h : 0),
            qe(hub ? np * h : 0), terms(hub ? np * h : 0);
        DeviceArray<Complex> dphi(hub ? n * h : 0);
        std::vector<double> hub_host(hub ? np * h : 0);
        if (hub) {
            weighted_rows_kernel<double><<<blocks(h * m), kThreads>>>(projectors_, count, mh,
                                                                     hubbard_columns_device_.data(), w.data(),
                                                                     dp.data(), wr.data());
            check_cuda(cudaGetLastError(), "the Hubbard rows");
            dgemm(blas_, Op::N, Op::T, mh, projectors_, count, 1.0, wr.data(), mh, p.data(), projectors_, 0.0,
                  z2.data(), mh);
        }
        for (int d = 0; d < 6; ++d) {
            projector_strain_kernel<<<blocks(n * np), kThreads>>>(n, projectors_, miller, reciprocal_,
                                                                  columns_.data(), tables_.data(), pairs[d][0],
                                                                  pairs[d][1], dbeta.data());
            check_cuda(cudaGetLastError(), "the strain of the projectors");
            gamma_inner(blas_, n, dbeta.data(), projectors_, psi, count, dpsi.data(), projectors_, 0.0, zero);
            sum_parts(dpsi.data(), np * m * sizeof(double));
            real_sums_kernel<<<blocks(np), kThreads>>>(projectors_, count, w.data(), dp.data(), dpsi.data(), s.data());
            check_cuda(cudaGetLastError(), "the sums of the projectors");
            s.download(values.data(), np);
            double total = 0.0;
            for (const double x : values) total += x;
            if (hub) {
                gather_columns_kernel<<<blocks(n * h), kThreads>>>(n, mh, hubbard_columns_device_.data(),
                                                                   dbeta.data(), dphi.data());
                check_cuda(cudaGetLastError(), "the strain of the Hubbard orbitals");
                gamma_inner(blas_, n, dbeta.data(), projectors_, hubbard_phi_.data(), mh, e.data(), projectors_, 0.0,
                            zero);
                gamma_inner(blas_, n, beta_.data(), projectors_, dphi.data(), mh, e.data(), projectors_, 1.0, zero);
                sum_parts(e.data(), np * h * sizeof(double));
                block_times(projectors_, mh, row_blocks(), qreal_.data(), e.data(), qe.data());
                dgemm(blas_, Op::N, Op::T, mh, projectors_, count, 1.0, wr.data(), mh, dpsi.data(), projectors_, 0.0,
                      y1.data(), mh);
                hubbard_real_terms_kernel<<<blocks(np * h), kThreads>>>(projectors_, mh, hubbard_qc_real_.data(),
                                                                        y1.data(), qe.data(), z2.data(),
                                                                        terms.data());
                check_cuda(cudaGetLastError(), "the Hubbard terms of the strain");
                terms.download(hub_host.data(), hub_host.size());
                for (const double x : hub_host) total += x;
            }
            out[static_cast<std::size_t>(d)] += 2.0 * total;
        }
        return;
    }
    // the projectors: 2 sum_b w_b Re sum_j conj(D P)_jb dP_jb, dP = dbeta^H psi
    DeviceArray<Complex> p(np * m), dp(np * m), dbeta(n * np), dpsi(np * m);
    DeviceArray<double> w, s(np);
    w.upload(weights, m);
    const Complex one = make_cuDoubleComplex(1.0, 0.0), none = make_cuDoubleComplex(0.0, 0.0);
    const int nn = static_cast<int>(n);
    blas_.gemm(Op::C, Op::N, projectors_, count, nn, one, beta_.data(), nn, psi, nn, none, p.data(), projectors_);
    sum_parts(p.data(), np * m * sizeof(Complex));
    strengths_times(p.data(), count, dp.data());
    if (has_overlap_) {  // (D - e q) P
        if (eigenvalues == nullptr) throw std::invalid_argument("the stress of ultrasoft bands needs their eigenvalues");
        DeviceArray<Complex> qpp(np * m);
        overlaps_times(p.data(), count, qpp.data());
        DeviceArray<double> e;
        e.upload(eigenvalues, m);
        shift_kernel<<<blocks(np * m), kThreads>>>(projectors_, count, e.data(), qpp.data(), dp.data());
        check_cuda(cudaGetLastError(), "D - e q");
    }
    add_exchange_strengths(count, dp.data());
    const Reciprocal rc = reciprocal_;
    const int pairs[6][2] = {{0, 0}, {1, 1}, {2, 2}, {1, 2}, {0, 2}, {0, 1}};
    std::vector<double> values(np);
    // DFT+U with an overlap: the change of S phi, q <beta|phi>, through that
    // of the projectors and of phi: 2 Re sum (q c)_jc (W dP^H)_cj + (q e)_jc
    // (W P^H)_cj, W = w_b (D P) of the Hubbard rows, e = <dbeta|phi> +
    // <beta|dphi>
    const bool hub = hubbard_overlap();
    const int mh = static_cast<int>(hubbard_columns_.size());
    const std::size_t h = static_cast<std::size_t>(mh);
    DeviceArray<Complex> wr(hub ? h * m : 0), z2(hub ? h * np : 0), y1(hub ? h * np : 0), e(hub ? np * h : 0),
        qe(hub ? np * h : 0), dphi(hub ? n * h : 0);
    DeviceArray<double> terms(hub ? np * h : 0);
    std::vector<double> hub_host(hub ? np * h : 0);
    if (hub) {
        weighted_rows_kernel<Complex><<<blocks(h * m), kThreads>>>(projectors_, count, mh,
                                                                  hubbard_columns_device_.data(), w.data(), dp.data(),
                                                                  wr.data());
        check_cuda(cudaGetLastError(), "the Hubbard rows");
        blas_.gemm(Op::N, Op::C, mh, projectors_, count, one, wr.data(), mh, p.data(), projectors_, none, z2.data(), mh);
    }
    for (int d = 0; d < 6; ++d) {
        projector_strain_kernel<<<blocks(n * np), kThreads>>>(n, projectors_, miller, rc, columns_.data(),
                                                              tables_.data(), pairs[d][0], pairs[d][1], dbeta.data());
        check_cuda(cudaGetLastError(), "the strain of the projectors");
        blas_.gemm(Op::C, Op::N, projectors_, count, nn, one, dbeta.data(), nn, psi, nn, none, dpsi.data(), projectors_);
        sum_parts(dpsi.data(), np * m * sizeof(Complex));
        projector_real_sums<<<blocks(np), kThreads>>>(projectors_, count, w.data(), dp.data(), dpsi.data(), s.data());
        check_cuda(cudaGetLastError(), "the sums of the projectors");
        s.download(values.data(), np);
        double total = 0.0;
        for (const double x : values) total += x;
        if (hub) {
            gather_columns_kernel<<<blocks(n * h), kThreads>>>(n, mh, hubbard_columns_device_.data(), dbeta.data(),
                                                               dphi.data());
            check_cuda(cudaGetLastError(), "the strain of the Hubbard orbitals");
            blas_.gemm(Op::C, Op::N, projectors_, mh, nn, one, dbeta.data(), nn, hubbard_phi_.data(), nn, none,
                       e.data(), projectors_);
            blas_.gemm(Op::C, Op::N, projectors_, mh, nn, one, beta_.data(), nn, dphi.data(), nn, one, e.data(),
                       projectors_);
            sum_parts(e.data(), np * h * sizeof(Complex));
            block_times(projectors_, mh, row_blocks(), qmatrix_.data(), e.data(), qe.data());
            blas_.gemm(Op::N, Op::C, mh, projectors_, count, one, wr.data(), mh, dpsi.data(), projectors_, none,
                       y1.data(), mh);
            hubbard_terms_kernel<<<blocks(np * h), kThreads>>>(projectors_, mh, hubbard_qc_.data(), y1.data(),
                                                               qe.data(), z2.data(), 1.0, false, terms.data());
            check_cuda(cudaGetLastError(), "the Hubbard terms of the strain");
            terms.download(hub_host.data(), hub_host.size());
            for (const double x : hub_host) total += x;
        }
        out[static_cast<std::size_t>(d)] += 2.0 * total;
    }
}

void Hamiltonian::set_hubbard_columns(const std::vector<int>& columns, const std::vector<int>& atoms) {
    if (columns.size() != atoms.size()) throw std::invalid_argument("the atom of each Hubbard column");
    if (spiral_ && !columns.empty()) throw std::logic_error("Hubbard U on a spin spiral");
    for (std::size_t c = 0; c < columns.size(); ++c)
        if (columns[c] < 0 || columns[c] >= projectors_ || atoms[c] < 0 ||
            atoms[c] >= static_cast<int>(atoms_.size()))
            throw std::invalid_argument("a Hubbard column beyond the projectors or the atoms");
    hubbard_columns_ = columns;
    hubbard_atoms_ = atoms;
    hubbard_columns_device_.assign(columns.data(), columns.size());
    k_set_ = false;  // the projectors of the k-point made again
    single_stale_ = true;
}

void Hamiltonian::make_hubbard_overlap() {
    // S phi = phi + beta q <beta|phi>, q zero on the Hubbard columns
    const std::size_t n = part_rows(), np = static_cast<std::size_t>(projectors_);
    const int mh = static_cast<int>(hubbard_columns_.size());
    const std::size_t h = static_cast<std::size_t>(mh);
    const bool zero = part_first() == 0;
    hubbard_phi_.reserve(n * h);
    gather_columns_kernel<<<blocks(n * h), kThreads>>>(n, mh, hubbard_columns_device_.data(), beta_.data(),
                                                       hubbard_phi_.data());
    check_cuda(cudaGetLastError(), "the Hubbard orbitals");
    DeviceArray<Complex> sphi(n * h);
    check_cuda(cudaMemcpy(sphi.data(), hubbard_phi_.data(), n * h * sizeof(Complex), cudaMemcpyDeviceToDevice),
               "cudaMemcpy");
    if (gamma_) {
        DeviceArray<double> c(np * h);
        gamma_inner(blas_, n, beta_.data(), projectors_, hubbard_phi_.data(), mh, c.data(), projectors_, 0.0, zero);
        sum_parts(c.data(), np * h * sizeof(double));
        hubbard_qc_real_.reserve(np * h);
        block_times(projectors_, mh, row_blocks(), qreal_.data(), c.data(), hubbard_qc_real_.data());
        gamma_combine(blas_, n, beta_.data(), projectors_, hubbard_qc_real_.data(), projectors_, mh, 1.0, 1.0,
                      sphi.data());
    } else {
        const Complex one = make_cuDoubleComplex(1.0, 0.0), none = make_cuDoubleComplex(0.0, 0.0);
        const int nn = static_cast<int>(n);
        DeviceArray<Complex> c(np * h);
        blas_.gemm(Op::C, Op::N, projectors_, mh, nn, one, beta_.data(), nn, hubbard_phi_.data(), nn, none, c.data(),
                   projectors_);
        sum_parts(c.data(), np * h * sizeof(Complex));
        hubbard_qc_.reserve(np * h);
        block_times(projectors_, mh, row_blocks(), qmatrix_.data(), c.data(), hubbard_qc_.data());
        blas_.gemm(Op::N, Op::N, nn, mh, projectors_, one, beta_.data(), nn, hubbard_qc_.data(), projectors_, one,
                   sphi.data(), nn);
    }
    scatter_columns_kernel<<<blocks(n * h), kThreads>>>(n, mh, hubbard_columns_device_.data(), sphi.data(),
                                                        beta_.data());
    check_cuda(cudaGetLastError(), "S times the Hubbard orbitals");
}

void Hamiltonian::hubbard_forces(const Complex* psi, int count, const double* weights, const void* pv,
                                 const void* dpv, std::vector<double>& forces) {
    // the derivative of <S phi_c|psi> by tau_a beyond that of phi_c moving
    // with its atom I: T^a_I - delta_aI sum_J T^J_I, T^a_I = sum_(j of a)
    // conj((q c)_jc) <d beta_j|psi> - conj((q d)_jc) <beta_j|psi>, d = <beta|d
    // phi>; g^a_I = 2 Re sum conj(T) W of W = w_b (D P) of the Hubbard rows,
    // dE/dtau_a = sum_I g^a_I - sum_J g^J_a
    const std::size_t n = part_rows(), np = static_cast<std::size_t>(projectors_), m = static_cast<std::size_t>(count);
    const int mh = static_cast<int>(hubbard_columns_.size());
    const std::size_t h = static_cast<std::size_t>(mh), atoms = atoms_.size();
    const bool zero = part_first() == 0;
    const double* q = q_.data() + 3 * part_first();
    DeviceArray<double> w, terms(np * h);
    w.upload(weights, m);
    std::vector<double> host(np * h);
    std::vector<std::size_t> owner(np, 0);  // the atom of each projector column
    for (std::size_t a = 0; a < atoms; ++a)
        for (int j = blocks_[2 * a]; j < blocks_[2 * a] + blocks_[2 * a + 1]; ++j)
            owner[static_cast<std::size_t>(j)] = a;
    auto add = [&](int d) {
        terms.download(host.data(), host.size());
        std::vector<double> g(atoms * atoms, 0.0);  // g[a atoms + I]
        for (std::size_t c = 0; c < h; ++c) {
            const auto atom = static_cast<std::size_t>(hubbard_atoms_[c]);
            for (std::size_t j = 0; j < np; ++j) g[owner[j] * atoms + atom] += 2.0 * host[c * np + j];
        }
        for (std::size_t a = 0; a < atoms; ++a) {
            double de = 0.0;
            for (std::size_t b = 0; b < atoms; ++b) de += g[a * atoms + b] - g[b * atoms + a];
            forces[3 * a + static_cast<std::size_t>(d)] -= de;
        }
    };
    if (gamma_) {
        // real: T = sum_j (q c)_jc <beta_j|i q psi> + (q k)_jc <beta_j|psi>, k = <beta|i q phi>
        const auto* p = static_cast<const double*>(pv);
        const auto* dp = static_cast<const double*>(dpv);
        DeviceArray<double> wr(h * m), z1(h * np), z2(h * np), qp(np * m), k(np * h), qk(np * h);
        DeviceArray<Complex> qpsi(n * m), qphi(n * h);
        weighted_rows_kernel<double><<<blocks(h * m), kThreads>>>(projectors_, count, mh,
                                                                 hubbard_columns_device_.data(), w.data(), dp,
                                                                 wr.data());
        check_cuda(cudaGetLastError(), "the Hubbard rows");
        dgemm(blas_, Op::N, Op::T, mh, projectors_, count, 1.0, wr.data(), mh, p, projectors_, 0.0, z2.data(), mh);
        for (int d = 0; d < 3; ++d) {
            times_iq_kernel<<<blocks(n * m), kThreads>>>(n, count, d, q, psi, qpsi.data());
            times_iq_kernel<<<blocks(n * h), kThreads>>>(n, mh, d, q, hubbard_phi_.data(), qphi.data());
            check_cuda(cudaGetLastError(), "i G times the bands and the orbitals");
            gamma_inner(blas_, n, beta_.data(), projectors_, qpsi.data(), count, qp.data(), projectors_, 0.0, zero);
            sum_parts(qp.data(), np * m * sizeof(double));
            gamma_inner(blas_, n, beta_.data(), projectors_, qphi.data(), mh, k.data(), projectors_, 0.0, zero);
            sum_parts(k.data(), np * h * sizeof(double));
            dgemm(blas_, Op::N, Op::T, mh, projectors_, count, 1.0, wr.data(), mh, qp.data(), projectors_, 0.0,
                  z1.data(), mh);
            block_times(projectors_, mh, row_blocks(), qreal_.data(), k.data(), qk.data());
            hubbard_real_terms_kernel<<<blocks(np * h), kThreads>>>(projectors_, mh, hubbard_qc_real_.data(),
                                                                    z1.data(), qk.data(), z2.data(), terms.data());
            check_cuda(cudaGetLastError(), "the Hubbard terms of the forces");
            add(d);
        }
        return;
    }
    const auto* p = static_cast<const Complex*>(pv);
    const auto* dp = static_cast<const Complex*>(dpv);
    const Complex one = make_cuDoubleComplex(1.0, 0.0), none = make_cuDoubleComplex(0.0, 0.0);
    const int nn = static_cast<int>(n);
    DeviceArray<Complex> wr(h * m), z1(h * np), z2(h * np), qp(np * m), k(np * h), qk(np * h), qpsi(n * m),
        qphi(n * h);
    weighted_rows_kernel<Complex><<<blocks(h * m), kThreads>>>(projectors_, count, mh, hubbard_columns_device_.data(),
                                                              w.data(), dp, wr.data());
    check_cuda(cudaGetLastError(), "the Hubbard rows");
    blas_.gemm(Op::N, Op::C, mh, projectors_, count, one, wr.data(), mh, p, projectors_, none, z2.data(), mh);
    for (int d = 0; d < 3; ++d) {
        times_q_kernel<<<blocks(n * m), kThreads>>>(n, count, d, q, psi, qpsi.data());
        times_q_kernel<<<blocks(n * h), kThreads>>>(n, mh, d, q, hubbard_phi_.data(), qphi.data());
        check_cuda(cudaGetLastError(), "k+G times the bands and the orbitals");
        blas_.gemm(Op::C, Op::N, projectors_, count, nn, one, beta_.data(), nn, qpsi.data(), nn, none, qp.data(),
                   projectors_);
        sum_parts(qp.data(), np * m * sizeof(Complex));
        blas_.gemm(Op::C, Op::N, projectors_, mh, nn, one, beta_.data(), nn, qphi.data(), nn, none, k.data(),
                   projectors_);
        sum_parts(k.data(), np * h * sizeof(Complex));
        blas_.gemm(Op::N, Op::C, mh, projectors_, count, one, wr.data(), mh, qp.data(), projectors_, none, z1.data(), mh);
        block_times(projectors_, mh, row_blocks(), qmatrix_.data(), k.data(), qk.data());
        // Im((q c)_jc z1_cj - (q k)_jc z2_cj)
        hubbard_terms_kernel<<<blocks(np * h), kThreads>>>(projectors_, mh, hubbard_qc_.data(), z1.data(), qk.data(),
                                                           z2.data(), -1.0, true, terms.data());
        check_cuda(cudaGetLastError(), "the Hubbard terms of the forces");
        add(d);
    }
}

void Hamiltonian::diagonal(double* out) const {
    MDAPY_SPAN("diagonal");
    const std::size_t n = sphere_.size();
    if (n == 0) return;
    if (potential_.size() != (spinor_ ? 4 : 1) * fft_.points()) throw std::logic_error("no potential set");
    if (spiral_ && spinor_) {  // each component of its kinetic energy and projectors
        diagonal_of(kinetic_.data(), mean_potential_, dmatrix_.data(), out, beta_.data());
        diagonal_of(kinetic_.data() + n, mean_potential_, dmatrix_.data(), out + n, beta_down_.data());
        check_cuda(cudaGetLastError(), "the diagonal of H");
        return;
    }
    diagonal_of(kinetic_.data(), mean_potential_, dmatrix_.data(), out, beta_.data());
    check_cuda(cudaGetLastError(), "the diagonal of H");
    // of spinors the same on both components, the mean of V; of a band group
    // those of the rows of this process
    const std::size_t part = part_rows();
    if (spinor_) check_cuda(cudaMemcpy(out + part, out, part * sizeof(double), cudaMemcpyDeviceToDevice), "cudaMemcpy");
}

void Hamiltonian::overlap_diagonal(double* out) const {
    MDAPY_SPAN("diagonal");
    const std::size_t n = sphere_.size();
    if (n == 0) return;
    if (!has_overlap_) {
        std::vector<double> ones((spinor_ ? 2 : 1) * part_rows(), 1.0);
        check_cuda(cudaMemcpy(out, ones.data(), ones.size() * sizeof(double), cudaMemcpyHostToDevice), "cudaMemcpy");
        return;
    }
    if (spiral_ && spinor_) {
        diagonal_of(nullptr, 1.0, qmatrix_.data(), out, beta_.data());
        diagonal_of(nullptr, 1.0, qmatrix_.data(), out + n, beta_down_.data());
        check_cuda(cudaGetLastError(), "the diagonal of S");
        return;
    }
    diagonal_of(nullptr, 1.0, qmatrix_.data(), out, beta_.data());
    check_cuda(cudaGetLastError(), "the diagonal of S");
    const std::size_t part = part_rows();
    if (spinor_) check_cuda(cudaMemcpy(out + part, out, part * sizeof(double), cudaMemcpyDeviceToDevice), "cudaMemcpy");
}

void Hamiltonian::diagonal_of(const double* kinetic, double mean, const Complex* d, double* out,
                              const Complex* beta) const {
    // of a band group, the rows of this process
    const std::size_t n = part_rows();
    if (n == 0) return;
    if (kinetic != nullptr) kinetic += part_first();
    const int atoms = static_cast<int>(atoms_.size());
    if (atoms > 0 && projectors_ > 0) {
        diagonal_partial_.reserve(n * static_cast<std::size_t>(atoms));
        diagonal_atoms_kernel<<<dim3(blocks(n), static_cast<unsigned>(atoms)), kThreads>>>(
            n, blocks_device_.data(), row_offset_.data(), beta, d, diagonal_partial_.data());
        check_cuda(cudaGetLastError(), "the projectors of the diagonal");
    }
    // with a meta-GGA, 1/2 |k+G|^2 times the mean of V_tau more
    diagonal_sum_kernel<<<blocks(n), kThreads>>>(n, projectors_ > 0 ? atoms : 0, kinetic,
                                                 1.0 + (meta_ ? mean_tau_potential_ : 0.0), mean,
                                                 diagonal_partial_.data(), out);
}

int Hamiltonian::batch() const noexcept {
    // bands per batch of FFTs: boxes of at most 256 MB
    const std::size_t points = fft_.points();
    const std::size_t most = (std::size_t{256} << 20) / (points * sizeof(Complex));
    return static_cast<int>(std::max<std::size_t>(1, std::min<std::size_t>(most, 1u << 20)));
}

void Hamiltonian::apply_overlap(const Complex* psi, Complex* spsi, int count) {
    if (split()) throw std::logic_error("whole bands, with the plane waves split over a band group");
    const std::size_t n = sphere_.size();
    if (n == 0 || count == 0) return;
    check_cuda(cudaMemcpy(spsi, psi, rows() * static_cast<std::size_t>(count) * sizeof(Complex),
                          cudaMemcpyDeviceToDevice),
               "cudaMemcpy");
    if (!has_overlap_ || projectors_ == 0) return;
    if (spinor_) count *= 2;  // S alike on both components, or on spinors
    const std::size_t np = static_cast<std::size_t>(projectors_);
    projections_.reserve(np * static_cast<std::size_t>(count));
    if (spinor_ && (spiral_ || spin_overlaps_)) {
        project(psi, count / 2, projections_.data());
        add_overlap(projections_.data(), count / 2, spsi);
        return;
    }
    if (gamma_) {
        project(psi, count, projections_.data());
        add_overlap(projections_.data(), count, spsi);
        return;
    }
    scaled_.reserve(np * static_cast<std::size_t>(count));
    const Complex one = make_cuDoubleComplex(1.0, 0.0), zero = make_cuDoubleComplex(0.0, 0.0);
    const int nn = static_cast<int>(n);
    blas_.gemm(Op::C, Op::N, projectors_, count, nn, one, beta_.data(), nn, psi, nn, zero, projections_.data(), projectors_);
    block_times(projectors_, count, row_blocks(), qmatrix_.data(), projections_.data(), scaled_.data());
    blas_.gemm(Op::N, Op::N, nn, count, projectors_, one, beta_.data(), nn, scaled_.data(), projectors_, one, spsi, nn);
}

namespace {
// the packed blocks of the atoms, each (width, width) by columns, of values
// given (width, width) row by row each
std::vector<Complex> packed_of(const std::vector<int>& blocks, std::size_t packed, const std::vector<double>& values) {
    std::vector<Complex> d(packed, make_cuDoubleComplex(0.0, 0.0));
    std::size_t k = 0, offset = 0;
    for (std::size_t a = 0; a < blocks.size() / 2; ++a) {
        const std::size_t width = static_cast<std::size_t>(blocks[2 * a + 1]);
        for (std::size_t i = 0; i < width; ++i)
            for (std::size_t j = 0; j < width; ++j, ++k) {
                if (k >= values.size()) throw std::invalid_argument("too few values for the blocks of the atoms");
                d[offset + j * width + i] = make_cuDoubleComplex(values[k], 0.0);
            }
        offset += width * width;
    }
    if (k != values.size()) throw std::invalid_argument("the blocks of the atoms take other sizes");
    return d;
}
}  // namespace

void Hamiltonian::set_strengths(const std::vector<double>& blocks) {
    MDAPY_SPAN("set_strengths");
    single_stale_ = true;
    const auto d = packed_of(blocks_, packed_, blocks);
    dmatrix_.assign(d.data(), d.size());
    const auto r = real_parts(d);
    dreal_.assign(r.data(), r.size());
}

void Hamiltonian::set_spinor_strengths(const std::vector<std::vector<double>>& blocks,
                                       const std::vector<SpinorBlock>& added) {
    MDAPY_SPAN("set_spinor_strengths");
    if (!spinor_) throw std::logic_error("the strengths of spinors on bands of one component");
    if (blocks.size() != 4) throw std::invalid_argument("the strengths of n, x, y and z");
    single_stale_ = true;
    std::vector<std::vector<Complex>> d;
    for (const auto& b : blocks) d.push_back(packed_of(blocks_, packed_, b));
    // M of each atom (spin, row) at spin width + row: [[n + z, x - i y], [x + i y, n - z]]
    std::vector<Complex> so(4 * packed_, make_cuDoubleComplex(0.0, 0.0));
    std::size_t offset = 0;
    for (std::size_t a = 0; a < blocks_.size() / 2; ++a) {
        const std::size_t width = static_cast<std::size_t>(blocks_[2 * a + 1]), two = 2 * width;
        Complex* block = so.data() + 4 * offset;
        for (std::size_t c = 0; c < width; ++c)
            for (std::size_t row = 0; row < width; ++row) {
                const std::size_t at = offset + c * width + row;
                const double n = d[0][at].x, x = d[1][at].x, y = d[2][at].x, z = d[3][at].x;
                block[c * two + row] = make_cuDoubleComplex(n + z, 0.0);
                block[(width + c) * two + width + row] = make_cuDoubleComplex(n - z, 0.0);
                block[(width + c) * two + row] = make_cuDoubleComplex(x, -y);
                block[c * two + width + row] = make_cuDoubleComplex(x, y);
            }
        offset += width * width;
    }
    if (has_spin_orbit_) {  // D0 on spinors + F M F
        std::vector<Complex> total = spin_bare_;
        offset = 0;
        for (std::size_t a = 0; a < blocks_.size() / 2; ++a) {
            const std::size_t width = static_cast<std::size_t>(blocks_[2 * a + 1]);
            add_sandwich(2 * width, spin_angle_host_.data() + 4 * offset, so.data() + 4 * offset,
                         total.data() + 4 * offset);
            offset += width * width;
        }
        so.swap(total);
    }
    if (!added.empty()) {  // where the block of each atom starts
        std::vector<std::size_t> starts(blocks_.size() / 2, 0);
        for (std::size_t a = 1; a < starts.size(); ++a) {
            const std::size_t width = static_cast<std::size_t>(blocks_[2 * (a - 1) + 1]);
            starts[a] = starts[a - 1] + width * width;
        }
        for (const SpinorBlock& b : added) {
            if (b.atom < 0 || static_cast<std::size_t>(b.atom) >= starts.size())
                throw std::invalid_argument("a block on spinors of no atom");
            const std::size_t a = static_cast<std::size_t>(b.atom), width = static_cast<std::size_t>(blocks_[2 * a + 1]);
            const std::size_t size = static_cast<std::size_t>(b.size), first = static_cast<std::size_t>(b.first);
            if (b.first < 0 || b.size < 0 || first + size > width || b.values.size() != 4 * size * size)
                throw std::invalid_argument("a block on spinors outside the projectors of its atom");
            Complex* block = so.data() + 4 * starts[a];
            const std::size_t two = 2 * width;
            for (std::size_t c = 0; c < 2 * size; ++c)
                for (std::size_t r = 0; r < 2 * size; ++r) {
                    // (spin, row) of the block at spin width + first + row of the atom's
                    const std::size_t row = (r / size) * width + first + r % size;
                    const std::size_t column = (c / size) * width + first + c % size;
                    const Complex x = b.values[c * 2 * size + r];
                    Complex& y = block[column * two + row];
                    y = make_cuDoubleComplex(y.x + x.x, y.y + x.y);
                }
        }
    }
    // the mean of the two spins' D for the diagonal of H and the bands of one
    // component: D_n without spin-orbit
    std::vector<Complex> mean(packed_, make_cuDoubleComplex(0.0, 0.0));
    offset = 0;
    for (std::size_t a = 0; a < blocks_.size() / 2; ++a) {
        const std::size_t width = static_cast<std::size_t>(blocks_[2 * a + 1]), two = 2 * width;
        const Complex* block = so.data() + 4 * offset;
        for (std::size_t c = 0; c < width; ++c)
            for (std::size_t row = 0; row < width; ++row) {
                const Complex u = block[c * two + row], v = block[(width + c) * two + width + row];
                mean[offset + c * width + row] = make_cuDoubleComplex(0.5 * (u.x + v.x), 0.5 * (u.y + v.y));
            }
        offset += width * width;
    }
    dmatrix_.assign(mean.data(), mean.size());
    const auto r = real_parts(mean);
    dreal_.assign(r.data(), r.size());
    spin_orbit_.assign(so.data(), so.size());
    spin_blocks_ = true;
}

void Hamiltonian::set_dipoles(const std::vector<double>& blocks) {
    const std::size_t each = blocks.size() / 3;
    std::vector<Complex> all;
    for (std::size_t d = 0; d < 3; ++d) {
        const auto first = blocks.begin() + static_cast<std::ptrdiff_t>(d * each);
        const auto end = d == 2 ? blocks.end() : first + static_cast<std::ptrdiff_t>(each);
        const auto one = packed_of(blocks_, packed_, std::vector<double>(first, end));
        all.insert(all.end(), one.begin(), one.end());
    }
    dipoles_.assign(all.data(), all.size());
}

void Hamiltonian::set_overlaps(const std::vector<double>& blocks) {
    single_stale_ = true;
    const auto q = packed_of(blocks_, packed_, blocks);
    qmatrix_.assign(q.data(), q.size());
    const auto r = real_parts(q);
    qreal_.assign(r.data(), r.size());
    has_overlap_ = true;
    if (has_spin_orbit_) {  // F (q x 1) F on spinors
        std::vector<Complex> so(4 * packed_, make_cuDoubleComplex(0.0, 0.0)), qq(4 * packed_);
        std::size_t offset = 0;
        for (std::size_t a = 0; a < blocks_.size() / 2; ++a) {
            const std::size_t width = static_cast<std::size_t>(blocks_[2 * a + 1]), two = 2 * width;
            Complex* block = qq.data() + 4 * offset;
            for (std::size_t c = 0; c < two; ++c)
                for (std::size_t row = 0; row < two; ++row)
                    block[c * two + row] = c / width == row / width
                                               ? q[offset + (c % width) * width + row % width]
                                               : make_cuDoubleComplex(0.0, 0.0);
            add_sandwich(two, spin_angle_host_.data() + 4 * offset, block, so.data() + 4 * offset);
            offset += width * width;
        }
        spin_overlap_.assign(so.data(), so.size());
        spin_overlaps_ = true;
    }
}

std::size_t Hamiltonian::becsum_size() const {
    std::size_t total = 0;
    for (std::size_t a = 0; a < blocks_.size() / 2; ++a) {
        const std::size_t w = static_cast<std::size_t>(blocks_[2 * a + 1]);
        total += w * (w + 1) / 2;
    }
    return total;
}

void Hamiltonian::add_becsum(const Complex* psi, int count, const double* weights, std::vector<double>& becsum) {
    if (becsum.size() != (spinor_ ? (becsum_imaginary_ ? 8 : 4) : 1) * becsum_size())
        throw std::invalid_argument("becsum holds the pairs of each atom (of n, x, y, z for spinors)");
    DeviceArray<double> out;
    out.upload(becsum.data(), becsum.size());
    add_becsum_device(psi, count, weights, out.data());
    out.download(becsum.data(), becsum.size());
}

void Hamiltonian::add_becsum_device(const Complex* psi, int count, const double* weights, double* becsum) {
    MDAPY_SPAN("add_becsum");
    if (spinor_ && split()) throw std::logic_error("the occupations of spinors on one process");
    // of a band group, the rows of this process of every band
    const std::size_t n = part_rows(), np = static_cast<std::size_t>(projectors_), m = static_cast<std::size_t>(count);
    if (n == 0 || count == 0 || projectors_ == 0) return;
    if (becsum_offsets_.size() != atoms_.size()) {  // where the pairs of each atom start
        std::vector<std::size_t> offsets;
        std::size_t total = 0;
        for (std::size_t a = 0; a < blocks_.size() / 2; ++a) {
            offsets.push_back(total);
            const std::size_t w = static_cast<std::size_t>(blocks_[2 * a + 1]);
            total += w * (w + 1) / 2;
        }
        becsum_offsets_.upload(offsets.data(), offsets.size());
    }
    weights_.assign(weights, m);
    const unsigned atoms = static_cast<unsigned>(atoms_.size());
    // c = P W P^H of the blocks of the atoms, c_ab = sum_n w_n P_an
    // conj(P_bn), of real part becsum_ab
    if (gamma_) {
        DeviceArray<double> pr(np * m);
        gamma_inner(blas_, n, beta_.data(), projectors_, psi, count, pr.data(), projectors_, 0.0, part_first() == 0);
        sum_parts(pr.data(), np * m * sizeof(double));
        becsum_kernel<double><<<atoms, kThreads>>>(blocks_device_.data(), becsum_offsets_.data(), projectors_, count,
                                                   weights_.data(), pr.data(), becsum);
        check_cuda(cudaGetLastError(), "becsum");
        return;
    }
    const Complex one = make_cuDoubleComplex(1.0, 0.0), zero = make_cuDoubleComplex(0.0, 0.0);
    const int nn = static_cast<int>(n);
    if (spinor_) {
        // the projections of each component, (P, 2m) as (2 P, m): a band's
        // up then down
        DeviceArray<Complex> pc(2 * np * m);
        if (spiral_)
            spiral_project(blas_, beta_.data(), beta_down_.data(), nn, projectors_, psi, count, pc.data());
        else
            blas_.gemm(Op::C, Op::N, projectors_, 2 * count, nn, one, beta_.data(), nn, psi, nn, zero, pc.data(),
                       projectors_);
        DeviceArray<Complex> fp(has_spin_orbit_ ? 2 * np * m : 0);
        if (has_spin_orbit_)  // the occupations of F P, as add_becsum_so
            spinor_block_times(projectors_, count, row_blocks(), spin_angle_.data(), pc.data(), fp.data());
        becsum_spinor_kernel<<<atoms, kThreads>>>(blocks_device_.data(), becsum_offsets_.data(), projectors_, count,
                                                  becsum_size(), weights_.data(),
                                                  has_spin_orbit_ ? fp.data() : pc.data(), becsum, becsum_imaginary_);
        check_cuda(cudaGetLastError(), "becsum of spinors");
        return;
    }
    DeviceArray<Complex> pc(np * m);
    blas_.gemm(Op::C, Op::N, projectors_, count, nn, one, beta_.data(), nn, psi, nn, zero, pc.data(), projectors_);
    sum_parts(pc.data(), np * m * sizeof(Complex));
    becsum_kernel<Complex><<<atoms, kThreads>>>(blocks_device_.data(), becsum_offsets_.data(), projectors_, count,
                                                weights_.data(), pc.data(), becsum);
    check_cuda(cudaGetLastError(), "becsum");
}

void Hamiltonian::apply_local(const Complex* psi, Complex* hpsi, int count) {
    MDAPY_SPAN("apply_local");
    const std::size_t n = sphere_.size(), points = fft_.points();
    if (n == 0 || count == 0) return;
    // of complex bands of rows rows each: -fraction xi (xi^H psi)
    auto add_exchange = [&](std::size_t rows) {
        exchange_work_.reserve(2 * static_cast<std::size_t>(exchange_count_) * static_cast<std::size_t>(count));
        Complex* work = reinterpret_cast<Complex*>(exchange_work_.data());
        const Complex one = make_cuDoubleComplex(1.0, 0.0), zero = make_cuDoubleComplex(0.0, 0.0),
                      minus = make_cuDoubleComplex(-exchange_fraction_, 0.0);
        const int nn = static_cast<int>(rows);
        blas_.gemm(Op::C, Op::N, exchange_count_, count, nn, one, exchange_xi(), nn, psi, nn, zero, work,
                   exchange_count_);
        blas_.gemm(Op::N, Op::N, nn, count, exchange_count_, minus, exchange_xi(), nn, work, exchange_count_, one,
                   hpsi, nn);
    };
    if (spinor_) {  // 2 count columns of n, up and down in turn
        if (potential_.size() != 4 * points) throw std::logic_error("no potential set");
        if (spiral_)  // the kinetic energy of each component, (2 n, count)
            kinetic_kernel<<<blocks(2 * n * count), kThreads>>>(2 * n, count, kinetic_.data(), psi, hpsi);
        else
            kinetic_kernel<<<blocks(2 * n * count), kThreads>>>(n, 2 * count, kinetic_.data(), psi, hpsi);
        check_cuda(cudaGetLastError(), "the kinetic energy");
        const int step = std::max(1, std::min(batch() / 2, count));
        boxes_.reserve(2 * points * static_cast<std::size_t>(step));
        const int window = fft_.window_of(window_);
        for (int first = 0; first < count; first += step) {
            const int m = std::min(step, count - first);
            const std::size_t offset = 2 * n * static_cast<std::size_t>(first);
            scatter_window(psi + offset, n, box_.data(), nullptr, 2 * m, boxes_.data(), fft_.grid(), window);
            fft_.to_real(boxes_.data(), 2 * m, window);
            spinor_potential_kernel<<<blocks(points * m), kThreads>>>(points, m, potential_.data(), boxes_.data());
            check_cuda(cudaGetLastError(), "the potential of the spinors");
            fft_.to_reciprocal(boxes_.data(), 2 * m, window);
            gather_add(boxes_.data(), points, box_.data(), n, 2 * m, 1.0 / static_cast<double>(points),
                       hpsi + offset);
        }
        if (spiral_) {  // of each component the rows within its cutoff alone
            mask_kernel<<<blocks(2 * n * count), kThreads>>>(2 * n, count, mask_.data(), hpsi);
            check_cuda(cudaGetLastError(), "the rows of a spiral");
        }
        if (exchange_count_ > 0) add_exchange(2 * n);  // the bands of one process, as set_exchange_k
        return;
    }
    if (potential_.size() != points) throw std::logic_error("no potential set");
    kinetic_kernel<<<blocks(n * count), kThreads>>>(n, count, kinetic_.data(), psi, hpsi);
    check_cuda(cudaGetLastError(), "the kinetic energy");
    apply_potential(psi, hpsi, count, potential_.data());
    if (meta_) {
        // -1/2 div(V_tau grad psi) = -1/2 sum_d i q_d F[V_tau F^-1[i q_d psi]],
        // in batches of bands
        const int step = std::min(batch(), count);
        gradients_.reserve(2 * n * static_cast<std::size_t>(step));
        Complex* in = gradients_.data();
        Complex* out = gradients_.data() + n * static_cast<std::size_t>(step);
        for (int first = 0; first < count; first += step) {
            const int m = std::min(step, count - first);
            const std::size_t offset = n * static_cast<std::size_t>(first), size = n * static_cast<std::size_t>(m);
            for (int d = 0; d < 3; ++d) {
                times_iq_kernel<<<blocks(size), kThreads>>>(n, m, d, q_.data(), psi + offset, in);
                check_cuda(cudaMemsetAsync(out, 0, size * sizeof(Complex), cudaStreamPerThread), "cudaMemsetAsync");
                apply_potential(in, out, m, tau_potential_.data());
                add_iq_kernel<<<blocks(size), kThreads>>>(n, m, d, q_.data(), -0.5, out, hpsi + offset);
                check_cuda(cudaGetLastError(), "the meta-GGA term");
            }
        }
    }
    if (exchange_count_ > 0 && gamma_) {  // fraction V_x = -fraction xi (xi^T psi)
        exchange_work_.reserve(static_cast<std::size_t>(exchange_count_) * static_cast<std::size_t>(count));
        gamma_inner(blas_, n, exchange_xi(), exchange_count_, psi, count, exchange_work_.data(),
                    exchange_count_);
        gamma_combine(blas_, n, exchange_xi(), exchange_count_, exchange_work_.data(), exchange_count_, count,
                      -exchange_fraction_, 1.0, hpsi);
    } else if (exchange_count_ > 0) {
        add_exchange(n);
    }
    if (gamma_) gamma_clean(n, count, hpsi);
}

void Hamiltonian::use_exchange(int spin) {
    reserve_slot(spin);
    const std::size_t s = static_cast<std::size_t>(spin);
    exchange_slot_ = spin;
    exchange_count_ = spin_count_[s];
    if (exchange_count_ == 0) return;
    single_stale_ = true;  // xi rounded again
}

DeviceArray<Complex> Hamiltonian::take_exchange(int slot) {
    reserve_slot(slot);
    const std::size_t s = static_cast<std::size_t>(slot);
    exchange_count_ = 0;
    spin_count_[s] = 0;
    return std::move(spin_xi_[s]);
}

void Hamiltonian::give_exchange(DeviceArray<Complex> xi, int slot, int count, double fraction) {
    reserve_slot(slot);
    const std::size_t s = static_cast<std::size_t>(slot);
    exchange_count_ = 0;
    spin_xi_[s] = std::move(xi);
    spin_count_[s] = count;
    exchange_fraction_ = fraction;
}

namespace {
std::atomic<int> exchange_block{0};
}

void set_exchange_block(int bands) { exchange_block = bands; }

double Hamiltonian::set_exchange(const Complex* psi, int count, const double* weights, double fraction,
                                 double screening, double density_cutoff, int spin, std::array<double, 6>* strain,
                                 bool single_pairs) {
    MDAPY_SPAN("set_exchange");
    if (single_pairs && strain != nullptr) throw std::logic_error("the strain of the exchange in double precision");
    if (!gamma_) throw std::logic_error("exact exchange takes the real bands of Gamma, for now");
    if (spinor_) throw std::logic_error("exact exchange is not yet of spinors");
    const std::size_t n = sphere_.size(), points = fft_.points(), spectrum = fft_.spectrum();
    const Int3& grid = fft_.grid();
    if (exchange_kernel_.size() != spectrum || screening != kernel_screening_ || density_cutoff != kernel_cutoff_) {
        // 4 pi / G^2 (1 - exp(-G^2 / 4 w^2)), pi / w^2 at G = 0, within the
        // sphere of the density, on the spectrum of a real box
        std::vector<double> kernel(spectrum, 0.0), slopes(6 * spectrum, 0.0);
        const int half = grid[2] / 2 + 1;
        const int pa[6] = {0, 1, 2, 1, 0, 0}, pb[6] = {0, 1, 2, 2, 2, 1};
        const double pi = 3.14159265358979323846;
        for (int i = 0; i < grid[0]; ++i)
            for (int j = 0; j < grid[1]; ++j)
                for (int k = 0; k < half; ++k) {
                    const int m1 = i <= grid[0] / 2 ? i : i - grid[0], m2 = j <= grid[1] / 2 ? j : j - grid[1];
                    double g2 = 0.0, gc[3];
                    for (int d = 0; d < 3; ++d) {
                        const double x = m1 * lattice_.b[0][static_cast<std::size_t>(d)] +
                                         m2 * lattice_.b[1][static_cast<std::size_t>(d)] +
                                         k * lattice_.b[2][static_cast<std::size_t>(d)];
                        gc[d] = x;
                        g2 += x * x;
                    }
                    double v = 0.0, slope = 0.0;
                    const double w4 = 4.0 * screening * screening;
                    if (0.5 * g2 <= density_cutoff) {
                        v = g2 < 1e-12 ? pi / (screening * screening) : 4.0 * pi / g2 * (1.0 - std::exp(-g2 / w4));
                        // dv/dG^2
                        if (g2 >= 1e-12)
                            slope = 4.0 * pi * (std::exp(-g2 / w4) * g2 / w4 - (1.0 - std::exp(-g2 / w4))) / (g2 * g2);
                    }
                    const std::size_t at = (static_cast<std::size_t>(i) * grid[1] + j) * half + k;
                    kernel[at] = v;
                    // the half spectrum: the planes 0 < k3 < n3 / 2 stand for theirs at -k3 too
                    const double twice = (k == 0 || (grid[2] % 2 == 0 && k == grid[2] / 2)) ? 1.0 : 2.0;
                    for (int p = 0; p < 6; ++p) slopes[static_cast<std::size_t>(p) * spectrum + at] = twice * slope * gc[pa[p]] * gc[pb[p]];
                }
        exchange_kernel_.assign(kernel.data(), kernel.size());
        exchange_strain_.assign(slopes.data(), slopes.size());
        kernel_screening_ = screening;
        kernel_cutoff_ = density_cutoff;
    }
    exchange_count_ = 0;
    if (count == 0) return 0.0;
    reserve_slot(spin);  // the operator before this one given back first
    const std::size_t slot = static_cast<std::size_t>(spin);
    const double share = strain == nullptr && spin_count_[slot] > 0 ? exchange_kept_ : 0.0;
    const DeviceArray<Complex> kept = share != 0.0 ? std::move(spin_xi_[slot]) : DeviceArray<Complex>();
    const int kept_count = spin_count_[slot];
    spin_xi_[slot] = DeviceArray<Complex>();
    spin_count_[slot] = 0;
    // W_i = V_x psi_i = -sum_j w_j u_j (v * u_j u_i) over the held bands
    // (w > 0). The potential of a pair serves both its bands, so that each
    // pair of held bands, and each of a held and an empty one, is made once.
    // The bands are taken in blocks, the held ones first: a tile is a block Q
    // of held bands and a block P from Q on, whose bands on the grid and what
    // is summed for them alone are on the GPU, at one transform more in as
    // many as a block has bands.
    std::vector<int> order;
    for (int b = 0; b < count; ++b)
        if (weights[b] > 0.0) order.push_back(b);
    const std::size_t c = static_cast<std::size_t>(count), h = order.size();
    if (h == 0 && share == 0.0) {  // a spin without electrons: no exchange
        exchange_fraction_ = fraction;
        use_exchange(spin);
        return 0.0;
    }
    for (int b = 0; b < count; ++b)
        if (!(weights[b] > 0.0)) order.push_back(b);
    // 4 GiB of boxes at most, from 16 to 128 bands; of a band group small
    // enough for the tiles to be shared evenly
    std::size_t block = std::clamp<std::size_t>((std::size_t{4} << 30) / (4 * points * sizeof(double)), 16, 128);
    const std::size_t shares = split() ? static_cast<std::size_t>(group_->size()) : 1;
    if (exchange_block > 0) block = static_cast<std::size_t>(exchange_block);
    else if (shares > 1) block = std::min(block, std::max<std::size_t>(8, (h + 4 * shares - 1) / (4 * shares)));
    struct Tile {
        std::size_t q, nq, p, np;  // places in order
        std::size_t pairs() const { return p == q ? nq * (nq + 1) / 2 : nq * np; }
    };
    std::vector<Tile> tiles;
    for (std::size_t q = 0; q < h; q += block) {
        const std::size_t nq = std::min(block, h - q);
        for (std::size_t p = q; p < h; p += block) tiles.push_back({q, nq, p, std::min(block, h - p)});
        for (std::size_t p = h; p < c; p += block) tiles.push_back({q, nq, p, std::min(block, c - p)});
    }
    if (shares > 1) {  // the largest tiles first, each to the process of the least work so far
        std::vector<std::size_t> sorted(tiles.size()), work(shares, 0);
        for (std::size_t t = 0; t < sorted.size(); ++t) sorted[t] = t;
        std::stable_sort(sorted.begin(), sorted.end(),
                         [&](std::size_t a, std::size_t b) { return tiles[a].pairs() > tiles[b].pairs(); });
        std::vector<std::size_t> own;
        for (const std::size_t t : sorted) {
            const std::size_t least = static_cast<std::size_t>(std::min_element(work.begin(), work.end()) - work.begin());
            work[least] += tiles[t].pairs() + tiles[t].nq + tiles[t].np;
            if (least == static_cast<std::size_t>(group_->rank())) own.push_back(t);
        }
        std::sort(own.begin(), own.end());
        std::vector<Tile> mine;
        for (const std::size_t t : own) mine.push_back(tiles[t]);
        tiles = std::move(mine);
    }
    // the slots of the bands on the grid, u, and of what is summed, acc: the
    // block Q first, then P
    const std::size_t of_p = std::min(block, h), slots = of_p + (h > block ? block : std::min(block, c - h));
    // with single_pairs, u and the pairs in single precision, acc in double
    DeviceArray<double> u(single_pairs ? 0 : slots * points), acc(slots * points), pairs;
    DeviceArray<float> u_f(single_pairs ? slots * points : 0), pairs_f;
    const int window = fft_.window_of(window_);
    const std::size_t step = std::min(static_cast<std::size_t>(batch()), c);
    boxes_.reserve(points * step);
    const double inverse_volume = 1.0 / lattice_.volume, per_point = 1.0 / static_cast<double>(points);
    DeviceArray<Complex> wx(n * c), spectra;
    DeviceArray<cuComplex> spectra_f;
    wx.zero();
    pairs.reserve(points * step);  // in single precision the bands before they are rounded
    if (single_pairs) {
        pairs_f.reserve(points * step);
        spectra_f.reserve(spectrum * step);
    } else {
        spectra.reserve(spectrum * step);
    }
    // f(first place, slot, bands) over runs of neighbouring bands of a block
    auto runs = [&](std::size_t first, std::size_t size, std::size_t at_slot, auto&& f) {
        for (std::size_t k = 0; k < size;) {
            std::size_t m = 1;
            while (m < step && k + m < size && order[first + k + m] == order[first + k] + static_cast<int>(m)) ++m;
            f(static_cast<std::size_t>(order[first + k]), at_slot + k, static_cast<int>(m));
            k += m;
        }
    };
    auto load = [&](std::size_t first, std::size_t size, std::size_t at_slot) {
        runs(first, size, at_slot, [&](std::size_t band, std::size_t at, int m) {
            scatter_window(psi + n * band, n, box_.data(), partner_.data(), m, boxes_.data(), spectrum_grid(), window);
            double* to = single_pairs ? pairs.data() : u.data() + points * at;
            fft_.to_real(boxes_.data(), to, m, window);
            if (single_pairs) {
                const std::size_t size_m = points * static_cast<std::size_t>(m);
                round_real_kernel<<<blocks(size_m), kThreads>>>(size_m, to, u_f.data() + points * at);
                check_cuda(cudaGetLastError(), "the bands of the exact exchange");
            }
        });
        check_cuda(cudaMemset(acc.data() + points * at_slot, 0, points * size * sizeof(double)), "cudaMemset");
    };
    auto store = [&](std::size_t first, std::size_t size, std::size_t at_slot) {
        runs(first, size, at_slot, [&](std::size_t band, std::size_t at, int m) {
            fft_.to_reciprocal(acc.data() + points * at, boxes_.data(), m, window);
            gather_add(boxes_.data(), spectrum, box_.data(), n, m, per_point, wx.data() + n * band);
        });
    };
    const unsigned strain_grid = std::min<unsigned>(blocks(spectrum), 1024u);
    DeviceArray<double> strain_partial(strain != nullptr ? 6 * static_cast<std::size_t>(strain_grid) : 0), strain_w;
    std::vector<double> strain_host(strain_partial.size());
    std::array<double, 6> own{};
    DeviceArray<int2> pair_d;
    DeviceArray<double2> weight_d;
    std::vector<int2> pair;
    std::vector<double2> weight;
    std::vector<double> strain_weight;
    for (std::size_t t = 0; t < tiles.size(); ++t) {
        const Tile& tile = tiles[t];
        const bool diagonal = tile.p == tile.q;
        const std::size_t p_slot = diagonal ? 0 : of_p;
        if (t == 0 || tiles[t - 1].q != tile.q) load(tile.q, tile.nq, 0);
        if (!diagonal) load(tile.p, tile.np, of_p);
        pair.clear();
        weight.clear();
        strain_weight.clear();
        for (std::size_t q = 0; q < tile.nq; ++q)
            for (std::size_t p = diagonal ? q : 0; p < tile.np; ++p) {
                const double wq = weights[order[tile.q + q]], wp = std::max(weights[order[tile.p + p]], 0.0);
                pair.push_back(make_int2(static_cast<int>(p_slot + p), static_cast<int>(q)));
                weight.push_back(make_double2(wp, wq));
                strain_weight.push_back(wp * wq * (diagonal && p == q ? 1.0 : 2.0));
            }
        pair_d.assign(pair.data(), pair.size());
        weight_d.assign(weight.data(), weight.size());
        const bool strained = strain != nullptr && tile.p < h;
        if (strained) strain_w.assign(strain_weight.data(), strain_weight.size());
        for (std::size_t first = 0; first < pair.size(); first += step) {
            const int m = static_cast<int>(std::min(step, pair.size() - first));
            if (single_pairs) {
                pair_kernel<float><<<blocks(points), kThreads>>>(points, m, pair_d.data() + first, u_f.data(),
                                                                 static_cast<float>(inverse_volume), pairs_f.data());
                fft_.to_reciprocal(pairs_f.data(), spectra_f.data(), m, -1);
                kernel_times_kernel<float, cuComplex><<<blocks(spectrum), kThreads>>>(
                    spectrum, m, exchange_kernel_.data(), per_point, spectra_f.data());
                fft_.to_real(spectra_f.data(), pairs_f.data(), m, -1);
                exchange_sum_kernel<float><<<blocks(points), kThreads>>>(points, m, pair_d.data() + first,
                                                                         weight_d.data() + first, u_f.data(),
                                                                         pairs_f.data(), acc.data());
                check_cuda(cudaGetLastError(), "the exact exchange in single precision");
                continue;
            }
            pair_kernel<double><<<blocks(points), kThreads>>>(points, m, pair_d.data() + first, u.data(),
                                                              inverse_volume, pairs.data());
            fft_.to_reciprocal(pairs.data(), spectra.data(), m, -1);
            if (strained) {  // w_i w_j Omega sum dv/dG^2 G_a G_b |rho_ij|^2
                exchange_strain_kernel<<<strain_grid, kThreads>>>(spectrum, m, spectra.data(), exchange_strain_.data(),
                                                                  strain_w.data() + first, strain_partial.data());
                check_cuda(cudaGetLastError(), "the strain of the exact exchange");
                strain_partial.download(strain_host.data(), strain_host.size());
                const double factor = lattice_.volume * per_point * per_point;
                for (unsigned b = 0; b < strain_grid; ++b)
                    for (int d = 0; d < 6; ++d)
                        own[static_cast<std::size_t>(d)] += factor * strain_host[6 * b + static_cast<std::size_t>(d)];
            }
            kernel_times_kernel<double, Complex><<<blocks(spectrum), kThreads>>>(
                spectrum, m, exchange_kernel_.data(), per_point, spectra.data());
            fft_.to_real(spectra.data(), pairs.data(), m, -1);
            exchange_sum_kernel<double><<<blocks(points), kThreads>>>(points, m, pair_d.data() + first,
                                                                      weight_d.data() + first, u.data(), pairs.data(),
                                                                      acc.data());
            check_cuda(cudaGetLastError(), "the exact exchange");
        }
        if (!diagonal) store(tile.p, tile.np, of_p);
        if (t + 1 == tiles.size() || tiles[t + 1].q != tile.q) store(tile.q, tile.nq, 0);
    }
    gather_shares(reinterpret_cast<double*>(wx.data()), 2 * n * c, own, strain);
    double of_kept = 0.0;
    if (share != 0.0) {  // W = (1 - share) W - share xi (xi^T psi) of the operator before
        DeviceArray<double> y_d(static_cast<std::size_t>(kept_count) * c);
        gamma_inner(blas_, n, kept.data(), kept_count, psi, count, y_d.data(), kept_count);
        gamma_combine(blas_, n, kept.data(), kept_count, y_d.data(), kept_count, count, -share, 1.0 - share, wx.data());
        std::vector<double> y(y_d.size());
        y_d.download(y.data(), y.size());
        for (std::size_t b = 0; b < c; ++b)
            for (std::size_t k = 0; k < static_cast<std::size_t>(kept_count); ++k)
                of_kept -= weights[b] * y[b * static_cast<std::size_t>(kept_count) + k] *
                           y[b * static_cast<std::size_t>(kept_count) + k];
    }
    gamma_clean(n, count, wx.data());
    // M = psi^T W, -M = R^T R, xi = W R^-1
    DeviceArray<double> m_d(c * c);
    gamma_inner(blas_, n, psi, count, wx.data(), count, m_d.data(), count);
    std::vector<double> a(c * c);
    m_d.download(a.data(), a.size());
    double expectation = 0.0;
    for (std::size_t b = 0; b < c; ++b) expectation += weights[b] * a[b * c + b];
    for (std::size_t j = 0; j < c; ++j)
        for (std::size_t i = 0; i <= j; ++i) a[j * c + i] = a[i * c + j] = -0.5 * (a[j * c + i] + a[i * c + j]);
    m_d.assign(a.data(), a.size());
    if (Lapack(blas_.kernels()).potrf(m_d.data(), count) != 0)
        throw std::runtime_error("the exchange of the bands is not negative definite");
    gamma_solve(blas_, n, count, m_d.data(), wx.data());
    spin_xi_[slot] = std::move(wx);
    spin_count_[slot] = count;
    expectation += share * of_kept;
    share_exchange(reinterpret_cast<double*>(spin_xi_[slot].data()), 2 * n * c, expectation);
    exchange_fraction_ = fraction;
    use_exchange(spin);
    return expectation;
}

void Hamiltonian::add_exchange_bands(const Complex* psi, int count, const double* weights, ExchangeBands& set) {
    if (gamma_) throw std::logic_error("the exchange on k-points of whole complex bands");
    if (spinor_ && split()) throw std::logic_error("the exchange of spinors on one process");
    const std::size_t n = sphere_.size(), points = fft_.points();
    const int parts = spinor_ ? 2 : 1;
    if ((set.points != 0 && set.points != points) || (!set.weights.empty() && set.components != parts))
        throw std::invalid_argument("bands of one grid and of as many components");
    set.points = points;
    set.components = parts;
    Vec3 kc{};
    for (int d = 0; d < 3; ++d)
        for (int j = 0; j < 3; ++j)
            kc[static_cast<std::size_t>(d)] += k_[static_cast<std::size_t>(j)] *
                                               lattice_.b[static_cast<std::size_t>(j)][static_cast<std::size_t>(d)];
    const int window = fft_.window_of(window_);
    const std::size_t size = static_cast<std::size_t>(parts) * points;
    std::vector<Complex> box(size);
    boxes_.reserve(size);
    // of augmentation the projections of the bands too
    const std::size_t np = static_cast<std::size_t>(projectors_);
    std::vector<Complex> projected;
    if (set.augmented) {
        if (spinor_) throw std::logic_error("the augmentation of the exchange of collinear bands");
        if (!set.weights.empty() && set.projectors != projectors_)
            throw std::invalid_argument("bands of as many projectors");
        set.projectors = projectors_;
        if (np > 0 && count > 0) {
            DeviceArray<Complex> p(np * static_cast<std::size_t>(count));
            project(psi, count, p.data());
            projected.resize(p.size());
            p.download(projected.data(), projected.size());
        }
    }
    for (int b = 0; b < count; ++b) {
        if (!(weights[b] > 0.0)) continue;
        scatter_window(psi + static_cast<std::size_t>(parts) * n * static_cast<std::size_t>(b), n, box_.data(), nullptr,
                       parts, boxes_.data(), fft_.grid(), window);
        fft_.to_real(boxes_.data(), parts, window);
        boxes_.download(box.data(), size);
        set.host.insert(set.host.end(), box.begin(), box.end());
        set.kpoints.push_back(kc);
        set.weights.push_back(weights[b]);
        if (set.augmented && np > 0)
            set.projections.insert(set.projections.end(), projected.begin() + static_cast<std::ptrdiff_t>(np * b),
                                   projected.begin() + static_cast<std::ptrdiff_t>(np * (b + 1)));
    }
}

void Hamiltonian::add_grid_projections(const Complex* grid_bands, int count, std::vector<Complex>& projections) {
    if (gamma_ || spinor_ || split())
        throw std::logic_error("the projections of collinear complex bands on the grid, on one process");
    const std::size_t n = sphere_.size(), points = fft_.points(), np = static_cast<std::size_t>(projectors_),
                      c = static_cast<std::size_t>(count);
    if (np == 0 || count == 0) return;
    // each band to the plane waves of this k-point: the transform of u(r),
    // whose coefficients lie on the sphere of k as the bands are its images
    const int window = fft_.window_of(window_);
    DeviceArray<Complex> psi(n * c), boxes(points), p(np * c);
    psi.zero();
    for (std::size_t b = 0; b < c; ++b) {
        boxes.assign(grid_bands + b * points, points);
        fft_.to_reciprocal(boxes.data(), 1, window);
        gather_add(boxes.data(), points, box_.data(), n, 1, 1.0 / static_cast<double>(points), psi.data() + n * b);
    }
    project(psi.data(), count, p.data());
    const std::size_t before = projections.size();
    projections.resize(before + np * c);
    p.download(projections.data() + before, np * c);
}

double Hamiltonian::set_exchange_k(const Complex* psi, int count, const double* weights, const ExchangeBands& set,
                                   double fraction, double screening, double density_cutoff, int slot,
                                   std::array<double, 6>* strain, ExchangeAugmentation* augmentation) {
    MDAPY_SPAN("set_exchange_k");
    if (spiral_) throw std::logic_error("the exchange of a spin spiral");
    if (gamma_) throw std::logic_error("the exchange on k-points of whole complex bands");
    if (spinor_ && split()) throw std::logic_error("the exchange of spinors on one process");
    if (augmentation != nullptr) {
        if (spinor_ || split()) throw std::logic_error("the augmentation of the exchange of collinear bands on one process");
        if (!set.augmented || (!set.weights.empty() && set.projectors != projectors_))
            throw std::invalid_argument("the projections of the held bands, of as many projectors");
    }
    // of spinors each band 2 n rows, and 2 boxes in real space, up then down
    const std::size_t parts = spinor_ ? 2 : 1;
    const std::size_t n = sphere_.size(), points = fft_.points(), h = set.weights.size(),
                      c = static_cast<std::size_t>(count), box = parts * points;
    if (h > 0 && (set.points != points || set.components != static_cast<int>(parts) || set.bands.size() != h * box))
        throw std::invalid_argument("the bands of the exchange on the grid of these, of as many components, finished");
    reserve_slot(slot);
    exchange_count_ = 0;
    if (count == 0) return 0.0;
    const Int3& grid = fft_.grid();
    KernelFrame frame{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j)
            frame.b[3 * i + j] = lattice_.b[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
        frame.n[i] = grid[static_cast<std::size_t>(i)];
    }
    frame.screening = screening;
    frame.cutoff = density_cutoff;
    // of augmentation: the projections of the bands here, the strengths d of
    // each band, the kernel on the sphere of the augmentation
    const std::size_t np = augmentation != nullptr ? static_cast<std::size_t>(projectors_) : 0;
    DeviceArray<Complex> projected(np * c), strengths(np * c);
    if (augmentation != nullptr) {
        frame.mask = augmentation->mask();
        if (np > 0) {
            project(psi, count, projected.data());
            strengths.zero();
        }
    }
    Vec3 kc{};
    for (int d = 0; d < 3; ++d)
        for (int j = 0; j < 3; ++j)
            kc[static_cast<std::size_t>(d)] += k_[static_cast<std::size_t>(j)] *
                                               lattice_.b[static_cast<std::size_t>(j)][static_cast<std::size_t>(d)];
    // the bands here in real space
    const int window = fft_.window_of(window_);
    DeviceArray<Complex> real_bands(c * box);
    for (int b = 0; b < count; ++b) {
        scatter_window(psi + parts * n * static_cast<std::size_t>(b), n, box_.data(), nullptr, static_cast<int>(parts),
                       real_bands.data() + box * static_cast<std::size_t>(b), fft_.grid(), window);
        fft_.to_real(real_bands.data() + box * static_cast<std::size_t>(b), static_cast<int>(parts), window);
    }
    // the runs of the bands of the set at one k-point
    std::vector<std::size_t> starts;
    for (std::size_t j = 0; j < h; ++j)
        if (j == 0 || set.kpoints[j][0] != set.kpoints[j - 1][0] || set.kpoints[j][1] != set.kpoints[j - 1][1] ||
            set.kpoints[j][2] != set.kpoints[j - 1][2])
            starts.push_back(j);
    starts.push_back(h);
    DeviceArray<double> w_d;
    w_d.assign(set.weights.data(), h);
    const std::size_t rows = parts * n;
    DeviceArray<Complex> wx(rows * c), pairs, acc(box);
    wx.zero();
    const std::size_t pstep = std::max<std::size_t>(1, std::min<std::size_t>(h, static_cast<std::size_t>(batch())));
    pairs.reserve(points * pstep);
    const double inverse_volume = 1.0 / lattice_.volume, per_point = 1.0 / static_cast<double>(points);
    const unsigned strain_grid = std::min<unsigned>(blocks(points), 1024u);
    DeviceArray<double> strain_partial(strain != nullptr ? 6 * static_cast<std::size_t>(strain_grid) : 0);
    std::vector<double> strain_host(strain_partial.size());
    // of a band group, W of a share of the bands on each process, summed
    const int lo = split() ? static_cast<int>(group_->first(c)) : 0,
              hi = split() ? static_cast<int>(group_->first(c, group_->rank() + 1)) : count;
    std::array<double, 6> own{};
    for (int i = lo; i < hi; ++i) {
        acc.zero();
        const Complex* bi = real_bands.data() + static_cast<std::size_t>(i) * box;
        for (std::size_t r = 0; r + 1 < starts.size(); ++r) {
            for (int d = 0; d < 3; ++d)
                frame.q[d] = kc[static_cast<std::size_t>(d)] - set.kpoints[starts[r]][static_cast<std::size_t>(d)];
            if (np > 0)
                augmentation->begin(Vec3{frame.q[0], frame.q[1], frame.q[2]},
                                    projected.data() + np * static_cast<std::size_t>(i));
            for (std::size_t first = starts[r]; first < starts[r + 1]; first += pstep) {
                const int m = static_cast<int>(std::min(pstep, starts[r + 1] - first));
                const std::size_t size = points * static_cast<std::size_t>(m);
                // the pair densities, of spinors summed over both components
                if (spinor_)
                    pair_spinor_kernel<<<blocks(size), kThreads>>>(points, m, set.bands.data() + first * box, bi,
                                                                   inverse_volume, pairs.data());
                else
                    pair_complex_kernel<<<blocks(size), kThreads>>>(points, m, set.bands.data() + first * points, bi,
                                                                    inverse_volume, pairs.data());
                fft_.to_reciprocal(pairs.data(), m, -1);
                if (np > 0)  // the pairs hold points times the pair densities
                    augmentation->add(set.conjugated.data() + first * np, m, static_cast<double>(points), pairs.data());
                if (strain != nullptr && weights[i] > 0.0) {
                    exchange_strain_q_kernel<<<strain_grid, kThreads>>>(points, m, frame, pairs.data(),
                                                                        w_d.data() + first, strain_partial.data());
                    check_cuda(cudaGetLastError(), "the strain of the exact exchange");
                    strain_partial.download(strain_host.data(), strain_host.size());
                    const double factor = weights[i] * lattice_.volume * per_point * per_point;
                    for (unsigned b = 0; b < strain_grid; ++b)
                        for (int p = 0; p < 6; ++p)
                            own[static_cast<std::size_t>(p)] += factor * strain_host[6 * b + static_cast<std::size_t>(p)];
                }
                kernel_q_kernel<<<blocks(size), kThreads>>>(points, m, frame, per_point, pairs.data());
                if (np > 0) augmentation->collect(pairs.data(), set.weighted.data() + first * np, m);
                fft_.to_real(pairs.data(), m, -1);
                if (spinor_)
                    exchange_sum_spinor<<<blocks(box), kThreads>>>(points, m, set.bands.data() + first * box,
                                                                   pairs.data(), w_d.data() + first, acc.data());
                else
                    exchange_sum_complex<<<blocks(points), kThreads>>>(points, m, set.bands.data() + first * points,
                                                                       pairs.data(), w_d.data() + first, acc.data());
                check_cuda(cudaGetLastError(), "the exact exchange");
            }
            if (np > 0)
                augmentation->finish(strengths.data() + np * static_cast<std::size_t>(i), weights[i],
                                     strain != nullptr && weights[i] > 0.0 ? &own : nullptr);
        }
        fft_.to_reciprocal(acc.data(), static_cast<int>(parts), window);
        gather_add(acc.data(), points, box_.data(), n, static_cast<int>(parts), per_point,
                   wx.data() + rows * static_cast<std::size_t>(i));
    }
    if (np > 0) {  // W -= beta d, d with the strengths that the pairs do not make
        augmentation->add_fixed(projected.data(), count, weights, strengths.data());
        const Complex minus = make_cuDoubleComplex(-1.0, 0.0), plus = make_cuDoubleComplex(1.0, 0.0);
        blas_.gemm(Op::N, Op::N, static_cast<int>(n), count, projectors_, minus, beta_.data(), static_cast<int>(n),
                   strengths.data(), projectors_, plus, wx.data(), static_cast<int>(rows));
    }
    slot_strengths_[static_cast<std::size_t>(slot)] = std::move(strengths);  // for the forces
    gather_shares(reinterpret_cast<double*>(wx.data()), 2 * rows * c, own, strain);
    const Complex one = make_cuDoubleComplex(1.0, 0.0), zero = make_cuDoubleComplex(0.0, 0.0);
    const int nn = static_cast<int>(rows);
    reserve_slot(slot);
    const std::size_t s_ = static_cast<std::size_t>(slot);
    const int kept_count = spin_count_[s_];
    const double share = strain == nullptr && kept_count > 0 ? exchange_kept_ : 0.0;
    if (h == 0 && share == 0.0) {  // a spin without electrons: no exchange
        spin_xi_[s_] = DeviceArray<Complex>();
        spin_count_[s_] = 0;
        exchange_fraction_ = fraction;
        use_exchange(slot);
        return 0.0;
    }
    double of_kept = 0.0;
    if (share != 0.0) {  // W = (1 - share) W - share xi (xi^H psi) of the operator before
        DeviceArray<Complex> y_d(static_cast<std::size_t>(kept_count) * c);
        blas_.gemm(Op::C, Op::N, kept_count, count, nn, one, spin_xi_[s_].data(), nn, psi, nn, zero, y_d.data(),
                   kept_count);
        blas_.gemm(Op::N, Op::N, nn, count, kept_count, make_cuDoubleComplex(-share, 0.0), spin_xi_[s_].data(), nn,
                   y_d.data(), kept_count, make_cuDoubleComplex(1.0 - share, 0.0), wx.data(), nn);
        std::vector<Complex> y(y_d.size());
        y_d.download(y.data(), y.size());
        for (std::size_t b = 0; b < c; ++b)
            for (std::size_t k = 0; k < static_cast<std::size_t>(kept_count); ++k) {
                const Complex v = y[b * static_cast<std::size_t>(kept_count) + k];
                of_kept -= weights[b] * (v.x * v.x + v.y * v.y);
            }
    }
    // M = psi^H W, -M = L L^H on the host, xi = W L^-H
    DeviceArray<Complex> m_d(c * c);
    blas_.gemm(Op::C, Op::N, count, count, nn, one, psi, nn, wx.data(), nn, zero, m_d.data(), count);
    std::vector<Complex> a(c * c);
    m_d.download(a.data(), a.size());
    double expectation = 0.0;
    for (std::size_t b = 0; b < c; ++b) expectation += weights[b] * a[b * c + b].x;
    using C = std::complex<double>;
    std::vector<C> l(c * c, C(0.0, 0.0));  // column-major, lower, of -M made Hermitian
    auto at = [&](std::size_t i2, std::size_t j) {  // -(M + M^H)/2
        const Complex x = a[j * c + i2], y = a[i2 * c + j];
        return -0.5 * (C(x.x, x.y) + C(y.x, -y.y));
    };
    for (std::size_t j = 0; j < c; ++j) {
        double d = at(j, j).real();
        for (std::size_t k = 0; k < j; ++k) d -= std::norm(l[k * c + j]);
        if (!(d > 0.0)) throw std::runtime_error("the exchange of the bands is not negative definite");
        const double root = std::sqrt(d);
        l[j * c + j] = root;
        for (std::size_t i2 = j + 1; i2 < c; ++i2) {
            C sum = at(i2, j);
            for (std::size_t k = 0; k < j; ++k) sum -= l[k * c + i2] * std::conj(l[k * c + j]);
            l[j * c + i2] = sum / root;
        }
    }
    // X = L^-1 (lower), R = X^H (upper)
    std::vector<C> x(c * c, C(0.0, 0.0));
    for (std::size_t col = 0; col < c; ++col)
        for (std::size_t i2 = col; i2 < c; ++i2) {
            C sum = i2 == col ? C(1.0, 0.0) : C(0.0, 0.0);
            for (std::size_t k = col; k < i2; ++k) sum -= l[k * c + i2] * x[col * c + k];
            x[col * c + i2] = sum / l[i2 * c + i2];
        }
    std::vector<Complex> r(c * c, make_cuDoubleComplex(0.0, 0.0));
    for (std::size_t i2 = 0; i2 < c; ++i2)
        for (std::size_t j = 0; j < c; ++j) {
            const C v = std::conj(x[i2 * c + j]);  // R(i2, j) = conj(X(j, i2))
            r[j * c + i2] = make_cuDoubleComplex(v.real(), v.imag());
        }
    DeviceArray<Complex> r_d;
    r_d.assign(r.data(), r.size());
    spin_xi_[s_].resize(rows * c);
    blas_.gemm(Op::N, Op::N, nn, count, count, one, wx.data(), nn, r_d.data(), count, zero, spin_xi_[s_].data(), nn);
    spin_count_[s_] = count;
    expectation += share * of_kept;
    share_exchange(reinterpret_cast<double*>(spin_xi_[s_].data()), 2 * rows * c, expectation);
    exchange_fraction_ = fraction;
    use_exchange(slot);
    return expectation;
}

double Hamiltonian::exchange_expectation(const Complex* psi, int count, const double* weights) {
    if (exchange_count_ == 0 || count == 0) return 0.0;
    if (spinor_ && split()) throw std::logic_error("the exchange of spinors on one process");
    // of a band group, the rows of this process of xi and of the bands; of
    // spinors the 2 n rows of both components
    const std::size_t whole = rows(), n = spinor_ ? whole : part_rows(), first = spinor_ ? 0 : part_first();
    const std::size_t products = static_cast<std::size_t>(exchange_count_) * static_cast<std::size_t>(count);
    exchange_work_.reserve(products);
    if (!gamma_) {  // complex bands: -sum_b w_b |xi^H psi_b|^2
        exchange_work_.reserve(2 * products);
        const Complex one = make_cuDoubleComplex(1.0, 0.0), zero = make_cuDoubleComplex(0.0, 0.0);
        blas_.gemm(Op::C, Op::N, exchange_count_, count, static_cast<int>(n), one, exchange_xi() + first,
                   static_cast<int>(whole), psi, static_cast<int>(n), zero,
                   reinterpret_cast<Complex*>(exchange_work_.data()), exchange_count_);
        sum_parts(exchange_work_.data(), 2 * products * sizeof(double));
        std::vector<Complex> y(static_cast<std::size_t>(exchange_count_) * static_cast<std::size_t>(count));
        exchange_work_.download(reinterpret_cast<double*>(y.data()), 2 * y.size());
        double out = 0.0;
        for (int b = 0; b < count; ++b) {
            double s = 0.0;
            for (int k = 0; k < exchange_count_; ++k) {
                const Complex v = y[static_cast<std::size_t>(b) * exchange_count_ + k];
                s += v.x * v.x + v.y * v.y;
            }
            out -= weights[b] * s;
        }
        return out;
    }
    const Complex* xi = exchange_xi();
    DeviceArray<Complex> rows;
    if (split()) {  // the rows of this process, packed
        rows.resize(std::max<std::size_t>(n * static_cast<std::size_t>(exchange_count_), 1));
        check_cuda(cudaMemcpy2D(rows.data(), n * sizeof(Complex), xi + first, whole * sizeof(Complex),
                                n * sizeof(Complex), static_cast<std::size_t>(exchange_count_),
                                cudaMemcpyDeviceToDevice),
                   "cudaMemcpy2D");
        xi = rows.data();
    }
    gamma_inner(blas_, n, xi, exchange_count_, psi, count, exchange_work_.data(), exchange_count_, 0.0, first == 0);
    sum_parts(exchange_work_.data(), products * sizeof(double));
    std::vector<double> y(products);
    exchange_work_.download(y.data(), y.size());
    double out = 0.0;
    for (int b = 0; b < count; ++b) {
        double s = 0.0;
        for (int k = 0; k < exchange_count_; ++k) {
            const double v = y[static_cast<std::size_t>(b) * exchange_count_ + k];
            s += v * v;
        }
        out -= weights[b] * s;
    }
    return out;
}

void Hamiltonian::apply_potential(const Complex* psi, Complex* hpsi, int count, const double* potential) {
    const std::size_t n = sphere_.size(), points = fft_.points();
    // the potential on the grid, in batches of bands
    const int step = std::min(batch(), count);
    boxes_.reserve(points * static_cast<std::size_t>(step));
    if (gamma_) {  // real transforms of real bands
        const std::size_t spectrum = fft_.spectrum();
        const int window = fft_.window_of(window_);
        values_.reserve(points * static_cast<std::size_t>(step));
        for (int first = 0; first < count; first += step) {
            const int m = std::min(step, count - first);
            const std::size_t offset = n * static_cast<std::size_t>(first);
            scatter_window(psi + offset, n, box_.data(), partner_.data(), m, boxes_.data(), spectrum_grid(), window);
            fft_.to_real(boxes_.data(), values_.data(), m, window);
            multiply_real_kernel<<<blocks(points * m), kThreads>>>(points, m, potential, values_.data());
            check_cuda(cudaGetLastError(), "the local potential");
            fft_.to_reciprocal(values_.data(), boxes_.data(), m, window);
            gather_add(boxes_.data(), spectrum, box_.data(), n, m, 1.0 / static_cast<double>(points), hpsi + offset);
        }
        return;
    }
    const int window = fft_.window_of(window_);
    for (int first = 0; first < count; first += step) {
        const int m = std::min(step, count - first);
        const std::size_t offset = n * static_cast<std::size_t>(first);
        scatter_window(psi + offset, n, box_.data(), nullptr, m, boxes_.data(), fft_.grid(), window);
        fft_.to_real(boxes_.data(), m, window);
        fft_.to_reciprocal(boxes_.data(), m, window, potential);  // V psi on the way
        gather_add(boxes_.data(), points, box_.data(), n, m, 1.0 / static_cast<double>(points), hpsi + offset);
    }
}

void Hamiltonian::set_tau_potential(const double* vtau) {
    meta_ = vtau != nullptr;
    if (!meta_) return;
    if (spinor_) throw std::logic_error("a meta-GGA of spinors is not yet");
    single_stale_ = true;
    const std::size_t points = fft_.points();
    tau_potential_.resize(points);
    check_cuda(cudaMemcpy(tau_potential_.data(), vtau, points * sizeof(double), cudaMemcpyDeviceToDevice),
               "cudaMemcpy of V_tau");
    const unsigned grid = std::min<unsigned>(blocks(points), 1024u);
    DeviceArray<double>& total = total_;
    total.reserve(static_cast<std::size_t>(grid) + 1);
    sum_kernel<<<grid, kThreads>>>(points, tau_potential_.data(), total.data());
    check_cuda(cudaGetLastError(), "the mean of V_tau");
    ordered_sums<1>(static_cast<int>(grid), total.data(), &mean_tau_potential_);
    mean_tau_potential_ /= static_cast<double>(points);
}

void Hamiltonian::add_tau(const Complex* psi, int count, const double* weights, double* tau) {
    MDAPY_SPAN("add_tau");
    const std::size_t n = sphere_.size();
    if (n == 0 || count == 0) return;
    if (spinor_) {  // of the charge: each component as a band of the spinor's weight
        const AsColumns columns(spinor_, component_columns_, count, weights, nullptr);
        add_tau(psi, 2 * count, columns.weights.data(), tau);
        return;
    }
    // tau = sum_b w_b / 2 sum_d |F^-1[i q_d psi_b]|^2 / Omega, the density of
    // the components of the gradient with half the weights
    const int step = std::min(batch(), count);
    gradients_.reserve(n * static_cast<std::size_t>(step));
    std::vector<double> half(static_cast<std::size_t>(count));
    for (int b = 0; b < count; ++b) half[static_cast<std::size_t>(b)] = 0.5 * weights[b];
    for (int first = 0; first < count; first += step) {
        const int m = std::min(step, count - first);
        const std::size_t size = n * static_cast<std::size_t>(m);
        for (int d = 0; d < 3; ++d) {
            times_iq_kernel<<<blocks(size), kThreads>>>(n, m, d, q_.data(), psi + n * static_cast<std::size_t>(first),
                                                        gradients_.data());
            check_cuda(cudaGetLastError(), "the gradient of the bands");
            add_density(gradients_.data(), m, half.data() + first, tau);
        }
    }
}

void Hamiltonian::meta_strain(const Complex* psi, int count, const double* weights, std::array<double, 6>& out) {
    MDAPY_SPAN("meta_strain");
    const std::size_t n = sphere_.size(), points = fft_.points();
    if (!meta_ || n == 0 || count == 0) return;
    // -sum_b w_b int V_tau Re(conj(d_a psi_b) d_b psi_b), on the grid: the
    // three components of the gradient of each band in real space
    const int step = std::max(1, std::min(batch() / 3, count));
    gradients_.reserve(n * static_cast<std::size_t>(step));
    const unsigned grid = std::min<unsigned>(blocks(points), 1024u);
    DeviceArray<double> partial(6 * static_cast<std::size_t>(grid)), w;
    w.upload(weights, static_cast<std::size_t>(count));
    std::vector<double> host(6 * static_cast<std::size_t>(grid));
    std::array<double, 6> sums{};
    const int window = fft_.window_of(window_);
    if (gamma_) {
        boxes_.reserve(points * static_cast<std::size_t>(3 * step));
        values_.reserve(points * static_cast<std::size_t>(3 * step));
    } else {
        boxes_.reserve(points * static_cast<std::size_t>(3 * step));
    }
    for (int first = 0; first < count; first += step) {
        const int m = std::min(step, count - first);
        for (int b = 0; b < m; ++b)
            for (int d = 0; d < 3; ++d) {
                const std::size_t slot = 3 * static_cast<std::size_t>(b) + static_cast<std::size_t>(d);
                times_iq_kernel<<<blocks(n), kThreads>>>(n, 1, d, q_.data(),
                                                         psi + n * static_cast<std::size_t>(first + b),
                                                         gradients_.data());
                check_cuda(cudaGetLastError(), "the gradient of the bands");
                if (gamma_) {
                    scatter_window(gradients_.data(), n, box_.data(), partner_.data(), 1,
                                   boxes_.data() + slot * fft_.spectrum(), spectrum_grid(), window);
                    fft_.to_real(boxes_.data() + slot * fft_.spectrum(), values_.data() + slot * points, 1, window);
                } else {
                    scatter_window(gradients_.data(), n, box_.data(), nullptr, 1, boxes_.data() + slot * points,
                                   fft_.grid(), window);
                    fft_.to_real(boxes_.data() + slot * points, 1, window);
                }
            }
        if (gamma_)
            meta_strain_kernel<double><<<grid, kThreads>>>(points, m, values_.data(), w.data() + first,
                                                           tau_potential_.data(), partial.data());
        else
            meta_strain_kernel<Complex><<<grid, kThreads>>>(points, m, boxes_.data(), w.data() + first,
                                                            tau_potential_.data(), partial.data());
        check_cuda(cudaGetLastError(), "the strain of the meta-GGA");
        partial.download(host.data(), host.size());
        for (unsigned i = 0; i < grid; ++i)
            for (int p = 0; p < 6; ++p) sums[static_cast<std::size_t>(p)] += host[6 * i + static_cast<std::size_t>(p)];
    }
    // the boxes hold sum_G c_G exp(i (k+G) r), the bands sqrt(Omega) of that
    for (int p = 0; p < 6; ++p) out[static_cast<std::size_t>(p)] -= sums[static_cast<std::size_t>(p)] / static_cast<double>(points);
}

void Hamiltonian::project(const Complex* psi, int count, Complex* p) {
    if (split()) throw std::logic_error("whole bands, with the plane waves split over a band group");
    MDAPY_SPAN("project");
    if (spiral_ && spinor_) {
        if (projectors_ == 0 || count == 0) return;
        spiral_project(blas_, beta_.data(), beta_down_.data(), static_cast<int>(sphere_.size()), projectors_, psi,
                       count, p);
        return;
    }
    if (spinor_) count *= 2;  // each component a column
    if (projectors_ == 0 || count == 0) return;
    const Complex one = make_cuDoubleComplex(1.0, 0.0), zero = make_cuDoubleComplex(0.0, 0.0);
    const int nn = static_cast<int>(sphere_.size());
    if (gamma_) {
        gamma_inner(blas_, sphere_.size(), beta_.data(), projectors_, psi, count, real(p), projectors_);
        return;
    }
    blas_.gemm(Op::C, Op::N, projectors_, count, nn, one, beta_.data(), nn, psi, nn, zero, p, projectors_);
}

namespace {
// out += beta (m p), m (projectors, projectors) on the device, block diagonal
// by the atoms, packed
void add_projected(Blas& blas, const Complex* beta, int n, int projectors, const Complex* m,
                   const Complex* p, int count, DeviceArray<Complex>& scaled, Complex* out, detail::RowBlocks b) {
    scaled.reserve(static_cast<std::size_t>(projectors) * static_cast<std::size_t>(count));
    const Complex one = make_cuDoubleComplex(1.0, 0.0);
    block_times(projectors, count, b, m, p, scaled.data());
    blas.gemm(Op::N, Op::N, n, count, projectors, one, beta, n, scaled.data(), projectors, one, out, n);
}

// the same of real m and p at Gamma
void add_projected_real(Blas& blas, const Complex* beta, std::size_t n, int projectors, const double* m,
                        const double* p, int count, DeviceArray<Complex>& scaled, Complex* out, detail::RowBlocks b) {
    scaled.reserve(static_cast<std::size_t>(projectors) * static_cast<std::size_t>(count));
    double* s = real(scaled.data());
    block_times(projectors, count, b, m, p, s);
    gamma_combine(blas, n, beta, projectors, s, projectors, count, 1.0, 1.0, out);
}
}  // namespace

void Hamiltonian::add_nonlocal(const Complex* p, int count, Complex* hpsi) {
    if (split()) throw std::logic_error("whole bands, with the plane waves split over a band group");
    MDAPY_SPAN("add_nonlocal");
    if (projectors_ == 0 || count == 0) return;
    if (spinor_ && spin_blocks_) {
        // D on spinors on each band's projections up and down, (2 P, count),
        // then beta on the 2 count columns of components
        const std::size_t np = static_cast<std::size_t>(projectors_);
        scaled_.reserve(2 * np * static_cast<std::size_t>(count));
        const Complex one = make_cuDoubleComplex(1.0, 0.0);
        const int nn = static_cast<int>(sphere_.size());
        spinor_block_times(projectors_, count, row_blocks(), spin_orbit_.data(), p, scaled_.data());
        if (spiral_ && spinor_) {
            spiral_combine(blas_, beta_.data(), beta_down_.data(), nn, projectors_, scaled_.data(), count, hpsi);
            return;
        }
        blas_.gemm(Op::N, Op::N, nn, 2 * count, projectors_, one, beta_.data(), nn, scaled_.data(), projectors_, one,
                   hpsi, nn);
        return;
    }
    if (spiral_ && spinor_) {  // D alike on both components, each on its projectors
        scaled_.reserve(2 * static_cast<std::size_t>(projectors_) * static_cast<std::size_t>(count));
        block_times(projectors_, 2 * count, row_blocks(), dmatrix_.data(), p, scaled_.data());
        spiral_combine(blas_, beta_.data(), beta_down_.data(), static_cast<int>(sphere_.size()), projectors_,
                       scaled_.data(), count, hpsi);
        return;
    }
    if (spinor_) count *= 2;  // D alike on both components
    if (gamma_) {
        add_projected_real(blas_, beta_.data(), sphere_.size(), projectors_, dreal_.data(), real(p), count, scaled_,
                           hpsi, row_blocks());
        return;
    }
    add_projected(blas_, beta_.data(), static_cast<int>(sphere_.size()), projectors_, dmatrix_.data(), p, count,
                  scaled_, hpsi, row_blocks());
}

void Hamiltonian::add_overlap(const Complex* p, int count, Complex* spsi) {
    if (split()) throw std::logic_error("whole bands, with the plane waves split over a band group");
    MDAPY_SPAN("add_overlap");
    if (!has_overlap_ || projectors_ == 0 || count == 0) return;
    if (spinor_ && spin_overlaps_) {  // as add_nonlocal, of q on spinors
        scaled_.reserve(2 * static_cast<std::size_t>(projectors_) * static_cast<std::size_t>(count));
        const Complex one = make_cuDoubleComplex(1.0, 0.0);
        const int nn = static_cast<int>(sphere_.size());
        spinor_block_times(projectors_, count, row_blocks(), spin_overlap_.data(), p, scaled_.data());
        if (spiral_ && spinor_) {
            spiral_combine(blas_, beta_.data(), beta_down_.data(), nn, projectors_, scaled_.data(), count, spsi);
            return;
        }
        blas_.gemm(Op::N, Op::N, nn, 2 * count, projectors_, one, beta_.data(), nn, scaled_.data(), projectors_, one,
                   spsi, nn);
        return;
    }
    if (spiral_ && spinor_) {  // q alike on both components, each on its projectors
        scaled_.reserve(2 * static_cast<std::size_t>(projectors_) * static_cast<std::size_t>(count));
        block_times(projectors_, 2 * count, row_blocks(), qmatrix_.data(), p, scaled_.data());
        spiral_combine(blas_, beta_.data(), beta_down_.data(), static_cast<int>(sphere_.size()), projectors_,
                       scaled_.data(), count, spsi);
        return;
    }
    if (spinor_) count *= 2;
    if (gamma_) {
        add_projected_real(blas_, beta_.data(), sphere_.size(), projectors_, qreal_.data(), real(p), count, scaled_,
                           spsi, row_blocks());
        return;
    }
    add_projected(blas_, beta_.data(), static_cast<int>(sphere_.size()), projectors_, qmatrix_.data(), p, count,
                  scaled_, spsi, row_blocks());
}

void Hamiltonian::overlap_projections(const Complex* p, int count, Complex* out) {
    MDAPY_SPAN("overlap_projections");
    if (projectors_ == 0 || count == 0) return;
    if (spinor_ && has_overlap_ && spin_overlaps_) {
        spinor_block_times(projectors_, count, row_blocks(), spin_overlap_.data(), p, out);
        return;
    }
    if (spinor_) count *= 2;
    if (!has_overlap_) {
        check_cuda(cudaMemset(out, 0, static_cast<std::size_t>(projectors_) * count * (gamma_ ? sizeof(double) : sizeof(Complex))),
                   "cudaMemset");
        return;
    }
    if (gamma_) {
        block_times(projectors_, count, row_blocks(), qreal_.data(), real(p), real(out));
        return;
    }
    block_times(projectors_, count, row_blocks(), qmatrix_.data(), p, out);
}

void Hamiltonian::set_group(const BandGroup* group) {
    if (spiral_ && group != nullptr && group->shared())
        throw std::invalid_argument("a spin spiral needs whole bands, not a band group");
    group_ = group;
    k_set_ = false;  // the projectors of the next k-point are those of the rows
    part_first_ = part_rows_ = 0;
}

void Hamiltonian::sum_parts(void* device, std::size_t bytes) const {
    if (split()) group_->sum(static_cast<double*>(device), bytes / sizeof(double));
}

void Hamiltonian::gather_shares(double* wx, std::size_t count, std::array<double, 6>& own,
                                std::array<double, 6>* strain) const {
    if (split()) {
        group_->sum(wx, count);
        if (strain != nullptr) group_->sum_host(own.data(), own.size());
    }
    if (strain != nullptr)
        for (std::size_t p = 0; p < own.size(); ++p) (*strain)[p] += own[p];
}

void Hamiltonian::share_exchange(double* xi, std::size_t count, double& expectation) const {
    if (!split()) return;
    group_->share(xi, count * sizeof(double));
    group_->share_host(&expectation, 1);
}

void Hamiltonian::project_part(const Complex* psi, int count, Complex* p) {
    MDAPY_SPAN("project");
    if (spinor_) count *= 2;  // each component a column of the rows
    if (projectors_ == 0 || count == 0) return;
    const std::size_t rows = part_rows();
    if (gamma_) {
        gamma_inner(blas_, rows, beta_.data(), projectors_, psi, count, real(p), projectors_, 0.0, part_first() == 0);
        return;
    }
    const Complex one = make_cuDoubleComplex(1.0, 0.0), zero_c = make_cuDoubleComplex(0.0, 0.0);
    const int r = static_cast<int>(rows);
    blas_.gemm(Op::C, Op::N, projectors_, count, r, one, beta_.data(), r, psi, r, zero_c, p, projectors_);
}

void Hamiltonian::add_nonlocal_part(const Complex* p, int count, Complex* hpsi) {
    MDAPY_SPAN("add_nonlocal");
    if (projectors_ == 0 || count == 0) return;
    if (spinor_ && spin_blocks_) {  // as add_nonlocal, on the rows
        scaled_.reserve(2 * static_cast<std::size_t>(projectors_) * static_cast<std::size_t>(count));
        const Complex one = make_cuDoubleComplex(1.0, 0.0);
        const int r = static_cast<int>(part_rows());
        spinor_block_times(projectors_, count, row_blocks(), spin_orbit_.data(), p, scaled_.data());
        blas_.gemm(Op::N, Op::N, r, 2 * count, projectors_, one, beta_.data(), r, scaled_.data(), projectors_, one,
                   hpsi, r);
        return;
    }
    if (spinor_) count *= 2;  // D alike on both components
    if (gamma_) {
        add_projected_real(blas_, beta_.data(), part_rows(), projectors_, dreal_.data(), real(p), count, scaled_, hpsi, row_blocks());
        return;
    }
    add_projected(blas_, beta_.data(), static_cast<int>(part_rows()), projectors_, dmatrix_.data(), p, count, scaled_,
                  hpsi, row_blocks());
}

void Hamiltonian::add_overlap_part(const Complex* p, int count, Complex* spsi) {
    MDAPY_SPAN("add_overlap");
    if (!has_overlap_ || projectors_ == 0 || count == 0) return;
    if (spinor_ && spin_overlaps_) {  // as add_nonlocal_part, of q on spinors
        scaled_.reserve(2 * static_cast<std::size_t>(projectors_) * static_cast<std::size_t>(count));
        const Complex one = make_cuDoubleComplex(1.0, 0.0);
        const int r = static_cast<int>(part_rows());
        spinor_block_times(projectors_, count, row_blocks(), spin_overlap_.data(), p, scaled_.data());
        blas_.gemm(Op::N, Op::N, r, 2 * count, projectors_, one, beta_.data(), r, scaled_.data(), projectors_, one,
                   spsi, r);
        return;
    }
    if (spinor_) count *= 2;
    if (gamma_) {
        add_projected_real(blas_, beta_.data(), part_rows(), projectors_, qreal_.data(), real(p), count, scaled_, spsi, row_blocks());
        return;
    }
    add_projected(blas_, beta_.data(), static_cast<int>(part_rows()), projectors_, qmatrix_.data(), p, count, scaled_,
                  spsi, row_blocks());
}

namespace {
// dp -= e qp of columns of projections (np, columns), e one value for each
// band of `per` columns
__global__ void shift_kernel(std::size_t np, std::size_t columns, int per, const double* e, const Complex* qp,
                             Complex* dp) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= np * columns) return;
    const double ev = e[(i / np) / static_cast<std::size_t>(per)];
    dp[i] = make_cuDoubleComplex(dp[i].x - ev * qp[i].x, dp[i].y - ev * qp[i].y);
}

__global__ void shift_real_kernel(std::size_t np, std::size_t columns, const double* e, const double* qp, double* dp) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= np * columns) return;
    dp[i] -= e[i / np] * qp[i];
}
}  // namespace

void Hamiltonian::nonlocal_strengths(const Complex* p, int count, Complex* dp) {
    MDAPY_SPAN("nonlocal_strengths");
    if (projectors_ == 0 || count == 0) return;
    if (spinor_ && spin_blocks_) {
        spinor_block_times(projectors_, count, row_blocks(), spin_orbit_.data(), p, dp);
        return;
    }
    const int columns = spinor_ ? 2 * count : count;  // D alike on both components
    if (gamma_) {
        block_times(projectors_, columns, row_blocks(), dreal_.data(), real(p), real(dp));
        return;
    }
    block_times(projectors_, columns, row_blocks(), dmatrix_.data(), p, dp);
}

void Hamiltonian::add_shifted_nonlocal(const Complex* p, int count, const double* energies, Complex* out) {
    if (split()) throw std::logic_error("whole bands, with the plane waves split over a band group");
    add_shifted(p, count, energies, out, sphere_.size());
}

void Hamiltonian::add_shifted_nonlocal_part(const Complex* p, int count, const double* energies, Complex* out) {
    add_shifted(p, count, energies, out, part_rows());
}

void Hamiltonian::add_shifted(const Complex* p, int count, const double* energies, Complex* out, std::size_t rows) {
    MDAPY_SPAN("add_shifted_nonlocal");
    if (projectors_ == 0 || count == 0 || rows == 0) return;
    const std::size_t np = static_cast<std::size_t>(projectors_);
    const std::size_t columns = (spinor_ ? 2 : 1) * static_cast<std::size_t>(count);
    const int c = static_cast<int>(columns), r = static_cast<int>(rows);
    scaled_.reserve(2 * np * columns);
    Complex* dp = scaled_.data();
    Complex* qp = dp + np * columns;
    if (gamma_) {
        double* d = real(dp);
        double* q = d + np * columns;
        block_times(projectors_, c, row_blocks(), dreal_.data(), real(p), d);
        if (has_overlap_) {
            block_times(projectors_, c, row_blocks(), qreal_.data(), real(p), q);
            shift_real_kernel<<<blocks(np * columns), kThreads>>>(np, columns, energies, q, d);
            check_cuda(cudaGetLastError(), "D - e q on the projections");
        }
        gamma_combine(blas_, rows, beta_.data(), projectors_, d, projectors_, c, 1.0, 1.0, out);
        return;
    }
    if (spinor_ && spin_blocks_)
        spinor_block_times(projectors_, count, row_blocks(), spin_orbit_.data(), p, dp);
    else
        block_times(projectors_, c, row_blocks(), dmatrix_.data(), p, dp);
    if (has_overlap_) {
        if (spinor_ && spin_overlaps_)
            spinor_block_times(projectors_, count, row_blocks(), spin_overlap_.data(), p, qp);
        else
            block_times(projectors_, c, row_blocks(), qmatrix_.data(), p, qp);
        shift_kernel<<<blocks(np * columns), kThreads>>>(np, columns, spinor_ ? 2 : 1, energies, qp, dp);
        check_cuda(cudaGetLastError(), "D - e q on the projections");
    }
    if (spiral_ && spinor_) {
        spiral_combine(blas_, beta_.data(), beta_down_.data(), r, projectors_, dp, count, out);
        return;
    }
    const Complex one = make_cuDoubleComplex(1.0, 0.0);
    blas_.gemm(Op::N, Op::N, r, c, projectors_, one, beta_.data(), r, dp, projectors_, one, out, r);
}

void Hamiltonian::apply(const Complex* psi, Complex* hpsi, int count) {
    apply_local(psi, hpsi, count);
    if (projectors_ == 0 || sphere_.size() == 0 || count == 0) return;
    // the projectors: P = beta^H psi, H psi += beta D P
    projections_.reserve(static_cast<std::size_t>(projections()) * static_cast<std::size_t>(count));
    project(psi, count, projections_.data());
    add_nonlocal(projections_.data(), count, hpsi);
}

void Hamiltonian::project_gradient(const Complex* psi, int count, int d) {
    const std::size_t n = sphere_.size(), np = static_cast<std::size_t>(projectors_);
    dbeta_.reserve(n * np);
    projector_gradient_kernel<<<blocks(n * np), kThreads>>>(n, projectors_, miller_.data(), reciprocal_,
                                                            columns_.data(), tables_.data(), d, dbeta_.data());
    check_cuda(cudaGetLastError(), "the derivatives of the projectors");
    const Complex one = make_cuDoubleComplex(1.0, 0.0), zero = make_cuDoubleComplex(0.0, 0.0);
    const int nn = static_cast<int>(n);
    projections_.reserve(np * static_cast<std::size_t>(count));
    dprojections_.reserve(np * static_cast<std::size_t>(count));
    blas_.gemm(Op::C, Op::N, projectors_, count, nn, one, beta_.data(), nn, psi, nn, zero, projections_.data(),
               projectors_);
    blas_.gemm(Op::C, Op::N, projectors_, count, nn, one, dbeta_.data(), nn, psi, nn, zero, dprojections_.data(),
               projectors_);
}

void Hamiltonian::apply_velocity(const Complex* psi, Complex* out, int count, int d, const double* energies) {
    if (split() || gamma_ || spinor_)
        throw std::logic_error("the velocity of whole complex bands of one component");
    // the columns of DFT+U hold S phi, whose S changes with k too
    if (hubbard_overlap()) throw std::logic_error("the velocity of DFT+U with an overlap");
    if (has_overlap_ && energies == nullptr)
        throw std::invalid_argument("the velocity of ultrasoft bands needs their energies");
    if (d < 0 || d > 2) throw std::invalid_argument("a Cartesian direction 0, 1 or 2");
    MDAPY_SPAN("apply_velocity");
    const std::size_t n = sphere_.size();
    if (n == 0 || count == 0) return;
    times_q_kernel<<<blocks(n * static_cast<std::size_t>(count)), kThreads>>>(n, count, d, q_.data(), psi, out);
    check_cuda(cudaGetLastError(), "the velocity");
    if (projectors_ == 0) return;
    project_gradient(psi, count, d);
    const int nn = static_cast<int>(n);
    if (!has_overlap_) {
        add_projected(blas_, dbeta_.data(), nn, projectors_, dmatrix_.data(), projections_.data(), count, scaled_, out, row_blocks());
        add_projected(blas_, beta_.data(), nn, projectors_, dmatrix_.data(), dprojections_.data(), count, scaled_, out, row_blocks());
        return;
    }
    // (D - e q) in place of D
    const std::size_t np = static_cast<std::size_t>(projectors_), m = static_cast<std::size_t>(count);
    const Complex one = make_cuDoubleComplex(1.0, 0.0);
    band_energies_.upload(energies, m);
    scaled_.reserve(2 * np * m);
    Complex *dp = scaled_.data(), *qp = dp + np * m;
    auto add = [&](const Complex* beta, const Complex* p) {
        block_times(projectors_, count, row_blocks(), dmatrix_.data(), p, dp);
        block_times(projectors_, count, row_blocks(), qmatrix_.data(), p, qp);
        shift_kernel<<<blocks(np * m), kThreads>>>(np, m, 1, band_energies_.data(), qp, dp);
        check_cuda(cudaGetLastError(), "D - e q on the projections");
        blas_.gemm(Op::N, Op::N, nn, count, projectors_, one, beta, nn, dp, projectors_, one, out, nn);
    };
    add(dbeta_.data(), projections_.data());
    add(beta_.data(), dprojections_.data());
}

void Hamiltonian::apply_dipole(const Complex* psi, Complex* out, int count, int d) {
    if (split() || gamma_ || spinor_) throw std::logic_error("the dipole of whole complex bands of one component");
    if (hubbard_overlap()) throw std::logic_error("the dipole of DFT+U with an overlap");
    if (d < 0 || d > 2) throw std::invalid_argument("a Cartesian direction 0, 1 or 2");
    const std::size_t n = sphere_.size();
    if (n == 0 || count == 0) return;
    check_cuda(cudaMemset(out, 0, n * static_cast<std::size_t>(count) * sizeof(Complex)), "cudaMemset");
    if (!has_overlap_ || projectors_ == 0) return;
    if (dipoles_.size() != 3 * packed_) throw std::invalid_argument("the dipoles of the augmentation are not set");
    MDAPY_SPAN("apply_dipole");
    project_gradient(psi, count, d);
    const std::size_t np = static_cast<std::size_t>(projectors_);
    const int nn = static_cast<int>(n), size = static_cast<int>(np);
    scaled_.reserve(2 * np * static_cast<std::size_t>(count));
    Complex *qp = scaled_.data(), *x = qp + np * static_cast<std::size_t>(count);
    block_times(size, count, row_blocks(), qmatrix_.data(), dprojections_.data(), qp);
    block_times(size, count, row_blocks(), dipoles_.data() + static_cast<std::size_t>(d) * packed_,
                projections_.data(), x);
    const Complex one = make_cuDoubleComplex(1.0, 0.0), i = make_cuDoubleComplex(0.0, 1.0);
    blas_.gemm(Op::N, Op::N, nn, count, size, i, beta_.data(), nn, qp, size, one, out, nn);
    blas_.gemm(Op::N, Op::N, nn, count, size, one, beta_.data(), nn, x, size, one, out, nn);
}

void Hamiltonian::add_dipole_forces(const Complex* psi, int count, const double* weights, int d,
                                    std::vector<double>& forces) {
    if (split() || gamma_ || spinor_) throw std::logic_error("the dipole of whole complex bands of one component");
    if (hubbard_overlap()) throw std::logic_error("the dipole of DFT+U with an overlap");
    if (d < 0 || d > 2) throw std::invalid_argument("a Cartesian direction 0, 1 or 2");
    if (forces.size() != 3 * atoms_.size()) throw std::invalid_argument("forces are (atoms, 3)");
    const std::size_t n = sphere_.size(), np = static_cast<std::size_t>(projectors_),
                      m = static_cast<std::size_t>(count);
    if (n == 0 || m == 0 || np == 0 || !has_overlap_) return;
    if (dipoles_.size() != 3 * packed_) throw std::invalid_argument("the dipoles of the augmentation are not set");
    // with P = <beta|psi>, P' = <dbeta|psi>, B and B' the same of (k+G)_g psi,
    // Re <psi|dC/dtau_g|psi> = Re conj(B) q P' - Re conj(P) q B' + 2 Im conj(B) d P
    project_gradient(psi, count, d);
    const std::size_t size = np * m;
    DeviceArray<Complex> qpsi(n * m), work(size);
    std::vector<Complex> qp(size), qdp(size), dp(size), b(size), db(size);
    block_times(projectors_, count, row_blocks(), qmatrix_.data(), projections_.data(), work.data());
    work.download(qp.data(), size);
    block_times(projectors_, count, row_blocks(), qmatrix_.data(), dprojections_.data(), work.data());
    work.download(qdp.data(), size);
    block_times(projectors_, count, row_blocks(), dipoles_.data() + static_cast<std::size_t>(d) * packed_,
                projections_.data(), work.data());
    work.download(dp.data(), size);
    const Complex one = make_cuDoubleComplex(1.0, 0.0), zero = make_cuDoubleComplex(0.0, 0.0);
    const int nn = static_cast<int>(n);
    for (int g = 0; g < 3; ++g) {
        times_q_kernel<<<blocks(n * m), kThreads>>>(n, count, g, q_.data(), psi, qpsi.data());
        check_cuda(cudaGetLastError(), "k+G times the bands");
        blas_.gemm(Op::C, Op::N, projectors_, count, nn, one, beta_.data(), nn, qpsi.data(), nn, zero, work.data(),
                   projectors_);
        work.download(b.data(), size);
        blas_.gemm(Op::C, Op::N, projectors_, count, nn, one, dbeta_.data(), nn, qpsi.data(), nn, zero, work.data(),
                   projectors_);
        work.download(db.data(), size);
        for (std::size_t a = 0; a < atoms_.size(); ++a) {
            const std::size_t first = static_cast<std::size_t>(blocks_[2 * a]),
                              width = static_cast<std::size_t>(blocks_[2 * a + 1]);
            double total = 0.0;
            for (std::size_t v = 0; v < m; ++v)
                for (std::size_t j = v * np + first; j < v * np + first + width; ++j)
                    total += weights[v] * (b[j].x * qdp[j].x + b[j].y * qdp[j].y - qp[j].x * db[j].x -
                                           qp[j].y * db[j].y + 2.0 * (b[j].x * dp[j].y - b[j].y * dp[j].x));
            forces[3 * a + static_cast<std::size_t>(g)] -= total;
        }
    }
}

void Hamiltonian::times_wave_vector(const Complex* psi, Complex* out, int count, int d) {
    if (split() || gamma_ || spinor_) throw std::logic_error("whole complex bands of one component");
    if (d < 0 || d > 2) throw std::invalid_argument("a Cartesian direction 0, 1 or 2");
    const std::size_t n = sphere_.size();
    if (n == 0 || count == 0) return;
    times_q_kernel<<<blocks(n * static_cast<std::size_t>(count)), kThreads>>>(n, count, d, q_.data(), psi, out);
    check_cuda(cudaGetLastError(), "the wave vectors of the bands");
}

namespace {
void whole_complex(const Hamiltonian& a, const Hamiltonian& b) {
    if (a.split() || b.split() || a.gamma() || b.gamma() || a.spinor() || b.spinor())
        throw std::logic_error("a perturbation on whole complex bands of one component");
}
}  // namespace

void Hamiltonian::add_potentials_from(Hamiltonian& from, const Complex* psi, int count, const Complex* potentials,
                                      int periods, Complex* out) {
    whole_complex(*this, from);
    if (from.grid_ != grid_) throw std::invalid_argument("the bands of k and of k+q on the same grid");
    MDAPY_SPAN("add_potentials_from");
    const std::size_t n = sphere_.size(), m = from.sphere_.size(), points = fft_.points();
    if (n == 0 || m == 0 || count == 0 || periods == 0) return;
    // the bands in batches, and with each as many potentials as the boxes hold
    const int step = std::min(batch(), count), many = std::max(1, std::min(batch() / step, periods));
    boxes_.reserve(points * static_cast<std::size_t>(step) * static_cast<std::size_t>(many));
    held_.reserve(points * static_cast<std::size_t>(step));
    const int window_k = fft_.window_of(from.window_), window_q = fft_.window_of(window_);
    for (int first = 0; first < count; first += step) {
        const int c = std::min(step, count - first);
        scatter_window(psi + m * static_cast<std::size_t>(first), m, from.box_.data(), nullptr, c, held_.data(),
                       fft_.grid(), window_k);
        fft_.to_real(held_.data(), c, window_k);
        for (int p = 0; p < periods; p += many) {
            const int some = std::min(many, periods - p);
            multiply_complex_kernel<<<blocks(points * static_cast<std::size_t>(c) * static_cast<std::size_t>(some)),
                                      kThreads>>>(points, c, some, potentials + static_cast<std::size_t>(p) * points,
                                                  held_.data(), boxes_.data());
            check_cuda(cudaGetLastError(), "the potential of a perturbation");
            fft_.to_reciprocal(boxes_.data(), c * some, window_q);
            if (c == count) {  // the columns of these potentials follow one another
                gather_add(boxes_.data(), points, box_.data(), n, c * some, 1.0 / static_cast<double>(points),
                           out + n * static_cast<std::size_t>(p) * static_cast<std::size_t>(count));
                continue;
            }
            for (int j = 0; j < some; ++j)
                gather_add(boxes_.data() + points * static_cast<std::size_t>(j) * static_cast<std::size_t>(c), points,
                           box_.data(), n, c, 1.0 / static_cast<double>(points),
                           out + n * (static_cast<std::size_t>(p + j) * static_cast<std::size_t>(count) +
                                      static_cast<std::size_t>(first)));
        }
    }
}

void Hamiltonian::add_transition_densities(Hamiltonian& from, const Complex* psi, const Complex* dpsi, int count,
                                           int periods, const double* weights, Complex* dn) {
    whole_complex(*this, from);
    if (from.grid_ != grid_) throw std::invalid_argument("the bands of k and of k+q on the same grid");
    MDAPY_SPAN("add_transition_densities");
    const std::size_t n = sphere_.size(), m = from.sphere_.size(), points = fft_.points();
    if (n == 0 || m == 0 || count == 0 || periods == 0) return;
    const int step = std::min(batch(), count), many = std::max(1, std::min(batch() / step, periods));
    boxes_.reserve(points * static_cast<std::size_t>(step) * static_cast<std::size_t>(many));
    held_.reserve(points * static_cast<std::size_t>(step));
    weights_.assign(weights, static_cast<std::size_t>(count));
    const int window_k = fft_.window_of(from.window_), window_q = fft_.window_of(window_);
    for (int first = 0; first < count; first += step) {
        const int c = std::min(step, count - first);
        scatter_window(psi + m * static_cast<std::size_t>(first), m, from.box_.data(), nullptr, c, held_.data(),
                       fft_.grid(), window_k);
        fft_.to_real(held_.data(), c, window_k);
        for (int p = 0, some = 0; p < periods; p += some) {
            // of every band in one batch, the columns of these periods follow one another
            some = c == count ? std::min(many, periods - p) : 1;
            scatter_window(dpsi + n * (static_cast<std::size_t>(p) * static_cast<std::size_t>(count) +
                                       static_cast<std::size_t>(first)),
                           n, box_.data(), nullptr, c * some, boxes_.data(), fft_.grid(), window_q);
            fft_.to_real(boxes_.data(), c * some, window_q);
            transition_kernel<<<blocks(points * static_cast<std::size_t>(some)), kThreads>>>(
                points, c, some, held_.data(), boxes_.data(), weights_.data() + first, 1.0 / lattice_.volume,
                dn + static_cast<std::size_t>(p) * points);
            check_cuda(cudaGetLastError(), "the change of the density");
        }
    }
}

void Hamiltonian::add_potential(const Complex* psi, Complex* out, int count, const double* potential) {
    if (split() || gamma_ || spinor_) throw std::logic_error("a potential on whole complex bands of one component");
    MDAPY_SPAN("add_potential");
    if (sphere_.size() == 0 || count == 0) return;
    apply_potential(psi, out, count, potential);
}


void Hamiltonian::single() {
    if (spiral_) throw std::logic_error("a spin spiral is of double precision");
    if (!single_stale_) return;
    const std::size_t n = sphere_.size(), points = fft_.points(), np = static_cast<std::size_t>(projectors_);
    kinetic_f_.resize(n);
    if (n > 0) round_real_kernel<<<blocks(n), kThreads>>>(n, kinetic_.data(), kinetic_f_.data());
    // of spinors V, Bx, By and Bz
    const std::size_t functions = (spinor_ ? 4 : 1) * points;
    potential_f_.resize(functions);
    if (potential_.size() == functions)
        round_real_kernel<<<blocks(functions), kThreads>>>(functions, potential_.data(), potential_f_.data());
    if (meta_ && tau_potential_.size() == points) {
        tau_potential_f_.resize(points);
        round_real_kernel<<<blocks(points), kThreads>>>(points, tau_potential_.data(), tau_potential_f_.data());
    }
    const std::size_t packed = packed_;  // D and q, packed
    if (spinor_ && spin_blocks_ && packed > 0 && spin_orbit_.size() == 4 * packed) {
        spin_orbit_f_.resize(4 * packed);
        round_complex_kernel<<<blocks(4 * packed), kThreads>>>(4 * packed, spin_orbit_.data(), spin_orbit_f_.data());
    }
    if (spinor_ && spin_overlaps_ && packed > 0 && spin_overlap_.size() == 4 * packed) {
        spin_overlap_f_.resize(4 * packed);
        round_complex_kernel<<<blocks(4 * packed), kThreads>>>(4 * packed, spin_overlap_.data(),
                                                               spin_overlap_f_.data());
    }
    if (np > 0) {
        beta_f_.resize(n * np);
        if (n > 0) round_complex_kernel<<<blocks(n * np), kThreads>>>(n * np, beta_.data(), beta_f_.data());
        if (dmatrix_.size() == packed) {
            dmatrix_f_.resize(packed);
            round_complex_kernel<<<blocks(packed), kThreads>>>(packed, dmatrix_.data(), dmatrix_f_.data());
        }
        if (has_overlap_ && qmatrix_.size() == packed) {
            qmatrix_f_.resize(packed);
            round_complex_kernel<<<blocks(packed), kThreads>>>(packed, qmatrix_.data(), qmatrix_f_.data());
        }
        if (gamma_ && dreal_.size() == packed) {
            dreal_f_.resize(packed);
            round_real_kernel<<<blocks(packed), kThreads>>>(packed, dreal_.data(), dreal_f_.data());
        }
        if (gamma_ && has_overlap_ && qreal_.size() == packed) {
            qreal_f_.resize(packed);
            round_real_kernel<<<blocks(packed), kThreads>>>(packed, qreal_.data(), qreal_f_.data());
        }
    }
    if (exchange_count_ > 0) {  // the compressed exact exchange in use
        const std::size_t exchange_xi_size = spin_xi_[static_cast<std::size_t>(exchange_slot_)].size();
        exchange_xi_f_.resize(exchange_xi_size);
        round_complex_kernel<<<blocks(exchange_xi_size), kThreads>>>(exchange_xi_size, exchange_xi(),
                                                                        exchange_xi_f_.data());
    }
    check_cuda(cudaGetLastError(), "the single-precision Hamiltonian");
    single_stale_ = false;
}

void Hamiltonian::apply_local(const cuComplex* psi, cuComplex* hpsi, int count) {
    MDAPY_SPAN("apply_local");
    const std::size_t n = sphere_.size(), points = fft_.points();
    if (n == 0 || count == 0) return;
    // the exact exchange as in double precision, of xi rounded: -fraction xi
    // (xi^T psi) of real bands, -fraction xi (xi^H psi) of complex ones of
    // rows rows
    auto add_exchange = [&](std::size_t rows) {
        if (exchange_count_ == 0) return;
        const std::size_t products = static_cast<std::size_t>(exchange_count_) * static_cast<std::size_t>(count);
        const float fraction = static_cast<float>(exchange_fraction_);
        if (gamma_) {
            exchange_work_f_.reserve(products);
            gamma_inner(blas_, rows, exchange_xi_f_.data(), exchange_count_, psi, count, exchange_work_f_.data(),
                        exchange_count_);
            gamma_combine(blas_, rows, exchange_xi_f_.data(), exchange_count_, exchange_work_f_.data(), exchange_count_,
                          count, -fraction, 1.0f, hpsi);
            return;
        }
        exchange_work_f_.reserve(2 * products);
        cuComplex* work = reinterpret_cast<cuComplex*>(exchange_work_f_.data());
        const cuComplex one = make_cuComplex(1.0f, 0.0f), zero = make_cuComplex(0.0f, 0.0f),
                        minus = make_cuComplex(-fraction, 0.0f);
        const int nn = static_cast<int>(rows);
        blas_.gemm(Op::C, Op::N, exchange_count_, count, nn, one, exchange_xi_f_.data(), nn, psi, nn, zero, work,
                   exchange_count_);
        blas_.gemm(Op::N, Op::N, nn, count, exchange_count_, minus, exchange_xi_f_.data(), nn, work, exchange_count_,
                   one, hpsi, nn);
    };
    if (spinor_) {  // 2 count columns of n, up and down in turn, as in double precision
        if (potential_.size() != 4 * points) throw std::logic_error("no potential set");
        single();
        kinetic_single_kernel<<<blocks(2 * n * count), kThreads>>>(n, 2 * count, kinetic_f_.data(), psi, hpsi);
        check_cuda(cudaGetLastError(), "the kinetic energy");
        // boxes of half the size of those of double precision: as many spinors as bands there
        const int step = std::max(1, std::min(batch(), count));
        boxes_f_.reserve(2 * points * static_cast<std::size_t>(step));
        const int window = fft_.window_of(window_);
        for (int first = 0; first < count; first += step) {
            const int m = std::min(step, count - first);
            const std::size_t offset = 2 * n * static_cast<std::size_t>(first);
            scatter_window(psi + offset, n, box_.data(), nullptr, 2 * m, boxes_f_.data(), fft_.grid(), window);
            fft_.to_real(boxes_f_.data(), 2 * m, window);
            spinor_potential_single_kernel<<<blocks(points * m), kThreads>>>(points, m, potential_f_.data(),
                                                                             boxes_f_.data());
            check_cuda(cudaGetLastError(), "the potential of the spinors");
            fft_.to_reciprocal(boxes_f_.data(), 2 * m, window);
            gather_add(boxes_f_.data(), points, box_.data(), n, 2 * m, 1.0f / static_cast<float>(points),
                       hpsi + offset);
        }
        add_exchange(2 * n);
        return;
    }
    if (potential_.size() != points) throw std::logic_error("no potential set");
    single();
    kinetic_single_kernel<<<blocks(n * count), kThreads>>>(n, count, kinetic_f_.data(), psi, hpsi);
    check_cuda(cudaGetLastError(), "the kinetic energy");
    apply_potential(psi, hpsi, count, potential_f_.data());
    add_exchange(n);
    if (meta_) {  // -1/2 div(V_tau grad psi), as in double precision
        const int step = std::min(2 * batch(), count);
        gradients_f_.reserve(2 * n * static_cast<std::size_t>(step));
        cuComplex* in = gradients_f_.data();
        cuComplex* out = gradients_f_.data() + n * static_cast<std::size_t>(step);
        for (int first = 0; first < count; first += step) {
            const int m = std::min(step, count - first);
            const std::size_t offset = n * static_cast<std::size_t>(first), size = n * static_cast<std::size_t>(m);
            for (int d = 0; d < 3; ++d) {
                times_iq_single_kernel<<<blocks(size), kThreads>>>(n, m, d, q_.data(), psi + offset, in);
                check_cuda(cudaMemsetAsync(out, 0, size * sizeof(cuComplex), cudaStreamPerThread),
                           "cudaMemsetAsync");
                apply_potential(in, out, m, tau_potential_f_.data());
                add_iq_single_kernel<<<blocks(size), kThreads>>>(n, m, d, q_.data(), -0.5f, out, hpsi + offset);
                check_cuda(cudaGetLastError(), "the meta-GGA term");
            }
        }
    }
    if (gamma_) gamma_clean(n, count, hpsi);
}

void Hamiltonian::apply_potential(const cuComplex* psi, cuComplex* hpsi, int count, const float* potential) {
    const std::size_t n = sphere_.size(), points = fft_.points();
    // boxes of half the size of those of double precision, twice the bands
    const int step = std::min(2 * batch(), count);
    boxes_f_.reserve(points * static_cast<std::size_t>(step));
    const int window = fft_.window_of(window_);
    if (gamma_) {  // real transforms of real bands
        const std::size_t spectrum = fft_.spectrum();
        values_f_.reserve(points * static_cast<std::size_t>(step));
        for (int first = 0; first < count; first += step) {
            const int m = std::min(step, count - first);
            const std::size_t offset = n * static_cast<std::size_t>(first);
            scatter_window(psi + offset, n, box_.data(), partner_.data(), m, boxes_f_.data(), spectrum_grid(), window);
            fft_.to_real(boxes_f_.data(), values_f_.data(), m, window);
            multiply_real_single_kernel<<<blocks(points * m), kThreads>>>(points, m, potential, values_f_.data());
            check_cuda(cudaGetLastError(), "the local potential");
            fft_.to_reciprocal(values_f_.data(), boxes_f_.data(), m, window);
            gather_add(boxes_f_.data(), spectrum, box_.data(), n, m, 1.0f / static_cast<float>(points), hpsi + offset);
        }
        return;
    }
    for (int first = 0; first < count; first += step) {
        const int m = std::min(step, count - first);
        const std::size_t offset = n * static_cast<std::size_t>(first);
        scatter_window(psi + offset, n, box_.data(), nullptr, m, boxes_f_.data(), fft_.grid(), window);
        fft_.to_real(boxes_f_.data(), m, window);
        fft_.to_reciprocal(boxes_f_.data(), m, window, potential);  // V psi on the way
        gather_add(boxes_f_.data(), points, box_.data(), n, m, 1.0f / static_cast<float>(points), hpsi + offset);
    }
}

void Hamiltonian::project(const cuComplex* psi, int count, cuComplex* p) {
    MDAPY_SPAN("project");
    if (projectors_ == 0 || count == 0) return;
    single();
    if (spinor_) count *= 2;  // each component a column
    if (gamma_) {
        gamma_inner(blas_, sphere_.size(), beta_f_.data(), projectors_, psi, count, real(p), projectors_);
        return;
    }
    const cuComplex one = make_cuComplex(1.0f, 0.0f), zero = make_cuComplex(0.0f, 0.0f);
    const int nn = static_cast<int>(sphere_.size());
    blas_.gemm(Op::C, Op::N, projectors_, count, nn, one, beta_f_.data(), nn, psi, nn, zero, p, projectors_);
}

namespace {
// out += beta (m p) in single precision
void add_projected(Blas& blas, const cuComplex* beta, int n, int projectors, const cuComplex* m,
                   const cuComplex* p, int count, DeviceArray<cuComplex>& scaled, cuComplex* out,
                   detail::RowBlocks b) {
    scaled.reserve(static_cast<std::size_t>(projectors) * static_cast<std::size_t>(count));
    const cuComplex one = make_cuComplex(1.0f, 0.0f);
    block_times(projectors, count, b, m, p, scaled.data());
    blas.gemm(Op::N, Op::N, n, count, projectors, one, beta, n, scaled.data(), projectors, one, out, n);
}

// the same of real m and p at Gamma
void add_projected_real(Blas& blas, const cuComplex* beta, std::size_t n, int projectors, const float* m,
                        const float* p, int count, DeviceArray<cuComplex>& scaled, cuComplex* out,
                        detail::RowBlocks b) {
    scaled.reserve(static_cast<std::size_t>(projectors) * static_cast<std::size_t>(count));
    float* s = real(scaled.data());
    block_times(projectors, count, b, m, p, s);
    gamma_combine(blas, n, beta, projectors, s, projectors, count, 1.0f, 1.0f, out);
}
}  // namespace

void Hamiltonian::add_nonlocal(const cuComplex* p, int count, cuComplex* hpsi) {
    MDAPY_SPAN("add_nonlocal");
    if (projectors_ == 0 || count == 0) return;
    single();
    if (spinor_ && spin_blocks_) {  // as in double precision
        const std::size_t np = static_cast<std::size_t>(projectors_);
        scaled_f_.reserve(2 * np * static_cast<std::size_t>(count));
        const cuComplex one = make_cuComplex(1.0f, 0.0f);
        const int nn = static_cast<int>(sphere_.size());
        spinor_block_times(projectors_, count, row_blocks(), spin_orbit_f_.data(), p, scaled_f_.data());
        blas_.gemm(Op::N, Op::N, nn, 2 * count, projectors_, one, beta_f_.data(), nn, scaled_f_.data(), projectors_,
                   one, hpsi, nn);
        return;
    }
    if (spinor_) count *= 2;  // D alike on both components
    if (gamma_) {
        add_projected_real(blas_, beta_f_.data(), sphere_.size(), projectors_, dreal_f_.data(), real(p), count,
                           scaled_f_, hpsi, row_blocks());
        return;
    }
    add_projected(blas_, beta_f_.data(), static_cast<int>(sphere_.size()), projectors_, dmatrix_f_.data(), p, count,
                  scaled_f_, hpsi, row_blocks());
}

void Hamiltonian::add_overlap(const cuComplex* p, int count, cuComplex* spsi) {
    MDAPY_SPAN("add_overlap");
    if (!has_overlap_ || projectors_ == 0 || count == 0) return;
    single();
    if (spinor_ && spin_overlaps_) {  // as in double precision
        scaled_f_.reserve(2 * static_cast<std::size_t>(projectors_) * static_cast<std::size_t>(count));
        const cuComplex one = make_cuComplex(1.0f, 0.0f);
        const int nn = static_cast<int>(sphere_.size());
        spinor_block_times(projectors_, count, row_blocks(), spin_overlap_f_.data(), p, scaled_f_.data());
        blas_.gemm(Op::N, Op::N, nn, 2 * count, projectors_, one, beta_f_.data(), nn, scaled_f_.data(), projectors_,
                   one, spsi, nn);
        return;
    }
    if (spinor_) count *= 2;
    if (gamma_) {
        add_projected_real(blas_, beta_f_.data(), sphere_.size(), projectors_, qreal_f_.data(), real(p), count,
                           scaled_f_, spsi, row_blocks());
        return;
    }
    add_projected(blas_, beta_f_.data(), static_cast<int>(sphere_.size()), projectors_, qmatrix_f_.data(), p, count,
                  scaled_f_, spsi, row_blocks());
}

void Hamiltonian::overlap_projections(const cuComplex* p, int count, cuComplex* out) {
    MDAPY_SPAN("overlap_projections");
    if (projectors_ == 0 || count == 0) return;
    if (spinor_ && has_overlap_ && spin_overlaps_) {
        single();
        spinor_block_times(projectors_, count, row_blocks(), spin_overlap_f_.data(), p, out);
        return;
    }
    if (spinor_) count *= 2;
    if (!has_overlap_) {
        check_cuda(cudaMemset(out, 0, static_cast<std::size_t>(projectors_) * count *
                                          (gamma_ ? sizeof(float) : sizeof(cuComplex))),
                   "cudaMemset");
        return;
    }
    single();
    if (gamma_) {
        block_times(projectors_, count, row_blocks(), qreal_f_.data(), real(p), real(out));
        return;
    }
    block_times(projectors_, count, row_blocks(), qmatrix_f_.data(), p, out);
}

namespace {
// the same of single precision
__global__ void shift_single_kernel(std::size_t np, std::size_t columns, int per, const float* e,
                                    const cuComplex* qp, cuComplex* dp) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= np * columns) return;
    const float ev = e[(i / np) / static_cast<std::size_t>(per)];
    dp[i] = make_cuComplex(dp[i].x - ev * qp[i].x, dp[i].y - ev * qp[i].y);
}

__global__ void shift_single_real_kernel(std::size_t np, std::size_t columns, const float* e, const float* qp,
                                         float* dp) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= np * columns) return;
    dp[i] -= e[i / np] * qp[i];
}
}  // namespace

void Hamiltonian::nonlocal_strengths(const cuComplex* p, int count, cuComplex* dp) {
    MDAPY_SPAN("nonlocal_strengths");
    if (projectors_ == 0 || count == 0) return;
    single();
    if (spinor_ && spin_blocks_) {
        spinor_block_times(projectors_, count, row_blocks(), spin_orbit_f_.data(), p, dp);
        return;
    }
    const int columns = spinor_ ? 2 * count : count;
    if (gamma_) {
        block_times(projectors_, columns, row_blocks(), dreal_f_.data(), real(p), real(dp));
        return;
    }
    block_times(projectors_, columns, row_blocks(), dmatrix_f_.data(), p, dp);
}

void Hamiltonian::add_shifted_nonlocal(const cuComplex* p, int count, const float* energies, cuComplex* out) {
    MDAPY_SPAN("add_shifted_nonlocal");
    if (projectors_ == 0 || count == 0 || sphere_.size() == 0) return;
    single();
    const std::size_t np = static_cast<std::size_t>(projectors_);
    const std::size_t columns = (spinor_ ? 2 : 1) * static_cast<std::size_t>(count);
    const int c = static_cast<int>(columns), r = static_cast<int>(sphere_.size());
    scaled_f_.reserve(2 * np * columns);
    cuComplex* dp = scaled_f_.data();
    cuComplex* qp = dp + np * columns;
    if (gamma_) {
        float* d = real(dp);
        float* q = d + np * columns;
        block_times(projectors_, c, row_blocks(), dreal_f_.data(), real(p), d);
        if (has_overlap_) {
            block_times(projectors_, c, row_blocks(), qreal_f_.data(), real(p), q);
            shift_single_real_kernel<<<blocks(np * columns), kThreads>>>(np, columns, energies, q, d);
            check_cuda(cudaGetLastError(), "D - e q on the projections");
        }
        gamma_combine(blas_, sphere_.size(), beta_f_.data(), projectors_, d, projectors_, c, 1.0f, 1.0f, out);
        return;
    }
    if (spinor_ && spin_blocks_)
        spinor_block_times(projectors_, count, row_blocks(), spin_orbit_f_.data(), p, dp);
    else
        block_times(projectors_, c, row_blocks(), dmatrix_f_.data(), p, dp);
    if (has_overlap_) {
        if (spinor_ && spin_overlaps_)
            spinor_block_times(projectors_, count, row_blocks(), spin_overlap_f_.data(), p, qp);
        else
            block_times(projectors_, c, row_blocks(), qmatrix_f_.data(), p, qp);
        shift_single_kernel<<<blocks(np * columns), kThreads>>>(np, columns, spinor_ ? 2 : 1, energies, qp, dp);
        check_cuda(cudaGetLastError(), "D - e q on the projections");
    }
    const cuComplex one = make_cuComplex(1.0f, 0.0f);
    blas_.gemm(Op::N, Op::N, r, c, projectors_, one, beta_f_.data(), r, dp, projectors_, one, out, r);
}

void Hamiltonian::apply(const cuComplex* psi, cuComplex* hpsi, int count) {
    apply_local(psi, hpsi, count);
    if (projectors_ == 0 || sphere_.size() == 0 || count == 0) return;
    projections_f_.reserve(static_cast<std::size_t>(projections()) * static_cast<std::size_t>(count));
    project(psi, count, projections_f_.data());
    add_nonlocal(projections_f_.data(), count, hpsi);
}

}  // namespace mdapy::dft
