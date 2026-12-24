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
    MDAPY_SYNC_BLOCK();
    for (int k = kThreads / 2; k > 0; k >>= 1) {
        if (static_cast<int>(threadIdx.x) < k) partial[threadIdx.x] += partial[threadIdx.x + k];
        MDAPY_SYNC_BLOCK();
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

// columns of from values into columns of to values: the first of each, zeros after them
__global__ void resize_columns(std::size_t from, std::size_t to, int count, const Complex* in, Complex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= to * static_cast<std::size_t>(count)) return;
    const std::size_t g = i % to, j = i / to;
    out[i] = g < from ? in[j * from + g] : make_cuDoubleComplex(0.0, 0.0);
}

// Of columns of several k-points, owner the k-point of each: out = (T + shift) y
__global__ void multi_kinetic(std::size_t rows, int count, const int* owner, const double* kinetic,
                              const double* shift, const Complex* y, Complex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= rows * static_cast<std::size_t>(count)) return;
    const std::size_t g = i % rows, j = i / rows;
    const double t = kinetic[static_cast<std::size_t>(owner[j]) * rows + g] + shift[j];
    out[i] = make_cuDoubleComplex(t * y[i].x, t * y[i].y);
}

// the columns into their boxes, each by the places of its k-point
__global__ void multi_scatter(std::size_t rows, int count, const int* owner, const std::int64_t* box,
                              const Complex* y, Complex* boxes, std::size_t points) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= rows * static_cast<std::size_t>(count)) return;
    const std::size_t g = i % rows, j = i / rows;
    const std::int64_t at = box[static_cast<std::size_t>(owner[j]) * rows + g];
    if (at >= 0) boxes[j * points + static_cast<std::size_t>(at)] = y[i];
}

// out += scale times the boxes at the places of the columns
__global__ void multi_gather_add(std::size_t rows, int count, const int* owner, const std::int64_t* box,
                                 const Complex* boxes, std::size_t points, double scale, Complex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= rows * static_cast<std::size_t>(count)) return;
    const std::size_t g = i % rows, j = i / rows;
    const std::int64_t at = box[static_cast<std::size_t>(owner[j]) * rows + g];
    if (at < 0) return;
    const Complex v = boxes[j * points + static_cast<std::size_t>(at)];
    out[i] = make_cuDoubleComplex(out[i].x + scale * v.x, out[i].y + scale * v.y);
}

// out[m + width j] = sum_g conj(basis[(owner_j width + m) rows + g]) y[j rows + g]:
// a block for each m and column j, the sums of the threads added in their order
__global__ void multi_dots(std::size_t rows, int width, const int* owner, const Complex* basis, const Complex* y,
                           Complex* out) {
    const std::size_t j = blockIdx.x / static_cast<unsigned>(width), m = blockIdx.x % static_cast<unsigned>(width);
    const Complex* a = basis + (static_cast<std::size_t>(owner[j]) * static_cast<std::size_t>(width) + m) * rows;
    const Complex* b = y + j * rows;
    double re = 0.0, im = 0.0;
    for (std::size_t g = threadIdx.x; g < rows; g += blockDim.x) {
        re += a[g].x * b[g].x + a[g].y * b[g].y;
        im += a[g].x * b[g].y - a[g].y * b[g].x;
    }
    __shared__ double parts_re[kThreads], parts_im[kThreads];
    parts_re[threadIdx.x] = re;
    parts_im[threadIdx.x] = im;
    MDAPY_SYNC_BLOCK();
    for (int k = kThreads / 2; k > 0; k >>= 1) {
        if (static_cast<int>(threadIdx.x) < k) {
            parts_re[threadIdx.x] += parts_re[threadIdx.x + k];
            parts_im[threadIdx.x] += parts_im[threadIdx.x + k];
        }
        MDAPY_SYNC_BLOCK();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = make_cuDoubleComplex(parts_re[0], parts_im[0]);
}

// out[j rows + g] += scale sum_m basis[(owner_j width + m) rows + g] c[m + width j]
__global__ void multi_add(std::size_t rows, int count, int width, const int* owner, const Complex* basis,
                          const Complex* c, double scale, Complex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= rows * static_cast<std::size_t>(count)) return;
    const std::size_t g = i % rows, j = i / rows;
    const Complex* a = basis + static_cast<std::size_t>(owner[j]) * static_cast<std::size_t>(width) * rows + g;
    const Complex* x = c + j * static_cast<std::size_t>(width);
    double re = 0.0, im = 0.0;
    for (int m = 0; m < width; ++m) {
        const Complex v = a[static_cast<std::size_t>(m) * rows];
        re += v.x * x[m].x - v.y * x[m].y;
        im += v.x * x[m].y + v.y * x[m].x;
    }
    out[i] = make_cuDoubleComplex(out[i].x + scale * re, out[i].y + scale * im);
}

// z = r / max(1, T_G / e_j), T that of the k-point of the column
__global__ void multi_precondition(std::size_t rows, int count, const int* owner, const double* kinetic,
                                   const double* e, const Complex* r, Complex* z) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= rows * static_cast<std::size_t>(count)) return;
    const std::size_t g = i % rows, j = i / rows;
    const double x = kinetic[static_cast<std::size_t>(owner[j]) * rows + g] / e[j];
    const double f = x > 1.0 ? 1.0 / x : 1.0;
    z[i] = make_cuDoubleComplex(f * r[i].x, f * r[i].y);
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

void project_empty(Blas& blas, const Complex* psi, std::size_t n, int occupied, Complex* b, int count,
                   const Complex* spsi) {
    if (occupied == 0 || count == 0 || n == 0) return;
    DeviceArray<Complex> t(static_cast<std::size_t>(occupied) * static_cast<std::size_t>(count));
    const Complex one = make_cuDoubleComplex(1.0, 0.0), zero = make_cuDoubleComplex(0.0, 0.0),
                  minus = make_cuDoubleComplex(-1.0, 0.0);
    const int nn = static_cast<int>(n);
    blas.gemm(Op::C, Op::N, occupied, count, nn, one, psi, nn, b, nn, zero, t.data(), occupied);
    blas.gemm(Op::N, Op::N, nn, count, occupied, minus, spsi != nullptr ? spsi : psi, nn, t.data(), occupied, one, b,
              nn);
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

void pad_columns(const Complex* in, std::size_t n, int count, Complex* out, std::size_t rows) {
    if (count == 0 || rows == 0) return;
    resize_columns<<<blocks(rows * static_cast<std::size_t>(count)), kThreads>>>(n, rows, count, in, out);
    check_cuda(cudaGetLastError(), "columns padded");
}

void unpad_columns(const Complex* in, std::size_t rows, int count, Complex* out, std::size_t n) {
    if (count == 0 || n == 0) return;
    resize_columns<<<blocks(n * static_cast<std::size_t>(count)), kThreads>>>(rows, n, count, in, out);
    check_cuda(cudaGetLastError(), "columns unpadded");
}

SternheimerBatch::SternheimerBatch(Hamiltonian& h, std::size_t rows, int kpoints, int most)
    : h_(h), rows_(rows), kpoints_(kpoints), most_(most) {
    if (h.spinor() || h.gamma() || h.has_overlap() || h.meta() || h.hybrid() || h.split())
        throw std::invalid_argument("the equations of several k-points take whole complex bands of one component, "
                                    "norm-conserving");
    const std::size_t nk = static_cast<std::size_t>(kpoints), np = static_cast<std::size_t>(h.projectors());
    kinetic_.resize(nk * rows);
    kinetic_.zero();
    const std::vector<std::int64_t> none(nk * rows, -1);
    box_.upload(none.data(), none.size());
    beta_.resize(std::max<std::size_t>(nk * np * rows, 1));
    psi_.resize(std::max<std::size_t>(nk * static_cast<std::size_t>(most) * rows, 1));
    psi_.zero();
}

void SternheimerBatch::add(const Complex* psi, int occupied, const std::vector<double>& shifts,
                           const std::vector<double>& scales) {
    const std::size_t n = h_.plane_waves(), k = static_cast<std::size_t>(added_);
    if (added_ >= kpoints_ || n > rows_ || occupied > most_ || shifts.size() != scales.size())
        throw std::invalid_argument("a k-point of the equations of several: its plane waves, bands and columns");
    check_cuda(cudaMemcpy(kinetic_.data() + k * rows_, h_.kinetic().data(), n * sizeof(double),
                          cudaMemcpyDeviceToDevice),
               "cudaMemcpy");
    check_cuda(cudaMemcpy(box_.data() + k * rows_, h_.box().data(), n * sizeof(std::int64_t),
                          cudaMemcpyDeviceToDevice),
               "cudaMemcpy");
    const int np = h_.projectors();
    pad_columns(h_.beta().data(), n, np, beta_.data() + k * static_cast<std::size_t>(np) * rows_, rows_);
    pad_columns(psi, n, occupied, psi_.data() + k * static_cast<std::size_t>(most_) * rows_, rows_);
    shifts_.insert(shifts_.end(), shifts.begin(), shifts.end());
    scales_.insert(scales_.end(), scales.begin(), scales.end());
    owner_.insert(owner_.end(), shifts.size(), added_);
    ++added_;
}

void SternheimerBatch::apply(const Complex* y, Complex* out, double alpha) {
    const int count = columns(), np = h_.projectors();
    const std::size_t columns_all = static_cast<std::size_t>(count), size = rows_ * columns_all;
    const std::size_t points = h_.fft().points();
    multi_kinetic<<<blocks(size), kThreads>>>(rows_, count, owner_d_.data(), kinetic_.data(), shifts_d_.data(), y, out);
    check_cuda(cudaGetLastError(), "the shifted kinetic energy");
    // the potential on the grid, in batches of columns: boxes of at most 256 MB
    const std::size_t step =
        std::max<std::size_t>(1, std::min(columns_all, (std::size_t{256} << 20) / (points * sizeof(Complex))));
    boxes_.reserve(points * step);
    for (std::size_t first = 0; first < columns_all; first += step) {
        const int m = static_cast<int>(std::min(step, columns_all - first));
        check_cuda(cudaMemset(boxes_.data(), 0, points * static_cast<std::size_t>(m) * sizeof(Complex)), "cudaMemset");
        multi_scatter<<<blocks(rows_ * static_cast<std::size_t>(m)), kThreads>>>(
            rows_, m, owner_d_.data() + first, box_.data(), y + first * rows_, boxes_.data(), points);
        check_cuda(cudaGetLastError(), "the columns in their boxes");
        h_.fft().to_real(boxes_.data(), m);
        h_.fft().to_reciprocal(boxes_.data(), m, -1, h_.potential().data());
        multi_gather_add<<<blocks(rows_ * static_cast<std::size_t>(m)), kThreads>>>(
            rows_, m, owner_d_.data() + first, box_.data(), boxes_.data(), points, 1.0 / static_cast<double>(points),
            out + first * rows_);
        check_cuda(cudaGetLastError(), "the potential on the columns");
    }
    if (np > 0) {
        projections_.reserve(static_cast<std::size_t>(np) * columns_all);
        scaled_.reserve(static_cast<std::size_t>(np) * columns_all);
        multi_dots<<<static_cast<unsigned>(np) * static_cast<unsigned>(count), kThreads>>>(
            rows_, np, owner_d_.data(), beta_.data(), y, projections_.data());
        check_cuda(cudaGetLastError(), "the projections of the columns");
        h_.apply_strengths(projections_.data(), count, scaled_.data());
        multi_add<<<blocks(size), kThreads>>>(rows_, count, np, owner_d_.data(), beta_.data(), scaled_.data(), 1.0, out);
        check_cuda(cudaGetLastError(), "the projectors on the columns");
    }
    if (most_ > 0) {
        overlaps_.reserve(static_cast<std::size_t>(most_) * columns_all);
        multi_dots<<<static_cast<unsigned>(most_) * static_cast<unsigned>(count), kThreads>>>(
            rows_, most_, owner_d_.data(), psi_.data(), y, overlaps_.data());
        multi_add<<<blocks(size), kThreads>>>(rows_, count, most_, owner_d_.data(), psi_.data(), overlaps_.data(),
                                              alpha, out);
        check_cuda(cudaGetLastError(), "the occupied bands on the columns");
    }
}

SternheimerStats SternheimerBatch::solve(const Complex* b, Complex* x, double alpha, double tolerance,
                                         int max_iterations) {
    SternheimerStats stats;
    const int count = columns();
    const std::size_t columns_all = static_cast<std::size_t>(count), size = rows_ * columns_all;
    if (count == 0 || rows_ == 0) return stats;
    if (added_ != kpoints_) throw std::logic_error("every k-point of the equations of several is added first");
    if (owner_d_.size() != columns_all) {
        owner_d_.upload(owner_.data(), columns_all);
        shifts_d_.upload(shifts_.data(), columns_all);
        scales_d_.upload(scales_.data(), columns_all);
    }
    r_.reserve(size);
    z_.reserve(size);
    p_.reserve(size);
    ap_.reserve(size);
    const unsigned few = static_cast<unsigned>((count + kThreads - 1) / kThreads);
    auto sums = [&](const Complex* u, const Complex* v, double* out) {
        column_dot_kernel<<<static_cast<unsigned>(count), kThreads>>>(rows_, nullptr, u, v, out);
        check_cuda(cudaGetLastError(), "the column dots");
    };
    auto precondition = [&]() {
        multi_precondition<<<blocks(size), kThreads>>>(rows_, count, owner_d_.data(), kinetic_.data(),
                                                       scales_d_.data(), r_.data(), z_.data());
        check_cuda(cudaGetLastError(), "the preconditioner");
    };
    DeviceArray<double> rz(columns_all), rz_next(columns_all), pap(columns_all), norms_d(columns_all),
        coefficients(columns_all);
    DeviceArray<int> active_d(columns_all);
    std::vector<double> norms(columns_all);
    std::vector<int> active(columns_all, 1);
    apply(x, ap_.data(), alpha);
    combine(size, b, -1.0, ap_.data(), r_.data());
    sums(r_.data(), r_.data(), norms_d.data());
    precondition();
    sums(r_.data(), z_.data(), rz.data());
    check_cuda(cudaMemcpy(p_.data(), z_.data(), size * sizeof(Complex), cudaMemcpyDeviceToDevice), "the first step");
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
        if (changed) active_d.upload(active.data(), active.size());
        return any;
    };
    active_d.upload(active.data(), active.size());
    bool any = update_active();
    int iteration = 0;
    while (any && iteration < max_iterations) {
        ++iteration;
        apply(p_.data(), ap_.data(), alpha);
        sums(p_.data(), ap_.data(), pap.data());
        ratio_kernel<<<few, kThreads>>>(count, rz.data(), pap.data(), active_d.data(), 1.0, coefficients.data());
        axpy_columns<<<blocks(size), kThreads>>>(rows_, count, coefficients.data(), p_.data(), x);
        ratio_kernel<<<few, kThreads>>>(count, rz.data(), pap.data(), active_d.data(), -1.0, coefficients.data());
        axpy_columns<<<blocks(size), kThreads>>>(rows_, count, coefficients.data(), ap_.data(), r_.data());
        check_cuda(cudaGetLastError(), "a step of conjugate gradients");
        sums(r_.data(), r_.data(), norms_d.data());
        any = update_active();
        precondition();
        sums(r_.data(), z_.data(), rz_next.data());
        ratio_kernel<<<few, kThreads>>>(count, rz_next.data(), rz.data(), active_d.data(), 1.0, coefficients.data());
        xpby_columns<<<blocks(size), kThreads>>>(rows_, count, coefficients.data(), z_.data(), p_.data());
        check_cuda(cudaGetLastError(), "the next direction");
        std::swap(rz, rz_next);
    }
    stats.iterations = iteration;
    for (double v : norms) stats.residual = std::max(stats.residual, std::sqrt(v));
    return stats;
}

SternheimerStats solve_sternheimer(Hamiltonian& h, Blas& blas, const Complex* psi, int occupied,
                                   const std::vector<double>& eigenvalues, const std::vector<int>& band_of,
                                   const Complex* b, Complex* x, int count, double alpha, double tolerance,
                                   int max_iterations, const Complex* spsi) {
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
    return solve_sternheimer(h, blas, psi, occupied, shift, scale, b, x, count, alpha, tolerance, max_iterations,
                             spsi);
}

SternheimerStats solve_sternheimer(Hamiltonian& h, Blas& blas, const Complex* psi, int occupied,
                                   const std::vector<double>& shift, const std::vector<double>& scale,
                                   const Complex* b, Complex* x, int count, double alpha, double tolerance,
                                   int max_iterations, const Complex* spsi) {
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
    if ((spsi != nullptr) != h.has_overlap()) throw std::invalid_argument("S psi with an overlap, and only then");
    DeviceArray<Complex> sy(spsi != nullptr ? size : 0);
    // out = (H - e_j + alpha P_v) y; with an overlap (H - e_j S + alpha S P_v S) y
    auto apply = [&](const Complex* y, Complex* out) {
        h.apply(y, out, count);
        if (spsi != nullptr) h.apply_overlap(y, sy.data(), count);
        axpy_columns<<<blocks(size), kThreads>>>(n, count, shift_d.data(), spsi != nullptr ? sy.data() : y, out);
        check_cuda(cudaGetLastError(), "the shifted Hamiltonian");
        if (occupied > 0) {
            const Complex* left = spsi != nullptr ? spsi : psi;
            blas.gemm(Op::C, Op::N, occupied, count, nn, one, left, nn, y, nn, zero, t.data(), occupied);
            blas.gemm(Op::N, Op::N, nn, count, occupied, a_pv, left, nn, t.data(), occupied, one, out, nn);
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
