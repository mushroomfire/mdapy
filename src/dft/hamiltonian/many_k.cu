// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "dft/hamiltonian/many_k.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <numeric>
#include <stdexcept>

#include "dft/core/check.h"
#include "dft/core/profile.h"
#include "dft/fft/fft.h"
#include "dft/hamiltonian/projectors.cuh"

namespace mdapy::dft {

namespace {

constexpr int kThreads = 256;
constexpr int kSums = 5;  // of a band: its norm, kinetic energy and k+G+A

unsigned blocks(std::size_t work) { return static_cast<unsigned>((work + kThreads - 1) / kThreads); }

const Complex kOne = make_cuDoubleComplex(1.0, 0.0), kZero = make_cuDoubleComplex(0.0, 0.0);

// the k-points of a group on the device
struct Points {
    std::size_t waves;
    const int* sizes;
    const int* miller;  // (3, waves, rows)
    const double* k;    // (3, rows)
    double a[3];        // the vector potential
    detail::ReciprocalCell cell;
};

__device__ inline detail::ReciprocalCell cell_of(const Points& p, std::size_t row) {
    detail::ReciprocalCell rc = p.cell;
    for (int d = 0; d < 3; ++d) rc.k[d] = p.k[3 * row + d];
    return rc;
}

// k + G + A, Cartesian, of the plane wave g of a row
__device__ inline void wave_vector(const Points& p, std::size_t row, std::size_t g, double (&q)[3]) {
    const int* m = p.miller + 3 * (row * p.waves + g);
    const double* k = p.k + 3 * row;
    const double f0 = k[0] + m[0], f1 = k[1] + m[1], f2 = k[2] + m[2];
    for (int d = 0; d < 3; ++d)
        q[d] = f0 * p.cell.b[d] + f1 * p.cell.b[3 + d] + f2 * p.cell.b[6 + d] + p.a[d];
}

// the bands of the rows (from) with the zeros that pad them, or, without from,
// back into them (to)
__global__ void padded_kernel(std::size_t waves, int bands, int rows, const int* sizes, const int* counts,
                              const Complex* const* from, Complex* const* to, Complex* padded) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    const std::size_t each = waves * static_cast<std::size_t>(bands);
    if (i >= each * static_cast<std::size_t>(rows)) return;
    const std::size_t row = i / each, b = (i % each) / waves, g = i % waves;
    const bool held = g < static_cast<std::size_t>(sizes[row]) && b < static_cast<std::size_t>(counts[row]);
    const std::size_t at = b * static_cast<std::size_t>(sizes[row]) + g;
    if (from != nullptr)
        padded[i] = held ? from[row][at] : make_cuDoubleComplex(0.0, 0.0);
    else if (held)
        to[row][at] = padded[i];
}

// the projectors of every row, (waves, columns, rows), and with slopes their
// derivatives along each direction, (waves, columns, rows, 3)
__global__ void projectors_kernel(Points p, int columns, int rows, const detail::ProjectorColumn* cols,
                                  const double* tables, Complex* beta, Complex* slopes) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    const std::size_t each = p.waves * static_cast<std::size_t>(columns), all = each * static_cast<std::size_t>(rows);
    if (i >= all) return;
    const std::size_t row = i / each, g = i % p.waves, c = (i % each) / p.waves;
    const bool held = g < static_cast<std::size_t>(p.sizes[row]);
    const Complex none = make_cuDoubleComplex(0.0, 0.0);
    const int* miller = p.miller + 3 * (row * p.waves + g);
    const detail::ReciprocalCell rc = cell_of(p, row);
    beta[i] = held ? projector_of(miller, rc, cols[c], tables) : none;
    if (slopes == nullptr) return;
    double du[3] = {0.0, 0.0, 0.0};
    const Complex phase = held ? projector_gradient_of(miller, rc, cols[c], tables, du) : none;
    for (std::size_t d = 0; d < 3; ++d) slopes[d * all + i] = make_cuDoubleComplex(du[d] * phase.x, du[d] * phase.y);
}

// B D of every row, D Hermitian and block diagonal by atoms, packed as
// block_times_kernel (hamiltonian.cu) takes it
__global__ void strengths_kernel(std::size_t waves, int columns, int rows, detail::RowBlocks b, const Complex* m,
                                 const Complex* beta, Complex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    const std::size_t each = waves * static_cast<std::size_t>(columns);
    if (i >= each * static_cast<std::size_t>(rows)) return;
    const std::size_t c = (i % each) / waves;
    const Complex* first = beta + (i - c * waves);
    const std::size_t f = static_cast<std::size_t>(b.first[c]), w = static_cast<std::size_t>(b.width[c]);
    const Complex* column = m + b.offset[c] + (c - f) * w;
    double x = 0.0, y = 0.0;
    for (std::size_t j = 0; j < w; ++j) {
        const Complex v = first[(f + j) * waves], d = column[j];
        x += v.x * d.x - v.y * d.y;
        y += v.x * d.y + v.y * d.x;
    }
    out[i] = make_cuDoubleComplex(x, y);
}

// |k+G+A|^2 / 2 delta + V(G - G') of every row, V the components on the grid
__global__ void matrices_kernel(Points p, int rows, int n1, int n2, int n3, double scale, const Complex* v,
                                Complex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    const std::size_t each = p.waves * p.waves;
    if (i >= each * static_cast<std::size_t>(rows)) return;
    const std::size_t row = i / each, g = i % p.waves, h = (i % each) / p.waves;
    const std::size_t held = static_cast<std::size_t>(p.sizes[row]);
    if (g >= held || h >= held) {
        out[i] = make_cuDoubleComplex(0.0, 0.0);
        return;
    }
    const int* m = p.miller + 3 * (row * p.waves + g);
    const int* l = p.miller + 3 * (row * p.waves + h);
    // both within the grid: their difference is less than its size
    int d1 = m[0] - l[0], d2 = m[1] - l[1], d3 = m[2] - l[2];
    if (d1 < 0) d1 += n1;
    if (d2 < 0) d2 += n2;
    if (d3 < 0) d3 += n3;
    const Complex c = v[(static_cast<std::size_t>(d1) * n2 + d2) * n3 + d3];
    double x = scale * c.x;
    if (g == h) {
        double q[3];
        wave_vector(p, row, g, q);
        x += 0.5 * (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]);
    }
    out[i] = make_cuDoubleComplex(x, scale * c.y);
}

__global__ void complex_kernel(std::size_t n, const double* in, Complex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i < n) out[i] = make_cuDoubleComplex(in[i], 0.0);
}

// the columns first ... first + count of the padded bands in boxes of points,
// zero before where the plane waves lie
__global__ void boxes_kernel(std::size_t waves, int bands, std::size_t first, std::size_t count, const int* sizes,
                             const std::int64_t* box, const Complex* padded, std::size_t points, Complex* boxes) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= waves * count) return;
    const std::size_t c = i / waves, g = i % waves, row = (first + c) / static_cast<std::size_t>(bands);
    if (g >= static_cast<std::size_t>(sizes[row])) return;
    boxes[c * points + static_cast<std::size_t>(box[row * waves + g])] = padded[(first + c) * waves + g];
}

__global__ void squares_kernel(std::size_t points, int count, const Complex* boxes, const double* w,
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

// of each padded band, a block each: its kSums sums
__global__ void band_sums_kernel(Points p, int bands, const Complex* padded, double* out) {
    const std::size_t column = blockIdx.x, row = column / static_cast<std::size_t>(bands);
    const std::size_t held = static_cast<std::size_t>(p.sizes[row]);
    const Complex* psi = padded + column * p.waves;
    double sum[kSums] = {0.0, 0.0, 0.0, 0.0, 0.0};
    for (std::size_t g = threadIdx.x; g < held; g += blockDim.x) {
        const double s = psi[g].x * psi[g].x + psi[g].y * psi[g].y;
        double q[3];
        wave_vector(p, row, g, q);
        sum[0] += s;
        sum[1] += 0.5 * (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]) * s;
        for (int d = 0; d < 3; ++d) sum[2 + d] += q[d] * s;
    }
    __shared__ double partial[kSums][kThreads];
    for (int j = 0; j < kSums; ++j) partial[j][threadIdx.x] = sum[j];
    MDAPY_SYNC_BLOCK();
    for (int k = kThreads / 2; k > 0; k >>= 1) {
        if (static_cast<int>(threadIdx.x) < k)
            for (int j = 0; j < kSums; ++j) partial[j][threadIdx.x] += partial[j][threadIdx.x + k];
        MDAPY_SYNC_BLOCK();
    }
    if (threadIdx.x == 0)
        for (int j = 0; j < kSums; ++j) out[kSums * column + j] = partial[j][0];
}

// k+G+A along d times the padded bands
__global__ void times_wave_kernel(Points p, int bands, std::size_t columns, int d, const Complex* padded,
                                  Complex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= p.waves * columns) return;
    double q[3];
    wave_vector(p, i / (p.waves * static_cast<std::size_t>(bands)), i % p.waves, q);
    out[i] = make_cuDoubleComplex(q[d] * padded[i].x, q[d] * padded[i].y);
}

// out_jr = sum_b w_br conj(a_jbr) c_jbr, a and c (projectors, bands, rows)
__global__ void pairs_kernel(int projectors, int bands, int rows, const double* w, const Complex* a, const Complex* c,
                             Complex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    const std::size_t np = static_cast<std::size_t>(projectors), nb = static_cast<std::size_t>(bands);
    if (i >= np * static_cast<std::size_t>(rows)) return;
    const std::size_t j = i % np, row = i / np;
    double x = 0.0, y = 0.0;
    for (std::size_t b = 0; b < nb; ++b) {
        const std::size_t at = (row * nb + b) * np + j;
        const double f = w[row * nb + b];
        x += f * (a[at].x * c[at].x + a[at].y * c[at].y);
        y += f * (a[at].x * c[at].y - a[at].y * c[at].x);
    }
    out[i] = make_cuDoubleComplex(x, y);
}

// of a group of ManyK, its type private to it
template <class Group>
Points points_of(const Group& g, const double (&a)[3], const detail::ReciprocalCell& cell) {
    return {g.waves, g.sizes_device.data(), g.miller.data(), g.k.data(), {a[0], a[1], a[2]}, cell};
}

}  // namespace

ManyK::ManyK(Hamiltonian& h, const Lattice& lattice, double cutoff, Kernels kernels)
    : h_(h), lattice_(lattice), cutoff_(cutoff), blas_(kernels) {}

std::vector<std::vector<std::size_t>> ManyK::groups(const std::vector<std::size_t>& waves,
                                                    const std::vector<std::size_t>& bands, std::size_t bytes) {
    std::vector<std::size_t> order;
    for (std::size_t r = 0; r < bands.size(); ++r)
        if (bands[r] > 0 && waves[r] > 0) order.push_back(r);
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return bands[a] > bands[b]; });
    std::vector<std::vector<std::size_t>> out;
    std::size_t most = 0;
    for (const std::size_t r : order) {
        const std::size_t padded = std::max(most, waves[r]);
        const bool fits = !out.empty() && (out.back().size() + 1) * padded * padded * sizeof(Complex) <= bytes;
        if (!fits) out.emplace_back();
        most = fits ? padded : waves[r];
        out.back().push_back(r);
    }
    return out;
}

std::size_t ManyK::add(const Rows& rows) {
    Group g;
    const std::size_t count = rows.kpoints.size();
    if (count == 0 || rows.weights.size() != count) throw std::invalid_argument("k-points and the weights of their bands");
    std::vector<Sphere> spheres;
    double farthest = -1.0;
    for (std::size_t r = 0; r < count; ++r) {
        if (rows.weights[r].empty()) throw std::invalid_argument("a k-point without bands");
        spheres.push_back(make_sphere(lattice_, nullptr, rows.kpoints[r], cutoff_, h_.fft().grid(), false));
        const Sphere& s = spheres.back();
        if (s.size() == 0) throw std::invalid_argument("a k-point without plane waves");
        g.kpoints.push_back(rows.kpoints[r]);
        g.sizes.push_back(static_cast<int>(s.size()));
        g.counts.push_back(static_cast<int>(rows.weights[r].size()));
        g.waves = std::max(g.waves, s.size());
        g.bands = std::max(g.bands, g.counts.back());
        const double most = *std::max_element(s.kinetic.begin(), s.kinetic.end());
        if (most > farthest) {
            farthest = most;
            g.farthest = r;
        }
    }
    std::vector<int> miller(3 * g.waves * count, 0);
    std::vector<std::int64_t> box(g.waves * count, 0);
    std::vector<double> k;
    g.weights.assign(static_cast<std::size_t>(g.bands) * count, 0.0);
    for (std::size_t r = 0; r < count; ++r) {
        const Sphere& s = spheres[r];
        for (std::size_t i = 0; i < s.size(); ++i) {
            box[r * g.waves + i] = s.box[i];
            for (std::size_t d = 0; d < 3; ++d) miller[3 * (r * g.waves + i) + d] = s.miller[i][d];
            g.window = std::max(g.window, std::abs(s.miller[i][0]));
        }
        for (const double x : rows.kpoints[r]) k.push_back(x);
        std::copy(rows.weights[r].begin(), rows.weights[r].end(),
                  g.weights.begin() + static_cast<std::ptrdiff_t>(r * static_cast<std::size_t>(g.bands)));
    }
    g.weights_device.upload(g.weights.data(), g.weights.size());
    g.sizes_device.upload(g.sizes.data(), count);
    g.counts_device.upload(g.counts.data(), count);
    g.miller.upload(miller.data(), miller.size());
    g.box.upload(box.data(), box.size());
    g.k.upload(k.data(), k.size());
    groups_.push_back(std::move(g));
    return groups_.size() - 1;
}

void ManyK::prepare(std::size_t index, const Vec3& a, bool slopes) {
    MDAPY_SPAN("prepare");
    const Group& g = groups_.at(index);
    current_ = index;
    // the columns of the projectors, and the check that their tables reach
    h_.set_vector_potential(a);
    h_.set_k(g.kpoints[g.farthest]);
    const detail::ProjectorSet set = h_.projector_set();
    projectors_ = set.count;
    for (std::size_t i = 0; i < 3; ++i) {
        a_[i] = a[i];
        for (std::size_t j = 0; j < 3; ++j) cell_.b[3 * i + j] = lattice_.b[i][j];
        cell_.k[i] = 0.0;
    }
    cell_.dq = set.dq;
    cell_.points = set.points;
    if (projectors_ == 0) return;
    const std::size_t all = g.waves * static_cast<std::size_t>(projectors_) * rows();
    beta_.reserve(all);
    if (slopes) slopes_.reserve(3 * all);
    projectors_kernel<<<blocks(all), kThreads>>>(points_of(g, a_, cell_), projectors_, static_cast<int>(rows()), set.columns,
                                                 set.tables, beta_.data(), slopes ? slopes_.data() : nullptr);
    check_cuda(cudaGetLastError(), "the projectors of many k-points");
}

void ManyK::build(const double* potential) {
    MDAPY_SPAN("build");
    const Group& g = group();
    const std::size_t points = h_.fft().points(), square = g.waves * g.waves;
    boxes_.reserve(points);
    complex_kernel<<<blocks(points), kThreads>>>(points, potential, boxes_.data());
    check_cuda(cudaGetLastError(), "the potential");
    h_.fft().to_reciprocal(boxes_.data(), 1);
    matrices_.reserve(square * rows());
    const Int3& n = h_.fft().grid();
    matrices_kernel<<<blocks(square * rows()), kThreads>>>(points_of(g, a_, cell_), static_cast<int>(rows()), n[0], n[1], n[2],
                                                           1.0 / static_cast<double>(points), boxes_.data(),
                                                           matrices_.data());
    check_cuda(cudaGetLastError(), "the matrices of many k-points");
    if (projectors_ == 0) return;
    const std::size_t each = g.waves * static_cast<std::size_t>(projectors_);
    const detail::ProjectorSet set = h_.projector_set();
    scaled_.reserve(each * rows());
    strengths_kernel<<<blocks(each * rows()), kThreads>>>(g.waves, projectors_, static_cast<int>(rows()), set.blocks,
                                                          set.strengths, beta_.data(), scaled_.data());
    check_cuda(cudaGetLastError(), "the strengths of the projectors");
    const int nn = static_cast<int>(g.waves);
    // B (B D)^H, D Hermitian
    blas_.gemm_batched(Op::N, Op::C, nn, nn, projectors_, beta_.data(), nn, static_cast<long long>(each), scaled_.data(),
                       nn, static_cast<long long>(each), kOne, matrices_.data(), nn, static_cast<long long>(square),
                       static_cast<int>(rows()));
}

void ManyK::load(const std::vector<const Complex*>& bands, Complex* padded) {
    const Group& g = group();
    if (bands.size() != rows()) throw std::invalid_argument("the bands of every k-point of the group");
    from_.upload(bands.data(), bands.size());
    padded_kernel<<<blocks(g.waves * columns()), kThreads>>>(g.waves, g.bands, static_cast<int>(rows()),
                                                             g.sizes_device.data(), g.counts_device.data(),
                                                             from_.data(), nullptr, padded);
    check_cuda(cudaGetLastError(), "the bands of many k-points");
}

void ManyK::store(const Complex* padded, const std::vector<Complex*>& bands) {
    const Group& g = group();
    if (bands.size() != rows()) throw std::invalid_argument("the bands of every k-point of the group");
    to_.upload(bands.data(), bands.size());
    padded_kernel<<<blocks(g.waves * columns()), kThreads>>>(g.waves, g.bands, static_cast<int>(rows()),
                                                             g.sizes_device.data(), g.counts_device.data(), nullptr,
                                                             to_.data(), const_cast<Complex*>(padded));
    check_cuda(cudaGetLastError(), "the bands of many k-points");
}

void ManyK::apply(const Complex* in, Complex* out, int count) {
    MDAPY_SPAN("apply");
    const int nn = static_cast<int>(waves());
    const long long square = static_cast<long long>(nn) * nn, block = static_cast<long long>(nn) * count;
    blas_.gemm_batched(Op::N, Op::N, nn, count, nn, matrices_.data(), nn, square, in, nn, block, kZero, out, nn, block,
                       static_cast<int>(rows()));
}

void ManyK::add_density(const Complex* padded, double* rho) {
    MDAPY_SPAN("add_density");
    const Group& g = group();
    const std::size_t points = h_.fft().points(), all = columns();
    const std::size_t step = std::min(static_cast<std::size_t>(h_.batch()), all);
    boxes_.reserve(points * step);
    const int window = h_.fft().window_of(g.window);
    for (std::size_t first = 0; first < all; first += step) {
        const std::size_t m = std::min(step, all - first);
        const int count = static_cast<int>(m);
        // of no plane waves: only the zeros
        scatter_window(padded, 0, nullptr, nullptr, count, boxes_.data(), h_.fft().grid(), window);
        boxes_kernel<<<blocks(g.waves * m), kThreads>>>(g.waves, g.bands, first, m, g.sizes_device.data(), g.box.data(),
                                                        padded, points, boxes_.data());
        check_cuda(cudaGetLastError(), "the boxes of the bands");
        h_.fft().to_real(boxes_.data(), count, window);
        squares_kernel<<<blocks(points), kThreads>>>(points, count, boxes_.data(), g.weights_device.data() + first,
                                                     1.0 / lattice_.volume, rho);
        check_cuda(cudaGetLastError(), "the density of the bands");
    }
}

ManyK::Sums ManyK::measure(const Complex* padded, bool forces, bool momentum) {
    MDAPY_SPAN("measure");
    const Group& g = group();
    const std::size_t all = columns();
    Sums out;
    sums_.reserve(kSums * all);
    band_sums_kernel<<<static_cast<unsigned>(all), kThreads>>>(points_of(g, a_, cell_), g.bands, padded, sums_.data());
    check_cuda(cudaGetLastError(), "the sums of the bands");
    std::vector<double> sums(kSums * all);
    sums_.download(sums.data(), sums.size());
    for (std::size_t c = 0; c < all; ++c) {
        const std::size_t row = c / static_cast<std::size_t>(g.bands), band = c % static_cast<std::size_t>(g.bands);
        if (band >= static_cast<std::size_t>(g.counts[row])) continue;
        const double* s = sums.data() + kSums * c;
        const double w = g.weights[c];
        out.electrons += w * s[0];
        out.kinetic += w * s[1];
        for (std::size_t d = 0; d < 3; ++d) out.momentum[d] += w * s[2 + d];
        out.norm_error = std::max(out.norm_error, std::fabs(s[0] - 1.0));
    }
    const std::vector<int>& atoms = h_.atom_blocks();
    if (forces) out.forces.assign(3 * (atoms.size() / 2), 0.0);
    if (momentum) out.motion.assign(3 * (atoms.size() / 2), 0.0);
    if (projectors_ == 0) return out;
    const std::size_t np = static_cast<std::size_t>(projectors_);
    const int nn = static_cast<int>(g.waves), count = static_cast<int>(rows());
    const long long each = static_cast<long long>(g.waves * np);
    const auto project = [&](const Complex* beta, const Complex* psi, DeviceArray<Complex>& p) {
        p.reserve(np * all);
        blas_.gemm_batched(Op::C, Op::N, projectors_, g.bands, nn, beta, nn, each, psi, nn,
                           static_cast<long long>(nn) * g.bands, kZero, p.data(), projectors_,
                           static_cast<long long>(projectors_) * g.bands, count);
    };
    // sum_b w_b conj(D p) c of every projector, over the k-points
    std::vector<Complex> host(np * rows()), total(np);
    pairs_.reserve(np * rows());
    const auto pairs = [&](const Complex* c) {
        pairs_kernel<<<blocks(np * rows()), kThreads>>>(projectors_, g.bands, count, g.weights_device.data(),
                                                        strengths_.data(), c, pairs_.data());
        check_cuda(cudaGetLastError(), "the sums of the projectors");
        pairs_.download(host.data(), host.size());
        std::fill(total.begin(), total.end(), kZero);
        for (std::size_t i = 0; i < host.size(); ++i) {
            total[i % np].x += host[i].x;
            total[i % np].y += host[i].y;
        }
    };
    project(beta_.data(), padded, projections_);
    strengths_.reserve(np * all);
    h_.apply_strengths(projections_.data(), static_cast<int>(all), strengths_.data());
    pairs(projections_.data());
    for (const Complex& t : total) out.nonlocal += t.x;
    for (std::size_t d = 0; momentum && d < 3; ++d) {
        project(slopes_.data() + d * static_cast<std::size_t>(each) * rows(), padded, derived_);
        pairs(derived_.data());
        for (const Complex& t : total) out.momentum[d] += 2.0 * t.x;
        // the projectors are those at k+G+A-v
        for (std::size_t a = 0; 2 * a < atoms.size(); ++a)
            for (int j = atoms[2 * a]; j < atoms[2 * a] + atoms[2 * a + 1]; ++j)
                out.motion[3 * a + d] -= 2.0 * total[static_cast<std::size_t>(j)].x;
    }
    for (std::size_t d = 0; forces && d < 3; ++d) {
        moved_.reserve(g.waves * all);
        times_wave_kernel<<<blocks(g.waves * all), kThreads>>>(points_of(g, a_, cell_), g.bands, all, static_cast<int>(d),
                                                               padded, moved_.data());
        check_cuda(cudaGetLastError(), "k+G times the bands");
        project(beta_.data(), moved_.data(), derived_);
        pairs(derived_.data());
        for (std::size_t a = 0; 2 * a < atoms.size(); ++a)
            for (int j = atoms[2 * a]; j < atoms[2 * a] + atoms[2 * a + 1]; ++j)
                out.forces[3 * a + d] += 2.0 * total[static_cast<std::size_t>(j)].y;
    }
    return out;
}

}  // namespace mdapy::dft
