// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The projectors of norm-conserving pseudopotentials in real space
// (Hamiltonian::set_real_space). The boxes of the local potential hold
// u_b(r) = sum_G c_G exp(i G.r) of each band; with beta_i(x) = b_i(|x|)
// Y_lm(x) the filtered projector of the atom at tau (its B-spline of
// mdapy.calculators._dft.realspace), the points r = tau + x of its sphere,
// unwrapped (the point of the box r - T), the phase exp(i k.r) and N points:
//   P_i = sqrt(Omega) / N sum_r beta_i(x) exp(i k.r) u(r),
// and the nonlocal part of H psi, which the boxes take before the transform
// back (then divided by N as the local part),
//   w(r) = sqrt(Omega) sum_i beta_i(x) exp(-i k.r) (D P)_i.
// The two are adjoint, so that H stays Hermitian; their projections differ
// from those of reciprocal space by the error of the filter, near 1e-8.
//
// The points of each atom go in chunks of kRealChunk, each a block that holds
// the projectors of its points and the values of a pass of bands in shared
// memory, read once for all the bands of the pass: the sums of a chunk, then
// those of the chunks of each atom in their order (no atomics: the same sums
// at every run). The nonlocal part goes to the boxes by the points of each
// grid point (CSR), with the local potential in the same pass.

#include "dft/hamiltonian/hamiltonian.h"

#include "dft/core/profile.h"
#include "dft/hamiltonian/harmonics.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace mdapy::dft {

namespace {

constexpr int kRealThreads = 256;
constexpr int kRealChunk = 64;  // points of a chunk
constexpr int kRealBands = 16;  // bands of a pass at most
constexpr int kRealWidth = 64;  // projector columns of an atom at most (48 KB of shared memory)

unsigned real_blocks(std::size_t work) { return static_cast<unsigned>((work + kRealThreads - 1) / kRealThreads); }

// the B-spline of coefficients c (c[0] that of knot -1) at s = r / step,
// 0 <= s < the last knot
double spline_at(const double* c, double s) {
    const int i = static_cast<int>(std::floor(s));
    const double t = s - i, u = 1.0 - t;
    const double w0 = u * u * u / 6.0, w1 = (3.0 * t * t * t - 6.0 * t * t + 4.0) / 6.0,
                 w2 = (-3.0 * t * t * t + 3.0 * t * t + 3.0 * t + 1.0) / 6.0, w3 = t * t * t / 6.0;
    return c[i] * w0 + c[i + 1] * w1 + c[i + 2] * w2 + c[i + 3] * w3;
}

__global__ void real_kinetic_kernel(std::size_t n, int count, const double* kinetic, const Complex* psi,
                                    Complex* hpsi) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n * static_cast<std::size_t>(count)) return;
    const double t = kinetic[i % n];
    hpsi[i] = make_cuDoubleComplex(t * psi[i].x, t * psi[i].y);
}

// phase[e] = exp(2 pi i sum_d k_d n_d / N_d) of the unwrapped grid indices n
__global__ void real_phase_kernel(std::size_t entries, const int* unwrapped, double k0, double k1, double k2,
                                  double n0, double n1, double n2, Complex* phase) {
    const std::size_t e = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (e >= entries) return;
    const double x = 2.0 * 3.14159265358979323846 *
                     (k0 * unwrapped[3 * e] / n0 + k1 * unwrapped[3 * e + 1] / n1 + k2 * unwrapped[3 * e + 2] / n2);
    phase[e] = make_cuDoubleComplex(cos(x), sin(x));
}

// Of chunk c (the block) and band b of count, partial[offset[c] count + b
// width + i] = sum_{points e of c} V[e, i] phase[e] box_b[point[e]].
__global__ void real_project_kernel(const int* chunk_atom, const int* chunk_first, const int* chunk_count,
                                    const std::int64_t* chunk_offset, const std::int64_t* first,
                                    const std::int64_t* value_first, const int* blocks, const int* point,
                                    const Complex* phase, const double* values, const Complex* boxes,
                                    std::size_t points, int count, Complex* partial) {
    extern __shared__ double shared[];
    const int c = blockIdx.x;
    const int atom = chunk_atom[c], start = chunk_first[c], size = chunk_count[c];
    const int width = blocks[2 * atom + 1];
    double* v = shared;  // (kRealChunk, width)
    // (count, kRealChunk + 1): a row longer than the chunk, so that the threads
    // of a warp at different bands read different banks
    Complex* u = reinterpret_cast<Complex*>(shared + kRealChunk * width);
    const std::int64_t base = value_first[atom] + (static_cast<std::int64_t>(start) - first[atom]) * width;
    for (int t = threadIdx.x; t < size * width; t += blockDim.x) v[t] = values[base + t];
    for (int t = threadIdx.x; t < count * kRealChunk; t += blockDim.x) {
        const int b = t / kRealChunk, s = t % kRealChunk;
        Complex x = make_cuDoubleComplex(0.0, 0.0);
        if (s < size) {
            const int e = start + s;
            const Complex y = boxes[static_cast<std::size_t>(b) * points + static_cast<std::size_t>(point[e])];
            const Complex p = phase[e];
            x = make_cuDoubleComplex(p.x * y.x - p.y * y.y, p.x * y.y + p.y * y.x);
        }
        u[b * (kRealChunk + 1) + s] = x;
    }
    __syncthreads();
    Complex* out = partial + chunk_offset[c] * count;
    for (int o = threadIdx.x; o < count * width; o += blockDim.x) {
        const int b = o / width, i = o % width;
        double re = 0.0, im = 0.0;
        for (int s = 0; s < size; ++s) {
            const double w = v[s * width + i];
            const Complex x = u[b * (kRealChunk + 1) + s];
            re += w * x.x;
            im += w * x.y;
        }
        out[o] = make_cuDoubleComplex(re, im);
    }
}

// p[j + projectors b] = scale sum_{chunks c of the atom of column j}
// partial[offset[c] count + b width + i], i its column in the atom's block,
// the chunks in their order
__global__ void real_sum_kernel(int projectors, int count, const int* column_atom, const int* blocks,
                                const int* atom_chunks, const std::int64_t* chunk_offset, double scale,
                                const Complex* partial, Complex* p) {
    const std::size_t t = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (t >= static_cast<std::size_t>(projectors) * static_cast<std::size_t>(count)) return;
    const int j = static_cast<int>(t % static_cast<std::size_t>(projectors)), b = static_cast<int>(t / projectors);
    const int atom = column_atom[j], width = blocks[2 * atom + 1], i = j - blocks[2 * atom];
    double re = 0.0, im = 0.0;
    for (int c = atom_chunks[atom]; c < atom_chunks[atom + 1]; ++c) {
        const Complex x = partial[chunk_offset[c] * count + static_cast<std::int64_t>(b) * width + i];
        re += x.x;
        im += x.y;
    }
    p[t] = make_cuDoubleComplex(scale * re, scale * im);
}

// work[b entries + e] = scale conj(phase[e]) sum_i V[e, i] dp[first column +
// i + projectors b] of the points e of chunk c (the block)
__global__ void real_expand_kernel(const int* chunk_atom, const int* chunk_first, const int* chunk_count,
                                   const std::int64_t* first, const std::int64_t* value_first, const int* blocks,
                                   const Complex* phase, const double* values, const Complex* dp, int projectors,
                                   int count, double scale, std::size_t entries, Complex* work) {
    extern __shared__ double shared[];
    const int c = blockIdx.x;
    const int atom = chunk_atom[c], start = chunk_first[c], size = chunk_count[c];
    const int width = blocks[2 * atom + 1], column = blocks[2 * atom];
    // (width, kRealChunk): the points of a projector together, read by
    // consecutive threads
    double* v = shared;
    Complex* d = reinterpret_cast<Complex*>(shared + kRealChunk * width);  // (count, width)
    const std::int64_t base = value_first[atom] + (static_cast<std::int64_t>(start) - first[atom]) * width;
    for (int t = threadIdx.x; t < size * width; t += blockDim.x) v[(t % width) * kRealChunk + t / width] = values[base + t];
    for (int t = threadIdx.x; t < count * width; t += blockDim.x) {
        const int b = t / width, i = t % width;
        d[t] = dp[static_cast<std::size_t>(column + i) + static_cast<std::size_t>(projectors) * b];
    }
    __syncthreads();
    for (int t = threadIdx.x; t < count * size; t += blockDim.x) {
        const int b = t / size, s = t % size;
        double re = 0.0, im = 0.0;
        for (int i = 0; i < width; ++i) {
            const double w = v[i * kRealChunk + s];
            const Complex x = d[b * width + i];
            re += w * x.x;
            im += w * x.y;
        }
        const int e = start + s;
        const Complex p = phase[e];  // times conj(p)
        work[static_cast<std::size_t>(b) * entries + static_cast<std::size_t>(e)] =
            make_cuDoubleComplex(scale * (p.x * re + p.y * im), scale * (p.x * im - p.y * re));
    }
}

// boxes[b points + r] = potential[r] boxes[b points + r] + sum of work[b
// entries + e] over the points e of the spheres on r
__global__ void real_scatter_kernel(std::size_t points, int count, const double* potential, const int* inverse_first,
                                    const int* inverse, std::size_t entries, const Complex* work, Complex* boxes) {
    const std::size_t t = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (t >= points * static_cast<std::size_t>(count)) return;
    const std::size_t r = t % points, b = t / points;
    const Complex x = boxes[t];
    const double v = potential[r];
    double re = v * x.x, im = v * x.y;
    const Complex* w = work + b * entries;
    for (int i = inverse_first[r]; i < inverse_first[r + 1]; ++i) {
        const Complex y = w[inverse[i]];
        re += y.x;
        im += y.y;
    }
    boxes[t] = make_cuDoubleComplex(re, im);
}

}  // namespace

void Hamiltonian::set_real_space(bool on, double pass) {
    MDAPY_SPAN("set_real_space");
    if (!on) {
        real_space_ = false;
        return;
    }
    if (has_overlap_ || !hubbard_columns_.empty())
        throw std::invalid_argument("projectors in real space of norm-conserving species, without Hubbard orbitals");
    if (gamma_mode_ || spinor_) throw std::invalid_argument("projectors in real space of complex bands of one component");
    if (split()) throw std::invalid_argument("projectors in real space of whole bands, without a band group");
    if (!(pass > 0.0)) throw std::invalid_argument("the pass band of the filtered projectors (1/bohr)");
    for (const auto& s : species_) {
        if (s.angular.empty()) continue;
        if (s.real_points < 4 || s.real_tables.size() != s.angular.size() * static_cast<std::size_t>(s.real_points) ||
            !(s.real_step > 0.0) || !(s.real_radius > 0.0) ||
            s.real_radius > (s.real_points - 3) * s.real_step * (1.0 + 1e-12))
            throw std::invalid_argument("the tables of the projectors of a species in real space");
    }
    real_pass_ = pass;
    make_real_space();
    real_space_ = true;
    if (k_set_) real_space_phases();
}

void Hamiltonian::make_real_space() {
    const Int3& g = fft_.grid();
    const double nd[3] = {static_cast<double>(g[0]), static_cast<double>(g[1]), static_cast<double>(g[2])};
    std::vector<int> point, unwrapped, chunk_atom, chunk_first, chunk_count, atom_chunks{0};
    std::vector<int> column_atom(static_cast<std::size_t>(projectors_));
    std::vector<double> values;
    std::vector<std::int64_t> first{0}, value_first, chunk_offset;
    std::int64_t offset = 0;
    double y[16];
    for (std::size_t a = 0; a < atoms_.size(); ++a) {
        const auto& s = species_[static_cast<std::size_t>(atoms_[a].species)];
        const int width = blocks_[2 * a + 1];
        if (width > kRealWidth) throw std::invalid_argument("more projectors on an atom than real space takes");
        for (int j = blocks_[2 * a]; j < blocks_[2 * a] + width; ++j) column_atom[static_cast<std::size_t>(j)] = static_cast<int>(a);
        value_first.push_back(static_cast<std::int64_t>(values.size()));
        if (width > 0) {
            const Vec3& f = atoms_[a].position;
            double tau[3] = {0.0, 0.0, 0.0};
            for (int d = 0; d < 3; ++d)
                for (int i = 0; i < 3; ++i) tau[d] += f[static_cast<std::size_t>(i)] * lattice_.a[static_cast<std::size_t>(i)][static_cast<std::size_t>(d)];
            const double radius = s.real_radius;
            int lo[3], hi[3];
            for (int i = 0; i < 3; ++i) {
                const auto& b = lattice_.b[static_cast<std::size_t>(i)];
                // the planes of grid index n_i are 2 pi / (|b_i| N_i) apart
                const double reach = radius * std::sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]) / (2.0 * 3.14159265358979323846) * nd[i];
                const int centre = static_cast<int>(std::floor(f[static_cast<std::size_t>(i)] * nd[i]));
                lo[i] = centre - static_cast<int>(std::ceil(reach)) - 1;
                hi[i] = centre + static_cast<int>(std::ceil(reach)) + 1;
            }
            for (int n0 = lo[0]; n0 <= hi[0]; ++n0)
                for (int n1 = lo[1]; n1 <= hi[1]; ++n1)
                    for (int n2 = lo[2]; n2 <= hi[2]; ++n2) {
                        const double fr[3] = {n0 / nd[0], n1 / nd[1], n2 / nd[2]};
                        double x[3];
                        for (int d = 0; d < 3; ++d) {
                            x[d] = -tau[d];
                            for (int i = 0; i < 3; ++i) x[d] += fr[i] * lattice_.a[static_cast<std::size_t>(i)][static_cast<std::size_t>(d)];
                        }
                        const double d2 = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
                        if (!(d2 < radius * radius)) continue;
                        const int w0 = ((n0 % g[0]) + g[0]) % g[0], w1 = ((n1 % g[1]) + g[1]) % g[1],
                                  w2 = ((n2 % g[2]) + g[2]) % g[2];
                        point.push_back((w0 * g[1] + w1) * g[2] + w2);
                        unwrapped.push_back(n0);
                        unwrapped.push_back(n1);
                        unwrapped.push_back(n2);
                        const double dist = std::sqrt(d2);
                        real_harmonics(3, x[0], x[1], x[2], y);
                        for (std::size_t p = 0; p < s.angular.size(); ++p) {
                            const int l = s.angular[p];
                            const double b = spline_at(s.real_tables.data() + p * static_cast<std::size_t>(s.real_points),
                                                       dist / s.real_step);
                            for (int m = -l; m <= l; ++m) values.push_back(b * y[l * l + l + m]);
                        }
                    }
        }
        const std::int64_t last = static_cast<std::int64_t>(point.size());
        if (last > std::numeric_limits<int>::max() / 2)
            throw std::invalid_argument("too many points in the spheres of the projectors in real space");
        for (std::int64_t start = first.back(); start < last; start += kRealChunk) {
            chunk_atom.push_back(static_cast<int>(a));
            chunk_first.push_back(static_cast<int>(start));
            chunk_count.push_back(static_cast<int>(std::min<std::int64_t>(kRealChunk, last - start)));
            chunk_offset.push_back(offset);
            offset += width;
        }
        first.push_back(last);
        atom_chunks.push_back(static_cast<int>(chunk_atom.size()));
    }
    real_entries_ = point.size();
    chunks_ = static_cast<int>(chunk_atom.size());
    // the points of the spheres on each point of the box, in the order of the
    // points of the spheres
    const std::size_t points = fft_.points();
    std::vector<int> inverse_first(points + 1, 0), inverse(real_entries_);
    for (const int r : point) ++inverse_first[static_cast<std::size_t>(r) + 1];
    for (std::size_t r = 0; r < points; ++r) inverse_first[r + 1] += inverse_first[r];
    {
        std::vector<int> at(inverse_first.begin(), inverse_first.end() - 1);
        for (std::size_t e = 0; e < real_entries_; ++e) inverse[static_cast<std::size_t>(at[static_cast<std::size_t>(point[e])]++)] = static_cast<int>(e);
    }
    real_first_host_ = first;
    real_point_.assign(point.data(), point.size());
    real_unwrapped_.assign(unwrapped.data(), unwrapped.size());
    real_values_.assign(values.data(), values.size());
    real_first_.assign(first.data(), first.size());
    real_value_first_.assign(value_first.data(), value_first.size());
    real_inverse_first_.assign(inverse_first.data(), inverse_first.size());
    real_inverse_.assign(inverse.data(), inverse.size());
    chunk_atom_.assign(chunk_atom.data(), chunk_atom.size());
    chunk_first_.assign(chunk_first.data(), chunk_first.size());
    chunk_count_.assign(chunk_count.data(), chunk_count.size());
    chunk_offset_.assign(chunk_offset.data(), chunk_offset.size());
    atom_chunks_.assign(atom_chunks.data(), atom_chunks.size());
    column_atom_.assign(column_atom.data(), column_atom.size());
    real_partials_ = offset;
    real_phase_.resize(std::max<std::size_t>(real_entries_, 1));
}

void Hamiltonian::real_space_phases() {
    // the filter holds the bands up to |k+G| = real_pass_
    const double largest = sphere_.size() == 0 ? 0.0 : std::sqrt(2.0 * *std::max_element(sphere_.kinetic.begin(), sphere_.kinetic.end()));
    if (largest > real_pass_ * (1.0 + 1e-12))
        throw std::invalid_argument("plane waves beyond the pass band of the projectors in real space");
    if (real_entries_ == 0) return;
    const Int3& g = fft_.grid();
    real_phase_kernel<<<real_blocks(real_entries_), kRealThreads>>>(real_entries_, real_unwrapped_.data(), k_[0], k_[1],
                                                                     k_[2], g[0], g[1], g[2], real_phase_.data());
    check_cuda(cudaGetLastError(), "the phases of the projectors in real space");
}

void Hamiltonian::apply_real_space(const Complex* psi, Complex* hpsi, int count) {
    MDAPY_SPAN("apply_real_space");
    if (has_overlap_ || gamma_ || spinor_ || split() || !hubbard_columns_.empty())
        throw std::logic_error("projectors in real space of whole complex bands of one component, norm-conserving");
    if (meta_ || exchange_count_ > 0) throw std::logic_error("projectors in real space without a meta-GGA or exact exchange");
    const std::size_t n = sphere_.size(), points = fft_.points();
    if (n == 0 || count == 0) return;
    if (potential_.size() != points) throw std::logic_error("no potential set");
    real_kinetic_kernel<<<real_blocks(n * static_cast<std::size_t>(count)), kRealThreads>>>(n, count, kinetic_.data(),
                                                                                           psi, hpsi);
    check_cuda(cudaGetLastError(), "the kinetic energy");
    const int step = std::min(batch(), count);
    boxes_.reserve(points * static_cast<std::size_t>(step));
    const int window = fft_.window_of(window_);
    // the bands of a pass of the chunks: kRealBands, fewer when the work of
    // the expansion would pass 256 MB
    const std::size_t budget = (std::size_t{256} << 20) / (std::max<std::size_t>(real_entries_, 1) * sizeof(Complex));
    int widest = 0;
    for (std::size_t a = 0; 2 * a < blocks_.size(); ++a) widest = std::max(widest, blocks_[2 * a + 1]);
    // and as many as the 48 KB of shared memory of a block of the projections hold
    const std::size_t room = (std::size_t{48} << 10) - sizeof(double) * kRealChunk * static_cast<std::size_t>(widest);
    const std::size_t fit = room / (sizeof(Complex) * (kRealChunk + 1));
    const int pass = static_cast<int>(std::max<std::size_t>(
        1, std::min<std::size_t>({static_cast<std::size_t>(kRealBands), static_cast<std::size_t>(step), budget, fit})));
    const std::size_t np = static_cast<std::size_t>(projectors_);
    if (np > 0 && real_entries_ > 0) {
        real_work_.reserve(real_entries_ * static_cast<std::size_t>(pass));
        real_partial_.reserve(std::max<std::size_t>(static_cast<std::size_t>(real_partials_) * static_cast<std::size_t>(pass), 1));
        projections_.reserve(np * static_cast<std::size_t>(pass));
        scaled_.reserve(np * static_cast<std::size_t>(pass));
    }
    const double root = std::sqrt(lattice_.volume);
    for (int first = 0; first < count; first += step) {
        MDAPY_SPANS(parts);
        MDAPY_SPAN_NEXT(parts, "to_real");
        const int m = std::min(step, count - first);
        const std::size_t offset = n * static_cast<std::size_t>(first);
        scatter_window(psi + offset, n, box_.data(), nullptr, m, boxes_.data(), fft_.grid(), window);
        fft_.to_real(boxes_.data(), m, window);
        for (int b0 = 0; b0 < m; b0 += pass) {
            const int mb = std::min(pass, m - b0);
            Complex* bx = boxes_.data() + points * static_cast<std::size_t>(b0);
            if (np > 0 && real_entries_ > 0) {
                MDAPY_SPAN_NEXT(parts, "project");
                const std::size_t project_shared = sizeof(double) * kRealChunk * static_cast<std::size_t>(widest) +
                                                   sizeof(Complex) * (kRealChunk + 1) * static_cast<std::size_t>(mb);
                real_project_kernel<<<static_cast<unsigned>(chunks_), kRealThreads, project_shared>>>(
                    chunk_atom_.data(), chunk_first_.data(), chunk_count_.data(), chunk_offset_.data(),
                    real_first_.data(), real_value_first_.data(), blocks_device_.data(), real_point_.data(),
                    real_phase_.data(), real_values_.data(), bx, points, mb, real_partial_.data());
                check_cuda(cudaGetLastError(), "the projections in real space");
                real_sum_kernel<<<real_blocks(np * static_cast<std::size_t>(mb)), kRealThreads>>>(
                    projectors_, mb, column_atom_.data(), blocks_device_.data(), atom_chunks_.data(),
                    chunk_offset_.data(), root / static_cast<double>(points), real_partial_.data(), projections_.data());
                check_cuda(cudaGetLastError(), "the sums of the projections in real space");
                strengths_times(projections_.data(), mb, scaled_.data());
                MDAPY_SPAN_NEXT(parts, "expand");
                const std::size_t expand_shared = sizeof(double) * kRealChunk * static_cast<std::size_t>(widest) +
                                                  sizeof(Complex) * static_cast<std::size_t>(mb) * static_cast<std::size_t>(widest);
                real_expand_kernel<<<static_cast<unsigned>(chunks_), kRealThreads, expand_shared>>>(
                    chunk_atom_.data(), chunk_first_.data(), chunk_count_.data(), real_first_.data(),
                    real_value_first_.data(), blocks_device_.data(), real_phase_.data(), real_values_.data(),
                    scaled_.data(), projectors_, mb, root, real_entries_, real_work_.data());
                check_cuda(cudaGetLastError(), "the nonlocal part in real space");
            }
            MDAPY_SPAN_NEXT(parts, "scatter");
            real_scatter_kernel<<<real_blocks(points * static_cast<std::size_t>(mb)), kRealThreads>>>(
                points, mb, potential_.data(), real_inverse_first_.data(), real_inverse_.data(), real_entries_,
                real_work_.data(), bx);
            check_cuda(cudaGetLastError(), "the local potential and the projectors in real space");
        }
        MDAPY_SPAN_NEXT(parts, "to_reciprocal");
        fft_.to_reciprocal(boxes_.data(), m, window);
        gather_add(boxes_.data(), points, box_.data(), n, m, 1.0 / static_cast<double>(points), hpsi + offset);
    }
}

}  // namespace mdapy::dft
