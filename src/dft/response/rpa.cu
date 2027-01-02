// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "dft/response/rpa.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

#include "dft/core/check.h"
#include "dft/core/profile.h"

namespace mdapy::dft {

namespace {

constexpr int kThreads = 256;
// bytes of the boxes of the pairs of bands worked on together
constexpr std::size_t kPairBytes = std::size_t{512} << 20;
// the occupation up to which a band holds no electrons
constexpr double kEmpty = 1e-10;
// the difference of two energies, hartree, up to which they are one level
constexpr double kOneLevel = 1e-7;
// the same of two bands of which the occupations are divided by it
constexpr double kSameLevel = 1e-5;
// the vector potential of the differences of the velocity, 1/bohr
constexpr double kStep = 1e-3;

unsigned blocks(std::size_t work) { return static_cast<unsigned>((work + kThreads - 1) / kThreads); }

// out(g, b) = a(source_g, b) phase_g, conjugated at the end
__global__ void turn_kernel(std::size_t n, int count, const Complex* a, const int* source, const Complex* phase,
                            bool conjugate, Complex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n * static_cast<std::size_t>(count)) return;
    const std::size_t g = i % n;
    const Complex x = a[i - g + static_cast<std::size_t>(source[g])], p = phase[g];
    const double re = x.x * p.x - x.y * p.y, im = x.x * p.y + x.y * p.x;
    out[i] = make_cuDoubleComplex(re, conjugate ? -im : im);
}

// the box (i, j) of the pairs, i the faster, conj(a_i) b_j
__global__ void pair_kernel(std::size_t points, int na, int nb, const Complex* a, const Complex* b, Complex* out) {
    const std::size_t t = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (t >= points * static_cast<std::size_t>(na) * static_cast<std::size_t>(nb)) return;
    const std::size_t r = t % points, pair = t / points;
    const Complex x = a[(pair % na) * points + r], y = b[(pair / na) * points + r];
    out[t] = make_cuDoubleComplex(x.x * y.x + x.y * y.y, x.x * y.y - x.y * y.x);
}

// s(r) += sum_p w_p |boxes_p(r)|^2
__global__ void squares_kernel(std::size_t points, int pairs, const double* w, const Complex* boxes, double* s) {
    const std::size_t r = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (r >= points) return;
    double sum = 0.0;
    for (int p = 0; p < pairs; ++p) {
        const Complex x = boxes[static_cast<std::size_t>(p) * points + r];
        sum += w[p] * (x.x * x.x + x.y * x.y);
    }
    s[r] += sum;
}

// the rows of the pairs: extra rows of head, then roots_g rho_p(g)
__global__ void rows_kernel(std::size_t n, std::size_t extra, int pairs, const Complex* rho, const double* roots,
                            const Complex* head, Complex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x, rows = n + extra;
    if (i >= rows * static_cast<std::size_t>(pairs)) return;
    const std::size_t g = i % rows, p = i / rows;
    if (g < extra) {
        out[i] = head[p * extra + g];
        return;
    }
    const Complex x = rho[p * n + g - extra];
    const double f = roots[g - extra];
    out[i] = make_cuDoubleComplex(f * x.x, f * x.y);
}

// out_p = d_p a_p of the columns
__global__ void weigh_kernel(std::size_t rows, int pairs, const double* d, const Complex* a, Complex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= rows * static_cast<std::size_t>(pairs)) return;
    const double s = d[i / rows];
    out[i] = make_cuDoubleComplex(s * a[i].x, s * a[i].y);
}

// x(i, j, node[t]) += sum_e w_e rho(i, pair_e) conj(rho(j, pair_e)) over the
// entries e from start[t] to start[t + 1], Hermitian: both halves at once
__global__ void spectrum_kernel(std::size_t n, std::size_t nodes, const int* node, const int* start, const int* pair,
                                const double* w, const Complex* rho, Complex* x) {
    const std::size_t k = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (k >= n * n * nodes) return;
    const std::size_t i = k % n, j = k / n % n, t = k / (n * n);
    if (i > j) return;
    double re = 0.0, im = 0.0;
    for (int e = start[t]; e < start[t + 1]; ++e) {
        const Complex* r = rho + static_cast<std::size_t>(pair[e]) * n;
        const Complex a = r[i], b = r[j];
        re += w[e] * (a.x * b.x + a.y * b.y);
        im += w[e] * (a.y * b.x - a.x * b.y);
    }
    Complex* matrix = x + static_cast<std::size_t>(node[t]) * n * n;
    Complex& upper = matrix[j * n + i];
    upper = make_cuDoubleComplex(upper.x + re, upper.y + (i == j ? 0.0 : im));
    if (i != j) matrix[i * n + j] = make_cuDoubleComplex(upper.x, -upper.y);
}

// out (m, m) = 1 + t_i t_j x(extra + i, extra + j)
__global__ void windowed_kernel(std::size_t m, std::size_t extra, std::size_t rows, const double* t, const Complex* x,
                                Complex* out) {
    const std::size_t k = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (k >= m * m) return;
    const std::size_t i = k % m, j = k / m;
    const Complex v = x[(extra + j) * rows + extra + i];
    const double f = t[i] * t[j];
    out[k] = make_cuDoubleComplex(f * v.x + (i == j ? 1.0 : 0.0), f * v.y);
}

// out (3, m) = t_j x(i, 3 + j)
__global__ void wings_kernel(std::size_t m, std::size_t rows, const double* t, const Complex* x, Complex* out) {
    const std::size_t k = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (k >= 3 * m) return;
    const std::size_t i = k % 3, j = k / 3;
    const Complex v = x[(3 + j) * rows + i];
    out[k] = make_cuDoubleComplex(t[j] * v.x, t[j] * v.y);
}

// out_p = d_p a_p of the columns, d complex
__global__ void weigh_complex_kernel(std::size_t rows, int pairs, const Complex* d, const Complex* a, Complex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= rows * static_cast<std::size_t>(pairs)) return;
    out[i] = cuCmul(d[i / rows], a[i]);
}

// out (m, 3) = t_i x(3 + i, j), the wings on the other side
__global__ void sides_kernel(std::size_t m, std::size_t rows, const double* t, const Complex* x, Complex* out) {
    const std::size_t k = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (k >= 3 * m) return;
    const std::size_t i = k % m, j = k / m;
    const Complex v = x[j * rows + 3 + i];
    out[k] = make_cuDoubleComplex(t[i] * v.x, t[i] * v.y);
}

// each of the sums of matrices (n, n) += c_s t_i t_j (a(i, j) - 1), a (m, m)
__global__ void combine_kernel(std::size_t m, std::size_t n, std::size_t sums, const double* c, const double* t,
                               const Complex* a, Complex* out) {
    const std::size_t k = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (k >= m * m) return;
    const std::size_t i = k % m, j = k / m;
    const double f = t[i] * t[j], re = f * (a[k].x - (i == j ? 1.0 : 0.0)), im = f * a[k].y;
    for (std::size_t s = 0; s < sums; ++s) {
        Complex& x = out[(s * n + j) * n + i];
        x = make_cuDoubleComplex(x.x + c[s] * re, x.y + c[s] * im);
    }
}

// out = roots_g phase_g rho or its conjugate
__global__ void columns_kernel(std::size_t n, std::size_t columns, const Complex* rho, const double* roots,
                               const Complex* phases, bool conjugate, Complex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n * columns) return;
    const Complex x = cuCmul(phases[i % n], make_cuDoubleComplex(rho[i].x, conjugate ? -rho[i].y : rho[i].y));
    const double f = roots[i % n];
    out[i] = make_cuDoubleComplex(f * x.x, f * x.y);
}

// sum_i v_i Re(conj(a_i) b_i) of a part of a column, a block each: parts
// beyond one another, the columns the slower
__global__ void sums_kernel(std::size_t rows, std::size_t parts, std::size_t length, const Complex* a, const Complex* b,
                            const double* v, double* out) {
    __shared__ double shares[kThreads];
    const std::size_t column = blockIdx.x / parts, from = blockIdx.x % parts * length;
    const std::size_t to = from + length < rows ? from + length : rows;
    const Complex *x = a + column * rows, *y = b + column * rows;
    double sum = 0.0;
    for (std::size_t i = from + threadIdx.x; i < to; i += kThreads) {
        const double product = x[i].x * y[i].x + x[i].y * y[i].y;
        sum += v == nullptr ? product : v[i] * product;
    }
    shares[threadIdx.x] = sum;
    __syncthreads();
    if (threadIdx.x != 0) return;
    for (int t = 1; t < kThreads; ++t) sum += shares[t];
    out[blockIdx.x] = sum;
}

// the identity (n, n)
__global__ void identity_kernel(std::size_t n, Complex* out) {
    const std::size_t k = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (k >= n * n) return;
    out[k] = make_cuDoubleComplex(k % n == k / n ? 1.0 : 0.0, 0.0);
}

// out(j, i) = conj(a(i, j)) of matrices (n, n)
__global__ void adjoint_kernel(std::size_t n, const Complex* a, Complex* out) {
    const std::size_t k = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (k >= n * n) return;
    const Complex x = a[k % n * n + k / n];
    out[k] = make_cuDoubleComplex(x.x, -x.y);
}

// out(e, (i, j)), i the faster: conj(a(left_e, i)) b(right_e, j) and, where the
// two projectors are not one, the same with them exchanged
__global__ void products_kernel(std::size_t pairs, std::size_t projectors, int na, int nb, const int* left,
                                const int* right, const Complex* a, const Complex* b, Complex* out) {
    const std::size_t k = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (k >= pairs * static_cast<std::size_t>(na) * static_cast<std::size_t>(nb)) return;
    const std::size_t e = k % pairs, t = k / pairs;
    const Complex *bra = a + (t % na) * projectors, *ket = b + (t / na) * projectors;
    Complex x = bra[left[e]], y = ket[right[e]];
    double re = x.x * y.x + x.y * y.y, im = x.x * y.y - x.y * y.x;
    if (left[e] != right[e]) {
        x = bra[right[e]];
        y = ket[left[e]];
        re += x.x * y.x + x.y * y.y;
        im += x.x * y.y - x.y * y.x;
    }
    out[k] = make_cuDoubleComplex(re, im);
}

// out (rows, count) = the n first rows of it from a (n, count), the others zero
__global__ void padded_kernel(std::size_t n, std::size_t rows, std::size_t count, const Complex* a, Complex* out) {
    const std::size_t k = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (k >= rows * count) return;
    const std::size_t i = k % rows;
    out[k] = i < n ? a[k / rows * n + i] : make_cuDoubleComplex(0.0, 0.0);
}

const Complex kOne = make_cuDoubleComplex(1.0, 0.0), kZero = make_cuDoubleComplex(0.0, 0.0);

}  // namespace

Rpa::Rpa(const Lattice& lattice, const Int3& grid, double cutoff, std::vector<SpeciesProjectors> species,
         std::vector<Atom> atoms, std::span<const double> potentials, Kernels kernels)
    : lattice_(lattice), grid_(grid), cutoff_(cutoff), kernels_(kernels),
      h_(lattice, grid, cutoff, std::move(species), std::move(atoms), nullptr, kernels), blas_(kernels),
      lapack_(kernels), potentials_(potentials.begin(), potentials.end()),
      points_(static_cast<std::size_t>(grid[0]) * static_cast<std::size_t>(grid[1]) * static_cast<std::size_t>(grid[2])) {
    if (potentials_.empty() || potentials_.size() % points_ != 0)
        throw std::invalid_argument("a potential on the grid for each spin");
}

void Rpa::set_potential(int spin) {
    if (spin < 0 || static_cast<std::size_t>(spin) >= potentials_.size() / points_)
        throw std::invalid_argument("a spin without a potential");
    if (spin == spin_) return;
    DeviceArray<double> v;
    v.upload(potentials_.data() + static_cast<std::size_t>(spin) * points_, points_);
    h_.set_potential(v.data());
    if (!strengths_.empty()) h_.set_strengths(strengths_[static_cast<std::size_t>(spin)]);
    spin_ = spin;
}

void Rpa::set_augmentation(std::vector<double> overlaps, std::vector<std::vector<double>> strengths,
                           std::span<const int> left, std::span<const int> right) {
    if (strengths.size() != potentials_.size() / points_) throw std::invalid_argument("the strengths of each spin");
    if (left.empty() || left.size() != right.size()) throw std::invalid_argument("two projectors for each pair");
    const auto within = [&](int b) { return b >= 0 && b < h_.projections(); };
    if (!std::ranges::all_of(left, within) || !std::ranges::all_of(right, within))
        throw std::invalid_argument("a pair of projectors that there are not");
    if (!overlaps.empty()) h_.set_overlaps(overlaps);
    overlaps_ = std::move(overlaps);
    strengths_ = std::move(strengths);
    left_.upload(left.data(), left.size());
    right_.upload(right.data(), right.size());
    spin_ = -1;
}

std::vector<double> Rpa::solve(std::size_t slot, int spin, const Vec3& k, int keep) {
    MDAPY_SPAN("rpa_solve");
    if (slot > slots_.size()) throw std::invalid_argument("the slots are filled in turn");
    set_potential(spin);
    h_.set_k(k);
    const std::size_t n = h_.plane_waves();
    const int nn = static_cast<int>(n);
    DeviceArray<Complex> h(n * n), inverse;
    {
        DeviceArray<Complex> unit(n * n);
        identity_kernel<<<blocks(n * n), kThreads>>>(n, unit.data());
        check_cuda(cudaGetLastError(), "the unit vectors");
        h_.apply(unit.data(), h.data(), nn);
        if (!overlaps_.empty()) {
            // S = R^H R, then R^-H H R^-1 in h
            DeviceArray<Complex> s(n * n), left(n * n);
            inverse.resize(n * n);
            h_.apply_overlap(unit.data(), s.data(), nn);
            if (lapack_.potrf(s.data(), nn) != 0)
                throw std::invalid_argument(
                    "the overlap of the pseudopotentials is not positive for all plane waves of encut: another cutoff or "
                    "other pseudopotentials");
            check_cuda(cudaMemcpy(inverse.data(), unit.data(), n * n * sizeof(Complex), cudaMemcpyDeviceToDevice),
                       "cudaMemcpy of the unit vectors");
            blas_.trsm(nn, nn, s.data(), nn, inverse.data(), nn);
            blas_.trsm(nn, nn, s.data(), nn, h.data(), nn);
            adjoint_kernel<<<blocks(n * n), kThreads>>>(n, h.data(), left.data());
            check_cuda(cudaGetLastError(), "the adjoint of the Hamiltonian");
            blas_.trsm(nn, nn, s.data(), nn, left.data(), nn);
            std::swap(h, left);
        }
    }
    Slot s;
    s.waves = n;
    s.kept = keep < 0 ? nn : std::min(keep, nn);
    lapack_.eigh(h.data(), nn, s.energies, s.kept);
    if (!overlaps_.empty()) {
        s.bands.resize(n * static_cast<std::size_t>(s.kept));
        if (s.kept > 0)
            blas_.gemm(Op::N, Op::N, nn, s.kept, nn, kOne, inverse.data(), nn, h.data(), nn, kZero, s.bands.data(), nn);
    } else if (s.kept == nn) {
        s.bands = std::move(h);
    } else {
        s.bands.resize(n * static_cast<std::size_t>(s.kept));
        if (s.kept > 0)
            check_cuda(cudaMemcpy(s.bands.data(), h.data(), s.bands.size() * sizeof(Complex), cudaMemcpyDeviceToDevice),
                       "cudaMemcpy of the bands");
    }
    std::vector<double> energies = s.energies;
    if (slot == slots_.size())
        slots_.push_back(std::move(s));
    else
        slots_[slot] = std::move(s);
    return energies;
}

void Rpa::set_slopes(std::size_t slot, std::span<const double> slopes) {
    Slot& s = slots_.at(slot);
    s.slopes.assign(s.energies.size(), 0.0);
    std::copy_n(slopes.begin(), std::min(slopes.size(), s.slopes.size()), s.slopes.begin());
}

void Rpa::occupy(std::size_t slot, std::span<const double> f) {
    Slot& s = slots_.at(slot);
    s.occupations.assign(s.energies.size(), 0.0);
    std::copy_n(f.begin(), std::min(f.size(), s.occupations.size()), s.occupations.begin());
    s.held = 0;
    for (std::size_t b = 0; b < s.occupations.size(); ++b)
        if (s.occupations[b] > kEmpty) s.held = static_cast<int>(b) + 1;
    if (s.held > s.kept) throw std::invalid_argument("a band that holds electrons was not kept");
}

std::vector<Complex> Rpa::bands(std::size_t slot) const {
    const Slot& s = slots_.at(slot);
    std::vector<Complex> out(s.bands.size());
    s.bands.download(out.data(), out.size());
    return out;
}

void Rpa::set_mesh(std::size_t irreducible) {
    irreducible_ = irreducible;
    mesh_.clear();
    std::fill(std::begin(largest_), std::end(largest_), 0);
}

void Rpa::add_point(const Vec3& k, std::size_t from, std::span<const int> source, std::span<const Complex> phase,
                    bool conjugate) {
    Point p{.k = k, .from = from, .conjugate = conjugate, .miller = make_sphere(lattice_, k, cutoff_, grid_, false).miller,
            .source = {}, .phase = {}};
    if (source.size() != p.miller.size() || phase.size() != p.miller.size() || from >= irreducible_)
        throw std::invalid_argument("a source and a phase for each plane wave of the k-point");
    for (const int i : source)
        if (i < 0 || static_cast<std::size_t>(i) >= p.miller.size())
            throw std::invalid_argument("the source of a plane wave is one of the other k-point");
    for (const auto& m : p.miller)
        for (std::size_t d = 0; d < 3; ++d) largest_[d] = std::max(largest_[d], std::abs(m[d]));
    p.source.upload(source.data(), source.size());
    p.phase.upload(phase.data(), phase.size());
    mesh_.push_back(std::move(p));
}

const Rpa::Slot& Rpa::slot_of(int spin, const Point& p) const {
    const std::size_t slot = static_cast<std::size_t>(spin) * irreducible_ + p.from;
    if (spin < 0 || slot >= slots_.size() || slots_[slot].occupations.empty())
        throw std::invalid_argument("bands that were not solved or have no occupations");
    return slots_[slot];
}

void Rpa::turned(const Slot& s, const Point& p, int first, int count, Complex* out) {
    if (s.waves != p.miller.size()) throw std::logic_error("the image of a k-point has other plane waves");
    if (count <= 0) return;
    turn_kernel<<<blocks(s.waves * static_cast<std::size_t>(count)), kThreads>>>(
        s.waves, count, s.bands.data() + s.waves * static_cast<std::size_t>(first), p.source.data(), p.phase.data(),
        p.conjugate, out);
    check_cuda(cudaGetLastError(), "the image of the bands");
}

std::vector<std::int64_t> Rpa::places(const std::vector<Int3>& miller, const Int3& shift, const Int3& grid) {
    std::vector<std::int64_t> box(miller.size());
    for (std::size_t g = 0; g < miller.size(); ++g) {
        std::int64_t at = 0;
        for (std::size_t d = 0; d < 3; ++d) {
            const int m = (miller[g][d] - shift[d]) % grid[d];
            at = at * grid[d] + (m < 0 ? m + grid[d] : m);
        }
        box[g] = at;
    }
    return box;
}

void Rpa::in_boxes(const Slot& s, const Point& p, const Int3& shift, int first, int count, Fft& fft, Complex* boxes) {
    coefficients_.reserve(s.waves * static_cast<std::size_t>(count));
    turned(s, p, first, count, coefficients_.data());
    const auto box = places(p.miller, shift, fft.grid());
    DeviceArray<std::int64_t> at;
    at.upload(box.data(), box.size());
    scatter(coefficients_.data(), s.waves, at.data(), nullptr, count, boxes, fft.points());
    fft.to_real(boxes, count);
}

Int3 Rpa::exchange_grid() const {
    // k + q may leave the first zone: a shift of one reciprocal vector
    Int3 grid{};
    for (std::size_t d = 0; d < 3; ++d) grid[d] = good_size(4 * largest_[d] + 3);
    return grid;
}

std::vector<double> Rpa::exchange(int spin, std::span<const int> first, std::span<const int> second,
                                  std::span<const Int3> shifts) {
    MDAPY_SPAN("rpa_exchange");
    if (!overlaps_.empty()) throw std::logic_error("the energy takes no augmentation");
    if (second.size() != first.size() || shifts.size() != first.size())
        throw std::invalid_argument("a second point and a shift for each first one");
    const Int3 grid = exchange_grid();
    if (exchange_fft_ == nullptr || exchange_fft_->grid() != grid) exchange_fft_ = std::make_unique<Fft>(grid, kernels_);
    Fft& fft = *exchange_fft_;
    const std::size_t points = fft.points();
    DeviceArray<double> sum(points), weights;
    sum.zero();
    DeviceArray<Complex> a, b, pairs;
    const std::size_t most = std::max<std::size_t>(1, kPairBytes / (points * sizeof(Complex)));
    std::vector<double> w;
    for (std::size_t i = 0; i < first.size(); ++i) {
        const Point &p = mesh_.at(static_cast<std::size_t>(first[i])), &q = mesh_.at(static_cast<std::size_t>(second[i]));
        const Slot &sp = slot_of(spin, p), &sq = slot_of(spin, q);
        if (sp.held == 0 || sq.held == 0) continue;
        // rows of the pairs: as many bands of k as leave room for one of k + q
        const int na = static_cast<int>(std::min<std::size_t>(most, static_cast<std::size_t>(sp.held)));
        const int nb = static_cast<int>(std::max<std::size_t>(1, most / static_cast<std::size_t>(na)));
        a.reserve(points * static_cast<std::size_t>(na));
        b.reserve(points * static_cast<std::size_t>(std::min(nb, sq.held)));
        pairs.reserve(points * static_cast<std::size_t>(na) * static_cast<std::size_t>(std::min(nb, sq.held)));
        for (int j = 0; j < sq.held; j += nb) {
            const int cb = std::min(nb, sq.held - j);
            in_boxes(sq, q, shifts[i], j, cb, fft, b.data());
            for (int k = 0; k < sp.held; k += na) {
                const int ca = std::min(na, sp.held - k), count = ca * cb;
                in_boxes(sp, p, Int3{0, 0, 0}, k, ca, fft, a.data());
                pair_kernel<<<blocks(points * static_cast<std::size_t>(count)), kThreads>>>(points, ca, cb, a.data(),
                                                                                            b.data(), pairs.data());
                check_cuda(cudaGetLastError(), "the products of the bands");
                fft.to_reciprocal(pairs.data(), count);
                w.resize(static_cast<std::size_t>(count));
                for (int y = 0; y < cb; ++y)
                    for (int x = 0; x < ca; ++x)
                        w[static_cast<std::size_t>(y * ca + x)] =
                            std::min(sp.occupations[static_cast<std::size_t>(k + x)],
                                     sq.occupations[static_cast<std::size_t>(j + y)]) /
                            (static_cast<double>(points) * static_cast<double>(points));
                weights.assign(w.data(), w.size());
                squares_kernel<<<blocks(points), kThreads>>>(points, count, weights.data(), pairs.data(), sum.data());
                check_cuda(cudaGetLastError(), "the squares of the products");
            }
        }
    }
    std::vector<double> out(points);
    sum.download(out.data(), points);
    return out;
}

void Rpa::set_components(std::vector<Int3> components) {
    components_ = std::move(components);
    // <n|exp(-i(q+G).r)|n'> is right where no other component of the product
    // of two bands falls on G
    Int3 reach{0, 0, 0}, grid{};
    for (const auto& m : components_)
        for (std::size_t d = 0; d < 3; ++d) reach[d] = std::max(reach[d], std::abs(m[d]));
    // k + q may leave the first zone: a shift of one reciprocal vector
    for (std::size_t d = 0; d < 3; ++d) grid[d] = good_size(2 * largest_[d] + reach[d] + 2);
    if (pair_fft_ == nullptr || pair_fft_->grid() != grid) pair_fft_ = std::make_unique<Fft>(grid, kernels_);
}

void Rpa::begin(std::vector<Int3> components, std::vector<double> roots, std::vector<double> frequencies, bool zero,
                std::vector<Complex> others) {
    if (roots.size() != components.size() || components.empty() || frequencies.empty())
        throw std::invalid_argument("components with a root each, and frequencies");
    extra_ = zero ? 3 : 0;
    set_components(std::move(components));
    roots_host_ = std::move(roots);
    frequencies_ = std::move(frequencies);
    others_ = std::move(others);
    transitions_.fill(0.0);
    for (double& r : roots_host_) r *= std::sqrt(4.0 * std::numbers::pi);
    roots_.upload(roots_host_.data(), roots_host_.size());
    x_.resize(size() * size() * (frequencies_.size() + others_.size()));
    x_.zero();
}

void Rpa::projected(const Slot& s, const Point& p, int count, DeviceArray<Complex>& out) {
    coefficients_.reserve(s.waves * static_cast<std::size_t>(count));
    turned(s, p, 0, count, coefficients_.data());
    h_.set_k(p.k);
    out.reserve(static_cast<std::size_t>(h_.projections()) * static_cast<std::size_t>(count));
    h_.project(coefficients_.data(), count, out.data());
}

Rpa::Bands Rpa::range(const Bands& bands, const Slot& s) {
    if (bands.count >= 0) return bands;
    switch (bands.part) {
        case Part::held: return {.from = 0, .count = s.held};
        case Part::empty: return {.from = s.held, .count = s.kept - s.held};
        case Part::kept: break;
    }
    return {.from = 0, .count = s.kept};
}

template <class Visit>
void Rpa::each_pairs(int spin, std::span<const int> first, std::span<const int> second, std::span<const Int3> shifts,
                     Visit&& visit, Bands bands, Bands others, int other_spin) {
    if (components_.empty()) throw std::logic_error("the components come before the pairs");
    if (second.size() != first.size() || shifts.size() != first.size())
        throw std::invalid_argument("a second point and a shift for each first one");
    Fft& fft = *pair_fft_;
    const std::size_t points = fft.points(), n = components_.size();
    const auto box = places(components_, Int3{0, 0, 0}, fft.grid());
    DeviceArray<std::int64_t> at;
    at.upload(box.data(), box.size());
    DeviceArray<Complex> a, b, pairs, rho;
    // of an augmentation: the projections of the bands of both points, the
    // products of them and the rows with their part
    const bool augmented = pair_rows_.size() > 0;
    const std::size_t rows = size(), projectors = static_cast<std::size_t>(h_.projections());
    DeviceArray<Complex> bra, ket, products, whole;
    const std::size_t most = std::max<std::size_t>(1, kPairBytes / (points * sizeof(Complex)));
    for (std::size_t i = 0; i < first.size(); ++i) {
        const Point &p = mesh_.at(static_cast<std::size_t>(first[i])), &q = mesh_.at(static_cast<std::size_t>(second[i]));
        const Slot &sp = slot_of(spin, p), &sq = slot_of(other_spin < 0 ? spin : other_spin, q);
        const Bands of_first = range(bands, sp), of_second = range(others, sq);
        const int from = of_first.from, count_first = of_first.count, end = from + count_first;
        const int low = of_second.from, count_second = of_second.count, high = low + count_second;
        const int na = static_cast<int>(std::min<std::size_t>(most, static_cast<std::size_t>(count_first)));
        if (na == 0 || count_second == 0) continue;
        const int nb = static_cast<int>(std::min<std::size_t>(std::max<std::size_t>(1, most / static_cast<std::size_t>(na)),
                                                              static_cast<std::size_t>(count_second)));
        const std::size_t room = static_cast<std::size_t>(na) * static_cast<std::size_t>(nb);
        a.reserve(points * static_cast<std::size_t>(na));
        b.reserve(points * static_cast<std::size_t>(nb));
        pairs.reserve(points * room);
        rho.reserve(n * room);
        if (augmented) {
            projected(sp, p, end, bra);
            projected(sq, q, high, ket);
            products.reserve(left_.size() * room);
            whole.reserve(rows * room);
        }
        for (int k = from; k < end; k += na) {
            const int ca = std::min(na, end - k);
            in_boxes(sp, p, Int3{0, 0, 0}, k, ca, fft, a.data());
            for (int j = low; j < high; j += nb) {
                const int cb = std::min(nb, high - j), count = ca * cb;
                in_boxes(sq, q, shifts[i], j, cb, fft, b.data());
                pair_kernel<<<blocks(points * static_cast<std::size_t>(count)), kThreads>>>(points, ca, cb, a.data(),
                                                                                            b.data(), pairs.data());
                check_cuda(cudaGetLastError(), "the products of the bands");
                fft.to_reciprocal(pairs.data(), count);
                gather(pairs.data(), points, at.data(), n, count, 1.0 / static_cast<double>(points), rho.data());
                if (!augmented) {
                    visit(i, p, q, sp, sq, k, ca, j, cb, rho.data());
                    continue;
                }
                const std::size_t of_pairs = left_.size(), here = static_cast<std::size_t>(count);
                products_kernel<<<blocks(of_pairs * here), kThreads>>>(
                    of_pairs, projectors, ca, cb, left_.data(), right_.data(),
                    bra.data() + projectors * static_cast<std::size_t>(k),
                    ket.data() + projectors * static_cast<std::size_t>(j), products.data());
                padded_kernel<<<blocks(rows * here), kThreads>>>(n, rows, here, rho.data(), whole.data());
                check_cuda(cudaGetLastError(), "the products of the projections");
                blas_.gemm(Op::N, Op::N, static_cast<int>(rows), count, static_cast<int>(of_pairs), kOne,
                           pair_rows_.data(), static_cast<int>(rows), products.data(), static_cast<int>(of_pairs), kOne,
                           whole.data(), static_cast<int>(rows));
                visit(i, p, q, sp, sq, k, ca, j, cb, whole.data());
            }
        }
    }
}

void Rpa::add(int spin, std::span<const int> first, std::span<const int> second, std::span<const Int3> shifts,
              double scale) {
    MDAPY_SPAN("rpa_add");
    if (!overlaps_.empty()) throw std::logic_error("the energy takes no augmentation");
    const std::size_t n = components_.size(), rows = size(), nf = frequencies_.size();
    DeviceArray<Complex> left, right, head, bra, ket, product, factors;
    DeviceArray<double> weights;
    const double root = std::sqrt(4.0 * std::numbers::pi);
    each_pairs(spin, first, second, shifts, [&](std::size_t i, const Point& p, const Point& q, const Slot& sp,
                                                const Slot& sq, int k, int ca, int j, int cb, const Complex* rho) {
        const std::size_t waves = sp.waves;
        const int count = ca * cb;
        const std::size_t pairs_here = static_cast<std::size_t>(count);
        left.reserve(rows * pairs_here);
        right.reserve(rows * pairs_here);
        // the weight g of each pair and the difference of its energies
        std::vector<double> g(pairs_here), d(pairs_here);
        for (int y = 0; y < cb; ++y)
            for (int x = 0; x < ca; ++x) {
                const std::size_t t = static_cast<std::size_t>(y * ca + x);
                const std::size_t u = static_cast<std::size_t>(k + x), v = static_cast<std::size_t>(j + y);
                const double f = sp.occupations[u], other = sq.occupations[v];
                g[t] = f <= kEmpty ? 0.0 : other > kEmpty ? 0.5 * (f - other) : f;
                d[t] = sq.energies[v] - sp.energies[u];
            }
        if (extra_ > 0) {  // sqrt(4 pi) <n|v|n'> / (e_n' - e_n)
            if (first[i] != second[i]) throw std::invalid_argument("q = 0 joins a k-point with itself");
            set_potential(spin);
            h_.set_k(p.k);
            bra.reserve(waves * static_cast<std::size_t>(cb));
            ket.reserve(2 * waves * static_cast<std::size_t>(ca));
            product.reserve(pairs_here);
            std::vector<Complex> limits(3 * pairs_here), v(pairs_here);
            Complex *bands = ket.data(), *slopes = bands + waves * static_cast<std::size_t>(ca);
            turned(sp, p, k, ca, bands);
            turned(sq, q, j, cb, bra.data());
            for (int c = 0; c < 3; ++c) {
                h_.apply_velocity(bands, slopes, ca, c);
                // (bands of k, bands of k + q): <v n|n'> = <n|v|n'>
                blas_.gemm(Op::C, Op::N, ca, cb, static_cast<int>(waves), kOne, slopes, static_cast<int>(waves),
                           bra.data(), static_cast<int>(waves), kZero, product.data(), ca);
                product.download(v.data(), pairs_here);
                for (std::size_t t = 0; t < pairs_here; ++t) {
                    const double f = std::abs(d[t]) > kOneLevel ? root / d[t] : 0.0;
                    limits[3 * t + static_cast<std::size_t>(c)] = make_cuDoubleComplex(f * v[t].x, f * v[t].y);
                }
            }
            for (std::size_t t = 0; t < pairs_here; ++t)
                for (std::size_t x = 0; x < 3; ++x)
                    for (std::size_t y = 0; y < 3; ++y) {
                        const Complex l = limits[3 * t + x], r = limits[3 * t + y];
                        transitions_[3 * x + y] += scale * g[t] * d[t] * (l.x * r.x + l.y * r.y);
                    }
            head.assign(limits.data(), limits.size());
        }
        rows_kernel<<<blocks(rows * pairs_here), kThreads>>>(n, extra_, count, rho, roots_.data(), head.data(),
                                                            left.data());
        check_cuda(cudaGetLastError(), "the rows of the response");
        std::vector<double> w(pairs_here);
        for (std::size_t f = 0; f < nf; ++f) {
            const double w2 = frequencies_[f] * frequencies_[f];
            for (std::size_t t = 0; t < pairs_here; ++t) w[t] = scale * g[t] * d[t] / (d[t] * d[t] + w2);
            weights.assign(w.data(), w.size());
            weigh_kernel<<<blocks(rows * pairs_here), kThreads>>>(rows, count, weights.data(), left.data(),
                                                                 right.data());
            check_cuda(cudaGetLastError(), "the weights of the response");
            const int r = static_cast<int>(rows);
            blas_.gemm(Op::N, Op::C, r, r, count, kOne, right.data(), r, left.data(), r, kOne,
                       x_.data() + f * rows * rows, r);
        }
        std::vector<Complex> z(others_.empty() ? 0 : pairs_here);
        for (std::size_t f = 0; f < others_.size(); ++f) {
            const Complex square = cuCmul(others_[f], others_[f]);
            for (std::size_t t = 0; t < pairs_here; ++t)
                z[t] = cuCdiv(make_cuDoubleComplex(scale * g[t] * d[t], 0.0),
                              make_cuDoubleComplex(d[t] * d[t] - square.x, -square.y));
            factors.assign(z.data(), z.size());
            weigh_complex_kernel<<<blocks(rows * pairs_here), kThreads>>>(rows, count, factors.data(), left.data(),
                                                                         right.data());
            check_cuda(cudaGetLastError(), "the weights of the response");
            const int r = static_cast<int>(rows);
            blas_.gemm(Op::N, Op::C, r, r, count, kOne, right.data(), r, left.data(), r, kOne,
                       x_.data() + (nf + f) * rows * rows, r);
        }
    });
}

void Rpa::begin_spectrum(std::vector<Int3> components, std::vector<double> nodes, std::span<const Complex> pairs) {
    if (components.empty() || nodes.size() < 2 || nodes.front() != 0.0 || !std::ranges::is_sorted(nodes))
        throw std::invalid_argument("components, and two nodes of energy or more, ascending from zero");
    const std::size_t of_pairs = left_.size(), rows = of_pairs == 0 ? components.size() : pairs.size() / of_pairs;
    if (rows < components.size() || pairs.size() != rows * of_pairs)
        throw std::invalid_argument("with an augmentation, and only then, rows of the pairs for each component or more");
    pair_rows_.upload(pairs.data(), pairs.size());
    extra_ = rows - components.size();
    set_components(std::move(components));
    frequencies_ = std::move(nodes);
    others_.clear();
    x_.resize(size() * size() * frequencies_.size());
    x_.zero();
}

void Rpa::add_spectrum(int spin, std::span<const int> first, std::span<const int> second, std::span<const Int3> shifts,
                       std::span<const double> scales) {
    MDAPY_SPAN("rpa_add_spectrum");
    if (scales.size() != first.size()) throw std::invalid_argument("a scale for each pair of points");
    struct Entry {
        int node = 0, pair = 0;
        double weight = 0.0;
    };
    std::vector<Entry> entries;
    DeviceArray<int> nodes, starts, pairs;
    DeviceArray<double> weights;
    const std::size_t n = size();
    each_pairs(spin, first, second, shifts, [&](std::size_t i, const Point&, const Point&, const Slot& sp,
                                                const Slot& sq, int k, int ca, int j, int cb, const Complex* rho) {
        entries.clear();
        for (int y = 0; y < cb; ++y)
            for (int x = 0; x < ca; ++x) {
                const std::size_t u = static_cast<std::size_t>(k + x), v = static_cast<std::size_t>(j + y);
                const double f = sp.occupations[u], other = sq.occupations[v], d = sq.energies[v] - sp.energies[u];
                const double w = scales[i] * f * (1.0 - other) * (d < 0.0 ? -1.0 : 1.0), energy = std::abs(d);
                if (f <= kEmpty || w == 0.0) continue;
                if (energy > frequencies_.back()) throw std::invalid_argument("a transition beyond the last node");
                const auto after = std::ranges::upper_bound(frequencies_, energy);
                const std::size_t high = std::min(static_cast<std::size_t>(after - frequencies_.begin()),
                                                  frequencies_.size() - 1);
                const double low = frequencies_[high - 1], share = (energy - low) / (frequencies_[high] - low);
                const int node = static_cast<int>(high), pair = y * ca + x;
                entries.push_back({.node = node - 1, .pair = pair, .weight = w * (1.0 - share)});
                entries.push_back({.node = node, .pair = pair, .weight = w * share});
            }
        if (entries.empty()) return;
        std::ranges::stable_sort(entries, {}, &Entry::node);
        std::vector<int> node, start, pair;
        std::vector<double> weight;
        for (const Entry& e : entries) {
            if (node.empty() || node.back() != e.node) {
                node.push_back(e.node);
                start.push_back(static_cast<int>(pair.size()));
            }
            pair.push_back(e.pair);
            weight.push_back(e.weight);
        }
        start.push_back(static_cast<int>(pair.size()));
        nodes.assign(node.data(), node.size());
        starts.assign(start.data(), start.size());
        pairs.assign(pair.data(), pair.size());
        weights.assign(weight.data(), weight.size());
        spectrum_kernel<<<blocks(n * n * node.size()), kThreads>>>(n, node.size(), nodes.data(), starts.data(),
                                                                   pairs.data(), weights.data(), rho, x_.data());
        check_cuda(cudaGetLastError(), "the spectrum of the response");
    });
}

void Rpa::begin_transverse(std::vector<Int3> components, std::span<const Complex> functions,
                           std::span<const Complex> pairs) {
    const std::size_t n = components.size(), of_pairs = left_.size();
    if (n == 0 || functions.empty() || functions.size() % n != 0)
        throw std::invalid_argument("components, and a number of each in every operator");
    const std::size_t count = functions.size() / n;
    if (!pairs.empty() && pairs.size() != count * of_pairs)
        throw std::invalid_argument("a number of each pair of projectors in every operator");
    // the part of the projectors comes in rows of its own after the components
    extra_ = pairs.empty() ? 0 : count;
    const std::size_t rows = n + extra_;
    std::vector<Complex> all(count * rows, kZero);
    std::ranges::copy(functions, all.begin());
    for (std::size_t i = 0; i < extra_; ++i) all[(n + i) * count + i] = kOne;
    operators_.upload(all.data(), all.size());
    std::vector<Complex> added(pairs.empty() ? 0 : rows * of_pairs, kZero);
    for (std::size_t e = 0; e < (pairs.empty() ? 0 : of_pairs); ++e)
        std::ranges::copy(pairs.subspan(e * count, count), added.begin() + static_cast<std::ptrdiff_t>(e * rows + n));
    pair_rows_.upload(added.data(), added.size());
    set_components(std::move(components));
    frequencies_.clear();
    others_.clear();
    x_.resize(count * count);
    x_.zero();
}

void Rpa::add_transverse(std::span<const int> first, std::span<const int> second, std::span<const Int3> shifts,
                         std::span<const double> scales) {
    MDAPY_SPAN("rpa_add_transverse");
    if (!overlaps_.empty()) throw std::logic_error("the transverse response takes no overlap");
    if (scales.size() != first.size()) throw std::invalid_argument("a scale for each pair of points");
    const std::size_t rows = size(), count = operators_.size() / rows;
    const int c = static_cast<int>(count), r = static_cast<int>(rows);
    for (const Slot& s : slots_)
        if (s.slopes.size() != s.energies.size()) throw std::logic_error("the slopes of the occupations come first");
    DeviceArray<Complex> elements, weighed;
    DeviceArray<double> weights;
    std::vector<double> w;
    const auto visit = [&](std::size_t i, const Point&, const Point&, const Slot& sp, const Slot& sq, int k, int ca,
                           int j, int cb, const Complex* rho) {
        const std::size_t pairs = static_cast<std::size_t>(ca) * static_cast<std::size_t>(cb);
        w.resize(pairs);
        for (std::size_t t = 0; t < pairs; ++t) {
            const std::size_t u = static_cast<std::size_t>(k) + t % static_cast<std::size_t>(ca);
            const std::size_t v = static_cast<std::size_t>(j) + t / static_cast<std::size_t>(ca);
            const double d = sp.energies[u] - sq.energies[v];
            w[t] = scales[i] * (std::abs(d) < kSameLevel ? 0.5 * (sp.slopes[u] + sq.slopes[v])
                                                         : (sp.occupations[u] - sq.occupations[v]) / d);
        }
        weights.assign(w.data(), w.size());
        elements.reserve(count * pairs);
        weighed.reserve(count * pairs);
        const int p = ca * cb;
        blas_.gemm(Op::N, Op::N, c, p, r, kOne, operators_.data(), c, rho, r, kZero, elements.data(), c);
        weigh_kernel<<<blocks(count * pairs), kThreads>>>(count, p, weights.data(), elements.data(), weighed.data());
        check_cuda(cudaGetLastError(), "the weights of the response");
        blas_.gemm(Op::N, Op::C, c, c, p, kOne, weighed.data(), c, elements.data(), c, kOne, x_.data(), c);
    };
    // the pairs with electrons in the first band, then those with them in the second alone
    each_pairs(0, first, second, shifts, visit, Bands{}, Bands{.part = Part::kept}, 1);
    each_pairs(0, first, second, shifts, visit, Bands{.part = Part::empty}, Bands{.part = Part::held}, 1);
}

std::vector<Complex> Rpa::combine(std::span<const Complex> coefficients) {
    MDAPY_SPAN("rpa_combine");
    const std::size_t nodes = frequencies_.size(), square = size() * size();
    if (nodes == 0 || coefficients.empty() || coefficients.size() % nodes != 0)
        throw std::invalid_argument("a coefficient for each node in every row");
    const std::size_t rows = coefficients.size() / nodes;
    DeviceArray<Complex> c, out(square * rows);
    c.upload(coefficients.data(), coefficients.size());
    blas_.gemm(Op::N, Op::N, static_cast<int>(square), static_cast<int>(rows), static_cast<int>(nodes), kOne, x_.data(),
               static_cast<int>(square), c.data(), static_cast<int>(nodes), kZero, out.data(), static_cast<int>(square));
    std::vector<Complex> host(out.size());
    out.download(host.data(), host.size());
    return host;
}

std::vector<Complex> Rpa::matrices() const {
    std::vector<Complex> out(x_.size());
    x_.download(out.data(), out.size());
    return out;
}

void Rpa::set_matrices(std::span<const Complex> x) {
    if (x.size() != x_.size()) throw std::invalid_argument("matrices of another size");
    x_.upload(x.data(), x.size());
}

RpaDeterminants Rpa::determinants(std::span<const int> counts, std::span<const double> windows,
                                  std::span<const int> chosen) {
    MDAPY_SPAN("rpa_determinants");
    const std::size_t n = components_.size(), rows = size();
    if (windows.size() != counts.size() * n) throw std::invalid_argument("a window of every component for each cutoff");
    RpaDeterminants out;
    DeviceArray<Complex> matrix(n * n), diagonal(rows), wings;
    DeviceArray<double> t;
    std::vector<Complex> values(rows);
    for (std::size_t c = 0; c < counts.size(); ++c) {
        if (counts[c] < 1 || static_cast<std::size_t>(counts[c]) > n)
            throw std::invalid_argument("a cutoff holds one component or more, and no more than there are");
        const std::size_t m = static_cast<std::size_t>(counts[c]);
        const int mm = counts[c];
        const double* window = windows.data() + c * n;
        t.assign(window, m);
        for (const int f : chosen) {
            if (f < 0 || static_cast<std::size_t>(f) >= frequencies_.size())
                throw std::invalid_argument("a frequency that was not given");
            const Complex* x = x_.data() + static_cast<std::size_t>(f) * rows * rows;
            windowed_kernel<<<blocks(m * m), kThreads>>>(m, extra_, rows, t.data(), x, matrix.data());
            check_cuda(cudaGetLastError(), "the response within a cutoff");
            auto read_diagonal = [&] {
                blas_.copy(mm, matrix.data(), mm + 1, diagonal.data(), 1);
                diagonal.download(values.data(), m);
            };
            read_diagonal();
            double trace = 0.0, logarithm = 0.0;
            for (std::size_t i = 0; i < m; ++i) trace += values[i].x - 1.0;
            if (lapack_.potrf(matrix.data(), mm) != 0)
                throw std::runtime_error("the response of the bands is not positive");
            read_diagonal();
            for (std::size_t i = 0; i < m; ++i) logarithm += 2.0 * std::log(values[i].x);
            out.logarithm.push_back(logarithm);
            out.trace.push_back(trace);
            if (extra_ == 0) continue;
            std::array<Complex, 9> corner{};
            for (std::size_t j = 0; j < 3; ++j)
                check_cuda(cudaMemcpy(corner.data() + 3 * j, x + j * rows, 3 * sizeof(Complex), cudaMemcpyDeviceToHost),
                           "cudaMemcpy from the GPU");
            wings.reserve(3 * m);
            wings_kernel<<<blocks(3 * m), kThreads>>>(m, rows, t.data(), x, wings.data());
            check_cuda(cudaGetLastError(), "the wings of the response");
            blas_.trsm(3, mm, matrix.data(), mm, wings.data(), 3);
            std::vector<Complex> y(3 * m);
            wings.download(y.data(), y.size());
            for (std::size_t i = 0; i < 3; ++i)
                for (std::size_t j = 0; j < 3; ++j) {
                    double screened = 0.0;
                    for (std::size_t g = 0; g < m; ++g)
                        screened += y[3 * g + i].x * y[3 * g + j].x + y[3 * g + i].y * y[3 * g + j].y;
                    out.bare.push_back(corner[3 * j + i].x);
                    out.head.push_back((i == j ? 1.0 : 0.0) + corner[3 * j + i].x - screened);
                }
        }
    }
    return out;
}

std::vector<Complex> Rpa::screen(std::span<const int> counts, std::span<const double> windows,
                                 std::span<const double> combinations, std::span<const double> directions) {
    MDAPY_SPAN("rpa_screen");
    const std::size_t n = components_.size(), rows = size(), nf = frequencies_.size() + others_.size();
    if (counts.empty() || windows.size() != counts.size() * n) throw std::invalid_argument("a window of every component for each cutoff");
    if (combinations.empty() || combinations.size() % counts.size() != 0)
        throw std::invalid_argument("a coefficient for each cutoff in every sum");
    if (directions.size() % 4 != 0 || (extra_ > 0 && directions.empty()))
        throw std::invalid_argument("at q = 0 directions with a weight each");
    if (x_.size() != rows * rows * nf) throw std::logic_error("no response to screen with");
    sums_ = combinations.size() / counts.size();
    screened_.resize(n * n * sums_ * nf);
    screened_.zero();
    std::vector<Complex> tensors;
    DeviceArray<Complex> matrix(n * n), square(n * n), back(n * n), inverse(n * n), unit(n * n);
    DeviceArray<Complex> rights, lefts, after, before, turned, corner;
    DeviceArray<double> t, c_of;
    for (std::size_t c = 0; c < counts.size(); ++c) {
        if (counts[c] < 1 || static_cast<std::size_t>(counts[c]) > n)
            throw std::invalid_argument("a cutoff holds one component or more, and no more than there are");
        const std::size_t m = static_cast<std::size_t>(counts[c]);
        const int mm = counts[c];
        t.assign(windows.data() + c * n, m);
        std::vector<double> coefficients(sums_);
        for (std::size_t s = 0; s < sums_; ++s) coefficients[s] = combinations[s * counts.size() + c];
        c_of.assign(coefficients.data(), sums_);
        identity_kernel<<<blocks(m * m), kThreads>>>(m, unit.data());
        for (std::size_t f = 0; f < nf; ++f) {
            const Complex* x = x_.data() + f * rows * rows;
            windowed_kernel<<<blocks(m * m), kThreads>>>(m, extra_, rows, t.data(), x, matrix.data());
            check_cuda(cudaGetLastError(), "the response within a cutoff");
            // A = 1 + X is not Hermitian off the imaginary axis: A^H A = R^H R,
            // and A^-1 = R^-1 (A R^-1)^H
            blas_.gemm(Op::C, Op::N, mm, mm, mm, kOne, matrix.data(), mm, matrix.data(), mm, kZero, square.data(), mm);
            if (lapack_.potrf(square.data(), mm) != 0)
                throw std::runtime_error("the dielectric matrix of the bands has no inverse");
            check_cuda(cudaMemcpy(back.data(), unit.data(), m * m * sizeof(Complex), cudaMemcpyDeviceToDevice),
                       "cudaMemcpy of the unit vectors");
            blas_.trsm(mm, mm, square.data(), mm, back.data(), mm);
            blas_.trsm(mm, mm, square.data(), mm, matrix.data(), mm);
            blas_.gemm(Op::N, Op::C, mm, mm, mm, kOne, back.data(), mm, matrix.data(), mm, kZero, inverse.data(), mm);
            if (extra_ > 0) {
                // of the whole matrix [H U'; U A] along q the block of its inverse
                // is A^-1 + A^-1 U q (q.L.q)^-1 q U' A^-1, L = H - U' A^-1 U
                rights.reserve(3 * m);
                lefts.reserve(3 * m);
                after.reserve(3 * m);
                before.reserve(3 * m);
                turned.reserve(3 * m);
                corner.reserve(9);
                wings_kernel<<<blocks(3 * m), kThreads>>>(m, rows, t.data(), x, lefts.data());
                sides_kernel<<<blocks(3 * m), kThreads>>>(m, rows, t.data(), x, rights.data());
                check_cuda(cudaGetLastError(), "the wings of the response");
                blas_.gemm(Op::N, Op::N, mm, 3, mm, kOne, inverse.data(), mm, rights.data(), mm, kZero, after.data(), mm);
                blas_.gemm(Op::N, Op::N, 3, mm, mm, kOne, lefts.data(), 3, inverse.data(), mm, kZero, before.data(), 3);
                blas_.gemm(Op::N, Op::N, 3, 3, mm, kOne, lefts.data(), 3, after.data(), mm, kZero, corner.data(), 3);
                std::array<Complex, 9> tensor{}, part{}, average{};
                corner.download(part.data(), 9);
                for (std::size_t j = 0; j < 3; ++j)
                    check_cuda(cudaMemcpy(tensor.data() + 3 * j, x + j * rows, 3 * sizeof(Complex),
                                          cudaMemcpyDeviceToHost),
                               "cudaMemcpy from the GPU");
                for (std::size_t i = 0; i < 9; ++i)
                    tensor[i] = make_cuDoubleComplex(tensor[i].x - part[i].x + (i % 4 == 0 ? 1.0 : 0.0),
                                                     tensor[i].y - part[i].y);
                for (std::size_t d = 0; d < directions.size(); d += 4) {
                    const auto q = directions.subspan(d, 4);
                    Complex along = kZero;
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
                tensors.insert(tensors.end(), tensor.begin(), tensor.end());
                corner.upload(average.data(), 9);
                blas_.gemm(Op::N, Op::N, mm, 3, 3, kOne, after.data(), mm, corner.data(), 3, kZero, turned.data(), mm);
                blas_.gemm(Op::N, Op::N, mm, mm, 3, kOne, turned.data(), mm, before.data(), 3, kOne, inverse.data(), mm);
            }
            combine_kernel<<<blocks(m * m), kThreads>>>(m, n, sums_, c_of.data(), t.data(), inverse.data(),
                                                        screened_.data() + f * sums_ * n * n);
            check_cuda(cudaGetLastError(), "the screened interaction");
        }
    }
    x_ = DeviceArray<Complex>();  // the components may take another order from here on
    return tensors;
}

void Rpa::check(const States& s) const {
    if (!overlaps_.empty()) throw std::logic_error("the quasiparticle energies take no augmentation");
    const Slot& slot = slot_of(s.spin, mesh_.at(static_cast<std::size_t>(s.first)));
    if (s.from < 0 || s.count < 1 || s.from + s.count > slot.kept) throw std::invalid_argument("bands that were not kept");
}

std::vector<double> Rpa::sums(std::size_t rows, int columns, const Complex* a, const Complex* b, const double* v) {
    constexpr std::size_t length = std::size_t{kThreads} * 64;
    const std::size_t parts = (rows + length - 1) / length, count = parts * static_cast<std::size_t>(columns);
    DeviceArray<double> found(count);
    sums_kernel<<<static_cast<unsigned>(count), kThreads>>>(rows, parts, length, a, b, v, found.data());
    check_cuda(cudaGetLastError(), "the sums of the columns");
    std::vector<double> shares(count), out(static_cast<std::size_t>(columns), 0.0);
    found.download(shares.data(), count);
    for (std::size_t i = 0; i < count; ++i) out[i / parts] += shares[i];
    return out;
}

Rpa::Elements Rpa::elements(const States& states, std::vector<Int3> components, std::span<const Complex> phases,
                            bool conjugate, int low, int high) {
    MDAPY_SPAN("rpa_elements");
    check(states);
    const std::size_t n = components.size(), ni = frequencies_.size(), nf = ni + others_.size();
    if (n != components_.size() || phases.size() != n)
        throw std::invalid_argument("as many components as those of q, with a phase each");
    if (sums_ == 0 || screened_.size() != n * n * sums_ * nf) throw std::logic_error("screen comes before the elements");
    const int all = slot_of(states.spin, mesh_.at(static_cast<std::size_t>(states.second))).kept;
    if (low < 0 || high < low || high > all) throw std::invalid_argument("bands that were not kept");
    set_components(std::move(components));
    extra_ = 0;
    DeviceArray<Complex> phase, columns, product;
    phase.upload(phases.data(), n);
    DeviceArray<double> device;
    std::vector<double> host;
    const std::size_t count = static_cast<std::size_t>(states.count);
    Elements out{.imaginary = std::vector<double>(ni * sums_ * static_cast<std::size_t>(all) * count),
                 .others = std::vector<double>((nf - ni) * sums_ * static_cast<std::size_t>(high - low) * count)};
    const std::array first{states.first}, second{states.second};
    const std::array<Int3, 1> shifts{states.shift};
    each_pairs(
        states.spin, first, second, shifts,
        [&](std::size_t, const Point&, const Point&, const Slot&, const Slot&, int k, int ca, int j, int cb,
            const Complex* rho) {
            const std::size_t wide = static_cast<std::size_t>(ca), pairs = wide * static_cast<std::size_t>(cb);
            columns.reserve(n * pairs);
            product.reserve(n * pairs);
            columns_kernel<<<blocks(n * pairs), kThreads>>>(n, pairs, rho, roots_.data(), phase.data(), conjugate,
                                                           columns.data());
            check_cuda(cudaGetLastError(), "the elements of the screened interaction");
            // the bands of this block that a frequency takes, and where its sums start
            struct Part {
                int from = 0, to = 0;
                std::size_t at = 0;
            };
            std::vector<Part> parts(nf);
            std::size_t total = 0;
            for (std::size_t f = 0; f < nf; ++f) {
                const int from = f < ni ? j : std::max(low, j), to = f < ni ? j + cb : std::min(high, j + cb);
                parts[f] = {.from = from, .to = std::max(from, to), .at = total};
                total += sums_ * wide * static_cast<std::size_t>(parts[f].to - from);
            }
            device.reserve(total);
            const int nn = static_cast<int>(n);
            for (std::size_t f = 0; f < nf; ++f) {
                const int here = (parts[f].to - parts[f].from) * ca;
                if (here == 0) continue;
                const Complex* w = columns.data() + n * wide * static_cast<std::size_t>(parts[f].from - j);
                for (std::size_t s = 0; s < sums_; ++s) {
                    blas_.gemm(Op::N, Op::N, nn, here, nn, kOne, screened_.data() + (f * sums_ + s) * n * n, nn, w, nn,
                               kZero, product.data(), nn);
                    sums_kernel<<<static_cast<unsigned>(here), kThreads>>>(
                        n, 1, n, w, product.data(), nullptr,
                        device.data() + parts[f].at + s * static_cast<std::size_t>(here));
                    check_cuda(cudaGetLastError(), "the elements of the screened interaction");
                }
            }
            host.resize(total);
            device.download(host.data(), total);
            const std::size_t state = static_cast<std::size_t>(k - states.from);
            const double* next = host.data();
            for (std::size_t f = 0; f < nf; ++f) {
                const bool real = f >= ni;
                const std::size_t bands = static_cast<std::size_t>(real ? high - low : all);
                std::vector<double>& to = real ? out.others : out.imaginary;
                for (std::size_t s = 0; s < sums_; ++s)
                    for (int m = parts[f].from; m < parts[f].to; ++m, next += wide)
                        std::copy_n(next, wide,
                                    to.data() + (((real ? f - ni : f) * sums_ + s) * bands +
                                                 static_cast<std::size_t>(m - (real ? low : 0))) * count + state);
            }
        },
        {.from = states.from, .count = states.count});
    return out;
}

std::vector<double> Rpa::exchange_of(const States& states, std::span<const double> v) {
    MDAPY_SPAN("rpa_exchange_of");
    check(states);
    const Int3 grid = exchange_grid();
    if (exchange_fft_ == nullptr || exchange_fft_->grid() != grid) exchange_fft_ = std::make_unique<Fft>(grid, kernels_);
    Fft& fft = *exchange_fft_;
    const std::size_t points = fft.points();
    if (v.size() != points) throw std::invalid_argument("an interaction on the grid of the exchange");
    const Point &p = mesh_.at(static_cast<std::size_t>(states.first)), &q = mesh_.at(static_cast<std::size_t>(states.second));
    const Slot &sp = slot_of(states.spin, p), &sq = slot_of(states.spin, q);
    std::vector<double> out(static_cast<std::size_t>(states.count), 0.0);
    const int most = static_cast<int>(std::max<std::size_t>(1, kPairBytes / (points * sizeof(Complex))));
    DeviceArray<double> on_grid;
    on_grid.upload(v.data(), points);
    const int na = std::min(most, states.count), nb = std::min(std::max(1, most / na), std::max(1, sq.held));
    DeviceArray<Complex> a(points * static_cast<std::size_t>(na)), b(points * static_cast<std::size_t>(nb));
    DeviceArray<Complex> pairs(points * static_cast<std::size_t>(na) * static_cast<std::size_t>(nb));
    const double scale = 1.0 / (static_cast<double>(points) * static_cast<double>(points));
    for (int k = 0; k < states.count; k += na) {
        const int ca = std::min(na, states.count - k);
        in_boxes(sp, p, Int3{0, 0, 0}, states.from + k, ca, fft, a.data());
        for (int j = 0; j < sq.held; j += nb) {
            const int cb = std::min(nb, sq.held - j), count = ca * cb;
            in_boxes(sq, q, states.shift, j, cb, fft, b.data());
            pair_kernel<<<blocks(points * static_cast<std::size_t>(count)), kThreads>>>(points, ca, cb, a.data(),
                                                                                        b.data(), pairs.data());
            check_cuda(cudaGetLastError(), "the products of the bands");
            fft.to_reciprocal(pairs.data(), count);
            const auto found = sums(points, count, pairs.data(), pairs.data(), on_grid.data());
            for (std::size_t i = 0; i < found.size(); ++i)
                out[static_cast<std::size_t>(k) + i % static_cast<std::size_t>(ca)] += scale * found[i];
        }
    }
    return out;
}

std::vector<double> Rpa::expectations(const States& states, std::span<const double> v) {
    MDAPY_SPAN("rpa_expectations");
    check(states);
    if (v.size() != points_) throw std::invalid_argument("a potential on the grid");
    Fft fft(grid_, kernels_);
    const Point& p = mesh_.at(static_cast<std::size_t>(states.first));
    DeviceArray<double> on_grid;
    on_grid.upload(v.data(), points_);
    DeviceArray<Complex> boxes(points_);
    std::vector<double> out;
    for (int i = 0; i < states.count; ++i) {
        in_boxes(slot_of(states.spin, p), p, Int3{0, 0, 0}, states.from + i, 1, fft, boxes.data());
        out.push_back(sums(points_, 1, boxes.data(), boxes.data(), on_grid.data())[0] / static_cast<double>(points_));
    }
    return out;
}

std::array<double, 9> Rpa::curvature(std::size_t slot, int spin, const Vec3& k) {
    MDAPY_SPAN("rpa_curvature");
    const Slot& s = slots_.at(slot);
    std::array<double, 9> out{};
    if (s.held == 0) return out;
    set_potential(spin);
    const std::size_t total = s.waves * static_cast<std::size_t>(s.held);
    DeviceArray<Complex> slopes(total), product(static_cast<std::size_t>(s.held) * static_cast<std::size_t>(s.held));
    std::vector<Complex> values(product.size());
    const int n = static_cast<int>(s.waves);
    for (std::size_t b = 0; b < 3; ++b)
        for (const double sign : {1.0, -1.0}) {
            Vec3 a{0.0, 0.0, 0.0};
            a[b] = sign * kStep;
            h_.set_vector_potential(a);
            h_.set_k(k);
            for (int c = 0; c < 3; ++c) {
                h_.apply_velocity(s.bands.data(), slopes.data(), s.held, c);
                blas_.gemm(Op::C, Op::N, s.held, s.held, n, kOne, s.bands.data(), n, slopes.data(), n, kZero,
                           product.data(), s.held);
                product.download(values.data(), values.size());
                for (std::size_t i = 0; i < static_cast<std::size_t>(s.held); ++i)
                    out[3 * static_cast<std::size_t>(c) + b] +=
                        s.occupations[i] * sign * values[i * static_cast<std::size_t>(s.held) + i].x / (2.0 * kStep);
            }
        }
    h_.set_vector_potential(Vec3{0.0, 0.0, 0.0});
    return out;
}

std::vector<Complex> exchange_correlation_kernel(Potentials& potentials, const double* rho, int spins, const Vec3& q,
                                                 std::span<const Int3> components) {
    MDAPY_SPAN("exchange_correlation_kernel");
    Fft& fft = potentials.fft();
    const std::size_t points = fft.points(), n = components.size(), all = static_cast<std::size_t>(spins) * n;
    const Int3 grid = fft.grid();
    std::vector<std::int64_t> box(n);
    for (std::size_t g = 0; g < n; ++g) {
        std::int64_t at = 0;
        for (std::size_t d = 0; d < 3; ++d) {
            const int m = components[g][d] % grid[d];
            at = at * grid[d] + (m < 0 ? m + grid[d] : m);
        }
        box[g] = at;
    }
    DeviceArray<std::int64_t> places;
    places.upload(box.data(), n);
    const std::size_t total = static_cast<std::size_t>(spins) * points;
    DeviceArray<Complex> change(total), whole(total), part(total), column(all);
    std::vector<Complex> out(all * all);
    for (std::size_t c = 0; c < all; ++c) {
        change.zero();
        Complex* wave = change.data() + c / n * points;
        check_cuda(cudaMemcpy(wave + box[c % n], &kOne, sizeof(Complex), cudaMemcpyHostToDevice), "cudaMemcpy to the GPU");
        fft.to_real(wave, 1);
        potentials.respond_q(rho, q, change.data(), nullptr, whole.data(), part.data(), c > 0);
        fft.to_reciprocal(part.data(), spins);
        for (std::size_t s = 0; s < static_cast<std::size_t>(spins); ++s)
            gather(part.data() + s * points, points, places.data(), n, 1, 1.0 / static_cast<double>(points),
                   column.data() + s * n);
        column.download(out.data() + c * all, all);
    }
    return out;
}

}  // namespace mdapy::dft
