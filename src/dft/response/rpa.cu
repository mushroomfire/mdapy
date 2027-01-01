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

// the identity (n, n)
__global__ void identity_kernel(std::size_t n, Complex* out) {
    const std::size_t k = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (k >= n * n) return;
    out[k] = make_cuDoubleComplex(k % n == k / n ? 1.0 : 0.0, 0.0);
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
    spin_ = spin;
}

std::vector<double> Rpa::solve(std::size_t slot, int spin, const Vec3& k, int keep) {
    MDAPY_SPAN("rpa_solve");
    if (slot > slots_.size()) throw std::invalid_argument("the slots are filled in turn");
    set_potential(spin);
    h_.set_k(k);
    const std::size_t n = h_.plane_waves();
    const int nn = static_cast<int>(n);
    DeviceArray<Complex> h(n * n);
    {
        DeviceArray<Complex> unit(n * n);
        identity_kernel<<<blocks(n * n), kThreads>>>(n, unit.data());
        check_cuda(cudaGetLastError(), "the unit vectors");
        h_.apply(unit.data(), h.data(), nn);
    }
    Slot s;
    s.waves = n;
    s.kept = keep < 0 ? nn : std::min(keep, nn);
    lapack_.eigh(h.data(), nn, s.energies, s.kept);
    if (s.kept == nn) {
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

void Rpa::begin(std::vector<Int3> components, std::vector<double> roots, std::vector<double> frequencies, bool zero) {
    if (roots.size() != components.size() || components.empty() || frequencies.empty())
        throw std::invalid_argument("components with a root each, and frequencies");
    components_ = std::move(components);
    roots_host_ = std::move(roots);
    frequencies_ = std::move(frequencies);
    extra_ = zero ? 3 : 0;
    transitions_.fill(0.0);
    // <n|exp(-i(q+G).r)|n'> is right where no other component of the product
    // of two bands falls on G
    Int3 reach{0, 0, 0}, grid{};
    for (const auto& m : components_)
        for (std::size_t d = 0; d < 3; ++d) reach[d] = std::max(reach[d], std::abs(m[d]));
    // k + q may leave the first zone: a shift of one reciprocal vector
    for (std::size_t d = 0; d < 3; ++d) grid[d] = good_size(2 * largest_[d] + reach[d] + 2);
    if (pair_fft_ == nullptr || pair_fft_->grid() != grid) pair_fft_ = std::make_unique<Fft>(grid, kernels_);
    for (double& r : roots_host_) r *= std::sqrt(4.0 * std::numbers::pi);
    roots_.upload(roots_host_.data(), roots_host_.size());
    x_.resize(size() * size() * frequencies_.size());
    x_.zero();
}

void Rpa::add(int spin, std::span<const int> first, std::span<const int> second, std::span<const Int3> shifts,
              double scale) {
    MDAPY_SPAN("rpa_add");
    if (components_.empty()) throw std::logic_error("begin comes before add");
    if (second.size() != first.size() || shifts.size() != first.size())
        throw std::invalid_argument("a second point and a shift for each first one");
    Fft& fft = *pair_fft_;
    const std::size_t points = fft.points(), n = components_.size(), rows = size(), nf = frequencies_.size();
    const auto box = places(components_, Int3{0, 0, 0}, fft.grid());
    DeviceArray<std::int64_t> at;
    at.upload(box.data(), box.size());
    DeviceArray<Complex> a, b, pairs, rho, left, right, head, bra, ket, product;
    DeviceArray<double> weights;
    const std::size_t most = std::max<std::size_t>(1, kPairBytes / (points * sizeof(Complex)));
    const double root = std::sqrt(4.0 * std::numbers::pi);
    for (std::size_t i = 0; i < first.size(); ++i) {
        const Point &p = mesh_.at(static_cast<std::size_t>(first[i])), &q = mesh_.at(static_cast<std::size_t>(second[i]));
        const Slot &sp = slot_of(spin, p), &sq = slot_of(spin, q);
        const std::size_t waves = sp.waves;
        const int na = static_cast<int>(std::min<std::size_t>(most, static_cast<std::size_t>(sp.held)));
        if (na == 0) continue;
        const int nb = static_cast<int>(std::min<std::size_t>(std::max<std::size_t>(1, most / static_cast<std::size_t>(na)),
                                                              static_cast<std::size_t>(sq.kept)));
        const std::size_t room = static_cast<std::size_t>(na) * static_cast<std::size_t>(nb);
        a.reserve(points * static_cast<std::size_t>(na));
        b.reserve(points * static_cast<std::size_t>(nb));
        pairs.reserve(points * room);
        rho.reserve(n * room);
        left.reserve(rows * room);
        right.reserve(rows * room);
        if (extra_ > 0) {
            if (first[i] != second[i]) throw std::invalid_argument("q = 0 joins a k-point with itself");
            set_potential(spin);
            h_.set_k(p.k);
            bra.reserve(waves * static_cast<std::size_t>(nb));
            ket.reserve(2 * waves * static_cast<std::size_t>(na));
            product.reserve(room);
        }
        for (int k = 0; k < sp.held; k += na) {
            const int ca = std::min(na, sp.held - k);
            in_boxes(sp, p, Int3{0, 0, 0}, k, ca, fft, a.data());
            for (int j = 0; j < sq.kept; j += nb) {
                const int cb = std::min(nb, sq.kept - j), count = ca * cb;
                const std::size_t pairs_here = static_cast<std::size_t>(count);
                in_boxes(sq, q, shifts[i], j, cb, fft, b.data());
                pair_kernel<<<blocks(points * pairs_here), kThreads>>>(points, ca, cb, a.data(), b.data(), pairs.data());
                check_cuda(cudaGetLastError(), "the products of the bands");
                fft.to_reciprocal(pairs.data(), count);
                gather(pairs.data(), points, at.data(), n, count, 1.0 / static_cast<double>(points), rho.data());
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
                    std::vector<Complex> limits(3 * pairs_here), v(pairs_here);
                    Complex *bands = ket.data(), *slopes = bands + waves * static_cast<std::size_t>(na);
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
                rows_kernel<<<blocks(rows * pairs_here), kThreads>>>(n, extra_, count, rho.data(), roots_.data(),
                                                                    head.data(), left.data());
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
            }
        }
    }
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

}  // namespace mdapy::dft
