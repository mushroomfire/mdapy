// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "dft/response/gamma_rpa.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <numbers>
#include <ranges>
#include <stdexcept>

#include "dft/core/check.h"
#include "dft/core/profile.h"
#include "dft/hamiltonian/gamma.h"
#include "dft/response/screened.cuh"

namespace mdapy::dft {

namespace {

using screened::blocks;
using screened::kThreads;

// bytes of the boxes of the pairs of bands worked on together
constexpr std::size_t kPairBytes = std::size_t{512} << 20;
// the columns of H that are made together
constexpr std::size_t kColumns = 1024;
// the occupation up to which a band holds no electrons
constexpr double kEmpty = 1e-10;
// the difference of two energies, hartree, up to which they are one level
constexpr double kOneLevel = 1e-7;

// The functions in turn: |0>, then c_G and s_G of each G of the half sphere.
// The columns from first of the unit vectors, as psi(G) of the half sphere.
__global__ void functions_kernel(std::size_t half, std::size_t first, std::size_t count, Complex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= half * count) return;
    const std::size_t g = i % half, function = first + i / half;
    const double part = 1.0 / std::numbers::sqrt2;
    if (g != (function + 1) / 2)
        out[i] = make_cuDoubleComplex(0.0, 0.0);
    else if (function == 0)
        out[i] = make_cuDoubleComplex(1.0, 0.0);
    else
        out[i] = function % 2 == 1 ? make_cuDoubleComplex(part, 0.0) : make_cuDoubleComplex(0.0, -part);
}

// out (n, count), n = 2 half - 1: the components of real functions psi (half, count)
__global__ void components_kernel(std::size_t half, std::size_t count, const Complex* psi, double* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x, n = 2 * half - 1;
    if (i >= n * count) return;
    const std::size_t function = i % n;
    const Complex x = psi[i / n * half + (function + 1) / 2];
    out[i] = function == 0 ? x.x : std::numbers::sqrt2 * (function % 2 == 1 ? x.x : -x.y);
}

// and back
__global__ void waves_kernel(std::size_t half, std::size_t count, const double* c, Complex* psi) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x, n = 2 * half - 1;
    if (i >= half * count) return;
    const std::size_t g = i % half;
    const double* column = c + i / half * n;
    const double part = 1.0 / std::numbers::sqrt2;
    psi[i] = g == 0 ? make_cuDoubleComplex(column[0], 0.0)
                    : make_cuDoubleComplex(part * column[2 * g - 1], -part * column[2 * g]);
}

// out (n, count) the whole sphere of real functions psi (half, count): from[g]
// the G in the half, or -1 - that of -G
__global__ void whole_kernel(std::size_t n, std::size_t half, std::size_t count, const int* from, const Complex* psi,
                             Complex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n * count) return;
    const int g = from[i % n];
    const Complex x = psi[i / n * half + static_cast<std::size_t>(g < 0 ? -1 - g : g)];
    out[i] = make_cuDoubleComplex(x.x, g < 0 ? -x.y : x.y);
}

// out (half, count) = i times the components at[g] of a (n, count)
__global__ void half_kernel(std::size_t n, std::size_t half, std::size_t count, const int* at, const Complex* a,
                            Complex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= half * count) return;
    const Complex x = a[i / half * n + static_cast<std::size_t>(at[i % half])];
    out[i] = make_cuDoubleComplex(-x.y, x.x);
}

// the real box (i, j) of the pairs, i the faster
__global__ void real_pair_kernel(std::size_t points, std::size_t na, std::size_t nb, const double* a, const double* b,
                                 double* out) {
    const std::size_t t = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (t >= points * na * nb) return;
    const std::size_t r = t % points, pair = t / points;
    out[t] = a[pair % na * points + r] * b[pair / na * points + r];
}

// the rows of the pairs: extra rows of head, then roots_g times the real and the
// imaginary part of rho_p(g)
__global__ void real_rows_kernel(std::size_t half, std::size_t extra, std::size_t pairs, const Complex* rho,
                                 const double* roots, const double* head, double* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x, rows = 2 * half + extra;
    if (i >= rows * pairs) return;
    const std::size_t row = i % rows, p = i / rows;
    if (row < extra) {
        out[i] = head[p * extra + row];
        return;
    }
    const std::size_t part = row - extra, g = part / 2;
    const Complex x = rho[p * half + g];
    out[i] = roots[g] * (part % 2 == 0 ? x.x : x.y);
}

// out_p = d_p a_p of the columns
__global__ void weigh_kernel(std::size_t rows, std::size_t pairs, const double* d, const double* a, double* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i < rows * pairs) out[i] = d[i / rows] * a[i];
}

// out = a + i b
__global__ void joined_kernel(std::size_t n, const double* a, const double* b, Complex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i < n) out[i] = make_cuDoubleComplex(a[i], b[i]);
}

bool in_half(const Int3& m) { return m[2] != 0 ? m[2] > 0 : m[1] != 0 ? m[1] > 0 : m[0] >= 0; }
Int3 opposite(const Int3& m) { return {-m[0], -m[1], -m[2]}; }

void at_gamma(const Vec3& k) {
    if (std::ranges::any_of(k, [](double x) { return x != 0.0; }))
        throw std::invalid_argument("real bands are those of Gamma");
}

}  // namespace

GammaRpa::GammaRpa(const Lattice& lattice, const Int3& grid, double cutoff, std::vector<SpeciesProjectors> species,
                   std::vector<Atom> atoms, std::span<const double> potentials, Kernels kernels)
    : lattice_(lattice), grid_(grid), cutoff_(cutoff), kernels_(kernels),
      h_(lattice, grid, cutoff, std::move(species), std::move(atoms), nullptr, kernels), blas_(kernels),
      lapack_(kernels), potentials_(potentials.begin(), potentials.end()),
      points_(static_cast<std::size_t>(grid[0]) * static_cast<std::size_t>(grid[1]) * static_cast<std::size_t>(grid[2])),
      whole_(make_sphere(lattice, Vec3{}, cutoff, grid, false)), sphere_(make_sphere(lattice, Vec3{}, cutoff, grid, true)) {
    if (potentials_.empty() || potentials_.size() % points_ != 0)
        throw std::invalid_argument("a potential on the grid for each spin");
    std::map<Int3, int> of_half;
    for (std::size_t g = 0; g < sphere_.size(); ++g) of_half[sphere_.miller[g]] = static_cast<int>(g);
    plus_.resize(sphere_.size());
    for (std::size_t g = 0; g < whole_.size(); ++g) {
        const Int3& m = whole_.miller[g];
        for (std::size_t d = 0; d < 3; ++d) largest_[d] = std::max(largest_[d], std::abs(m[d]));
        if (in_half(m)) plus_[static_cast<std::size_t>(of_half.at(m))] = static_cast<int>(g);
        minus_.push_back(in_half(m) ? of_half.at(m) : -1 - of_half.at(opposite(m)));
    }
}

void GammaRpa::set_potential(int spin) {
    if (spin < 0 || static_cast<std::size_t>(spin) >= potentials_.size() / points_)
        throw std::invalid_argument("a spin without a potential");
    if (spin == spin_) return;
    DeviceArray<double> v;
    v.upload(potentials_.data() + static_cast<std::size_t>(spin) * points_, points_);
    h_.set_potential(v.data());
    spin_ = spin;
}

std::vector<double> GammaRpa::solve(std::size_t slot, int spin, const Vec3& k, int keep) {
    MDAPY_SPAN("rpa_solve");
    at_gamma(k);
    set_potential(spin);
    h_.set_gamma(true);
    h_.set_k(Vec3{});
    const std::size_t half = sphere_.size(), n = 2 * half - 1;
    const int nn = static_cast<int>(n);
    DeviceArray<double> h(n * n);
    {
        DeviceArray<Complex> functions(half * std::min(n, kColumns)), turned(functions.size());
        for (std::size_t first = 0; first < n; first += kColumns) {
            const std::size_t count = std::min(kColumns, n - first);
            functions_kernel<<<blocks(half * count), kThreads>>>(half, first, count, functions.data());
            h_.apply(functions.data(), turned.data(), static_cast<int>(count));
            components_kernel<<<blocks(n * count), kThreads>>>(half, count, turned.data(), h.data() + first * n);
            check_cuda(cudaGetLastError(), "the Hamiltonian of real functions");
        }
    }
    Slot s;
    s.kept = keep < 0 ? nn : std::min(keep, nn);
    lapack_.eigh(h.data(), nn, s.energies, s.kept);
    s.bands.resize(half * static_cast<std::size_t>(s.kept));
    if (s.kept > 0)
        waves_kernel<<<blocks(s.bands.size()), kThreads>>>(half, static_cast<std::size_t>(s.kept), h.data(), s.bands.data());
    check_cuda(cudaGetLastError(), "the bands of Gamma");
    std::vector<double> energies = s.energies;
    if (slot >= slots_.size()) slots_.resize(slot + 1);
    slots_[slot] = std::move(s);
    return energies;
}

void GammaRpa::occupy(std::size_t slot, std::span<const double> f) {
    Slot& s = slots_.at(slot);
    s.occupations.assign(s.energies.size(), 0.0);
    std::copy_n(f.begin(), std::min(f.size(), s.occupations.size()), s.occupations.begin());
    s.held = 0;
    for (std::size_t b = 0; b < s.occupations.size(); ++b)
        if (s.occupations[b] > kEmpty) s.held = static_cast<int>(b) + 1;
    if (s.held > s.kept) throw std::invalid_argument("a band that holds electrons was not kept");
}

void GammaRpa::set_mesh(std::size_t irreducible) {
    if (irreducible != 1) throw std::invalid_argument("real bands are those of Gamma alone");
}

void GammaRpa::add_point(const Vec3& k, std::size_t from, std::span<const int>, std::span<const Complex>, bool) {
    at_gamma(k);
    if (from != 0) throw std::invalid_argument("real bands are those of Gamma alone");
}

const GammaRpa::Slot& GammaRpa::slot_of(int spin) const {
    if (spin < 0 || static_cast<std::size_t>(spin) >= slots_.size() || slots_[static_cast<std::size_t>(spin)].occupations.empty())
        throw std::invalid_argument("bands that were not solved or have no occupations");
    return slots_[static_cast<std::size_t>(spin)];
}

const GammaRpa::Slot& GammaRpa::slot_of(const Rpa::States& states) const {
    const Slot& s = slot_of(states.spin);
    if (states.first != 0 || states.second != 0 || states.shift != Int3{})
        throw std::invalid_argument("real bands are those of Gamma alone");
    if (states.from < 0 || states.count < 1 || states.from + states.count > s.kept)
        throw std::invalid_argument("bands that were not kept");
    return s;
}

GammaRpa::Places GammaRpa::places(const std::vector<Int3>& miller, const Int3& grid) const {
    const auto place = [&grid](const Int3& m) {
        const auto inside = [&grid](int x, std::size_t d) { return static_cast<std::int64_t>(x < 0 ? x + grid[d] : x); };
        return (inside(m[0], 0) * grid[1] + inside(m[1], 1)) * (grid[2] / 2 + 1) + m[2];
    };
    std::vector<std::int64_t> box, partner;
    for (const Int3& m : miller) {
        box.push_back(place(m));
        partner.push_back(m[2] == 0 && m != Int3{} ? place(opposite(m)) : -1);
    }
    Places out;
    out.box.upload(box.data(), box.size());
    out.partner.upload(partner.data(), partner.size());
    return out;
}

void GammaRpa::in_boxes(const Slot& s, const Places& at, int first, int count, Fft& fft, double* boxes) {
    const std::size_t half = sphere_.size();
    spectra_.reserve(fft.spectrum() * static_cast<std::size_t>(count));
    scatter(s.bands.data() + half * static_cast<std::size_t>(first), half, at.box.data(), at.partner.data(), count,
            spectra_.data(), fft.spectrum());
    fft.to_real(spectra_.data(), boxes, count);
}

Int3 GammaRpa::exchange_grid() const {
    Int3 grid{};
    for (std::size_t d = 0; d < 3; ++d) grid[d] = good_size(4 * largest_[d] + 3);
    return grid;
}

void GammaRpa::begin(std::vector<Int3> components, std::vector<double> roots, std::vector<double> frequencies, bool zero,
                     std::vector<Complex> others) {
    if (roots.size() != components.size() || components.empty() || frequencies.empty() || !zero)
        throw std::invalid_argument("components with a root each, and frequencies, of q = 0");
    half_.clear();
    kept_.clear();
    std::vector<double> scaled;
    Int3 reach{}, grid{};
    for (std::size_t g = 0; g < components.size(); ++g) {
        if (!in_half(components[g])) continue;
        half_.push_back(components[g]);
        kept_.push_back(g);
        scaled.push_back(std::sqrt(8.0 * std::numbers::pi) * roots[g]);
        for (std::size_t d = 0; d < 3; ++d) reach[d] = std::max(reach[d], std::abs(components[g][d]));
    }
    if (2 * half_.size() != components.size()) throw std::invalid_argument("both G and -G of each component");
    components_ = std::move(components);
    frequencies_ = std::move(frequencies);
    others_ = std::move(others);
    roots_.upload(scaled.data(), scaled.size());
    for (std::size_t d = 0; d < 3; ++d) grid[d] = good_size(2 * largest_[d] + reach[d] + 1);
    if (pair_fft_ == nullptr || pair_fft_->grid() != grid) pair_fft_ = std::make_unique<Fft>(grid, kernels_);
    screened_ = DeviceArray<double>();
    x_.resize(size() * size() * (frequencies_.size() + 2 * others_.size()));
    x_.zero();
}

template <class Visit>
void GammaRpa::each_pairs(const Slot& s, int from, int count, Visit&& visit) {
    if (pair_fft_ == nullptr) throw std::logic_error("the components come before the pairs");
    if (count == 0) return;
    Fft& fft = *pair_fft_;
    const std::size_t points = fft.points(), half = half_.size();
    const Places of_bands = places(sphere_.miller, fft.grid()), of_pairs = places(half_, fft.grid());
    const std::size_t most = std::max<std::size_t>(1, kPairBytes / (points * sizeof(Complex)));
    const std::size_t na = std::min(most, static_cast<std::size_t>(count));
    const std::size_t nb = std::min(std::max<std::size_t>(1, most / na), static_cast<std::size_t>(s.kept));
    DeviceArray<double> a(points * na), b(points * nb), pairs(points * na * nb);
    DeviceArray<Complex> spectra(fft.spectrum() * na * nb), rho(half * na * nb);
    for (int k = from; k < from + count; k += static_cast<int>(na)) {
        const int ca = std::min(static_cast<int>(na), from + count - k);
        in_boxes(s, of_bands, k, ca, fft, a.data());
        for (int j = 0; j < s.kept; j += static_cast<int>(nb)) {
            const int cb = std::min(static_cast<int>(nb), s.kept - j);
            const std::size_t here = static_cast<std::size_t>(ca) * static_cast<std::size_t>(cb);
            in_boxes(s, of_bands, j, cb, fft, b.data());
            real_pair_kernel<<<blocks(points * here), kThreads>>>(points, static_cast<std::size_t>(ca),
                                                                 static_cast<std::size_t>(cb), a.data(), b.data(),
                                                                 pairs.data());
            check_cuda(cudaGetLastError(), "the products of the bands");
            fft.to_reciprocal(pairs.data(), spectra.data(), ca * cb);
            gather(spectra.data(), fft.spectrum(), of_pairs.box.data(), half, ca * cb, 1.0 / static_cast<double>(points),
                   rho.data());
            visit(k, ca, j, cb, rho.data());
        }
    }
}

std::vector<double> GammaRpa::velocities(int spin) {
    const Slot& s = slot_of(spin);
    const std::size_t n = whole_.size(), half = sphere_.size(), held = static_cast<std::size_t>(s.held);
    set_potential(spin);
    h_.set_gamma(false);
    h_.set_k(Vec3{});
    DeviceArray<int> minus, plus;
    minus.upload(minus_.data(), n);
    plus.upload(plus_.data(), half);
    DeviceArray<Complex> bands(n * held), slopes(n * held), turned(half * held);
    DeviceArray<double> found(held * static_cast<std::size_t>(s.kept));
    std::vector<double> out(3 * found.size());
    whole_kernel<<<blocks(n * held), kThreads>>>(n, half, held, minus.data(), s.bands.data(), bands.data());
    check_cuda(cudaGetLastError(), "the whole spheres of the bands");
    for (int c = 0; c < 3; ++c) {
        h_.apply_velocity(bands.data(), slopes.data(), s.held, c);
        half_kernel<<<blocks(half * held), kThreads>>>(n, half, held, plus.data(), slopes.data(), turned.data());
        check_cuda(cudaGetLastError(), "the velocities of the bands");
        gamma_inner(blas_, half, turned.data(), s.held, s.bands.data(), s.kept, found.data(), s.held);
        found.download(out.data() + static_cast<std::size_t>(c) * found.size(), found.size());
    }
    return out;
}

void GammaRpa::add(int spin, std::span<const int> first, std::span<const int> second, std::span<const Int3> shifts,
                   double scale) {
    MDAPY_SPAN("rpa_add");
    if (first.empty()) return;  // a process without a share
    if (first.size() != 1 || second.size() != 1 || shifts.size() != 1 || first[0] != 0 || second[0] != 0)
        throw std::invalid_argument("real bands are those of Gamma alone");
    const Slot& s = slot_of(spin);
    if (s.held == 0) return;
    const std::size_t rows = size(), nf = frequencies_.size(), held = static_cast<std::size_t>(s.held);
    const int r = static_cast<int>(rows);
    const std::vector<double> v = velocities(spin);
    const double root = std::sqrt(4.0 * std::numbers::pi);
    DeviceArray<double> left, right, head, weights;
    std::vector<double> g, d, w, limits;
    each_pairs(s, 0, s.held, [&](int k, int ca, int j, int cb, const Complex* rho) {
        const std::size_t count = static_cast<std::size_t>(ca) * static_cast<std::size_t>(cb);
        g.resize(count);
        d.resize(count);
        w.resize(count);
        limits.resize(3 * count);
        for (int y = 0; y < cb; ++y)
            for (int x = 0; x < ca; ++x) {
                const std::size_t t = static_cast<std::size_t>(y * ca + x);
                const std::size_t n = static_cast<std::size_t>(k + x), m = static_cast<std::size_t>(j + y);
                const double f = s.occupations[n], other = s.occupations[m];
                g[t] = f <= kEmpty ? 0.0 : other > kEmpty ? 0.5 * (f - other) : f;
                d[t] = s.energies[m] - s.energies[n];
                for (std::size_t c = 0; c < 3; ++c)
                    limits[3 * t + c] = std::abs(d[t]) > kOneLevel
                                            ? root / d[t] * v[(c * static_cast<std::size_t>(s.kept) + m) * held + n]
                                            : 0.0;
            }
        left.reserve(rows * count);
        right.reserve(rows * count);
        head.assign(limits.data(), limits.size());
        real_rows_kernel<<<blocks(rows * count), kThreads>>>(half_.size(), 3, count, rho, roots_.data(), head.data(),
                                                            left.data());
        check_cuda(cudaGetLastError(), "the rows of the response");
        // the matrix += the sum of the pairs with a weight each
        const auto add_to = [&](std::size_t matrix, auto&& weight) {
            for (std::size_t t = 0; t < count; ++t) w[t] = scale * g[t] * d[t] * weight(d[t]);
            weights.assign(w.data(), count);
            weigh_kernel<<<blocks(rows * count), kThreads>>>(rows, count, weights.data(), left.data(), right.data());
            check_cuda(cudaGetLastError(), "the weights of the response");
            blas_.gemm(Op::N, Op::T, r, r, static_cast<int>(count), 1.0, right.data(), r, left.data(), r, 1.0,
                       x_.data() + matrix * rows * rows, r);
        };
        for (std::size_t f = 0; f < nf; ++f) {
            const double w2 = frequencies_[f] * frequencies_[f];
            add_to(f, [w2](double e) { return 1.0 / (e * e + w2); });
        }
        for (std::size_t f = 0; f < others_.size(); ++f) {
            const Complex square = cuCmul(others_[f], others_[f]);
            const auto factor = [square](double e) {
                return cuCdiv(make_cuDoubleComplex(1.0, 0.0), make_cuDoubleComplex(e * e - square.x, -square.y));
            };
            add_to(nf + 2 * f, [&](double e) { return factor(e).x; });
            add_to(nf + 2 * f + 1, [&](double e) { return factor(e).y; });
        }
    });
}

std::vector<double> GammaRpa::matrices() const {
    std::vector<double> out(x_.size());
    x_.download(out.data(), out.size());
    return out;
}

void GammaRpa::set_matrices(std::span<const double> x) {
    if (x.size() != x_.size()) throw std::invalid_argument("matrices of another size");
    x_.upload(x.data(), x.size());
}

std::vector<Complex> GammaRpa::screen(std::span<const int> counts, std::span<const double> windows,
                                      std::span<const double> combinations, std::span<const double> directions) {
    MDAPY_SPAN("rpa_screen");
    const std::size_t all = components_.size(), rows = size(), square = rows * rows, ni = frequencies_.size(),
                      nf = ni + others_.size();
    if (counts.empty() || windows.size() != counts.size() * all)
        throw std::invalid_argument("a window of every component for each cutoff");
    if (combinations.empty() || combinations.size() % counts.size() != 0)
        throw std::invalid_argument("a coefficient for each cutoff in every sum");
    if (directions.empty() || directions.size() % 4 != 0)
        throw std::invalid_argument("at q = 0 directions with a weight each");
    if (x_.size() != square * (ni + 2 * others_.size()) || x_.size() == 0)
        throw std::logic_error("no response to screen with");
    sums_ = combinations.size() / counts.size();
    screened_.resize(all * all * sums_ * nf);
    screened_.zero();
    std::vector<Complex> tensors(9 * counts.size() * nf);
    // the frequencies [from, to), x(f) the matrix of one
    const auto invert = [&]<screened::Scalar T>(std::size_t from, std::size_t to, auto&& x) {
        if (from == to) return;
        screened::Inverter<T> inverter(blas_, lapack_, all);
        std::vector<double> t, coefficients(sums_);
        for (std::size_t c = 0; c < counts.size(); ++c) {
            const std::size_t m = static_cast<std::size_t>(std::max(counts[c], 0));
            const auto within = std::ranges::lower_bound(kept_, m) - kept_.begin();
            if (m < 1 || m > all || 2 * static_cast<std::size_t>(within) != m)
                throw std::invalid_argument("a cutoff holds both G and -G of each component");
            t.clear();
            for (const std::size_t g : std::span(kept_).first(m / 2)) t.insert(t.end(), 2, windows[c * all + g]);
            inverter.within(m, t);
            for (std::size_t s = 0; s < sums_; ++s) coefficients[s] = combinations[s * counts.size() + c];
            for (std::size_t f = from; f < to; ++f) {
                std::array<Complex, 9> tensor{};
                inverter.invert(x(f), rows, 3, directions, tensor);
                std::ranges::copy(tensor, tensors.begin() + static_cast<std::ptrdiff_t>(9 * (c * nf + f)));
                inverter.combine(coefficients, all, screened_.data() + f * sums_ * all * all);
            }
        }
    };
    invert.template operator()<double>(0, ni, [&](std::size_t f) { return x_.data() + f * square; });
    DeviceArray<Complex> joined(others_.empty() ? 0 : square);
    invert.template operator()<Complex>(ni, nf, [&](std::size_t f) {
        const double* a = x_.data() + (ni + 2 * (f - ni)) * square;
        joined_kernel<<<blocks(square), kThreads>>>(square, a, a + square, joined.data());
        check_cuda(cudaGetLastError(), "the response at a complex frequency");
        return static_cast<const Complex*>(joined.data());
    });
    x_ = DeviceArray<double>();
    return tensors;
}

Rpa::Elements GammaRpa::elements(const Rpa::States& states, std::vector<Int3> components, std::span<const Complex> phases,
                                 bool conjugate, int low, int high) {
    MDAPY_SPAN("rpa_elements");
    const Slot& slot = slot_of(states);
    const std::size_t n = components_.size(), ni = frequencies_.size(), nf = ni + others_.size();
    if (conjugate || components != components_ || phases.size() != n ||
        std::ranges::any_of(phases, [](const Complex& x) { return x.x != 1.0 || x.y != 0.0; }))
        throw std::invalid_argument("the components of Gamma, as screen took them");
    if (sums_ == 0 || screened_.size() != n * n * sums_ * nf) throw std::logic_error("screen comes before the elements");
    if (low < 0 || high < low || high > slot.kept) throw std::invalid_argument("bands that were not kept");
    DeviceArray<double> columns;
    screened::Contraction<double> out(blas_, n, screened_.data(), sums_, ni, nf, slot.kept, low, high,
                                      static_cast<std::size_t>(states.count));
    each_pairs(slot, states.from, states.count, [&](int k, int ca, int j, int cb, const Complex* rho) {
        const std::size_t pairs = static_cast<std::size_t>(ca) * static_cast<std::size_t>(cb);
        columns.reserve(n * pairs);
        real_rows_kernel<<<blocks(n * pairs), kThreads>>>(half_.size(), 0, pairs, rho, roots_.data(), nullptr,
                                                         columns.data());
        check_cuda(cudaGetLastError(), "the elements of the screened interaction");
        out.add(columns.data(), static_cast<std::size_t>(k - states.from), ca, j, cb);
    });
    return {.imaginary = std::move(out.imaginary), .others = std::move(out.others)};
}

std::vector<double> GammaRpa::exchange_of(const Rpa::States& states, std::span<const double> v) {
    MDAPY_SPAN("rpa_exchange_of");
    const Slot& s = slot_of(states);
    const Int3 grid = exchange_grid();
    if (exchange_fft_ == nullptr) exchange_fft_ = std::make_unique<Fft>(grid, kernels_);
    Fft& fft = *exchange_fft_;
    const std::size_t points = fft.points(), spectrum = fft.spectrum();
    if (v.size() != points) throw std::invalid_argument("an interaction on the grid of the exchange");
    // half of the spectrum, each G with -G
    const std::size_t n3 = static_cast<std::size_t>(grid[2]), h3 = n3 / 2 + 1;
    std::vector<double> halved(spectrum);
    for (std::size_t i = 0; i < spectrum; ++i) {
        const std::size_t m = i % h3;
        halved[i] = v[i / h3 * n3 + m] * (m == 0 || 2 * m == n3 ? 1.0 : 2.0);
    }
    DeviceArray<double> on_grid;
    on_grid.upload(halved.data(), spectrum);
    const Places at = places(sphere_.miller, grid);
    const int most = static_cast<int>(std::max<std::size_t>(1, kPairBytes / (points * sizeof(Complex))));
    const int na = std::min(most, states.count), nb = std::min(std::max(1, most / na), std::max(1, s.held));
    const std::size_t room = static_cast<std::size_t>(na) * static_cast<std::size_t>(nb);
    DeviceArray<double> a(points * static_cast<std::size_t>(na)), b(points * static_cast<std::size_t>(nb)), pairs(points * room);
    DeviceArray<Complex> rho(spectrum * room);
    std::vector<double> out(static_cast<std::size_t>(states.count), 0.0);
    const double scale = 1.0 / (static_cast<double>(points) * static_cast<double>(points));
    for (int k = 0; k < states.count; k += na) {
        const int ca = std::min(na, states.count - k);
        in_boxes(s, at, states.from + k, ca, fft, a.data());
        for (int j = 0; j < s.held; j += nb) {
            const int cb = std::min(nb, s.held - j), count = ca * cb;
            in_boxes(s, at, j, cb, fft, b.data());
            real_pair_kernel<<<blocks(points * static_cast<std::size_t>(count)), kThreads>>>(
                points, static_cast<std::size_t>(ca), static_cast<std::size_t>(cb), a.data(), b.data(), pairs.data());
            check_cuda(cudaGetLastError(), "the products of the bands");
            fft.to_reciprocal(pairs.data(), rho.data(), count);
            const auto found = screened::sums(spectrum, count, rho.data(), rho.data(), on_grid.data());
            for (std::size_t i = 0; i < found.size(); ++i)
                out[static_cast<std::size_t>(k) + i % static_cast<std::size_t>(ca)] += scale * found[i];
        }
    }
    return out;
}

std::vector<double> GammaRpa::expectations(const Rpa::States& states, std::span<const double> v) {
    MDAPY_SPAN("rpa_expectations");
    const Slot& s = slot_of(states);
    if (v.size() != points_) throw std::invalid_argument("a potential on the grid");
    Fft fft(grid_, kernels_);
    const Places at = places(sphere_.miller, grid_);
    DeviceArray<double> on_grid, box(points_);
    on_grid.upload(v.data(), points_);
    std::vector<double> out;
    for (int i = 0; i < states.count; ++i) {
        in_boxes(s, at, states.from + i, 1, fft, box.data());
        out.push_back(screened::sums(points_, 1, box.data(), box.data(), on_grid.data())[0] / static_cast<double>(points_));
    }
    return out;
}

}  // namespace mdapy::dft
