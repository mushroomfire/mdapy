// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "dft/propagation/propagation.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>

#include "dft/core/check.h"
#include "dft/core/profile.h"
#include "dft/propagation/chebyshev.h"

namespace mdapy::dft {

namespace {

constexpr int kThreads = 256;
constexpr int kLanczos = 16;      // steps that bound the spectrum
constexpr int kBounded = 20;      // steps of the time that the bounds serve
constexpr double kMargin = 0.05;  // of the width of the spectrum, added at each end
constexpr int kFirst = 4;         // corrections of the steps without a history
constexpr int kBlock = 128;       // bands the exponential takes together
// the norm of a band may be off by this many times the tolerance of an
// exponential before the bounds of the spectrum are taken to have failed
constexpr double kBroken = 1e-3;

unsigned blocks(std::size_t work) { return static_cast<unsigned>((work + kThreads - 1) / kThreads); }

// The first two terms: hpsi becomes T_1 psi = (H - c) psi / r, and sum = f0 psi +
// (0, f1) T_1 psi.
__global__ void first_terms_kernel(std::size_t n, double c, double r, double f0, double f1,
                                   const Complex* __restrict__ psi, Complex* __restrict__ hpsi,
                                   Complex* __restrict__ sum) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    const Complex p = psi[i];
    const Complex t = make_cuDoubleComplex((hpsi[i].x - c * p.x) / r, (hpsi[i].y - c * p.y) / r);
    hpsi[i] = t;
    sum[i] = make_cuDoubleComplex(f0 * p.x - f1 * t.y, f0 * p.y + f1 * t.x);
}

// before = T_k+1 psi = 2 (H - c) / r T_k psi - T_k-1 psi, of before T_k-1 psi, here
// T_k psi and hhere H of it; sum += (fx, fy) T_k+1 psi.
__global__ void next_term_kernel(std::size_t n, double c, double r, double fx, double fy,
                                 const Complex* __restrict__ here, const Complex* __restrict__ hhere,
                                 Complex* __restrict__ before, Complex* __restrict__ sum) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    const double s = 2.0 / r;
    const double x = s * (hhere[i].x - c * here[i].x) - before[i].x;
    const double y = s * (hhere[i].y - c * here[i].y) - before[i].y;
    before[i] = make_cuDoubleComplex(x, y);
    sum[i] = make_cuDoubleComplex(sum[i].x + fx * x - fy * y, sum[i].y + fx * y + fy * x);
}

// out = (px, py) in
__global__ void turned_kernel(std::size_t n, double px, double py, const Complex* __restrict__ in,
                              Complex* __restrict__ out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i < n) out[i] = make_cuDoubleComplex(px * in[i].x - py * in[i].y, px * in[i].y + py * in[i].x);
}

// y = y + a x + b z of columns of n, a and b of each, z null for none
__global__ void combine_kernel(std::size_t n, std::size_t columns, const double* a, const Complex* x, const double* b,
                               const Complex* z, Complex* y) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n * columns) return;
    const std::size_t c = i / n;
    double re = y[i].x + a[c] * x[i].x, im = y[i].y + a[c] * x[i].y;
    if (z != nullptr) {
        re += b[c] * z[i].x;
        im += b[c] * z[i].y;
    }
    y[i] = make_cuDoubleComplex(re, im);
}

// out = f in of columns of n, f of each
__global__ void scaled_kernel(std::size_t n, std::size_t columns, const double* f, const Complex* in, Complex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i < n * columns) out[i] = make_cuDoubleComplex(f[i / n] * in[i].x, f[i / n] * in[i].y);
}

// out = local + f0 a + f1 b + f2 c, those of a zero factor not read
__global__ void potential_kernel(std::size_t n, const double* local, double f0, const double* a, double f1,
                                 const double* b, double f2, const double* c, double* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    double v = local[i];
    if (f0 != 0.0) v += f0 * a[i];
    if (f1 != 0.0) v += f1 * b[i];
    if (f2 != 0.0) v += f2 * c[i];
    out[i] = v;
}

// the sum of a b over the points of each block, points block, block + blocks ...
__global__ void product_kernel(std::size_t n, const double* a, const double* b, double* out) {
    double sum = 0.0;
    const std::size_t step = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n; i += step) sum += a[i] * b[i];
    __shared__ double partial[kThreads];
    partial[threadIdx.x] = sum;
    MDAPY_SYNC_BLOCK();
    for (int k = kThreads / 2; k > 0; k >>= 1) {
        if (static_cast<int>(threadIdx.x) < k) partial[threadIdx.x] += partial[threadIdx.x + k];
        MDAPY_SYNC_BLOCK();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = partial[0];
}

// Of each column c of count: Re sum conj(a) b and sum |a|^2, the partial sums of
// the parts of kPart rows, one block each, into out (2 parts a column).
constexpr std::size_t kPart = 65536;

__global__ void column_sums_kernel(std::size_t n, std::size_t parts, const Complex* a, const Complex* b, double* out) {
    const std::size_t column = blockIdx.x / parts, part = blockIdx.x % parts;
    const std::size_t end = (part + 1) * kPart < n ? (part + 1) * kPart : n;
    const Complex* x = a + column * n;
    const Complex* y = b + column * n;
    double dot = 0.0, norm = 0.0;
    for (std::size_t g = part * kPart + threadIdx.x; g < end; g += blockDim.x) {
        dot += x[g].x * y[g].x + x[g].y * y[g].y;
        norm += x[g].x * x[g].x + x[g].y * x[g].y;
    }
    __shared__ double partial[2][kThreads];
    partial[0][threadIdx.x] = dot;
    partial[1][threadIdx.x] = norm;
    MDAPY_SYNC_BLOCK();
    for (int k = kThreads / 2; k > 0; k >>= 1) {
        if (static_cast<int>(threadIdx.x) < k) {
            partial[0][threadIdx.x] += partial[0][threadIdx.x + k];
            partial[1][threadIdx.x] += partial[1][threadIdx.x + k];
        }
        MDAPY_SYNC_BLOCK();
    }
    if (threadIdx.x == 0) {
        out[2 * blockIdx.x] = partial[0][0];
        out[2 * blockIdx.x + 1] = partial[1][0];
    }
}

// (Re <a|b>, <a|a>) of each of count columns of n rows on the device
std::vector<std::array<double, 2>> column_sums(std::size_t n, int count, const Complex* a, const Complex* b) {
    const std::size_t parts = (n + kPart - 1) / kPart, m = static_cast<std::size_t>(count);
    DeviceArray<double> partial(2 * parts * m);
    column_sums_kernel<<<static_cast<unsigned>(parts * m), kThreads>>>(n, parts, a, b, partial.data());
    check_cuda(cudaGetLastError(), "the products of the bands");
    std::vector<double> host(partial.size());
    partial.download(host.data(), host.size());
    std::vector<std::array<double, 2>> out(m, {0.0, 0.0});
    for (std::size_t c = 0; c < m; ++c)
        for (std::size_t p = 0; p < parts; ++p)
            for (std::size_t j = 0; j < 2; ++j) out[c][j] += host[2 * (c * parts + p) + j];
    return out;
}

// The extreme eigenvalues of the tridiagonal matrix of alpha and beta, by
// bisection on the number of its eigenvalues below x (Sturm), the last beta
// beyond them, and a margin.
std::array<double, 2> edges(const std::vector<double>& alpha, const std::vector<double>& beta) {
    const std::size_t m = alpha.size();
    auto below = [&](double x) {
        std::size_t count = 0;
        double d = 1.0;
        for (std::size_t j = 0; j < m; ++j) {
            const double b2 = j > 0 ? beta[j - 1] * beta[j - 1] : 0.0;
            d = alpha[j] - x - (j > 0 ? b2 / d : 0.0);
            if (d == 0.0) d = 1e-300;
            if (d < 0.0) ++count;
        }
        return count;
    };
    double least = alpha[0], most = alpha[0];
    for (std::size_t j = 0; j < m; ++j) {
        const double radius = (j > 0 ? beta[j - 1] : 0.0) + (j + 1 < m ? beta[j] : 0.0);
        least = std::min(least, alpha[j] - radius);
        most = std::max(most, alpha[j] + radius);
    }
    auto edge = [&](std::size_t wanted) {  // where the count passes wanted
        double a = least - 1.0, b = most + 1.0;
        for (int i = 0; i < 60; ++i) {
            const double x = 0.5 * (a + b);
            (below(x) > wanted ? b : a) = x;
        }
        return 0.5 * (a + b);
    };
    const double low = edge(0) - beta[m - 1], high = edge(m - 1) + beta[m - 1];
    const double margin = kMargin * (high - low) + 1e-3;
    return {low - margin, high + margin};
}

// The bounds of the spectra of H of several k-points at once, by Lanczos from
// a random vector of each: apply(in, out) is H on a column of n of each, of
// which sizes are not zeros; seeds one of each.
template <class Apply>
std::vector<std::array<double, 2>> spectra(std::size_t n, const std::vector<std::size_t>& sizes,
                                           const std::vector<std::size_t>& seeds, Apply&& apply) {
    const std::size_t columns = sizes.size();
    std::vector<Complex> start(n * columns, make_cuDoubleComplex(0.0, 0.0));
    for (std::size_t c = 0; c < columns; ++c) {
        std::mt19937_64 engine(seeds[c] + 1);
        double norm = 0.0;
        Complex* x = start.data() + c * n;
        for (std::size_t g = 0; g < sizes[c]; ++g) {
            x[g] = make_cuDoubleComplex(static_cast<double>(engine() >> 11) * 0x1.0p-53 - 0.5,
                                        static_cast<double>(engine() >> 11) * 0x1.0p-53 - 0.5);
            norm += x[g].x * x[g].x + x[g].y * x[g].y;
        }
        for (std::size_t g = 0; g < sizes[c]; ++g)
            x[g] = make_cuDoubleComplex(x[g].x / std::sqrt(norm), x[g].y / std::sqrt(norm));
    }
    DeviceArray<Complex> v, w(n * columns), before(n * columns);
    v.upload(start.data(), start.size());
    std::vector<std::vector<double>> alpha(columns), beta(columns);
    std::vector<char> ended(columns, 0);  // whose Krylov space is whole: zeros from there on
    std::vector<double> a(columns), b(columns, 0.0), inverse(columns);
    DeviceArray<double> a_device, b_device;
    const int count = static_cast<int>(columns);
    for (int j = 0; j < kLanczos; ++j) {
        for (std::size_t c = 0; c < columns; ++c) ended[c] = ended[c] || static_cast<std::size_t>(j) >= sizes[c];
        if (std::all_of(ended.begin(), ended.end(), [](char e) { return e != 0; })) break;
        apply(v.data(), w.data());
        const auto along = column_sums(n, count, v.data(), w.data());
        for (std::size_t c = 0; c < columns; ++c) {
            if (!ended[c]) alpha[c].push_back(along[c][0]);
            a[c] = -along[c][0];
            b[c] = -b[c];
        }
        a_device.upload(a.data(), columns);
        b_device.upload(b.data(), columns);
        combine_kernel<<<blocks(n * columns), kThreads>>>(n, columns, a_device.data(), v.data(), b_device.data(),
                                                          j > 0 ? before.data() : nullptr, w.data());
        check_cuda(cudaGetLastError(), "a step of Lanczos");
        const auto rest = column_sums(n, count, w.data(), w.data());
        for (std::size_t c = 0; c < columns; ++c) {
            b[c] = std::sqrt(rest[c][1]);
            if (!ended[c]) beta[c].push_back(b[c]);
            ended[c] = ended[c] || b[c] < 1e-10;
            inverse[c] = ended[c] ? 0.0 : 1.0 / b[c];
        }
        a_device.upload(inverse.data(), columns);
        scaled_kernel<<<blocks(n * columns), kThreads>>>(n, columns, a_device.data(), w.data(), before.data());
        check_cuda(cudaGetLastError(), "a step of Lanczos");
        std::swap(before, v);
    }
    std::vector<std::array<double, 2>> out;
    for (std::size_t c = 0; c < columns; ++c) out.push_back(edges(alpha[c], beta[c]));
    return out;
}

void copy_bands(DeviceArray<Complex>& to, const DeviceArray<Complex>& from) {
    to.resize(from.size());
    if (from.size() > 0)
        check_cuda(cudaMemcpy(to.data(), from.data(), from.size() * sizeof(Complex), cudaMemcpyDeviceToDevice),
                   "cudaMemcpy");
}

}  // namespace

Propagation::Propagation(PropagationInput input, std::vector<DeviceArray<Complex>> bands,
                         std::vector<std::vector<double>> occupations)
    : input_(std::move(input)),
      group_(input_.group_rank, input_.group_size, input_.group_sum, input_.group_exchange, input_.group_gather,
             input_.group_barrier, input_.group_device, input_.group_nccl),
      bands_(std::move(bands)),
      occupations_(std::move(occupations)),
      h_(input_.lattice, input_.grid, input_.cutoff, input_.species, input_.atoms, nullptr, input_.kernels),
      pot_(input_.lattice, input_.grid, input_.density_cutoff, input_.functional, input_.spins, 1e-10, nullptr,
           input_.kernels),
      ions_(input_.lattice, pot_.sphere(), input_.atoms, static_cast<int>(input_.species.size()),
            input_.local_factors, input_.core_factors),
      symmetrizer_(input_.symmetry, pot_.sphere().miller),
      points_(pot_.points()) {
    if (input_.spins != 1 && input_.spins != 2) throw std::invalid_argument("one spin or two");
    if (xc::meta(input_.functional) || xc::hybrid(input_.functional))
        throw std::invalid_argument("the propagation takes LDA, PBE or PBEsol");
    const std::size_t nk = input_.kpoints.size(), rows = nk * static_cast<std::size_t>(input_.spins);
    if (nk == 0 || input_.weights.size() != nk) throw std::invalid_argument("k-points and their weights");
    if (input_.charges.size() != input_.atoms.size() || input_.velocities.size() != input_.atoms.size())
        throw std::invalid_argument("a charge and a velocity of every atom");
    if (bands_.size() != rows || occupations_.size() != rows)
        throw std::invalid_argument("the bands and the occupations of every spin and k-point");
    if (!(input_.tolerance > 0.0)) throw std::invalid_argument("a tolerance above zero");
    const double full = input_.spins == 1 ? 2.0 : 1.0;
    weights_.resize(rows);
    for (std::size_t r = 0; r < rows; ++r)
        for (const double f : occupations_[r]) weights_[r].push_back(full * input_.weights[k_of(r)] * f);
    low_.assign(rows, 0.0);
    high_.assign(rows, 0.0);
    hxc_.resize(3);
    components_.resize(static_cast<std::size_t>(input_.spins) * pot_.sphere().size());
    local_.resize(points_);
    veff_.resize(points_);
    rho_.resize(static_cast<std::size_t>(input_.spins) * points_);
    take_velocities();
    place(0.0, true);
    std::vector<std::size_t> waves(rows), counts(rows);
    std::size_t most = 0;  // of all k-points, those of other processes too: all of a group work alike
    for (std::size_t k = 0; k < nk; ++k) {
        const std::size_t n = make_sphere(input_.lattice, input_.kpoints[k], input_.cutoff, input_.grid, false).size();
        most = std::max(most, n);
        for (std::size_t r = k; r < rows; r += nk) {
            waves[r] = n;
            counts[r] = occupations_[r].size();
            if (bands_[r].size() != n * counts[r])
                throw std::invalid_argument("bands of other plane waves than those of the cutoff");
        }
    }
    // the k-points of a small cell together, unless there is but one
    if (rows > 1 && most <= static_cast<std::size_t>(std::max(input_.dense_waves, 0))) {
        many_ = std::make_unique<ManyK>(h_, input_.lattice, input_.cutoff, input_.kernels);
        for (std::size_t s = 0; s < static_cast<std::size_t>(input_.spins); ++s) {
            const auto from = static_cast<std::ptrdiff_t>(s * nk), to = from + static_cast<std::ptrdiff_t>(nk);
            for (auto& group : ManyK::groups({waves.begin() + from, waves.begin() + to},
                                             {counts.begin() + from, counts.begin() + to}, input_.dense_bytes)) {
                ManyK::Rows of;
                for (std::size_t& r : group) {
                    of.kpoints.push_back(input_.kpoints[r]);
                    r += s * nk;
                    of.weights.push_back(weights_[r]);
                }
                many_->add(of);
                groups_.push_back(std::move(group));
            }
        }
    }
    potential_of_bands(hxc_[0]);
    known_ = 1;
}

void Propagation::take_velocities() {
    moving_ = std::any_of(input_.velocities.begin(), input_.velocities.end(), [](const Vec3& v) { return v != Vec3{}; });
    if (moving_ && symmetrizer_.active()) throw std::invalid_argument("moving atoms without the symmetry of the crystal");
    if (moving_ && input_.frozen) throw std::invalid_argument("independent electrons for atoms at rest");
    // the core charge moves with an atom that has one
    core_moves_ = false;
    const std::size_t n = pot_.sphere().size();
    for (std::size_t i = 0; ions_.has_core() && i < input_.atoms.size(); ++i) {
        if (input_.velocities[i] == Vec3{}) continue;
        const double* c = input_.core_factors.data() + static_cast<std::size_t>(input_.atoms[i].species) * n;
        core_moves_ = core_moves_ || std::any_of(c, c + n, [](double x) { return x != 0.0; });
    }
    if (!input_.carried) return;
    std::vector<Vec3> cartesian;
    for (const Vec3& v : input_.velocities) {
        Vec3 x{0.0, 0.0, 0.0};
        for (std::size_t d = 0; d < 3; ++d)
            for (std::size_t i = 0; i < 3; ++i) x[d] += v[i] * input_.lattice.a[i][d];
        cartesian.push_back(x);
    }
    h_.set_velocities(cartesian);
}

void Propagation::set_velocities(const std::vector<Vec3>& velocities) {
    if (velocities.size() != input_.atoms.size()) throw std::invalid_argument("a velocity of every atom");
    place(time_, true);  // where the atoms stay if they are at rest from now on
    const auto x = positions(time_);
    for (std::size_t i = 0; i < x.size(); ++i) input_.atoms[i].position = x[i];
    turned_ = time_;
    input_.velocities = velocities;
    take_velocities();
}

std::vector<Vec3> Propagation::positions(double time) const {
    std::vector<Vec3> out;
    for (std::size_t i = 0; i < input_.atoms.size(); ++i) {
        Vec3 x = input_.atoms[i].position;
        for (std::size_t d = 0; d < 3; ++d) {
            x[d] += (time - turned_) * input_.velocities[i][d];
            x[d] -= std::floor(x[d]);
        }
        out.push_back(x);
    }
    return out;
}

void Propagation::place(double time, bool core) {
    if (!any_placed_ || (moving_ && placed_ != time)) {
        const auto x = positions(time);
        h_.move_atoms(x);
        ions_.move_atoms(x);
        ions_.local_components(components_.data());
        pot_.from_sphere(components_.data(), local_.data(), 1);
        placed_ = time;
    }
    if (core && ions_.has_core() && (!any_placed_ || core_moves_)) {
        DeviceArray<double> charge(points_);
        ions_.core_components(components_.data());
        pot_.from_sphere(components_.data(), charge.data(), 1);
        std::vector<double> host(points_);
        charge.download(host.data(), points_);
        pot_.set_core(host.data());
    }
    any_placed_ = true;
}

void Propagation::potential_of_bands(DeviceArray<double>& hxc) {
    MDAPY_SPAN("potential");
    rho_.zero();
    for (std::size_t g = 0; g < groups_.size(); ++g) {
        many_->select(g);
        padded_.reserve(many_->waves() * many_->columns());
        many_->load(bands_of(groups_[g]), padded_.data());
        many_->add_density(padded_.data(), rho_.data() + spin_of(groups_[g].front()) * points_);
    }
    for (std::size_t r = 0; !together() && r < bands_.size(); ++r) {
        if (weights_[r].empty()) continue;
        h_.set_k(input_.kpoints[k_of(r)]);
        h_.add_density(bands_[r].data(), static_cast<int>(weights_[r].size()), weights_[r].data(),
                       rho_.data() + spin_of(r) * points_);
    }
    if (group_.shared()) group_.sum(rho_.data(), rho_.size());
    if (symmetrizer_.active()) {
        pot_.to_sphere(rho_.data(), components_.data(), input_.spins);
        symmetrizer_.density(components_.data(), input_.spins);
        pot_.from_sphere(components_.data(), rho_.data(), input_.spins);
    }
    hxc.resize(static_cast<std::size_t>(input_.spins) * points_);
    parts_ = pot_.compute(rho_.data(), hxc.data());
    host_density_.clear();
}

void Propagation::combine_potential(std::size_t s, const double* const* hxc, const double* factors) {
    const std::size_t at = s * points_;
    potential_kernel<<<blocks(points_), kThreads>>>(
        points_, local_.data(), factors[0], hxc[0] == nullptr ? nullptr : hxc[0] + at, factors[1],
        hxc[1] == nullptr ? nullptr : hxc[1] + at, factors[2], hxc[2] == nullptr ? nullptr : hxc[2] + at, veff_.data());
    check_cuda(cudaGetLastError(), "the potential of the midpoint");
}

void Propagation::set_potential(std::size_t s, const double* const* hxc, const double* factors) {
    combine_potential(s, hxc, factors);
    h_.set_potential(veff_.data());
}

void Propagation::bound(std::size_t row) {
    MDAPY_SPAN("bound");
    const auto found = spectra(h_.plane_waves(), {h_.plane_waves()}, {row},
                               [&](const Complex* in, Complex* out) { h_.apply(in, out, 1); });
    low_[row] = found[0][0];
    high_[row] = found[0][1];
}

bool Propagation::left_bounds(const Vec3& a) const {
    if (a == bounded_a_) return false;
    // |k+G+a|^2 / 2 - |k+G+b|^2 / 2 of |k+G|^2 / 2 within the cutoff
    double change = 0.0, square = 0.0;
    for (std::size_t d = 0; d < 3; ++d) {
        change += (a[d] - bounded_a_[d]) * (a[d] - bounded_a_[d]);
        square += a[d] * a[d] - bounded_a_[d] * bounded_a_[d];
    }
    const double moved = std::sqrt(2.0 * input_.cutoff * change) + 0.5 * std::fabs(square);
    double width = std::numeric_limits<double>::infinity();
    for (std::size_t r = 0; r < low_.size(); ++r)
        if (!occupations_[r].empty()) width = std::min(width, high_[r] - low_[r]);
    // the width is that with the margins at both ends
    return moved > 0.5 * kMargin / (1.0 + 2.0 * kMargin) * width;
}

template <class Apply>
void Propagation::chebyshev(Apply&& apply, Complex* psi, std::size_t size, double low, double high, double dt) {
    const double c = 0.5 * (high + low), r = 0.5 * (high - low);
    const auto f = chebyshev_factors(r * dt, input_.tolerance);
    const double sign = dt < 0.0 ? 1.0 : -1.0;  // of the i of each order
    const double px = std::cos(c * dt), py = -std::sin(c * dt);
    next_.reserve(size);
    work_.reserve(size);
    sum_.reserve(size);
    Complex *before = psi, *here = next_.data();
    apply(psi, here);
    first_terms_kernel<<<blocks(size), kThreads>>>(size, c, r, f[0], sign * f[1], psi, here, sum_.data());
    for (std::size_t k = 2; k < f.size(); ++k) {
        apply(here, work_.data());
        // (sign i)^k
        const double fx = k % 4 == 0 ? f[k] : k % 4 == 2 ? -f[k] : 0.0;
        const double fy = k % 4 == 1 ? sign * f[k] : k % 4 == 3 ? -sign * f[k] : 0.0;
        next_term_kernel<<<blocks(size), kThreads>>>(size, c, r, fx, fy, here, work_.data(), before, sum_.data());
        std::swap(before, here);
    }
    turned_kernel<<<blocks(size), kThreads>>>(size, px, py, sum_.data(), psi);
    check_cuda(cudaGetLastError(), "the exponential of H");
    applications_ = std::max(applications_, static_cast<int>(f.size()) - 1);
}

void Propagation::exponential(std::size_t row, double dt) {
    MDAPY_SPAN("exponential");
    const std::size_t n = h_.plane_waves();
    const int count = static_cast<int>(occupations_[row].size());
    const std::size_t most = n * static_cast<std::size_t>(std::min(count, kBlock));
    next_.reserve(most);
    work_.reserve(most);
    sum_.reserve(most);
    for (int first = 0; first < count; first += kBlock) {
        const int m = std::min(kBlock, count - first);
        chebyshev([&](const Complex* in, Complex* out) { h_.apply(in, out, m); },
                  bands_[row].data() + n * static_cast<std::size_t>(first), n * static_cast<std::size_t>(m), low_[row],
                  high_[row], dt);
    }
}

std::vector<const Complex*> Propagation::bands_of(const std::vector<std::size_t>& rows) const {
    std::vector<const Complex*> out;
    for (const std::size_t r : rows) out.push_back(bands_[r].data());
    return out;
}

void Propagation::advance_together(double dt, const Vec3& a, const double* const* hxc, const double* factors,
                                   bool bounds) {
    for (std::size_t g = 0; g < groups_.size(); ++g) {
        const std::vector<std::size_t>& rows = groups_[g];
        many_->prepare(g, a);
        combine_potential(spin_of(rows.front()), hxc, factors);
        many_->build(veff_.data());
        if (bounds) {
            MDAPY_SPAN("bound");
            std::vector<std::size_t> sizes;
            for (std::size_t i = 0; i < rows.size(); ++i) sizes.push_back(many_->waves_of(i));
            const auto found = spectra(many_->waves(), sizes, rows,
                                       [&](const Complex* in, Complex* out) { many_->apply(in, out, 1); });
            for (std::size_t i = 0; i < rows.size(); ++i) {
                low_[rows[i]] = found[i][0];
                high_[rows[i]] = found[i][1];
            }
        }
        double low = low_[rows.front()], high = high_[rows.front()];
        for (const std::size_t r : rows) {
            low = std::min(low, low_[r]);
            high = std::max(high, high_[r]);
        }
        MDAPY_SPAN("exponential");
        const std::size_t size = many_->waves() * many_->columns();
        padded_.reserve(size);
        many_->load(bands_of(rows), padded_.data());
        chebyshev([&](const Complex* in, Complex* out) { many_->apply(in, out, many_->bands()); }, padded_.data(), size,
                  low, high, dt);
        std::vector<Complex*> to;
        for (const std::size_t r : rows) to.push_back(bands_[r].data());
        many_->store(padded_.data(), to);
    }
}

void Propagation::advance(double dt, int corrections) { advance(dt, corrections, a_, a_); }

void Propagation::advance(double dt, int corrections, const Vec3& middle_a, const Vec3& end_a) {
    if (!std::isfinite(dt) || dt == 0.0) throw std::invalid_argument("a time step that is not zero");
    if (corrections < 0) throw std::invalid_argument("corrections must be 0 or more");
    for (std::size_t d = 0; d < 3; ++d)
        if (!std::isfinite(middle_a[d]) || !std::isfinite(end_a[d]))
            throw std::invalid_argument("a vector potential of numbers");
    if (dt != last_dt_) known_ = std::min(known_, 1);  // the times behind are of another step
    last_dt_ = dt;
    applications_ = 0;
    const bool guessed = known_ < 3;
    const int passes = input_.frozen ? 1 : 1 + (guessed ? std::max(corrections, kFirst) : corrections);
    std::vector<DeviceArray<Complex>> start(passes > 1 ? bands_.size() : 0);
    for (std::size_t r = 0; r < start.size(); ++r) copy_bands(start[r], bands_[r]);
    const bool bounds = steps_ % kBounded == 0 || left_bounds(middle_a);
    if (bounds) {
        steps_ = 0;
        bounded_a_ = middle_a;
    }
    ++steps_;
    DeviceArray<double> after;
    const double middle = time_ + 0.5 * dt, end = time_ + dt;
    for (int pass = 0; pass < passes; ++pass) {
        const double* hxc[3] = {hxc_[0].data(), nullptr, nullptr};
        double factors[3] = {1.0, 0.0, 0.0};
        if (pass > 0) {
            hxc[1] = after.data();
            factors[0] = factors[1] = 0.5;
            for (std::size_t r = 0; r < start.size(); ++r) copy_bands(bands_[r], start[r]);
        } else if (known_ >= 2) {
            hxc[1] = hxc_[1].data();
            factors[0] = 1.5;
            factors[1] = -0.5;
            if (known_ >= 3) {
                hxc[2] = hxc_[2].data();
                factors[0] = 1.875;
                factors[1] = -1.25;
                factors[2] = 0.375;
            }
        }
        place(middle, false);
        if (together()) advance_together(dt, middle_a, hxc, factors, bounds && pass == 0);
        h_.set_vector_potential(middle_a);
        for (std::size_t r = 0; !together() && r < bands_.size(); ++r) {
            if (occupations_[r].empty()) continue;
            h_.set_k(input_.kpoints[k_of(r)]);
            set_potential(spin_of(r), hxc, factors);
            if (bounds && pass == 0) bound(r);
            exponential(r, dt);
        }
        place(end, true);
        if (!input_.frozen) potential_of_bands(after);
    }
    time_ = end;
    a_ = end_a;
    if (input_.frozen) return;
    std::swap(hxc_[2], hxc_[1]);
    std::swap(hxc_[1], hxc_[0]);
    std::swap(hxc_[0], after);
    known_ = std::min(known_ + 1, 3);
}

double Propagation::excited(std::size_t row, const Complex* start) {
    const std::vector<double>& w = weights_.at(row);
    if (w.empty()) return 0.0;
    const std::size_t count = w.size(), n = bands_[row].size() / count;
    const int m = static_cast<int>(count), rows = static_cast<int>(n);
    DeviceArray<Complex> overlap(count * count);
    Blas blas(input_.kernels);
    blas.gemm(Op::C, Op::N, m, m, rows, make_cuDoubleComplex(1.0, 0.0), start, rows, bands_[row].data(), rows,
              make_cuDoubleComplex(0.0, 0.0), overlap.data(), m);
    std::vector<Complex> s(count * count);
    overlap.download(s.data(), s.size());
    double out = 0.0;
    for (std::size_t j = 0; j < count; ++j) {
        double held = 0.0;
        for (std::size_t i = 0; i < count; ++i) {
            const Complex c = s[i * count + j];
            held += w[i] * (c.x * c.x + c.y * c.y);
        }
        out += std::max(0.0, w[j] - held);
    }
    return out;
}

void Propagation::add_local_forces(std::vector<double>& forces) {
    const std::size_t ns = static_cast<std::size_t>(input_.spins);
    // the local part of the density and the core charge in V_xc, the mean of
    // the spins of V_Hxc less V_H
    const std::size_t ng = pot_.sphere().size();
    DeviceArray<double> total(points_), vxc(points_);
    DeviceArray<Complex> rho_g(ng), vxc_g(ng);
    const double half = ns == 2 ? 0.5 : 1.0, other = ns == 2 ? 1.0 : 0.0;
    total.zero();
    potential_kernel<<<blocks(points_), kThreads>>>(points_, total.data(), 1.0, rho_.data(), other,
                                                    rho_.data() + (ns - 1) * points_, 0.0, nullptr, vxc.data());
    check_cuda(cudaGetLastError(), "the density of both spins");
    pot_.to_sphere(vxc.data(), rho_g.data(), 1);
    std::vector<Complex> v(ng);
    if (ions_.has_core()) {
        potential_kernel<<<blocks(points_), kThreads>>>(points_, total.data(), half, hxc_[0].data(), 0.5 * other,
                                                        hxc_[0].data() + (ns - 1) * points_, 0.0, nullptr, vxc.data());
        check_cuda(cudaGetLastError(), "the potential of both spins");
        pot_.to_sphere(vxc.data(), vxc_g.data(), 1);
        std::vector<Complex> n(ng);
        rho_g.download(n.data(), ng);
        vxc_g.download(v.data(), ng);
        for (std::size_t g = 0; g < ng; ++g) {
            const double g2 = 2.0 * pot_.sphere().kinetic[g];
            if (g2 <= 0.0) continue;
            const double f = 4.0 * xc::kPi / g2;
            v[g] = make_cuDoubleComplex(v[g].x - f * n[g].x, v[g].y - f * n[g].y);
        }
        vxc_g.upload(v.data(), ng);
    }
    const auto local = ions_.forces(rho_g.data(), vxc_g.data());
    for (std::size_t i = 0; i < forces.size(); ++i) forces[i] += local[i] + ions_sum_.forces[i];
}

double Propagation::measure_together(PropagationEnergies& out, bool forces, bool momentum, bool motion) {
    double sum = 0.0;  // of the kinetic energy and that of the projectors
    for (std::size_t g = 0; g < groups_.size(); ++g) {
        many_->prepare(g, a_, momentum || motion);
        padded_.reserve(many_->waves() * many_->columns());
        many_->load(bands_of(groups_[g]), padded_.data());
        const ManyK::Sums s = many_->measure(padded_.data(), forces, momentum || motion);
        sum += s.kinetic + s.nonlocal;
        out.electrons += s.electrons;
        out.norm_error = std::max(out.norm_error, s.norm_error);
        for (std::size_t d = 0; momentum && d < 3; ++d) out.momentum[d] += s.momentum[d];
        for (std::size_t i = 0; i < s.forces.size(); ++i) out.forces[i] += s.forces[i];
        for (std::size_t i = 0; motion && i < out.motion.size(); ++i) out.motion[i] += s.motion[i];
    }
    return sum;
}

double Propagation::local_energy() {
    const std::size_t parts = std::min<std::size_t>(blocks(points_), 1024);
    DeviceArray<double> partial(parts);
    std::vector<double> host(parts);
    double sum = 0.0;
    for (std::size_t s = 0; s < static_cast<std::size_t>(input_.spins); ++s) {
        product_kernel<<<static_cast<unsigned>(parts), kThreads>>>(points_, local_.data(), rho_.data() + s * points_,
                                                                   partial.data());
        check_cuda(cudaGetLastError(), "the local potential on the density");
        partial.download(host.data(), parts);
        for (const double x : host) sum += x;
    }
    return sum * input_.lattice.volume / static_cast<double>(points_);
}

PropagationEnergies Propagation::measure(bool forces, bool momentum, bool motion) {
    MDAPY_SPAN("measure");
    PropagationEnergies out;
    const std::size_t atoms = input_.atoms.size();
    out.forces.assign(3 * atoms, 0.0);
    // what the projectors do not carry does not enter the energy
    if (motion) out.motion.assign(3 * atoms, 0.0);
    motion = motion && input_.carried;
    place(time_, false);
    const double* hxc[3] = {hxc_[0].data(), nullptr, nullptr};
    const double factors[3] = {1.0, 0.0, 0.0};
    double band = 0.0;
    // the energy of the bands, or that without V_Hxc and V_loc, for which no
    // matrix is needed
    if (together()) band = measure_together(out, forces, momentum, motion);
    h_.set_vector_potential(a_);
    for (std::size_t r = 0; !together() && r < bands_.size(); ++r) {
        const int count = static_cast<int>(occupations_[r].size());
        if (count == 0) continue;
        h_.set_k(input_.kpoints[k_of(r)]);
        set_potential(spin_of(r), hxc, factors);
        const std::size_t n = h_.plane_waves();
        work_.reserve(n * static_cast<std::size_t>(std::min(count, kBlock)));
        for (int first = 0; first < count; first += kBlock) {
            const int m = std::min(kBlock, count - first);
            const Complex* psi = bands_[r].data() + n * static_cast<std::size_t>(first);
            h_.apply(psi, work_.data(), m);
            const auto sums = column_sums(n, m, psi, work_.data());
            for (std::size_t b = 0; b < sums.size(); ++b) {
                const double w = weights_[r][static_cast<std::size_t>(first) + b];
                band += w * sums[b][0];
                out.electrons += w * sums[b][1];
                out.norm_error = std::max(out.norm_error, std::fabs(sums[b][1] - 1.0));
            }
            if (forces) h_.nonlocal_forces(psi, m, weights_[r].data() + first, out.forces);
            if (motion) h_.add_motion(psi, m, weights_[r].data() + first, out.motion);
            for (std::size_t d = 0; momentum && d < 3; ++d) {
                h_.apply_velocity(psi, work_.data(), m, static_cast<int>(d));
                const auto p = column_sums(n, m, psi, work_.data());
                for (std::size_t b = 0; b < p.size(); ++b)
                    out.momentum[d] += weights_[r][static_cast<std::size_t>(first) + b] * p[b][0];
            }
        }
    }
    if (group_.shared()) {  // what the rows of every process add, and the largest error of a norm
        std::vector<double> all{band, out.electrons};
        all.insert(all.end(), out.momentum.begin(), out.momentum.end());
        all.insert(all.end(), out.forces.begin(), out.forces.end());
        const std::size_t moved = all.size();
        all.insert(all.end(), out.motion.begin(), out.motion.end());
        const std::size_t errors = all.size();
        all.resize(errors + static_cast<std::size_t>(group_.size()), 0.0);
        all[errors + static_cast<std::size_t>(group_.rank())] = out.norm_error;
        group_.sum_host(all.data(), all.size());
        band = all[0];
        out.electrons = all[1];
        std::copy(all.begin() + 2, all.begin() + 5, out.momentum.begin());
        std::copy_n(all.begin() + 5, out.forces.size(), out.forces.begin());
        std::copy_n(all.begin() + static_cast<std::ptrdiff_t>(moved), out.motion.size(), out.motion.begin());
        out.norm_error = *std::max_element(all.begin() + static_cast<std::ptrdiff_t>(errors), all.end());
    }
    if (!(out.norm_error < kBroken))
        throw std::runtime_error("the bands lost their norm: the time step is too large for the exponential");
    // the ions
    if (moving_ || !ions_known_) {
        const auto x = positions(time_);
        std::vector<double> cell, cartesian(3 * atoms, 0.0);
        for (std::size_t i = 0; i < 3; ++i)
            for (std::size_t d = 0; d < 3; ++d) cell.push_back(input_.lattice.a[i][d]);
        for (std::size_t a = 0; a < atoms; ++a)
            for (std::size_t d = 0; d < 3; ++d)
                for (std::size_t i = 0; i < 3; ++i) cartesian[3 * a + d] += x[a][i] * input_.lattice.a[i][d];
        ions_sum_ = ewald(cell.data(), cartesian, input_.charges);
        ions_known_ = true;
    }
    if (forces) add_local_forces(out.forces);
    out.ewald = ions_sum_.energy;
    out.hartree = parts_.hartree;
    out.xc = parts_.xc;
    out.one_electron = together() ? band + local_energy() : band - parts_.hxc_density;
    out.energy = out.one_electron + out.hartree + out.xc + out.ewald;
    return out;
}

const std::vector<double>& Propagation::density() {
    if (host_density_.empty()) {
        host_density_.resize(rho_.size());
        rho_.download(host_density_.data(), rho_.size());
    }
    return host_density_;
}

std::vector<double> Propagation::history() const {
    std::vector<double> out(static_cast<std::size_t>(known_) * rho_.size());
    for (int i = 0; i < known_; ++i)
        hxc_[static_cast<std::size_t>(i)].download(out.data() + static_cast<std::size_t>(i) * rho_.size(), rho_.size());
    return out;
}

void Propagation::restore(double time, double history_step, int known, const std::vector<double>& history) {
    if (known < 1 || known > 3 || history.size() != static_cast<std::size_t>(known) * rho_.size())
        throw std::invalid_argument("the potentials of one to three times");
    time_ = time;
    place(time, true);
    potential_of_bands(hxc_[0]);  // the energies of the density at that time
    for (int i = 0; i < known; ++i)
        hxc_[static_cast<std::size_t>(i)].upload(history.data() + static_cast<std::size_t>(i) * rho_.size(),
                                                 rho_.size());
    known_ = known;
    last_dt_ = history_step;
}

}  // namespace mdapy::dft
