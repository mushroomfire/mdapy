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

// y = (y + a x + b z) s, z null for none
__global__ void combine_kernel(std::size_t n, double a, const Complex* x, double b, const Complex* z, double s,
                               Complex* y) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    double re = y[i].x + a * x[i].x, im = y[i].y + a * x[i].y;
    if (z != nullptr) {
        re += b * z[i].x;
        im += b * z[i].y;
    }
    y[i] = make_cuDoubleComplex(s * re, s * im);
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
    for (const Vec3& v : input_.velocities) moving_ = moving_ || v != Vec3{};
    if (moving_ && symmetrizer_.active()) throw std::invalid_argument("moving atoms without the symmetry of the crystal");
    const double full = input_.spins == 1 ? 2.0 : 1.0;
    weights_.resize(rows);
    for (std::size_t r = 0; r < rows; ++r)
        for (const double f : occupations_[r]) weights_[r].push_back(full * input_.weights[k_of(r)] * f);
    // the core charge moves with an atom that has one
    if (ions_.has_core()) {
        const std::size_t n = pot_.sphere().size();
        for (std::size_t i = 0; i < input_.atoms.size(); ++i) {
            const Vec3& v = input_.velocities[i];
            if (v[0] == 0.0 && v[1] == 0.0 && v[2] == 0.0) continue;
            const double* c = input_.core_factors.data() + static_cast<std::size_t>(input_.atoms[i].species) * n;
            core_moves_ = core_moves_ || std::any_of(c, c + n, [](double x) { return x != 0.0; });
        }
    }
    low_.assign(rows, 0.0);
    high_.assign(rows, 0.0);
    hxc_.resize(3);
    components_.resize(static_cast<std::size_t>(input_.spins) * pot_.sphere().size());
    local_.resize(points_);
    veff_.resize(points_);
    rho_.resize(static_cast<std::size_t>(input_.spins) * points_);
    if (input_.carried) {
        std::vector<Vec3> cartesian;
        for (const Vec3& v : input_.velocities) {
            Vec3 x{0.0, 0.0, 0.0};
            for (std::size_t d = 0; d < 3; ++d)
                for (std::size_t i = 0; i < 3; ++i) x[d] += v[i] * input_.lattice.a[i][d];
            cartesian.push_back(x);
        }
        h_.set_velocities(cartesian);
    }
    place(0.0, true);
    for (std::size_t r = 0; r < rows; ++r) {
        h_.set_k(input_.kpoints[k_of(r)]);
        if (bands_[r].size() != h_.plane_waves() * occupations_[r].size())
            throw std::invalid_argument("bands of other plane waves than those of the cutoff");
    }
    potential_of_bands(hxc_[0]);
    known_ = 1;
}

std::vector<Vec3> Propagation::positions(double time) const {
    std::vector<Vec3> out;
    for (std::size_t i = 0; i < input_.atoms.size(); ++i) {
        Vec3 x = input_.atoms[i].position;
        for (std::size_t d = 0; d < 3; ++d) {
            x[d] += time * input_.velocities[i][d];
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
    for (std::size_t r = 0; r < bands_.size(); ++r) {
        if (weights_[r].empty()) continue;
        h_.set_k(input_.kpoints[k_of(r)]);
        h_.add_density(bands_[r].data(), static_cast<int>(weights_[r].size()), weights_[r].data(),
                       rho_.data() + spin_of(r) * points_);
    }
    if (symmetrizer_.active()) {
        pot_.to_sphere(rho_.data(), components_.data(), input_.spins);
        symmetrizer_.density(components_.data(), input_.spins);
        pot_.from_sphere(components_.data(), rho_.data(), input_.spins);
    }
    hxc.resize(static_cast<std::size_t>(input_.spins) * points_);
    parts_ = pot_.compute(rho_.data(), hxc.data());
    host_density_.clear();
}

void Propagation::set_potential(std::size_t s, const double* const* hxc, const double* factors) {
    const std::size_t at = s * points_;
    potential_kernel<<<blocks(points_), kThreads>>>(
        points_, local_.data(), factors[0], hxc[0] == nullptr ? nullptr : hxc[0] + at, factors[1],
        hxc[1] == nullptr ? nullptr : hxc[1] + at, factors[2], hxc[2] == nullptr ? nullptr : hxc[2] + at, veff_.data());
    check_cuda(cudaGetLastError(), "the potential of the midpoint");
    h_.set_potential(veff_.data());
}

void Propagation::bound(std::size_t row) {
    MDAPY_SPAN("bound");
    const std::size_t n = h_.plane_waves();
    std::mt19937_64 engine(row + 1);
    std::vector<Complex> start(n);
    double norm = 0.0;
    for (Complex& c : start) {
        c = make_cuDoubleComplex(static_cast<double>(engine() >> 11) * 0x1.0p-53 - 0.5,
                                 static_cast<double>(engine() >> 11) * 0x1.0p-53 - 0.5);
        norm += c.x * c.x + c.y * c.y;
    }
    for (Complex& c : start) c = make_cuDoubleComplex(c.x / std::sqrt(norm), c.y / std::sqrt(norm));
    DeviceArray<Complex> v, w(n), before(n);
    v.upload(start.data(), n);
    std::vector<double> alpha, beta;
    for (int j = 0; j < kLanczos && static_cast<std::size_t>(j) < n; ++j) {
        h_.apply(v.data(), w.data(), 1);
        const double a = column_sums(n, 1, v.data(), w.data())[0][0];
        alpha.push_back(a);
        combine_kernel<<<blocks(n), kThreads>>>(n, -a, v.data(), j > 0 ? -beta.back() : 0.0,
                                                j > 0 ? before.data() : nullptr, 1.0, w.data());
        check_cuda(cudaGetLastError(), "a step of Lanczos");
        const double b = std::sqrt(column_sums(n, 1, w.data(), w.data())[0][1]);
        beta.push_back(b);
        if (b < 1e-10) break;
        turned_kernel<<<blocks(n), kThreads>>>(n, 1.0 / b, 0.0, w.data(), before.data());
        check_cuda(cudaGetLastError(), "a step of Lanczos");
        std::swap(before, v);
    }
    // the extreme eigenvalues of the tridiagonal matrix, by bisection on the
    // number of its eigenvalues below x (Sturm), and the last beta beyond them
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
    low_[row] = low - margin;
    high_[row] = high + margin;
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

void Propagation::exponential(std::size_t row, double dt) {
    MDAPY_SPAN("exponential");
    const std::size_t n = h_.plane_waves();
    const int count = static_cast<int>(occupations_[row].size());
    const double c = 0.5 * (high_[row] + low_[row]), r = 0.5 * (high_[row] - low_[row]);
    const auto f = chebyshev_factors(r * dt, input_.tolerance);
    const double sign = dt < 0.0 ? 1.0 : -1.0;  // of the i of each order
    const double px = std::cos(c * dt), py = -std::sin(c * dt);
    const std::size_t most = n * static_cast<std::size_t>(std::min(count, kBlock));
    next_.reserve(most);
    work_.reserve(most);
    sum_.reserve(most);
    for (int first = 0; first < count; first += kBlock) {
        const int m = std::min(kBlock, count - first);
        const std::size_t size = n * static_cast<std::size_t>(m);
        Complex* psi = bands_[row].data() + n * static_cast<std::size_t>(first);
        Complex *before = psi, *here = next_.data();
        h_.apply(psi, here, m);
        first_terms_kernel<<<blocks(size), kThreads>>>(size, c, r, f[0], sign * f[1], psi, here, sum_.data());
        for (std::size_t k = 2; k < f.size(); ++k) {
            h_.apply(here, work_.data(), m);
            // (sign i)^k
            const double fx = k % 4 == 0 ? f[k] : k % 4 == 2 ? -f[k] : 0.0;
            const double fy = k % 4 == 1 ? sign * f[k] : k % 4 == 3 ? -sign * f[k] : 0.0;
            next_term_kernel<<<blocks(size), kThreads>>>(size, c, r, fx, fy, here, work_.data(), before, sum_.data());
            std::swap(before, here);
        }
        turned_kernel<<<blocks(size), kThreads>>>(size, px, py, sum_.data(), psi);
        check_cuda(cudaGetLastError(), "the exponential of H");
    }
    applications_ = std::max(applications_, static_cast<int>(f.size()) - 1);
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
    const int passes = 1 + (guessed ? std::max(corrections, kFirst) : corrections);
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
        h_.set_vector_potential(middle_a);
        for (std::size_t r = 0; r < bands_.size(); ++r) {
            if (occupations_[r].empty()) continue;
            h_.set_k(input_.kpoints[k_of(r)]);
            set_potential(spin_of(r), hxc, factors);
            if (bounds && pass == 0) bound(r);
            exponential(r, dt);
        }
        place(end, true);
        potential_of_bands(after);
    }
    std::swap(hxc_[2], hxc_[1]);
    std::swap(hxc_[1], hxc_[0]);
    std::swap(hxc_[0], after);
    known_ = std::min(known_ + 1, 3);
    time_ = end;
    a_ = end_a;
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

PropagationEnergies Propagation::measure(bool forces, bool momentum) {
    MDAPY_SPAN("measure");
    PropagationEnergies out;
    const std::size_t atoms = input_.atoms.size();
    out.forces.assign(3 * atoms, 0.0);
    place(time_, false);
    const double* hxc[3] = {hxc_[0].data(), nullptr, nullptr};
    const double factors[3] = {1.0, 0.0, 0.0};
    double band = 0.0;
    h_.set_vector_potential(a_);
    for (std::size_t r = 0; r < bands_.size(); ++r) {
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
            for (std::size_t d = 0; momentum && d < 3; ++d) {
                h_.apply_velocity(psi, work_.data(), m, static_cast<int>(d));
                const auto p = column_sums(n, m, psi, work_.data());
                for (std::size_t b = 0; b < p.size(); ++b)
                    out.momentum[d] += weights_[r][static_cast<std::size_t>(first) + b] * p[b][0];
            }
        }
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
    out.one_electron = band - parts_.hxc_density;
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
