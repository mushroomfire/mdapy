// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "dft/scf/pair_augmentation.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <stdexcept>

namespace mdapy::dft {

namespace {

constexpr int kThreads = 256;
constexpr double kTwoPi = 6.28318530717958647692528676655900577;

unsigned blocks(std::size_t work) { return static_cast<unsigned>((work + kThreads - 1) / kThreads); }

// the packed pair of a <= b among width functions, as becsum
__device__ inline int packed(int a, int b, int width) {
    if (a > b) {
        const int t = a;
        a = b;
        b = t;
    }
    return a * width - a * (a - 1) / 2 + (b - a);
}

__device__ inline Complex times(Complex x, Complex y) {
    return make_cuDoubleComplex(x.x * y.x - x.y * y.y, x.x * y.y + x.y * y.x);
}
__device__ inline Complex conj_times(Complex x, Complex y) {  // conj(x) y
    return make_cuDoubleComplex(x.x * y.x + x.y * y.y, x.x * y.y - x.y * y.x);
}

// R[(first_i + a) n + g] = phase[g atoms + i] sum_b q[g pairs + pair(a, b)] b[first_i + b]
__global__ void r_kernel(std::size_t n, int atoms, int width, int pairs, const int* firsts, const Complex* q,
                         const Complex* phases, const Complex* b, Complex* r) {
    const std::size_t idx = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (idx >= n * static_cast<std::size_t>(atoms) * width) return;
    const std::size_t g = idx % n, rest = idx / n;
    const int i = static_cast<int>(rest / width), a = static_cast<int>(rest % width), first = firsts[i];
    double re = 0.0, im = 0.0;
    for (int c = 0; c < width; ++c) {
        const Complex x = times(q[g * pairs + packed(a, c, width)], b[first + c]);
        re += x.x;
        im += x.y;
    }
    r[static_cast<std::size_t>(first + a) * n + g] = times(phases[g * atoms + i], make_cuDoubleComplex(re, im));
}

// E[(first_i + b) n + g] = conj(phase[g atoms + i]) sum_a conj(q[g pairs + pair(a, b)]) Y[(first_i + a) n + g]
__global__ void e_kernel(std::size_t n, int atoms, int width, int pairs, const int* firsts, const Complex* q,
                         const Complex* phases, const Complex* y, Complex* e) {
    const std::size_t idx = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (idx >= n * static_cast<std::size_t>(atoms) * width) return;
    const std::size_t g = idx % n, rest = idx / n;
    const int i = static_cast<int>(rest / width), b = static_cast<int>(rest % width), first = firsts[i];
    double re = 0.0, im = 0.0;
    for (int a = 0; a < width; ++a) {
        const Complex x = conj_times(q[g * pairs + packed(a, b, width)], y[static_cast<std::size_t>(first + a) * n + g]);
        re += x.x;
        im += x.y;
    }
    e[static_cast<std::size_t>(first + b) * n + g] = conj_times(phases[g * atoms + i], make_cuDoubleComplex(re, im));
}

// t[atom_i n + g] = Im sum_a R[(first_i + a) n + g] conj(Y[(first_i + a) n + g])
__global__ void t_kernel(std::size_t n, int atoms, int width, const int* firsts, const int* members, const Complex* r,
                         const Complex* y, double* t) {
    const std::size_t idx = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (idx >= n * static_cast<std::size_t>(atoms)) return;
    const std::size_t g = idx % n;
    const int i = static_cast<int>(idx / n);
    double sum = 0.0;
    for (int a = 0; a < width; ++a) {
        const std::size_t at = static_cast<std::size_t>(firsts[i] + a) * n + g;
        sum += r[at].y * y[at].x - r[at].x * y[at].y;
    }
    t[static_cast<std::size_t>(members[i]) * n + g] = sum;
}

// v[(first_i + a) n + g] = Re conj(Y[(first_i + a) n + g]) phase[g atoms + i] sum_c dq[g pairs + pair(a, c)] b[first_i + c]
__global__ void c_kernel(std::size_t n, int atoms, int width, int pairs, const int* firsts, const Complex* dq,
                         const Complex* phases, const Complex* b, const Complex* y, double* v) {
    const std::size_t idx = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (idx >= n * static_cast<std::size_t>(atoms) * width) return;
    const std::size_t g = idx % n, rest = idx / n;
    const int i = static_cast<int>(rest / width), a = static_cast<int>(rest % width), first = firsts[i];
    double re = 0.0, im = 0.0;
    for (int c = 0; c < width; ++c) {
        const Complex x = times(dq[g * pairs + packed(a, c, width)], b[first + c]);
        re += x.x;
        im += x.y;
    }
    const std::size_t at = static_cast<std::size_t>(first + a) * n + g;
    const Complex z = times(phases[g * atoms + i], make_cuDoubleComplex(re, im));
    v[at] = y[at].x * z.x + y[at].y * z.y;  // Re conj(y) z
}

// qg[d n + g] = g[3 g + d] + q_d
__global__ void shift_kernel(std::size_t n, double q0, double q1, double q2, const double* g, double* qg) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    qg[i] = g[3 * i] + q0;
    qg[n + i] = g[3 * i + 1] + q1;
    qg[2 * n + i] = g[3 * i + 2] + q2;
}

// pairs[j points + box[g]] += scale values[j n + g]
__global__ void scatter_add_kernel(std::size_t n, int m, std::size_t points, const std::int64_t* box, double scale,
                                   const Complex* values, Complex* pairs) {
    const std::size_t idx = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (idx >= n * static_cast<std::size_t>(m)) return;
    const std::size_t g = idx % n, j = idx / n;
    Complex& to = pairs[j * points + static_cast<std::size_t>(box[g])];
    to.x += scale * values[idx].x;
    to.y += scale * values[idx].y;
}

// values[j n + g] = boxes[j points + box[g]]
__global__ void gather_kernel(std::size_t n, int m, std::size_t points, const std::int64_t* box, const Complex* boxes,
                              Complex* values) {
    const std::size_t idx = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (idx >= n * static_cast<std::size_t>(m)) return;
    const std::size_t g = idx % n, j = idx / n;
    values[idx] = boxes[j * points + static_cast<std::size_t>(box[g])];
}

}  // namespace

PairAugmentation::PairAugmentation(const Lattice& lattice, const Lattice* basis, const Int3& grid, double cutoff,
                                   const std::vector<Atom>& atoms, std::vector<SpeciesAugmentation> species,
                                   const std::vector<int>& blocks, Kernels kernels)
    : lattice_(lattice), blas_(kernels) {
    if (blocks.size() != 2 * atoms.size()) throw std::invalid_argument("the projectors of every atom");
    blocks_ = blocks;
    for (const Atom& atom : atoms) kinds_.push_back(atom.species);
    const Sphere sphere = make_sphere(lattice, basis, Vec3{}, cutoff, grid, false);
    n_ = sphere.size();
    points_ = static_cast<std::size_t>(grid[0]) * static_cast<std::size_t>(grid[1]) * static_cast<std::size_t>(grid[2]);
    std::vector<unsigned char> mask(points_, 0);
    for (std::size_t g = 0; g < n_; ++g) {
        const auto at = static_cast<std::size_t>(sphere.box[g]);
        if (at >= points_ || mask[at] != 0) throw std::invalid_argument("the sphere of the exchange on the grid of the bands");
        mask[at] = 1;
        largest_ = std::max(largest_, std::sqrt(2.0 * sphere.kinetic[g]));
    }
    mask_.upload(mask.data(), mask.size());
    box_.upload(sphere.box.data(), n_);
    std::vector<double> gvec(3 * n_);
    for (std::size_t g = 0; g < n_; ++g)
        for (std::size_t d = 0; d < 3; ++d)
            for (std::size_t j = 0; j < 3; ++j)
                gvec[3 * g + d] += sphere.miller[g][j] * lattice.b[j][d];
    gvec_.upload(gvec.data(), gvec.size());
    qg_.resize(3 * n_);
    atom_count_ = atoms.size();
    t_.resize(n_ * atom_count_);
    t_.zero();  // the atoms without augmentation stay zero
    forces_.resize(3 * atom_count_);
    forces_.zero();
    for (std::size_t i = 0; i < atoms.size(); ++i) projectors_ = std::max(projectors_, blocks[2 * i] + blocks[2 * i + 1]);
    pairs_.assign(species.size(), 0);
    widths_.assign(species.size(), 0);
    firsts_.resize(species.size());
    atoms_.resize(species.size());
    std::vector<std::vector<int>> firsts(species.size()), members(species.size());
    reach_ = 1e300;
    for (std::size_t i = 0; i < atoms.size(); ++i) {
        const auto s = static_cast<std::size_t>(atoms[i].species);
        if (s >= species.size()) throw std::invalid_argument("an atom of a species not given");
        if (species[s].pairs() <= 0) continue;
        if (blocks[2 * i + 1] != species[s].functions)
            throw std::invalid_argument("the augmentation and the projectors of an atom disagree");
        firsts[s].push_back(blocks[2 * i]);
        members[s].push_back(static_cast<int>(i));
    }
    for (std::size_t s = 0; s < species.size(); ++s) {
        if (species[s].pairs() <= 0 || firsts[s].empty()) continue;
        pairs_[s] = species[s].pairs();
        widths_[s] = species[s].functions;
        firsts_[s].upload(firsts[s].data(), firsts[s].size());
        atoms_[s].upload(members[s].data(), members[s].size());
        reach_ = std::min(reach_, species[s].dq * static_cast<double>(species[s].points - 4));
    }
    augmentation_ = std::make_unique<Augmentation>(lattice, sphere, atoms, std::move(species), kernels);
    q_.resize(pairs_.size());
    phases_.resize(pairs_.size());
    for (std::size_t s = 0; s < pairs_.size(); ++s) {
        if (pairs_[s] == 0) continue;
        q_[s].resize(n_ * static_cast<std::size_t>(pairs_[s]));
        phases_[s].resize(n_ * augmentation_->members(static_cast<int>(s)).size());
    }
    const std::size_t np = static_cast<std::size_t>(projectors_);
    r_.resize(n_ * np);
    y_.resize(n_ * np);
    e_.resize(n_ * np);
    e_.zero();  // the columns of atoms without augmentation stay zero
    std::vector<Complex> ones(n_, make_cuDoubleComplex(1.0, 0.0));
    ones_.upload(ones.data(), ones.size());
    std::vector<double> ones_real(n_, 1.0);
    ones_real_.upload(ones_real.data(), ones_real.size());
}

PairAugmentation::~PairAugmentation() = default;

void PairAugmentation::begin(const Vec3& q, const Complex* b) {
    const double length = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]);
    if (length + largest_ > reach_) throw std::invalid_argument("the tables of the augmentation short of |q + G|");
    Vec3 wave{};  // fractions of the reciprocal vectors, q . a_j / 2 pi
    for (std::size_t j = 0; j < 3; ++j)
        for (std::size_t d = 0; d < 3; ++d) wave[j] += q[d] * lattice_.a[j][d] / kTwoPi;
    augmentation_->set_wave(wave);
    b_ = b;
    r_.zero();
    y_.zero();
    if (force_scale_ != 0.0) {
        shift_kernel<<<blocks(n_), kThreads>>>(n_, q[0], q[1], q[2], gvec_.data(), qg_.data());
        check_cuda(cudaGetLastError(), "q + G");
    }
    for (std::size_t s = 0; s < pairs_.size(); ++s) {
        if (pairs_[s] == 0) continue;
        augmentation_->tables(static_cast<int>(s), q_[s].data(), phases_[s].data());
        const int atoms = static_cast<int>(augmentation_->members(static_cast<int>(s)).size());
        r_kernel<<<blocks(n_ * static_cast<std::size_t>(atoms) * widths_[s]), kThreads>>>(
            n_, atoms, widths_[s], pairs_[s], firsts_[s].data(), q_[s].data(), phases_[s].data(), b, r_.data());
        check_cuda(cudaGetLastError(), "the augmentation of the pairs of a band");
    }
}

void PairAugmentation::add(const Complex* cb, int m, double scale, Complex* pairs) {
    if (m <= 0 || projectors_ == 0) return;
    work_.reserve(n_ * static_cast<std::size_t>(m));
    const Complex one = make_cuDoubleComplex(1.0, 0.0), zero = make_cuDoubleComplex(0.0, 0.0);
    const int nn = static_cast<int>(n_);
    blas_.gemm(Op::N, Op::N, nn, m, projectors_, one, r_.data(), nn, cb, projectors_, zero, work_.data(), nn);
    scatter_add_kernel<<<blocks(n_ * static_cast<std::size_t>(m)), kThreads>>>(n_, m, points_, box_.data(), scale,
                                                                               work_.data(), pairs);
    check_cuda(cudaGetLastError(), "the augmented pair densities");
}

void PairAugmentation::collect(const Complex* potentials, const Complex* wb, int m) {
    if (m <= 0 || projectors_ == 0) return;
    work_.reserve(n_ * static_cast<std::size_t>(m));
    gather_kernel<<<blocks(n_ * static_cast<std::size_t>(m)), kThreads>>>(n_, m, points_, box_.data(), potentials,
                                                                          work_.data());
    check_cuda(cudaGetLastError(), "the potentials of the pairs on the sphere");
    const Complex one = make_cuDoubleComplex(1.0, 0.0);
    const int nn = static_cast<int>(n_);
    blas_.gemm(Op::N, Op::T, nn, projectors_, m, one, work_.data(), nn, wb, projectors_, one, y_.data(), nn);
}

void PairAugmentation::finish(Complex* d, double weight, std::array<double, 6>* strain) {
    if (projectors_ == 0) return;
    if (strain != nullptr && weight != 0.0) {
        // -weight Re sum conj(Y) phase (Omega dQ/d epsilon) b of each strain
        const std::size_t np = static_cast<std::size_t>(projectors_);
        if (v_.size() != n_ * np) {
            v_.resize(n_ * np);
            v_.zero();  // the columns of atoms without augmentation stay zero
            sums_.resize(np);
        }
        const int strains[6][2] = {{0, 0}, {1, 1}, {2, 2}, {1, 2}, {0, 2}, {0, 1}};
        std::vector<double> host(np);
        for (std::size_t p = 0; p < 6; ++p) {
            for (std::size_t s = 0; s < pairs_.size(); ++s) {
                if (pairs_[s] == 0) continue;
                const int atoms = static_cast<int>(augmentation_->members(static_cast<int>(s)).size());
                dq_.reserve(n_ * static_cast<std::size_t>(pairs_[s]));
                augmentation_->strain_tables(static_cast<int>(s), strains[p][0], strains[p][1], dq_.data());
                c_kernel<<<blocks(n_ * static_cast<std::size_t>(atoms) * widths_[s]), kThreads>>>(
                    n_, atoms, widths_[s], pairs_[s], firsts_[s].data(), dq_.data(), phases_[s].data(), b_, y_.data(),
                    v_.data());
                check_cuda(cudaGetLastError(), "the strain of the augmented pairs");
            }
            const int nn = static_cast<int>(n_);
            blas_.gemm(Op::T, Op::N, projectors_, 1, nn, 1.0, v_.data(), nn, ones_real_.data(), nn, 0.0, sums_.data(),
                       projectors_);
            sums_.download(host.data(), np);
            double total = 0.0;
            for (const double x : host) total += x;
            (*strain)[p] -= weight * total;
        }
    }
    const bool forces = force_scale_ != 0.0 && weight != 0.0;
    for (std::size_t s = 0; s < pairs_.size(); ++s) {
        if (pairs_[s] == 0) continue;
        const int atoms = static_cast<int>(augmentation_->members(static_cast<int>(s)).size());
        e_kernel<<<blocks(n_ * static_cast<std::size_t>(atoms) * widths_[s]), kThreads>>>(
            n_, atoms, widths_[s], pairs_[s], firsts_[s].data(), q_[s].data(), phases_[s].data(), y_.data(), e_.data());
        check_cuda(cudaGetLastError(), "the strengths of the exchange");
        if (forces) {
            t_kernel<<<blocks(n_ * static_cast<std::size_t>(atoms)), kThreads>>>(
                n_, atoms, widths_[s], firsts_[s].data(), atoms_[s].data(), r_.data(), y_.data(), t_.data());
            check_cuda(cudaGetLastError(), "the forces of the augmented pairs");
        }
    }
    const Complex volume = make_cuDoubleComplex(lattice_.volume, 0.0), one = make_cuDoubleComplex(1.0, 0.0);
    const int nn = static_cast<int>(n_);
    blas_.gemm(Op::T, Op::N, projectors_, 1, nn, volume, e_.data(), nn, ones_.data(), nn, one, d, projectors_);
    if (forces) {  // forces (atoms, 3) += scale w Omega t^T (q + G)
        const int na = static_cast<int>(atom_count_);
        blas_.gemm(Op::T, Op::N, na, 3, nn, force_scale_ * weight * lattice_.volume, t_.data(), nn, qg_.data(), nn, 1.0,
                   forces_.data(), na);
    }
}

std::vector<double> PairAugmentation::forces() {
    std::vector<double> f(3 * atom_count_), out(3 * atom_count_);
    forces_.download(f.data(), f.size());
    for (std::size_t a = 0; a < atom_count_; ++a)
        for (std::size_t d = 0; d < 3; ++d) out[3 * a + d] = f[d * atom_count_ + a];
    forces_.zero();
    return out;
}

void PairAugmentation::set_fock(std::vector<std::vector<double>> kernels) {
    fock_ = std::move(kernels);
    fock_any_ = false;
    for (std::size_t i = 0; i < kinds_.size(); ++i) {
        const auto s = static_cast<std::size_t>(kinds_[i]);
        if (s >= fock_.size() || fock_[s].empty()) continue;
        const auto w = static_cast<std::size_t>(blocks_[2 * i + 1]);
        const std::size_t pairs = w * (w + 1) / 2;
        if (fock_[s].size() != pairs * pairs)
            throw std::invalid_argument("the one-center Fock kernel of an atom of other projectors");
        fock_any_ = true;
    }
    if (fock_any_) {
        const auto np = static_cast<std::size_t>(projectors_);
        x_.resize(np * np);
        x_.zero();
    }
}

void PairAugmentation::hold(const ExchangeBands& set) {
    if (!fock_any_) return;
    const auto np = static_cast<std::size_t>(projectors_);
    const std::size_t held = set.weights.size();
    if (held > 0 && (set.projectors != projectors_ || set.projections.size() != held * np))
        throw std::invalid_argument("the projections of every held band, of as many projectors");
    using C = std::complex<double>;
    std::vector<Complex> x(np * np, make_cuDoubleComplex(0.0, 0.0));
    for (std::size_t i = 0; i < kinds_.size(); ++i) {
        const auto s = static_cast<std::size_t>(kinds_[i]);
        if (s >= fock_.size() || fock_[s].empty()) continue;
        const auto first = static_cast<std::size_t>(blocks_[2 * i]), w = static_cast<std::size_t>(blocks_[2 * i + 1]);
        const std::size_t pairs = w * (w + 1) / 2;
        // rho_ac = sum_j w_j b_j,a conj(b_j,c)
        std::vector<C> rho(w * w);
        for (std::size_t j = 0; j < held; ++j) {
            const Complex* b = set.projections.data() + j * np + first;
            const double weight = set.weights[j];
            for (std::size_t a = 0; a < w; ++a) {
                const C ba(weight * b[a].x, weight * b[a].y);
                for (std::size_t c = 0; c < w; ++c) rho[a * w + c] += ba * C(b[c].x, -b[c].y);
            }
        }
        // the pairs a <= b of the functions in the order of the kernel
        const auto packed = [w](std::size_t a, std::size_t b) {
            if (a > b) std::swap(a, b);
            return a * (2 * w - a + 1) / 2 + (b - a);
        };
        const double* k = fock_[s].data();
        for (std::size_t b = 0; b < w; ++b)
            for (std::size_t d = 0; d < w; ++d) {
                C sum = 0.0;
                for (std::size_t a = 0; a < w; ++a) {
                    const std::size_t ab = packed(a, b) * pairs;
                    for (std::size_t c = 0; c < w; ++c) sum += k[ab + packed(c, d)] * rho[a * w + c];
                }
                x[(first + b) + np * (first + d)] = make_cuDoubleComplex(sum.real(), sum.imag());
            }
    }
    x_.upload(x.data(), x.size());
}

void PairAugmentation::add_fixed(const Complex* b, int count, const double* weights, Complex* d) {
    fixed_ = 0.0;
    if (!fock_any_ || count == 0) return;
    const auto np = static_cast<std::size_t>(projectors_), c = static_cast<std::size_t>(count);
    const Complex one = make_cuDoubleComplex(1.0, 0.0), zero = make_cuDoubleComplex(0.0, 0.0);
    DeviceArray<Complex> xb(np * c);
    blas_.gemm(Op::N, Op::N, projectors_, count, projectors_, one, x_.data(), projectors_, b, projectors_, zero,
               xb.data(), projectors_);
    blas_.gemm(Op::N, Op::N, projectors_, count, projectors_, one, x_.data(), projectors_, b, projectors_, one, d,
               projectors_);
    // sum_j w_j Re(b_j^H X b_j), on the host: a few projectors per band
    std::vector<Complex> hb(np * c), hx(np * c);
    check_cuda(cudaMemcpy(hb.data(), b, np * c * sizeof(Complex), cudaMemcpyDeviceToHost), "the projections");
    xb.download(hx.data(), hx.size());
    for (std::size_t j = 0; j < c; ++j)
        for (std::size_t a = 0; a < np; ++a) {
            const Complex u = hb[j * np + a], v = hx[j * np + a];
            fixed_ += weights[j] * (u.x * v.x + u.y * v.y);
        }
}

}  // namespace mdapy::dft
