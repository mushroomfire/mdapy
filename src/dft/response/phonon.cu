// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "dft/core/check.h"
#include "dft/core/profile.h"
#include "dft/response/anderson.h"
#include "dft/response/phonon.h"
#include "dft/response/sternheimer.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace mdapy::dft {

namespace {

constexpr int kThreads = 256;
constexpr double kPi = 3.14159265358979323846264338327950288;

unsigned blocks(std::size_t work) { return static_cast<unsigned>((work + kThreads - 1) / kThreads); }

__global__ void add_real_kernel(std::size_t n, const double* a, const double* b, double* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

// what the kernel of a displacement takes of the cell, the wave vector and
// the atom
struct Displaced {
    double b[9];    // the reciprocal vectors, rows
    double q[3];    // fractions of them
    double tau[3];  // fractions of the cell vectors
};

// out(G) = -i (q+G)_d f(G) exp(-i (q+G).tau) on the sphere of Miller indices
__global__ void displacement_kernel(std::size_t n, const int* miller, Displaced c, int d, const double* factors,
                                    Complex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    double x = 0.0, phase = 0.0;
    for (int j = 0; j < 3; ++j) {
        const double m = c.q[j] + miller[3 * i + j];
        x += m * c.b[3 * j + d];
        phase += m * c.tau[j];
    }
    phase *= -2.0 * kPi;
    const double f = x * factors[i];
    // -i f (cos + i sin) = f sin - i f cos
    out[i] = make_cuDoubleComplex(f * ::sin(phase), -f * ::cos(phase));
}

// y += s x
__global__ void axpy_complex(std::size_t n, Complex s, const Complex* x, Complex* y) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    y[i] = make_cuDoubleComplex(y[i].x + s.x * x[i].x - s.y * x[i].y, y[i].y + s.x * x[i].y + s.y * x[i].x);
}

// x_j = c_j x_j of count columns of n
__global__ void scale_columns(std::size_t n, int count, const double* c, Complex* x) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n * static_cast<std::size_t>(count)) return;
    const double s = c[i / n];
    x[i] = make_cuDoubleComplex(s * x[i].x, s * x[i].y);
}

void launched(const char* what) { check_cuda(cudaGetLastError(), what); }

}  // namespace

PhononResult phonon(const PhononInput& in, const PhononOptions& options) {
    if (!in.h || !in.hk || !in.pot || !in.psi) throw std::invalid_argument("the response to displacements needs its parts");
    Hamiltonian& h = *in.h;
    Potentials& pot = *in.pot;
    if (pot.spins() != 1) throw std::invalid_argument("the response to displacements is without spin, for now");
    const bool at_gamma = in.q[0] == 0.0 && in.q[1] == 0.0 && in.q[2] == 0.0;
    Hamiltonian& hk = at_gamma ? h : *in.hk;
    if (!at_gamma && in.hk == in.h) throw std::invalid_argument("a second Hamiltonian for the bands of k");
    const std::size_t points = pot.points(), ng = pot.sphere().size(), atoms = in.atoms.size(), modes = 3 * atoms;
    const std::size_t all = in.kpoints.size(), nk = at_gamma ? all : all / 2;
    const std::size_t bands = static_cast<std::size_t>(in.bands);
    const int tight = in.tight > 0 ? std::min(in.tight, in.bands) : in.bands;
    if (nk == 0 || (!at_gamma && all != 2 * nk) || in.weights.size() < nk || in.psi->size() != all ||
        in.eigenvalues.size() != all * bands)
        throw std::invalid_argument("the bands and eigenvalues of every k and k+q, and the weights of the k");
    const std::size_t species = in.local_factors.size() / std::max<std::size_t>(ng, 1);
    const bool has_core = !in.core_factors.empty();
    if (in.local_factors.size() != species * ng || in.local_q.size() != species * ng ||
        (has_core && (in.core_factors.size() != species * ng || in.core_q.size() != species * ng)))
        throw std::invalid_argument("the form factors of each species at |G| and at |q+G|");
    auto partner = [&](std::size_t k) { return at_gamma ? k : nk + k; };
    const double volume = pot.volume();
    const Vec3 q = in.lattice.cartesian(in.q, Int3{0, 0, 0});
    Blas blas(h.kernels());
    PhononResult result;
    const Complex one = make_cuDoubleComplex(1.0, 0.0), zero = make_cuDoubleComplex(0.0, 0.0);

    // the potential of the bands, and the state of the kernel of exchange and
    // correlation at the density
    DeviceArray<double> hxc(points), veff(points);
    pot.compute(in.density, hxc.data());
    add_real_kernel<<<blocks(points), kThreads>>>(points, in.local, hxc.data(), veff.data());
    launched("the effective potential");
    h.set_potential(veff.data());

    // the bands that hold electrons at each k-point, their occupations f and
    // the smeared delta at the Fermi level over sigma
    const bool smeared = in.smearing != Smearing::Fixed && in.sigma > 0.0;
    std::vector<int> held(all, 0);
    double low = in.eigenvalues[0], high = low;
    for (double e : in.eigenvalues) low = std::min(low, e);
    if (smeared) {
        // as Quantum ESPRESSO's setup_nbnd_occ: the bands below the level
        // where the smeared occupation falls under 7e-5
        const double small = 6.9626525973374e-5;
        double reach = std::sqrt(-std::log(std::sqrt(kPi) * small));
        if (in.smearing == Smearing::FermiDirac) {
            const double fac = 1.0 / std::sqrt(small);
            reach = 2.0 * std::log(0.5 * (fac + std::sqrt(fac * fac - 4.0)));
        }
        high = in.fermi + reach * in.sigma;
        for (std::size_t k = 0; k < all; ++k) {
            for (std::size_t b = 0; b < bands; ++b)
                if (in.eigenvalues[k * bands + b] < high) held[k] = static_cast<int>(b) + 1;
            if (held[k] == in.bands || held[k] > tight)
                throw std::runtime_error("the response to displacements needs more bands: the highest holds electrons");
        }
    } else {
        if (in.occupations.size() != all * bands) throw std::invalid_argument("the occupations of every k-point");
        int full = 0;
        for (std::size_t b = 0; b < bands; ++b)
            if (in.occupations[b] > 0.5) ++full;
        if (full == 0) throw std::invalid_argument("the response to displacements needs full bands");
        if (full > tight) throw std::runtime_error("the response to displacements needs more bands: the highest holds electrons");
        for (std::size_t k = 0; k < all; ++k) {
            // the weights of the k + q are zero: their occupations those of the bands in order
            for (std::size_t b = 0; b < bands && k < nk; ++b)
                if (std::abs(in.occupations[k * bands + b] - (static_cast<int>(b) < full ? 1.0 : 0.0)) > 1e-8)
                    throw std::invalid_argument(
                        "fixed occupations with every band full or empty at every k-point, or a smearing");
            held[k] = full;
            high = std::max(high, in.eigenvalues[k * bands + static_cast<std::size_t>(full - 1)]);
        }
        // the equations of the bands of k at k + q need the empty bands there
        // above the full ones of k
        if (static_cast<std::size_t>(full) < bands)
            for (std::size_t k = 0; k < nk; ++k)
                if (in.eigenvalues[partner(k) * bands + static_cast<std::size_t>(full)] <=
                    in.eigenvalues[k * bands + static_cast<std::size_t>(full - 1)])
                    throw std::invalid_argument("fixed occupations need the empty bands of k + q above the full "
                                                "bands of k: a metal takes a smearing");
    }
    auto occupation = [&](std::size_t k, std::size_t b) {
        if (!smeared) return static_cast<int>(b) < held[k] ? 1.0 : 0.0;
        return smeared_occupation(in.smearing, (in.eigenvalues[k * bands + b] - in.fermi) / in.sigma);
    };
    auto delta = [&](std::size_t k, std::size_t b) {
        if (!smeared) return 0.0;
        return smeared_delta(in.smearing, (in.eigenvalues[k * bands + b] - in.fermi) / in.sigma) / in.sigma;
    };
    // alpha above the width of the bands that hold electrons, as Quantum ESPRESSO's alpha_pv
    const double alpha = std::max(smeared ? high - low : 2.0 * (high - low), 0.005);

    // the perturbations of V_loc and of the core charge on the grid, the
    // periodic parts
    const Sphere& sphere = pot.sphere();
    DeviceArray<int> miller_d;
    DeviceArray<std::int64_t> box_d;
    {
        std::vector<int> miller(3 * ng);
        for (std::size_t g = 0; g < ng; ++g)
            for (int j = 0; j < 3; ++j) miller[3 * g + static_cast<std::size_t>(j)] = sphere.miller[g][static_cast<std::size_t>(j)];
        miller_d.upload(miller.data(), miller.size());
        box_d.upload(sphere.box.data(), ng);
    }
    DeviceArray<Complex> sphere_work(ng), box_work(points);
    auto displacements = [&](const std::vector<double>& factors, DeviceArray<Complex>& out) {
        DeviceArray<double> factors_d;
        factors_d.upload(factors.data(), factors.size());
        out.resize(modes * points);
        for (std::size_t i = 0; i < atoms; ++i) {
            Displaced c{};
            for (int a = 0; a < 3; ++a) {
                for (int j = 0; j < 3; ++j) c.b[3 * a + j] = in.lattice.b[static_cast<std::size_t>(a)][static_cast<std::size_t>(j)];
                c.q[a] = in.q[static_cast<std::size_t>(a)];
                c.tau[a] = in.atoms[i].position[static_cast<std::size_t>(a)];
            }
            const double* f = factors_d.data() + static_cast<std::size_t>(in.atoms[i].species) * ng;
            for (int d = 0; d < 3; ++d) {
                displacement_kernel<<<blocks(ng), kThreads>>>(ng, miller_d.data(), c, d, f, sphere_work.data());
                launched("the perturbation of a displacement");
                Complex* to = out.data() + (3 * i + static_cast<std::size_t>(d)) * points;
                scatter(sphere_work.data(), ng, box_d.data(), nullptr, 1, to, points);
                pot.fft().to_real(to, 1);
            }
        }
    };
    DeviceArray<Complex> dvloc, dcore;
    displacements(in.local_q, dvloc);
    if (has_core) displacements(in.core_q, dcore);

    // with a smearing at q = 0, the local density of states at the Fermi
    // level and its integral, of both spins
    const bool shift = smeared && at_gamma;
    std::vector<double> ldos;
    double dos = 0.0;
    std::vector<double> wv;
    if (shift) {
        DeviceArray<double> ldos_d(points);
        ldos_d.zero();
        for (std::size_t k = 0; k < nk; ++k) {
            h.set_k(in.kpoints[k]);
            wv.assign(static_cast<std::size_t>(held[k]), 0.0);
            for (std::size_t b = 0; b < wv.size(); ++b) {
                wv[b] = 2.0 * in.weights[k] * delta(k, b);
                dos += wv[b];
            }
            h.add_density((*in.psi)[k].data(), held[k], wv.data(), ldos_d.data());
        }
        ldos.resize(points);
        ldos_d.download(ldos.data(), points);
    }

    // of the k-point set in hk and of k + q in h: out (plane waves of k+q,
    // count held) = (dV_loc^p + dV_nl^p) psi of the perturbations first to
    // first + count
    const int np = h.projectors();
    DeviceArray<Complex> proj_d, scratch, shifted, masked_d;
    std::vector<Complex> proj, masked;
    auto bare = [&](std::size_t k, std::size_t first, std::size_t count, Complex* out) {
        MDAPY_SPAN("phonon_bare");
        const int nv = held[k];
        const std::size_t nq = h.plane_waves(), n = hk.plane_waves(), v = static_cast<std::size_t>(nv);
        const Complex* psi = (*in.psi)[k].data();
        check_cuda(cudaMemset(out, 0, nq * count * v * sizeof(Complex)), "cudaMemset");
        h.add_potentials_from(hk, psi, nv, dvloc.data() + first * points, static_cast<int>(count), out);
        if (np == 0) return;
        // <beta|psi> and <beta|(k+G)_d psi> of the bands of k
        const std::size_t rows = static_cast<std::size_t>(np), block = rows * v;
        proj_d.reserve(4 * block);
        scratch.reserve(std::max(n, nq) * v);
        hk.project(psi, nv, proj_d.data());
        for (int d = 0; d < 3; ++d) {
            hk.times_wave_vector(psi, scratch.data(), nv, d);
            hk.project(scratch.data(), nv, proj_d.data() + static_cast<std::size_t>(1 + d) * block);
        }
        proj.resize(4 * block);
        proj_d.download(proj.data(), proj.size());
        const std::vector<int>& of = h.atom_blocks();
        // -i (k+q+G)_a beta D <beta|psi> of the projectors of the atom
        const std::size_t atom0 = first / 3, atom1 = (first + count - 1) / 3;
        masked.assign(rows * (atom1 - atom0 + 1) * v, zero);
        for (std::size_t i = atom0; i <= atom1; ++i)
            for (std::size_t b = 0; b < v; ++b)
                for (int j = of[2 * i]; j < of[2 * i] + of[2 * i + 1]; ++j)
                    masked[((i - atom0) * v + b) * rows + static_cast<std::size_t>(j)] =
                        proj[b * rows + static_cast<std::size_t>(j)];
        masked_d.assign(masked.data(), masked.size());
        shifted.reserve(nq * (atom1 - atom0 + 1) * v);
        check_cuda(cudaMemset(shifted.data(), 0, nq * (atom1 - atom0 + 1) * v * sizeof(Complex)), "cudaMemset");
        h.add_nonlocal(masked_d.data(), static_cast<int>((atom1 - atom0 + 1) * v), shifted.data());
        for (std::size_t p = first; p < first + count; ++p) {
            h.times_wave_vector(shifted.data() + (p / 3 - atom0) * v * nq, scratch.data(), nv, static_cast<int>(p % 3));
            axpy_complex<<<blocks(nq * v), kThreads>>>(nq * v, make_cuDoubleComplex(0.0, -1.0), scratch.data(),
                                                       out + (p - first) * v * nq);
            launched("the derivative of the projectors");
        }
        // beta D <d beta|psi>, <d beta|psi> = i <beta|(k+G)_a psi>
        masked.assign(rows * count * v, zero);
        for (std::size_t p = first; p < first + count; ++p) {
            const std::size_t i = p / 3, a = p % 3;
            for (std::size_t b = 0; b < v; ++b)
                for (int j = of[2 * i]; j < of[2 * i] + of[2 * i + 1]; ++j) {
                    const Complex x = proj[(1 + a) * block + b * rows + static_cast<std::size_t>(j)];
                    masked[((p - first) * v + b) * rows + static_cast<std::size_t>(j)] = make_cuDoubleComplex(-x.y, x.x);
                }
        }
        masked_d.assign(masked.data(), masked.size());
        h.add_nonlocal(masked_d.data(), static_cast<int>(count * v), out);
    };

    // the kinetic energies of the bands of k, for the preconditioner
    std::vector<std::vector<double>> kinetic(nk);
    for (std::size_t k = 0; k < nk; ++k) {
        hk.set_k(in.kpoints[k]);
        kinetic_energies(hk, (*in.psi)[k].data(), held[k], kinetic[k]);
    }

    std::vector<Complex> matrix(modes * modes, zero);  // D(p, p')
    const std::size_t batch = options.batch > 0 ? std::min<std::size_t>(static_cast<std::size_t>(options.batch), modes) : modes;
    std::vector<DeviceArray<Complex>> dvbare(nk), dpsi(nk);
    DeviceArray<Complex> rhs, overlaps, product;
    DeviceArray<double> factors_d;
    std::vector<Complex> host;
    std::vector<double> shifts, scales, factors;
    result.converged = true;
    for (std::size_t first = 0; first < modes; first += batch) {
        const std::size_t count = std::min(batch, modes - first), field = count * points;
        const int periods = static_cast<int>(count);
        for (std::size_t k = 0; k < nk; ++k) {
            hk.set_k(in.kpoints[k]);
            h.set_k(in.kpoints[partner(k)]);
            const std::size_t size = h.plane_waves() * count * static_cast<std::size_t>(held[k]);
            dvbare[k].resize(size);
            bare(k, first, count, dvbare[k].data());
            dpsi[k].resize(size);
            dpsi[k].zero();
        }
        // the potential of each perturbation, mixed on its own: they are
        // independent linear problems
        std::vector<std::vector<double>> v_in(count, std::vector<double>(2 * points, 0.0));
        std::vector<double> v_out(2 * points);
        DeviceArray<Complex> dv(field), dn(field), dv_out(field);
        std::vector<Complex> shifts_fermi(count, zero);
        dv.zero();
        std::vector<Anderson> mixers(count, Anderson(options.mixing, options.history));
        double threshold = 1e-2, residual = 0.0;
        bool converged = false;
        int iteration = 1;
        for (; iteration <= options.max_iterations; ++iteration) {
            dn.zero();
            for (std::size_t k = 0; k < nk; ++k) {
                MDAPY_SPANS(parts);
                MDAPY_SPAN_NEXT(parts, "phonon_set_k");
                const std::size_t kq = partner(k);
                hk.set_k(in.kpoints[k]);
                h.set_k(in.kpoints[kq]);
                const int nv = held[k], nvq = held[kq];
                const std::size_t nq = h.plane_waves(), v = static_cast<std::size_t>(nv), columns = count * v,
                                  size = nq * columns;
                const Complex* psi = (*in.psi)[k].data();
                const Complex* psi_q = (*in.psi)[kq].data();
                const int nn = static_cast<int>(nq), cols = static_cast<int>(columns);
                // (dV^p + dV_Hxc^p) psi
                MDAPY_SPAN_NEXT(parts, "phonon_rhs");
                rhs.reserve(size);
                check_cuda(cudaMemcpy(rhs.data(), dvbare[k].data(), size * sizeof(Complex), cudaMemcpyDeviceToDevice),
                           "cudaMemcpy");
                if (iteration > 1) h.add_potentials_from(hk, psi, nv, dv.data(), periods, rhs.data());
                if (smeared) {
                    // -(f_v - sum_m b_vm |psi_m><psi_m|) of every converged band m of k + q
                    const int nb = tight;
                    const std::size_t most = static_cast<std::size_t>(nb);
                    overlaps.reserve(most * columns);
                    blas.gemm(Op::C, Op::N, nb, cols, nn, one, psi_q, nn, rhs.data(), nn, zero, overlaps.data(), nb);
                    host.resize(most * columns);
                    overlaps.download(host.data(), host.size());
                    factors.resize(columns);
                    for (std::size_t b = 0; b < v; ++b) {
                        const double e = in.eigenvalues[k * bands + b], f = occupation(k, b), d0 = delta(k, b);
                        for (std::size_t m = 0; m < most; ++m) {
                            const double em = in.eigenvalues[kq * bands + m], fm = occupation(kq, m), de = em - e;
                            const double theta = 0.5 * std::erfc(-de / in.sigma);
                            double w = f * (1.0 - theta) + fm * theta;
                            if (static_cast<int>(m) < nvq)
                                w += std::abs(de) > 1e-5 ? alpha * theta * (fm - f) / de : -alpha * theta * d0;
                            for (std::size_t p = 0; p < count; ++p) {
                                Complex& x = host[(p * v + b) * most + m];
                                x = make_cuDoubleComplex(w * x.x, w * x.y);
                            }
                        }
                        for (std::size_t p = 0; p < count; ++p) factors[p * v + b] = -f;
                    }
                    overlaps.assign(host.data(), host.size());
                    factors_d.assign(factors.data(), factors.size());
                    scale_columns<<<blocks(size), kThreads>>>(nq, cols, factors_d.data(), rhs.data());
                    launched("the occupations of the perturbed bands");
                    blas.gemm(Op::N, Op::N, nn, cols, nb, one, psi_q, nn, overlaps.data(), nb, one, rhs.data(), nn);
                } else {
                    project_empty(blas, psi_q, nq, nvq, rhs.data(), cols);
                    blas.scal(static_cast<int>(2 * size), -1.0, reinterpret_cast<double*>(rhs.data()));
                }
                MDAPY_SPAN_NEXT(parts, "phonon_solve");
                shifts.resize(columns);
                scales.resize(columns);
                for (std::size_t j = 0; j < columns; ++j) {
                    shifts[j] = -in.eigenvalues[k * bands + j % v];
                    scales[j] = 1.35 * kinetic[k][j % v];
                }
                const auto stats = solve_sternheimer(h, blas, psi_q, nvq, shifts, scales, rhs.data(), dpsi[k].data(),
                                                     cols, alpha, threshold, 2000);
                result.solver_iterations += stats.iterations;
                MDAPY_SPAN_NEXT(parts, "phonon_density");
                wv.assign(v, 4.0 * in.weights[k]);
                h.add_transition_densities(hk, psi, dpsi[k].data(), nv, periods, wv.data(), dn.data());
            }
            if (shift) {  // the shift of the Fermi level that keeps the electrons
                host.resize(field);
                dn.download(host.data(), field);
                for (std::size_t p = 0; p < count; ++p) {
                    Complex mean = zero;
                    for (std::size_t i = 0; i < points; ++i) {
                        mean.x += host[p * points + i].x;
                        mean.y += host[p * points + i].y;
                    }
                    const double scale = std::abs(dos) > 1e-18 ? -volume / (static_cast<double>(points) * dos) : 0.0;
                    const Complex s = make_cuDoubleComplex(scale * mean.x, scale * mean.y);
                    shifts_fermi[p] = s;
                    for (std::size_t i = 0; i < points; ++i) {
                        host[p * points + i].x += s.x * ldos[i];
                        host[p * points + i].y += s.y * ldos[i];
                    }
                }
                dn.upload(host.data(), field);
            }
            {
                MDAPY_SPAN("phonon_respond");
                for (std::size_t p = 0; p < count; ++p)
                    pot.respond_q(in.density, q, dn.data() + p * points,
                                  has_core ? dcore.data() + (first + p) * points : nullptr,
                                  dv_out.data() + p * points, nullptr, true);
            }
            MDAPY_SPAN("phonon_mix");
            // the largest residual of a perturbation, the root mean square
            // of the change of its potential on the grid
            residual = 0.0;
            for (std::size_t p = 0; p < count; ++p) {
                check_cuda(cudaMemcpy(v_out.data(), dv_out.data() + p * points, points * sizeof(Complex),
                                      cudaMemcpyDeviceToHost),
                           "cudaMemcpy from the GPU");
                double squares = 0.0;
                for (std::size_t i = 0; i < v_out.size(); ++i)
                    squares += (v_out[i] - v_in[p][i]) * (v_out[i] - v_in[p][i]);
                residual = std::max(residual, std::sqrt(squares / static_cast<double>(points)));
                v_in[p] = mixers[p].next(v_in[p], v_out);
                check_cuda(cudaMemcpy(dv.data() + p * points, v_in[p].data(), points * sizeof(Complex),
                                      cudaMemcpyHostToDevice),
                           "cudaMemcpy to the GPU");
            }
            if (first == 0) result.residuals.push_back(residual);
            if (residual < options.tolerance) {
                converged = true;
                break;
            }
            // the bands to a share of the residual of the potential: an error
            // of that norm in them changes the potential by about as much
            threshold = std::max(std::min(1e-2, options.solver * residual), 1e-13);
        }
        result.iterations = std::max(result.iterations, std::min(iteration, options.max_iterations));
        result.residual = std::max(result.residual, residual);
        result.converged = result.converged && converged;
        // the core charge: int conj(K_xc[dn^p + dn_c^p]) dn_c^p'
        if (has_core) {
            for (std::size_t p = 0; p < count; ++p)
                pot.respond_q(in.density, q, dn.data() + p * points, dcore.data() + (first + p) * points,
                              dv_out.data() + p * points, dv.data() + p * points, true);
            product.reserve(count * modes);
            blas.gemm(Op::C, Op::N, periods, static_cast<int>(modes), static_cast<int>(points), one, dv.data(),
                      static_cast<int>(points), dcore.data(), static_cast<int>(points), zero, product.data(), periods);
            host.resize(count * modes);
            product.download(host.data(), host.size());
            const double dvol = volume / static_cast<double>(points);
            for (std::size_t p = 0; p < count; ++p)
                for (std::size_t c = 0; c < modes; ++c) {
                    matrix[(first + p) * modes + c].x += dvol * host[c * count + p].x;
                    matrix[(first + p) * modes + c].y += dvol * host[c * count + p].y;
                }
        }
        // the changes of the bands with the bare perturbations of every p'
        for (std::size_t k = 0; k < nk; ++k) {
            hk.set_k(in.kpoints[k]);
            h.set_k(in.kpoints[partner(k)]);
            const int nv = held[k];
            const std::size_t nq = h.plane_waves(), v = static_cast<std::size_t>(nv);
            if (shift)  // the bands follow the Fermi level
                for (std::size_t p = 0; p < count; ++p)
                    for (std::size_t b = 0; b < v; ++b) {
                        const double half = 0.5 * delta(k, b);
                        axpy_complex<<<blocks(nq), kThreads>>>(
                            nq, make_cuDoubleComplex(half * shifts_fermi[p].x, half * shifts_fermi[p].y),
                            (*in.psi)[k].data() + b * nq, dpsi[k].data() + (p * v + b) * nq);
                        launched("the shift of the Fermi level");
                    }
            rhs.reserve(nq * batch * v);
            for (std::size_t other = 0; other < modes; other += batch) {
                const std::size_t width = std::min(batch, modes - other);
                bare(k, other, width, rhs.data());
                product.reserve(count * v * width * v);
                blas.gemm(Op::C, Op::N, static_cast<int>(count * v), static_cast<int>(width * v), static_cast<int>(nq),
                          one, dpsi[k].data(), static_cast<int>(nq), rhs.data(), static_cast<int>(nq), zero,
                          product.data(), static_cast<int>(count * v));
                host.resize(count * v * width * v);
                product.download(host.data(), host.size());
                for (std::size_t p = 0; p < count; ++p)
                    for (std::size_t c = 0; c < width; ++c) {
                        Complex sum = zero;
                        for (std::size_t b = 0; b < v; ++b) {
                            const Complex x = host[(c * v + b) * count * v + p * v + b];
                            sum.x += x.x;
                            sum.y += x.y;
                        }
                        matrix[(first + p) * modes + other + c].x += 4.0 * in.weights[k] * sum.x;
                        matrix[(first + p) * modes + other + c].y += 4.0 * in.weights[k] * sum.y;
                    }
            }
        }
    }
    dvbare.clear();
    dpsi.clear();

    // the second derivatives of V_loc and of the core charge at the density
    // and at V_xc, of each atom: -Omega sum_G G_a G_b Re[f_s(G) exp(-i G.tau)
    // conj(x(G))]
    {
        DeviceArray<Complex> rho_g(ng), hxc_g(ng);
        pot.to_sphere(in.density, rho_g.data(), 1);
        pot.to_sphere(hxc.data(), hxc_g.data(), 1);
        std::vector<Complex> rho(ng), vxc(ng);
        rho_g.download(rho.data(), ng);
        hxc_g.download(vxc.data(), ng);
        std::vector<Vec3> g(ng);
        for (std::size_t i = 0; i < ng; ++i) {
            g[i] = in.lattice.cartesian(Vec3{0.0, 0.0, 0.0}, sphere.miller[i]);
            const double g2 = g[i][0] * g[i][0] + g[i][1] * g[i][1] + g[i][2] * g[i][2];
            if (g2 > 1e-12) {  // V_xc = V_Hxc - V_H
                vxc[i].x -= 4.0 * kPi / g2 * rho[i].x;
                vxc[i].y -= 4.0 * kPi / g2 * rho[i].y;
            }
        }
        for (std::size_t a = 0; a < atoms; ++a) {
            const std::size_t s = static_cast<std::size_t>(in.atoms[a].species);
            double second[9] = {};
            for (std::size_t i = 0; i < ng; ++i) {
                double phase = 0.0;
                for (std::size_t j = 0; j < 3; ++j) phase += sphere.miller[i][j] * in.atoms[a].position[j];
                phase *= -2.0 * kPi;
                const double c = std::cos(phase), sn = std::sin(phase);
                // Re[exp(i phase) conj(x)] = cos Re x + sin Im x
                double t = in.local_factors[s * ng + i] * (c * rho[i].x + sn * rho[i].y);
                if (has_core) t += in.core_factors[s * ng + i] * (c * vxc[i].x + sn * vxc[i].y);
                for (std::size_t x = 0; x < 3; ++x)
                    for (std::size_t y = 0; y < 3; ++y) second[3 * x + y] -= volume * g[i][x] * g[i][y] * t;
            }
            for (std::size_t x = 0; x < 3; ++x)
                for (std::size_t y = 0; y < 3; ++y) matrix[(3 * a + x) * modes + 3 * a + y].x += second[3 * x + y];
        }
    }
    // the second derivatives of the projectors: of each atom, sum_k w_k 2 sum_v
    // f_v 2 Re sum_jl D_jl [conj(<beta_j|K_a psi>) <beta_l|K_b psi> -
    // conj(<beta_j|K_a K_b psi>) <beta_l|psi>], K = k + G
    if (np > 0) {
        const std::vector<int>& of = h.atom_blocks();
        const int pairs[6][2] = {{0, 0}, {1, 1}, {2, 2}, {1, 2}, {0, 2}, {0, 1}};
        const std::size_t rows = static_cast<std::size_t>(np);
        DeviceArray<Complex> twice;
        std::vector<Complex> dp;
        for (std::size_t k = 0; k < nk; ++k) {
            hk.set_k(in.kpoints[k]);
            const int nv = held[k];
            const std::size_t n = hk.plane_waves(), v = static_cast<std::size_t>(nv), block = rows * v;
            const Complex* psi = (*in.psi)[k].data();
            // <beta|psi>, <beta|K_d psi>, <beta|K_a K_b psi>, then D <beta|psi>, D <beta|K_d psi>
            proj_d.reserve(14 * block);
            scratch.reserve(n * v);
            twice.reserve(n * v);
            hk.project(psi, nv, proj_d.data());
            for (int d = 0; d < 3; ++d) {
                hk.times_wave_vector(psi, scratch.data(), nv, d);
                hk.project(scratch.data(), nv, proj_d.data() + static_cast<std::size_t>(1 + d) * block);
            }
            for (int c = 0; c < 6; ++c) {
                hk.times_wave_vector(psi, scratch.data(), nv, pairs[c][0]);
                hk.times_wave_vector(scratch.data(), twice.data(), nv, pairs[c][1]);
                hk.project(twice.data(), nv, proj_d.data() + static_cast<std::size_t>(4 + c) * block);
            }
            hk.apply_strengths(proj_d.data(), 4 * nv, proj_d.data() + 10 * block);
            proj.resize(14 * block);
            proj_d.download(proj.data(), proj.size());
            const Complex* p0 = proj.data();
            const Complex* d0 = proj.data() + 10 * block;
            for (std::size_t a = 0; a < atoms; ++a)
                for (int c = 0; c < 6; ++c) {
                    const std::size_t x = static_cast<std::size_t>(pairs[c][0]), y = static_cast<std::size_t>(pairs[c][1]);
                    double sum = 0.0;
                    for (std::size_t b = 0; b < v; ++b) {
                        const double w = 2.0 * in.weights[k] * occupation(k, b);
                        for (int j = of[2 * a]; j < of[2 * a] + of[2 * a + 1]; ++j) {
                            const std::size_t e = b * rows + static_cast<std::size_t>(j);
                            const Complex px = p0[(1 + x) * block + e], dy = d0[(1 + y) * block + e],
                                          pxy = p0[static_cast<std::size_t>(4 + c) * block + e], d = d0[e];
                            sum += w * 2.0 * ((px.x * dy.x + px.y * dy.y) - (pxy.x * d.x + pxy.y * d.y));
                        }
                    }
                    matrix[(3 * a + x) * modes + 3 * a + y].x += sum;
                    if (x != y) matrix[(3 * a + y) * modes + 3 * a + x].x += sum;
                }
        }
    }
    result.dynamical.resize(2 * modes * modes);
    for (std::size_t i = 0; i < modes * modes; ++i) {
        result.dynamical[2 * i] = matrix[i].x;
        result.dynamical[2 * i + 1] = matrix[i].y;
    }
    return result;
}

}  // namespace mdapy::dft
