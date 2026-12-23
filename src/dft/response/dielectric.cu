// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "dft/core/check.h"
#include "dft/response/anderson.h"
#include "dft/response/dielectric.h"
#include "dft/response/sternheimer.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>

namespace mdapy::dft {

namespace {

constexpr int kThreads = 256;
constexpr double kPi = 3.14159265358979323846264338327950288;

unsigned blocks(std::size_t work) { return static_cast<unsigned>((work + kThreads - 1) / kThreads); }

__global__ void sum_kernel(std::size_t n, const double* a, const double* b, double* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

// x = -i x
__global__ void times_minus_i(std::size_t n, Complex* x) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i < n) x[i] = make_cuDoubleComplex(x[i].y, -x[i].x);
}

}  // namespace

DielectricResult dielectric(const DielectricInput& in, const DielectricOptions& options) {
    if (!in.h || !in.pot || !in.ions || !in.psi) throw std::invalid_argument("the dielectric response needs its parts");
    Hamiltonian& h = *in.h;
    Potentials& pot = *in.pot;
    const std::size_t points = pot.points(), nk = in.kpoints.size(), ns = static_cast<std::size_t>(pot.spins());
    if (in.occupied.size() != ns) throw std::invalid_argument("the occupied bands of each spin");
    for (int v : in.occupied)
        if (v < 1 || v > in.bands) throw std::invalid_argument("occupied bands among those solved");
    if (in.psi->size() != ns * nk || in.weights.size() != nk || in.eigenvalues.size() != ns * nk * in.bands)
        throw std::invalid_argument("bands, weights and eigenvalues of every spin and k-point");
    const double f = ns == 1 ? 2.0 : 1.0, volume = pot.volume();
    Blas blas(h.kernels());
    DielectricResult result;
    auto own = [&](std::size_t s, std::size_t k) { return !in.mine || in.mine(s, k); };
    auto reduce = [&](double* x, std::size_t count) {
        if (in.sum && count > 0) in.sum(x, count);
    };
    // the potential of the bands of each spin, V_loc + V_Hxc,s of the density
    DeviceArray<double> hxc(ns * points), veff(ns * points);
    pot.compute(in.density, hxc.data());
    for (std::size_t s = 0; s < ns; ++s)
        sum_kernel<<<blocks(points), kThreads>>>(points, in.local, hxc.data() + s * points, veff.data() + s * points);
    check_cuda(cudaGetLastError(), "the effective potential");
    // the bands on a smooth grid of their own take the components of the
    // potentials on its sphere, the start of the dense one, and give their
    // densities back so
    Potentials* smooth = in.smooth;
    const std::size_t ng = pot.sphere().size(), ng_h = smooth ? smooth->sphere().size() : ng,
                      points_h = smooth ? smooth->points() : points;
    if (ng_h > ng) throw std::invalid_argument("the smooth sphere is the start of the dense one");
    DeviceArray<Complex> dense_g(ng);
    auto to_smooth = [&](const double* from, double* to, std::size_t count) {
        for (std::size_t i = 0; i < count; ++i) {
            pot.to_sphere(from + i * points, dense_g.data(), 1);
            smooth->from_sphere(dense_g.data(), to + i * points_h, 1);
        }
    };
    auto to_dense = [&](const double* from, double* to, std::size_t count) {
        for (std::size_t i = 0; i < count; ++i) {
            dense_g.zero();
            smooth->to_sphere(from + i * points_h, dense_g.data(), 1);
            pot.from_sphere(dense_g.data(), to + i * points, 1);
        }
    };
    DeviceArray<double> veff_s(smooth ? ns * points_h : 0);
    if (smooth) to_smooth(veff.data(), veff_s.data(), ns);
    const double* veff_h = smooth ? veff_s.data() : veff.data();
    // Ultrasoft and PAW: the strengths of the bands of each spin, D0 + int V Q
    // and the one-center ones
    const bool us = in.augmentation != nullptr, paw = static_cast<bool>(in.one_center);
    const std::size_t atoms = in.atoms.size(), pairs = us ? in.pair_offsets.back() : 0;
    if (paw && (!us || in.one_center_strengths.size() != ns))
        throw std::invalid_argument("PAW: the augmentation and the one-center strengths of each spin");
    const std::vector<int>& of = h.atom_blocks();
    std::unique_ptr<Augmentation> aug;
    std::vector<std::vector<double>> strengths(ns), becsum(ns, std::vector<double>(pairs, 0.0));
    DeviceArray<double> augmented(us ? points : 0);
    // the blocks of the packed pairs of every atom, added to those of from
    auto with_pairs = [&](std::vector<double> from, const std::vector<double>& packed) {
        std::size_t at = 0;
        for (std::size_t i = 0; i < atoms; ++i) {
            const std::size_t w = static_cast<std::size_t>(of[2 * i + 1]);
            std::size_t pair = in.pair_offsets[i];
            for (std::size_t a = 0; a < w; ++a)
                for (std::size_t b = a; b < w; ++b, ++pair) {
                    from[at + a * w + b] += packed[pair];
                    if (a != b) from[at + b * w + a] += packed[pair];
                }
            at += w * w;
        }
        return from;
    };
    // int V Q of a potential on the dense grid, with one-center strengths when given
    auto screened = [&](const std::vector<double>& from, const double* v, const double* centers) {
        pot.to_sphere(v, dense_g.data(), 1);
        std::vector<double> packed = aug->strengths(dense_g.data());
        for (std::size_t e = 0; e < pairs && centers != nullptr; ++e) packed[e] += centers[e];
        return with_pairs(from, packed);
    };
    if (us) {
        if (in.pair_offsets.size() != atoms + 1 || in.overlaps.size() != in.bare.size())
            throw std::invalid_argument("the pairs, strengths and overlaps of every atom");
        const std::vector<std::size_t> starts(in.pair_offsets.begin(), in.pair_offsets.end() - 1);
        aug = std::make_unique<Augmentation>(in.lattice, pot.sphere(), in.atoms, *in.augmentation, h.kernels(), starts,
                                             pairs);
        for (std::size_t s = 0; s < ns; ++s)
            strengths[s] = screened(in.bare, veff.data() + s * points, paw ? in.one_center_strengths[s].data() : nullptr);
        h.set_overlaps(in.overlaps);
        std::vector<double> dipoles;  // those of each atom for x, y and z, zero without augmentation
        for (std::size_t d = 0; d < 3; ++d)
            for (std::size_t i = 0; i < atoms; ++i) {
                const auto& sp = (*in.augmentation)[static_cast<std::size_t>(in.atoms[i].species)];
                const std::size_t w = static_cast<std::size_t>(of[2 * i + 1]), size = w * w;
                if (sp.pairs() <= 0) {
                    dipoles.insert(dipoles.end(), size, 0.0);
                    continue;
                }
                if (sp.dipoles.size() != 3 * size)
                    throw std::invalid_argument("the dipoles of the augmentation of each species");
                const auto first = sp.dipoles.begin() + static_cast<std::ptrdiff_t>(d * size);
                dipoles.insert(dipoles.end(), first, first + static_cast<std::ptrdiff_t>(size));
            }
        h.set_dipoles(dipoles);
    }
    auto use_spin = [&](std::size_t s) {
        h.set_potential(veff_h + s * points_h);
        if (us) h.set_strengths(strengths[s]);
    };
    const std::vector<double> none(static_cast<std::size_t>(in.bands), 0.0);
    // the derivatives of the forces that an overlap adds, (atoms, field, force)
    std::vector<double> overlap_forces(us ? 9 * atoms : 0, 0.0);
    auto add_forces = [&](int a, double scale, const std::vector<double>& forces) {
        for (std::size_t i = 0; i < atoms; ++i)
            for (std::size_t g = 0; g < 3; ++g)
                overlap_forces[9 * i + 3 * static_cast<std::size_t>(a) + g] += scale * forces[3 * i + g];
    };
    // alpha above the width of the occupied bands, as Quantum ESPRESSO's alpha_pv
    double low = in.eigenvalues[0], high = low;
    for (std::size_t s = 0; s < ns; ++s)
        for (std::size_t k = 0; k < nk; ++k) {
            const std::size_t row = (s * nk + k) * static_cast<std::size_t>(in.bands);
            low = std::min(low, in.eigenvalues[row]);
            high = std::max(high, in.eigenvalues[row + static_cast<std::size_t>(in.occupied[s] - 1)]);
        }
    const double alpha = std::max(2.0 * (high - low), 0.005);
    auto bands_of = [&](std::size_t s) {
        std::vector<int> out(3 * static_cast<std::size_t>(in.occupied[s]));
        for (std::size_t j = 0; j < out.size(); ++j) out[j] = static_cast<int>(j) % in.occupied[s];
        return out;
    };
    auto levels = [&](std::size_t s, std::size_t k) {
        const std::size_t row = (s * nk + k) * static_cast<std::size_t>(in.bands);
        return std::vector<double>(in.eigenvalues.begin() + static_cast<std::ptrdiff_t>(row),
                                   in.eigenvalues.begin() + static_cast<std::ptrdiff_t>(row + in.occupied[s]));
    };
    // -sum_v w_v Re <v|dS/dtau|y_v> of nv bands, at the k-point of h; the
    // strengths of h are the overlaps after it
    DeviceArray<Complex> spsi, moved, product;
    const Complex one = make_cuDoubleComplex(1.0, 0.0), zero = make_cuDoubleComplex(0.0, 0.0),
                  minus = make_cuDoubleComplex(-1.0, 0.0);
    auto add_overlap_forces = [&](const Complex* psi, const Complex* y, int nv, const std::vector<double>& weights,
                                  int a) {
        h.set_strengths(in.overlaps);
        const std::size_t size = h.plane_waves() * static_cast<std::size_t>(nv);
        moved.reserve(size);
        for (double sign : {1.0, -1.0}) {  // <v + y|dS|v + y> - <v - y|dS|v - y> = 4 Re <v|dS|y>
            std::vector<double> forces(3 * atoms, 0.0);
            combine(size, psi, sign, y, moved.data());
            h.nonlocal_forces(moved.data(), nv, weights.data(), forces, none.data());
            add_forces(a, 0.25 * sign, forces);
        }
    };
    // y = y0 - sum_w |w><w|z_v> of nv bands, y0 zero when beta is
    auto less_full = [&](const Complex* psi, const Complex* z, int nv, Complex beta, Complex* y) {
        const int n = static_cast<int>(h.plane_waves());
        product.reserve(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
        blas.gemm(Op::C, Op::N, nv, nv, n, one, psi, n, z, n, zero, product.data(), nv);
        blas.gemm(Op::N, Op::N, n, nv, nv, minus, psi, n, product.data(), nv, beta, y, n);
    };
    // S psi of the bands at the k-point of h, none without an overlap
    auto overlapped = [&](const Complex* psi, int nv) -> const Complex* {
        if (!us) return nullptr;
        spsi.reserve(h.plane_waves() * static_cast<std::size_t>(nv));
        h.apply_overlap(psi, spsi.data(), nv);
        return spsi.data();
    };
    // x^a = P_c r_a psi of each spin and k-point, (n, 3 occupied), a the
    // slowest; with an overlap b^a in its place
    std::vector<DeviceArray<Complex>> x(ns * nk), dpsi(ns * nk);
    DeviceArray<Complex> rhs, work;
    std::vector<double> wv;
    for (std::size_t s = 0; s < ns; ++s) {
        use_spin(s);
        const int nv = in.occupied[s], columns = 3 * nv;
        const std::vector<int> band_of = bands_of(s);
        for (std::size_t k = 0; k < nk; ++k) {
            if (!own(s, k)) continue;
            h.set_k(in.kpoints[k]);
            const std::size_t n = h.plane_waves(), size = n * static_cast<std::size_t>(columns),
                              block = n * static_cast<std::size_t>(nv);
            const Complex* psi = (*in.psi)[s * nk + k].data();
            rhs.reserve(size);
            const std::vector<double> e = levels(s, k);
            const Complex* spsi_k = overlapped(psi, nv);
            for (int a = 0; a < 3; ++a) h.apply_velocity(psi, rhs.data() + a * block, nv, a, e.data());
            times_minus_i<<<blocks(size), kThreads>>>(size, rhs.data());
            check_cuda(cudaGetLastError(), "the commutator");
            project_empty(blas, psi, n, nv, rhs.data(), columns, spsi_k);
            DeviceArray<Complex>& to = x[s * nk + k];
            to.resize(size);
            to.zero();
            const auto stats = solve_sternheimer(h, blas, psi, nv, e, band_of, rhs.data(), to.data(), columns,
                                                 alpha, 1e-11, 2000, spsi_k);
            result.solver_iterations += stats.iterations;
            if (stats.residual >= 1e-11) throw std::runtime_error("the bands of r psi did not converge");
            if (us) {
                wv.assign(static_cast<std::size_t>(nv), in.weights[k] * f);
                h.add_becsum(psi, nv, wv.data(), becsum[s]);
                // b = P_c^H (S x + C psi); the forces of x and of C, y = x -
                // sum_w |w><w|C psi>
                h.apply_overlap(to.data(), rhs.data(), columns);
                work.reserve(block);
                for (int a = 0; a < 3; ++a) {
                    Complex* xa = to.data() + a * block;
                    h.apply_dipole(psi, work.data(), nv, a);
                    combine(block, rhs.data() + a * block, 1.0, work.data(), rhs.data() + a * block);
                    less_full(psi, work.data(), nv, one, xa);
                    add_overlap_forces(psi, xa, nv, wv, a);
                    std::vector<double> forces(3 * atoms, 0.0);
                    h.add_dipole_forces(psi, nv, wv.data(), a, forces);
                    add_forces(a, 1.0, forces);
                }
                project_empty(blas, psi, n, nv, rhs.data(), columns, spsi_k);
                check_cuda(cudaMemcpy(to.data(), rhs.data(), size * sizeof(Complex), cudaMemcpyDeviceToDevice),
                           "cudaMemcpy");
                h.set_strengths(strengths[s]);
            }
            dpsi[s * nk + k].resize(size);
            dpsi[s * nk + k].zero();
        }
    }
    // the field, all three directions at once: dV and dn of direction b and
    // spin s at (b ns + s) points
    const std::size_t field = 3 * ns * points, field_h = 3 * ns * points_h;
    // of PAW, after the fields the change of the one-center strengths of each,
    // at (b ns + s) pairs
    const std::size_t centers = paw ? 3 * ns * pairs : 0;
    std::vector<double> v_in(field + centers, 0.0), v_out(field + centers);
    DeviceArray<double> dv(field), dn(field), dv_out(field), dv_s(smooth ? field_h : 0), dn_s(smooth ? field_h : 0);
    DeviceArray<double>&dv_h = smooth ? dv_s : dv, &dn_h = smooth ? dn_s : dn;
    if (us && in.sum)
        for (auto& b : becsum) reduce(b.data(), b.size());
    // of ultrasoft bands, the changes of the occupations of the projectors in
    // each field and spin, and of the strengths
    std::vector<std::vector<double>> dbecsum(us ? 3 * ns : 0), dstrengths(us ? 3 * ns : 0);
    const std::vector<double> nothing(in.bare.size(), 0.0);
    auto strengths_of = [&](const DeviceArray<double>& v, const std::vector<double>& mixed) {
        for (std::size_t j = 0; j < dstrengths.size(); ++j)
            dstrengths[j] = screened(nothing, v.data() + j * points, paw ? mixed.data() + field + j * pairs : nullptr);
    };
    // the change of the one-center strengths along dbecsum of each field, by
    // central differences of two steps: (8 [D(t) - D(-t)] - [D(2t) - D(-2t)]) / 12 t,
    // the largest occupation moved by 1e-3
    auto change_centers = [&](double* out) {
        std::vector<std::vector<double>> at_step(ns), d;
        for (std::size_t b = 0; b < 3; ++b) {
            double* to = out + b * ns * pairs;
            std::fill(to, to + ns * pairs, 0.0);
            double largest = 0.0;
            for (std::size_t s = 0; s < ns; ++s)
                for (double x : dbecsum[b * ns + s]) largest = std::max(largest, std::abs(x));
            if (largest == 0.0) continue;
            const double step = 1e-3 / largest;
            for (int part = 0; part < 4; ++part) {
                const double sign = part % 2 == 0 ? 1.0 : -1.0, by = (part < 2 ? step : 2.0 * step) * sign,
                             weight = (part < 2 ? 8.0 : -1.0) * sign / (12.0 * step);
                for (std::size_t s = 0; s < ns; ++s) {
                    at_step[s] = becsum[s];
                    for (std::size_t e = 0; e < pairs; ++e) at_step[s][e] += by * dbecsum[b * ns + s][e];
                }
                in.one_center(at_step, d);
                if (d.size() != ns || d[0].size() != pairs)
                    throw std::invalid_argument("the one-center strengths of each spin");
                for (std::size_t s = 0; s < ns; ++s)
                    for (std::size_t e = 0; e < pairs; ++e) to[s * pairs + e] += weight * d[s][e];
            }
        }
    };
    dv.zero();
    Anderson mixer(options.mixing, options.history);
    double threshold = 1e-2;
    auto at = [&](DeviceArray<double>& a, int b, std::size_t s) {
        return a.data() + (static_cast<std::size_t>(b) * ns + s) * points;
    };
    auto at_h = [&](DeviceArray<double>& a, int b, std::size_t s) {
        return a.data() + (static_cast<std::size_t>(b) * ns + s) * points_h;
    };
    // psi (n, nv) with the change of the potential of field b: its integrals
    // with the augmentation, the strengths of h those changes after it
    DeviceArray<Complex> projections;
    auto project_bands = [&](const Complex* psi, int nv) {
        projections.reserve(static_cast<std::size_t>(h.projectors()) * static_cast<std::size_t>(nv));
        h.project(psi, nv, projections.data());
    };
    auto add_changed_strengths = [&](int b, std::size_t s, int nv, Complex* out) {
        h.set_strengths(dstrengths[static_cast<std::size_t>(b) * ns + s]);
        h.add_nonlocal(projections.data(), nv, out);
    };
    for (int iteration = 1; iteration <= options.max_iterations; ++iteration) {
        dn_h.zero();
        if (smooth) to_smooth(dv.data(), dv_s.data(), 3 * ns);
        if (us) strengths_of(dv, v_in);
        for (auto& x : dbecsum) x.assign(pairs, 0.0);
        for (std::size_t s = 0; s < ns; ++s) {
            use_spin(s);
            const int nv = in.occupied[s], columns = 3 * nv;
            const std::vector<int> band_of = bands_of(s);
            wv.assign(static_cast<std::size_t>(nv), 0.0);
            for (std::size_t k = 0; k < nk; ++k) {
                if (!own(s, k)) continue;
                h.set_k(in.kpoints[k]);
                const std::size_t n = h.plane_waves(), size = n * static_cast<std::size_t>(columns),
                                  block = n * static_cast<std::size_t>(nv);
                const Complex* psi = (*in.psi)[s * nk + k].data();
                // -(x + P_c dV psi)
                rhs.reserve(size);
                rhs.zero();
                for (int b = 0; b < 3; ++b) h.add_potential(psi, rhs.data() + b * block, nv, at_h(dv_h, b, s));
                const Complex* spsi_k = overlapped(psi, nv);
                if (us) {
                    project_bands(psi, nv);
                    for (int b = 0; b < 3; ++b) add_changed_strengths(b, s, nv, rhs.data() + b * block);
                    h.set_strengths(strengths[s]);
                }
                project_empty(blas, psi, n, nv, rhs.data(), columns, spsi_k);
                combine(size, rhs.data(), 1.0, x[s * nk + k].data(), rhs.data());
                blas.scal(2 * size, -1.0, reinterpret_cast<double*>(rhs.data()));
                const auto stats = solve_sternheimer(h, blas, psi, nv, levels(s, k), band_of, rhs.data(),
                                                     dpsi[s * nk + k].data(), columns, alpha, threshold, 2000, spsi_k);
                result.solver_iterations += stats.iterations;
                // dn^b_s += (w f / 2) (|psi + dpsi|^2 - |psi - dpsi|^2), dbecsum alike
                work.reserve(block);
                for (int b = 0; b < 3; ++b) {
                    for (auto& w : wv) w = 0.5 * in.weights[k] * f;
                    combine(block, psi, 1.0, dpsi[s * nk + k].data() + b * block, work.data());
                    h.add_density(work.data(), nv, wv.data(), at_h(dn_h, b, s));
                    if (us) h.add_becsum(work.data(), nv, wv.data(), dbecsum[static_cast<std::size_t>(b) * ns + s]);
                    for (auto& w : wv) w = -w;
                    combine(block, psi, -1.0, dpsi[s * nk + k].data() + b * block, work.data());
                    h.add_density(work.data(), nv, wv.data(), at_h(dn_h, b, s));
                    if (us) h.add_becsum(work.data(), nv, wv.data(), dbecsum[static_cast<std::size_t>(b) * ns + s]);
                }
            }
        }
        if (in.sum) {  // the changes of the density of every pool
            std::vector<double> host(field_h);
            dn_h.download(host.data(), field_h);
            reduce(host.data(), field_h);
            dn_h.upload(host.data(), field_h);
            for (auto& x : dbecsum) reduce(x.data(), x.size());
        }
        if (smooth) to_dense(dn_s.data(), dn.data(), 3 * ns);
        for (std::size_t j = 0; j < dbecsum.size(); ++j) {  // the change of the augmentation
            dense_g.zero();
            aug->add_density(dbecsum[j], dense_g.data());
            pot.from_sphere(dense_g.data(), augmented.data(), 1);
            sum_kernel<<<blocks(points), kThreads>>>(points, augmented.data(), dn.data() + j * points,
                                                     dn.data() + j * points);
            check_cuda(cudaGetLastError(), "the change of the augmentation");
        }
        if (paw) change_centers(v_out.data() + field);
        // dV_Hxc of dn, the derivative of V_Hxc along it
        for (int b = 0; b < 3; ++b) pot.respond(in.density, at(dn, b, 0), at(dv_out, b, 0));
        dv_out.download(v_out.data(), field);
        auto change = [&](std::size_t from, std::size_t count) {  // root mean square
            double squares = 0.0;
            for (std::size_t i = from; i < from + count; ++i) squares += (v_out[i] - v_in[i]) * (v_out[i] - v_in[i]);
            return std::sqrt(squares / static_cast<double>(count));
        };
        result.residual = change(0, field);
        if (paw) {  // over the size of the strengths, as their central differences keep their digits
            double squares = 0.0;
            for (std::size_t i = field; i < field + centers; ++i) squares += v_out[i] * v_out[i];
            const double size = std::sqrt(squares / static_cast<double>(centers));
            result.residual = std::max(result.residual, change(field, centers) / std::max(1.0, size / 1e-3));
        }
        result.iterations = iteration;
        if (result.residual < options.tolerance) {
            result.converged = true;
            break;
        }
        // the bands to a tenth of the norm of the residual over its values, as
        // Quantum ESPRESSO's thresh = 0.1 sqrt(dr2)
        threshold = std::max(std::min(1e-2, 0.1 * result.residual / std::sqrt(static_cast<double>(field))), 1e-13);
        v_in = mixer.next(v_in, v_out);
        dv.upload(v_in.data(), field);
    }
    // epsilon_ab = delta_ab - (8 pi / Omega) sum_s sum_k w_k f sum_v Re <x^a|dpsi^b>
    std::vector<double> d;
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) {
            double sum = 0.0;
            for (std::size_t s = 0; s < ns; ++s) {
                const int nv = in.occupied[s];
                for (std::size_t k = 0; k < nk; ++k) {
                    if (!own(s, k)) continue;
                    const std::size_t block = x[s * nk + k].size() / 3;
                    column_dots(block / static_cast<std::size_t>(nv), nv, x[s * nk + k].data() + a * block,
                                dpsi[s * nk + k].data() + b * block, d);
                    double t = 0.0;
                    for (double v : d) t += v;
                    sum += in.weights[k] * f * t;
                }
            }
            result.epsilon[static_cast<std::size_t>(3 * a + b)] = sum;
        }
    reduce(result.epsilon.data(), 9);
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) {
            double& e = result.epsilon[static_cast<std::size_t>(3 * a + b)];
            e = (a == b ? 1.0 : 0.0) - 8.0 * kPi / volume * e;
        }
    // the derivatives of the forces: the local term of the change of the
    // whole density, the core term of dV_xc = dV_Hxc - dV_H averaged over the
    // spins (half the core charge is of each), the projectors of psi +- dpsi
    if (smooth) to_smooth(dv_out.data(), dv_s.data(), 3 * ns);
    if (us) strengths_of(dv_out, v_out);
    DeviceArray<double>& last_h = smooth ? dv_s : dv_out;
    result.force_derivatives.assign(atoms * 9, 0.0);
    DeviceArray<Complex> dn_g(ns * ng), dv_g(ns * ng), total_g(ng), xc_g(ng);
    std::vector<Complex> a_g(ns * ng), v_g(ns * ng);
    for (int a = 0; a < 3; ++a) {
        pot.to_sphere(at(dn, a, 0), dn_g.data(), static_cast<int>(ns));
        pot.to_sphere(at(dv_out, a, 0), dv_g.data(), static_cast<int>(ns));
        dn_g.download(a_g.data(), a_g.size());
        dv_g.download(v_g.data(), v_g.size());
        for (std::size_t g = 0; g < ng; ++g) {
            Complex n_g = a_g[g], v = v_g[g];
            if (ns == 2) {
                n_g = make_cuDoubleComplex(n_g.x + a_g[ng + g].x, n_g.y + a_g[ng + g].y);
                v = make_cuDoubleComplex(0.5 * (v.x + v_g[ng + g].x), 0.5 * (v.y + v_g[ng + g].y));
            }
            const double g2 = 2.0 * pot.sphere().kinetic[g];
            if (g2 > 0.0) {
                const double c = 4.0 * kPi / g2;
                v = make_cuDoubleComplex(v.x - c * n_g.x, v.y - c * n_g.y);
            }
            a_g[g] = n_g;
            v_g[g] = v;
        }
        total_g.upload(a_g.data(), ng);
        xc_g.upload(v_g.data(), ng);
        std::vector<double> forces = in.ions->forces(total_g.data(), xc_g.data());
        std::vector<double> up(atoms * 3, 0.0), down(atoms * 3, 0.0);
        for (std::size_t s = 0; s < ns; ++s) {
            const int nv = in.occupied[s];
            wv.assign(static_cast<std::size_t>(nv), 0.0);
            if (us) {
                // the augmentation moved: -int V d_g Q of dbecsum, -int dV d_g Q of becsum
                const std::size_t j = static_cast<std::size_t>(a) * ns + s;
                pot.to_sphere(veff.data() + s * points, dense_g.data(), 1);
                std::vector<double> moving = aug->forces(dense_g.data(), dbecsum[j]);
                const std::vector<double> fixed = aug->forces(dv_g.data() + s * ng, becsum[s]);
                for (std::size_t i = 0; i < forces.size(); ++i) forces[i] += moving[i] + fixed[i];
            }
            for (std::size_t k = 0; k < nk; ++k) {
                if (!own(s, k)) continue;
                h.set_k(in.kpoints[k]);
                const std::size_t n = h.plane_waves(), block = n * static_cast<std::size_t>(nv);
                const std::vector<double> e = levels(s, k);
                if (us) h.set_strengths(strengths[s]);
                const Complex* psi = (*in.psi)[s * nk + k].data();
                for (auto& w : wv) w = in.weights[k] * f;
                work.reserve(block);
                combine(block, psi, 1.0, dpsi[s * nk + k].data() + a * block, work.data());
                h.nonlocal_forces(work.data(), nv, wv.data(), up, e.data());
                combine(block, psi, -1.0, dpsi[s * nk + k].data() + a * block, work.data());
                h.nonlocal_forces(work.data(), nv, wv.data(), down, e.data());
                if (!us) continue;
                // the projectors moved in the change of the strengths, and
                // sum_w <v|dS|w><w|dV + dD|v>
                rhs.reserve(block);
                rhs.zero();
                h.add_potential(psi, rhs.data(), nv, at_h(last_h, a, s));
                project_bands(psi, nv);
                add_changed_strengths(a, s, nv, rhs.data());
                std::vector<double> held(3 * atoms, 0.0);
                h.nonlocal_forces(psi, nv, wv.data(), held, none.data());
                add_forces(a, 1.0, held);
                less_full(psi, rhs.data(), nv, zero, work.data());
                add_overlap_forces(psi, work.data(), nv, wv, a);
            }
        }
        reduce(up.data(), up.size());
        reduce(down.data(), down.size());
        for (std::size_t i = 0; i < atoms; ++i)
            for (int g = 0; g < 3; ++g) {
                const std::size_t j = 3 * i + static_cast<std::size_t>(g);
                result.force_derivatives[9 * i + 3 * static_cast<std::size_t>(a) + static_cast<std::size_t>(g)] =
                    forces[j] + 0.5 * (up[j] - down[j]);
            }
    }
    reduce(overlap_forces.data(), overlap_forces.size());
    for (std::size_t i = 0; i < overlap_forces.size(); ++i) result.force_derivatives[i] += overlap_forces[i];
    return result;
}

}  // namespace mdapy::dft
