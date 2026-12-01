// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "dft/core/check.h"
#include "dft/response/dielectric.h"
#include "dft/response/sternheimer.h"

#include <algorithm>
#include <cmath>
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

// out = a + s b
__global__ void axpy_kernel(std::size_t n, const double* a, double s, const double* b, double* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i < n) out[i] = a[i] + s * b[i];
}

// out = (a - b) / h
__global__ void difference_kernel(std::size_t n, const double* a, const double* b, double h, double* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i < n) out[i] = (a[i] - b[i]) / h;
}

// x = -i x
__global__ void times_minus_i(std::size_t n, Complex* x) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i < n) x[i] = make_cuDoubleComplex(x[i].y, -x[i].x);
}

// Anderson's mixing of a vector x with its image F(x): the next input from
// the residuals f = F(x) - x of the last steps, x + beta f less the
// combination of the differences of x + beta f that best cancels f.
class Anderson {
public:
    Anderson(double beta, int history) : beta_(beta), history_(history) {}
    std::vector<double> next(const std::vector<double>& x, const std::vector<double>& fx) {
        const std::size_t n = x.size();
        std::vector<double> f(n);
        for (std::size_t i = 0; i < n; ++i) f[i] = fx[i] - x[i];
        if (!last_x_.empty()) {
            std::vector<double> dx(n), df(n);
            for (std::size_t i = 0; i < n; ++i) {
                dx[i] = x[i] - last_x_[i];
                df[i] = f[i] - last_f_[i];
            }
            dxs_.push_back(std::move(dx));
            dfs_.push_back(std::move(df));
            if (static_cast<int>(dxs_.size()) > history_) {
                dxs_.erase(dxs_.begin());
                dfs_.erase(dfs_.begin());
            }
        }
        last_x_ = x;
        last_f_ = f;
        const std::size_t m = dxs_.size();
        std::vector<double> gamma(m, 0.0);
        if (m > 0) {  // (df^T df) gamma = df^T f, by elimination with pivots
            std::vector<double> a(m * m), b(m);
            for (std::size_t i = 0; i < m; ++i) {
                for (std::size_t j = 0; j <= i; ++j) {
                    double s = 0.0;
                    for (std::size_t k = 0; k < n; ++k) s += dfs_[i][k] * dfs_[j][k];
                    a[i * m + j] = a[j * m + i] = s;
                }
                double s = 0.0;
                for (std::size_t k = 0; k < n; ++k) s += dfs_[i][k] * f[k];
                b[i] = s;
            }
            for (std::size_t i = 0; i < m; ++i) a[i * m + i] *= 1.0 + 1e-12;
            gamma = solve(a, b, m);
        }
        std::vector<double> out(n);
        for (std::size_t k = 0; k < n; ++k) {
            double v = x[k] + beta_ * f[k];
            for (std::size_t i = 0; i < m; ++i) v -= gamma[i] * (dxs_[i][k] + beta_ * dfs_[i][k]);
            out[k] = v;
        }
        return out;
    }

private:
    static std::vector<double> solve(std::vector<double> a, std::vector<double> b, std::size_t m) {
        for (std::size_t c = 0; c < m; ++c) {
            std::size_t p = c;
            for (std::size_t r = c + 1; r < m; ++r)
                if (std::fabs(a[r * m + c]) > std::fabs(a[p * m + c])) p = r;
            if (std::fabs(a[p * m + c]) < 1e-300) return std::vector<double>(m, 0.0);
            if (p != c) {
                for (std::size_t j = 0; j < m; ++j) std::swap(a[c * m + j], a[p * m + j]);
                std::swap(b[c], b[p]);
            }
            for (std::size_t r = c + 1; r < m; ++r) {
                const double q = a[r * m + c] / a[c * m + c];
                for (std::size_t j = c; j < m; ++j) a[r * m + j] -= q * a[c * m + j];
                b[r] -= q * b[c];
            }
        }
        std::vector<double> x(m);
        for (std::size_t c = m; c-- > 0;) {
            double s = b[c];
            for (std::size_t j = c + 1; j < m; ++j) s -= a[c * m + j] * x[j];
            x[c] = s / a[c * m + c];
        }
        return x;
    }
    double beta_;
    int history_;
    std::vector<double> last_x_, last_f_;
    std::vector<std::vector<double>> dxs_, dfs_;
};

}  // namespace

DielectricResult dielectric(const DielectricInput& in, const DielectricOptions& options) {
    if (!in.h || !in.pot || !in.ions || !in.psi) throw std::invalid_argument("the dielectric response needs its parts");
    Hamiltonian& h = *in.h;
    Potentials& pot = *in.pot;
    const std::size_t points = pot.points(), nk = in.kpoints.size();
    const int nv = in.occupied, columns = 3 * nv;
    if (nv < 1 || nv > in.bands) throw std::invalid_argument("occupied bands among those solved");
    if (pot.spins() != 1) throw std::invalid_argument("the dielectric response without spin, for now");
    if (in.psi->size() != nk || in.weights.size() != nk || in.eigenvalues.size() != nk * in.bands)
        throw std::invalid_argument("bands, weights and eigenvalues of every k-point");
    const double f = 2.0, volume = pot.volume();
    Blas blas(h.kernels());
    DielectricResult result;
    // the potential of the bands, V_loc + V_Hxc of the density
    DeviceArray<double> hxc(points), veff(points);
    pot.compute(in.density, hxc.data());
    sum_kernel<<<blocks(points), kThreads>>>(points, in.local, hxc.data(), veff.data());
    check_cuda(cudaGetLastError(), "the effective potential");
    h.set_potential(veff.data());
    // alpha above the width of the occupied bands, as Quantum ESPRESSO's alpha_pv
    double low = in.eigenvalues[0], high = in.eigenvalues[static_cast<std::size_t>(nv - 1)];
    for (std::size_t k = 0; k < nk; ++k) {
        low = std::min(low, in.eigenvalues[k * in.bands]);
        high = std::max(high, in.eigenvalues[k * in.bands + static_cast<std::size_t>(nv - 1)]);
    }
    const double alpha = std::max(2.0 * (high - low), 0.005);
    std::vector<int> band_of(static_cast<std::size_t>(columns));
    for (int j = 0; j < columns; ++j) band_of[static_cast<std::size_t>(j)] = j % nv;
    auto levels = [&](std::size_t k) {
        return std::vector<double>(in.eigenvalues.begin() + static_cast<std::ptrdiff_t>(k * in.bands),
                                   in.eigenvalues.begin() + static_cast<std::ptrdiff_t>(k * in.bands + nv));
    };
    // x^a = P_c r_a psi of each k-point, (n, 3 occupied), a the slowest
    std::vector<DeviceArray<Complex>> x(nk), dpsi(nk);
    DeviceArray<Complex> rhs, work;
    for (std::size_t k = 0; k < nk; ++k) {
        h.set_k(in.kpoints[k]);
        const std::size_t n = h.plane_waves(), size = n * static_cast<std::size_t>(columns),
                          block = n * static_cast<std::size_t>(nv);
        const Complex* psi = (*in.psi)[k].data();
        rhs.reserve(size);
        for (int a = 0; a < 3; ++a) h.apply_velocity(psi, rhs.data() + a * block, nv, a);
        times_minus_i<<<blocks(size), kThreads>>>(size, rhs.data());
        check_cuda(cudaGetLastError(), "the commutator");
        project_empty(blas, psi, n, nv, rhs.data(), columns);
        x[k].resize(size);
        x[k].zero();
        const auto stats = solve_sternheimer(h, blas, psi, nv, levels(k), band_of, rhs.data(), x[k].data(), columns,
                                             alpha, 1e-11, 2000);
        result.solver_iterations += stats.iterations;
        if (stats.residual >= 1e-11) throw std::runtime_error("the bands of r psi did not converge");
        dpsi[k].resize(size);
        dpsi[k].zero();
    }
    // the field, all three directions at once
    std::vector<double> v_in(3 * points, 0.0), v_out(3 * points), host(points), density(points);
    DeviceArray<double> dv(3 * points), dn(3 * points), dv_out(3 * points), shifted(points), plus(points),
        minus(points);
    dv.zero();
    check_cuda(cudaMemcpy(density.data(), in.density, points * sizeof(double), cudaMemcpyDeviceToHost),
               "the density");
    double largest = 0.0;
    for (double v : density) largest = std::max(largest, std::fabs(v));
    Anderson mixer(options.mixing, options.history);
    double threshold = 1e-2;
    std::vector<double> wv(static_cast<std::size_t>(nv));
    for (int iteration = 1; iteration <= options.max_iterations; ++iteration) {
        dn.zero();
        for (std::size_t k = 0; k < nk; ++k) {
            h.set_k(in.kpoints[k]);
            const std::size_t n = h.plane_waves(), size = n * static_cast<std::size_t>(columns),
                              block = n * static_cast<std::size_t>(nv);
            const Complex* psi = (*in.psi)[k].data();
            // -(x + P_c dV psi)
            rhs.reserve(size);
            rhs.zero();
            for (int b = 0; b < 3; ++b)
                h.add_potential(psi, rhs.data() + b * block, nv, dv.data() + static_cast<std::size_t>(b) * points);
            project_empty(blas, psi, n, nv, rhs.data(), columns);
            combine(size, rhs.data(), 1.0, x[k].data(), rhs.data());
            blas.scal(static_cast<int>(2 * size), -1.0, reinterpret_cast<double*>(rhs.data()));
            const auto stats = solve_sternheimer(h, blas, psi, nv, levels(k), band_of, rhs.data(), dpsi[k].data(),
                                                 columns, alpha, threshold, 2000);
            result.solver_iterations += stats.iterations;
            // dn^b += (w f / 2) (|psi + dpsi|^2 - |psi - dpsi|^2)
            work.reserve(block);
            for (int b = 0; b < 3; ++b) {
                double* out = dn.data() + static_cast<std::size_t>(b) * points;
                for (auto& w : wv) w = 0.5 * in.weights[k] * f;
                combine(block, psi, 1.0, dpsi[k].data() + b * block, work.data());
                h.add_density(work.data(), nv, wv.data(), out);
                for (auto& w : wv) w = -w;
                combine(block, psi, -1.0, dpsi[k].data() + b * block, work.data());
                h.add_density(work.data(), nv, wv.data(), out);
            }
        }
        // dV_Hxc of dn: the central difference of V_Hxc about the density
        for (int b = 0; b < 3; ++b) {
            const double* change = dn.data() + static_cast<std::size_t>(b) * points;
            check_cuda(cudaMemcpy(host.data(), change, points * sizeof(double), cudaMemcpyDeviceToHost),
                       "the change of the density");
            double most = 0.0;
            for (double v : host) most = std::max(most, std::fabs(v));
            double* out = dv_out.data() + static_cast<std::size_t>(b) * points;
            if (most == 0.0) {
                check_cuda(cudaMemset(out, 0, points * sizeof(double)), "a zero response");
                continue;
            }
            const double step = 1e-4 * largest / most;
            axpy_kernel<<<blocks(points), kThreads>>>(points, in.density, step, change, shifted.data());
            pot.compute(shifted.data(), plus.data());
            axpy_kernel<<<blocks(points), kThreads>>>(points, in.density, -step, change, shifted.data());
            pot.compute(shifted.data(), minus.data());
            difference_kernel<<<blocks(points), kThreads>>>(points, plus.data(), minus.data(), 2.0 * step, out);
            check_cuda(cudaGetLastError(), "the kernel of exchange and correlation");
        }
        dv_out.download(v_out.data(), v_out.size());
        double squares = 0.0;
        for (std::size_t i = 0; i < v_out.size(); ++i) squares += (v_out[i] - v_in[i]) * (v_out[i] - v_in[i]);
        result.residual = std::sqrt(squares / static_cast<double>(v_out.size()));
        result.iterations = iteration;
        if (result.residual < options.tolerance) {
            result.converged = true;
            break;
        }
        threshold = std::max(std::min(1e-2, 0.1 * result.residual), 1e-13);
        v_in = mixer.next(v_in, v_out);
        dv.upload(v_in.data(), v_in.size());
    }
    // epsilon_ab = delta_ab - (8 pi / Omega) sum_k w_k f sum_v Re <x^a|dpsi^b>
    std::vector<double> d;
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) {
            double s = 0.0;
            for (std::size_t k = 0; k < nk; ++k) {
                const std::size_t block = x[k].size() / 3;
                column_dots(block / static_cast<std::size_t>(nv), nv, x[k].data() + a * block,
                            dpsi[k].data() + b * block, d);
                double t = 0.0;
                for (double v : d) t += v;
                s += in.weights[k] * f * t;
            }
            result.epsilon[static_cast<std::size_t>(3 * a + b)] = (a == b ? 1.0 : 0.0) - 8.0 * kPi / volume * s;
        }
    // the derivatives of the forces: the local and core terms of dn and of
    // dV_xc = dV_Hxc - dV_H, the projectors of psi +- dpsi
    const std::size_t ng = pot.sphere().size(), atoms = static_cast<std::size_t>(in.atoms);
    result.force_derivatives.assign(atoms * 9, 0.0);
    DeviceArray<Complex> dn_g(ng), dv_g(ng);
    std::vector<Complex> a_g(ng), v_g(ng);
    for (int a = 0; a < 3; ++a) {
        pot.to_sphere(dn.data() + static_cast<std::size_t>(a) * points, dn_g.data(), 1);
        pot.to_sphere(dv_out.data() + static_cast<std::size_t>(a) * points, dv_g.data(), 1);
        dn_g.download(a_g.data(), ng);
        dv_g.download(v_g.data(), ng);
        for (std::size_t g = 0; g < ng; ++g) {
            const double g2 = 2.0 * pot.sphere().kinetic[g];
            if (g2 > 0.0) {
                const double c = 4.0 * kPi / g2;
                v_g[g] = make_cuDoubleComplex(v_g[g].x - c * a_g[g].x, v_g[g].y - c * a_g[g].y);
            }
        }
        dv_g.upload(v_g.data(), ng);
        std::vector<double> forces = in.ions->forces(dn_g.data(), dv_g.data());
        std::vector<double> up(atoms * 3, 0.0), down(atoms * 3, 0.0);
        for (std::size_t k = 0; k < nk; ++k) {
            h.set_k(in.kpoints[k]);
            const std::size_t n = h.plane_waves(), block = n * static_cast<std::size_t>(nv);
            const Complex* psi = (*in.psi)[k].data();
            for (auto& w : wv) w = in.weights[k] * f;
            work.reserve(block);
            combine(block, psi, 1.0, dpsi[k].data() + a * block, work.data());
            h.nonlocal_forces(work.data(), nv, wv.data(), up);
            combine(block, psi, -1.0, dpsi[k].data() + a * block, work.data());
            h.nonlocal_forces(work.data(), nv, wv.data(), down);
        }
        for (std::size_t i = 0; i < atoms; ++i)
            for (int g = 0; g < 3; ++g) {
                const std::size_t j = 3 * i + static_cast<std::size_t>(g);
                result.force_derivatives[9 * i + 3 * static_cast<std::size_t>(a) + static_cast<std::size_t>(g)] =
                    forces[j] + 0.5 * (up[j] - down[j]);
            }
    }
    return result;
}

}  // namespace mdapy::dft
