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
    // x^a = P_c r_a psi of each spin and k-point, (n, 3 occupied), a the slowest
    std::vector<DeviceArray<Complex>> x(ns * nk), dpsi(ns * nk);
    DeviceArray<Complex> rhs, work;
    for (std::size_t s = 0; s < ns; ++s) {
        h.set_potential(veff.data() + s * points);
        const int nv = in.occupied[s], columns = 3 * nv;
        const std::vector<int> band_of = bands_of(s);
        for (std::size_t k = 0; k < nk; ++k) {
            if (!own(s, k)) continue;
            h.set_k(in.kpoints[k]);
            const std::size_t n = h.plane_waves(), size = n * static_cast<std::size_t>(columns),
                              block = n * static_cast<std::size_t>(nv);
            const Complex* psi = (*in.psi)[s * nk + k].data();
            rhs.reserve(size);
            for (int a = 0; a < 3; ++a) h.apply_velocity(psi, rhs.data() + a * block, nv, a);
            times_minus_i<<<blocks(size), kThreads>>>(size, rhs.data());
            check_cuda(cudaGetLastError(), "the commutator");
            project_empty(blas, psi, n, nv, rhs.data(), columns);
            DeviceArray<Complex>& to = x[s * nk + k];
            to.resize(size);
            to.zero();
            const auto stats = solve_sternheimer(h, blas, psi, nv, levels(s, k), band_of, rhs.data(), to.data(),
                                                 columns, alpha, 1e-11, 2000);
            result.solver_iterations += stats.iterations;
            if (stats.residual >= 1e-11) throw std::runtime_error("the bands of r psi did not converge");
            dpsi[s * nk + k].resize(size);
            dpsi[s * nk + k].zero();
        }
    }
    // the field, all three directions at once: dV and dn of direction b and
    // spin s at (b ns + s) points
    const std::size_t field = 3 * ns * points;
    std::vector<double> v_in(field, 0.0), v_out(field);
    DeviceArray<double> dv(field), dn(field), dv_out(field);
    dv.zero();
    Anderson mixer(options.mixing, options.history);
    double threshold = 1e-2;
    std::vector<double> wv;
    auto at = [&](DeviceArray<double>& a, int b, std::size_t s) {
        return a.data() + (static_cast<std::size_t>(b) * ns + s) * points;
    };
    for (int iteration = 1; iteration <= options.max_iterations; ++iteration) {
        dn.zero();
        for (std::size_t s = 0; s < ns; ++s) {
            h.set_potential(veff.data() + s * points);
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
                for (int b = 0; b < 3; ++b) h.add_potential(psi, rhs.data() + b * block, nv, at(dv, b, s));
                project_empty(blas, psi, n, nv, rhs.data(), columns);
                combine(size, rhs.data(), 1.0, x[s * nk + k].data(), rhs.data());
                blas.scal(static_cast<int>(2 * size), -1.0, reinterpret_cast<double*>(rhs.data()));
                const auto stats = solve_sternheimer(h, blas, psi, nv, levels(s, k), band_of, rhs.data(),
                                                     dpsi[s * nk + k].data(), columns, alpha, threshold, 2000);
                result.solver_iterations += stats.iterations;
                // dn^b_s += (w f / 2) (|psi + dpsi|^2 - |psi - dpsi|^2)
                work.reserve(block);
                for (int b = 0; b < 3; ++b) {
                    for (auto& w : wv) w = 0.5 * in.weights[k] * f;
                    combine(block, psi, 1.0, dpsi[s * nk + k].data() + b * block, work.data());
                    h.add_density(work.data(), nv, wv.data(), at(dn, b, s));
                    for (auto& w : wv) w = -w;
                    combine(block, psi, -1.0, dpsi[s * nk + k].data() + b * block, work.data());
                    h.add_density(work.data(), nv, wv.data(), at(dn, b, s));
                }
            }
        }
        if (in.sum) {  // the changes of the density of every pool
            std::vector<double> host(field);
            dn.download(host.data(), field);
            reduce(host.data(), field);
            dn.upload(host.data(), field);
        }
        // dV_Hxc of dn, the derivative of V_Hxc along it
        for (int b = 0; b < 3; ++b) pot.respond(in.density, at(dn, b, 0), at(dv_out, b, 0));
        dv_out.download(v_out.data(), v_out.size());
        double squares = 0.0;
        for (std::size_t i = 0; i < v_out.size(); ++i) squares += (v_out[i] - v_in[i]) * (v_out[i] - v_in[i]);
        result.residual = std::sqrt(squares / static_cast<double>(v_out.size()));
        result.iterations = iteration;
        if (result.residual < options.tolerance) {
            result.converged = true;
            break;
        }
        // the bands to a tenth of the norm of the residual over its values, as
        // Quantum ESPRESSO's thresh = 0.1 sqrt(dr2)
        threshold = std::max(std::min(1e-2, 0.1 * result.residual / std::sqrt(static_cast<double>(field))), 1e-13);
        v_in = mixer.next(v_in, v_out);
        dv.upload(v_in.data(), v_in.size());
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
    const std::size_t ng = pot.sphere().size(), atoms = static_cast<std::size_t>(in.atoms);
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
            for (std::size_t k = 0; k < nk; ++k) {
                if (!own(s, k)) continue;
                h.set_k(in.kpoints[k]);
                const std::size_t n = h.plane_waves(), block = n * static_cast<std::size_t>(nv);
                const Complex* psi = (*in.psi)[s * nk + k].data();
                for (auto& w : wv) w = in.weights[k] * f;
                work.reserve(block);
                combine(block, psi, 1.0, dpsi[s * nk + k].data() + a * block, work.data());
                h.nonlocal_forces(work.data(), nv, wv.data(), up);
                combine(block, psi, -1.0, dpsi[s * nk + k].data() + a * block, work.data());
                h.nonlocal_forces(work.data(), nv, wv.data(), down);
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
    return result;
}

}  // namespace mdapy::dft
