// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.

#include "dft/core/check.h"
#include "dft/core/profile.h"
#include "dft/response/anderson.h"
#include "dft/response/phonon.h"
#include "dft/response/sternheimer.h"
#include "dft/scf/augmentation.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace mdapy::dft {

namespace {

constexpr int kThreads = 256;
constexpr double kPi = 3.14159265358979323846264338327950288;
// plane waves times columns times projectors and bands of a k-point below
// which its equations do not fill the GPU, and several k-points are solved
// in one launch: measured on an RTX A2000, a wave vector of silicon (4e4) in
// 0.37 s for 0.57 s and of 3C-SiC (2e5) in 0.57 s for 0.76 s, of wurtzite
// silicon (1.3e6) in 1.6 s for 1.4 s and of wurtzite SiC (3e6) in 2.2 s for
// 1.7 s, where the matrix products of one k-point are the faster
constexpr std::size_t kSmallProblem = 500000;

unsigned blocks(std::size_t work) { return static_cast<unsigned>((work + kThreads - 1) / kThreads); }

__global__ void add_real_kernel(std::size_t n, const double* a, const double* b, double* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

__global__ void real_part_kernel(std::size_t n, Complex* a) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i < n) a[i].y = 0.0;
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

// y_j += c_j x_j of count columns of n
__global__ void axpy_columns(std::size_t n, int count, const double* c, const Complex* x, Complex* y) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n * static_cast<std::size_t>(count)) return;
    const double s = c[i / n];
    y[i] = make_cuDoubleComplex(y[i].x + s * x[i].x, y[i].y + s * x[i].y);
}

// what the kernel of the operations takes of the wave vector
struct Wave {
    double q[3];  // fractions of the reciprocal vectors
};

// The changes of the density of the displacements of some atoms made whole
// by the operations (PhononSymmetry), on the components kept: in and out are
// (fields, points) spectra in the boxes of the grid, three fields an atom
// (components 3), or one function that the operations keep (components 1,
// one atom). Of the kept component g and the atom t,
//   out^(t a)(g) = scale sum_S phase_S,t exp(-2 pi i (m_g + q).w_S) sum_b
//                  C_S,ab in^(s b)(maps_S(g)), s = sources(S, t),
// conjugated with time reversal; turns holds C (9), w (3) and the reversal.
__global__ void symmetrize_kernel(std::size_t n, int atoms, int operations, int components, std::size_t points,
                                  const std::int64_t* targets, const int* miller, const std::int64_t* maps,
                                  const double* turns, const int* sources, const double* phases, Wave wave,
                                  double scale, const Complex* in, Complex* out) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n * static_cast<std::size_t>(atoms)) return;
    const std::size_t g = i % n, t = i / n;
    double re[3] = {0.0, 0.0, 0.0}, im[3] = {0.0, 0.0, 0.0};
    for (int s = 0; s < operations; ++s) {
        const std::int64_t from = maps[static_cast<std::size_t>(s) * n + g];
        if (from < 0) continue;
        const double* turn = turns + 13 * s;
        double angle = 0.0;
        for (int j = 0; j < 3; ++j) angle += (miller[3 * g + j] + wave.q[j]) * turn[9 + j];
        angle *= -2.0 * kPi;
        double pr = ::cos(angle), pi = ::sin(angle);
        std::size_t source = 0;
        if (components == 3) {
            const std::size_t at = (static_cast<std::size_t>(s) * atoms + t);
            source = static_cast<std::size_t>(sources[at]);
            const double ar = phases[2 * at], ai = phases[2 * at + 1];
            const double xr = pr * ar - pi * ai, xi = pr * ai + pi * ar;
            pr = xr;
            pi = xi;
        }
        const double sign = turn[12] != 0.0 ? -1.0 : 1.0;
        double fr[3], fi[3];
        for (int b = 0; b < components; ++b) {
            const Complex f = in[(components * source + b) * points + static_cast<std::size_t>(from)];
            fr[b] = f.x;
            fi[b] = sign * f.y;
        }
        for (int a = 0; a < components; ++a) {
            double vr = fr[a], vi = fi[a];
            if (components == 3) {
                vr = turn[3 * a] * fr[0] + turn[3 * a + 1] * fr[1] + turn[3 * a + 2] * fr[2];
                vi = turn[3 * a] * fi[0] + turn[3 * a + 1] * fi[1] + turn[3 * a + 2] * fi[2];
            }
            re[a] += pr * vr - pi * vi;
            im[a] += pr * vi + pi * vr;
        }
    }
    for (int a = 0; a < components; ++a)
        out[(components * t + a) * points + static_cast<std::size_t>(targets[g])] =
            make_cuDoubleComplex(scale * re[a], scale * im[a]);
}

void launched(const char* what) { check_cuda(cudaGetLastError(), what); }

}  // namespace

PhononResult phonon(const PhononInput& in, const PhononOptions& options) {
    if (!in.h || !in.hk || !in.pot || !in.psi) throw std::invalid_argument("the response to displacements needs its parts");
    Hamiltonian& h = *in.h;
    Potentials& pot = *in.pot;
    // one spin or two: the bands, eigenvalues and occupations of each spin in
    // turn, every state of a spin holding f_max electrons at most
    const std::size_t spins = static_cast<std::size_t>(pot.spins());
    const double f_max = 2.0 / static_cast<double>(spins);
    const bool at_gamma = in.q[0] == 0.0 && in.q[1] == 0.0 && in.q[2] == 0.0;
    Hamiltonian& hk = at_gamma ? h : *in.hk;
    if (!at_gamma && in.hk == in.h) throw std::invalid_argument("a second Hamiltonian for the bands of k");
    const std::size_t points = pot.points(), ng = pot.sphere().size(), atoms = in.atoms.size(), modes = 3 * atoms;
    const std::size_t all = in.kpoints.size(), nk = at_gamma ? all : all / 2;
    const std::size_t bands = static_cast<std::size_t>(in.bands);
    // the perturbations solved: the displacements of the atoms asked for
    std::vector<std::size_t> wanted;
    if (in.solve.empty())
        for (std::size_t p = 0; p < modes; ++p) wanted.push_back(p);
    for (std::size_t i = 0; i < in.solve.size(); ++i) {
        const int a = in.solve[i];
        if (a < 0 || static_cast<std::size_t>(a) >= atoms || (i > 0 && a <= in.solve[i - 1]))
            throw std::invalid_argument("the atoms displaced are atoms of the cell in rising order");
        for (std::size_t d = 0; d < 3; ++d) wanted.push_back(3 * static_cast<std::size_t>(a) + d);
    }
    const std::size_t solved = wanted.size();
    const PhononSymmetry& sym = in.symmetry;
    const std::size_t ops = static_cast<std::size_t>(std::max(sym.operations, 0)), kept = sym.targets.size();
    if (ops > 0 && (sym.miller.size() != 3 * kept || sym.maps.size() != ops * kept || sym.turns.size() != 13 * ops ||
                    sym.sources.size() != ops * atoms || sym.phases.size() != 2 * ops * atoms))
        throw std::invalid_argument("the operations of the response: their maps, turns, atoms and phases");
    if (in.time_reversal && (!at_gamma || ops > 0 || !in.screened.empty()))
        throw std::invalid_argument("the k-points with their opposites: of the response at q = 0, without operations");
    const std::size_t spheres = in.sphere_offsets.empty() ? 0 : in.sphere_offsets.size() - 1;
    if (spheres > 0) {
        bool right = spins == 2 && in.sphere_weights.size() == in.sphere_points.size() && in.sphere_offsets.front() == 0 &&
                     in.sphere_offsets.back() == static_cast<std::int64_t>(in.sphere_points.size());
        for (std::size_t i = 0; i < spheres; ++i) right = right && in.sphere_offsets[i] <= in.sphere_offsets[i + 1];
        for (std::int64_t at : in.sphere_points) right = right && at >= 0 && at < static_cast<std::int64_t>(points);
        if (!right) throw std::invalid_argument("the spheres of the moments: two spins, points of the grid and their weights");
    }
    const int tight = in.tight > 0 ? std::min(in.tight, in.bands) : in.bands;
    const bool elements = !in.screened.empty();
    if (elements && (in.screened.size() != 2 * modes * spins * points || solved != modes || in.augmentation || in.smooth))
        throw std::invalid_argument("the elements of the electron-phonon coupling take the change of the potential of "
                                    "every displacement on the grid, and norm-conserving pseudopotentials");
    if (options.keep && solved != modes)
        throw std::invalid_argument("the changes of the potential are kept of every displacement");
    if (nk == 0 || (!at_gamma && all != 2 * nk) || in.weights.size() < nk || in.psi->size() != spins * all ||
        in.eigenvalues.size() != spins * all * bands)
        throw std::invalid_argument("the bands and eigenvalues of every k and k+q, and the weights of the k");
    const std::size_t species = in.local_factors.size() / std::max<std::size_t>(ng, 1);
    const bool has_core = !in.core_factors.empty();
    // The fields of q hold the components of |q + G| within the cutoff, those
    // that the density of the repeated cell has: cut at |G| instead, a field
    // of q = -q modulo a reciprocal vector would not be real
    const Sphere sphere = at_gamma ? pot.sphere() : wave_sphere(in.lattice, in.q, in.density_cutoff, in.grid);
    const std::size_t nw = sphere.size();
    // of this call alone, however it ends: the next respond_q is of another q
    struct SphereOfWave {
        Potentials& potentials;
        ~SphereOfWave() { potentials.set_wave(nullptr); }
    } of_this_call{pot};
    pot.set_wave(at_gamma ? nullptr : &sphere);
    if (in.local_factors.size() != species * ng || in.local_q.size() != species * nw ||
        (has_core && (in.core_factors.size() != species * ng || in.core_q.size() != species * nw)))
        throw std::invalid_argument("the form factors of each species at |G| and at |q+G|");
    auto partner = [&](std::size_t k) { return at_gamma ? k : nk + k; };
    const double volume = pot.volume();
    const Vec3 q = in.lattice.cartesian(in.q, Int3{0, 0, 0});
    Blas blas(h.kernels());
    PhononResult result;
    MDAPY_SPANS(stages);
    MDAPY_SPAN_NEXT(stages, "phonon_setup");
    const Complex one = make_cuDoubleComplex(1.0, 0.0), zero = make_cuDoubleComplex(0.0, 0.0);

    // the potential of the bands, and the state of the kernel of exchange and
    // correlation at the density
    DeviceArray<double> hxc(spins * points), veff(spins * points);
    pot.compute(in.density, hxc.data());
    for (std::size_t s = 0; s < spins; ++s)
        add_real_kernel<<<blocks(points), kThreads>>>(points, in.local, hxc.data() + s * points,
                                                      veff.data() + s * points);
    launched("the effective potential");
    // the bands on a smooth grid of their own take the components of the
    // potential on its sphere, the start of the dense one
    Potentials* smooth = in.smooth;
    const std::size_t points_h = smooth ? smooth->points() : points, ng_s = smooth ? smooth->sphere().size() : ng;
    if (ng_s > ng) throw std::invalid_argument("the smooth sphere is the start of the dense one");
    DeviceArray<double> veff_s;
    DeviceArray<Complex> dense_g, smooth_g;
    // count real functions of the dense grid on the smooth one, and back
    auto real_to_smooth = [&](const double* dense, double* out, std::size_t count) {
        dense_g.reserve(count * ng);
        smooth_g.reserve(count * ng_s);
        pot.to_sphere(dense, dense_g.data(), static_cast<int>(count));
        for (std::size_t i = 0; i < count; ++i)
            check_cuda(cudaMemcpy(smooth_g.data() + i * ng_s, dense_g.data() + i * ng, ng_s * sizeof(Complex),
                                  cudaMemcpyDeviceToDevice),
                       "cudaMemcpy");
        smooth->from_sphere(smooth_g.data(), out, static_cast<int>(count));
    };
    auto real_to_dense = [&](const double* from, double* dense, std::size_t count) {
        dense_g.reserve(count * ng);
        smooth_g.reserve(count * ng_s);
        smooth->to_sphere(from, smooth_g.data(), static_cast<int>(count));
        check_cuda(cudaMemset(dense_g.data(), 0, count * ng * sizeof(Complex)), "cudaMemset");
        for (std::size_t i = 0; i < count; ++i)
            check_cuda(cudaMemcpy(dense_g.data() + i * ng, smooth_g.data() + i * ng_s, ng_s * sizeof(Complex),
                                  cudaMemcpyDeviceToDevice),
                       "cudaMemcpy");
        pot.from_sphere(dense_g.data(), dense, static_cast<int>(count));
    };
    if (smooth) {
        veff_s.resize(spins * points_h);
        real_to_smooth(veff.data(), veff_s.data(), spins);
    }
    const double* veff_h = smooth ? veff_s.data() : veff.data();
    h.set_potential(veff_h);

    // Ultrasoft: the augmentation at G and at q + G, the strengths of the
    // bands of each spin D = D0 + int V_eff Q, and the integrals of V_eff with
    // the first and second derivatives of Q by the position of its atom
    const bool us = in.augmentation != nullptr;
    const bool paw = static_cast<bool>(in.one_center);
    if (paw && (!us || in.one_center_strengths.size() != spins))
        throw std::invalid_argument("PAW: the augmentation and the one-center strengths of each spin");
    const std::vector<int>& of = h.atom_blocks();
    const int axes[6][2] = {{0, 0}, {1, 1}, {2, 2}, {1, 2}, {0, 2}, {0, 1}};
    std::unique_ptr<Augmentation> aug, aug_wave;
    Augmentation* aug_q = nullptr;
    std::vector<std::vector<double>> strengths(spins);
    std::vector<std::vector<std::vector<Complex>>> moved_q(spins), twice_q(spins);  // (spin, direction or pair, pairs)
    const std::size_t pairs_all = us ? in.pair_offsets.back() : 0;
    // the place of the pair of the functions a and b of an atom of width w
    auto pair_of = [](std::size_t a, std::size_t b, std::size_t w) {
        if (a > b) std::swap(a, b);
        return a * w - a * (a + 1) / 2 + b;
    };
    if (us) {
        if (in.pair_offsets.size() != atoms + 1 || in.overlaps.size() != in.bare.size())
            throw std::invalid_argument("the pairs, strengths and overlaps of every atom");
        const std::vector<std::size_t> starts(in.pair_offsets.begin(), in.pair_offsets.end() - 1);
        aug = std::make_unique<Augmentation>(in.lattice, pot.sphere(), in.atoms, *in.augmentation, h.kernels(), starts,
                                             pairs_all);
        aug_q = aug.get();
        if (!at_gamma) {
            aug_wave = std::make_unique<Augmentation>(in.lattice, sphere, in.atoms, *in.augmentation,
                                                      h.kernels(), starts, pairs_all, in.q);
            aug_q = aug_wave.get();
        }
        DeviceArray<Complex> veff_g(ng);
        for (std::size_t s = 0; s < spins; ++s) {
            pot.to_sphere(veff.data() + s * points, veff_g.data(), 1);
            const std::vector<double> packed = aug->strengths(veff_g.data());
            strengths[s] = in.bare;
            std::size_t at = 0;
            for (std::size_t i = 0; i < atoms; ++i) {
                const std::size_t w = static_cast<std::size_t>(of[2 * i + 1]);
                for (std::size_t a = 0; a < w; ++a)
                    for (std::size_t b = 0; b < w; ++b)
                        strengths[s][at + a * w + b] += packed[in.pair_offsets[i] + pair_of(a, b, w)] +
                                                        (paw ? in.one_center_strengths[s][in.pair_offsets[i] + pair_of(a, b, w)] : 0.0);
                at += w * w;
            }
            for (int d = 0; d < 3; ++d) moved_q[s].push_back(aug->integrals(veff_g.data(), d));
            for (int c = 0; c < 6; ++c) twice_q[s].push_back(aug->integrals(veff_g.data(), axes[c][0], axes[c][1]));
        }
        hk.set_overlaps(in.overlaps);
        if (&hk != &h) h.set_overlaps(in.overlaps);
    }
    // the potential and the strengths of the bands of a spin
    auto use_spin = [&](std::size_t s) {
        h.set_potential(veff_h + s * points_h);
        if (!us) return;
        h.set_strengths(strengths[s]);
        if (&hk != &h) hk.set_strengths(strengths[s]);
    };
    use_spin(0);

    // the bands that hold electrons at each k-point, their occupations f and
    // the smeared delta at the Fermi level over sigma
    const bool smeared = in.smearing != Smearing::Fixed && in.sigma > 0.0;
    // (spins, k-points) with the k + q: the index of a spin and a k-point
    auto state = [&](std::size_t s, std::size_t k) { return s * all + k; };
    std::vector<int> held(spins * all, 0);
    double low = in.eigenvalues[0], high = low;
    for (double e : in.eigenvalues) low = std::min(low, e);
    if (elements) {  // those of every band converged
        std::fill(held.begin(), held.end(), tight);
    } else if (smeared) {
        // as Quantum ESPRESSO's setup_nbnd_occ: the bands below the level
        // where the smeared occupation falls under 7e-5
        const double small = 6.9626525973374e-5;
        double reach = std::sqrt(-std::log(std::sqrt(kPi) * small));
        if (in.smearing == Smearing::FermiDirac) {
            const double fac = 1.0 / std::sqrt(small);
            reach = 2.0 * std::log(0.5 * (fac + std::sqrt(fac * fac - 4.0)));
        }
        high = in.fermi + reach * in.sigma;
        if (in.smearing == Smearing::FermiDirac) {
            // its tail is long: of hot electrons the bands above that level count too,
            // to 1e-8 as far as every k-point has them converged
            double last = in.fermi + std::log(1e8) * in.sigma;
            for (std::size_t k = 0; k < spins * all; ++k)
                last = std::min(last, in.eigenvalues[k * bands + std::min<std::size_t>(tight, bands - 1)] - 1e-6);
            high = std::max(high, last);
        }
        for (std::size_t k = 0; k < spins * all; ++k) {
            for (std::size_t b = 0; b < bands; ++b)
                if (in.eigenvalues[k * bands + b] < high) held[k] = static_cast<int>(b) + 1;
            if (held[k] == in.bands || held[k] > tight)
                throw std::runtime_error("the response to displacements needs more bands: the highest holds electrons");
        }
    } else {
        if (in.occupations.size() != spins * all * bands)
            throw std::invalid_argument("the occupations of every k-point");
        bool some = false;
        for (std::size_t s = 0; s < spins; ++s) {
            int full = 0;  // of this spin
            for (std::size_t b = 0; b < bands; ++b)
                if (in.occupations[state(s, 0) * bands + b] > 0.5) ++full;
            some = some || full > 0;
            if (full > tight)
                throw std::runtime_error("the response to displacements needs more bands: the highest holds electrons");
            for (std::size_t k = 0; k < all; ++k) {
                const std::size_t row = state(s, k) * bands;
                // the weights of the k + q are zero: their occupations those of the bands in order
                for (std::size_t b = 0; b < bands && k < nk; ++b)
                    if (std::abs(in.occupations[row + b] - (static_cast<int>(b) < full ? 1.0 : 0.0)) > 1e-8)
                        throw std::invalid_argument(
                            "fixed occupations with every band full or empty at every k-point, or a smearing");
                held[state(s, k)] = full;
                if (full > 0) high = std::max(high, in.eigenvalues[row + static_cast<std::size_t>(full - 1)]);
            }
            // the equations of the bands of k at k + q need the empty bands there
            // above the full ones of k
            if (full > 0 && static_cast<std::size_t>(full) < bands)
                for (std::size_t k = 0; k < nk; ++k)
                    if (in.eigenvalues[state(s, partner(k)) * bands + static_cast<std::size_t>(full)] <=
                        in.eigenvalues[state(s, k) * bands + static_cast<std::size_t>(full - 1)])
                        throw std::invalid_argument("fixed occupations need the empty bands of k + q above the full "
                                                    "bands of k: a metal takes a smearing");
        }
        if (!some) throw std::invalid_argument("the response to displacements needs full bands");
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
    DeviceArray<int> miller_d;
    DeviceArray<std::int64_t> box_d;
    {
        std::vector<int> miller(3 * nw);
        for (std::size_t g = 0; g < nw; ++g)
            for (int j = 0; j < 3; ++j) miller[3 * g + static_cast<std::size_t>(j)] = sphere.miller[g][static_cast<std::size_t>(j)];
        miller_d.upload(miller.data(), miller.size());
        box_d.upload(sphere.box.data(), nw);
    }
    DeviceArray<Complex> sphere_work(std::max(ng, nw)), box_work(points);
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
            const double* f = factors_d.data() + static_cast<std::size_t>(in.atoms[i].species) * nw;
            for (int d = 0; d < 3; ++d) {
                displacement_kernel<<<blocks(nw), kThreads>>>(nw, miller_d.data(), c, d, f, sphere_work.data());
                launched("the perturbation of a displacement");
                Complex* to = out.data() + (3 * i + static_cast<std::size_t>(d)) * points;
                scatter(sphere_work.data(), nw, box_d.data(), nullptr, 1, to, points);
                pot.fft().to_real(to, 1);
            }
        }
    };
    DeviceArray<Complex> dvloc, dcore;
    displacements(in.local_q, dvloc);
    if (has_core) displacements(in.core_q, dcore);
    // complex fields of the dense grid on the smooth one of the bands, and
    // those of the bands added to fields of the dense grid
    // the components on both, by their places on each
    DeviceArray<std::int64_t> box_s, box_both;
    std::size_t nw_s = 0;
    DeviceArray<Complex> smooth_work;
    if (smooth) {
        if (at_gamma) {
            nw_s = ng_s;
            box_s.upload(smooth->sphere().box.data(), ng_s);
            box_both.upload(sphere.box.data(), ng_s);
        } else {
            const Sphere few = wave_sphere(in.lattice, in.q, in.smooth_cutoff, in.smooth_grid);
            std::vector<std::int64_t> dense_places, smooth_places;
            for (std::size_t g = 0, w = 0; g < few.size(); ++g) {  // both in one order
                while (w < nw && sphere.miller[w] != few.miller[g]) ++w;
                if (w == nw) throw std::logic_error("the smooth sphere of a wave vector is within the dense one");
                dense_places.push_back(sphere.box[w]);
                smooth_places.push_back(few.box[g]);
            }
            nw_s = few.size();
            box_s.upload(smooth_places.data(), nw_s);
            box_both.upload(dense_places.data(), nw_s);
        }
        smooth_work.resize(points_h);
    }
    auto to_smooth = [&](const Complex* dense, Complex* out) {
        check_cuda(cudaMemcpy(box_work.data(), dense, points * sizeof(Complex), cudaMemcpyDeviceToDevice), "cudaMemcpy");
        pot.fft().to_reciprocal(box_work.data(), 1);
        gather(box_work.data(), points, box_both.data(), nw_s, 1, 1.0 / static_cast<double>(points), sphere_work.data());
        scatter(sphere_work.data(), nw_s, box_s.data(), nullptr, 1, out, points_h);
        h.fft().to_real(out, 1);
    };
    auto add_to_dense = [&](const Complex* from, Complex* dense) {
        check_cuda(cudaMemcpy(smooth_work.data(), from, points_h * sizeof(Complex), cudaMemcpyDeviceToDevice),
                   "cudaMemcpy");
        h.fft().to_reciprocal(smooth_work.data(), 1);
        gather(smooth_work.data(), points_h, box_s.data(), nw_s, 1, 1.0 / static_cast<double>(points_h),
               sphere_work.data());
        scatter(sphere_work.data(), nw_s, box_both.data(), nullptr, 1, box_work.data(), points);
        pot.fft().to_real(box_work.data(), 1);
        axpy_complex<<<blocks(points), kThreads>>>(points, make_cuDoubleComplex(1.0, 0.0), box_work.data(), dense);
        launched("the density of the bands on the dense grid");
    };
    DeviceArray<Complex> dvloc_s;
    if (smooth) {
        dvloc_s.resize(modes * points_h);
        for (std::size_t p = 0; p < modes; ++p) to_smooth(dvloc.data() + p * points, dvloc_s.data() + p * points_h);
    }
    const Complex* dvloc_h = smooth ? dvloc_s.data() : dvloc.data();

    // the operations on the changes of the density
    DeviceArray<std::int64_t> targets_d, maps_d;
    DeviceArray<int> kept_miller_d, sources_d;
    DeviceArray<double> turns_d, phases_d;
    DeviceArray<Complex> whole;
    if (ops > 0) {
        targets_d.upload(sym.targets.data(), kept);
        maps_d.upload(sym.maps.data(), sym.maps.size());
        kept_miller_d.upload(sym.miller.data(), sym.miller.size());
        turns_d.upload(sym.turns.data(), sym.turns.size());
    }
    Wave wave{};
    for (std::size_t j = 0; j < 3; ++j) wave.q[j] = in.q[j];
    // fields (count, points) on the grid made whole in place: of count / 3
    // atoms whose sources and phases are set, or one function (count 1)
    auto symmetrize = [&](Complex* fields, std::size_t count) {
        MDAPY_SPAN("phonon_symmetrize");
        const int components = count == 1 ? 1 : 3;
        const int held_atoms = static_cast<int>(count / static_cast<std::size_t>(components));
        pot.fft().to_reciprocal(fields, static_cast<int>(count));
        whole.reserve(count * points);
        check_cuda(cudaMemset(whole.data(), 0, count * points * sizeof(Complex)), "cudaMemset");
        symmetrize_kernel<<<blocks(kept * static_cast<std::size_t>(held_atoms)), kThreads>>>(
            kept, held_atoms, static_cast<int>(ops), components, points, targets_d.data(), kept_miller_d.data(),
            maps_d.data(), turns_d.data(), sources_d.data(), phases_d.data(), wave,
            1.0 / (static_cast<double>(ops) * static_cast<double>(points)), fields, whole.data());
        launched("the operations on the changes of the density");
        check_cuda(cudaMemcpy(fields, whole.data(), count * points * sizeof(Complex), cudaMemcpyDeviceToDevice),
                   "cudaMemcpy");
        pot.fft().to_real(fields, static_cast<int>(count));
    };

    // with a smearing at q = 0, the local density of states at the Fermi
    // level and its integral, of both spins
    const bool shift = smeared && at_gamma && !elements;
    std::vector<double> ldos;  // (spins, points)
    double dos = 0.0;
    std::vector<double> wv;
    if (shift) {
        DeviceArray<double> ldos_d(spins * points_h);
        ldos_d.zero();
        for (std::size_t s = 0; s < spins; ++s)
            for (std::size_t k = 0; k < nk; ++k) {
                const std::size_t sk = state(s, k);
                if (held[sk] == 0) continue;
                h.set_k(in.kpoints[k]);
                wv.assign(static_cast<std::size_t>(held[sk]), 0.0);
                for (std::size_t b = 0; b < wv.size(); ++b) {
                    wv[b] = f_max * in.weights[k] * delta(sk, b);
                    dos += wv[b];
                }
                h.add_density((*in.psi)[sk].data(), held[sk], wv.data(), ldos_d.data() + s * points_h);
            }
        ldos.resize(spins * points);
        if (smooth) {
            DeviceArray<double> dense(spins * points);
            real_to_dense(ldos_d.data(), dense.data(), spins);
            dense.download(ldos.data(), spins * points);
        } else {
            ldos_d.download(ldos.data(), spins * points);
        }
        if (ops > 0) {  // of the irreducible k-points: made whole
            std::vector<Complex> field(points);
            DeviceArray<Complex> field_d;
            for (std::size_t s = 0; s < spins; ++s) {
                for (std::size_t i = 0; i < points; ++i) field[i] = make_cuDoubleComplex(ldos[s * points + i], 0.0);
                field_d.upload(field.data(), points);
                symmetrize(field_d.data(), 1);
                field_d.download(field.data(), points);
                for (std::size_t i = 0; i < points; ++i) ldos[s * points + i] = field[i].x;
            }
        }
    }

    // of the spin and k-point k (state) set in hk, and of k + q in h: out
    // (plane waves of k+q, count held) = (dV_loc^p + dV_nl^p) psi of the count
    // perturbations of list, whose changes of V_loc are potentials (count,
    // points)
    const int np = h.projectors();
    DeviceArray<Complex> proj_d, scratch, shifted, masked_d;
    std::vector<Complex> proj, masked;
    std::vector<double> factors;
    std::vector<std::size_t> owners, slots;
    auto bare = [&](std::size_t k, const std::size_t* list, std::size_t count, const Complex* potentials,
                    Complex* out) {
        MDAPY_SPAN("phonon_bare");
        const int nv = held[k];
        const std::size_t nq = h.plane_waves(), n = hk.plane_waves(), v = static_cast<std::size_t>(nv);
        const Complex* psi = (*in.psi)[k].data();
        check_cuda(cudaMemset(out, 0, nq * count * v * sizeof(Complex)), "cudaMemset");
        h.add_potentials_from(hk, psi, nv, potentials, static_cast<int>(count), out);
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
        // -i (k+q+G)_a beta D <beta|psi> of the projectors of each atom of the list
        owners.clear();
        slots.resize(count);
        for (std::size_t p = 0; p < count; ++p) {
            const std::size_t atom = list[p] / 3;
            const auto found = std::find(owners.begin(), owners.end(), atom);
            slots[p] = static_cast<std::size_t>(found - owners.begin());
            if (found == owners.end()) owners.push_back(atom);
        }
        const std::size_t moved = owners.size();
        masked.assign(rows * moved * v, zero);
        for (std::size_t o = 0; o < moved; ++o) {
            const std::size_t i = owners[o];
            for (std::size_t b = 0; b < v; ++b)
                for (int j = of[2 * i]; j < of[2 * i] + of[2 * i + 1]; ++j)
                    masked[(o * v + b) * rows + static_cast<std::size_t>(j)] =
                        proj[b * rows + static_cast<std::size_t>(j)];
        }
        masked_d.assign(masked.data(), masked.size());
        shifted.reserve(nq * moved * v);
        check_cuda(cudaMemset(shifted.data(), 0, nq * moved * v * sizeof(Complex)), "cudaMemset");
        h.add_nonlocal(masked_d.data(), static_cast<int>(moved * v), shifted.data());
        for (std::size_t p = 0; p < count; ++p) {
            h.times_wave_vector(shifted.data() + slots[p] * v * nq, scratch.data(), nv, static_cast<int>(list[p] % 3));
            axpy_complex<<<blocks(nq * v), kThreads>>>(nq * v, make_cuDoubleComplex(0.0, -1.0), scratch.data(),
                                                       out + p * v * nq);
            launched("the derivative of the projectors");
        }
        // beta D <d beta|psi>, <d beta|psi> = i <beta|(k+G)_a psi>
        masked.assign(rows * count * v, zero);
        for (std::size_t p = 0; p < count; ++p) {
            const std::size_t i = list[p] / 3, a = list[p] % 3;
            for (std::size_t b = 0; b < v; ++b)
                for (int j = of[2 * i]; j < of[2 * i] + of[2 * i + 1]; ++j) {
                    const Complex x = proj[(1 + a) * block + b * rows + static_cast<std::size_t>(j)];
                    masked[(p * v + b) * rows + static_cast<std::size_t>(j)] = make_cuDoubleComplex(-x.y, x.x);
                }
        }
        masked_d.assign(masked.data(), masked.size());
        h.add_nonlocal(masked_d.data(), static_cast<int>(count * v), out);
    };

    if (elements) {
        MDAPY_SPAN_NEXT(stages, "phonon_elements");
        const std::size_t nb = static_cast<std::size_t>(tight), block = nb * nb;
        const std::size_t width = options.batch > 0 ? std::min<std::size_t>(static_cast<std::size_t>(options.batch), modes) : modes;
        std::vector<std::size_t> every(modes);
        for (std::size_t p = 0; p < modes; ++p) every[p] = p;
        result.elements.resize(2 * spins * nk * modes * block);
        DeviceArray<Complex> whole_change(modes * points), changed, product;
        std::vector<Complex> given(points);
        for (std::size_t s = 0; s < spins; ++s) {
            use_spin(s);
            for (std::size_t p = 0; p < modes; ++p) {  // dV_loc^p + dV_Hxc^p
                std::memcpy(given.data(), in.screened.data() + 2 * (p * spins + s) * points, points * sizeof(Complex));
                check_cuda(cudaMemcpy(whole_change.data() + p * points, given.data(), points * sizeof(Complex),
                                      cudaMemcpyHostToDevice),
                           "cudaMemcpy to the GPU");
                axpy_complex<<<blocks(points), kThreads>>>(points, one, dvloc.data() + p * points,
                                                           whole_change.data() + p * points);
                launched("the change of the potential");
            }
            for (std::size_t k = 0; k < nk; ++k) {
                hk.set_k(in.kpoints[k]);
                h.set_k(in.kpoints[partner(k)]);
                const int nq = static_cast<int>(h.plane_waves());
                changed.reserve(h.plane_waves() * width * nb);
                product.reserve(width * block);
                for (std::size_t first = 0; first < modes; first += width) {
                    const std::size_t count = std::min(width, modes - first);
                    bare(state(s, k), every.data() + first, count, whole_change.data() + first * points, changed.data());
                    blas.gemm(Op::C, Op::N, tight, static_cast<int>(count * nb), nq, one,
                              (*in.psi)[state(s, partner(k))].data(), nq, changed.data(), nq, zero, product.data(), tight);
                    check_cuda(cudaMemcpy(result.elements.data() + 2 * ((s * nk + k) * modes + first) * block,
                                          product.data(), count * block * sizeof(Complex), cudaMemcpyDeviceToHost),
                               "cudaMemcpy from the GPU");
                }
            }
        }
        use_spin(0);
        result.converged = true;
        return result;
    }

    // Ultrasoft. The projections of the bands of each spin and k, <beta|psi>
    // and <beta|(k+G)_d psi> (4, projectors, held), on the host
    std::vector<std::vector<Complex>> proj_of(us ? spins * nk : 0);
    std::vector<std::size_t> block_at(atoms, 0);  // where the block of each atom starts in the strengths
    for (std::size_t i = 0, at = 0; i < atoms && us; ++i) {
        block_at[i] = at;
        at += static_cast<std::size_t>(of[2 * i + 1]) * static_cast<std::size_t>(of[2 * i + 1]);
    }
    // y_j += scale sum_l m_jl x_l of the w functions of an atom, m a block (w, w)
    auto times_block = [](const double* m, std::size_t w, const Complex* x, Complex scale, Complex* y) {
        for (std::size_t j = 0; j < w; ++j) {
            double re = 0.0, im = 0.0;
            for (std::size_t l = 0; l < w; ++l) {
                re += m[j * w + l] * x[l].x;
                im += m[j * w + l] * x[l].y;
            }
            y[j].x += scale.x * re - scale.y * im;
            y[j].y += scale.x * im + scale.y * re;
        }
    };
    // the same of a symmetric complex m in packed pairs
    auto times_pairs = [&](const Complex* m, std::size_t w, const Complex* x, Complex* y) {
        for (std::size_t j = 0; j < w; ++j)
            for (std::size_t l = 0; l < w; ++l) {
                const Complex c = m[pair_of(j, l, w)];
                y[j].x += c.x * x[l].x - c.y * x[l].y;
                y[j].y += c.x * x[l].y + c.y * x[l].x;
            }
    };
    // field (points) += the function of components on the sphere, and the
    // components of a field
    auto add_from_sphere = [&](const Complex* components, Complex* field) {
        scatter(components, nw, box_d.data(), nullptr, 1, box_work.data(), points);
        pot.fft().to_real(box_work.data(), 1);
        axpy_complex<<<blocks(points), kThreads>>>(points, one, box_work.data(), field);
        launched("a function of the sphere");
    };
    // int f(r) Q_ab(r - tau) of a field exp(iq.r) f(r) with the augmentation
    // of every atom, in packed pairs
    auto integrals_of = [&](const Complex* field) {
        check_cuda(cudaMemcpy(box_work.data(), field, points * sizeof(Complex), cudaMemcpyDeviceToDevice), "cudaMemcpy");
        pot.fft().to_reciprocal(box_work.data(), 1);
        gather(box_work.data(), points, box_d.data(), nw, 1, 1.0 / static_cast<double>(points), sphere_work.data());
        std::vector<Complex> x = aug_q->integrals(sphere_work.data());
        for (Complex& c : x) c.y = -c.y;
        return x;
    };
    // those of the bare change of V_loc of every displacement
    std::vector<std::vector<Complex>> local_pairs(us ? modes : 0);
    for (std::size_t p = 0; p < modes && us; ++p) local_pairs[p] = integrals_of(dvloc.data() + p * points);
    // out (plane waves of k+q, columns) += beta(k+q) m <beta|psi_b> of the
    // bands of unit u (spin, k), m of pairs[p] of every atom, the columns
    // (p, b) of count perturbations
    DeviceArray<Complex> coef_d;
    std::vector<Complex> coef;
    auto add_integrals = [&](std::size_t u, std::size_t v, const std::vector<Complex>* pairs, std::size_t count,
                             Complex* out) {
        const std::size_t rows = static_cast<std::size_t>(np);
        const Complex* p0 = proj_of[u].data();
        coef.assign(rows * count * v, zero);
        for (std::size_t p = 0; p < count; ++p)
            for (std::size_t b = 0; b < v; ++b)
                for (std::size_t j = 0; j < atoms; ++j) {
                    const std::size_t at = static_cast<std::size_t>(of[2 * j]);
                    times_pairs(pairs[p].data() + in.pair_offsets[j], static_cast<std::size_t>(of[2 * j + 1]),
                                p0 + b * rows + at, coef.data() + (p * v + b) * rows + at);
                }
        coef_d.assign(coef.data(), coef.size());
        blas.gemm(Op::N, Op::N, static_cast<int>(h.plane_waves()), static_cast<int>(count * v), np, one,
                  h.beta().data(), static_cast<int>(h.plane_waves()), coef_d.data(), np, one, out,
                  static_cast<int>(h.plane_waves()));
    };
    // As bare, of spin s and the k-point k: out = (dH^p - e_b dS^p) psi_b, dH
    // the change of V_loc and of beta D beta at the potential of the bands,
    // with the change of the augmentation in it and the augmentation in the
    // change of V_loc; and ds = dS^p psi_b
    DeviceArray<double> minus_e;
    auto bare_us = [&](std::size_t s, std::size_t k, const std::size_t* list, std::size_t count,
                       const Complex* potentials, Complex* out, Complex* ds) {
        MDAPY_SPAN("phonon_bare");
        const std::size_t sk = state(s, k), u = s * nk + k;
        const int nv = held[sk];
        const std::size_t nq = h.plane_waves(), v = static_cast<std::size_t>(nv);
        const std::size_t rows = static_cast<std::size_t>(np), block = rows * v;
        const int nn = static_cast<int>(nq);
        const Complex* psi = (*in.psi)[sk].data();
        const Complex* p0 = proj_of[u].data();
        const Complex i_unit = make_cuDoubleComplex(0.0, 1.0);
        check_cuda(cudaMemset(out, 0, nq * count * v * sizeof(Complex)), "cudaMemset");
        check_cuda(cudaMemset(ds, 0, nq * count * v * sizeof(Complex)), "cudaMemset");
        h.add_potentials_from(hk, psi, nv, potentials, static_cast<int>(count), out);
        owners.clear();
        slots.resize(count);
        for (std::size_t p = 0; p < count; ++p) {
            const std::size_t atom = list[p] / 3;
            const auto found = std::find(owners.begin(), owners.end(), atom);
            slots[p] = static_cast<std::size_t>(found - owners.begin());
            if (found == owners.end()) owners.push_back(atom);
        }
        const std::size_t moved = owners.size();
        // -i (k+q+G)_a beta M <beta|psi> of each atom of the list, M = D then q
        coef.assign(2 * rows * moved * v, zero);
        for (std::size_t o = 0; o < moved; ++o) {
            const std::size_t i = owners[o], at = static_cast<std::size_t>(of[2 * i]),
                              w = static_cast<std::size_t>(of[2 * i + 1]);
            for (std::size_t b = 0; b < v; ++b) {
                times_block(strengths[s].data() + block_at[i], w, p0 + b * rows + at, one,
                            coef.data() + (o * v + b) * rows + at);
                times_block(in.overlaps.data() + block_at[i], w, p0 + b * rows + at, one,
                            coef.data() + ((moved + o) * v + b) * rows + at);
            }
        }
        coef_d.assign(coef.data(), coef.size());
        shifted.reserve(2 * nq * moved * v);
        scratch.reserve(nq * v);
        blas.gemm(Op::N, Op::N, nn, static_cast<int>(2 * moved * v), np, one, h.beta().data(), nn, coef_d.data(), np,
                  zero, shifted.data(), nn);
        for (std::size_t p = 0; p < count; ++p)
            for (std::size_t part = 0; part < 2; ++part) {
                h.times_wave_vector(shifted.data() + (part * moved + slots[p]) * v * nq, scratch.data(), nv,
                                    static_cast<int>(list[p] % 3));
                axpy_complex<<<blocks(nq * v), kThreads>>>(nq * v, make_cuDoubleComplex(0.0, -1.0), scratch.data(),
                                                           (part == 0 ? out : ds) + p * v * nq);
                launched("the derivative of the projectors");
            }
        // beta M <d beta|psi>, <d beta|psi> = i <beta|(k+G)_a psi>, and beta
        // (int V_eff dQ + int dV_loc Q) <beta|psi>
        coef.assign(2 * rows * count * v, zero);
        for (std::size_t p = 0; p < count; ++p) {
            const std::size_t i = list[p] / 3, a = list[p] % 3, at = static_cast<std::size_t>(of[2 * i]),
                              w = static_cast<std::size_t>(of[2 * i + 1]);
            for (std::size_t b = 0; b < v; ++b) {
                const Complex* pb = p0 + b * rows;
                const Complex* dpb = p0 + (1 + a) * block + b * rows;
                Complex* ch = coef.data() + (p * v + b) * rows;
                Complex* cs = coef.data() + ((count + p) * v + b) * rows;
                times_block(strengths[s].data() + block_at[i], w, dpb + at, i_unit, ch + at);
                times_block(in.overlaps.data() + block_at[i], w, dpb + at, i_unit, cs + at);
                times_pairs(moved_q[s][a].data() + in.pair_offsets[i], w, pb + at, ch + at);
                for (std::size_t j = 0; j < atoms; ++j) {
                    const std::size_t aj = static_cast<std::size_t>(of[2 * j]);
                    times_pairs(local_pairs[list[p]].data() + in.pair_offsets[j],
                                static_cast<std::size_t>(of[2 * j + 1]), pb + aj, ch + aj);
                }
            }
        }
        coef_d.assign(coef.data(), coef.size());
        blas.gemm(Op::N, Op::N, nn, static_cast<int>(count * v), np, one, h.beta().data(), nn, coef_d.data(), np, one,
                  out, nn);
        blas.gemm(Op::N, Op::N, nn, static_cast<int>(count * v), np, one, h.beta().data(), nn,
                  coef_d.data() + rows * count * v, np, one, ds, nn);
        // - e_b dS psi_b
        factors.resize(count * v);
        for (std::size_t j = 0; j < count * v; ++j) factors[j] = -in.eigenvalues[sk * bands + j % v];
        minus_e.assign(factors.data(), factors.size());
        axpy_columns<<<blocks(nq * count * v), kThreads>>>(nq, static_cast<int>(count * v), minus_e.data(), ds, out);
        launched("the change of the overlap");
    };
    // The operations on occupations of the pairs of projectors, packed as
    // becsum, those off the diagonal twice their element: of the irreducible
    // k-points made whole, as the changes of the density. With B_I^b the
    // matrix of atom I in the component b,
    //   B_J^a = 1/N sum_S f_S,J sum_b C_S,ab M_S B_I^b M_S^T, I = sources(S, J),
    // conjugated with time reversal. The rotation of each operation and atom I
    // (w, w), block diagonal over its projectors
    std::vector<std::vector<double>> turned(us ? ops * atoms : 0);
    if (us && ops > 0) {
        const std::size_t values = sym.harmonics.size() / ops;
        if (sym.angular.size() != atoms || values * ops != sym.harmonics.size())
            throw std::invalid_argument("the operations of the response: the rotations of the projectors");
        for (std::size_t s = 0; s < ops; ++s)
            for (std::size_t i = 0; i < atoms; ++i) {
                const std::size_t w = static_cast<std::size_t>(of[2 * i + 1]);
                std::vector<double>& m = turned[s * atoms + i];
                m.assign(w * w, 0.0);
                std::size_t at = 0;
                for (const int l : sym.angular[i]) {
                    const std::size_t e = static_cast<std::size_t>(l), d = 2 * e + 1;
                    const std::size_t start = e * (4 * e * e - 1) / 3;  // 1 + 9 + 25 ...
                    if (start + d * d > values || at + d > w)
                        throw std::invalid_argument("projectors above the l of the operations of the response");
                    for (std::size_t x = 0; x < d; ++x)
                        for (std::size_t y = 0; y < d; ++y)
                            m[(at + x) * w + at + y] = sym.harmonics[s * values + start + x * d + y];
                    at += d;
                }
                if (at != w) throw std::invalid_argument("the projectors of an atom and their angular momenta");
            }
    }
    // out += scale M B M^T of the packed pairs of the operation s from atom i
    // to those of an atom of its kind
    std::vector<Complex> square, half;
    auto turn_pairs = [&](std::size_t s, std::size_t i, const Complex* from, Complex scale, bool reversed, Complex* to) {
        const std::size_t w = static_cast<std::size_t>(of[2 * i + 1]);
        const std::vector<double>& m = turned[s * atoms + i];
        square.resize(w * w);
        half.assign(w * w, zero);
        for (std::size_t j = 0; j < w; ++j)
            for (std::size_t l = 0; l < w; ++l) {
                const Complex x = from[pair_of(j, l, w)];
                const double part = j == l ? 1.0 : 0.5;
                square[j * w + l] = make_cuDoubleComplex(part * x.x, (reversed ? -part : part) * x.y);
            }
        for (std::size_t j = 0; j < w; ++j)
            for (std::size_t k = 0; k < w; ++k) {
                const double c = m[j * w + k];
                if (c == 0.0) continue;
                for (std::size_t l = 0; l < w; ++l) {
                    half[j * w + l].x += c * square[k * w + l].x;
                    half[j * w + l].y += c * square[k * w + l].y;
                }
            }
        for (std::size_t j = 0; j < w; ++j)
            for (std::size_t l = j; l < w; ++l) {
                double re = 0.0, im = 0.0;
                for (std::size_t k = 0; k < w; ++k) {
                    re += half[j * w + k].x * m[l * w + k];
                    im += half[j * w + k].y * m[l * w + k];
                }
                const double twice = j == l ? 1.0 : 2.0;
                Complex& y = to[pair_of(j, l, w)];
                y.x += twice * (scale.x * re - scale.y * im);
                y.y += twice * (scale.x * im + scale.y * re);
            }
    };
    // real occupations that the crystal has at every k-point set: of every
    // pair, or (three components) that change as their own atom moves along
    // each direction
    auto symmetrize_own = [&](std::vector<double>* const* parts, std::size_t components) {
        std::vector<std::vector<Complex>> from(components, std::vector<Complex>(pairs_all)),
            to(components, std::vector<Complex>(pairs_all, zero));
        for (std::size_t b = 0; b < components; ++b)
            for (std::size_t e = 0; e < pairs_all; ++e) from[b][e] = make_cuDoubleComplex((*parts[b])[e], 0.0);
        for (std::size_t s = 0; s < ops; ++s)
            for (std::size_t j = 0; j < atoms; ++j) {
                const std::size_t i = static_cast<std::size_t>(sym.sources[s * atoms + j]);
                for (std::size_t a = 0; a < components; ++a)
                    for (std::size_t b = 0; b < components; ++b) {
                        const double c = (components == 3 ? sym.turns[13 * s + 3 * a + b] : 1.0) / static_cast<double>(ops);
                        if (std::abs(c) > 1e-14)
                            turn_pairs(s, i, from[b].data() + in.pair_offsets[i], make_cuDoubleComplex(c, 0.0), false,
                                       to[a].data() + in.pair_offsets[j]);
                    }
            }
        for (std::size_t b = 0; b < components; ++b)
            for (std::size_t e = 0; e < pairs_all; ++e) (*parts[b])[e] = to[b][e].x;
    };
    // the changes of the occupations of count perturbations of whole atoms,
    // whose atom each operation takes from places (operations, atoms solved):
    // f_S,J = exp(iq.L_t) exp(-iq.L_J) of the atom t displaced
    auto symmetrize_changes = [&](std::vector<Complex>* changes, std::size_t count, const std::vector<int>& places,
                                  const std::vector<double>& turns_of) {
        const std::size_t together = count / 3;
        std::vector<std::vector<Complex>> to(count, std::vector<Complex>(pairs_all, zero));
        for (std::size_t s = 0; s < ops; ++s)
            for (std::size_t t = 0; t < together; ++t) {
                const std::size_t source = static_cast<std::size_t>(places[s * together + t]);
                const double pr = turns_of[2 * (s * together + t)], pi = turns_of[2 * (s * together + t) + 1];
                for (std::size_t j = 0; j < atoms; ++j) {
                    const std::size_t i = static_cast<std::size_t>(sym.sources[s * atoms + j]);
                    const double ar = sym.phases[2 * (s * atoms + j)], ai = -sym.phases[2 * (s * atoms + j) + 1];
                    for (std::size_t a = 0; a < 3; ++a)
                        for (std::size_t b = 0; b < 3; ++b) {
                            const double c = sym.turns[13 * s + 3 * a + b] / static_cast<double>(ops);
                            if (std::abs(c) > 1e-14)
                                turn_pairs(s, i, changes[3 * source + b].data() + in.pair_offsets[i],
                                           make_cuDoubleComplex(c * (pr * ar - pi * ai), c * (pr * ai + pi * ar)),
                                           sym.turns[13 * s + 12] != 0.0, to[3 * t + a].data() + in.pair_offsets[j]);
                        }
                }
            }
        for (std::size_t p = 0; p < count; ++p) changes[p].swap(to[p]);
    };
    // The weight of the band b of k (state sk) with the band m of k + q
    // (state kq) in the terms of the change of the overlap, theta_bm f_m +
    // theta_mb f_b as Quantum ESPRESSO's compute_weight: the two orders of
    // the pair, which the sum over the bands of k alone then holds whole,
    // whether or not the mesh has -k - q for each k. Without a smearing the
    // full bands of k + q.
    auto pair_weight = [&](std::size_t sk, std::size_t b, std::size_t kq, std::size_t m) {
        if (!smeared) return occupation(kq, m);
        const double theta = 0.5 * std::erfc(-(in.eigenvalues[kq * bands + m] - in.eigenvalues[sk * bands + b]) / in.sigma);
        return theta * occupation(kq, m) + (1.0 - theta) * occupation(sk, b);
    };

    // the kinetic energies of the bands of each spin and k, for the preconditioner
    std::vector<std::vector<double>> kinetic(spins * nk);
    // and the plane waves of each k + q, the most of them and the most bands
    // of a k + q that hold electrons
    std::vector<std::size_t> waves(nk);
    std::size_t most_waves = 0, heaviest = 0;
    int most_held = 0;
    for (std::size_t k = 0; k < nk; ++k) {
        hk.set_k(in.kpoints[k]);
        h.set_k(in.kpoints[partner(k)]);
        waves[k] = h.plane_waves();
        most_waves = std::max(most_waves, waves[k]);
        for (std::size_t s = 0; s < spins; ++s) {
            const std::size_t sk = state(s, k), skq = state(s, partner(k));
            if (held[sk] == 0) continue;  // no electron of this spin here: it adds to no sum below
            kinetic_energies(hk, (*in.psi)[sk].data(), held[sk], kinetic[s * nk + k]);
            most_held = std::max(most_held, held[skq]);
            heaviest = std::max(heaviest, waves[k] * static_cast<std::size_t>(held[sk]) *
                                              static_cast<std::size_t>(h.projectors() + held[skq]));
            if (!us) continue;
            const std::size_t block = static_cast<std::size_t>(np) * static_cast<std::size_t>(held[sk]);
            proj_d.reserve(4 * block);
            scratch.reserve(hk.plane_waves() * static_cast<std::size_t>(held[sk]));
            hk.project((*in.psi)[sk].data(), held[sk], proj_d.data());
            for (int d = 0; d < 3; ++d) {
                hk.times_wave_vector((*in.psi)[sk].data(), scratch.data(), held[sk], d);
                hk.project(scratch.data(), held[sk], proj_d.data() + static_cast<std::size_t>(1 + d) * block);
            }
            proj_of[s * nk + k].resize(4 * block);
            proj_d.download(proj_of[s * nk + k].data(), 4 * block);
        }
    }
    // Ultrasoft: of each spin, the occupations of the pairs of projectors
    // (becsum), their changes as the projectors of their atom move along
    // each direction, the bands fixed, and those of the levels at the Fermi
    // level; then the change of the augmented density of each displacement
    // with the bands fixed, on the grid (spins, modes, points)
    std::vector<std::vector<double>> becsum(spins), fermi_pairs(spins);
    std::vector<std::vector<std::vector<double>>> moved_pairs(spins, std::vector<std::vector<double>>(3));
    DeviceArray<Complex> dexpl;
    if (us) {
        const std::size_t rows = static_cast<std::size_t>(np);
        for (std::size_t s = 0; s < spins; ++s) {
            becsum[s].assign(pairs_all, 0.0);
            fermi_pairs[s].assign(pairs_all, 0.0);
            for (auto& m : moved_pairs[s]) m.assign(pairs_all, 0.0);
            for (std::size_t k = 0; k < nk; ++k) {
                const std::size_t sk = state(s, k), v = static_cast<std::size_t>(held[sk]), block = rows * v;
                const Complex* p0 = proj_of[s * nk + k].data();
                for (std::size_t b = 0; b < v; ++b) {
                    const double wb = f_max * in.weights[k] * occupation(sk, b);
                    const double wd = f_max * in.weights[k] * delta(sk, b);
                    for (std::size_t i = 0; i < atoms; ++i) {
                        const std::size_t at = static_cast<std::size_t>(of[2 * i]), w = static_cast<std::size_t>(of[2 * i + 1]);
                        for (std::size_t j = 0; j < w; ++j)
                            for (std::size_t l = j; l < w; ++l) {
                                const std::size_t pair = in.pair_offsets[i] + pair_of(j, l, w);
                                const Complex pj = p0[b * rows + at + j], pl = p0[b * rows + at + l];
                                const double twice = j == l ? 1.0 : 2.0;
                                const double x = twice * (pj.x * pl.x + pj.y * pl.y);
                                becsum[s][pair] += wb * x;
                                fermi_pairs[s][pair] += wd * x;
                                for (std::size_t d = 0; d < 3; ++d) {
                                    // <d beta|psi> = i <beta|(k+G)_d psi>: Re[conj(i a) b] = Im[conj(a) b]
                                    const Complex kj = p0[(1 + d) * block + b * rows + at + j],
                                                  kl = p0[(1 + d) * block + b * rows + at + l];
                                    const double y = (kj.x * pl.y - kj.y * pl.x) + (kl.x * pj.y - kl.y * pj.x);
                                    moved_pairs[s][d][pair] += wb * twice * y;
                                }
                            }
                    }
                }
            }
        }
        for (std::size_t s = 0; s < spins && ops > 0; ++s) {  // of the irreducible k-points: made whole
            std::vector<double>* one_part = &becsum[s];
            symmetrize_own(&one_part, 1);
            one_part = &fermi_pairs[s];
            symmetrize_own(&one_part, 1);
            std::vector<double>* parts[3] = {&moved_pairs[s][0], &moved_pairs[s][1], &moved_pairs[s][2]};
            symmetrize_own(parts, 3);
        }
        dexpl.resize(spins * modes * points);
        dexpl.zero();
        std::vector<Complex> x(pairs_all);
        for (std::size_t s = 0; s < spins; ++s)
            for (std::size_t p = 0; p < modes; ++p) {
                const std::size_t i = p / 3, d = p % 3;
                sphere_work.zero();
                // the augmentation moves with the atom: -i (q + G)_d Q becsum
                std::fill(x.begin(), x.end(), zero);
                for (std::size_t e = in.pair_offsets[i]; e < in.pair_offsets[i + 1]; ++e) x[e].x = becsum[s][e];
                aug_q->add_density(x, sphere_work.data(), static_cast<int>(d));
                // and the projections on its projectors change
                for (std::size_t e = in.pair_offsets[i]; e < in.pair_offsets[i + 1]; ++e) x[e].x = moved_pairs[s][d][e];
                aug_q->add_density(x, sphere_work.data());
                add_from_sphere(sphere_work.data(), dexpl.data() + (s * modes + p) * points);
            }
        if (shift) {  // the augmentation of the local density of states
            DeviceArray<double> aug_r(points);
            std::vector<double> more(points);
            for (std::size_t s = 0; s < spins; ++s) {
                sphere_work.zero();
                aug->add_density(fermi_pairs[s], sphere_work.data());
                pot.from_sphere(sphere_work.data(), aug_r.data(), 1);
                aug_r.download(more.data(), points);
                for (std::size_t i = 0; i < points; ++i) ldos[s * points + i] += more[i];
            }
        }
    }
    // PAW: how the one-center strengths of an atom change with its
    // occupations, K[(s, e), (s', e')] = d D_e^s / d becsum_e'^s' (the second
    // derivative of the one-center energy), by central differences of two
    // steps (the Hartree part is linear, the rest smooth), the pair e' of
    // every atom moved at once; of atom i from kernel_at[i], (spins pairs)^2
    std::vector<double> kernel;
    std::vector<std::size_t> kernel_at(atoms + 1, 0);
    if (paw) {
        std::size_t most = 0;
        for (std::size_t i = 0; i < atoms; ++i) {
            const std::size_t n = spins * (in.pair_offsets[i + 1] - in.pair_offsets[i]);
            kernel_at[i + 1] = kernel_at[i] + n * n;
            most = std::max(most, in.pair_offsets[i + 1] - in.pair_offsets[i]);
        }
        kernel.assign(kernel_at[atoms], 0.0);
        const double step = 1e-3;
        std::vector<std::vector<double>> moved(spins), d;
        for (std::size_t s2 = 0; s2 < spins; ++s2)
            for (std::size_t e2 = 0; e2 < most; ++e2)
                for (int part = 0; part < 4; ++part) {
                    // (8 [D(h) - D(-h)] - [D(2h) - D(-2h)]) / (12 h)
                    const double by = (part < 2 ? step : 2.0 * step) * (part % 2 == 0 ? 1.0 : -1.0);
                    const double weight = (part < 2 ? 8.0 : -1.0) * (part % 2 == 0 ? 1.0 : -1.0) / (12.0 * step);
                    moved = becsum;
                    for (std::size_t i = 0; i < atoms; ++i)
                        if (e2 < in.pair_offsets[i + 1] - in.pair_offsets[i]) moved[s2][in.pair_offsets[i] + e2] += by;
                    in.one_center(moved, d);
                    if (d.size() != spins || d[0].size() != pairs_all)
                        throw std::invalid_argument("the one-center strengths of each spin");
                    for (std::size_t i = 0; i < atoms; ++i) {
                        const std::size_t pairs = in.pair_offsets[i + 1] - in.pair_offsets[i], n = spins * pairs;
                        if (e2 >= pairs) continue;
                        for (std::size_t s = 0; s < spins; ++s)
                            for (std::size_t e = 0; e < pairs; ++e)
                                kernel[kernel_at[i] + (s * pairs + e) * n + s2 * pairs + e2] +=
                                    weight * d[s][in.pair_offsets[i] + e];
                    }
                }
        // the second derivative of an energy, so symmetric but for what the
        // gradient correction of the one-center terms leaves (its potential
        // is not the derivative of its energy to the last digit: 5e-7 for
        // silicon, 3e-5 for iron with spin): its symmetric part, with which
        // the matrix is the Hermitian part of the derivative of the forces
        for (std::size_t i = 0; i < atoms; ++i) {
            const std::size_t n = spins * (in.pair_offsets[i + 1] - in.pair_offsets[i]);
            for (std::size_t a = 0; a < n; ++a)
                for (std::size_t b = a + 1; b < n; ++b) {
                    double& x = kernel[kernel_at[i] + a * n + b];
                    double& y = kernel[kernel_at[i] + b * n + a];
                    result.one_center_asymmetry = std::max(result.one_center_asymmetry, std::abs(x - y));
                    x = y = 0.5 * (x + y);
                }
        }
    }
    // the change of the one-center strengths of the changes of the
    // occupations of each spin (count perturbations each), as packed pairs
    auto one_center_change = [&](const std::vector<std::vector<Complex>>& occupations, std::size_t count,
                                 std::vector<std::vector<Complex>>& out) {
        out.assign(spins * count, std::vector<Complex>(pairs_all, zero));
        for (std::size_t p = 0; p < count; ++p)
            for (std::size_t i = 0; i < atoms; ++i) {
                const std::size_t pairs = in.pair_offsets[i + 1] - in.pair_offsets[i], n = spins * pairs;
                for (std::size_t s = 0; s < spins; ++s)
                    for (std::size_t e = 0; e < pairs; ++e) {
                        Complex sum = zero;
                        const double* row = kernel.data() + kernel_at[i] + (s * pairs + e) * n;
                        for (std::size_t s2 = 0; s2 < spins; ++s2) {
                            const Complex* x = occupations[s2 * count + p].data() + in.pair_offsets[i];
                            for (std::size_t e2 = 0; e2 < pairs; ++e2) {
                                sum.x += row[s2 * pairs + e2] * x[e2].x;
                                sum.y += row[s2 * pairs + e2] * x[e2].y;
                            }
                        }
                        out[s * count + p][in.pair_offsets[i] + e] = sum;
                    }
            }
    };

    // The Hartree potential of an error of the bands grows as 4 pi / |q + G|^2:
    // the share of the residual the bands are solved to falls with the
    // square of the shortest q + G (bohr^-1; of the shortest G at q = 0, whose
    // own component has no Hartree potential), or the mixing, which takes
    // the potential of a step as exact, wanders at short wave vectors
    double shortest = 1e300;
    for (std::size_t i = 0; i < nw; ++i) {
        const Vec3 g = in.lattice.cartesian(in.q, sphere.miller[i]);
        const double g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
        if (g2 > 1e-12) shortest = std::min(shortest, g2);
    }
    const double share = options.solver * std::min(1.0, shortest);

    std::vector<Complex> matrix(modes * modes, zero);  // D(p, p')
    result.moments.assign(2 * modes * spheres, 0.0);
    const std::size_t batch =
        options.batch > 0 ? std::min<std::size_t>(static_cast<std::size_t>(options.batch), solved) : solved;
    if (ops > 0 && batch % 3 != 0) throw std::invalid_argument("with operations, whole atoms are solved together");
    std::vector<std::size_t> every(modes);
    for (std::size_t p = 0; p < modes; ++p) every[p] = p;
    DeviceArray<Complex> dv_batch, dcore_batch, dv_batch_s;
    std::vector<DeviceArray<Complex>> dvbare(spins * nk), dpsi(spins * nk);  // of each spin and k
    DeviceArray<Complex> rhs, overlaps, product;
    // Ultrasoft: S psi of the bands of k + q, the changed bands with the
    // part that keeps them orthonormal, a work array, and of each spin and k
    // the coefficients of the bands of k + q in that part (tight, columns)
    DeviceArray<Complex> spsi, full, ds_work, projq_d;
    std::vector<DeviceArray<Complex>> orth(us ? spins * nk : 0);
    std::vector<Complex> projq;
    DeviceArray<double> factors_d;
    std::vector<Complex> host;
    std::vector<double> shifts, scales;
    result.converged = true;
    for (std::size_t first = 0; first < solved; first += batch) {
        const std::size_t count = std::min(batch, solved - first), field = count * points;
        const std::size_t field_h = count * points_h;  // of the grid of the bands
        const int periods = static_cast<int>(count);
        const std::size_t* list = wanted.data() + first;
        MDAPY_SPAN_NEXT(stages, "phonon_first");
        // the bare changes of V_loc and of the core charge of this batch
        dv_batch.reserve(field);
        if (smooth) dv_batch_s.reserve(field_h);
        if (has_core) dcore_batch.reserve(field);
        for (std::size_t p = 0; p < count; ++p) {
            check_cuda(cudaMemcpy(dv_batch.data() + p * points, dvloc.data() + list[p] * points,
                                  points * sizeof(Complex), cudaMemcpyDeviceToDevice),
                       "cudaMemcpy");
            if (smooth)
                check_cuda(cudaMemcpy(dv_batch_s.data() + p * points_h, dvloc_s.data() + list[p] * points_h,
                                      points_h * sizeof(Complex), cudaMemcpyDeviceToDevice),
                           "cudaMemcpy");
            if (has_core)
                check_cuda(cudaMemcpy(dcore_batch.data() + p * points, dcore.data() + list[p] * points,
                                      points * sizeof(Complex), cudaMemcpyDeviceToDevice),
                           "cudaMemcpy");
        }
        // the perturbations whose potentials are mixed as one vector: each
        // alone, they are independent linear problems; with operations those
        // of the atoms they take to one another, which the operations mix at
        // every step, so that coefficients of their own would part them
        std::vector<std::size_t> set_of(count);
        std::vector<int> sources;  // of the atoms of the batch, with operations
        std::vector<double> phases;
        for (std::size_t p = 0; p < count; ++p) set_of[p] = p;
        if (ops > 0) {  // the atoms of the batch that each operation takes to each
            const std::size_t together = count / 3;
            sources.resize(ops * together);
            phases.resize(2 * ops * together);
            for (std::size_t s = 0; s < ops; ++s)
                for (std::size_t t = 0; t < together; ++t) {
                    const std::size_t atom = list[3 * t] / 3;
                    const int from = sym.sources[s * atoms + atom];
                    std::size_t at = together;
                    for (std::size_t u = 0; u < together; ++u)
                        if (static_cast<int>(list[3 * u] / 3) == from) at = u;
                    if (at == together)
                        throw std::invalid_argument("the operations take the atoms solved together to one another");
                    sources[s * together + t] = static_cast<int>(at);
                    phases[2 * (s * together + t)] = sym.phases[2 * (s * atoms + atom)];
                    phases[2 * (s * together + t) + 1] = sym.phases[2 * (s * atoms + atom) + 1];
                }
            // the sets of atoms: the lowest atom each is taken to, until none changes
            std::vector<std::size_t> lowest(together);
            for (std::size_t t = 0; t < together; ++t) lowest[t] = t;
            for (bool changed = true; changed;) {
                changed = false;
                for (std::size_t s = 0; s < ops; ++s)
                    for (std::size_t t = 0; t < together; ++t) {
                        const std::size_t u = static_cast<std::size_t>(sources[s * together + t]);
                        const std::size_t least = std::min(lowest[t], lowest[u]);
                        changed = changed || lowest[t] != least || lowest[u] != least;
                        lowest[t] = lowest[u] = least;
                    }
            }
            for (std::size_t p = 0; p < count; ++p) set_of[p] = 3 * lowest[p / 3];
            sources_d.assign(sources.data(), sources.size());
            phases_d.assign(phases.data(), phases.size());
        }
        for (std::size_t k = 0; k < nk; ++k) {
            hk.set_k(in.kpoints[k]);
            h.set_k(in.kpoints[partner(k)]);
            for (std::size_t s = 0; s < spins; ++s) {
                const std::size_t u = s * nk + k;
                if (held[state(s, k)] == 0) continue;
                const std::size_t size = h.plane_waves() * count * static_cast<std::size_t>(held[state(s, k)]);
                dvbare[u].resize(size);
                dpsi[u].resize(size);
                dpsi[u].zero();
                const Complex* dv_batch_h = smooth ? dv_batch_s.data() : dv_batch.data();
                if (!us) {
                    bare(state(s, k), list, count, dv_batch_h, dvbare[u].data());
                    continue;
                }
                ds_work.reserve(size);
                bare_us(s, k, list, count, dv_batch_h, dvbare[u].data(), ds_work.data());
                // the bands stay orthonormal: -w_bm / 2 <psi_m|dS|psi_b> of each
                // band m of k + q in the change of the band b
                const std::size_t sk = state(s, k), kq = state(s, partner(k));
                const std::size_t v = static_cast<std::size_t>(held[sk]), most = static_cast<std::size_t>(tight);
                overlaps.reserve(most * count * v);
                blas.gemm(Op::C, Op::N, tight, static_cast<int>(count * v), static_cast<int>(h.plane_waves()), one,
                          (*in.psi)[kq].data(), static_cast<int>(h.plane_waves()), ds_work.data(),
                          static_cast<int>(h.plane_waves()), zero, overlaps.data(), tight);
                host.resize(most * count * v);
                overlaps.download(host.data(), host.size());
                for (std::size_t b = 0; b < v; ++b)
                    for (std::size_t m = 0; m < most; ++m) {
                        const double c = -0.5 * pair_weight(sk, b, kq, m);
                        for (std::size_t p = 0; p < count; ++p) {
                            Complex& x = host[(p * v + b) * most + m];
                            x = make_cuDoubleComplex(c * x.x, c * x.y);
                        }
                    }
                orth[u].assign(host.data(), host.size());
            }
        }
        // the potential of each perturbation, of each spin in turn, mixed
        // with those of its set; on the device the fields of spin s and
        // perturbation p at (s count + p) points
        const std::size_t span = 2 * points;  // doubles of a field
        // PAW: with the change of the one-center strengths after the fields
        const std::size_t extra = paw ? 2 * pairs_all : 0;
        std::vector<std::vector<double>> v_in(count, std::vector<double>(spins * (span + extra), 0.0));
        std::vector<std::vector<double>> v_out(count, std::vector<double>(spins * (span + extra)));
        std::vector<std::vector<Complex>> centers_in(paw ? spins * count : 0, std::vector<Complex>(pairs_all, zero)),
            centers_out;
        std::vector<double> joined_in, joined_out;
        DeviceArray<Complex> dv(spins * field), dn(spins * field), dv_out(spins * field);
        // the integrals of the potential with the augmentation, with the
        // change of the one-center strengths
        auto screened_of = [&](std::size_t s, std::size_t p) {
            std::vector<Complex> x = integrals_of(dv.data() + (s * count + p) * points);
            for (std::size_t e = 0; e < pairs_all && paw; ++e) {
                x[e].x += centers_in[s * count + p][e].x;
                x[e].y += centers_in[s * count + p][e].y;
            }
            return x;
        };
        // with a smooth grid, the potential on it and the density of the bands
        DeviceArray<Complex> dv_s(smooth ? spins * field_h : 0), dn_s(smooth ? spins * field_h : 0);
        Complex* dv_h = smooth ? dv_s.data() : dv.data();
        Complex* dn_h = smooth ? dn_s.data() : dn.data();
        auto potential_to_bands = [&]() {
            for (std::size_t i = 0; i < spins * count && smooth; ++i)
                to_smooth(dv.data() + i * points, dv_s.data() + i * points_h);
        };
        std::vector<Complex> shifts_fermi(count, zero);
        dv.zero();
        // ultrasoft: the integrals of the change of the potential with the
        // augmentation, and the occupations of the pairs in the changed bands
        std::vector<std::vector<Complex>> screened(us ? spins * count : 0), pairs_change(us ? spins * count : 0);
        std::vector<Anderson> mixers(count, Anderson(options.mixing, options.history));
        // The k-points whose equations are solved in one launch: by default
        // when the columns of the heaviest k-point (plane waves, columns,
        // projectors and bands) do not fill the GPU, as many k-points as 256
        // MB of the vectors of the conjugate gradients hold
        struct Together {
            std::size_t spin = 0;
            std::size_t first = 0, last = 0;  // its k-points
            std::unique_ptr<SternheimerBatch> solver;
            DeviceArray<Complex> b, x;
            std::vector<std::size_t> offsets;  // the first column of each
        };
        std::vector<Together> groups;
        const bool grouped =
            !us && nk > 1 && (options.together > 1 || (options.together < 0 && heaviest * count <= kSmallProblem));
        if (grouped) {
            const std::size_t room = std::max<std::size_t>(1, (std::size_t{256} << 20) / (96 * most_waves));
            for (std::size_t s = 0; s < spins; ++s)
                for (std::size_t k = 0; k < nk;) {
                    Together group;
                    group.spin = s;
                    group.first = k;
                    std::size_t columns = 0;
                    const std::size_t limit = options.together > 1 ? static_cast<std::size_t>(options.together) : nk;
                    while (k < nk &&
                           (k == group.first || (k - group.first < limit &&
                                                 columns + count * static_cast<std::size_t>(held[state(s, k)]) <= room))) {
                        group.offsets.push_back(columns);
                        columns += count * static_cast<std::size_t>(held[state(s, k)]);
                        ++k;
                    }
                    group.last = k;
                    group.solver = std::make_unique<SternheimerBatch>(h, most_waves, static_cast<int>(k - group.first),
                                                                       most_held);
                    for (std::size_t i = group.first; i < group.last; ++i) {
                        h.set_k(in.kpoints[partner(i)]);
                        const std::size_t si = state(s, i), siq = state(s, partner(i));
                        const std::size_t v = static_cast<std::size_t>(held[si]);
                        shifts.resize(count * v);
                        scales.resize(count * v);
                        for (std::size_t j = 0; j < count * v; ++j) {
                            shifts[j] = -in.eigenvalues[si * bands + j % v];
                            scales[j] = 1.35 * kinetic[s * nk + i][j % v];
                        }
                        group.solver->add((*in.psi)[siq].data(), held[siq], shifts, scales);
                    }
                    group.b.resize(most_waves * columns);
                    group.x.resize(most_waves * columns);
                    group.x.zero();
                    groups.push_back(std::move(group));
                }
        }
        std::vector<std::size_t> group_of(spins * nk, 0);
        for (std::size_t g = 0; g < groups.size(); ++g)
            for (std::size_t k = groups[g].first; k < groups[g].last; ++k) group_of[groups[g].spin * nk + k] = g;
        MDAPY_SPAN_NEXT(stages, "phonon_steps");
        double threshold = 1e-2, residual = 0.0;
        bool converged = false;
        int iteration = 1;
        for (; iteration <= options.max_iterations; ++iteration) {
            dn.zero();
            if (smooth) dn_s.zero();
            for (std::size_t s = 0; s < spins; ++s) {
                if (spins > 1) use_spin(s);
                for (std::size_t p = 0; p < count && us; ++p) {
                    if (iteration > 1) screened[s * count + p] = screened_of(s, p);
                    pairs_change[s * count + p].assign(pairs_all, zero);
                }
                // one k-point after the other (phase 0); or the right sides of
                // all (1), their equations together, and their densities (2)
                for (int phase = grouped ? 1 : 0; phase <= (grouped ? 2 : 0); ++phase) {
                    if (phase == 2) {
                        MDAPY_SPAN("phonon_solve");
                        for (Together& group : groups) {
                            if (group.spin != s) continue;
                            const auto stats = group.solver->solve(group.b.data(), group.x.data(), alpha, threshold, 2000);
                            result.solver_iterations += stats.iterations * static_cast<int>(group.last - group.first);
                        }
                    }
                    for (std::size_t k = 0; k < nk; ++k) {
                        MDAPY_SPANS(parts);
                        MDAPY_SPAN_NEXT(parts, "phonon_set_k");
                        const std::size_t sk = state(s, k), kq = state(s, partner(k)), u = s * nk + k;
                        if (held[sk] == 0) continue;
                        hk.set_k(in.kpoints[k]);
                        h.set_k(in.kpoints[partner(k)]);
                        const int nv = held[sk], nvq = held[kq];
                        const std::size_t nq = h.plane_waves(), v = static_cast<std::size_t>(nv), columns = count * v,
                                          size = nq * columns;
                        const Complex* psi = (*in.psi)[sk].data();
                        const Complex* psi_q = (*in.psi)[kq].data();
                        const int nn = static_cast<int>(nq), cols = static_cast<int>(columns);
                        Together* group = grouped ? &groups[group_of[u]] : nullptr;
                        const std::size_t place = grouped ? group->offsets[k - group->first] * most_waves : 0;
                        if (phase != 2) {
                            // (dV^p + dV_Hxc^p) psi
                            MDAPY_SPAN_NEXT(parts, "phonon_rhs");
                            rhs.reserve(size);
                            check_cuda(cudaMemcpy(rhs.data(), dvbare[u].data(), size * sizeof(Complex), cudaMemcpyDeviceToDevice),
                                       "cudaMemcpy");
                            if (iteration > 1) {
                                h.add_potentials_from(hk, psi, nv, dv_h + s * field_h, periods, rhs.data());
                                if (us) add_integrals(u, v, screened.data() + s * count, count, rhs.data());
                            }
                            if (us) {
                                spsi.reserve(nq * static_cast<std::size_t>(tight));
                                h.apply_overlap(psi_q, spsi.data(), tight);
                            }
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
                                    const double e = in.eigenvalues[sk * bands + b], f = occupation(sk, b), d0 = delta(sk, b);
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
                                blas.gemm(Op::N, Op::N, nn, cols, nb, one, us ? spsi.data() : psi_q, nn, overlaps.data(), nb,
                                          one, rhs.data(), nn);
                            } else {
                                project_empty(blas, psi_q, nq, nvq, rhs.data(), cols, us ? spsi.data() : nullptr);
                                blas.scal(2 * size, -1.0, reinterpret_cast<double*>(rhs.data()));
                            }
                        }
                        if (phase == 0) {
                            MDAPY_SPAN_NEXT(parts, "phonon_solve");
                            shifts.resize(columns);
                            scales.resize(columns);
                            for (std::size_t j = 0; j < columns; ++j) {
                                shifts[j] = -in.eigenvalues[sk * bands + j % v];
                                scales[j] = 1.35 * kinetic[u][j % v];
                            }
                            const auto stats =
                                solve_sternheimer(h, blas, psi_q, nvq, shifts, scales, rhs.data(), dpsi[u].data(), cols,
                                                  alpha, threshold, 2000, us ? spsi.data() : nullptr);
                            result.solver_iterations += stats.iterations;
                        } else if (phase == 1) {
                            pad_columns(rhs.data(), nq, cols, group->b.data() + place, most_waves);
                            continue;
                        } else {
                            unpad_columns(group->x.data() + place, most_waves, cols, dpsi[u].data(), nq);
                        }
                        MDAPY_SPAN_NEXT(parts, "phonon_density");
                        wv.assign(v, 2.0 * f_max * in.weights[k]);
                        const Complex* changed = dpsi[u].data();
                        if (us) {
                            // with the part that keeps the bands orthonormal, and
                            // the pairs conj(<beta|psi>) <beta(k+q)|dpsi>
                            full.reserve(size);
                            check_cuda(cudaMemcpy(full.data(), dpsi[u].data(), size * sizeof(Complex),
                                                  cudaMemcpyDeviceToDevice),
                                       "cudaMemcpy");
                            blas.gemm(Op::N, Op::N, nn, cols, tight, one, psi_q, nn, orth[u].data(), tight, one,
                                      full.data(), nn);
                            changed = full.data();
                            const std::size_t rows = static_cast<std::size_t>(np);
                            projq_d.reserve(rows * columns);
                            h.project(changed, cols, projq_d.data());
                            projq.resize(rows * columns);
                            projq_d.download(projq.data(), projq.size());
                            const Complex* p0 = proj_of[u].data();
                            for (std::size_t p = 0; p < count; ++p) {
                                std::vector<Complex>& to = pairs_change[s * count + p];
                                for (std::size_t b = 0; b < v; ++b)
                                    for (std::size_t i = 0; i < atoms; ++i) {
                                        const std::size_t at = static_cast<std::size_t>(of[2 * i]),
                                                          w = static_cast<std::size_t>(of[2 * i + 1]);
                                        const Complex* pb = p0 + b * rows + at;
                                        const Complex* xb = projq.data() + (p * v + b) * rows + at;
                                        for (std::size_t j = 0; j < w; ++j)
                                            for (std::size_t l = 0; l < w; ++l) {
                                                Complex& c = to[in.pair_offsets[i] + pair_of(j, l, w)];
                                                c.x += wv[b] * (pb[j].x * xb[l].x + pb[j].y * xb[l].y);
                                                c.y += wv[b] * (pb[j].x * xb[l].y - pb[j].y * xb[l].x);
                                            }
                                    }
                            }
                        }
                        h.add_transition_densities(hk, psi, changed, nv, periods, wv.data(), dn_h + s * field_h);
                    }
                }
                if (in.time_reversal)
                    for (std::size_t p = 0; p < count && us; ++p)
                        for (Complex& x : pairs_change[s * count + p]) x.y = 0.0;
                for (std::size_t p = 0; p < count && smooth; ++p)
                    add_to_dense(dn_s.data() + (s * count + p) * points_h, dn.data() + (s * count + p) * points);
                // the augmentation of the changed bands, and that of the bands fixed
                for (std::size_t p = 0; p < count && us; ++p) {
                    Complex* to = dn.data() + (s * count + p) * points;
                    sphere_work.zero();
                    aug_q->add_density(pairs_change[s * count + p], sphere_work.data());
                    add_from_sphere(sphere_work.data(), to);
                    axpy_complex<<<blocks(points), kThreads>>>(points, one, dexpl.data() + (s * modes + list[p]) * points,
                                                               to);
                    launched("the change of the augmentation");
                }
            }
            if (in.time_reversal) {
                real_part_kernel<<<blocks(spins * field), kThreads>>>(spins * field, dn.data());
                launched("the change of the density with that of the opposite k-points");
            }
            if (spins > 1) use_spin(0);
            if (ops > 0)
                for (std::size_t s = 0; s < spins; ++s) {
                    symmetrize(dn.data() + s * field, count);
                    if (paw) symmetrize_changes(pairs_change.data() + s * count, count, sources, phases);
                }
            if (shift) {  // the shift of the Fermi level that keeps the electrons, one for both spins
                host.resize(spins * field);
                dn.download(host.data(), spins * field);
                for (std::size_t p = 0; p < count; ++p) {
                    Complex mean = zero;
                    for (std::size_t s = 0; s < spins; ++s)
                        for (std::size_t i = 0; i < points; ++i) {
                            mean.x += host[(s * count + p) * points + i].x;
                            mean.y += host[(s * count + p) * points + i].y;
                        }
                    const double scale = std::abs(dos) > 1e-18 ? -volume / (static_cast<double>(points) * dos) : 0.0;
                    const Complex level = make_cuDoubleComplex(scale * mean.x, scale * mean.y);
                    shifts_fermi[p] = level;
                    for (std::size_t s = 0; s < spins; ++s)
                        for (std::size_t i = 0; i < points; ++i) {
                            host[(s * count + p) * points + i].x += level.x * ldos[s * points + i];
                            host[(s * count + p) * points + i].y += level.y * ldos[s * points + i];
                        }
                }
                dn.upload(host.data(), spins * field);
            }
            if (paw) {
                // the occupations of the pairs change with the bands, with the
                // projectors of the atom moved and with the Fermi level
                for (std::size_t s = 0; s < spins; ++s)
                    for (std::size_t p = 0; p < count; ++p) {
                        std::vector<Complex>& x = pairs_change[s * count + p];
                        const std::size_t i = list[p] / 3, d = list[p] % 3;
                        for (std::size_t e = in.pair_offsets[i]; e < in.pair_offsets[i + 1]; ++e)
                            x[e].x += moved_pairs[s][d][e];
                        for (std::size_t e = 0; e < pairs_all && shift; ++e) {
                            x[e].x += shifts_fermi[p].x * fermi_pairs[s][e];
                            x[e].y += shifts_fermi[p].y * fermi_pairs[s][e];
                        }
                    }
                one_center_change(pairs_change, count, centers_out);
                for (std::size_t s = 0; s < spins; ++s)
                    for (std::size_t p = 0; p < count; ++p)
                        std::memcpy(v_out[p].data() + spins * span + s * extra, centers_out[s * count + p].data(),
                                    extra * sizeof(double));
            }
            {
                MDAPY_SPAN("phonon_respond");
                for (std::size_t p = 0; p < count; ++p)
                    pot.respond_q(in.density, q, dn.data() + p * points,
                                  has_core ? dcore_batch.data() + p * points : nullptr, dv_out.data() + p * points,
                                  nullptr, true, field);
            }
            MDAPY_SPAN("phonon_mix");
            // the largest residual of a perturbation, the root mean square
            // of the change of its potential on the grid
            residual = 0.0;
            for (std::size_t p = 0; p < count; ++p) {
                for (std::size_t s = 0; s < spins; ++s)
                    check_cuda(cudaMemcpy(v_out[p].data() + s * span, dv_out.data() + (s * count + p) * points,
                                          points * sizeof(Complex), cudaMemcpyDeviceToHost),
                               "cudaMemcpy from the GPU");
                double squares = 0.0;
                for (std::size_t i = 0; i < spins * span; ++i)
                    squares += (v_out[p][i] - v_in[p][i]) * (v_out[p][i] - v_in[p][i]);
                residual = std::max(residual, std::sqrt(squares / static_cast<double>(points)));
            }
            for (std::size_t first_of = 0; first_of < count; ++first_of) {
                if (set_of[first_of] != first_of) continue;
                joined_in.clear();
                joined_out.clear();
                for (std::size_t p = first_of; p < count; ++p)
                    if (set_of[p] == first_of) {
                        joined_in.insert(joined_in.end(), v_in[p].begin(), v_in[p].end());
                        joined_out.insert(joined_out.end(), v_out[p].begin(), v_out[p].end());
                    }
                const std::vector<double> next = mixers[first_of].next(joined_in, joined_out);
                std::size_t at = 0;
                for (std::size_t p = first_of; p < count; ++p)
                    if (set_of[p] == first_of) {
                        std::copy(next.begin() + static_cast<std::ptrdiff_t>(at),
                                  next.begin() + static_cast<std::ptrdiff_t>(at + v_in[p].size()), v_in[p].begin());
                        at += v_in[p].size();
                        for (std::size_t s = 0; s < spins && paw; ++s)
                            std::memcpy(centers_in[s * count + p].data(), v_in[p].data() + spins * span + s * extra,
                                        extra * sizeof(double));
                        for (std::size_t s = 0; s < spins; ++s)
                            check_cuda(cudaMemcpy(dv.data() + (s * count + p) * points, v_in[p].data() + s * span,
                                                  points * sizeof(Complex), cudaMemcpyHostToDevice),
                                       "cudaMemcpy to the GPU");
                    }
            }
            potential_to_bands();
            if (first == 0) result.residuals.push_back(residual);
            if (residual < options.tolerance) {
                converged = true;
                break;
            }
            // the bands to a share of the residual of the potential: an error
            // of that norm in them changes the potential by about as much
            threshold = std::max(std::min(1e-2, share * residual), 1e-13);
        }
        result.iterations = std::max(result.iterations, std::min(iteration, options.max_iterations));
        result.residual = std::max(result.residual, residual);
        result.converged = result.converged && converged;
        for (std::size_t p = 0; p < count; ++p)
            result.crossing =
                std::max(result.crossing, pot.crossing(dn.data() + p * points,
                                                       has_core ? dcore_batch.data() + p * points : nullptr,
                                                       kCrossingReach, field));
        if (spheres > 0) {
            // the density of the last step, with the augmentation, the
            // operations and the shift of the Fermi level in it
            host.resize(spins * field);
            dn.download(host.data(), spins * field);
            for (std::size_t p = 0; p < count; ++p)
                for (std::size_t i = 0; i < spheres; ++i) {
                    std::complex<double> sum = 0.0;
                    for (std::int64_t e = in.sphere_offsets[i]; e < in.sphere_offsets[i + 1]; ++e) {
                        const std::size_t at = p * points + static_cast<std::size_t>(in.sphere_points[static_cast<std::size_t>(e)]);
                        const Complex up = host[at], down = host[field + at];
                        sum += in.sphere_weights[static_cast<std::size_t>(e)] *
                               std::complex<double>(up.x - down.x, up.y - down.y);
                    }
                    result.moments[2 * (list[p] * spheres + i)] = sum.real();
                    result.moments[2 * (list[p] * spheres + i) + 1] = sum.imag();
                }
        }
        if (options.keep) {
            result.potential.resize(2 * modes * spins * points);
            for (std::size_t p = 0; p < count; ++p)
                for (std::size_t s = 0; s < spins; ++s) {
                    double* to = result.potential.data() + 2 * (list[p] * spins + s) * points;
                    std::memcpy(to, v_in[p].data() + s * span, span * sizeof(double));
                    for (std::size_t i = 0; i < points && shift; ++i) {
                        to[2 * i] -= shifts_fermi[p].x;
                        to[2 * i + 1] -= shifts_fermi[p].y;
                    }
                }
        }
        MDAPY_SPAN_NEXT(stages, "phonon_rows");
        // Ultrasoft: the changes of the augmentation with the bands fixed in
        // the changes of the potential, int conj(dV_loc^p + dV_Hxc^p) dn^p'
        // and int conj(dn^p) dV_loc^p'; and the integrals of the last
        // potential with the augmentation
        if (us) {
            DeviceArray<Complex> fields(field);
            const double dvol = volume / static_cast<double>(points);
            product.reserve(count * modes);
            host.resize(count * modes);
            for (std::size_t s = 0; s < spins; ++s) {
                for (int part = 0; part < 2; ++part) {
                    for (std::size_t p = 0; p < count; ++p) {
                        Complex* to = fields.data() + p * points;
                        const Complex* from = part == 0 ? dv.data() + (s * count + p) * points
                                                        : dexpl.data() + (s * modes + list[p]) * points;
                        check_cuda(cudaMemcpy(to, from, points * sizeof(Complex), cudaMemcpyDeviceToDevice), "cudaMemcpy");
                        if (part == 0) {
                            axpy_complex<<<blocks(points), kThreads>>>(points, one, dv_batch.data() + p * points, to);
                            launched("the change of the potential");
                        }
                    }
                    blas.gemm(Op::C, Op::N, periods, static_cast<int>(modes), static_cast<int>(points), one,
                              fields.data(), static_cast<int>(points),
                              part == 0 ? dexpl.data() + s * modes * points : dvloc.data(), static_cast<int>(points),
                              zero, product.data(), periods);
                    product.download(host.data(), host.size());
                    for (std::size_t p = 0; p < count; ++p)
                        for (std::size_t c = 0; c < modes; ++c) {
                            matrix[list[p] * modes + c].x += dvol * host[c * count + p].x;
                            matrix[list[p] * modes + c].y += dvol * host[c * count + p].y;
                        }
                }
                for (std::size_t p = 0; p < count; ++p) screened[s * count + p] = screened_of(s, p);
                // PAW: the change of the one-center strengths in the occupations
                // that change with the projectors of the atom moved
                for (std::size_t p = 0; p < count && paw; ++p)
                    for (std::size_t c = 0; c < modes; ++c) {
                        const std::size_t i = c / 3, d = c % 3;
                        for (std::size_t e = in.pair_offsets[i]; e < in.pair_offsets[i + 1]; ++e) {
                            matrix[list[p] * modes + c].x += centers_in[s * count + p][e].x * moved_pairs[s][d][e];
                            matrix[list[p] * modes + c].y -= centers_in[s * count + p][e].y * moved_pairs[s][d][e];
                        }
                    }
            }
        }
        // the core charge: int conj(K_xc[dn^p + dn_c^p]) dn_c^p'
        // (half the core charge with each spin)
        if (has_core) {
            // ultrasoft keeps the potential, for the elements of the bands below
            DeviceArray<Complex> kept(us ? spins * field : 0);
            Complex* dxc = us ? kept.data() : dv.data();
            for (std::size_t p = 0; p < count; ++p)
                pot.respond_q(in.density, q, dn.data() + p * points, dcore_batch.data() + p * points,
                              dv_out.data() + p * points, dxc + p * points, true, field);
            product.reserve(count * modes);
            host.resize(count * modes);
            const double dvol = volume / static_cast<double>(points) / static_cast<double>(spins);
            for (std::size_t s = 0; s < spins; ++s) {
                blas.gemm(Op::C, Op::N, periods, static_cast<int>(modes), static_cast<int>(points), one,
                          dxc + s * field, static_cast<int>(points), dcore.data(), static_cast<int>(points), zero,
                          product.data(), periods);
                product.download(host.data(), host.size());
                for (std::size_t p = 0; p < count; ++p)
                    for (std::size_t c = 0; c < modes; ++c) {
                        matrix[list[p] * modes + c].x += dvol * host[c * count + p].x;
                        matrix[list[p] * modes + c].y += dvol * host[c * count + p].y;
                    }
            }
        }
        // the changes of the bands with the bare perturbations of every p'
        std::vector<Complex> element, change_other;
        for (std::size_t unit = 0; unit < spins * nk; ++unit) {
            const std::size_t k = unit % nk, sk = state(unit / nk, k);
            if (held[sk] == 0) continue;
            hk.set_k(in.kpoints[k]);
            h.set_k(in.kpoints[partner(k)]);
            const int nv = held[sk];
            const std::size_t nq = h.plane_waves(), v = static_cast<std::size_t>(nv);
            const std::size_t most = static_cast<std::size_t>(tight);
            const Complex* psi_q = (*in.psi)[state(unit / nk, partner(k))].data();
            if (us) {
                // <psi_m(k+q)|(dH^p - e_b dS^p + dV_Hxc^p)|psi_b> of the bands
                // of k + q, and the part of the changed bands that keeps them
                // orthonormal
                const std::size_t size = nq * count * v;
                rhs.reserve(size);
                check_cuda(cudaMemcpy(rhs.data(), dvbare[unit].data(), size * sizeof(Complex), cudaMemcpyDeviceToDevice),
                           "cudaMemcpy");
                h.add_potentials_from(hk, (*in.psi)[sk].data(), nv, dv_h + (unit / nk) * field_h, periods, rhs.data());
                add_integrals(unit, v, screened.data() + (unit / nk) * count, count, rhs.data());
                overlaps.reserve(most * count * v);
                blas.gemm(Op::C, Op::N, tight, static_cast<int>(count * v), static_cast<int>(nq), one, psi_q,
                          static_cast<int>(nq), rhs.data(), static_cast<int>(nq), zero, overlaps.data(), tight);
                element.resize(most * count * v);
                overlaps.download(element.data(), element.size());
                blas.gemm(Op::N, Op::N, static_cast<int>(nq), static_cast<int>(count * v), tight, one, psi_q,
                          static_cast<int>(nq), orth[unit].data(), tight, one, dpsi[unit].data(), static_cast<int>(nq));
            }
            if (shift)  // the bands follow the Fermi level
                for (std::size_t p = 0; p < count; ++p)
                    for (std::size_t b = 0; b < v; ++b) {
                        const double half = 0.5 * delta(sk, b);
                        axpy_complex<<<blocks(nq), kThreads>>>(
                            nq, make_cuDoubleComplex(half * shifts_fermi[p].x, half * shifts_fermi[p].y),
                            (*in.psi)[sk].data() + b * nq, dpsi[unit].data() + (p * v + b) * nq);
                        launched("the shift of the Fermi level");
                    }
            rhs.reserve(nq * batch * v);
            if (us) ds_work.reserve(nq * batch * v);
            for (std::size_t other = 0; other < modes; other += batch) {
                const std::size_t width = std::min(batch, modes - other);
                if (us) {
                    bare_us(unit / nk, k, every.data() + other, width, dvloc_h + other * points_h, rhs.data(),
                            ds_work.data());
                    // - sum_bm w_bm conj(<psi_m|dH^p - e_b dS^p|psi_b>) <psi_m|dS^p'|psi_b>, with
                    // the level of the band of k as Quantum ESPRESSO takes it: that of
                    // the band of k + q (the pair of the two orders exactly) gives the
                    // same on a mesh that holds -k - q with each k, and at q = 0
                    overlaps.reserve(most * width * v);
                    blas.gemm(Op::C, Op::N, tight, static_cast<int>(width * v), static_cast<int>(nq), one, psi_q,
                              static_cast<int>(nq), ds_work.data(), static_cast<int>(nq), zero, overlaps.data(), tight);
                    change_other.resize(most * width * v);
                    overlaps.download(change_other.data(), change_other.size());
                    const std::size_t kq = state(unit / nk, partner(k));
                    for (std::size_t b = 0; b < v; ++b)
                        for (std::size_t m = 0; m < most; ++m) {
                            const double weight = -f_max * in.weights[k] * pair_weight(sk, b, kq, m);
                            if (weight == 0.0) continue;
                            for (std::size_t p = 0; p < count; ++p) {
                                const Complex o = element[(p * v + b) * most + m];
                                const double xr = o.x, xi = o.y;
                                for (std::size_t c = 0; c < width; ++c) {
                                    const Complex bc = change_other[(c * v + b) * most + m];
                                    matrix[list[p] * modes + other + c].x += weight * (xr * bc.x + xi * bc.y);
                                    matrix[list[p] * modes + other + c].y += weight * (xr * bc.y - xi * bc.x);
                                }
                            }
                        }
                } else {
                    bare(sk, every.data() + other, width, dvloc_h + other * points_h, rhs.data());
                }
                product.reserve(count * v * width * v);
                blas.gemm(Op::C, Op::N, static_cast<int>(count * v), static_cast<int>(width * v), static_cast<int>(nq),
                          one, dpsi[unit].data(), static_cast<int>(nq), rhs.data(), static_cast<int>(nq), zero,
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
                        matrix[list[p] * modes + other + c].x += 2.0 * f_max * in.weights[k] * sum.x;
                        matrix[list[p] * modes + other + c].y += 2.0 * f_max * in.weights[k] * sum.y;
                    }
            }
        }
    }
    dvbare.clear();
    dpsi.clear();
    MDAPY_SPAN_NEXT(stages, "phonon_second");

    // the second derivatives of V_loc and of the core charge at the density
    // and at V_xc, of each atom: -Omega sum_G G_a G_b Re[f_s(G) exp(-i G.tau)
    // conj(x(G))]
    {
        DeviceArray<Complex> rho_g(spins * ng), hxc_g(spins * ng);
        pot.to_sphere(in.density, rho_g.data(), static_cast<int>(spins));
        pot.to_sphere(hxc.data(), hxc_g.data(), static_cast<int>(spins));
        std::vector<Complex> rho(spins * ng), vxc(spins * ng);
        rho_g.download(rho.data(), spins * ng);
        hxc_g.download(vxc.data(), spins * ng);
        if (spins == 2)  // the whole density, and the mean of the potentials of the spins
            for (std::size_t i = 0; i < ng; ++i) {
                rho[i] = make_cuDoubleComplex(rho[i].x + rho[ng + i].x, rho[i].y + rho[ng + i].y);
                vxc[i] = make_cuDoubleComplex(0.5 * (vxc[i].x + vxc[ng + i].x), 0.5 * (vxc[i].y + vxc[ng + i].y));
            }
        std::vector<Vec3> g(ng);
        for (std::size_t i = 0; i < ng; ++i) {
            g[i] = in.lattice.cartesian(Vec3{0.0, 0.0, 0.0}, pot.sphere().miller[i]);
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
                for (std::size_t j = 0; j < 3; ++j) phase += pot.sphere().miller[i][j] * in.atoms[a].position[j];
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
        const int pairs[6][2] = {{0, 0}, {1, 1}, {2, 2}, {1, 2}, {0, 2}, {0, 1}};
        const std::size_t rows = static_cast<std::size_t>(np);
        DeviceArray<Complex> twice;
        std::vector<Complex> dp;
        for (std::size_t unit = 0; unit < spins * nk; ++unit) {
            const std::size_t k = unit % nk, sk = state(unit / nk, k);
            if (held[sk] == 0) continue;
            hk.set_k(in.kpoints[k]);
            const int nv = held[sk];
            const std::size_t n = hk.plane_waves(), v = static_cast<std::size_t>(nv), block = rows * v;
            const Complex* psi = (*in.psi)[sk].data();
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
            if (!us) hk.apply_strengths(proj_d.data(), 4 * nv, proj_d.data() + 10 * block);
            proj.resize(14 * block);
            proj_d.download(proj.data(), proj.size());
            if (us) {  // (D - e_b q) of the spin on the host
                const std::size_t spin = unit / nk;
                std::fill(proj.begin() + static_cast<std::ptrdiff_t>(10 * block), proj.end(), zero);
                for (std::size_t part = 0; part < 4; ++part)
                    for (std::size_t b = 0; b < v; ++b)
                        for (std::size_t a = 0; a < atoms; ++a) {
                            const std::size_t at = static_cast<std::size_t>(of[2 * a]),
                                              w = static_cast<std::size_t>(of[2 * a + 1]);
                            const Complex* x = proj.data() + part * block + b * rows + at;
                            Complex* y = proj.data() + (10 + part) * block + b * rows + at;
                            times_block(strengths[spin].data() + block_at[a], w, x, one, y);
                            times_block(in.overlaps.data() + block_at[a], w, x,
                                        make_cuDoubleComplex(-in.eigenvalues[sk * bands + b], 0.0), y);
                        }
            }
            const Complex* p0 = proj.data();
            const Complex* d0 = proj.data() + 10 * block;
            for (std::size_t a = 0; a < atoms; ++a)
                for (int c = 0; c < 6; ++c) {
                    const std::size_t x = static_cast<std::size_t>(pairs[c][0]), y = static_cast<std::size_t>(pairs[c][1]);
                    double sum = 0.0;
                    for (std::size_t b = 0; b < v; ++b) {
                        const double w = f_max * in.weights[k] * occupation(sk, b);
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
    // Ultrasoft, of each atom: the second derivative of its augmentation in
    // the potential of the bands, and its first with the change of the
    // projections on its projectors
    if (us)
        for (std::size_t s = 0; s < spins; ++s)
            for (std::size_t a = 0; a < atoms; ++a)
                for (int c = 0; c < 6; ++c) {
                    const std::size_t x = static_cast<std::size_t>(axes[c][0]), y = static_cast<std::size_t>(axes[c][1]);
                    double sum = 0.0;
                    for (std::size_t e = in.pair_offsets[a]; e < in.pair_offsets[a + 1]; ++e)
                        sum += twice_q[s][static_cast<std::size_t>(c)][e].x * becsum[s][e] +
                               moved_q[s][x][e].x * moved_pairs[s][y][e] + moved_q[s][y][e].x * moved_pairs[s][x][e];
                    matrix[(3 * a + x) * modes + 3 * a + y].x += sum;
                    if (x != y) matrix[(3 * a + y) * modes + 3 * a + x].x += sum;
                }
    use_spin(0);
    // the rows of the atoms displaced
    std::vector<char> rows_solved(modes, 0);
    for (std::size_t p : wanted) rows_solved[p] = 1;
    result.dynamical.assign(2 * modes * modes, 0.0);
    for (std::size_t i = 0; i < modes * modes; ++i) {
        if (!rows_solved[i / modes]) continue;
        result.dynamical[2 * i] = matrix[i].x;
        result.dynamical[2 * i + 1] = in.time_reversal ? 0.0 : matrix[i].y;
    }
    return result;
}

}  // namespace mdapy::dft
