// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// What the correlation energy of the random-phase approximation and the exact
// exchange take from the GPU, of norm-conserving pseudopotentials and bands of
// one component, in hartree atomic units. All bands of the irreducible
// k-points come from the dense Hamiltonian; those of the other k-points of a
// mesh are images of them, turned in reciprocal space. With rho_p(G) = <n k|
// exp(-i(q+G).r) |n' k+q>, D = e_n'k+q - e_nk and c = 4 without spin, 2 for
// each of two spins, over the N k-points of the mesh,
//   X_GG'(iw) = -v^1/2 chi v^1/2 = c 4 pi / (N Omega) sum_p g_p D / (D^2 + w^2)
//     rho_p(G) conj(rho_p(G')) / (|q+G| |q+G'|),
// n over the bands that hold electrons, n' over all, g = f_n for an empty n'
// and (f_n - f_n') / 2 for one that holds some: by time reversal the pair
// (n' -k-q, n -k) is the pair (n k, n' k+q) again. Every term is positive.
// At q = 0 three rows come first, the limits of rho / |q| along x, y and z,
// <n|v|n'> / D (Hybertsen and Louie, Phys. Rev. B 35, 5585 (1987)).
//
// The response at real frequencies comes from its spectrum, in the same pairs,
//   A_GG'(E) = sum_p W_p rho_p(G) conj(rho_p(G')) delta(E - |D|),
//   W = scale f_n (1 - f_n') sgn(D),
// n over the bands that hold electrons: with time reversal
//   chi0(z) = int dE A(E) [1 / (z - E) - 1 / (z + E)].
// A pair gives to the two nodes of energy around |D| in the shares that keep
// its weight and its first moment.
//
// The quasiparticle energies take X at complex frequencies z = w + i eta too,
// with D / (D^2 - z^2) in place of D / (D^2 + w^2), and of the interaction that
// 1 + X screens, less the bare one, W = (1 + X)^-1 - 1, for each state n k
//   M_m(z) = v^1/2 conj(rho) W v^1/2 rho,  rho = <n k|exp(-i(q+G).r)|m k+q>.
//
// The transverse response of collinear spins joins a band n of spin 0 at k with
// one m of spin 1 at k + q, for operators A_i between them:
//   X_ij = sum_p scale (f_n - f_m) / (e_n - e_m) <n|A_i|m> conj(<n|A_j|m>),
// with the slope df/de for two bands of one energy.
#pragma once

#include <array>
#include <cstddef>
#include <memory>
#include <span>
#include <vector>

#include "dft/blas/blas.h"
#include "dft/core/device.h"
#include "dft/fft/fft.h"
#include "dft/hamiltonian/hamiltonian.h"
#include "dft/lapack/lapack.h"
#include "dft/scf/potentials.h"

namespace mdapy::dft {

// The logarithms of the determinants of 1 + X of one wave vector, a row for
// each pair of a cutoff and a frequency, the cutoffs the slower.
struct RpaDeterminants {
    std::vector<double> logarithm;  // ln det of the body, without the rows of q = 0
    std::vector<double> trace;      // tr X of the body
    std::vector<double> head;       // 9 each: 1 + X of the three first rows less what the wings screen; empty elsewhere
    std::vector<double> bare;       // 9 each: X of the three first rows alone
};

class Rpa {
public:
    // potentials: V of each spin on the grid (spins n1 n2 n3 values of the host)
    Rpa(const Lattice& lattice, const Int3& grid, double cutoff, std::vector<SpeciesProjectors> species,
        std::vector<Atom> atoms, std::span<const double> potentials, Kernels kernels);

    // Ultrasoft pseudopotentials and PAW datasets, of the spectrum of the
    // response alone: the overlaps (none for projectors without one, as the
    // orbitals of DFT+U, whose strengths go by spin) and, of each spin, the strengths of the
    // projectors (blocks as Hamiltonian::set_overlaps), and the pairs (left[e],
    // right[e]) of the columns of the projectors whose products
    //   P_e = conj(b_left) b'_right + conj(b_right) b'_left, once where they are one,
    // b and b' the projections of the two bands, the rows of begin_spectrum take
    void set_augmentation(std::vector<double> overlaps, std::vector<std::vector<double>> strengths,
                          std::span<const int> left, std::span<const int> right);

    // All eigenvalues of spin at k (fractions of the reciprocal vectors),
    // ascending. The lowest keep bands (all when negative) stay on the GPU as
    // those of slot, which is made when there is none. With an overlap S
    // those of H - e S, orthonormal with it.
    std::vector<double> solve(std::size_t slot, int spin, const Vec3& k, int keep);
    // The occupations (0 to 1) of the bands of a slot, from the lowest; those
    // not given are empty.
    void occupy(std::size_t slot, std::span<const double> f);
    // df/de of the bands of a slot, for add_transverse; zero where not given.
    void set_slopes(std::size_t slot, std::span<const double> slopes);
    // The bands kept of a slot, (bands, plane waves), for the tests.
    std::vector<Complex> bands(std::size_t slot) const;

    // The mesh: its k-points and how each is made from a solved one, the
    // index among the irreducible ones, and of each plane wave g of k (in the
    // order of make_sphere) the coefficient source[g] of the other times
    // phase[g], and its conjugate for an image by time reversal. The slot of
    // spin s and irreducible index i is s irreducible + i.
    void set_mesh(std::size_t irreducible);
    void add_point(const Vec3& k, std::size_t from, std::span<const int> source, std::span<const Complex> phase,
                   bool conjugate);

    // sum_p min(f_n, f_n') |rho_p(G)|^2 over the bands that hold electrons of
    // the pairs (first[i], second[i]) of points of the mesh, k + q = k_second +
    // shift: on exchange_grid(), which holds every product of two bands of the
    // mesh, the values on the host.
    Int3 exchange_grid() const;
    std::vector<double> exchange(int spin, std::span<const int> first, std::span<const int> second,
                                 std::span<const Int3> shifts);

    // A wave vector q: the components G of its response in the order of |q + G|,
    // 1 / |q + G| of each, the imaginary frequencies, and whether q is zero,
    // G = 0 then left out. X starts at zero. The matrices of the frequencies
    // others, complex, follow those of the imaginary ones.
    void begin(std::vector<Int3> components, std::vector<double> roots, std::vector<double> frequencies, bool zero,
               std::vector<Complex> others = {});
    // X += its sum over the pairs of points of a spin, scale before g D / (D^2 + w^2).
    void add(int spin, std::span<const int> first, std::span<const int> second, std::span<const Int3> shifts,
             double scale);
    // X of every frequency (frequencies, size(), size()), Hermitian, and what
    // other processes made of it put in its place.
    std::size_t size() const noexcept { return components_.size() + extra_; }
    std::vector<Complex> matrices() const;
    void set_matrices(std::span<const Complex> x);
    // of q = 0, 4 pi sum_p scale g Re(conj(<n|v_a|n'>) <n|v_b|n'>) / D, what the
    // transitions take of the sum rule of the plasma frequency
    const std::array<double, 9>& transitions() const noexcept { return transitions_; }
    // For each cutoff the first counts[c] components times windows[c
    // components + g], and for each of the frequencies chosen.
    RpaDeterminants determinants(std::span<const int> counts, std::span<const double> windows,
                                 std::span<const int> chosen);

    // W = t ((1 + t X t)^-1 - 1) t of every frequency for the windows t of each
    // cutoff (as determinants takes them), and of these the sums over the
    // cutoffs by the rows of combinations (sums, cutoffs), which stay on the
    // GPU; X is given up. At q = 0 W is its average over the directions (d, 4), unit vectors
    // and their weights, and the tensors 1 + X of the three first rows less what
    // the wings screen come back, (cutoffs, frequencies, 3, 3) by columns.
    std::vector<Complex> screen(std::span<const int> counts, std::span<const double> windows,
                                std::span<const double> combinations, std::span<const double> directions);
    // The bands [from, from + count) of a point of the mesh, and the pair of it
    // with another, k + q = k_second + shift.
    struct States {
        int spin = 0, first = 0, second = 0;
        Int3 shift{};
        int from = 0, count = 0;
    };
    // The real part of M of the states with every band of the second point, of
    // the sums that screen left: (imaginary frequencies, sums, bands, states),
    // and with the bands [low, high) alone (others, sums, high - low, states).
    // The q of the states is an image of that of screen: its components are in
    // the order of the others, and rho, conjugated or not, takes a phase each.
    struct Elements {
        std::vector<double> imaginary, others;
    };
    Elements elements(const States& states, std::vector<Int3> components, std::span<const Complex> phases,
                      bool conjugate, int low, int high);
    // sum_m sum_G v(G) |rho(G)|^2 of each state over the bands m of the second
    // point that hold electrons, v on exchange_grid().
    std::vector<double> exchange_of(const States& states, std::span<const double> v);
    // <n|v|n> of bands of a point, v on the grid of the potential.
    std::vector<double> expectations(const States& states, std::span<const double> v);

    // The same of the spectrum of the response at q: its components G in any
    // order, and the nodes of energy, ascending from zero. matrices() is then A
    // of every node, without the Coulomb interaction. With pairs (rows, pairs of
    // set_augmentation) by columns, each row f has sum_e pairs_fe P_e more, and
    // the rows beyond the components are that alone.
    void begin_spectrum(std::vector<Int3> components, std::vector<double> nodes, std::span<const Complex> pairs = {});
    // A += its sum over the pairs of points of a spin, a scale for each.
    void add_spectrum(int spin, std::span<const int> first, std::span<const int> second, std::span<const Int3> shifts,
                      std::span<const double> scales);
    // sum_j c_fj A(E_j) of each row f of the coefficients (rows, nodes):
    // (rows, size(), size()).
    std::vector<Complex> combine(std::span<const Complex> coefficients);

    // The transverse response of operators A_i at q, zero at first: of the
    // components G as of begin, <n|A_i|m> = sum_G functions_iG rho(G) + sum_e
    // pairs_ie P_e, (operators, components) and (operators, pairs of
    // set_augmentation), by columns; pairs may be empty.
    void begin_transverse(std::vector<Int3> components, std::span<const Complex> functions,
                          std::span<const Complex> pairs = {});
    // X += its sum over the pairs of points, spin 0 at the first and spin 1 at
    // the second, a scale for each; and X (operators, operators) by columns.
    void add_transverse(std::span<const int> first, std::span<const int> second, std::span<const Int3> shifts,
                        std::span<const double> scales);

    // sum_n f_n <n|d2H/dk_a dk_b|n> of the bands of a slot at k, (3, 3), from
    // differences of the velocity in a vector potential.
    std::array<double, 9> curvature(std::size_t slot, int spin, const Vec3& k);

private:
    struct Slot {
        DeviceArray<Complex> bands;  // (plane waves, kept)
        std::size_t waves = 0;
        int kept = 0, held = 0;  // held: the bands from the lowest up to the last that holds electrons
        std::vector<double> energies, occupations, slopes;
    };
    struct Point {
        Vec3 k{};
        std::size_t from = 0;
        bool conjugate = false;
        std::vector<Int3> miller;
        DeviceArray<int> source;
        DeviceArray<Complex> phase;
    };
    const Slot& slot_of(int spin, const Point& p) const;
    void set_potential(int spin);
    // the bands [first, first + count) of a point, as plane waves of its own
    void turned(const Slot& s, const Point& p, int first, int count, Complex* out);
    // and in the boxes of a transform, its plane waves moved by -shift
    void in_boxes(const Slot& s, const Point& p, const Int3& shift, int first, int count, Fft& fft, Complex* boxes);
    void set_components(std::vector<Int3> components);
    // <beta|n> (projectors, kept) of the bands of a point up to count
    void projected(const Slot& s, const Point& p, int count, DeviceArray<Complex>& out);
    // visit(point, second point, slot, second slot, bands from, count, bands
    // of the second from, count, rho) for each block of the pairs of bands of
    // the points i: rho (components, pairs), the bands of the first the faster
    // (of the bands given of the first, or of those that hold electrons; of
    // the second, all that are kept or those of others)
    enum class Part { held, empty, kept };
    struct Bands {
        int from = 0, count = -1;  // a count below 0: those of the part
        Part part = Part::held;
    };
    static Bands range(const Bands& bands, const Slot& s);
    template <class Visit>
    void each_pairs(int spin, std::span<const int> first, std::span<const int> second, std::span<const Int3> shifts,
                    Visit&& visit, Bands bands, Bands others, int other_spin);
    template <class Visit>
    void each_pairs(int spin, std::span<const int> first, std::span<const int> second, std::span<const Int3> shifts,
                    Visit&& visit, Bands bands) {
        each_pairs(spin, first, second, shifts, std::forward<Visit>(visit), bands, Bands{.part = Part::kept}, spin);
    }
    template <class Visit>
    void each_pairs(int spin, std::span<const int> first, std::span<const int> second, std::span<const Int3> shifts,
                    Visit&& visit) {
        each_pairs(spin, first, second, shifts, std::forward<Visit>(visit), Bands{});
    }
    void check(const States& states) const;
    static std::vector<std::int64_t> places(const std::vector<Int3>& miller, const Int3& shift, const Int3& grid);

    Lattice lattice_;
    Int3 grid_;
    double cutoff_;
    Kernels kernels_;
    Hamiltonian h_;
    Blas blas_;
    Lapack lapack_;
    std::unique_ptr<Fft> exchange_fft_;  // of exchange_grid()
    std::vector<double> potentials_;
    std::size_t points_ = 0;  // of the grid
    int spin_ = -1;           // of the potential in h_
    std::vector<Slot> slots_;
    std::size_t irreducible_ = 0;
    std::vector<Point> mesh_;
    int largest_[3] = {0, 0, 0};  // the largest Miller indices of the mesh

    std::vector<Int3> components_;
    std::vector<double> roots_host_, frequencies_;
    std::size_t extra_ = 0;  // 3 at q = 0
    std::unique_ptr<Fft> pair_fft_;  // the smallest grid on which the response is right
    DeviceArray<Complex> x_;         // (size, size, frequencies)
    DeviceArray<double> roots_;
    std::vector<Complex> others_;  // the complex frequencies after frequencies_
    DeviceArray<Complex> screened_;  // (components, components, sums, frequencies) of screen
    std::size_t sums_ = 0;
    std::array<double, 9> transitions_{};
    DeviceArray<Complex> coefficients_;

    std::vector<double> overlaps_;                 // empty without an augmentation
    std::vector<std::vector<double>> strengths_;  // of each spin
    DeviceArray<int> left_, right_;
    DeviceArray<Complex> pair_rows_;  // (rows, pairs) of begin_spectrum, or none
    DeviceArray<Complex> operators_;  // (operators, size()) of begin_transverse
};

// The kernel of exchange and correlation between the components exp(i(q+G).r)
// of the density, K_(s' G')(s G) = (1 / Omega) int exp(-i(q+G').r) dv_s' / dn_s
// exp(i(q+G).r), of the functional of potentials at the densities rho (spins x
// points, on the device): (spins n, spins n) by columns, in hartree bohr^3.
std::vector<Complex> exchange_correlation_kernel(Potentials& potentials, const double* rho, int spins, const Vec3& q,
                                                 std::span<const Int3> components);

}  // namespace mdapy::dft
