// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// What the quasiparticle energies take from the class Rpa (rpa.h), of a cell
// whose only wave vector is Gamma: in real arithmetic, a quarter of the
// operations and half of the memory. Without a field that breaks time reversal
// the bands are real functions, so that in the cosines and sines
//   c_G = (|G> + |-G>) / sqrt 2,  s_G = (|G> - |-G>) / (i sqrt 2),  |0>,
// of half of the plane waves H is real and symmetric. The density of a pair of
// bands is real too, its components in the same functions sqrt 2 Re rho(G) and
// sqrt 2 Im rho(G), and the three limits of q = 0, imaginary of real functions,
// are real times i, which leaves the response what it is. So X(iw) is a real
// matrix, that of a complex frequency A + iB with both real, and
//   M_m(z) = w^T Re[(1 + X)^-1 - 1] w
// needs the real part of the screened interaction alone. Every number is that of
// Rpa; the matrices are turned by the cosines and sines.
#pragma once

#include <cstddef>
#include <memory>
#include <span>
#include <vector>

#include "dft/response/rpa.h"

namespace mdapy::dft {

class GammaRpa {
public:
    GammaRpa(const Lattice& lattice, const Int3& grid, double cutoff, std::vector<SpeciesProjectors> species,
             std::vector<Atom> atoms, std::span<const double> potentials, Kernels kernels);

    // As those of Rpa, a slot for each spin. k, the points and the shifts are
    // zero, or an invalid argument.
    std::vector<double> solve(std::size_t slot, int spin, const Vec3& k, int keep);
    void occupy(std::size_t slot, std::span<const double> f);
    void set_mesh(std::size_t irreducible);
    void add_point(const Vec3& k, std::size_t from, std::span<const int> source, std::span<const Complex> phase,
                   bool conjugate);
    Int3 exchange_grid() const;
    // components: whole shells, G and -G, in the order of |G|
    void begin(std::vector<Int3> components, std::vector<double> roots, std::vector<double> frequencies, bool zero,
               std::vector<Complex> others = {});
    void add(int spin, std::span<const int> first, std::span<const int> second, std::span<const Int3> shifts,
             double scale);
    // the matrices of the imaginary frequencies, then A and B of each other one,
    // (size(), size()) each
    std::size_t size() const noexcept { return 2 * half_.size() + 3; }
    std::vector<double> matrices() const;
    void set_matrices(std::span<const double> x);
    std::vector<Complex> screen(std::span<const int> counts, std::span<const double> windows,
                                std::span<const double> combinations, std::span<const double> directions);
    Rpa::Elements elements(const Rpa::States& states, std::vector<Int3> components, std::span<const Complex> phases,
                           bool conjugate, int low, int high);
    std::vector<double> exchange_of(const Rpa::States& states, std::span<const double> v);
    std::vector<double> expectations(const Rpa::States& states, std::span<const double> v);

private:
    struct Slot {
        DeviceArray<Complex> bands;  // psi(G) of half of the sphere (waves, kept), that of G = 0 real
        int kept = 0, held = 0;
        std::vector<double> energies, occupations;
    };
    // where the half sphere is in the spectra of real boxes, and -G of those on
    // the plane that holds both
    struct Places {
        DeviceArray<std::int64_t> box, partner;
    };
    const Slot& slot_of(const Rpa::States& states) const;
    const Slot& slot_of(int spin) const;
    void set_potential(int spin);
    Places places(const std::vector<Int3>& miller, const Int3& grid) const;
    void in_boxes(const Slot& s, const Places& at, int first, int count, Fft& fft, double* boxes);
    // visit(bands from, count, bands of the second from, count, rho) for each
    // block of pairs of the bands [from, from + count) with all: rho of the half
    // of the components (half, pairs), the first the faster
    template <class Visit>
    void each_pairs(const Slot& s, int from, int count, Visit&& visit);
    // <n|dH/dk|m> / i of the bands n that hold electrons with all, (held, kept)
    // for each direction
    std::vector<double> velocities(int spin);

    Lattice lattice_;
    Int3 grid_;
    double cutoff_;
    Kernels kernels_;
    Hamiltonian h_;
    Blas blas_;
    Lapack lapack_;
    std::vector<double> potentials_;
    std::size_t points_ = 0;
    int spin_ = -1;
    std::vector<Slot> slots_;
    Sphere whole_, sphere_;     // the plane waves, and the half of them
    std::vector<int> minus_;    // of each of the whole its G or -G in the half, -1 - index for -G
    std::vector<int> plus_;     // of each of the half its place in the whole
    Int3 largest_{};

    std::vector<Int3> components_, half_;
    std::vector<std::size_t> kept_;  // of each of half_ its place among components_
    DeviceArray<double> roots_;      // of each of half_, times sqrt 2
    std::vector<double> frequencies_;
    std::vector<Complex> others_;
    std::unique_ptr<Fft> pair_fft_, exchange_fft_;
    DeviceArray<double> x_;  // (size, size, frequencies + 2 others)
    DeviceArray<double> screened_;
    std::size_t sums_ = 0;
    DeviceArray<Complex> spectra_;
};

}  // namespace mdapy::dft
