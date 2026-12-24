// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The augmentation charges of ultrasoft pseudopotentials on the sphere of the
// density, on the GPU. Of the projectors a = (p, m) of an atom, packed in
// pairs a <= b,
//   Q_ab(G) = sum_L (-i)^L Q^L_pq(|G|) sum_M c(l_a m_a, l_b m_b, L M) Y_LM(G),
// Q^L_pq the radial tables (4 pi / Omega) int r^2 Q^L(r) j_L(qr) dr every dq
// (radial.augmentation_tables) interpolated by Lagrange polynomials of four
// points, c the real Gaunt coefficients (angular.gaunt). The augmented density
// and the strengths of the projectors of the atoms I are
//   rho_aug(G) = sum_I sum_{a<=b} becsum^I_ab Q_ab(G) exp(-i G.tau_I),
//   D^I_ab = Omega sum_G Re[conj(V(G)) Q_ab(G) exp(-i G.tau_I)],
// becsum with 2 Re conj(<beta_a|psi>) <beta_b|psi> off the diagonal. The work
// goes by species and in blocks of G, the structure factors through GEMMs; Q is
// never kept for each atom.
// With a wave vector q (fractions of the reciprocal vectors), everything is
// taken at q + G instead, Q_ab(q + G) exp(-i (q + G).tau_I), for the periodic
// parts of functions exp(iq.r) times a periodic one: the changes of the
// augmentation as the atoms move with that wave vector, and its integrals
// with the changes of the potential (dft/response/phonon.h).

#pragma once

#include "dft/core/portable.h"

#include <array>
#include <vector>

#include "dft/blas/blas.h"
#include "dft/core/device.h"
#include "dft/hamiltonian/hamiltonian.h"
#include "dft/lattice/lattice.h"

namespace mdapy::dft {

struct SpeciesAugmentation {
    int functions = 0;             // projectors with their m, of one atom
    std::vector<int> pair_start;   // (pairs + 1) the first term of each pair a <= b
    std::vector<int> term_lm;      // the index L^2 + L + M of Y_LM
    std::vector<int> term_l;       // L
    std::vector<int> term_table;   // the table of Q^L_pq
    std::vector<double> term_coef;  // the Gaunt coefficient
    int lmax = 0;                  // the largest L
    double dq = 0.01;
    int points = 0;
    std::vector<double> tables;  // (tables, points)
    // (3, functions, functions) the dipoles of the charges about their atom
    // (augmentation.dipoles), of the responses to an electric field alone
    std::vector<double> dipoles;
    int pairs() const noexcept { return static_cast<int>(pair_start.size()) - 1; }
};

class Augmentation {
public:
    // starts (atoms) where the pairs of each atom start in becsum, of total
    // entries: those of the self-consistent field, whose atoms without
    // augmentation hold pairs too; without them the pairs of the atoms with
    // augmentation one after another
    Augmentation(const Lattice& lattice, const Sphere& sphere, const std::vector<Atom>& atoms,
                 std::vector<SpeciesAugmentation> species, Kernels kernels = Kernels::Mdapy,
                 const std::vector<std::size_t>& starts = {}, std::size_t total = 0, const Vec3& wave = Vec3{});
    ~Augmentation();
    Augmentation(const Augmentation&) = delete;
    Augmentation& operator=(const Augmentation&) = delete;

    bool any() const noexcept { return any_; }
    int pairs(int species) const { return species_[static_cast<std::size_t>(species)].pairs(); }
    // q_ab = Omega Q_ab(G = 0) of a species, (pairs), on the host
    std::vector<double> overlaps(int species) const;
    // rho(G) on the sphere, on the device, += the augmentation of becsum, on
    // the host: for each atom the pairs of its species, in the order of atoms.
    // Of ranks processes that share the work, rank adds that of its part of
    // the sphere alone, the G [n rank / ranks, n (rank + 1) / ranks).
    void add_density(const std::vector<double>& becsum, Complex* rho, int rank = 0, int ranks = 1);
    // the strengths Omega sum_G Re[conj(V(G)) Q_ab(G) exp(-i G.tau)] of V(G)
    // on the device, for each atom its pairs, on the host; of rank of ranks
    // the sum over its part of the sphere alone
    std::vector<double> strengths(const Complex* v, int rank = 0, int ranks = 1);
    // the forces (atoms, 3) of the augmentation in a potential V(G) on the
    // device: sum_ab becsum_ab Omega Re sum_G conj(V(G)) i G Q_ab(G) exp(-i G.tau)
    std::vector<double> forces(const Complex* v, const std::vector<double>& becsum, int rank = 0, int ranks = 1);
    // sum_I sum_ab becsum_ab sum_G Re[conj(V(G)) Omega dQ_ab(G)/d epsilon
    // exp(-i G.tau)] (xx yy zz yz xz xy), at fixed Miller indices: the change of
    // the augmentation in a strain, in the potential V(G) on the device. Both
    // of rank of ranks over its part of the sphere alone, as strengths.
    std::array<double, 6> strain(const Complex* v, const std::vector<double>& becsum, int rank = 0, int ranks = 1);
    // Q_ab(G) of one species at an atom at the origin, (pairs, n), on the host;
    // for the tests
    std::vector<Complex> components(int species);
    // rho(G) on the sphere, on the device, += sum_I sum_ab x^I_ab Q_ab(q + G)
    // exp(-i (q + G).tau_I) of complex x, for each atom its pairs as becsum,
    // on the host; times -i (q + G)_d with a Cartesian direction d >= 0, the
    // derivative by the position of the atom
    void add_density(const std::vector<Complex>& x, Complex* rho, int d = -1);
    // Omega sum_G conj(v(G)) Q_ab(q + G) exp(-i (q + G).tau_I) of v(G) on the
    // device, complex, for each atom its pairs, on the host: the conjugate of
    // the integral of the function exp(iq.r) v(r) with Q_ab of the atom; with
    // a, and b, >= 0 times -i (q + G)_a, and -i (q + G)_b, the derivatives by
    // the position of the atom
    std::vector<Complex> integrals(const Complex* v, int a = -1, int b = -1);
    // the wave vector q (fractions of the reciprocal vectors) of what follows
    void set_wave(const Vec3& wave);
    // of one species on the whole sphere, on the device: Q_ab(q + G), (n,
    // pairs) the pairs of each G together, and exp(-i (q + G).tau) of its
    // atoms (members), (n, atoms) likewise
    void tables(int species, Complex* q, Complex* phases);
    // Omega dQ_ab(q + G)/d epsilon_ab at a fixed volume (through q + G at
    // fixed Miller indices) of one species on the whole sphere, (n, pairs)
    // as tables, on the device
    void strain_tables(int species, int a, int b, Complex* out);
    // the atoms of a species, in the order of the atoms
    const std::vector<int>& members(int species) const { return members_[static_cast<std::size_t>(species)]; }
    // the largest |q + G| the radial tables of a species reach (1/bohr)
    double reach(int species) const;
    std::size_t size() const noexcept { return n_; }

private:
    // the first G of the part of rank of ranks
    std::size_t share(int rank, int ranks) const;
    void block_q(int species, std::size_t first, std::size_t count, Complex* out);
    void block_phases(int species, std::size_t first, std::size_t count, Complex* out);

    Lattice lattice_;
    std::size_t n_;
    std::vector<Atom> atoms_;
    std::vector<SpeciesAugmentation> species_;
    std::vector<std::vector<int>> members_;  // the atoms of each species
    std::vector<std::vector<std::size_t>> offsets_;  // where the pairs of each atom start in becsum
    std::size_t total_ = 0;                          // the entries of becsum
    bool any_ = false;
    Blas blas_;
    double wave_[3] = {0.0, 0.0, 0.0};
    DeviceArray<double> g_;  // (n, 3) Cartesian G, with the wave vector q + G
    DeviceArray<int> miller_;
    std::vector<int> miller_host_;
    struct Device {
        DeviceArray<int> pair_start, term_lm, term_l, term_table;
        DeviceArray<double> term_coef, tables;
        DeviceArray<double> tau;  // the fractional positions of its atoms
    };
    std::vector<Device> device_;
    DeviceArray<Complex> q_, phases_, work_, values_;
};

}  // namespace mdapy::dft
