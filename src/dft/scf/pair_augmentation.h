// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The augmentation of the pair densities of a hybrid functional with
// ultrasoft pseudopotentials (Hamiltonian::set_exchange_k), on the sphere of
// G of the exchange, centred on G = 0, on the grid of the bands. Of a target
// band i at k and held bands j at k', q = k - k',
//   rho_ji(G) += sum_I exp(-i (q + G).tau_I) sum_ab conj(b_j,Ia) b_i,Ib Q_ab(q + G),
// made as R_Ia(G) = exp(-i (q + G).tau_I) sum_b Q_ab(q + G) b_i,Ib once for
// the band, then R conj(b_j) for every j in one product; the strengths of the
// projectors of the band in the potentials V_ji = v rho_ji,
//   d_Ib = Omega sum_G exp(i (q + G).tau_I) sum_a conj(Q_ab(q + G)) Y_Ia(G),
//   Y_Ia(G) = sum_j w_j b_j,Ia V_ji(G).
// Q and the phases those of Augmentation, at q + G.

#pragma once

#include "dft/core/portable.h"

#include <array>
#include <memory>
#include <vector>

#include "dft/blas/blas.h"
#include "dft/core/device.h"
#include "dft/hamiltonian/hamiltonian.h"
#include "dft/lattice/lattice.h"
#include "dft/scf/augmentation.h"

namespace mdapy::dft {

class PairAugmentation final : public ExchangeAugmentation {
public:
    // the G of kinetic energy up to cutoff (hartree) on grid, the grid of the
    // bands, chosen in the cell basis if given (fixed Miller indices as the
    // cell strains); blocks the first projector and the width of each atom
    // (Hamiltonian::atom_blocks), its functions those of its species'
    // augmentation, or none
    PairAugmentation(const Lattice& lattice, const Lattice* basis, const Int3& grid, double cutoff,
                     const std::vector<Atom>& atoms, std::vector<SpeciesAugmentation> species,
                     const std::vector<int>& blocks, Kernels kernels = Kernels::Mdapy);
    ~PairAugmentation() override;
    PairAugmentation(const PairAugmentation&) = delete;
    PairAugmentation& operator=(const PairAugmentation&) = delete;

    const unsigned char* mask() const override { return mask_.data(); }
    void begin(const Vec3& q, const Complex* b) override;
    void add(const Complex* cb, int m, double scale, Complex* pairs) override;
    void collect(const Complex* potentials, const Complex* wb, int m) override;
    void finish(Complex* d, double weight, std::array<double, 6>* strain) override;
    // the G of the sphere
    std::size_t size() const noexcept { return n_; }
    // From now on, the forces of the augmentation moving with the atoms, of
    // the pairs of each band, times scale and the weight of the band, added
    // up: scale the fraction times f_max times the weight of the k-point;
    // 0 for none.
    void set_forces(double scale) noexcept { force_scale_ = scale; }
    // those added up, (atoms, 3) on the host: -dE_x/dtau at fixed bands,
    // +scale w_i Omega sum_G (q + G) Im sum_a R_Ia(G) conj(Y_Ia(G)); and the
    // sum cleared
    std::vector<double> forces();
    // PAW: the one-center Fock kernel of each species (paw.fock_kernel),
    // (pairs, pairs) of the pairs a <= b of its functions, empty for a species
    // without, and the exchange of the projections inside the spheres of the
    // atoms with it
    void set_fock(std::vector<std::vector<double>> kernels);
    bool fock() const noexcept { return fock_any_; }
    // of the held bands of one spin, the matrices of the atoms with a kernel,
    //   X_bd = sum_ac K_ab,cd sum_j w_j b_j,a conj(b_j,c),
    // block diagonal on the GPU for add_fixed
    void hold(const ExchangeBands& set);
    // d += X b
    void add_fixed(const Complex* b, int count, const double* weights, Complex* d) override;
    // of the last add_fixed, sum_j w_j Re(b_j^H X b_j): the part of the
    // expectation of the exchange inside the spheres, -it, which the volume
    // of the cell does not scale
    double fixed() const noexcept { return fixed_; }

private:
    Lattice lattice_;
    std::size_t n_ = 0, points_ = 0;
    int projectors_ = 0;
    std::vector<int> pairs_, widths_;                     // of each species
    std::vector<DeviceArray<int>> firsts_;               // of each species, the first projector of its atoms
    std::vector<DeviceArray<int>> atoms_;                // of each species, its atoms
    std::size_t atom_count_ = 0;
    double force_scale_ = 0.0;
    DeviceArray<double> gvec_, qg_, t_, forces_;  // G (n, 3); q + G (n, 3) column by column; (n, atoms); (atoms, 3)
    const Complex* b_ = nullptr;                 // the projections of the band of begin
    DeviceArray<Complex> dq_;                     // Omega dQ/d epsilon of a species
    DeviceArray<double> v_, ones_real_, sums_;    // (n, projectors), (n), (projectors)
    std::unique_ptr<Augmentation> augmentation_;
    Blas blas_;
    DeviceArray<std::int64_t> box_;   // (n) where each G is on the grid
    DeviceArray<unsigned char> mask_;  // (points)
    std::vector<DeviceArray<Complex>> q_, phases_;  // of each species, at the q of begin
    DeviceArray<Complex> r_, y_, e_, work_, ones_;
    double reach_ = 0.0;    // the largest |q + G| of the tables
    double largest_ = 0.0;  // the largest |G| of the sphere
    std::vector<int> blocks_, kinds_;             // of each atom: its first projector and width; its species
    std::vector<std::vector<double>> fock_;       // of each species, its kernel or none
    bool fock_any_ = false;
    DeviceArray<Complex> x_;  // (projectors, projectors) the X of the atoms
    double fixed_ = 0.0;      // see fixed()
};

}  // namespace mdapy::dft
