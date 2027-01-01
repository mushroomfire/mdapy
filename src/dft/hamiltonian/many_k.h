// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Norm-conserving Hamiltonians of many small k-points of one spin, worked on
// together. A GPU that takes a k-point of a small cell after the other spends
// its time between the kernels; here the bands of a few hundred k-points are
// padded with zeros to the same number of plane waves and of bands, and each
// Hamiltonian is a dense matrix,
//   H(G, G') = delta |k+G+A|^2 / 2 + V(G - G') + sum_ij <G|b_i> D_ij <b_j|G'>,
// whose product with the bands is one product of a batch. Up to some 1800
// plane waves that is faster than the transforms of the bands, as one matrix
// serves the two dozen products of a step in time. V(G - G') is taken from the
// potential on the grid of the bands with the differences modulo the grid, so
// that the operator is that of Hamiltonian to rounding.
//
// The k-points come in groups as large as the memory given for their matrices
// allows; the work arrays are those of one group.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "dft/blas/blas.h"
#include "dft/core/device.h"
#include "dft/core/kernels.h"
#include "dft/hamiltonian/hamiltonian.h"
#include "dft/lattice/lattice.h"

namespace mdapy::dft {

class ManyK {
public:
    // the k-points of one spin of a group, and of each the bands it takes
    // (more than none) and their weights
    struct Rows {
        std::vector<Vec3> kpoints;
        std::vector<std::vector<double>> weights;
    };
    // Of each: sum_b w_b times <psi|T|psi>, <psi|V_nl|psi>, <psi|psi>, and
    // <psi|dH/dA|psi>, the largest |<psi|psi> - 1|, the forces of V_nl on the
    // atoms (atoms, 3), and with the momentum <psi|dH/dv|psi> of the velocity
    // of each atom that its projectors carry.
    struct Sums {
        double kinetic = 0.0, nonlocal = 0.0, electrons = 0.0, norm_error = 0.0;
        Vec3 momentum{};
        std::vector<double> forces, motion;
    };

    // h: the Hamiltonian whose atoms, projectors, velocities and vector
    // potential the k-points take at each prepare
    ManyK(Hamiltonian& h, const Lattice& lattice, double cutoff, Kernels kernels);

    // The groups of the rows of one spin that together hold at most bytes of
    // matrices, as lists of their indices; rows of like numbers of bands
    // together. Rows without bands are in none.
    static std::vector<std::vector<std::size_t>> groups(const std::vector<std::size_t>& waves,
                                                        const std::vector<std::size_t>& bands, std::size_t bytes);

    std::size_t add(const Rows& rows);  // a group; its index
    void select(std::size_t group) { static_cast<void>(groups_.at(group)), current_ = group; }

    // The group that the calls below are of (as select), its projectors those of the atoms,
    // the velocities and the vector potential a of h; with slopes also their
    // derivatives along k.
    void prepare(std::size_t group, const Vec3& a, bool slopes = false);
    // The matrices, of the potential on the grid of the bands (V_loc + V_Hxc).
    void build(const double* potential);
    // The bands of each row, (its plane waves, its bands), into the padded
    // array (waves(), columns()), and back.
    void load(const std::vector<const Complex*>& bands, Complex* padded);
    void store(const Complex* padded, const std::vector<Complex*>& bands);
    // out = H in, each of count columns a k-point: (waves(), count, rows())
    void apply(const Complex* in, Complex* out, int count);
    // rho(r) += sum w |psi(r)|^2 / volume of the padded bands
    void add_density(const Complex* padded, double* rho);
    Sums measure(const Complex* padded, bool forces, bool momentum);

    std::size_t waves() const noexcept { return group().waves; }  // of a column, with the zeros
    int bands() const noexcept { return group().bands; }          // of each row, with those of zeros
    std::size_t rows() const noexcept { return group().sizes.size(); }
    std::size_t columns() const noexcept { return rows() * static_cast<std::size_t>(bands()); }
    std::size_t waves_of(std::size_t row) const { return static_cast<std::size_t>(group().sizes.at(row)); }

private:
    struct Group {
        std::vector<Vec3> kpoints;
        std::vector<int> sizes, counts;  // the plane waves and the bands of each row
        std::size_t waves = 0;
        int bands = 0;
        int window = 0;                   // the largest |m_1|
        std::size_t farthest = 0;         // the row of the largest |k+G|, for the reach of the tables
        std::vector<double> weights;      // (bands, rows), of bands of zeros zero
        DeviceArray<double> weights_device;
        DeviceArray<int> sizes_device, counts_device;
        DeviceArray<int> miller;          // (3, waves, rows)
        DeviceArray<std::int64_t> box;    // (waves, rows)
        DeviceArray<double> k;            // (3, rows)
    };
    const Group& group() const { return groups_.at(current_); }

    Hamiltonian& h_;
    Lattice lattice_;
    double cutoff_;
    Blas blas_;
    std::vector<Group> groups_;
    std::size_t current_ = 0;
    double a_[3] = {0.0, 0.0, 0.0};
    detail::ReciprocalCell cell_{};  // its k not used
    int projectors_ = 0;
    DeviceArray<Complex> beta_, slopes_;  // (waves, projectors, rows), and three of them
    DeviceArray<Complex> matrices_, scaled_, boxes_, moved_;
    DeviceArray<Complex> projections_, strengths_, derived_;
    DeviceArray<double> sums_;
    DeviceArray<Complex> pairs_;
    DeviceArray<const Complex*> from_;
    DeviceArray<Complex*> to_;
};

}  // namespace mdapy::dft
