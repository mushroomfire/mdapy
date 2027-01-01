// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The bands of a ground state carried in real time by the time-dependent
// equations of Kohn and Sham, the atoms moving at constant velocities, on one
// GPU, or on those of several processes that share the k-points, in hartree
// atomic units, norm-conserving, without spin or with collinear spins:
//   i d psi_b / dt = H[n(t), R(t)] psi_b,  n(t) = sum_b w_b |psi_b(t)|^2,
// the occupations those of the ground state, exchange and correlation those of
// the density at the time (adiabatic). A step is the exponential at its
// midpoint,
//   psi(t + dt) = exp(-i dt H(t + dt/2)) psi(t),
// the atoms where they are at t + dt/2 and V_Hxc there extrapolated from those
// of the last three times, (15 V_0 - 10 V_1 + 3 V_2) / 8; with corrections, the
// step is taken again from V_Hxc = (V(t) + V(t + dt)) / 2 of the density it led
// to, which converges to the implicit midpoint, the same backwards in time. The
// first steps, without three times behind them, are always corrected. The
// exponential is a sum of Chebyshev polynomials of H (chebyshev.h) on the
// spectrum that a few steps of Lanczos bound: applications of H alone, on
// blocks of bands, unitary to its tolerance, which the norms of the bands
// show. The k-points of a cell of few plane waves are worked on together, as
// dense matrices (many_k.h).
//
// The energy is that of the self-consistent field without its term of the
// smearing,
//   E = sum_b w_b <psi_b|H|psi_b> - int V_Hxc n + E_H + E_xc + E_Ewald,
// and dE/dt = -sum_I F_I . v_I with the forces F_I of Hellmann and Feynman on
// the atoms, as the plane waves stay where they are and the potential on the
// grid is the derivative of the energy on it. The k-points are those of a
// whole mesh: moving atoms break the symmetry of k and -k.
//
// In a uniform vector potential A(t), the 1/c in it, that is in a field E =
// -dA/dt (Hamiltonian::set_vector_potential), the energy is that of H[A] and
//   dE/dt = P . dA/dt,  P = dE/dA = sum_b w_b <psi_b|dH/dA|psi_b>,
// P the momentum of the electrons with the commutator of the projectors, -P /
// volume the density of the electric current. The k-points then are those of a
// mesh that the operations of the crystal that keep A leave, and the density
// is made symmetric under them.

#pragma once

#include <cstddef>
#include <memory>
#include <vector>

#include "dft/core/device.h"
#include "dft/core/group.h"
#include "dft/hamiltonian/hamiltonian.h"
#include "dft/hamiltonian/many_k.h"
#include "dft/lattice/lattice.h"
#include "dft/scf/ewald.h"
#include "dft/scf/ions.h"
#include "dft/scf/potentials.h"
#include "dft/scf/symmetry.h"
#include "dft/xc/xc.h"

namespace mdapy::dft {

struct PropagationInput {
    Lattice lattice;
    Int3 grid{};                  // of the bands and of the density
    double cutoff = 0.0;          // of the bands, hartree
    double density_cutoff = 0.0;  // of the density, hartree
    std::vector<SpeciesProjectors> species;
    std::vector<Atom> atoms;       // at time zero
    std::vector<double> charges;   // the valence charge of each atom
    std::vector<Vec3> velocities;  // of each atom, fractions of the cell vectors per atomic unit of time
    std::vector<Vec3> kpoints;     // fractions of the reciprocal vectors
    std::vector<double> weights;   // adding up to one
    // the form factors (species, n) on the sphere of the density, of V_loc and
    // of the core charge (empty without)
    std::vector<double> local_factors, core_factors;
    Functional functional = Functional::PbePw;
    int spins = 1;                 // 1, or 2 for collinear spins
    double tolerance = 1e-10;      // of each exponential
    bool frozen = false;           // V_Hxc stays that of the start: independent electrons, no energy
    bool carried = true;           // the projectors of an atom with its motion (Hamiltonian::set_velocities)
    SymmetryInput symmetry;        // that keeps A(t), of atoms at rest; the k-points are irreducible under it
    Kernels kernels = Kernels::Mdapy;
    // k-points of up to this many plane waves are worked on together
    // (many_k.h), the matrices of a group in at most these bytes
    int dense_waves = 1800;
    std::size_t dense_bytes = std::size_t{1} << 30;
    // The processes that share the rows, as those of a band group (group.h):
    // each gives the occupations of its own rows alone, none of the others,
    // and all of them make every call together.
    int group_rank = 0, group_size = 1;
    BandGroup::Sum group_sum;
    BandGroup::Exchange group_exchange;
    BandGroup::Gather group_gather;
    BandGroup::Barrier group_barrier;
    bool group_device = false;
    std::vector<char> group_nccl;
};

struct PropagationEnergies {
    double energy = 0.0;  // the sum of the parts
    double one_electron = 0.0, hartree = 0.0, xc = 0.0, ewald = 0.0;
    double electrons = 0.0;   // sum_b w_b <psi_b|psi_b>
    double norm_error = 0.0;  // the largest | <psi_b|psi_b> - 1 |
    std::vector<double> forces;  // (atoms, 3) of the electrons and the ions, hartree / bohr
    Vec3 momentum{};             // P = dE/dA, of the k-points given; not yet symmetric
    std::vector<double> motion;  // (atoms, 3) dE/dv of the velocities that the projectors carry
};

class Propagation {
public:
    // bands of each spin s and k-point k, at s nk + k, (plane waves, count) by
    // columns in the order of the plane waves of the Hamiltonian, and their
    // occupations (fractions of a full band, count of them)
    Propagation(PropagationInput input, std::vector<DeviceArray<Complex>> bands,
                std::vector<std::vector<double>> occupations);

    // One step of dt (atomic units of time, negative backwards), corrected
    // corrections times or more (see above).
    void advance(double dt, int corrections);
    // The same in a vector potential of middle at the midpoint of the step and
    // of end at its end.
    void advance(double dt, int corrections, const Vec3& middle, const Vec3& end);
    // The vector potential now, that of the steps without one of their own.
    void set_vector_potential(const Vec3& a) { a_ = a; }
    const Vec3& vector_potential() const noexcept { return a_; }
    // The velocities of the atoms from now on, fractions of the cell vectors
    // per atomic unit of time.
    void set_velocities(const std::vector<Vec3>& velocities);
    // The energy and, where asked, the forces and the momentum now, with
    // motion also dE/dv of the atoms.
    PropagationEnergies measure(bool forces = true, bool momentum = false, bool motion = false);
    // The electrons that left the bands phi_j they started in, bands of each
    // row on the device as those of the constructor:
    //   sum_j max(0, w_j - sum_i w_i |<phi_j|psi_i>|^2),
    // which means something where A is that of the start.
    double excited(std::size_t row, const Complex* start);
    // the sum of x over the processes
    double over_processes(double x) const {
        if (group_.shared()) group_.sum_host(&x, 1);
        return x;
    }

    double time() const noexcept { return time_; }
    int applications() const noexcept { return applications_; }  // of H, in the last step, to each band
    std::vector<Vec3> positions(double time) const;  // fractions of the cell vectors
    const std::vector<double>& density();            // (spins, points), on the host
    std::size_t rows() const noexcept { return bands_.size(); }
    std::size_t plane_waves(std::size_t row) const {
        const std::size_t count = occupations_.at(row).size();
        return count == 0 ? 0 : bands_.at(row).size() / count;
    }
    std::size_t points() const noexcept { return points_; }
    const DeviceArray<Complex>& bands(std::size_t row) const { return bands_.at(row); }

    // What a run that stopped goes on from besides its bands: the time, and
    // V_Hxc at the times known, newest first, (known, spins, points), of steps
    // of history_step().
    std::vector<double> history() const;
    int known() const noexcept { return known_; }
    double history_step() const noexcept { return last_dt_; }
    void restore(double time, double history_step, int known, const std::vector<double>& history);

private:
    std::size_t spin_of(std::size_t row) const noexcept { return row / input_.kpoints.size(); }
    std::size_t k_of(std::size_t row) const noexcept { return row % input_.kpoints.size(); }
    // the velocities of input_ to the projectors, and what they move
    void take_velocities();
    // the atoms at a time: the projectors, V_loc and, where asked, the core charge
    void place(double time, bool core);
    // the density of the bands into rho_, its potential into hxc and its energies
    void potential_of_bands(DeviceArray<double>& hxc);
    // V_loc + the sum of factors of up to three V_Hxc of spin s into veff_
    void combine_potential(std::size_t s, const double* const* hxc, const double* factors);
    // the same to the Hamiltonian
    void set_potential(std::size_t s, const double* const* hxc, const double* factors);
    // psi = exp(-i dt H) psi of the k-point and the potential set
    void exponential(std::size_t row, double dt);
    // psi = exp(-i dt H) psi of size numbers, apply(in, out) out = H in, of a
    // spectrum within low and high
    template <class Apply>
    void chebyshev(Apply&& apply, Complex* psi, std::size_t size, double low, double high, double dt);
    // the forces of the density on V_loc and the core charge, and of the ions
    void add_local_forces(std::vector<double>& forces);
    // the bounds of the spectrum of the k-point and the potential set
    void bound(std::size_t row);
    // whether the vector potential has moved the spectrum by half of the margin
    // since its bounds were found
    bool left_bounds(const Vec3& a) const;
    // the same of the k-points worked on together: whether they are, and their
    // steps, density and measure
    bool together() const noexcept { return many_ != nullptr; }
    std::vector<const Complex*> bands_of(const std::vector<std::size_t>& rows) const;
    void advance_together(double dt, const Vec3& a, const double* const* hxc, const double* factors, bool bounds);
    double measure_together(PropagationEnergies& out, bool forces, bool momentum, bool motion);
    // int V_loc n
    double local_energy();

    PropagationInput input_;
    BandGroup group_;
    std::vector<DeviceArray<Complex>> bands_;
    std::vector<std::vector<double>> occupations_, weights_;  // weights_: k-point, 2 / spins and occupation
    Hamiltonian h_;
    Potentials pot_;
    Ions ions_;
    Symmetrizer symmetrizer_;
    std::unique_ptr<ManyK> many_;
    std::vector<std::vector<std::size_t>> groups_;  // of many_, the rows of each
    Vec3 a_{}, bounded_a_{};  // the vector potential now, and that of the bounds
    bool moving_ = false;     // some atom
    std::size_t points_ = 0;
    bool core_moves_ = false;
    double turned_ = 0.0;  // the time since when the velocities are those of input_, its atoms where they were then
    double placed_ = 0.0;  // the time of the atoms of h_ and ions_
    bool any_placed_ = false;
    bool ions_known_ = false;  // the sum of Ewald, of atoms at rest
    EwaldResult ions_sum_;
    double time_ = 0.0, last_dt_ = 0.0;
    int known_ = 0;  // times whose V_Hxc is held in hxc_, newest first
    std::vector<DeviceArray<double>> hxc_;
    PotentialEnergies parts_;  // of the density at time_
    DeviceArray<double> rho_, local_, veff_;
    std::vector<double> host_density_;
    std::vector<double> low_, high_;  // of the spectrum, of each row
    int steps_ = 0;                   // since the bounds were found
    int applications_ = 0;
    DeviceArray<Complex> next_, work_, sum_, components_, padded_;
};

}  // namespace mdapy::dft
