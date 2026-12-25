// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The response of the bands to the displacements of the atoms with a wave
// vector q, and the part of the electrons in the dynamical matrix at q, by
// density-functional perturbation theory (Baroni, de Gironcoli, Dal Corso and
// Giannozzi, Rev. Mod. Phys. 73, 515 (2001); with a smearing, de Gironcoli,
// Phys. Rev. B 51, 6773 (1995)), as Quantum ESPRESSO's ph.x: without spin or
// with collinear spins, norm-conserving pseudopotentials, the complex bands of
// every k-point of a mesh and of every k+q on one process, in hartree atomic
// units. What follows is written without spin, two electrons a band; with two
// spins the bands of each spin s respond in its own potential, one electron a
// band (every 4 below a 2 summed over the spins, every 2 of the second
// derivatives a 1),
//   dV_Hxc,s = V_H[dn_up + dn_dn] + sum_s' K_xc,ss'[dn_s' + dn_c / 2],
// the core term sum_s int conj(dV_xc,s) dn_c / 2, the second derivatives with
// the whole density and the mean of V_xc of the spins, and one shift of the
// Fermi level, -int (dn_up + dn_dn) / N(E_F), for both.
// The atom I of the cell at R moves by u_Ia exp(iq.R) along a. Of each of
// these 3 N perturbations p = (I, a), with periodic parts on the grid:
//   dV_loc^p(G) = -i (q+G)_a V_s(|q+G|) exp(-i (q+G).tau_I), the core charge
//     dn_c^p likewise, and of the projectors
//   dV_nl^p psi_k = sum_jl of I [d beta_j(k+q) D_jl <beta_l|psi_k>
//     + beta_j(k+q) D_jl <d beta_l|psi_k>], d beta(k+G) = -i (k+G)_a beta(k+G);
//   (H_k+q - e_kv + alpha P^k+q) dpsi_kv = -(f_kv - P_kv) (dV^p + dV_Hxc^p) psi_kv,
//     P_kv = sum_m b_vm |psi_k+q,m><psi_k+q,m|: of an insulator f = 1 and b = 1
//     on its full bands; with a smearing f the occupation and b that of de
//     Gironcoli, as Quantum ESPRESSO's orthogonalize;
//   dn^p = (4 / Omega) sum_k w_k sum_v conj(psi_kv) dpsi_kv, with a smearing
//     at q = 0 the shift of the Fermi level dE_F = -int dn^p / N(E_F) times
//     the local density of states at E_F more;
//   dV_Hxc^p = V_H[dn^p] + K_xc[dn^p + dn_c^p] (Potentials::respond_q), until
//     it is the same in and out (Anderson's mixing).
// The dynamical matrix of the electrons, D(p, p') = d2E / du_p^* du_p' per cell:
//   4 sum_k w_k sum_v <dpsi^p_kv|(dV_loc^p' + dV_nl^p') psi_kv>
//   + int conj(K_xc[dn^p + dn_c^p]) dn_c^p'
//   + delta_II' [int n d2V_loc/du_a du_b + sum_kv w f <psi|d2V_nl/du_a du_b|psi>
//                + int V_xc d2n_c/du_a du_b],
// the last line the same at every q. The ions (Ewald) add theirs.
//
// With symmetry (PhononSymmetry): a group of operations x -> W x + w of the
// crystal that take q to itself, or to -q and are then joined with time
// reversal, each to within a reciprocal lattice vector. The k-points given
// are the irreducible ones of the mesh under it, k and (-)W^-T k one, with
// the weights of their stars; only the atoms of PhononInput::solve are
// displaced, a set that the group keeps, and their rows of D come out, the
// sums over the irreducible k-points alone: the caller carries them through
// the operations and averages. Here the group makes the change of the
// density whole at each step: with C the operation on Cartesian vectors, I
// the image of atom J in the cell moved by L, and G0 = (-)W^-T q - q,
//   dn^(I a)(G) = 1/N sum_S exp(iq.L) exp(-i (G + q).w) sum_b C_ab
//                 dn^(J b)(W^T (G - G0)),
// with time reversal the conjugate of dn^(J b)(-W^T (G + G0)), on the G
// with |q + G| within the cutoff of the density, which the products of the
// bands of k and of k + q fill and the group keeps.
#pragma once

#include <array>
#include <complex>
#include <cstdint>
#include <functional>
#include <vector>

#include "dft/core/device.h"
#include "dft/hamiltonian/hamiltonian.h"
#include "dft/lattice/lattice.h"
#include "dft/scf/augmentation.h"
#include "dft/scf/occupations.h"
#include "dft/scf/potentials.h"

namespace mdapy::dft {

struct PhononOptions {
    // of the root mean square of dV_out - dV_in on the grid, hartree (of two
    // spins the root of the sum of the mean squares of both)
    double tolerance = 1e-10;
    int max_iterations = 100;
    double mixing = 0.7;  // the share of the residual
    // of Anderson's mixing: two vectors of the potential on the host a step and
    // a perturbation. With 8, eight atoms of ferromagnetic iron off their sites
    // did not converge in 100 steps, with 30 in 42
    int history = 30;
    // perturbations solved together, 0 for all; with symmetry whole atoms that
    // the operations take to one another
    int batch = 0;
    // the bands of each step to this share of the last residual of the
    // potential (the norm of their residual, hartree), 1e-2 at most, times
    // the square of the shortest q + G in bohr^-1 where that is below 1. The
    // mixing takes the changes of the bands as exact: solved to a tenth of the
    // residual it wanders for polar SiC and for silicon (100 steps), to a
    // hundredth it still stalls at some wave vectors (34 steps where a
    // thousandth takes 22), and the conjugate gradients saved cost as much.
    // The Hartree potential of their error grows as 4 pi / |q + G|^2: at q =
    // (0, 0, 1/2) of wurtzite SiC, 0.33 bohr^-1, a thousandth takes 54 to 74
    // steps with plateaus of the length of the history and a ten-thousandth 20
    double solver = 0.001;
    // the k-points whose equations are solved in one launch: -1 for as many
    // as fit when the columns of one do not fill the GPU and else one, 0 or
    // 1 for one, more for that many at most
    int together = -1;
    // keep the changes of the potential: PhononResult::potential
    bool keep = false;
};

// The displacement (bohr, 0.01 angstrom) by which the density of a spin may
// cross zero for crossing
constexpr double kCrossingReach = 0.018897261;

struct PhononResult {
    // (3 N, 3 N) complex row by row as pairs (re, im), the rows and columns 3 I
    // + a, hartree / bohr^2: the part of the electrons, the rows of the atoms
    // displaced; with symmetry, their sums over the k-points given
    std::vector<double> dynamical;
    int iterations = 0;         // of the slowest batch
    double residual = 0.0;      // the largest last root mean square of dV_out - dV_in
    std::vector<double> residuals;  // of each step of the first batch
    double crossing = 0.0;  // the largest Potentials::crossing of a displacement, kCrossingReach
    // of conjugate gradients: of each launch the steps of its slowest column,
    // times its k-points
    int solver_iterations = 0;
    bool converged = false;
    // PAW: the largest difference between the two orders of the second
    // derivative of the one-center energy by the occupations, hartree
    double one_center_asymmetry = 0.0;
    // with PhononOptions::keep, (3 N, spins, points) complex as pairs (re,
    // im), hartree / bohr: the periodic part of dV_Hxc^p, at q = 0 less the
    // shift of the Fermi level, from which the bands of a metal are counted
    std::vector<double> potential;
    // with PhononInput::sphere_offsets, (3 N, spheres) complex as pairs: of
    // each displacement the sum of the weights with dn_up^p - dn_dn^p at the
    // points of each sphere, 1 / bohr^3 / bohr; zero for the atoms not displaced
    std::vector<double> moments;
    // with PhononInput::screened, (spins, K, 3 N, bands of k, bands of k + q)
    // complex as pairs, hartree / bohr
    std::vector<double> elements;
};

// The operations of PhononInput::symmetry on the changes of the density.
struct PhononSymmetry {
    int operations = 0;  // none without symmetry
    // the components kept, those of |q + G| within the cutoff of the density:
    // where each is in the box of the grid, and its Miller indices (n, 3)
    std::vector<std::int64_t> targets;
    std::vector<int> miller;
    // (operations, n) where the component each takes its value from is in
    // the box, -1 outside the kept ones
    std::vector<std::int64_t> maps;
    // of each operation 13 values: C on Cartesian vectors row by row, w in
    // fractions of the cell vectors, and 1 with time reversal, else 0
    std::vector<double> turns;
    // (operations, atoms) the atom each takes to atom I, and exp(iq.L) of
    // it as (re, im)
    std::vector<int> sources;
    std::vector<double> phases;
    // ultrasoft: of each operation the rotations M of the real harmonics of l
    // = 0 ... lmax, as SymmetryInput::harmonics, (operations, their values),
    // and the angular momenta of the projectors of each atom
    std::vector<double> harmonics;
    std::vector<std::vector<int>> angular;
};

struct PhononInput {
    Hamiltonian* h = nullptr;   // of the bands of k+q; its potential is set here
    Hamiltonian* hk = nullptr;  // of the bands of k: another one of the same grid, or h itself at q = 0
    Potentials* pot = nullptr;
    Lattice lattice;
    std::vector<Atom> atoms;
    Vec3 q{};  // fractions of the reciprocal vectors
    // the bands of each k-point, (plane waves, bands): the K k-points of the
    // mesh and, unless q is zero, after them each k + q; with two spins those
    // of spin up at every k-point, then those of spin down
    std::vector<DeviceArray<Complex>>* psi = nullptr;
    std::vector<Vec3> kpoints;        // K, or 2 K with the k + q
    std::vector<double> weights;      // of the K k-points, summing to 1
    std::vector<double> eigenvalues;  // (spins, k-points, bands)
    int bands = 0;
    // the lowest bands converged as far as the response needs them: those that
    // hold electrons must be among them; 0 for all
    int tight = 0;
    Smearing smearing = Smearing::Fixed;
    double sigma = 0.0, fermi = 0.0;
    std::vector<double> occupations;  // (spins, k-points, bands), of fixed occupations
    const double* density = nullptr;  // that of H on the grid, of each spin, on the device
    const double* local = nullptr;    // V_loc on the grid, on the device
    // the form factors of each species on the sphere of the density,
    // (species, n): of V_loc and of the core charge (empty without) at |G|,
    // and the same at |q + G|, there on the sphere of the fields of q: that
    // of the density at q = 0, else wave_sphere of these grids and cutoffs
    std::vector<double> local_factors, core_factors, local_q, core_q;
    Int3 grid{}, smooth_grid{};
    double density_cutoff = 0.0, smooth_cutoff = 0.0;
    // the atoms displaced, in rising order; all when empty. The rows of the
    // others in PhononResult::dynamical are zero
    std::vector<int> solve;
    // With the bands on a smooth grid of their own (that of h and hk), the
    // potentials of that grid, whose sphere is the start of the sphere of
    // pot: the potentials reach the bands through it, and the densities of
    // the bands the dense grid; null with one grid
    Potentials* smooth = nullptr;
    // Ultrasoft: the augmentation of each species (no pairs for a
    // norm-conserving one), where the packed pairs of each atom start (atoms +
    // 1 values, the last their number), and the blocks (width, width) of the
    // bare strengths D0 and of the overlaps q of the atoms in turn; null
    // without. The strengths of the bands, D0 + int V_eff Q, are made here.
    const std::vector<SpeciesAugmentation>* augmentation = nullptr;
    std::vector<std::size_t> pair_offsets;
    std::vector<double> bare, overlaps;
    // PAW: the one-center energy and strengths D^1 - D~^1 (each spin, the
    // packed pairs of all atoms) of the occupations of the pairs (likewise),
    // and those strengths of the occupations of the bands given; null and
    // empty without. Their change with the occupations, by differences of
    // the callable, joins the change of the potential.
    std::function<double(const std::vector<std::vector<double>>&, std::vector<std::vector<double>>&)> one_center;
    std::vector<std::vector<double>> one_center_strengths;
    PhononSymmetry symmetry;
    // At q = 0 alone, without operations: the k-points given stand for
    // themselves and their opposites, with the weights of both. The bands of
    // -k are the conjugates of those of k (without spin or with collinear
    // spins), so that of what the two give the imaginary parts cancel: the
    // changes of the density and of the pairs and the matrix are real
    bool time_reversal = false;
    // Two spins: spheres of the grid of the density, whose weighted sums of
    // the change of the magnetization PhononResult::moments gives: the points
    // of sphere i from sphere_offsets[i] (their number last), each its place
    // on the grid and its complex weight. Empty for none
    std::vector<std::int64_t> sphere_offsets, sphere_points;
    std::vector<std::complex<double>> sphere_weights;
    // The elements of the electron-phonon coupling instead of the response:
    // with dV_Hxc^p of every displacement (PhononResult::potential of a
    // response at the same q, on any k-points),
    //   <psi_k+q,m|dV_loc^p + dV_nl^p + dV_Hxc^p|psi_k,n>
    // of the lowest tight bands n of k and m of k + q, held or empty:
    // PhononResult::elements alone. Norm-conserving, one grid, every atom.
    std::vector<double> screened;
};

PhononResult phonon(const PhononInput& input, const PhononOptions& options);

}  // namespace mdapy::dft
