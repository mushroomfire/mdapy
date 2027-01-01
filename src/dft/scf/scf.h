// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The self-consistent field of Kohn and Sham, without spin or with collinear
// spin, on one GPU, in hartree atomic units. Each step takes the input density rho_in, its
// potential V = V_loc + V_H + V_xc, the bands of every k-point by Davidson
// from those of the step before (random at the start), their occupations and
// output density rho_out, and the energy of Harris and Foulkes
//   E = sum_k w_k f_max sum_n f_n e_n - int V_Hxc rho_in + E_H[rho_in]
//       + E_xc[rho_in + rho_core] + E_Ewald - TS,
// the G = 0 term of V_loc (the alpha term) inside the eigenvalues. It stops
// when the Hartree energy of rho_out - rho_in and the change of the energy are
// both below their tolerances; otherwise Pulay's mixing gives the next rho_in.
// With spin, each channel has its bands and potential V_loc + V_H + V_xc,s,
// one Fermi level holds the electrons of both, and the total density and the
// magnetization m = rho_up - rho_down are mixed together.
// At the end, the forces of the bands on the ions: the local term of rho_out,
// that of the projectors, and that of the core charge in V_xc of the last
// rho_in, the derivatives of that energy with the bands fixed; with the form
// factors of the free atoms, plus the correction of Quantum ESPRESSO for the
// change of rho_in with the atoms, taken as that of free atoms moving with
// them: -int (V_Hxc[rho_out] - V_Hxc[rho_in]) d rho_atom,I / d tau_I, so that
// the error of the forces is of second order in rho_out - rho_in. And, with the
// slopes of the form factors, dE/d epsilon of a homogeneous strain at fixed
// Miller indices of the energy of Kohn and Sham of the last bands and rho_out
// (Nielsen and Martin): the kinetic, local, projector, Hartree and
// exchange-correlation terms, with the gradients of GGA and the core charge.
// The last bands are those of V_in = V[rho_in], not of V_out = V[rho_out], and
// so not stationary in that energy: as they follow the strain it changes by
// int (V_out - V_in) d rho / d epsilon more, less what the projectors and the
// augmentation at fixed bands hold of it. The latter two are therefore taken in
// V_in, as the forces take them, and d rho / d epsilon as that of free atoms
// carried by the strain, sum_G (V_out - V_in)(G)* Omega d rho_atoms(G) / d
// epsilon at fixed Miller indices, with the polarization of the forces for the
// moments, so that the error left is the product of rho_out - rho_in and of
// what the free atoms miss of the true change.
// With PAW, the one-center terms of the atoms come of the input occupations
// of the projectors, becsum, mixed along with the density: their energy E^1
// and strengths D^1 - D~^1 in the Hamiltonian, and the energy above takes
// E^1 - sum D^1 becsum_in more.
// The bands are converged to a residual norm of 0.01 sqrt(E_H[rho_out -
// rho_in]) of the step before, 1e-2 at the start and never above that of the
// step before, divided by the square root of the occupation of the band in the
// step before (its share of the density goes with its occupation) and never
// above 1e-2.

#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <vector>

#include "dft/core/device.h"
#include "dft/core/group.h"
#include "dft/hamiltonian/hamiltonian.h"
#include "dft/lattice/lattice.h"
#include "dft/response/phonon.h"
#include "dft/scf/augmentation.h"
#include "dft/scf/band_store.h"
#include "dft/scf/mixer.h"
#include "dft/scf/occupations.h"
#include "dft/scf/paw.h"
#include "dft/scf/symmetry.h"
#include "dft/xc/xc.h"

namespace mdapy::dft {

struct ScfStep;

struct ScfInput {
    Lattice lattice;
    // the cell that chooses the plane waves, for differences at a fixed basis;
    // the lattice itself without
    bool has_basis = false;
    Lattice basis;
    Int3 grid{};                 // the density grid, also that of the bands without smooth_grid
    Int3 smooth_grid{};          // the grid of the bands, of 4 cutoff; zeros for grid
    double cutoff = 0.0;         // of the bands, hartree
    double density_cutoff = 0.0;  // of the density, hartree
    std::vector<SpeciesProjectors> species;
    std::vector<Atom> atoms;
    std::vector<Vec3> kpoints;  // fractions of the reciprocal vectors
    std::vector<double> weights;  // adding up to one
    bool gamma = false;           // real bands of the one k-point Gamma
    // MDAPY's own kernels where it has them, or the GPU libraries of the vendor
    Kernels kernels = Kernels::Mdapy;
    // Pools of processes (one GPU each): the pairs (spin, k-point) p = s nk + k
    // with p % ranks == rank are this one's; allreduce sums count doubles over
    // the pools in place (the densities, the occupations of the projectors,
    // the eigenvalues, the band energy, the forces and the stress of the
    // bands, and whether each has converged). Of ultrasoft and PAW species
    // each pool also takes a part of the work that would otherwise be the
    // same on every pool: of the augmentation, its strengths, forces and
    // strain a part of the G of the density, of the one-center terms a part of
    // the atoms, summed
    // likewise (with augmentation the density then on the sphere). One pool
    // without it.
    int rank = 0, ranks = 1;
    std::function<void(double*, std::size_t)> allreduce;
    // noncollinear: the direction of moments that all start parallel, the
    // axis of the smooth signed size of m in the gradients of GGA with
    // spin-orbit coupling (Potentials::compute_noncollinear); zero for none
    std::array<double, 3> spin_axis{};
    // noncollinear: the direction of moments that all start parallel, along
    // which the first bands are spin up and down (z without); zero for none
    std::array<double, 3> band_axis{};
    // noncollinear: the first moment of each atom, along which the spinors of
    // its pseudo-orbitals start up and down (along band_axis where zero); empty
    // for none
    std::vector<std::array<double, 3>> atom_axes;
    // A band group (dft/core/group.h): processes, one GPU each, that share the
    // plane waves of the bands of each pair of the pool in its solver, every
    // one of them a member of its own pool above; this one's rank among them,
    // their number, their sum, exchange, gather and barrier, and whether they
    // share a node, so that their GPUs pass the data directly. With several,
    // the pairs are solved one by one and in double precision throughout.
    int group_rank = 0, group_size = 1;
    BandGroup::Sum group_sum;
    BandGroup::Exchange group_exchange;
    BandGroup::Gather group_gather;
    BandGroup::Barrier group_barrier;
    bool group_device = false;
    // the identifier of an NCCL communicator of the group (nccl.h), empty
    // for none: the data passes by NCCL
    std::vector<char> group_nccl;
    // the form factors of each species on the sphere of the density, (species,
    // n): of V_loc, and of rho_core or empty without core charges
    std::vector<double> local_factors, core_factors;
    // their slopes d/d|G| at a fixed volume, for the stress; empty for none
    std::vector<double> local_slopes, core_slopes;
    // of a meta-GGA, the same of the kinetic energy density of the cores; empty
    // for none
    std::vector<double> core_tau_factors, core_tau_slopes;
    // the form factors of the free atoms, for the correction of the forces,
    // and their slopes, for that of the stress; empty for none
    std::vector<double> atom_factors, atom_slopes;
    // the augmentation of each species, none for a norm-conserving one (the
    // stress of ultrasoft species is not computed yet)
    std::vector<SpeciesAugmentation> augmentation;
    std::vector<double> density;  // the first rho_in(r) on the grid, up then down with spin
    // of a meta-GGA, the first kinetic energy density of each spin on the grid,
    // tau_s = (1/2) sum_b f_b |grad psi_b|^2 (as kinetic_density); empty for
    // Thomas and Fermi's of the first density
    std::vector<double> start_tau;
    // of a hybrid functional (HSE06, at Gamma): the occupations of the bands
    // of the last run (sets, k-points, bands, of one state each), whose bands
    // the state restarts from: the exact exchange of those bands, compressed,
    // stays fixed through the run; empty, those the state holds of a hybrid
    // run, whose bands are then the start (NoHybridStart when it holds none
    // that fits)
    std::vector<double> exchange_occupations;
    // of a hybrid on the irreducible k-points of the symmetry: the whole mesh
    // whose bands the exchange sums over, each wave vector q (fractions of the
    // reciprocal vectors) of the irreducible one k it is made from, q = s R^T
    // k + G0 by the operation x -> R x + t (R row by row, t fractions of the
    // cell), its bands u_q(x) = exp(-2 pi i G0 . x) u_k(R x + t), conjugated
    // for s = -1 (time reversal); empty for none (every k-point its own)
    struct ExchangeMesh {
        std::vector<Vec3> kpoints;
        std::vector<int> owner, sign;
        std::vector<std::array<int, 9>> rotation;
        std::vector<Vec3> translation;
        std::vector<Int3> shift;
        bool any() const noexcept { return !kpoints.empty(); }
    } exchange_mesh;
    // of a hybrid functional, the bands of a field before this run, whose exact
    // exchange stays as it is: a linear operator, that this run finds the
    // bands of at any k-points (a pass at the density of that field, at those
    // k-points or others). The k-points of the field with their weights (of
    // the irreducible ones those of mesh, which holds the whole mesh), and for
    // each spin and k-point, (s, k) at s nk + k, the plane waves, the
    // occupations of its first bands, of one state each, and their
    // coefficients (bands, components n); no k-points for none
    struct HeldExchange {
        std::vector<Vec3> kpoints;
        std::vector<double> weights;
        std::vector<std::vector<Int3>> millers;
        std::vector<std::vector<double>> occupations;
        std::vector<std::vector<Complex>> bands;
        ExchangeMesh mesh;
        bool any() const noexcept { return !kpoints.empty(); }
    } held_exchange;
    double ewald = 0.0;
    // PAW: the one-center terms of the atoms, from the occupations becsum of
    // each spin (the pairs a <= b of the projector functions of each atom, as
    // the augmentation packs them) to their energy E^1, filling the strengths
    // D^1 - D~^1 of each spin, packed likewise; empty for none. becsum holds
    // the first occupations.
    std::function<double(const std::vector<std::vector<double>>&, std::vector<std::vector<double>>&)> onecenter;
    // called on the thread of run_scf after each step, taken or tried back, with
    // the step and its number from 1 (a log of the run); empty for none
    std::function<void(const ScfStep&, int)> on_step;
    std::vector<std::vector<double>> becsum;
    // or the one-center data of each species (mesh 0 without PAW), for the
    // GPU's one-center terms when onecenter is empty
    std::vector<SpeciesOneCenter> paw;
    // DFT+U of Dudarev on the pseudo-orbitals of norm-conserving species: for
    // each species the index of its projector function that is the
    // pseudo-orbital (with D = 0) and U in hartree, -1 and 0 for none; empty
    // for no species. The first occupations of the orbitals then come in
    // becsum, as with PAW.
    std::vector<int> hubbard_function;
    std::vector<double> hubbard_u;
    // the operations of the crystal, the k-points then irreducible; none for
    // the identity alone
    SymmetryInput symmetry;
    // the dipole correction of a slab along the cell vector dipole_axis, its
    // sawtooth falling back in [start, start + width) of the fractions along
    // it, and the sum over the ions of Z_I saw(x_I) (Potentials::set_dipole);
    // -1 for none
    int dipole_axis = -1;
    double dipole_start = 0.0, dipole_width = 0.0, dipole_ions = 0.0;
    // the constraint of the moments of the atoms (Potentials::set_constraint):
    // the points of the sphere of each atom with their weights, the targets
    // and multipliers (Bohr magnetons, hartree / Bohr magneton) and the
    // strength (hartree / Bohr magneton^2); no targets for none
    std::vector<std::int64_t> sphere_offsets, sphere_points;
    std::vector<double> sphere_weights, constraint_targets, constraint_multipliers;
    double constraint_strength = 0.0;
};

struct ScfOptions {
    // 1, 2 for collinear spin, or 4 for noncollinear spin (as Quantum
    // ESPRESSO's nspin): bands of spinors, one set per k-point, each band one
    // electron, the density and the potentials (n, mx, my, mz) and (V, Bx, By,
    // Bz) on the grid and on the sphere alike
    int spins = 1;
    int bands = 0;  // per k-point and spin
    double electrons = 0.0;
    Functional functional = Functional::Pbe;
    Smearing smearing = Smearing::Gaussian;
    double sigma = 0.0;  // hartree
    // collinear spins of a fixed total moment (Bohr magnetons): (electrons +
    // total_magnetization) / 2 of spin up and the others of spin down, each
    // spin with its own Fermi level (occupy_fixed_moment)
    bool fixed_magnetization = false;
    double total_magnetization = 0.0;
    // an excited state of collinear spins of a fixed total moment with fixed
    // occupations, at one k-point: orbitals with occupations of their own
    // (occupy_followed), each a band of the state the run starts from, which
    // it needs. In every step the bands of largest overlap with them hold
    // their occupations (assign_followed), overlap with the bands of the start
    // in the first step and with those it finds in the later ones, in a level
    // of partners with those of the step before (turn_partners); without
    // follow, the bands of the start by their index. Empty for none
    std::vector<FollowedOrbital> followed;
    bool follow = true;
    MixingOptions mixing;
    double energy_tolerance = 1e-8;   // hartree, change of the energy
    double density_tolerance = 1e-9;  // hartree, E_H[rho_out - rho_in]
    int max_iterations = 100;
    int davidson_iterations = 100;  // per k-point and step
    int davidson_basis = 2;         // the largest basis, times the bands
    // host threads that solve the bands of the k-points side by side on the
    // GPU, each its own Hamiltonian and solver: 0 for as many as small cells
    // with many k-points use (up to 8), 1 for none
    int kpoint_threads = 0;
    // the bands of every spin and k-point kept in pinned memory of the host,
    // each copied to the GPU while it is solved or used (BandStore), so that
    // the GPU holds those of one k-point a thread: for many k-points whose
    // bands do not fit beside the rest. Not of band groups, hybrids, nor
    // with the dielectric response or phonons
    bool bands_on_host = false;
    // the residual norm of the bands of the first step, hartree: 0 for 1e-2,
    // or 1e-4 from the bands of the last run (a non-self-consistent pass at
    // the potential of a given density takes it tight)
    double first_tolerance = 0.0;
    // the bands that may hold electrons in the first step, the others solved
    // to the loose tolerance of empty bands: 0 for all
    int first_held = 0;
    // with spin, from the free atoms: the magnetization of the input density
    // (and of the occupations that are mixed) kept as it starts while the
    // total density settles, until the Hartree energy of the residual of the
    // total density is below hold hartree an atom, for at most hold_steps
    // steps; the history of the mixing then starts anew. 0 steps for none.
    // Not from the state of a run before, nor with adaptive damping.
    double hold = 0.0;
    int hold_steps = 0;
    // the free energy of the output of each step as well (ScfStep::output_energy)
    bool output_energies = false;
    // the kinetic energy density of the last bands, ScfResult::kinetic_density
    // (always with a meta-GGA)
    bool kinetic = false;
    // of a hybrid, the exact exchange made again from the bands instead of
    // kept from the start of the run: each time the density has converged in
    // the field of the last, until bands and exchange agree
    bool exchange_each_step = false;
    // of that, at Gamma, the pairs of bands in single precision but in the
    // last exchange the bands are solved in, the energy and the stress
    bool exchange_single = false;
    // with ScfInput::held_exchange, the change (hartree) of every eigenvalue
    // of the first first_held bands that ends the rounds of its operator
    // compressed on the bands and the bands solved with it
    double held_tolerance = 4e-8;
    // the response of the last bands to a homogeneous electric field
    // (dft/response/dielectric.h): ScfResult::dielectric and
    // force_derivatives, to dielectric_tolerance of the root mean square of
    // its change of the potential and, of PAW, of the one-center strengths,
    // these divided by their size over 1e-3 where it is larger (hartree); an
    // insulator, without spin or with collinear spins, every k-point of a
    // mesh, without symmetry
    bool dielectric = false;
    double dielectric_tolerance = 1e-10;
    // the response of the last bands to the displacements of the atoms with
    // the wave vector phonon_q (fractions of the reciprocal vectors), and the
    // part of the electrons in the dynamical matrix there
    // (dft/response/phonon.h): ScfResult::dynamical. The k-points are those
    // of a mesh and, unless phonon_q is zero, after them each k + q with the
    // weight zero; phonon_local and phonon_core are the form factors (species,
    // n) of V_loc and of the core charge (empty without) at |q + G| on the
    // sphere of the density; phonon_batch perturbations are solved together
    // (0 for all). With phonon_symmetry, operations that keep phonon_q: the
    // k-points are then the irreducible ones of the mesh under them with the
    // weights of their stars, and phonon_atoms the atoms displaced (all when
    // empty), whose rows of the matrix come out. On one process, the bands
    // themselves without symmetry
    bool phonon = false;
    Vec3 phonon_q{};
    std::vector<double> phonon_local, phonon_core;
    std::vector<int> phonon_atoms;
    PhononSymmetry phonon_symmetry;
    bool phonon_time_reversal = false;  // PhononInput::time_reversal
    // PhononInput::sphere_offsets, sphere_points and sphere_weights
    std::vector<std::int64_t> phonon_sphere_offsets, phonon_sphere_points;
    std::vector<std::complex<double>> phonon_sphere_weights;
    double phonon_tolerance = 1e-10;
    int phonon_batch = 0;
    double phonon_solver = 0.001;  // PhononOptions::solver
    double phonon_mixing = 0.7;  // PhononOptions::mixing and history
    int phonon_history = 30;
    int phonon_together = -1;  // PhononOptions::together
    bool phonon_keep = false;  // PhononOptions::keep
    std::vector<double> phonon_screened;  // PhononInput::screened
    // of noncollinear spinors: false holds the magnetization at zero (the
    // charge density alone, B = 0), as Quantum ESPRESSO's domag = .false. of
    // spin-orbit without magnetism
    bool magnetization = true;
    // of noncollinear spinors without spin-orbit: the wave vector of a spin
    // spiral (fractions of the reciprocal vectors, Hamiltonian::set_spiral),
    // whose densities and fields are those of the frame that turns with it;
    // zero for none
    Vec3 spiral{};
    // of a spiral: both components on the plane waves of k
    // (Hamiltonian::set_spiral)
    bool spiral_centred = false;
    // of a flat spiral on half of the k-points, one of each k and -k: the
    // moments stay in the plane normal to z. Time reversal and half a turn of
    // the spins about z take the spinor (u, d) of k into (d*, u*) at -k, of
    // the same n, mx and my and the opposite mz, so that the mz of the half
    // is taken as the zero that both give together
    bool spiral_flat = false;
    // of noncollinear spinors without spin-orbit coupling: of each species of
    // w projector columns the real antisymmetric x_a, (3, w, w) row by row in
    // hartree, of an operator sum_a sum_ij |p_i> i x_a,ij S_a <p_j|, for
    // ScfResult::band_couplings of the last bands
    std::vector<std::vector<double>> spin_couplings;
    // the matrix elements of the velocity between the first_held lowest of the
    // last bands (all with 0), ScfResult::velocities: without spin or with
    // collinear spins, not of a meta-GGA, a hybrid, the real bands of Gamma
    // nor of DFT+U with an overlap
    bool velocities = false;
    // the density of the states of a window of energies in place of that of the
    // electrons: of the first_held lowest bands (all with 0) the occupations
    // |g(e - high) - g(e - low)|, g the step of Gaussian smearing of the width
    // window_width, sharp with 0 (low < e <= high), hartree; for one pass at a
    // given density, whose energies then mean nothing. ScfResult::density is
    // that of these states, and ScfResult::potential is filled
    bool window = false;
    double window_low = 0.0, window_high = 0.0, window_width = 0.0;
    // the damping of each step adapted (Herbst and Levitt): steps tried and
    // taken back; with the output energies, not with DFT+U
    bool adaptive_damping = false;
    // the first steps in single precision (dft/solver/davidson_single.h),
    // the real bands of Gamma too, until the residual of the density is below
    // density_tolerance or stalls; the run then ends in double precision
    bool mixed_precision = false;
    double xc_threshold = 1e-10;
    unsigned long long seed = 0;
};

struct ScfStep {
    double energy = 0.0;
    double accuracy = 0.0;  // E_H[rho_out - rho_in], plus the term of m with spin
    double magnetization = 0.0;  // int m of rho_out, Bohr magnetons; noncollinear its length
    double absolute_magnetization = 0.0;  // int |m| of rho_out, Bohr magnetons
    std::array<double, 3> moment{};       // noncollinear: int m of rho_out, Bohr magnetons
    double fermi = 0.0;
    double tolerance = 0.0;  // of the residuals of the bands
    // the Kohn-Sham free energy of the output density and occupations of the
    // step, variational where energy is the Harris-Foulkes functional of its
    // input; with output_energies, and where the field was about to stop (NaN
    // elsewhere)
    double output_energy = 0.0;
    bool accepted = true;  // with adaptive damping, whether the step was taken
    bool single = false;   // the bands of the step in single precision
    bool exchange_single = false;  // the pairs of its exact exchange in single precision
    bool held = false;     // the magnetization of its output not taken (ScfOptions::hold)
    double damping = 1.0;  // the factor on the step of the mixing it tried, times the scale of the mixing
    int davidson = 0;        // iterations of Davidson, summed over the k-points
    int unconverged = 0;     // bands left above their tolerance by Davidson, summed over the k-points
    PoolMemory memory;       // of the pool and the device at the end of the step
};

// seconds spent in each part of a run
struct ScfTimes {
    double setup = 0.0;       // the Hamiltonian, the potentials, the ions, the first bands and density
    double potentials = 0.0;  // V_Hxc of each rho_in
    double bands = 0.0;       // Davidson
    double density = 0.0;     // rho_out and the energy
    double mixing = 0.0;
    double forces = 0.0;
    double stress = 0.0;
};

struct ScfResult {
    bool converged = false;
    bool restarted = false;  // from the state of a last run
    int iterations = 0;
    double energy = 0.0;  // the free energy F
    double band = 0.0, one_electron = 0.0, hartree = 0.0, xc = 0.0, ewald = 0.0, entropy = 0.0;
    // of a functional of the temperature, whose xc is a free energy, minus kT
    // times its entropy; entropy above is that of the occupations alone
    double xc_entropy = 0.0;
    double fermi = 0.0, lowest_empty = 0.0;
    // the Fermi levels of spin up and down: both fermi unless the total moment
    // is fixed (NaN then of a spin without electrons)
    std::array<double, 2> fermi_levels{};
    // the largest occupation of the highest band at the last step, a fraction
    // of a full band; the passes with more bands that lowered the occupied
    // ones of some k-points, summed over them (the check of the window)
    double top_occupation = 0.0;
    int window_repairs = 0;
    // the electrons of the cell that the bands above the highest, solved in that
    // check, would hold at the Fermi level: those that too few bands push below
    // (NaN where they were not solved)
    double electrons_above = std::numeric_limits<double>::quiet_NaN();
    // the energy of the output density less that of the input at the last step
    // that met the tolerances, and whether they agree within energy_tolerance
    // or the rounding: a converged field of which they do not has gone on for
    // some steps in vain
    double energy_difference = std::numeric_limits<double>::quiet_NaN();
    bool energies_agree = true;
    // of an excited state, the band of each of its orbitals at the last step
    // and its weight in the subspace followed (assign_followed)
    std::vector<int> followed_bands;
    std::vector<double> followed_overlaps;
    double magnetization = 0.0, absolute_magnetization = 0.0;  // int m and int |m|, Bohr magnetons
    std::array<double, 3> moment{};  // noncollinear: int m, Bohr magnetons (magnetization its length)
    std::vector<double> eigenvalues, occupations;  // (spins, k-points, bands)
    std::vector<double> density;                   // the last rho_out(r), (spins, points)
    // with ScfOptions::kinetic or a meta-GGA, tau_s = (1/2) sum_b f_b |grad
    // psi_b|^2 of the last bands, (spins, points), made symmetric as the density
    std::vector<double> kinetic_density;
    // with ScfOptions::spin_couplings: of each k-point, band, atom and a the
    // expectation value of |p_i> i x_a,ij S_z <p_j|, hartree, (k-points,
    // bands, atoms, 3); the bands of zero weight too
    std::vector<double> band_couplings;
    // with ScfOptions::velocities: <n|v_a|m> (dft/response/velocity.h),
    // (spins, k-points, 3, held, held) complex as pairs (re, im), hartree
    // atomic units
    std::vector<double> velocities;
    // with ScfOptions::window: the local potential of the bands on the grid,
    // V_loc + V_H + V_xc with the sawtooth of the dipole correction, hartree,
    // of each spin (of spinors V, Bx, By and Bz), (parts, points)
    std::vector<double> potential;
    // of a hybrid: its share of the exact exchange energy of the last bands,
    // exact and by the compressed operator of the run, hartree (the energy
    // holds the latter; their difference measures the outer loop)
    double exchange_energy = 0.0, exchange_ace = 0.0;
    int exchange_builds = 0;  // the times the exact exchange of the bands was made
    // with ScfInput::held_exchange, the most rounds that a k-point took
    int held_rounds = 0;
    // the part of each exchange made between the steps that its operator took,
    // the rest of the operator before: 1 but in a field that swings
    std::vector<double> exchange_shares;
    // with ScfOptions::dielectric: epsilon_inf (polarization, field) row by
    // row, the electrons' dF/dE (atoms, field, force), the steps of the field
    // and its last residual (hartree)
    std::vector<double> dielectric, force_derivatives;
    int dielectric_iterations = 0;
    double dielectric_residual = 0.0;
    bool dielectric_converged = false;
    // with ScfOptions::phonon: the part of the electrons in the dynamical
    // matrix, (3 N, 3 N) complex row by row as pairs (re, im), hartree /
    // bohr^2, the steps of the response and its last residual (hartree)
    std::vector<double> dynamical;
    int phonon_iterations = 0;
    int phonon_solver_iterations = 0;  // of conjugate gradients, the slowest column of each solve
    double phonon_residual = 0.0;
    double phonon_crossing = 0.0;  // Potentials::crossing, hartree / bohr^2
    std::vector<double> phonon_residuals;  // of each step of the first batch
    bool phonon_converged = false;
    // PAW: how far the change of the one-center strengths with the occupations is from symmetric
    double phonon_one_center_asymmetry = 0.0;
    std::vector<double> phonon_potential, phonon_elements;  // PhononResult::potential and elements
    std::vector<double> phonon_moments;                     // PhononResult::moments
    // (atoms, 3) hartree / bohr: of V_loc, the projectors and the core charge,
    // without the Ewald forces of the ions
    std::vector<double> forces;
    // dE/d epsilon (xx yy zz yz xz xy) at a fixed set of plane waves, hartree,
    // without the Ewald term, when the slopes are given
    bool has_strain = false;
    std::array<double, 6> strain{};
    double onecenter = 0.0;  // E^1 of PAW of the last input occupations
    double hubbard = 0.0;    // E_U of DFT+U of the last input occupations
    // with the dipole correction: the energy of its field, of the last rho_in
    // (in energy), and the dipole (e bohr) and its field E of rho_out, whose
    // force on an ion of charge Z is -Z E along the normal
    double dipole_energy = 0.0, dipole = 0.0, dipole_field = 0.0;
    // with the constraint: its energy (in energy) of the last rho_in, and the
    // moment in its sphere and the field on each atom of rho_out
    double constraint_energy = 0.0;
    std::vector<double> constraint_moments, constraint_fields;
    std::vector<std::vector<double>> becsum;  // the last output occupations of each spin, with augmentation or DFT+U
    // of spinors with DFT+U, the imaginary parts of the last output
    // occupations of the orbitals, whose real parts becsum holds: of the pairs
    // x < y of the functions of each orbital, of (n, x, y, z) in turn, twice
    // their element as becsum holds them, the Hubbard atoms in order
    std::vector<double> hubbard_imaginary;
    std::vector<ScfStep> steps;
    ScfTimes times;
};

// What one run leaves for the next of nearby atoms (a step of a relaxation or
// of molecular dynamics): the bands of each spin and k-point with the Miller
// indices of their plane waves, and the output density and the density of
// the free atoms on the sphere of the density with its Miller indices. The
// next run starts from the bands, matched by Miller index, and from the
// density less the free atoms where they were plus the free atoms where they
// are, or, with steps = 3, that difference extrapolated to second order from
// the last three runs (Arias, Payne and Joannopoulos). A state of other k-points, bands, spins or atoms, of complex bands
// for real ones (and back), or with an atom farther than kFarthestRestart from
// where it is now, is not taken.
//
// kFarthestRestart: measured on Si8, Al32 and a vacancy in diamond with spin,
// neutral and charged, atoms displaced at random: up to 0.2 Angstrom a restart
// gives the field of a cold start in one to four steps fewer; from 0.3 it saves
// none, and with spin it ends in other solutions, or in the moments reversed.
inline constexpr double kFarthestRestart = 0.25 / 0.529177210903;  // bohr

struct ScfState {
    ScfState() = default;
    ScfState(const ScfState&) = delete;  // the bands on the GPU move, never copy
    ScfState& operator=(const ScfState&) = delete;
    ScfState(ScfState&&) = default;
    ScfState& operator=(ScfState&&) = default;

    bool valid = false;
    std::size_t atoms = 0;
    int spins = 0, bands = 0;
    bool gamma = false;
    int rank = 0, ranks = 1;  // the bands kept are those of this pool
    std::vector<Vec3> kpoints;
    std::vector<std::vector<Int3>> millers;  // of each k-point
    BandStore psi;                           // (s, k) at s nk + k
    // the output density less the free atoms (total, magnetization) of the
    // last runs, newest first, each on its sphere of Miller indices, with the
    // atoms' positions (fractions) of its run
    struct Past {
        std::vector<Int3> miller;
        std::vector<Complex> difference;
        std::vector<Vec3> positions;
    };
    std::vector<Past> past;
    std::vector<double> occupations;  // of the bands at the last step, (s, k) at s nk + k
    bool hybrid = false;              // the last run was of a hybrid functional
    // of that, norm-conserving, the compressed exact exchange of the bands in
    // each slot of the Hamiltonian, the sum of their exchange and the cell
    std::vector<DeviceArray<Complex>> exchange;
    double exchange_sum = 0.0;
    Lattice lattice{};
    int steps = 1;  // runs kept for the extrapolation of the density: 1 (atomic) or 3 (second order)
    std::vector<std::vector<double>> becsum;      // the output occupations of each spin, PAW
    std::vector<double> hubbard_imaginary;        // and of spinors with DFT+U their imaginary parts
    std::vector<FollowedOrbital> followed;        // of an excited state its orbitals, their bands those of psi
};

// The coefficients (alpha, beta) of the extrapolation d(t+1) = d(t) + alpha
// (d(t) - d(t-1)) + beta (d(t-1) - d(t-2)) of a quantity that follows the
// atoms: those that minimize the sum over the atoms of |tau(t+1) - tau(t) -
// alpha (tau(t) - tau(t-1)) - beta (tau(t-1) - tau(t-2))|^2, the positions in
// fractions of the lattice and the displacements of the nearest images. (1, 0)
// when the last two displacements are parallel for every atom.
std::array<double, 2> extrapolation_coefficients(const std::vector<Vec3>& before_last, const std::vector<Vec3>& last,
                                                 const std::vector<Vec3>& now, const std::vector<Vec3>& next,
                                                 const Lattice& lattice);

// A hybrid run asked to start from the last hybrid run, whose state does not
// fit: other atoms, bands or k-points, or atoms too far from where they were.
struct NoHybridStart : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// state, when given, starts the run from the last one when it fits, and
// keeps this one for the next.
ScfResult run_scf(const ScfInput& input, const ScfOptions& options, ScfState* state = nullptr);

}  // namespace mdapy::dft
