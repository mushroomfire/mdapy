// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The Kohn-Sham Hamiltonian of norm-conserving pseudopotentials on the plane
// waves of one k-point, applied to a block of bands without a matrix:
//   H psi = |k+G|^2/2 psi + FFT^-1[V_eff(r) FFT[psi]] + sum_ij beta_i D_ij <beta_j|psi>.
// The projectors beta_{I,p,m}(k+G) = (-i)^l Y_lm(k+G) t_p(|k+G|) exp(-i (k+G).tau_I),
// t_p the table of projector p of the species of atom I (radial.projector_table,
// with its 4 pi / sqrt(Omega)), interpolated by Lagrange polynomials of four
// points as QE does, and Y_lm the real spherical harmonics of l up to 3, m
// from -l to l, in the order of the projectors of the species and then of m.
// The overlap S is 1. Hartree atomic units.
// With set_gamma(true), the k-point is Gamma and the bands are real: half a
// sphere of plane waves (dft/hamiltonian/gamma.h), real transforms, and real
// projections p, (projectors, count) doubles at the start of a buffer of
// Complex, wherever a projection is taken or given.

#pragma once

#include "dft/core/portable.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <stdexcept>
#include <vector>

#include "dft/blas/blas.h"
#include "dft/core/device.h"
#include "dft/core/group.h"
#include "dft/fft/fft.h"
#include "dft/lattice/lattice.h"

namespace mdapy::dft {

// The nonlocal part of a species: its projectors tabulated every dq from q =
// 0, their angular momenta and D_ij in hartree.
struct SpeciesProjectors {
    double dq = 0.01;
    int points = 0;                   // of each table
    std::vector<double> tables;       // (projectors, points)
    std::vector<int> angular;         // (projectors)
    std::vector<double> dij;          // (projectors, projectors)
    // the pseudo-orbitals of the free atom tabulated likewise, with the same
    // steps and points, for the first bands; empty for none
    std::vector<double> orbital_tables;  // (orbitals, points)
    std::vector<int> orbital_angular;    // (orbitals)
    // of spinors with spin-orbit, D of the species on both spins, (2 w, 2 w)
    // complex by columns as pairs (re, im), rows and columns (spin, column) with
    // the spin the slowest, w its projector columns; empty for D alike on both
    std::vector<double> spin_orbit;
    // of a fully relativistic species with spin-orbit, F (2 w, 2 w) complex
    // likewise: on the columns of each projector of l and j the projector on
    // the states of total angular momentum j (Quantum ESPRESSO's fcoef), zero
    // between projectors; empty for the identity. The augmentation, its
    // strengths and the overlaps act through it.
    std::vector<double> spin_angle;
};

struct Atom {
    Vec3 position;  // fractions of the cell vectors
    int species;
};

// Of spinors, a block added to D on spinors after the rest (DFT+U of
// noncollinear spin): of atom `atom` the rows first .. first + size - 1 of its
// projector columns on each spin, (2 size, 2 size) complex by columns, rows
// and columns (spin, row) at spin size + row.
struct SpinorBlock {
    int atom = 0, first = 0, size = 0;
    std::vector<Complex> values;
};

namespace detail {
// a column of the projectors: where its table starts, l, m and its atom
struct ProjectorColumn {
    std::int64_t table;
    int l, m;
    double tau[3];  // fractions of the cell vectors
    // what is taken from k+G in the form factor: the velocity of the atom, bohr
    // per atomic unit of time, less the vector potential
    double velocity[3] = {0.0, 0.0, 0.0};
};
// what the kernels of the projectors take of the cell and the k-point
struct ReciprocalCell {
    double b[9];  // the reciprocal vectors, rows
    double k[3];
    double dq;
    int points;
};
// of each row of a block diagonal D or q on the device: the first row of the
// block of its atom, its width, and where the block starts in the packed
// blocks, each (width, width) by columns
struct RowBlocks {
    const int* first;
    const int* width;
    const std::size_t* offset;
};
// the projectors of a Hamiltonian on the device: what the kernels that make
// them at other k-points take (many_k.h)
struct ProjectorSet {
    int count;
    const ProjectorColumn* columns;
    const double* tables;
    const Complex* strengths;  // D, packed
    RowBlocks blocks;
    double dq;
    int points;
};
}  // namespace detail

// Of a hybrid on k-points: the held bands of the k-points, each u(r) on the
// grid of the bands (of spinors both components, up then down), the
// Cartesian k-point of each (1/bohr) and their weights, of the k-point times
// the occupation; Hamiltonian::add_exchange_bands fills it.
// With augmented (ultrasoft or PAW pseudopotentials) also the projections
// <beta|psi> of each band at its k-point.
struct ExchangeBands {
    std::vector<Vec3> kpoints;      // of each band
    std::vector<double> weights;    // of each band
    std::vector<Complex> host;      // (bands, components, points), gathered on the host
    DeviceArray<Complex> bands;     // the same on the device, after finish()
    std::size_t points = 0;
    int components = 1;             // 2 of spinors
    bool augmented = false;
    int projectors = 0;
    std::vector<Complex> projections;            // (bands, projectors) on the host
    DeviceArray<Complex> conjugated, weighted;   // (bands, projectors) conj(b) and w b, after finish()
    void finish() {
        bands.assign(host.data(), host.size());
        if (!augmented) return;
        const std::size_t np = static_cast<std::size_t>(projectors);
        std::vector<Complex> c(projections.size()), w(projections.size());
        for (std::size_t j = 0; j < weights.size(); ++j)
            for (std::size_t a = 0; a < np; ++a) {
                const Complex b = projections[j * np + a];
                c[j * np + a] = make_cuDoubleComplex(b.x, -b.y);
                w[j * np + a] = make_cuDoubleComplex(weights[j] * b.x, weights[j] * b.y);
            }
        conjugated.assign(c.data(), c.size());
        weighted.assign(w.data(), w.size());
    }
};

// Of a hybrid with ultrasoft or PAW pseudopotentials: the augmentation of the
// pair densities of Hamiltonian::set_exchange_k on a sphere of G centred on
// G = 0 (dft/scf/pair_augmentation.h), of a target band i at k with the held
// bands j at k', q = k - k', the projections those of the Hamiltonian's
// projectors, all on the device.
class ExchangeAugmentation {
public:
    virtual ~ExchangeAugmentation() = default;
    // the points of the grid of the bands, 1 inside the sphere and 0 outside:
    // the kernel of the exchange is taken inside alone
    virtual const unsigned char* mask() const = 0;
    // the pairs of the band of projections b (projectors) with the bands of q
    // (Cartesian, 1/bohr)
    virtual void begin(const Vec3& q, const Complex* b) = 0;
    // pairs (points, m) on the grid += scale sum_I exp(-i (q + G).tau_I)
    // sum_ab conj(b_j,Ia) b_i,Ib Q_ab(q + G) of m held bands j, cb (m,
    // projectors) their projections conjugated
    virtual void add(const Complex* cb, int m, double scale, Complex* pairs) = 0;
    // of the potentials V_ji(G) on the grid (points, m) of the m held bands
    // and wb (m, projectors) their projections times their weights: the sums
    // Y_Ia(G) += sum_j wb_j,Ia V_ji(G)
    virtual void collect(const Complex* potentials, const Complex* wb, int m) = 0;
    // d (projectors) += Omega sum_G exp(i (q + G).tau_I) sum_a conj(Q_ab(q +
    // G)) Y_Ia(G), the strengths of the projectors of the band of these pairs;
    // weight that of the band, for the forces of the augmentation moving with
    // the atoms, if they are wanted; with strain (xx yy zz yz xz xy), += -weight
    // Re sum_G sum_Ia conj(Y_Ia(G)) exp(-i (q + G).tau_I) sum_b Omega
    // dQ_ab(q + G)/d epsilon b_i,Ib, the change of the charges in a strain
    // at fixed Miller indices
    virtual void finish(Complex* d, double weight, std::array<double, 6>* strain) = 0;
    // d (projectors, count) += the strengths of the count bands of
    // projections b (projectors, count) that the pairs do not make, PAW's
    // one-center exchange, the bands of weights (count) on the host; none by
    // default
    virtual void add_fixed(const Complex* /*b*/, int /*count*/, const double* /*weights*/, Complex* /*d*/) {}
};

// The bands of a block of Hamiltonian::set_exchange, 0 for its own choice. For
// tests.
void set_exchange_block(int bands);

class Hamiltonian {
public:
    // basis: the cell that chooses the plane waves of each k-point, for a fixed
    // set of Miller indices as the cell strains; the lattice itself by default
    Hamiltonian(const Lattice& lattice, const Int3& grid, double cutoff,
                std::vector<SpeciesProjectors> species, std::vector<Atom> atoms,
                const Lattice* basis = nullptr, Kernels kernels = Kernels::Mdapy);
    ~Hamiltonian();
    Hamiltonian(const Hamiltonian&) = delete;
    Hamiltonian& operator=(const Hamiltonian&) = delete;

    // Real bands of Gamma from the next set_k on, which then takes Gamma only.
    void set_gamma(bool on) noexcept {
        if (on != gamma_mode_) {  // half spheres or whole ones: those kept are of the other kind
            spheres_.clear();
            k_set_ = false;
        }
        gamma_mode_ = on;
    }
    // Whether the bands of the k-point are real.
    bool gamma() const noexcept { return gamma_; }
    // Bands of two components, noncollinear spin: a band is a column of 2 n,
    // its spin up then its spin down on the n plane waves, which the same
    // memory holds as 2 m columns of n, up and down in turn; the potential of
    // set_potential then has the four functions V, Bx, By, Bz on the grid, H =
    // T + V + B . sigma + V_nl, the projectors act on each component alone,
    // and add_density gives n, mx, my and mz. Not with Gamma; in single
    // precision too.
    void set_spinor(bool on);
    bool spinor() const noexcept { return spinor_; }
    // A spin spiral of wave vector q (fractions of the reciprocal vectors), by
    // the generalized Bloch theorem, of spinors without spin-orbit: from the
    // next set_k on, the spin up of each band is on the plane waves k - q/2 +
    // G and the spin down on k + q/2 + G, each within the cutoff, both on one
    // set of Miller indices, the union of the two spheres, whose rows beyond
    // the cutoff of a component are held at zero; the projectors of each
    // component at its own wave vectors. The fields on the grid are those of
    // the frame that turns with the spiral, in which they are periodic. Zero
    // q: none. Not with Gamma, a band group, a meta-GGA, a hybrid, DFT+U or
    // single precision. centred: both components on the plane waves of k,
    // |k + G| within the cutoff, those of the ferromagnet in the frame that
    // turns with the spiral, so that the energy is smooth in q down to zero.
    void set_spiral(const Vec3& q, bool centred = false);
    bool spiral() const noexcept { return spiral_; }
    const Vec3& spiral_vector() const noexcept { return spiral_q_; }
    // Of a spiral, 2 n values on the device, 1 on the rows of each component
    // within the cutoff and 0 beyond.
    const DeviceArray<double>& spiral_mask() const noexcept { return mask_; }
    // Of a spiral, the rows of count spinors x (2 n, count) on the device
    // beyond the cutoff of their component set to zero; nothing otherwise.
    void mask(Complex* x, int count) const;
    // Spinors with spin-orbit: some species gave SpeciesProjectors::spin_orbit,
    // and their projections of a band, up and down (2 projectors()), take D on
    // both spins together, (2 projectors(), 2 projectors()) block diagonal by
    // atom, the species without it D alike on both spins. With an overlap
    // (set_overlaps) S is then F (q x 1) F on spinors, F of
    // SpeciesProjectors::spin_angle, and the occupations (add_becsum) those of
    // F P, as Quantum ESPRESSO's qq_so and add_becsum_so.
    bool spin_orbit() const noexcept { return has_spin_orbit_; }
    // the rows of a band: 2 n of spinors, else n
    std::size_t rows() const noexcept { return spinor_ ? 2 * sphere_.size() : sphere_.size(); }
    // the projections of a band, (projections(), count): of spinors those of
    // each component, up then down
    int projections() const noexcept { return spinor_ ? 2 * projectors_ : projectors_; }
    Kernels kernels() const noexcept { return blas_.kernels(); }
    // The plane waves of k (fractions of the reciprocal vectors) and their
    // projectors.
    void set_k(const Vec3& k);
    // The atoms moved to positions (fractions of the cell vectors), in their
    // order: the next set_k makes the projectors again.
    void move_atoms(const std::vector<Vec3>& positions);
    // The atoms at velocities (Cartesian, bohr per atomic unit of time), for a
    // propagation in real time: the projectors of an atom that moves are those
    // of the atom at rest times exp(i v.r), which see an electron with the
    // momentum it has beside the atom, k + G - v; without the factor an atom and
    // the electrons that move along with it would not be the atom at rest
    // (Galilei). From the next set_k on; in the velocity operator too, not in
    // the stress.
    void set_velocities(const std::vector<Vec3>& velocities);
    // A uniform vector potential A (Cartesian, atomic units with the 1/c in it,
    // of electrons of charge -1): p becomes p + A in the kinetic energy and in
    // the projectors, which see k + G + A less the velocity of their atom, with
    // the phase of k + G; the plane waves stay those of k. From the next set_k
    // on, for complex bands of one component; apply_velocity is then dH/dA,
    // the stress is without it.
    void set_vector_potential(const Vec3& a);
    const Lattice& lattice() const noexcept { return lattice_; }
    // dp = D p of count columns of projections (projections(), count) on the
    // device, D of the strengths set last
    void apply_strengths(const Complex* p, int count, Complex* dp) { strengths_times(p, count, dp); }
    // The projectors with the atoms, the velocities and the vector potential
    // of the last set_k.
    detail::ProjectorSet projector_set() const noexcept {
        return {projectors_, columns_.data(), tables_.data(), dmatrix_.data(), row_blocks(), reciprocal_.dq,
                reciprocal_.points};
    }
    // The effective potential V_loc + V_H + V_xc on the grid, real, n1 n2 n3
    // values on the device; of spinors 4 n1 n2 n3, V then Bx, By, Bz.
    void set_potential(const double* potential);
    // Of a meta-GGA, V_tau = dE_xc/d tau of the spin of the bands on the grid
    // (n1 n2 n3 values on the device), tau = (1/2) sum_b f_b |grad psi_b|^2:
    // H then holds -1/2 div(V_tau grad psi); null for none. Not of spinors.
    void set_tau_potential(const double* vtau);
    bool meta() const noexcept { return meta_; }
    // tau += sum_b w_b / 2 |grad psi_b|^2 of count whole bands on the grid;
    // of spinors that of the charge, both components
    void add_tau(const Complex* psi, int count, const double* weights, double* tau);
    // the part of V_tau of dE/d epsilon (xx yy zz yz xz xy), -sum_b w_b int
    // V_tau Re(conj(d_a psi_b) d_b psi_b), of count whole bands, added to out
    void meta_strain(const Complex* psi, int count, const double* weights, std::array<double, 6>& out);
    // Of a hybrid functional, at Gamma (real bands): the exchange of count
    // bands psi (n, count) of the spin of the next solves, each of share w_b
    // of a state (f_b / 2 without spin, f_b with), screened as erfc(screening
    // r) / r on the components of the products of the bands within the sphere
    // of density_cutoff (hartree), V_x phi = -sum_b w_b psi_b (v * (psi_b
    // phi)), in the adaptively compressed form of Lin (J. Chem. Theory
    // Comput. 12, 2242 (2016)) exact on the bands given: W = V_x psi, -psi^T W
    // = L L^T, xi = W L^-T, V_x = -xi xi^T; none where no w_b is above zero (a
    // spin without electrons). H then holds fraction V_x. Returns
    // sum_b w_b <psi_b|V_x|psi_b> of the bands given, exact (twice the
    // exchange energy of a spin without the fraction).
    // The operator is kept for spin (0 or 1), and use_exchange chooses the
    // one H holds.
    // With strain, sum_ij w_i w_j Omega sum_G dv/dG^2 G_a G_b |rho_ij(G)|^2
    // (xx yy zz yz xz xy) of the held bands is added to it: with -delta_ab of
    // half the returned sum, the derivative of the exchange energy of the
    // spin by a homogeneous strain at fixed Miller indices.
    // With single_pairs (not with strain) the products of the bands and their
    // potentials are made in single precision, summed in double: for the steps
    // of a field before its last.
    // Of a band group, psi the whole bands, gathered: each process makes the
    // part of W of a share of the pairs of bands, summed over the group, and
    // xi is that of rank 0.
    double set_exchange(const Complex* psi, int count, const double* weights, double fraction, double screening,
                        double density_cutoff, int spin = 0, std::array<double, 6>* strain = nullptr,
                        bool single_pairs = false);
    // The share k, from 0 to below 1, of the operator that a slot holds in those
    // set_exchange and set_exchange_k make from now on: V = (1 - k) V_x + k
    // V_held, V_x being linear in the bands' projector the exchange of a
    // mixture of both. What they return is then (1 - k) sum w <V_x> + 2 k sum
    // w <V_held>: 1 - k times it, and k^2 times that of the operator held, is
    // the sum of the mixture with its own exchange. Not with strain, whose
    // exchange is that of the bands.
    void keep_exchange(double share) noexcept { exchange_kept_ = share; }
    // The compressed operator xi of a slot moved out, for a later run of the
    // same bands in the same cell, and one given back: of count columns.
    DeviceArray<Complex> take_exchange(int slot);
    void give_exchange(DeviceArray<Complex> xi, int slot, int count, double fraction);
    void use_exchange(int spin);
    void clear_exchange() noexcept {
        exchange_count_ = 0;
        spin_count_.assign(spin_count_.size(), 0);
    }
    // Of a hybrid on k-points (complex bands, spinors too): the bands of
    // positive weight among count whole bands psi of the k-point set last,
    // u(r) on the grid of the bands, appended to set with their weights;
    // of set augmented their projections too.
    void add_exchange_bands(const Complex* psi, int count, const double* weights, ExchangeBands& set);
    // The projections at the k-point set last of count collinear complex
    // bands u(r) given on the grid of the bands on the host (the images of
    // bands at another k-point of the mesh), appended to projections
    // (projectors per band).
    void add_grid_projections(const Complex* grid_bands, int count, std::vector<Complex>& projections);
    // The exchange of the k-point set last as set_exchange, of the bands psi
    // with every band of set: for the pair of k and k', the kernel at k - k' +
    // G within the sphere of density_cutoff, pi / screening^2 where k - k' + G
    // = 0; compressed as Lin's on psi, kept in slot (use_exchange). Of
    // spinors the pair density of two bands sums both components, (V_x
    // phi)_s = -sum_b w_b psi_bs (v * sum_s' conj(psi_bs') phi_s'), and xi
    // has 2 n rows. Returns sum_b w_b <psi_b|V_x|psi_b> of the weights given;
    // strain as set_exchange, of these bands with those of set; of a band
    // group as set_exchange (not of spinors).
    // With augmentation (collinear bands on one process, set augmented, no
    // strain yet), the pair densities augmented on its sphere, the kernel
    // there alone, and W_i -= sum_Ia beta_Ia d_Ia(i), d of each band summed
    // over the k-points of set.
    double set_exchange_k(const Complex* psi, int count, const double* weights, const ExchangeBands& set,
                          double fraction, double screening, double density_cutoff, int slot,
                          std::array<double, 6>* strain = nullptr, ExchangeAugmentation* augmentation = nullptr);
    bool hybrid() const noexcept { return exchange_count_ > 0; }
    // sum_b w_b <psi_b|V_x|psi_b> of count bands by the compressed operator,
    // without the fraction; of a band group, of the rows of this process of
    // the bands, the products summed over the group; of spinors, whole bands
    double exchange_expectation(const Complex* psi, int count, const double* weights);

    // H on count bands, column-major (plane waves, count), on the device.
    void apply(const Complex* psi, Complex* hpsi, int count);
    // dH_k/dk_d of count whole complex bands of one component into out
    // (overwritten), d a Cartesian direction: (k+G)_d psi and the derivative
    // of the projectors at a fixed phase, sum_ij (dbeta_i D_ij <beta_j| +
    // beta_i D_ij <dbeta_j|) psi, so that [H, r_d] = -i dH_k/dk_d. With an
    // overlap (dH_k/dk_d - e dS_k/dk_d) psi, q beside D, e (count, on the
    // host) one value for each band. Not of real bands of Gamma.
    void apply_velocity(const Complex* psi, Complex* out, int count, int d, const double* energies = nullptr);
    // motion (atoms, 3) += sum_b w_b <psi_b|dH_k/dv|psi_b> of the velocity of
    // each atom (set_velocities), minus the part of its projectors in dH_k/dk:
    // count whole complex bands of one component, without an overlap.
    void add_motion(const Complex* psi, int count, const double* weights, std::vector<double>& motion);
    // C_d psi of count whole complex bands of one component into out
    // (overwritten), what the augmentation adds to S r_d between bands beside
    // the derivative of psi by k (Tobik and Dal Corso, J. Chem. Phys. 120,
    // 9934 (2004)): sum_ij beta_i (i q_ij <dbeta_j| + d_ij <beta_j|) psi, d_ij
    // the dipole of the charge Q_ij about its atom (set_dipoles). Zero
    // without an overlap.
    void apply_dipole(const Complex* psi, Complex* out, int count, int d);
    // forces (atoms, 3) -= sum_n w_n Re <psi_n|dC_d/dtau|psi_n>, the
    // projectors of each atom and their derivatives moved with it
    void add_dipole_forces(const Complex* psi, int count, const double* weights, int d, std::vector<double>& forces);
    // out += V psi of a potential V on the grid (n1 n2 n3 values on the
    // device), of count whole complex bands of one component
    void add_potential(const Complex* psi, Complex* out, int count, const double* potential);
    // out = (k+G)_d psi of count whole complex bands of one component, d a
    // Cartesian direction (1/bohr)
    void times_wave_vector(const Complex* psi, Complex* out, int count, int d);
    // Of a perturbation of wave vector q, this Hamiltonian at k+q and from
    // at k on the same grid (from may be this one, q = 0), whole complex
    // bands of one component: of each of the potentials V_p (periods, the
    // grid) of the periodic parts of the perturbations, complex, on the
    // device, out (plane waves of k+q, periods count), period after period,
    // += F[V_p F^-1[psi]] of the count bands psi of k.
    void add_potentials_from(Hamiltonian& from, const Complex* psi, int count, const Complex* potentials, int periods,
                             Complex* out);
    // dn_p (periods, the grid) += sum_b w_b conj(psi_b(r)) dpsi_pb(r) / Omega,
    // psi the count bands of k (from) and dpsi (plane waves of k+q, periods
    // count) their changes: the periodic part of the change of the density
    // of each perturbation.
    void add_transition_densities(Hamiltonian& from, const Complex* psi, const Complex* dpsi, int count, int periods,
                                  const double* weights, Complex* dn);
    // the block of projector columns of each atom, (first, width) in turn
    const std::vector<int>& atom_blocks() const noexcept { return blocks_; }
    // S = 1 + sum |beta_a> q_ab <beta_b| on count bands; psi itself without
    // an overlap.
    void apply_overlap(const Complex* psi, Complex* spsi, int count);
    // The parts of H and S from the projections p = <beta|psi> (projectors,
    // count) on the device, for the solver to share them: p of psi; H psi
    // without the projectors; hpsi += beta D p; spsi += beta q p; out = q p.
    void project(const Complex* psi, int count, Complex* p);
    void apply_local(const Complex* psi, Complex* hpsi, int count);
    void add_nonlocal(const Complex* p, int count, Complex* hpsi);
    void add_overlap(const Complex* p, int count, Complex* spsi);
    void overlap_projections(const Complex* p, int count, Complex* out);
    // The band group whose processes share the plane waves of the bands
    // (dft/core/group.h), set before the k-points: with several, this process
    // holds the projectors of its rows of the plane waves alone, [part_first(),
    // part_first() + part_rows()); the diagonals are those of its rows, and
    // the occupations of the projectors, the nonlocal forces and the strain
    // derivative take the rows of this process of all the bands, (part_rows(),
    // count), and come out whole, their sums over the group made here. H,
    // its projections and S of whole columns are refused then; the solver
    // takes the parts below, the projections of a part being its share of
    // their sum over the group.
    void set_group(const BandGroup* group);
    bool split() const noexcept { return group_ != nullptr && group_->shared(); }
    std::size_t part_first() const noexcept { return split() ? part_first_ : 0; }
    std::size_t part_rows() const noexcept { return split() ? part_rows_ : sphere_.size(); }
    void project_part(const Complex* psi, int count, Complex* p);
    void add_nonlocal_part(const Complex* p, int count, Complex* hpsi);
    void add_overlap_part(const Complex* p, int count, Complex* spsi);
    // Of count bands' projections p (projections(), count; real at Gamma) on
    // the device: dp = D p, as add_nonlocal applies D; out += beta (D - e_b q)
    // p_b, e (count, on the device) one value for each band, the nonlocal part
    // of (H - e S) psi in one product of the projectors (whole columns, or the
    // rows of this process of a band group).
    void nonlocal_strengths(const Complex* p, int count, Complex* dp);
    void add_shifted_nonlocal(const Complex* p, int count, const double* energies, Complex* out);
    void add_shifted_nonlocal_part(const Complex* p, int count, const double* energies, Complex* out);
    // The same in single precision, for the bands of the single-precision
    // steps: the potential, the projectors and their strengths and overlaps
    // those set, rounded when they change. With the real bands of Gamma, real
    // transforms on the half sphere and real projections, (projectors, count)
    // floats at the start of a buffer of cuComplex.
    void apply(const cuComplex* psi, cuComplex* hpsi, int count);
    void project(const cuComplex* psi, int count, cuComplex* p);
    void apply_local(const cuComplex* psi, cuComplex* hpsi, int count);
    void add_nonlocal(const cuComplex* p, int count, cuComplex* hpsi);
    void add_overlap(const cuComplex* p, int count, cuComplex* spsi);
    void overlap_projections(const cuComplex* p, int count, cuComplex* out);
    void nonlocal_strengths(const cuComplex* p, int count, cuComplex* dp);
    void add_shifted_nonlocal(const cuComplex* p, int count, const float* energies, cuComplex* out);
    // The strengths D and the overlaps q of the projectors of each atom, in the
    // order of the atoms a block (width, width) row by row, width its
    // projector functions; they replace those of the species.
    void set_strengths(const std::vector<double>& blocks);
    // Of ultrasoft spinors, the strengths of the four functions n, x, y, z
    // (each blocks as set_strengths): without spin-orbit D0 + int V Q and int
    // B_a Q, the nonlocal part of H on spinors then D^{ss'} = D_n + sigma .
    // (D_x, D_y, D_z); with spin-orbit int V Q alone for n, without D0, and
    // D on spinors D0 (spin_orbit) + F M F, M = D_n + sigma . (D_x, D_y, D_z),
    // as Quantum ESPRESSO's newd_so. The blocks of added go onto D on spinors
    // last, as they are.
    void set_spinor_strengths(const std::vector<std::vector<double>>& blocks,
                              const std::vector<SpinorBlock>& added = {});
    void set_overlaps(const std::vector<double>& blocks);
    bool has_overlap() const noexcept { return has_overlap_; }
    // The dipoles int (r - tau)_d Q_ij(r) dr of the charges of the atoms about
    // them (bohr), blocks as set_overlaps for d = x, then y, then z.
    void set_dipoles(const std::vector<double>& blocks);
    // DFT+U with an overlap: the projector columns (of every atom, in order)
    // that hold Hubbard orbitals phi. Each k-point then holds S phi there, as
    // Quantum ESPRESSO's atomic projectors, so that H, S and the occupations
    // take them as they are, and the forces and the strain derivative add the
    // change of S phi through the projectors of the other atoms.
    void set_hubbard_columns(const std::vector<int>& columns, const std::vector<int>& atoms);
    // becsum (packed pairs a <= b of each atom, on the host) += sum_n w_n
    // Re conj(<beta_a|psi_n>) <beta_b|psi_n>, twice off the diagonal
    void add_becsum(const Complex* psi, int count, const double* weights, std::vector<double>& becsum);
    // the same into becsum on the device; becsum_size() pairs, of spinors
    // four times as many: the pairs of n, then of x, y and z; with
    // set_becsum_imaginary eight times, the imaginary parts of the four after
    // them, Im sum_n w_n c_ab of each pair a < b (twice, as the real parts),
    // c_ab of n the sum over the spins of <beta_a|psi^s> conj(<beta_b|psi^s>)
    // and of x, y, z that of psi^+ sigma psi alike
    void add_becsum_device(const Complex* psi, int count, const double* weights, double* becsum);
    void set_becsum_imaginary(bool on) noexcept { becsum_imaginary_ = on; }
    std::size_t becsum_size() const;
    // The diagonal of S on the device, 1 without an overlap.
    void overlap_diagonal(double* out) const;
    // rho (the grid, on the device) += sum_b w_b |psi_b(r)|^2 / Omega of count
    // bands (plane waves, count) on the device, weights on the host; of
    // spinors the four functions n, mx, my, mz, m = sum_b w_b psi_b^+ sigma
    // psi_b / Omega.
    void add_density(const Complex* psi, int count, const double* weights, double* rho);
    // forces (atoms, 3) on the host += those of the projectors on count bands
    // (plane waves, count) on the device of weights w_b (k-point weight, f_max
    // and occupation) on the host: -sum_b w_b d<psi_b|V_nl|psi_b>/dtau_I.
    // With an overlap, of D - e_n q, eigenvalues on the host.
    void nonlocal_forces(const Complex* psi, int count, const double* weights, std::vector<double>& forces,
                         const double* eigenvalues = nullptr);
    // out (xx yy zz yz xz xy) += dE/d epsilon of count bands at a fixed set of
    // plane waves, their weights w_b on the host: the kinetic energy and the
    // projectors, hartree.
    // With an overlap, of D - e_n q, eigenvalues on the host.
    void strain_derivative(const Complex* psi, int count, const double* weights, std::array<double, 6>& out,
                           const double* eigenvalues = nullptr);
    // The diagonal H_GG on the device, for the preconditioner: the kinetic
    // energy, the mean potential and the projectors.
    void diagonal(double* out) const;

    const Sphere& sphere() const noexcept { return sphere_; }
    std::size_t plane_waves() const noexcept { return sphere_.size(); }
    int projectors() const noexcept { return projectors_; }
    const DeviceArray<Complex>& beta() const noexcept { return beta_; }
    const DeviceArray<double>& kinetic() const noexcept { return kinetic_; }
    // of the k-point, where each plane wave is in the box of the grid; the
    // potential set; and the transforms of the grid
    const DeviceArray<std::int64_t>& box() const noexcept { return box_; }
    const DeviceArray<double>& potential() const noexcept { return potential_; }
    Fft& fft() noexcept { return fft_; }
    int batch() const noexcept;  // bands per batch of FFTs
    // The pseudo-orbitals of every atom at the k-point, (plane waves,
    // atomic_functions()) on the device, as the projectors are built; of a
    // band group, the rows of this process, (part_rows(), atomic_functions()).
    int atomic_functions() const noexcept { return atomic_; }
    void atomic(Complex* out) const;
    // Of a spiral, the pseudo-orbitals as atomic() at the wave vectors of the
    // spin up (component 0, k - q/2) or down (1, k + q/2), zero on the rows
    // beyond the cutoff of the component; without a spiral atomic(out).
    void atomic(Complex* out, int component) const;

private:
    // kinetic + mean + sum_ij d_ij Re(b_i conj(b_j)) of each plane wave, kinetic optional, d packed
    void diagonal_of(const double* kinetic, double mean, const Complex* d, double* out, const Complex* beta) const;
    // the sizes of the spectra of the real boxes of the bands: n1, n2, n3 / 2 + 1
    Int3 spectrum_grid() const noexcept {
        const Int3& g = fft_.grid();
        return {g[0], g[1], g[2] / 2 + 1};
    }
    mutable DeviceArray<double> diagonal_partial_;  // (atoms, plane waves): the share of each atom
    // add_shifted_nonlocal on the first rows of beta held
    void add_shifted(const Complex* p, int count, const double* energies, Complex* out, std::size_t rows);
    // hpsi += F[V F^-1[psi]] of a potential V on the grid, of count bands
    void apply_potential(const Complex* psi, Complex* hpsi, int count, const double* potential);
    // likewise in single precision
    void apply_potential(const cuComplex* psi, cuComplex* hpsi, int count, const float* potential);
    // of a band group, bytes of doubles on the device summed over it in place
    void sum_parts(void* device, std::size_t bytes) const;
    // of the exchange: W (count doubles on the device) of the share of each
    // process of a band group summed over it, and the strain terms of each,
    // own, summed and added to strain (alone, own added)
    void gather_shares(double* wx, std::size_t count, std::array<double, 6>& own,
                       std::array<double, 6>* strain) const;
    // of a band group, xi (count doubles on the device) and its expectation
    // those of rank 0 on every process
    void share_exchange(double* xi, std::size_t count, double& expectation) const;
    void single();               // the single-precision copies, when stale

    Lattice lattice_;
    bool has_basis_ = false;
    Lattice basis_;
    Int3 grid_;
    double cutoff_;
    std::vector<SpeciesProjectors> species_;
    std::vector<Atom> atoms_;
    std::vector<Vec3> velocities_;  // of the atoms; empty at rest
    Vec3 vector_potential_{};
    Fft fft_;
    Blas blas_;
    int projectors_ = 0;

    // of the k-point
    Sphere sphere_;
    // the spheres of the k-points set so far: each is made once, and the
    // steps of an SCF come back to the same k-points
    std::vector<std::pair<Vec3, Sphere>> spheres_;
    int window_ = -1;  // the largest |m| of the first Miller index of the sphere: the planes of its boxes that matter
    // the k-point set last; while k_set_, what follows is of it
    Vec3 k_{};
    bool k_set_ = false;
    DeviceArray<double> kinetic_, q_;  // |k+G+A|^2 / 2 and the Cartesian k+G+A (n, 3)
    DeviceArray<std::int64_t> box_;
    DeviceArray<Complex> beta_;     // (plane waves, projectors); of a group, (part_rows_, projectors)
    const BandGroup* group_ = nullptr;
    std::size_t part_first_ = 0, part_rows_ = 0;  // of a group, the rows of this process
    // D and q are block diagonal by atom: of each atom its block (width,
    // width) alone, by columns, one after another (packed_ values), where the
    // rows of row_offset_ say
    std::size_t packed_ = 0;
    DeviceArray<Complex> dmatrix_;  // D, packed
    bool has_spin_orbit_ = false;
    // D on spinors in spin_orbit_: of spin-orbit (fixed) or of ultrasoft
    // spinors (set_spinor_strengths, each step)
    bool spin_blocks_ = false;
    // D on spinors: of each atom a block (2 width, 2 width) by columns, its
    // rows and columns (spin, projector of the atom) at spin width + projector,
    // packed as D (4 packed_ values)
    DeviceArray<Complex> spin_orbit_;
    // the columns of the collinear code are the components of spinors, up and
    // down of each band in turn (AsColumns): D takes their pairs
    bool component_columns_ = false;
    // dp = D p of count columns of projections; of component columns with
    // spin-orbit, D on spinors on each pair
    void strengths_times(const Complex* p, int count, Complex* dp);
    // With spin-orbit: D0 on spinors (spin_orbit_ as made) on the host, of
    // set_spinor_strengths, and F of each atom (as spin_orbit_, the identity
    // of a species without one) on the host and the device
    std::vector<Complex> spin_bare_, spin_angle_host_;
    DeviceArray<Complex> spin_angle_;
    // F (q x 1) F of each atom, the overlaps on spinors with spin-orbit and an
    // overlap (as spin_orbit_), and its use: S then mixes the spins
    DeviceArray<Complex> spin_overlap_;
    bool spin_overlaps_ = false;
    // qp = q p of count columns of projections, of component columns with
    // spin_overlaps_ those on spinors on each pair
    void overlaps_times(const Complex* p, int count, Complex* qp);
    DeviceArray<Complex> qmatrix_;  // the overlaps, likewise
    DeviceArray<double> dreal_, qreal_;  // the same, real, for Gamma
    bool has_overlap_ = false;
    // DFT+U with an overlap: the columns of the Hubbard orbitals, the atom of
    // each; at the k-point, the orbitals phi themselves (rows held, columns)
    // and q <beta|phi> (projectors, columns), real at Gamma
    std::vector<int> hubbard_columns_, hubbard_atoms_;
    DeviceArray<int> hubbard_columns_device_;
    DeviceArray<Complex> hubbard_phi_, hubbard_qc_;
    DeviceArray<double> hubbard_qc_real_;
    bool hubbard_overlap() const noexcept { return has_overlap_ && !hubbard_columns_.empty(); }
    // phi of the k-point into hubbard_phi_ and S phi into its columns of beta_
    void make_hubbard_overlap();
    // the terms of the forces (atoms, 3) that the change of S phi adds, of the
    // projections p and D p of the bands (real at Gamma); those of the strain
    // derivative are in strain_derivative
    void hubbard_forces(const Complex* psi, int count, const double* weights, const void* p, const void* dp,
                        std::vector<double>& forces);
    bool gamma_mode_ = false, gamma_ = false, spinor_ = false;
    // of a spin spiral: its wave vector (fractions), the projectors of the spin
    // down (those of the spin up in beta_), and the mask of the rows of each
    // component within the cutoff (2 n). The operations on bands take the
    // spiral where spiral_ && spinor_: each_component turns spinor_ off to
    // take a component as a band of one spin
    bool spiral_ = false, spiral_centred_ = false;
    Vec3 spiral_q_{};
    DeviceArray<Complex> beta_down_;
    DeviceArray<double> mask_;
    DeviceArray<double> q_down_;  // of a spiral, the Cartesian k + q/2 + G of the spin down (n, 3)
    // of a spiral: the union of the spheres of k - q/2 and k + q/2, or the
    // sphere of k where spiral_centred_
    Sphere spiral_sphere(const Vec3& k) const;
    // of a spiral: f(part) on each component of count spinors psi, part its
    // rows (n, count), with beta_, q_ and reciprocal_ those of the component
    // and spinor_ off, as a collinear band
    template <class F>
    void each_component(const Complex* psi, int count, F&& f);
    // the pseudo-orbitals at the wave vectors of rc into out, |k+G| of the
    // rows used at most sqrt(2 kinetic)
    void atomic_of(const detail::ReciprocalCell& rc, double kinetic, Complex* out) const;
    bool becsum_imaginary_ = false;  // of spinors, the imaginary parts of the occupations too
    DeviceArray<std::int64_t> partner_;  // of the half sphere, for the real transforms
    DeviceArray<double> values_;         // real boxes
    // the potential and the work arrays
    DeviceArray<double> potential_;
    // of a hybrid: the compressed operator xi (n, exchange_count_) of the slot
    // in use, its fraction, the screened kernel on the spectrum of real boxes and what
    // it was made for
    DeviceArray<cuComplex> exchange_xi_f_;  // the same rounded, of the steps in single precision
    DeviceArray<float> exchange_work_f_;
    int exchange_count_ = 0;
    std::vector<DeviceArray<Complex>> spin_xi_;  // of each slot: a spin, or a spin and a k-point
    std::vector<int> spin_count_;
    double exchange_kept_ = 0.0;  // keep_exchange
    const Complex* exchange_xi() const noexcept { return spin_xi_[static_cast<std::size_t>(exchange_slot_)].data(); }
    void reserve_slot(int slot) {
        if (slot < 0) throw std::invalid_argument("a slot of the exchange is not negative");
        if (static_cast<std::size_t>(slot) >= spin_xi_.size()) {
            spin_xi_.resize(static_cast<std::size_t>(slot) + 1);
            spin_count_.resize(static_cast<std::size_t>(slot) + 1, 0);
            slot_strengths_.resize(static_cast<std::size_t>(slot) + 1);
        }
    }
    // of each slot, with augmentation, the strengths d (projectors, count) of
    // its bands (set_exchange_k); the slot in use
    std::vector<DeviceArray<Complex>> slot_strengths_;
    int exchange_slot_ = -1;
    // dp (projectors, count) of count bands -= fraction d of the slot in use
    void add_exchange_strengths(int count, Complex* dp);
    double exchange_fraction_ = 0.0;
    DeviceArray<double> exchange_kernel_, exchange_work_;
    DeviceArray<double> exchange_strain_;  // (6, spectrum) dv/dG^2 G_a G_b, twice off the plane k3 = 0
    double kernel_screening_ = -1.0, kernel_cutoff_ = -1.0;
    // of a meta-GGA: V_tau, its mean, and the gradients of the bands
    bool meta_ = false;
    DeviceArray<double> tau_potential_;
    double mean_tau_potential_ = 0.0;
    DeviceArray<Complex> gradients_;
    DeviceArray<Complex> boxes_, projections_, scaled_;
    DeviceArray<Complex> dbeta_, dprojections_;  // of apply_velocity and apply_dipole
    DeviceArray<double> band_energies_;          // of apply_velocity
    DeviceArray<Complex> dipoles_;               // of set_dipoles, 3 packed_ values, packed as D
    // P = <beta|psi> into projections_, the derivatives of the projectors along
    // d into dbeta_ and <dbeta|psi> into dprojections_
    void project_gradient(const Complex* psi, int count, int d);
    DeviceArray<Complex> held_;  // the bands of k on the grid, of the perturbations of wave vector q
    // the tables of every species on the device, and where each starts
    DeviceArray<double> tables_, orbital_tables_;
    int atomic_ = 0;
    // the block of D of each atom, (first, width)
    std::vector<int> blocks_;
    DeviceArray<int> blocks_device_;
    // of each row of D and q, the block of its atom: its first row, width and
    // where it starts in the packed blocks
    DeviceArray<int> row_first_, row_width_;
    DeviceArray<std::size_t> row_offset_;
    detail::RowBlocks row_blocks() const noexcept {
        return {row_first_.data(), row_width_.data(), row_offset_.data()};
    }
    double mean_potential_ = 0.0;
    DeviceArray<double> weights_, total_;
    // of the k-point, for the stress of the projectors: the Miller indices, the
    // columns of the projectors and the reciprocal cell of their kernel
    DeviceArray<int> miller_;
    DeviceArray<detail::ProjectorColumn> columns_;
    detail::ReciprocalCell reciprocal_{};
    DeviceArray<std::size_t> becsum_offsets_;  // where the pairs of each atom start
    // single precision: what single() rounds, and its work arrays
    bool single_stale_ = true;
    DeviceArray<float> kinetic_f_, potential_f_;
    DeviceArray<float> dreal_f_, qreal_f_, values_f_;  // of Gamma, as dreal_, qreal_ and values_
    DeviceArray<cuComplex> beta_f_, dmatrix_f_, qmatrix_f_, boxes_f_, projections_f_, scaled_f_;
    DeviceArray<cuComplex> spin_orbit_f_;    // spin_orbit_ in single precision
    DeviceArray<cuComplex> spin_overlap_f_;  // spin_overlap_ likewise
    DeviceArray<float> tau_potential_f_;     // of a meta-GGA, tau_potential_ likewise
    DeviceArray<cuComplex> gradients_f_;     // and the gradients of the bands
};

}  // namespace mdapy::dft
