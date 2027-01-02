// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// MDAPY on an NVIDIA GPU with CUDA: atoms, a neighbor list and potentials
// held on the device. This header has no CUDA syntax, so that the bindings
// compile with the host compiler; the kernels are in the .cu files. The same
// sources compile with HIP for AMD GPUs: see portable.cuh.

#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "calculators/adp.h"
#include "calculators/d3.h"
#include "calculators/eam.h"
#include "calculators/meam.h"
#include "calculators/mirap.h"
#include "calculators/nep.h"
#include "calculators/pair.h"
#include "calculators/spin_bonds.h"
#include "calculators/stillinger_weber.h"
#include "calculators/tersoff.h"
#include "cuda/out_of_memory.h"
#include "monte_carlo/exchange.h"
#include "monte_carlo/semi_grand.h"
#include "monte_carlo/swap.h"

namespace mdapy::cuda {

// Thrown when positions, energies or forces stop being finite.
class NotFinite : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// The name of the device in use; throws std::runtime_error without one.
std::string device_name();

// The device in use: its name, its identifier as nvidia-smi or rocm-smi write
// it, the same for every process on it, its memory in bytes, its compute
// capability and its number of multiprocessors; throws std::runtime_error
// without one.
struct DeviceProperties {
    std::string name;
    std::string uuid;
    std::int64_t memory = 0;
    int major = 0;
    int minor = 0;
    int multiprocessors = 0;
};
DeviceProperties device_properties();

// The number of devices this process sees, 0 without any.
int device_count();

// The device the following allocations and kernels of this process use;
// Throws std::invalid_argument for one it does not see.
void use_device(int device);

// The memory of the device in bytes: free, in all, and what the arrays of this
// process hold; and how many allocations were refused to it so far. What CUDA
// takes for itself, as its context, and other programs show in free alone.
struct DeviceMemory {
    std::int64_t free = 0, total = 0, held = 0, refused = 0;
};
DeviceMemory device_memory();

// Before a run: what the potentials may keep to save time (MIRAP-X) is bounded
// by an equal share of this process among those on its device, of which free
// bytes are free and held bytes held by all of them; without a bound for one
// process. A part of the device stays free, once for all processes.
void share_memory(std::int64_t free, std::int64_t held, int processes);

// For tests: refuses the allocations that would make this process hold more;
// 0 ends it.
void refuse_beyond(std::int64_t bytes);
// For tests: refuses count allocations, those after as many others from now on.
void refuse_some(std::int64_t after, std::int64_t count);

// Mixed: single precision for the distance and the terms of each pair, as
// the GPU package of LAMMPS in mixed precision, double precision for the
// positions and the sums. Double: double precision throughout.
enum class Precision { Mixed, Double };

// A box: the rows of h are its vectors, lo its origin, pbc the directions it
// is periodic along.
struct Box {
    double h[9];
    double lo[3];
    bool pbc[3];
};

// The grid of the electrons of a two-temperature model over an orthogonal
// periodic box (simulation/_electrons.py): its corner, the edges of a cell and
// the cells along each axis; an atom is in the cell floor((x - lo) / step),
// periodic.
struct ElectronGrid {
    double lo[3];
    double step[3];
    int cells[3];
};

// The atoms on the device: positions, species, forces, and the energies and
// virials of the last computation.
class Atoms {
public:
    explicit Atoms(std::int64_t n);
    ~Atoms();
    Atoms(const Atoms&) = delete;
    Atoms& operator=(const Atoms&) = delete;

    std::int64_t size() const;
    // Under MPI: the atoms of this process are the first owned of the
    // caller's, its ghosts after them; the steps of the integrator and every
    // sum over the atoms take the first owned alone, and a neighbor list keeps
    // them first; all by default. owned() gives their number, 0 in a brick
    // without atoms, which may have ghosts.
    void set_owned(std::int64_t owned);
    std::int64_t owned() const;
    // The index among all the atoms of each, (n,) in the caller's order, by
    // which it draws its noise; null for its index in the caller's order.
    void set_ids(const std::int64_t* ids);
    // The ids in the caller's order, (n,).
    void get_ids(std::int64_t* ids) const;

    // A build of the bricks under MPI (simulation/_domain_device.py), the
    // rows those of the places of the atoms on the device, which settle makes
    // the caller's order; the Exchange moves the atoms and adds the ghosts.
    // What each atom carries: its position and species, its images, mass, id,
    // velocity and force, row_bytes each. Each drops what the controls of a
    // run set on the atoms, which the caller gives again, and the energies
    // and virials computed.
    void settle();
    void truncate(std::int64_t count);  // the first count rows kept
    static std::size_t row_bytes();
    // The first owned atoms into the box h (3, 3) of origin lo (3,) along the
    // periodic directions, their images counted.
    void wrap(const double* h, const double* lo, const bool* pbc);
    void set_species(const std::int32_t* species);  // (n,)
    // After a kernel wrote other species on the device: what is kept by species
    // is made again.
    void species_changed();
    void set_positions(const double* positions);    // (n, 3)
    // In the box along its periodic directions after a neighbor list was
    // built, which wraps them; images counts the boxes they were moved by.
    void get_positions(double* positions) const;
    void get_images(std::int32_t* images) const;    // (n, 3)
    void get_forces(double* forces) const;          // (n, 3)
    void get_energies(double* energies) const;      // (n,), after an energy
    void get_virials(double* virials) const;        // (n, 3, 3), after atomic virials
    double total_energy() const;                     // after an energy
    void total_virial(double* virial) const;         // (3, 3), after a virial

    // Molecular dynamics: masses in amu and velocities in Å/ps, and the steps
    // of MDAPY's integrator (simulation/_integrator.py) on every atom.
    void set_masses(const double* masses);          // (n,)
    // Other masses (n,) with velocities for them (_turned of
    // simulation/monte_carlo/_semi_grand.py); free: whether nothing holds an atom.
    void change_masses(const double* masses, bool free);
    void set_velocities(const double* velocities);  // (n, 3)
    // The forces of the last step, as a restart kept them, (n, 3).
    void set_forces(const double* forces);
    void get_velocities(double* velocities) const;
    // The magnetic moments of a SpinHamiltonian: their directions (n, 3),
    // unit vectors or zero for none, their sizes (n,) in Bohr magnetons and
    // the rates (n,) in rad/(ps eV) at which a pull turns each
    // (calculators/spin.h), which the sweeps of a SpinModel turn.
    void set_spins(const double* directions, const double* sizes, const double* rates);
    // The terms of a SpinHamiltonian that each atom has of its own, kept with
    // the atoms as they are sorted: the anisotropy K (n,) in eV and its unit
    // axis (n, 3), and, for atoms at rest, the bonds of the moments, those of
    // a full list of the processor in the caller's order, of which table holds
    // kinds tensors; null for none.
    void set_spin_terms(const double* anisotropy, const double* axes,
                        const calculators::SpinBonds* bonds, std::int64_t kinds);
    void get_spins(double* directions) const;        // (n, 3)
    void get_spin_sizes(double* sizes) const;        // (n,)
    // The fields on the moments that SpinModel::fields computed last, (n, 3)
    // eV per Bohr magneton.
    void get_spin_fields(double* fields) const;
    // Atoms that come and go between two steps (simulation/_controls.py,
    // Deposit), the others where they are with what the controls set on
    // them; the forces, energies and virials computed are gone, and the next
    // update of a neighbor list builds it. chosen: which 0, the atoms with
    // x . normal > offset that move along the normal, 1 those with
    // |x . normal - offset| < reach, in the order of the caller, (count, 7)
    // the position, the velocity and the index of each. erase takes out the
    // atoms of ascending indices (count,), the later ones moved up. insert puts count
    // atoms after the others, their ids from first on, free, with no force
    // added and in the groups of the bits.
    std::vector<double> chosen(int which, const double* normal, double offset, double reach);
    void erase(const std::int32_t* gone, std::int64_t count);
    void insert(std::int64_t count, const double* positions, const double* velocities,
                const double* masses, const std::int32_t* species, std::int64_t first,
                std::int32_t groups);
    void kick(double c);                            // v += c f / m
    void drift(double dt);                          // x += dt v
    void kick_drift(double c, double dt);           // kick(c), then drift(dt)
    void scale(double fx, double fy, double fz);    // v *= (fx, fy, fz)
    // v_x -= half (v_y xy + v_z xz), then v_y -= half v_z yz
    void shear(double half, double yz, double xz, double xy);
    // x = lo + (x - old_lo) old_inverse h: the atoms carried with the box
    void remap(const double* old_lo, const double* old_inverse, const double* lo,
               const double* h);
    // v = c1 v + c2 sqrt(kt / m) g, g Gaussian of a seed and a counter; with
    // keep, the noise less the velocity of the center of mass that it gives
    // (its momentum over the mass of all the atoms), so that the momentum is
    // kept and the noise is that of the equilibrium at a fixed momentum
    void langevin(double c1, double c2, double kt, std::uint64_t seed, std::uint64_t counter,
                  bool keep = false);
    // The two halves of langevin with keep, for the noise of every process:
    // draw_noise draws it and gives the sums of m dv and of m, (4,);
    // keep_noise then sets v = c1 v + dv - center, (3,) the sum of m dv over
    // that of m.
    void draw_noise(double c2, double kt, std::uint64_t seed, std::uint64_t counter,
                    double* total);
    void keep_noise(double c1, const double* center);
    void kinetic(double* tensor) const;  // (3, 3), the sum of m v v
    // The directions in which each atom may move, (n, 3) in the axes of the
    // system, whose vectors are those of the atoms times rotation (3, 3)
    // transposed; then restrict_* removes the other components of the forces
    // or the velocities, as simulation/_integrator.py does on the processor.
    void set_movable(const bool* movable, const double* rotation);
    void clear_movable();  // every atom moves freely
    void restrict_forces();
    void restrict_velocities();

    // The controls of a run (simulation/_controls.py): the velocities of the
    // components the movable mask holds, (n, 3) in the frame of the atoms
    // and zero where they move freely, which restrict_velocities sets; forces
    // added to the atoms, (n, 3), which add_forces adds; and the groups of the
    // atoms, (n,), bit k for group k. Null clears each.
    void set_prescribed(const double* velocities);
    void set_added(const double* forces);
    void add_forces();
    void set_groups(const std::int32_t* bits);
    // (count, 3): the sums of the forces of the atoms of groups 0 to count - 1.
    void group_forces(int count, double* sums) const;
    // The sum of m |v|^2 over the components that move freely.
    double kinetic_free() const;
    // A Langevin bath on group bit, v = c1 v + c2 sqrt(kt / m) g in the
    // directions that move freely, g Gaussian of a seed and a counter; the
    // change of the sum of m |v|^2 / 2 of its atoms.
    double bath(int bit, double c1, double c2, double kt, std::uint64_t seed,
                std::uint64_t counter);
    // One move of force-bias Monte Carlo (monte_carlo/force_bias.h) of the atoms
    // of group bit (every atom for -1), along the axes of the system in which they
    // move freely, the vectors of the atoms being those of the system times
    // rotation (3, 3); up to most along each for an atom of mass lightest.
    void force_bias(int bit, const double* rotation, double most, double lightest, double kt,
                    std::uint64_t seed, std::uint64_t draw);
    // The sum over these atoms and axes of the square of the force times the
    // largest move.
    double force_bias_squares(int bit, const double* rotation, double most, double lightest) const;
    // The atoms of group bit (every atom for -1) coupled to the electrons of
    // grid: v = c1 v + c2 sqrt(kt / m) g in the directions that move freely,
    // c1, c2 and kt (cells,) those of the cell of each atom, g Gaussian of a
    // seed and a counter; out (cells,) the change of m |v|^2 / 2 of the atoms of each
    // cell, summed in fixed point so that the sums do not depend on the order
    // of the additions.
    void electron_bath(int bit, const double* c1, const double* c2, const double* kt,
                       const ElectronGrid& grid, std::uint64_t seed, std::uint64_t counter,
                       double* out);
    // The number of the atoms of group bit (all atoms for -1) in each cell of
    // grid, out (cells,): the cells with atoms hold the electrons.
    void cell_counts(int bit, const ElectronGrid& grid, double* out) const;

    // A Switch (simulation/_controls.py): the forces kept, then those of
    // another interaction computed, then f = (1 - weight) kept + weight f;
    // with other false, f = (1 - weight) f, the other none.
    void stash_forces();
    void mix_forces(double weight, bool other);
    // Springs to sites, (n, 3) in the frame of the atoms, and their
    // constants, (n,); null clears them. springs gives their forces and
    // energies in place of those of the atoms, the positions unwrapped by
    // their images in the box h, and their total energy.
    void set_springs(const double* sites, const double* constants);
    double springs(const double* h);
    // The field of HNEMD, (3,) in the frame of the atoms: each atom pushed by
    // W_i^T field, W_i its virial, less the mean of the pushes; after a
    // computation of the virials of each atom.
    void drive(const double* field);
    // Its two halves, for the mean of every process: push gives the sum of
    // the pushes, (3,), pushed adds them less a mean, (3,).
    void push(const double* field, double* total);
    void pushed(const double* mean);
    // (3,) the potential part of the heat flux times the volume, sum_i W_i v_i.
    void heat_flux(double* flux) const;
    // With the energies each atom carries, after drive: each atom pushed by
    // the field times its energy E_i less the mean of the energies, E_i its
    // own energy and its kinetic energy at the velocity v + kick f / m;
    // mvv2e: amu Å^2/ps^2 in eV.
    void convect(const double* field, double kick, double mvv2e);
    // Its two halves: carried gives the sum of the energies, convected
    // pushes the atoms by the field times their energies less a mean.
    double carried(double kick, double mvv2e);
    void convected(const double* field, double mean);
    // (3,) the part of the heat flux times the volume that the atoms carry,
    // sum_i E_i v_i, of their own energies and velocities now.
    void energy_flux(double mvv2e, double* flux) const;
    // A flat wall (simulation/_controls.py): each atom with x . normal <
    // offset put back by as much, its velocity along the normal made
    // 2 speed - v . normal; normal (3,) a unit vector in the frame of the
    // atoms, into the side they are kept on.
    void reflect(const double* normal, double offset, double speed);
    // The multiscale shock technique (LAMMPS's fix msst): the sum of the
    // squares of the velocities; and the velocities half a step on,
    // v = exp(d t) (c + d v - c exp(-d t)) / d, or its expansion for a small
    // d t, with c = ftm2v f / m and d = base / m, less axial along the axis,
    // kept unless trial; the sum of their squares.
    double speed_squares() const;
    // The largest time step in which no atom moves farther than distance by
    // its velocity and its force, as LAMMPS's fix dt/reset.
    double step_limit(double distance, double ftm2v) const;
    // A virtual indenter (LAMMPS's fix indent): kind 0 a sphere about at, 1 a
    // cylinder through at along the axis, 2 the region beyond the plane at[0]
    // across the axis; K (R - r)^2 out of a sphere or a cylinder (sign 1) or
    // into it (-1), the displacements in the minimum image of LAMMPS in the
    // box h with pbc, or K d^2 back across the plane on the side sign. The
    // forces added; out (4,) its energy and the force on it.
    void indent(int kind, int axis, double sign, double k, double radius, const double* at,
                const double* h, const bool* pbc, double* out);
    double msst_kick(double half, double base, double axial, int axis, bool trial,
                     double ftm2v);

    struct Impl;
    Impl& impl() { return *impl_; }
    const Impl& impl() const { return *impl_; }

private:
    std::unique_ptr<Impl> impl_;
};

// A full neighbor list on the device, of the pairs closer than the cutoff
// and a skin, by the minimum image along the periodic directions.
class Neighbors {
public:
    Neighbors(double cutoff, double skin);
    ~Neighbors();
    Neighbors(const Neighbors&) = delete;
    Neighbors& operator=(const Neighbors&) = delete;

    // Builds the list if it was never built, the number of atoms changed, or
    // the atoms and the box moved more than half the skin allows since it
    // was; true if it built. Throws std::invalid_argument for a box that is
    // not thicker than the cutoff and the skin along a periodic direction,
    // where an atom would reach an image of itself. Where it is thinner than
    // twice those, a pair can be in the list through several images.
    // Building wraps the atoms into the box along its periodic directions, but
    // not under MPI, where the caller does before it takes the ghosts: an atom
    // on a face, wrapped again by each process in the box of its brick, could
    // end on the one side by the rounding of one and on the other by that of
    // another, and its ghost would jump when its place is sent.
    bool update(Atoms& atoms, const Box& box);
    // The two halves of update, for processes that build together: whether
    // it would build, and the build itself. Under MPI the atoms of the
    // process come first in the list and the ghosts after them, the atoms
    // given just before, in the caller's order; stale looks at how far those
    // of the process moved, as its ghosts are atoms of others, and may still
    // be where they were a step before. ghosts: how far from its brick the
    // process took them, when that is farther than the cutoff and the skin.
    bool stale(Atoms& atoms, const Box& box, double ghosts = 0.0);
    void build(Atoms& atoms, const Box& box);
    double cutoff() const;
    double skin() const;
    std::int64_t builds() const;
    // The neighbors of each atom: (n,) counts and (n, most) indices, -1 past
    // the count, and the image of each, 0 to 26 for shifts of -1, 0 or 1
    // boxes along each vector, (s0 + 1) + 3 (s1 + 1) + 9 (s2 + 1); for tests.
    // In the order of the caller's atoms.
    void get(const Atoms& atoms, std::int32_t* counts, std::int32_t* indices,
             std::int32_t* images) const;
    int most() const;

    struct Impl;
    Impl& impl() { return *impl_; }
    const Impl& impl() const { return *impl_; }

private:
    std::unique_ptr<Impl> impl_;
};

// The supercell of the atoms of a box that is thinner than the cutoff and the
// skin along periodic directions, copies[k] boxes along vector k, so that it is
// thicker than them: the potentials compute there, on atoms() and neighbors()
// in box(box), and the results come back to the atoms, whose steps go on as in
// any box. The order of the atoms on the device must stay while it is used: a
// neighbor list of their own changes it.
class Supercell {
public:
    Supercell(std::int64_t n, const int* copies, double cutoff, double skin);
    ~Supercell();
    Supercell(const Supercell&) = delete;
    Supercell& operator=(const Supercell&) = delete;

    std::int64_t size() const;  // of the atoms of the box
    Atoms& atoms();
    Neighbors& neighbors();
    Box box(const Box& box) const;
    // The copies where the atoms are now in their box, with their species and
    // moments, and the list built when Neighbors::stale says so, true then: the
    // atoms are wrapped into their box, as Neighbors::update wraps them.
    bool update(Atoms& atoms, const Box& box);
    // The species or the moments of the atoms alone, changed since.
    void set_species(const Atoms& atoms);
    void set_moments(const Atoms& atoms);
    // The forces of the last computation of the supercell to the atoms, and the
    // energies and virials it computed: the mean of the copies of each atom, so
    // that their sums are those of one box.
    void fold(Atoms& atoms) const;
    // The same of the fields on the moments.
    void fold_fields(Atoms& atoms) const;

    struct Impl;
    const Impl& impl() const { return *impl_; }

private:
    std::unique_ptr<Impl> impl_;
};

// Electronic stopping, as LAMMPS's fix electron/stopping: the stopping power
// of each species at energies in eV, ascending, linear in between.
class Stopping {
public:
    // energies (count,), values (species, count) in eV/Å.
    Stopping(const double* energies, int count, const double* values, int species);
    ~Stopping();
    Stopping(const Stopping&) = delete;
    Stopping& operator=(const Stopping&) = delete;

    // Each atom of group bit (every atom for -1) with a kinetic energy
    // m v^2 mvv2e / 2 of least and of the first energy or more, and with
    // needed neighbors or more closer than cutoff in the list, which must be
    // up to date, slowed by -S v / |v|, S of its species at its energy; out
    // (2,): the sum of S |v| and the number of them beyond the last energy;
    // with a grid, cells (its cells,) the sum of S |v| of the atoms of each.
    // With a supercell of the atoms, neighbors and box are its own.
    void apply(Atoms& atoms, Neighbors& neighbors, const Box& box, double least, int needed,
               double cutoff, int bit, double mvv2e, double* out,
               const ElectronGrid* grid = nullptr, double* cells = nullptr,
               const Supercell* supercell = nullptr) const;

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

// Values of the atoms, the ghosts after those of the process, that a potential
// holds on the device: value v of atom i, of width, at data[i * step + v * pitch].
struct Part {
    void* data = nullptr;
    int width = 0;
    std::int64_t step = 1, pitch = 1;
};

// What the processes exchange between two stages of a potential
// (Potential::moves): the values of the atoms sent to their ghosts, or in
// reverse those of the ghosts added to their atoms; of float with single, else
// of double.
struct Move {
    bool reverse = false;
    bool single = false;
    std::vector<Part> parts;
    int width() const {
        int total = 0;
        for (const Part& p : parts) total += p.width;
        return total;
    }
    std::size_t bytes() const {  // of a row
        return static_cast<std::size_t>(width()) * (single ? sizeof(float) : sizeof(double));
    }
};

// Under MPI, what the processes of the bricks (simulation/_domain.py) pass
// to each other, packed and unpacked on the device: at a build the atoms that
// move to the brick next to theirs, with all they carry, and the ghosts, each
// message of the borders sending atoms of the caller's order and receiving
// ghosts after the atoms; at each step the positions of the ghosts, shifted
// across a periodic boundary, values of the atoms that a potential needs on
// its ghosts, and the forces on the ghosts, which come back to their atoms.
// What MPI sends and receives is a View: memory of the device itself for an
// MPI that moves it (set_device), else pinned memory of the host, the copy
// of the device's; each is kept from build to build.
class Exchange {
public:
    Exchange();
    ~Exchange();
    Exchange(const Exchange&) = delete;
    Exchange& operator=(const Exchange&) = delete;

    struct View {
        void* data;
        std::size_t bytes;
        bool device;
    };
    void set_device(bool device);
    bool device() const;

    // -- a build: messages added from 0 after clear ----------------------
    void clear();
    int messages() const;
    // The brick of each atom along vector d, between the faces cuts
    // (counts + 1, fractions of it), as a step from at, the nearer way round
    // when periodic: {the atoms that step one brick down, up, the largest
    // step}, 127 for a position that is not finite.
    std::array<std::int64_t, 3> leaving(const Atoms& atoms, int d, const double* h,
                                        const double* lo, const double* cuts, int counts,
                                        int at, bool periodic);
    // What the atoms that step down (side 0) or up (1) carry, row_bytes each;
    // the memory for count atoms that come from the brick the other way.
    View pack_leaving(const Atoms& atoms, int side);
    View receive_arriving(int side, std::int64_t count);
    // The atoms that stay, then those that came, side 0 first.
    void migrate(Atoms& atoms);
    // Message messages(): the rows from begin to end with a fractional
    // coordinate along d in [low, high), none when none, their positions plus
    // shift (3,) and ids packed, ghost_bytes each; its count.
    std::int64_t border(const Atoms& atoms, int d, const double* h, const double* lo,
                        double low, double high, std::int64_t begin, std::int64_t end,
                        bool none, const double* shift);
    View border_out(int k) const;
    View border_in(int k, std::int64_t count);
    // The ghosts message k received added after the atoms.
    void append_border(Atoms& atoms, int k);
    static std::size_t ghost_bytes();
    // After the neighbor list sorted the atoms: the places of the rows each
    // message sends and receives.
    void place(const Atoms& atoms);

    // -- each step ---------------------------------------------------------
    std::int64_t sent(int k) const;
    std::int64_t received(int k) const;
    // The positions message k sends, plus shift (3,), (sent, 3); the memory
    // for those it receives, unpacked into its ghosts.
    View pack_positions(const Atoms& atoms, int k, const double* shift);
    View receive_positions(int k);
    void unpack_positions(Atoms& atoms, int k);
    // The values of a Move of a potential, move.width() a row: forward,
    // those of the atoms message k sends, written to the ghosts it
    // receives; in reverse, those of these ghosts, added to the atoms.
    View pack_move(const Move& move, int k);
    View receive_move(const Move& move, int k);
    void unpack_move(const Move& move, int k);
    // The forces on the ghosts message k received, (received, 3), sent back;
    // those that come back for the atoms it sent, added to theirs.
    View pack_forces(const Atoms& atoms, int k);
    View receive_forces(int k);
    void add_forces(Atoms& atoms, int k);
    // The same of the virials of the atoms, (received, 9) and (sent, 9).
    View pack_virials(const Atoms& atoms, int k);
    View receive_virials(int k);
    void add_virials(Atoms& atoms, int k);

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

// A potential on the device.
class Potential {
public:
    virtual ~Potential() = default;
    virtual double cutoff() const = 0;
    virtual int species() const = 0;
    // The forces on the atoms, and their energies and virials when asked:
    // their totals, and with atomic those of each atom as the processor
    // shares them out; without, their sums alone are right: a potential may
    // leave the shares of each term with its centre, or leave out what moves
    // shares between atoms, and Atoms::get_virials throws. The list must be up
    // to date.
    virtual void compute(Atoms& atoms, Neighbors& neighbors, const Box& box, bool energy,
                         bool virial, bool atomic) = 0;
    // The forces, and the energies and virials of the atoms that give the
    // heat flux: those of compute with atomic, but for the many-body
    // potentials whose shares of a term are LAMMPS's, Stillinger-Weber and
    // Tersoff, which leave each term whole with its centre and give the
    // virials of Fan et al., PRB 92, 094301 (2015).
    virtual void compute_heat(Atoms& atoms, Neighbors& neighbors, const Box& box) {
        compute(atoms, neighbors, box, true, true, true);
    }
    // Under MPI: whether the potential computes the atoms of the process, the
    // first owned, from ghosts within its cutoff and the skin alone, in
    // stages() stages, the values of moves() exchanged after each; heat,
    // those of compute_heat. One that does not needs ghosts within twice its
    // cutoff.
    virtual bool thin() const { return false; }
    // Whether such a potential leaves forces on the ghosts, and with heat
    // their virials, which go back to their atoms.
    virtual bool reverse() const { return false; }
    // Whether the virial of each atom is gathered from the energies of its
    // neighbors, so that the ghosts hold some of those of the process, which
    // go back whenever virials are computed.
    virtual bool gathered() const { return false; }
    virtual int stages() const { return 1; }
    virtual void compute_stage(int stage, Atoms& atoms, Neighbors& neighbors, const Box& box,
                               bool energy, bool virial, bool heat) {
        if (stage != 0) return;
        if (heat) {
            compute_heat(atoms, neighbors, box);
        } else {
            compute(atoms, neighbors, box, energy, virial, false);
        }
    }
    // What the processes exchange after a stage, in this order, before the
    // next; atomic, whether the stages compute the virials of each atom, for
    // the heat flux, not their total alone.
    // Which moves there are, their widths and their precision depend on the
    // potential and the arguments alone, not on the atoms, so that they are
    // the same on every process, one without atoms too. Their pointers are
    // those of the arrays as compute_stage(stage) left them, valid until the
    // next compute, compute_heat or compute_stage of the potential, which may
    // allocate them anew: ask again after each stage, keep none.
    virtual std::vector<Move> moves(int /*stage*/, bool /*atomic*/) { return {}; }
    // Throws std::logic_error for an error the device recorded in a
    // computation since the last check, one its kernels note rather than
    // stop at. Reads the device, so called where the host waits anyway.
    virtual void check() {}
    // Gives back the memory that only saves time, until the next computation.
    virtual void release_kept() {}
    // For tests: in how many parts the last computation went through the pairs,
    // for a potential that does so as the memory allows; else 0.
    virtual std::int64_t chunks() const { return 0; }
    // Whether the energy depends on the magnetic moments of the atoms, and
    // the field -dE/dm on every moment, in eV per Bohr magneton, as the
    // moments (Atoms::set_spins) and the atoms are, kept with the atoms; 0 for
    // an atom without a moment. The list must be up to date.
    virtual bool magnetic() const { return false; }
    virtual void fields(Atoms& atoms, Neighbors& neighbors, const Box& box);
};

// The energy of the magnetic moments of the atoms (calculators/_spin.py): the
// exchange of the pairs within the cutoff, J of the Bethe-Slater curve
// 4 a x (1 - b x) exp(-x), x = (r / d)², or, with distances, that of the shell
// whose distance is nearest (no forces); less offset times J; an easy axis;
// the field on a moment of one Bohr magneton in eV.
struct SpinParameters {
    double a = 0.0, b = 0.0, d = 1.0;
    std::vector<double> distances, couplings;  // of shells, ascending; empty for the curve
    double cutoff = 0.0;
    double offset = 0.0;
    double anisotropy = 0.0;
    double axis[3] = {0.0, 0.0, 1.0};
    double field[3] = {0.0, 0.0, 0.0};
    // the energy of the size m of a moment, landau[0] m² + landau[1] m⁴ +
    // landau[2] m⁶
    double landau[3] = {0.0, 0.0, 0.0};
    // whether pairs have an exchange by their distance, and whether the atoms
    // have terms of their own (Atoms::set_spin_terms): bonds, whose exchange
    // is added, and the anisotropy of each, in place of the one here
    bool by_distance = true;
    bool of_atoms = false;
};

// Its potential, of the moments the atoms hold (Atoms::set_spins), and the
// sweeps of their dynamics.
class SpinModel : public Potential {
public:
    // The order of a sweep since the last build of the list: the atoms
    // (n,), in the caller's order, cell after cell, cell c from starts[c] to
    // starts[c + 1], starts (cells + 1,); the cells of color q from colors[q]
    // to colors[q + 1], colors (count + 1,). No moment of a cell may feel one
    // of another cell of its color. Given again after every build.
    virtual void set_order(const Atoms& atoms, const Neighbors& neighbors,
                           const std::int64_t* order, const std::int64_t* starts,
                           std::int64_t cells, const std::int64_t* colors, int count) = 0;
    // Turns every moment once for the time h in ps (spin_sweep of
    // calculators/spin.h): the colors one after the other, the cells of a
    // color together, the atoms of a cell in their order; backward in the
    // opposite order. With damping and kt in eV above 0, the random fields
    // of a bath, of the seed and the number of the draw.
    virtual void sweep(Atoms& atoms, Neighbors& neighbors, const Box& box, double h,
                       bool backward, bool cayley, int iterations, double damping, double kt,
                       std::uint64_t seed, std::uint64_t draw) = 0;
};
std::unique_ptr<SpinModel> make_spin(const SpinParameters& parameters);

// The moments of the atoms (Atoms::set_spins) moved all together
// (simulation/_spins.py, Spins.together) by the fields that Potential::fields
// of any potential left with the atoms.
//
// Each moment moved, as a vector, by move times its field, and by width times
// three Gaussian numbers of the seed and the number kick: the bath of the
// sizes. Held, a moment keeps its size: move times its size and width times
// the root of its size are taken, and of the move its part across the moment.
void bathe_moments(Atoms& atoms, double move, double width, std::uint64_t seed,
                   std::uint64_t kick, bool held);
// A turn of every moment for twice the time half in ps about its field, at
// rate times the part of it across the moment as it is, with the damping of
// Gilbert and, with width2 above 0, random fields of variance width2 over the
// size of the moment, of the seed and the number draw. start: from the
// moments as they are, kept as the start of the turn; they are then those at
// its middle, with the sizes of the start, and out (7) is not touched.
// Otherwise from that start, about the field computed with the moments as
// they are, those tried for the middle, which stay: the middle found is kept,
// and out gets the largest distance of it from the one tried, its rest, and
// the sums over the atoms of the products of the last three rests, the newest
// first: 00 01 02 11 12 22, 0 for those not there.
void turn_moments(Atoms& atoms, bool start, double half, double rate, double damping,
                  double width2, std::uint64_t seed, std::uint64_t draw, double* out);
// The moments set to the last three middles found, the newest first, times
// the weights (3): those to try next.
void mix_moments(Atoms& atoms, const double* weights);
// The moments at the end of the turn whose middle is the last one found.
void end_turn(Atoms& atoms);

// The Monte Carlo of swaps of monte_carlo/swap.h with the embedded atom method,
// a neuroevolution potential or MIRAP on the device, in double precision (MIRAP in
// mixed too): from the same places, species and seed the draws of the processor,
// and its decisions but for rounding.
class SwapChain {
public:
    // pairs and max_distance as of monte_carlo::SwapChain; no pairs for changes
    // of single atoms alone. nothing: whether the last species of the model is no atom
    // (monte_carlo/nothing.h).
    SwapChain(const calculators::EamPotential& potential,
              const std::vector<std::pair<int, int>>& pairs, std::uint64_t seed,
              double max_distance, bool nothing = false);
    // model prepared (NepModel::prepare)
    SwapChain(const calculators::NepModel& model, const std::vector<std::pair<int, int>>& pairs,
              std::uint64_t seed, double max_distance, bool nothing = false);
    // model of the elements and of the composition of the atoms; precision, at_once and team
    // as make_mirap_swaps (cuda/swap.cuh) takes them
    SwapChain(const calculators::MirapModel& model, const std::vector<std::pair<int, int>>& pairs,
              std::uint64_t seed, double max_distance, Precision precision, std::int64_t at_once,
              int team, bool nothing = false);
    ~SwapChain();
    // The atoms where they are, which start the chain again with the batches of
    // batch_size: from a list of the host that holds every pair within the
    // cutoff, or from the atoms and the list of the dynamics, which must outlive
    // the swaps and not change before trade. species and mask
    // (the atoms that may move, null for all) are in the order of the caller.
    // Throws std::invalid_argument when a pair of species has no atoms.
    void place(std::int64_t n, const std::int32_t* species, const double* positions,
               const double* matrix, const std::int64_t* offsets, const index_t* neighbors,
               const std::int8_t* shifts, const std::uint8_t* mask);
    void place(const Atoms& atoms, Neighbors& neighbors, const Box& box,
               const std::int32_t* species, const std::uint8_t* mask);
    // After the second place and the swaps: the species, masses and velocities
    // of the atoms of the dynamics at their new places.
    void trade(Atoms& atoms);
    std::int64_t atoms() const;
    // As monte_carlo::SwapChain.
    std::int64_t near() const;
    std::int64_t size() const;
    void set_size(std::int64_t size);
    monte_carlo::SwapCounts run(std::int64_t batches, std::int64_t first, double kt);
    // The energy changes in eV when each of count atoms alone becomes one of the
    // species to, and nothing else changes.
    void changes(std::int64_t count, const std::int64_t* atoms, const std::int32_t* to,
                 double* out);
    double energy();
    // (n,) each, in the order of the caller.
    void species(std::int32_t* out) const;
    void origin(std::int64_t* out) const;

private:
    friend class ChangeChain;
    friend class ExchangeChain;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// The Monte Carlo of changes of element of monte_carlo/semi_grand.h on the
// device, of the places, the energies and the precision of a chain of swaps
// without pairs, which must outlive it: from the same places, species and seed
// the draws of the processor, and its decisions but for rounding.
class ChangeChain {
public:
    // set as of monte_carlo::ChangeChain, species of the potential of the chain.
    ChangeChain(SwapChain& chain, std::vector<int> set);
    ~ChangeChain();
    // After each place of the chain, with its species and its mask; the batches
    // are of change_batch_size then.
    void start(const std::int32_t* species, const std::uint8_t* mask);
    // As monte_carlo::ChangeChain; the energy is that of the chain of swaps.
    std::int64_t atoms() const;
    std::int64_t size() const;
    void set_size(std::int64_t size);
    monte_carlo::ChangeCounts run(std::int64_t batches, std::int64_t first, double kt,
                                  const monte_carlo::Weights& weights);
    const std::vector<std::int64_t>& numbers() const;
    void members(std::int32_t* out) const;  // (n,), in the order of the caller

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// The Monte Carlo of atoms that come and go of monte_carlo/exchange.h, whose
// energies, and what is kept of each atom, are of a chain of swaps on the device of
// a potential with nothing, which must outlive it. The order of the points and the
// decisions are made by the processor, by the same code as its own.
class ExchangeChain {
public:
    explicit ExchangeChain(SwapChain& chain, std::uint64_t seed);
    ~ExchangeChain();
    // The atoms and trial points where they are, in the order and with the list
    // that monte_carlo::ExchangeChain takes.
    void place(std::int64_t n, const std::int32_t* species, const double* positions,
               const double* matrix, const double* origin, const bool* pbc,
               const std::int64_t* offsets, const index_t* neighbors, const std::int8_t* shifts,
               int gas, const std::uint8_t* points);
    monte_carlo::ExchangeCounts round(std::uint64_t number, double kt, double log_ratio,
                                      double min_distance);
    double energy();
    const std::vector<std::int32_t>& species() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Potentials added together: each computes in turn, its forces, energies
// and virials added to those of the ones before; the parts must outlive it.
std::unique_ptr<Potential> make_overlay(std::vector<Potential*> parts);

std::unique_ptr<Potential> make_eam(const calculators::EamPotential& potential,
                                    Precision precision);
std::unique_ptr<Potential> make_pair(const calculators::PairPotential& potential,
                                     Precision precision);
// D3, which finds its pairs itself (calculators/d3.h)
std::unique_ptr<Potential> make_d3(const calculators::D3Potential& potential,
                                   Precision precision);
std::unique_ptr<Potential> make_adp(const calculators::AdpPotential& potential,
                                    Precision precision);
std::unique_ptr<Potential> make_stillinger_weber(
    const calculators::StillingerWeberPotential& potential, Precision precision);
std::unique_ptr<Potential> make_tersoff(const calculators::TersoffPotential& potential,
                                        Precision precision);
std::unique_ptr<Potential> make_meam(const calculators::MeamPotential& potential,
                                     Precision precision);
// model prepared (NepModel::prepare)
std::unique_ptr<Potential> make_nep(const calculators::NepModel& model, Precision precision);
// experts merged (read_mirap, merge_mirap_experts); team, for the tests, the most
// atoms whose readouts share a block of threads (32, 16 in double, 0 for a thread
// for each atom)
std::unique_ptr<Potential> make_mirap(const calculators::MirapModel& model, Precision precision,
                                      int team = 32);
// The generated readouts that make_mirap's mixed precision runs for model on
// the current device, of the local descriptor, then of each message layer
// ("" where none); none at all in a build without them or under a driver that
// cannot launch them. For the tests.
std::vector<std::string> mirap_generated_readouts(const calculators::MirapModel& model);

}  // namespace mdapy::cuda
