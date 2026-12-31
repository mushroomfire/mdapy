// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Field evaporation of a needle, atom by atom, and the flight of the ions, as in
// an atom probe. Lengths in Å.
//
// The needle is a conductor at the potential 1, whose surface atoms and the
// elements that continue its shank carry charges q in units where a charge has
// the potential q / r:
//
//     sum_(j != i) q_j / r_ij + c_i q_i = 1,   c_i = kSelfPotential / sqrt(A_i).
//
// The atom with the largest field over its evaporation field leaves. The charges
// around it are then solved again with all others held, and the potentials and
// fields at all charges follow; what this leaves out stays in the potentials and
// is taken up by the next solution nearby. From time to time all charges are
// solved together.
//
// Slots: a charge keeps its slot while a batch of atoms leaves. The changes of
// the charges are written down, so that the ions of a batch fly at once, each in
// the field that its own departure left.
//
// The work on all charges is in ChargeSpace, which a device can hold; the
// bookkeeping of the atoms is on the host.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "core/parallel.h"

namespace mdapy::analysis {

// The potential of a flat triangular lattice of charges at one of them, of the
// charge itself, times sqrt(area) / q, when the lattice acts as a smooth sheet.
constexpr double kSelfPotential = 3.921034;

// Ratios of field and evaporation field this close to the largest are as good as
// equal: more than the charges are off, less than sites that differ.
constexpr double kEqual = 1e-6;

struct ChargeSites {
    std::int64_t count = 0;
    std::vector<double> x, y, z;
    std::vector<double> self;     // c_i
    std::vector<double> nx, ny, nz;  // outward normals
    // 1 / evaporation field; negative for an atom that stays, 0 for elements and
    // for an atom that is gone
    std::vector<double> weight;
    std::vector<std::int64_t> atom;  // -1 for elements of the shank
};

// The sites at slots, in this order.
ChargeSites selected(const ChargeSites& sites, const std::vector<std::int64_t>& slots);

// An ion at its start: the field is that after the first `changes` changes of the
// batch.
struct IonStart {
    double position[3];
    double velocity[3];  // the kinetic energy v^2 / 2 in units of the energy at the potential 1
    std::int64_t changes;
};

struct FlightLimits {
    double center[3];
    double far;        // the distance from the center where the direction is final
    double scale;      // the length of the first step and of the tolerance at the start
    double tolerance;  // of each step, relative
};

struct Choice {
    std::int64_t slot = -1;
    // the largest field at the potential 1 over the evaporation field, among the
    // atoms that may leave and among those that stay
    double largest = 0.0, held = 0.0;
};

class ChargeSpace {
public:
    virtual ~ChargeSpace() = default;
    // New sites with their charges.
    virtual void load(const ChargeSites& sites, const std::vector<double>& charges) = 0;
    // All charges from the present ones, by conjugate gradients, until no potential
    // is off by more than tolerance; then the potentials and fields. Returns the
    // steps, -1 when most were not enough.
    virtual int solve(double tolerance, int most, const Control& control) = 0;
    // The sites from the slot first on are new, without charge.
    virtual void append(const ChargeSites& sites, std::int64_t first) = 0;
    // The normals and the weights at slots are those of sites.
    virtual void renew(const ChargeSites& sites, const std::vector<std::int64_t>& slots) = 0;
    // Only these slots stay, in this order. Between batches.
    virtual void keep(const std::vector<std::int64_t>& slots) = 0;
    // Charges and potentials at slots.
    virtual void read(const std::vector<std::int64_t>& slots, double* charges,
                      double* potentials) const = 0;
    // Charges at slots change; potentials and fields follow. Written down.
    virtual void change(const std::vector<std::int64_t>& slots, const std::vector<double>& by) = 0;
    // The site of the largest ratio, among those as good as equal the one of the
    // first atom. With steepness > 0 one drawn with the probability
    // exp(-steepness (1 - ratio / largest)), draw in (0, 1).
    virtual Choice choose(double steepness, double draw) const = 0;
    // The direction at the end of the flight of each ion, 3 each, NaN for one that
    // does not arrive. Ends the batch: the changes are forgotten.
    virtual void fly(const std::vector<IonStart>& ions, const FlightLimits& limits,
                     double* directions) = 0;
    virtual void charges(std::vector<double>& out) const = 0;
    virtual void fields(double* potentials, double* fields) const = 0;  // tests
};

std::unique_ptr<ChargeSpace> host_charges();

enum class Emission { none, lateral, roll_up };

struct EvaporationSample {
    std::int64_t count;
    const double* positions;        // 3 each
    const double* inverse_fields;   // 1 / evaporation field, Å / V
    const double* ion_charges;      // of each atom, for the energies of the emission
    const bool* fixed;              // atoms that never leave
    const bool* end;                // atoms at the cut that carry no charge
    double shell;                   // neighbors are closer
    double around;                  // the atoms closer than this make the normal
    double reach;                   // the charges closer than this are solved again
    double exposed;                 // an atom of the first surface is so far from the center of those
    int coordination;               // neighbors of an atom inside, 0 for the most common number
    double area;                    // of an atom
    std::int64_t elements;          // of the shank
    const double* element_positions;
    const double* element_areas;
    double steepness;               // barrier / k_B T, 0 for the largest field
    Emission emission;
    double energy, spread;          // of the emission in eV: a normal distribution cut at 0
    double distance;                // of nearest neighbors, for the roll-up
    double voltage;                 // V, 0 for that of each ion
    std::uint64_t seed;
    FlightLimits flight;
};

struct EvaporationResult {
    std::vector<std::int64_t> atoms;
    std::vector<double> directions;  // 3 each, NaN for an ion that does not get away
    std::vector<double> ratios;      // the largest field at 1 V over the evaporation field, 1 / V
    std::int64_t first_fixed = -1;   // the first ion for which an atom that stays had a larger ratio
    bool converged = true;           // false when the charges were not found
    // the surface at the end, at 1 V: its atoms, the charges and the fields above them
    std::vector<std::int64_t> surface;
    std::vector<double> charges, fields;
};

// Lets up to `ions` atoms leave. Throws InvalidInput for a needle that is not one
// piece.
EvaporationResult evaporate(const EvaporationSample& sample, std::int64_t ions, ChargeSpace& space,
                            const Control& control);

}  // namespace mdapy::analysis
