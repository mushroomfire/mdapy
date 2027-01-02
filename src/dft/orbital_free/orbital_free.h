// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Orbital-free density functional theory of ions with local pseudopotentials
// in a periodic cell, in hartree atomic units: the electrons as phi, the
// square root of their density on the FFT box, which minimizes
//   E = Ts[n] + int v_ext n + E_H + E_xc + E_II,  n = phi^2,
// with a fixed number of electrons. Euler's equation is H phi = mu phi with
// H = -(1/2) lap + v and dE/dphi = 2 H phi; the minimizer, L-BFGS on the
// sphere of the electrons with the response of the uniform gas as its first
// Hessian, stops when <r|P|r> / N of the residual r = (H - mu) phi, an
// estimate of the error of the energy of an electron, is below the tolerance.
// Waves of the whole box enter; first derivatives leave out those of Nyquist.
// The ions are spread by B-splines on the same box for the local potential and
// the reciprocal part of Ewald's sum, so that both scale with the atoms, and
// their pairs are summed within a radius.

#pragma once

#include <array>
#include <functional>
#include <memory>
#include <vector>

#include "dft/orbital_free/pointwise.h"

namespace mdapy::dft::orbital_free {

struct Options {
    std::array<int, 3> grid{};
    Kinetic kinetic = Kinetic::WangTeter;
    Functional functional = Functional::LdaPw;
    double kt = 0.0;             // of the electrons; 0 the ground state
    double weight = 1.0;         // of the gradient term of Kinetic::Gradient
    double reference = 0.0;      // n0 of the nonlocal kernel, bohr^-3; 0: N / V of the cell
    // gas_at's table with kt, or that of Kinetic::WangGovindCarter; empty with the others
    std::vector<double> table;
    double table_first = 0.0, table_step = 0.0;
    double most = 0.0;           // the density over n0 at which the minimization has run away; 0: none
};

// The local pseudopotential of a species: radial.local_table's values times
// the volume, the charge of the ion and the limit at q = 0
struct Species {
    std::vector<double> table;
    double charge = 0.0, zero = 0.0;
};

struct Parts {  // hartree
    double gradient = 0.0;     // the von Weizsaecker term
    double local = 0.0;        // the semilocal kinetic (free) energy
    double nonlocal = 0.0;
    double external = 0.0, hartree = 0.0, exchange_correlation = 0.0;
    double heat = 0.0;         // minus the temperature times the entropy, held by the others
    double total() const { return gradient + local + nonlocal + external + hartree + exchange_correlation; }
};

struct Outcome {
    Parts parts;
    double ions = 0.0;       // the energy of the ions among themselves
    double level = 0.0;      // mu
    double residual = 0.0;   // the estimated error, hartree an electron
    double least = 0.0, most = 0.0;  // of the density, bohr^-3
    double reference = 0.0;  // n* of the kinetic functional, bohr^-3
    int iterations = 0, transforms = 0;
    bool converged = false, ran_away = false;
    bool vacuum = false;     // in the density of the start
};

// iteration, energy with the ions, estimated error, mu
using Step = std::function<void(int, double, double, double)>;

class OrbitalFree {
public:
    virtual ~OrbitalFree() = default;
    // The cell (rows, bohr), the fractional positions, the species of each
    // atom; dmu_dn the derivative of mu by n of the uniform gas at the
    // temperature less that of the ground state, for the preconditioner.
    virtual void place(const std::array<double, 9>& cell, const std::vector<double>& fractional,
                       const std::vector<int>& kinds, double hot_response) = 0;
    // The ground state from the superposed atoms (order 0), the last phi (1),
    // or the last two or three extrapolated (2, 3).
    virtual Outcome minimize(int order, double tolerance, int most_iterations, const Step& step) = 0;
    // (atoms, 3) and dE/d epsilon (xx, yy, zz, yz, xz, xy) of the last minimum
    virtual std::vector<double> forces() = 0;
    virtual std::array<double, 6> strain() = 0;
    // keeps phi for the next start
    virtual void keep() = 0;
    virtual void density(double* out) = 0;
    // phi given, and E and H phi there: for the tests
    virtual void set(const double* phi) = 0;
    virtual Outcome evaluate(double* h_phi) = 0;
};

std::unique_ptr<OrbitalFree> make_orbital_free(const Options& options, const std::vector<Species>& species);

}  // namespace mdapy::dft::orbital_free
