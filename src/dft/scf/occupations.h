// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// The occupations of the bands and the Fermi level, on the host. Fixed
// occupations fill the lowest bands of every k-point. A smearing of width
// sigma occupies a level e by f((e - mu) / sigma) of the step smeared by
//   Gaussian:               delta(u) = exp(-u^2) / sqrt(pi)
//   Fermi-Dirac:            delta(u) = 1 / (4 cosh^2(u / 2))
//   Methfessel-Paxton (1):  delta(u) = exp(-u^2) (3/2 - u^2) / sqrt(pi)
//   Marzari-Vanderbilt:     delta(u) = exp(-s^2) (1 + sqrt(2) s) / sqrt(pi), s = u + 1/sqrt(2)
// with f(u) the integral of delta from u to infinity. The Fermi level mu is
// bracketed and bisected until the bands hold the electrons. The free energy
// F = sum w f e + ... - TS takes the smearing term
//   -TS = sigma sum_k w_k f_max sum_n e(u_n),  e(u) = int_-inf^u t delta(t) dt,
// so that dF/de_n = w_k f_max f_n at a fixed number of electrons.
//
// A fixed total moment M of collinear spins (occupy_fixed_moment) holds
// N_up = (N + M) / 2 and N_down = (N - M) / 2 electrons, each spin with its
// own level mu_s and its own smearing term: F is then the free energy at
// fixed (N_up, N_down), dF/dM = (mu_up - mu_down) / 2 and dF/dN = (mu_up +
// mu_down) / 2.
//
// An excited state (occupy_followed) gives some orbitals, each a band of one
// spin, occupations of their own; the other electrons of each spin fill the
// lowest of its other bands. The energy of the bands so filled is stationary
// for the eigenvectors of the Hamiltonian of their density, whatever the
// occupations, so that dE/df of an orbital is its eigenvalue.

#pragma once

#include <array>
#include <complex>
#include <string>
#include <vector>

namespace mdapy::dft {

enum class Smearing { Fixed, Gaussian, FermiDirac, MethfesselPaxton, MarzariVanderbilt };

Smearing smearing_of(const std::string& name);

struct Occupation {
    std::vector<double> f;  // (k-points, bands), from 0 to 1 (MP and MV a little beyond)
    double fermi = 0.0;     // mu; for fixed occupations the highest occupied level
    double entropy = 0.0;   // -TS, hartree
    double lowest_empty = 0.0;  // for fixed occupations the lowest empty level, else mu
    // of a fixed total moment the levels of spin up and down (NaN of a spin
    // without electrons), fermi then their mean, with fixed occupations the
    // higher of them; else both mu
    std::array<double, 2> levels{};
};

// eigenvalues (k-points, bands) row by row and the weights of the k-points,
// adding up to one, or to two over the k-points of both spins; f_max the
// electrons a band holds (2 without spin, 1 with). Fixed occupations fill the
// same bands at every row.
Occupation occupy(const std::vector<double>& eigenvalues, const std::vector<double>& weights, int bands,
                  double electrons, double f_max, Smearing smearing, double sigma);

// Collinear spins of a fixed total moment (Bohr magnetons): the rows of spin
// up, then as many of spin down, the weights of each spin adding up to one;
// (electrons + moment) / 2 of them in the bands of spin up and (electrons -
// moment) / 2 in those of spin down, each spin with its own level. A spin
// without electrons has empty bands and no level.
Occupation occupy_fixed_moment(const std::vector<double>& eigenvalues, const std::vector<double>& weights, int bands,
                               double electrons, double moment, Smearing smearing, double sigma);

// An orbital of collinear spins with an occupation of its own: its spin (0 up,
// 1 down), its band where the bands are filled from the lowest (which names it),
// its occupation from 0 to 1, and the band that is this orbital now.
struct FollowedOrbital {
    int spin = 0, name = 0;
    double occupation = 0.0;
    int band = 0;
};

// Collinear spins at one k-point, eigenvalues (2, bands): each spin has the
// electrons of the total moment (occupy_fixed_moment, whole numbers), those of
// its orbitals of name below that number replaced by the occupations of its
// orbitals, the others in its lowest other bands. levels are the highest
// band of each spin that holds electrons, fermi the higher of them and
// lowest_empty the lowest band that is not full.
Occupation occupy_followed(const std::vector<double>& eigenvalues, int bands, double electrons, double moment,
                           const std::vector<FollowedOrbital>& orbitals);

// The band of each orbital among the bands: weights (orbitals, bands) are
// |<r|S|psi_b>|^2 of the reference r of each orbital with the bands of its
// spin. The orbitals of one spin and occupation are one subspace, the
// weight of a band in it the sum over them; the largest weights are taken
// first. The bands of a subspace go to its orbitals in the order of their
// names. overlaps gets the weight of the band of each orbital in its subspace.
std::vector<int> assign_followed(const std::vector<FollowedOrbital>& orbitals, const std::vector<double>& weights,
                                 int bands, std::vector<double>& overlaps);

// The bands of one spin turned so that the orbitals followed go on from the
// step before. Within kPartners (hartree) of an orbital, partners such as the
// e level of a defect, one of them filled, cross as the atoms move: the energy
// the electron feels from itself holds the filled one up, the Jahn-Teller
// distortion lowers it. There the eigenvectors of H turn into each other at any
// perturbation, and with them the density. So the bands of such a level are
// taken from H and a number times the projector on the orbitals of the step
// before, below zero for those that hold electrons moved up and above for those
// left, another number for each occupation: an orbital stays at least kApart
// (hartree) away from the others, and turns to where the energy is lower. Once the
// orbitals no longer turn they are eigenvectors of H as before, as the
// projector is a number on each of them.
// Partners farther apart keep their order, and their field settles in fewer
// steps without the projector.
constexpr double kPartners = 0.005, kApart = 0.02;
// The bands first ... first + count - 1 as combinations of themselves, turn
// (count, count) by columns
struct TurnedBands {
    int first = 0, count = 0;
    std::vector<std::complex<double>> turn;
};
// energies (bands) ascending and products (orbitals, bands), <r|S|psi_b> of the
// orbitals r of the step before, both replaced by those of the turned bands,
// their energies <H>, ascending; the orbitals of the spin, electrons of which
// fill its lowest bands in the ground state: those of equal occupation are one
// subspace, and a level that holds one subspace alone is not turned.
// in_level (orbitals): 1 of those whose level was turned.
std::vector<TurnedBands> turn_partners(std::vector<double>& energies, std::vector<std::complex<double>>& products,
                                       const std::vector<FollowedOrbital>& orbitals, int electrons,
                                       std::vector<char>& in_level);

// f(u) and e(u) of a smearing
double smeared_occupation(Smearing smearing, double u);
double smeared_entropy(Smearing smearing, double u);
// delta(u) = -df/du of a smearing, 0 of fixed occupations
double smeared_delta(Smearing smearing, double u);

}  // namespace mdapy::dft
