# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The free atoms of the superposition of atoms: against the levels of the
reference data of NIST, and what every atom obeys."""

import math

import numpy as np
import pytest

from mdapy.errors import CalculationFailed, InvalidParameter
from mdapy.properties import _free_atoms
from mdapy.properties._free_atoms import (
    HEAVIEST,
    configuration,
    core_shells,
    free_atom,
)

# Atomic Reference Data for Electronic Structure Calculations of NIST (Kotochigova,
# Levine, Shirley, Stiles and Clark), relativistic local density approximation, the
# eigenvalues in hartree by shell and twice the total angular momentum
LEVELS = {
    "Al": {
        ("1s", 1): -55.203760,
        ("2s", 1): -3.947002,
        ("2p", 1): -2.572513,
        ("2p", 3): -2.556326,
        ("3s", 1): -0.287574,
        ("3p", 1): -0.102724,
        ("3p", 3): -0.102099,
    },
    "Fe": {
        ("2p", 3): -25.464756,
        ("3d", 3): -0.289195,
        ("3d", 5): -0.283569,
        ("4s", 1): -0.201119,
    },
    "W": {
        ("4f", 5): -1.281779,
        ("4f", 7): -1.199412,
        ("5p", 1): -1.850371,
        ("5d", 3): -0.189701,
        ("5d", 5): -0.162704,
        ("6s", 1): -0.216029,
    },
}


def of_vosko(density):
    """The potential of exchange and correlation with the correlation of Vosko,
    Wilk and Nusair, which the reference data use."""
    n = np.maximum(density, 1e-24)

    def energy(n):
        x0, b, c = -0.10498, 3.72744, 12.9352
        x = (3 / (4 * np.pi * n)) ** (1 / 6)
        q = math.sqrt(4 * c - b * b)
        whole, at0 = x * x + b * x + c, x0 * x0 + b * x0 + c
        angle = np.arctan(q / (2 * x + b))
        bracket = np.log((x - x0) ** 2 / whole) + 2 * (b + 2 * x0) / q * angle
        return (
            n
            * 0.0310907
            * (np.log(x * x / whole) + 2 * b / q * angle - b * x0 / at0 * bracket)
        )

    fermi = (3 * np.pi**2 * n) ** (1 / 3)
    beta = fermi / _free_atoms.LIGHT
    eta = np.sqrt(1 + beta**2)
    correlation = energy(n + 1e-30j).imag / 1e-30
    exchange = -fermi / np.pi * (1.5 * np.arcsinh(beta) / (beta * eta) - 0.5)
    return np.where(density > 1e-24, correlation + exchange, 0.0)


@pytest.mark.parametrize("element", list(LEVELS))
def test_levels_of_the_reference_data(element, monkeypatch):
    monkeypatch.setattr(_free_atoms, "_exchange_correlation", of_vosko)
    levels = free_atom.__wrapped__(element).levels
    for shell, energy in LEVELS[element].items():
        assert levels[shell] == pytest.approx(energy, abs=2e-4), shell


@pytest.mark.parametrize("element", ["H", "O", "Cu", "Gd", "U"])
def test_electrons_and_potential(element):
    atom = free_atom(element)
    assert free_atom(element) is atom  # kept
    weight = 4 * np.pi * np.log(atom.r[1] / atom.r[0]) * atom.r**3
    assert weight @ atom.density == pytest.approx(atom.number, rel=1e-6)
    inner = sum(configuration(atom.number)[s] for s in core_shells(atom.number))
    assert weight @ atom.core == pytest.approx(inner, rel=1e-6, abs=1e-12)
    assert (atom.density >= atom.core).all()
    # the potential of the nucleus at the nucleus, nothing far away
    assert atom.screened[0] == pytest.approx(atom.number, rel=1e-3)
    assert abs(atom.screened[-1]) < 1e-5
    # between the points of the mesh, against the integrals of the density
    r = np.array([0.3, 1.1, 2.7])
    density, core, screened = atom.at(r)
    fine = np.exp(np.linspace(math.log(atom.r[0]), math.log(atom.r[-1]), 40001))
    n = atom.at(fine)[0]
    x = np.log(fine)
    for i, radius in enumerate(r):
        within = np.where(fine < radius, n * fine**3, 0.0)
        beyond = np.where(fine < radius, 0.0, n * fine**2)
        potential = 4 * np.pi * (within.sum() / radius + beyond.sum()) * (x[1] - x[0])
        expected = atom.number - radius * potential
        assert screened[i] == pytest.approx(expected, abs=2e-3 * atom.number**0.5)
    assert (core <= density).all()
    assert atom.reach(1e-3) < atom.reach(1e-6)


def test_configurations():
    """Every atom is neutral and its core is of whole shells."""
    for number in range(1, HEAVIEST + 1):
        shells = configuration(number)
        assert sum(shells.values()) == number
        for shell in core_shells(number):
            assert shells[shell] == 4 * "spdf".index(shell[1]) + 2
    assert configuration(24)["3d"] == 5
    assert configuration(46).get("5s") is None
    assert configuration(78) == configuration(77) | {"5d": 9, "6s": 1}
    assert core_shells(13) == {"1s", "2s", "2p"}
    assert core_shells(29) == core_shells(19) == {"1s", "2s", "2p", "3s", "3p"}
    assert "3d" in core_shells(31) and "4f" in core_shells(74)
    assert core_shells(1) == set()


def test_valence_of_a_file():
    """With the valence of a pseudopotential the rest is the core; the ground state
    given so is the atom itself; an ion has its charge outside."""
    plain = free_atom("Al")
    given = free_atom("Al", (("3p", 1.0), ("3s", 2.0)))
    weight = 4 * np.pi * np.log(plain.r[1] / plain.r[0]) * plain.r**3
    assert weight @ np.abs(given.density - plain.density) < 1e-5
    assert weight @ np.abs(given.core - plain.core) < 1e-5
    ion = free_atom("Ni", (("3d", 8.0), ("3p", 6.0), ("3s", 2.0)), "pbe", 2.0)
    weight = 4 * np.pi * np.log(ion.r[1] / ion.r[0]) * ion.r**3
    assert weight @ ion.density == pytest.approx(26.0, rel=1e-6)
    assert weight @ ion.core == pytest.approx(10.0, rel=1e-6)
    # outside all electrons the potential is that of the charge, but for the constant
    # that takes it to zero at the end of the mesh
    r = np.array([8.0, 14.0])
    potential = ion.at(r)[2] / r
    assert potential[0] - potential[1] == pytest.approx(2 / 8 - 2 / 14, rel=2e-3)
    with pytest.raises(InvalidParameter, match="no closed core"):
        free_atom("Al", (("3p", 2.0),))


def test_gradient_correction():
    """The potential is the derivative of the energy: its integral with the change of a
    density that shrinks is the slope of the energy."""
    from mdapy.calculators._dft.core_spin import _energy

    r = np.exp(np.linspace(math.log(1e-5), math.log(7.0), 3000))
    step = math.log(r[1] / r[0])
    density = 2 * 1.7**3 / np.pi * np.exp(-3.4 * r)
    for functional in ("pbe", "pbesol"):
        change = _free_atoms._gradient_correction(functional, density, r, step)

        def energy(scale):
            # n_s(r) = s^3 n(s r), of the same electrons
            n = scale**3 * 2 * 1.7**3 / np.pi * np.exp(-3.4 * scale * r)
            slope = 3.4 * scale * n
            both = [
                _energy(name, n / 2, n / 2, *(slope**2 / 4,) * 3)
                for name in (functional, "lda")
            ]
            return 4 * np.pi * step * (r**3 * (both[0] - both[1])).sum()

        # dn_s / ds at s = 1 is 3 n + r dn/dr
        moved = 3 * density - 3.4 * r * density
        work = 4 * np.pi * step * (r**3 * change * moved).sum()
        slope = (energy(1.001) - energy(0.999)) / 0.002
        assert work == pytest.approx(slope, rel=2e-3)


def test_refuses():
    with pytest.raises(InvalidParameter, match="end at Lr"):
        free_atom("Rf")


def test_not_converged(monkeypatch):
    monkeypatch.setattr(_free_atoms, "_STEPS", 2)
    with pytest.raises(CalculationFailed, match="does not converge"):
        free_atom.__wrapped__("He")
