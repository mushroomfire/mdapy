# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Moments of spin spirals: their formula, their energy with a model of exchange, and
the precession of a spin wave in spin-lattice dynamics."""

import numpy as np
import pytest

import mdapy
from mdapy import units
from mdapy.build import build_crystal
from mdapy.calculators import SpinHamiltonian
from mdapy.errors import InvalidParameter
from mdapy.properties.magnetism import spiral_supercell
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import Hold


@pytest.fixture
def cell():
    """Two atoms with moments of their own in a box that is not cubic."""
    matrix = [[3.0, 0, 0], [0.4, 3.2, 0], [0.1, -0.3, 4.0]]
    x = np.array([[0.1, 0.2, 0.3], [1.5, 1.6, 2.1]])
    return mdapy.System(x, mdapy.Box(matrix), elements=["Fe", "Co"]).with_columns(
        magmoms=[[2.0, 0, 0.5], [0.3, -1.0, 0.0]]
    )


def test_the_moments_turn_by_the_wave_vector(cell):
    q = np.array([0.25, 0.0, -1 / 3])
    made = spiral_supercell(cell, q, phase=0.3)
    assert len(made) == 2 * 12
    np.testing.assert_allclose(made.box.matrix, np.diag([4, 1, 3]) @ cell.box.matrix)
    # R, the lattice vector of each atom
    lattice = np.linalg.solve(
        cell.box.matrix.T, (made["positions"] - np.tile(cell["positions"], (12, 1))).T
    ).T
    np.testing.assert_allclose(lattice, np.round(lattice), atol=1e-9)
    angle = 2 * np.pi * lattice @ q + 0.3
    m = np.tile(cell["magmoms"], (12, 1))
    expected = np.exp(1j * angle) * (m[:, 0] + 1j * m[:, 1])
    np.testing.assert_allclose(made["magmoms"][:, 0], expected.real, atol=1e-12)
    np.testing.assert_allclose(made["magmoms"][:, 1], expected.imag, atol=1e-12)
    np.testing.assert_array_equal(made["magmoms"][:, 2], m[:, 2])
    assert (np.array(made["element"]) == np.tile(["Fe", "Co"], 12)).all()
    # without a wave the cell itself, and a skewed supercell
    np.testing.assert_allclose(spiral_supercell(cell, [0, 0, 0])["magmoms"], m[:2])
    skewed = spiral_supercell(cell, [0.5, 0.5, 0], supercell=[[1, 1, 0], [-1, 1, 0], [0, 0, 1]])  # fmt: skip
    assert len(skewed) == 4
    np.testing.assert_allclose(skewed["magmoms"][2:, :2], -m[2:4, :2], atol=1e-12)


def spins(q, exchange, angle, supercell):
    """A simple cubic crystal with a cone of the wave vector q, its energy per
    atom above aligned moments and the frequency of its precession, rad/ps."""
    a, m = 3.0, 2.0
    atom = build_crystal("sc", a, elements="Fe").with_columns(
        magmoms=[[m * np.sin(angle), 0, m * np.cos(angle)]]
    )
    made = spiral_supercell(atom, q, supercell=supercell)
    # J(0) - J(q) of the six neighbors
    cost = 2 * exchange * (1 - np.cos(2 * np.pi * np.array(q))).sum()
    hbar = units.PLANCK / (2 * np.pi)
    return atom, made, cost * np.sin(angle) ** 2, 4 * cost * np.cos(angle) / (m * hbar)


def test_the_energy_and_the_precession_of_a_spin_wave():
    a, j = 3.0, 0.01
    model = SpinHamiltonian(([a], [j]), 1.1 * a)
    q = np.array([0.25, 0.0, 0.0])
    atom, made, energy, omega = spins(q, j, 0.4, (4, 3, 3))
    assert model.compute(made, ("energy",)).energy / len(made) == pytest.approx(energy)
    held = [Hold(np.ones(len(made), dtype=bool))]
    with MolecularDynamics(made, model, timestep=2e-4) as md:
        md.run(50, controls=held)
        later = md.system["magmoms"]
    # the moments turn counterclockwise about +z: the phase grows with time, and
    # the wave of the cone of q runs against q
    turned = omega * 50 * 2e-4
    assert turned > 0.2
    expected = spiral_supercell(atom, q, phase=turned, supercell=(4, 3, 3))["magmoms"]
    np.testing.assert_allclose(later, expected, atol=1e-3)


def test_errors(cell):
    with pytest.raises(InvalidParameter, match="column magmoms"):
        spiral_supercell(cell.with_columns(magmoms=[1.0, 2.0]), [0.5, 0, 0])
    with pytest.raises(InvalidParameter, match="column magmoms"):
        spiral_supercell(build_crystal("sc", 3.0, elements="Fe"), [0.5, 0, 0])
    for q in ([0.5, 0], [[0.5, 0, 0]], [np.nan, 0, 0]):
        with pytest.raises(InvalidParameter, match="q must be"):
            spiral_supercell(cell, q)
    with pytest.raises(InvalidParameter, match="phase must be"):
        spiral_supercell(cell, [0.5, 0, 0], phase=np.inf)
    with pytest.raises(InvalidParameter, match="whole waves"):
        spiral_supercell(cell, [0.25, 0, 0], supercell=2)
    with pytest.raises(InvalidParameter, match="give the supercell"):
        spiral_supercell(cell, [0.0123, 0, 0])
