# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The Green function of a line against exact values of the square lattice, and
the shifts of sublattices under strain."""

from functools import cache
from itertools import product

import numpy as np
import pytest

import mdapy
from mdapy.build import dislocation_cylinder
from mdapy.build._anisotropic import StraightDislocation, rotated, stiffness
from mdapy.errors import InvalidParameter
from mdapy.properties import _line_lattice as lines
from mdapy.properties._phonons import _lattice_points
from mdapy.properties.phonons import ForceConstants, phonons
from mdapy.simulation import minimize
from properties.line_crystals import crystal

# ------------------------------------------------------------ the Green function


def cubic(cell=np.eye(3), repeat=6, second=1.0):
    """Force constants of the simple cubic crystal of period 1 with springs of
    constant 1 to the first neighbors and second to the second, in any cell of it whose
    third vector is z: C11 = 3, C12 = C44 = 1, isotropic."""
    cell = np.asarray(cell, dtype=float)
    corners = np.array(list(product(range(-3, 4), range(-3, 4), [0])), dtype=float)
    fractional = corners @ np.linalg.inv(cell)
    sites = corners[((fractional > -1e-9) & (fractional < 1 - 1e-9)).all(axis=1)]
    n = len(sites)
    supercell = np.diag([repeat, repeat, 3])
    places = (_lattice_points(supercell) @ cell)[:, None] + sites[None]
    places = places.reshape(-1, 3)
    constants = np.zeros((n, len(places), 3, 3))
    inverse = np.linalg.inv(supercell @ cell)
    for bond in product((-1, 0, 1), repeat=3):
        bond = np.array(bond, dtype=float)
        length = bond @ bond
        if length not in (1.0, 2.0):
            continue
        tensor = np.outer(bond, bond) / length * (1.0 if length == 1.0 else second)
        for a in range(n):
            apart = (places - sites[a] - bond) @ inverse
            j = np.flatnonzero(np.abs(apart - np.round(apart)).max(axis=1) < 1e-9)
            assert len(j) == 1
            constants[a, j[0]] -= tensor
            constants[a, a] += tensor
    system = mdapy.System(sites, mdapy.Box(cell), elements=["X"] * n)
    return ForceConstants(system, supercell, constants)


@cache
def square():
    return lines.LineLattice(cubic()).green((12, 12))


def test_exact_values_of_the_square_lattice():
    """The part along the line is the scalar square lattice, whose Green
    function is known: -1/4 to the first neighbor, -1/pi along the diagonal,
    -1 + 2/pi to the second; along the diagonal -(1 + 1/3 + ... )/pi."""
    green = square()[..., 2, 2]
    at = lambda i, j: green[12 + i, 12 + j]  # noqa: E731
    assert at(0, 0) == 0.0
    for i, j in ((1, 0), (0, 1), (-1, 0), (0, -1)):
        assert at(i, j) == pytest.approx(-1 / 4, abs=1e-10)
    assert at(2, 0) == pytest.approx(-1 + 2 / np.pi, abs=1e-10)
    for m in (1, 2, 5, 9):
        exact = -np.sum(1 / (2 * np.arange(1, m + 1) - 1)) / np.pi
        assert at(m, -m) == pytest.approx(exact, abs=1e-8)


def test_green_function_far_away_is_elastic():
    """It approaches -ln r / 2 pi and its known constant as 1/r²."""
    green = lines.LineLattice(cubic()).green((24, 0))[24:, 0]
    r = np.array([6.0, 12.0, 24.0])
    constant = -(np.euler_gamma + 1.5 * np.log(2)) / (2 * np.pi)
    rest = green[[6, 12, 24], 2, 2] + np.log(r) / (2 * np.pi) - constant
    np.testing.assert_allclose(rest * r**2, 1 / (24 * np.pi), rtol=0.08)
    assert abs(rest[2] * 24**2 * 24 * np.pi - 1) < 0.01
    # a force across: the line force of Kelvin, nu = 1/4, one constant unknown
    across = green[[6, 12, 24], 0, 0] + 2 / (6 * np.pi) * np.log(r)
    assert abs((across[1] - across[2]) / (across[0] - across[1]) - 0.25) < 0.02


def inverse_error(lattice, green, reach):
    """The largest element of G D - 1 in the cells where it can be formed."""
    inner = np.array(reach) - np.abs(lattice.cells).max(axis=0)
    total = np.zeros((*(2 * inner + 1), *green.shape[2:]))
    for (x, y), constants in zip(lattice.cells, lattice.constants):
        i, j = reach[0] - inner[0] - x, reach[1] - inner[1] - y
        block = green[i : i + 2 * inner[0] + 1, j : j + 2 * inner[1] + 1]
        total += block @ constants
    total[inner[0], inner[1]] -= np.eye(green.shape[2])
    return np.abs(total).max()


@pytest.mark.parametrize("structure", ["sc", "fcc", "bcc", "diamond"])
def test_green_function_inverts_the_force_constants(structure):
    constants = cubic() if structure == "sc" else crystal(structure).constants
    lattice = lines.LineLattice(constants)
    reach = tuple(np.abs(lattice.cells).max(axis=0) + 2)
    assert inverse_error(lattice, lattice.green(reach), reach) < 1e-11


@pytest.mark.parametrize("structure", ["fcc", "diamond"])
def test_green_function_does_not_depend_on_the_lattices(monkeypatch, structure):
    """What G D = 1 cannot see: a polynomial that D takes to zero. Larger
    periodic lattices give the same function."""
    lattice = lines.LineLattice(crystal(structure).constants)
    reach = (6, 3)
    green = lattice.green(reach)
    one = lattice.repeated((40, 20), reach)
    monkeypatch.setattr(lines, "_NEAREST", 3.0)
    monkeypatch.setattr(lines, "_REPEATS", (3, 4, 5, 7))
    larger = lattice.green(reach)
    scale = np.abs(green).max()
    assert np.abs(green - larger).max() < 2e-5 * scale
    assert np.abs(one - larger).max() > 1e-3 * scale  # one lattice is not enough


def test_green_function_is_that_of_the_crystal_not_of_the_cell():
    """Cells with several atoms, and slanted ones."""
    for cell in ([[2, 0, 0], [0, 1, 0], [0, 0, 1]], [[1, 1, 0], [-1, 1, 0], [0, 0, 1]],
                 [[1, 0, 0], [1, 1, 0], [0, 0, 1]]):  # fmt: skip
        lattice = lines.LineLattice(cubic(cell))
        assert len(lattice.cell) == round(np.linalg.det(cell))
        spots = np.array([[0, 0, 0], [1, 0, 0], [2, 1, 0], [-3, 2, 0]], dtype=float)
        box = mdapy.Box(np.eye(3) * 20)
        atoms = mdapy.System(spots, box, elements=["X"] * 4)
        green = lattice.between(atoms, np.arange(4), np.arange(4))
        for i, j in product(range(4), repeat=2):
            d = (spots[j] - spots[i]).astype(int)
            block = green[3 * i : 3 * i + 3, 3 * j : 3 * j + 3]
            np.testing.assert_allclose(block, square()[12 + d[0], 12 + d[1]], atol=2e-8)
        assert not lattice.shifted()


def test_one_period_along_the_line_is_enough():
    bcc = crystal("bcc")
    (n1, n2, _) = np.diag(bcc.constants.supercell)
    longer = phonons(bcc.cell, bcc.calculator, supercell=(n1, n2, 3))
    one, three = lines.LineLattice(bcc.constants), lines.LineLattice(longer)
    a, b = one.green((3, 3)), three.green((3, 3))
    assert np.abs(a - b).max() < 1e-5 * np.abs(a).max()


def test_shifts_of_the_sublattices():
    """Those of silicon as in strained cells whose atoms relax; none where
    every atom is a center of inversion."""
    si = crystal("diamond")
    lattice = lines.LineLattice(si.constants)
    shifts = lattice.shifts()
    np.testing.assert_allclose(shifts.sum(axis=0), 0, atol=1e-9)
    assert lattice.shifted() and np.abs(shifts).max() > 0.4
    h = 1e-4
    for axis, c in product(range(2), range(3)):
        moved = []
        for sign in (1, -1):
            strain = np.eye(3)
            strain[axis, c] += sign * h
            start = si.cell["positions"] @ strain
            cell = si.cell.with_box(mdapy.Box(si.cell.box.matrix @ strain))
            cell = cell.with_columns(positions=start)
            done = minimize(cell, si.calculator, max_force=1e-10, max_steps=5000)
            assert done.converged
            moved.append(done.system["positions"] - start)
        relaxed = (moved[0] - moved[1]) / (2 * h)
        relaxed -= relaxed.mean(axis=0)
        np.testing.assert_allclose(shifts[:, :, axis, c], relaxed, atol=5e-4)
    for structure in ("fcc", "bcc"):
        assert not lines.LineLattice(crystal(structure).constants).shifted()


def test_shifts_in_a_cylinder():
    """The builder adds the shifts at the strain of the place; the field
    itself and the reference stay."""
    si = crystal("diamond")
    model = (si.name, si.a, si.elastic, 20.0)
    plain, shifted, still = (
        dislocation_cylinder(*model, elements="Si", **options)
        for options in (
            {},
            {"force_constants": si.constants},
            {"force_constants": si.constants, "displaced": False},
        )
    )
    reference = dislocation_cylinder(*model, elements="Si", displaced=False)
    np.testing.assert_array_equal(still["positions"], reference["positions"])
    assert lines.SHIFTED in shifted.info and lines.SHIFTED not in plain.info
    box = reference.box
    x = reference["positions"] - box.origin - box.matrix.sum(axis=0) / 2
    added = shifted["positions"] - plain["positions"]
    # the strain of a screw is b / 2 pi r
    r = np.hypot(x[:, 0], x[:, 1])
    far = r > 10
    strain = si.a / np.sqrt(2) / (2 * np.pi * r[far])
    size = np.linalg.norm(added[far], axis=1) / strain
    assert 0.3 < size.max() < 0.8
    # the forces of the elastic field fall
    largest = [
        np.linalg.norm(
            si.calculator.compute(s).forces[(r > 8) & (r < 12)], axis=1
        ).max()
        for s in (plain, shifted)
    ]
    assert largest[1] < 0.25 * largest[0]


def test_errors():
    slanted = mdapy.System(
        np.zeros((1, 3)),
        mdapy.Box([[1.0, 0, 0], [0, 1, 0], [1, 0, 1]]),
        elements=["Fe"],
    )
    flat = mdapy.System(
        np.zeros((1, 3)), mdapy.Box(np.eye(3), pbc=(1, 1, 0)), elements=["Fe"]
    )
    for cell, message in ((slanted, "along z"), (flat, "every direction")):
        with pytest.raises(InvalidParameter, match=message):
            lines.LineLattice(ForceConstants(cell, 1, np.zeros((1, 1, 3, 3))))
    polar = crystal("bcc").constants.with_dielectric(np.eye(3), np.zeros((6, 3, 3)))
    with pytest.raises(InvalidParameter, match="long range"):
        lines.LineLattice(polar)
    # without second springs a cube shears freely; with a stable
    # center only, the two atoms of a cell fall apart
    with pytest.raises(InvalidParameter, match="not stable"):
        lines.LineLattice(cubic(second=-0.1)).green((1, 1))
    with pytest.raises(InvalidParameter, match="not stable"):
        lines.LineLattice(cubic([[2, 0, 0], [0, 1, 0], [0, 0, 1]], second=-1.0))


def test_gradient_of_the_elastic_field():
    """Of a screw in isotropic elasticity, and across the cut."""
    field = StraightDislocation(rotated(stiffness((3.0, 1.0, 1.0)), np.eye(3)))
    x, y = np.array([[2.0, 1.0], [-2.0, 1e-9], [-2.0, -1e-9], [0.5, -3.0]]).T
    gradient = field.gradient(x, y, np.array([0, 0, 1.5]))
    r2 = x * x + y * y
    exact = 1.5 / (2 * np.pi) * np.stack([-y / r2, x / r2], axis=1)
    np.testing.assert_allclose(gradient[:, :, 2], exact, atol=1e-9)
    np.testing.assert_allclose(gradient[:, :, :2], 0, atol=1e-12)
