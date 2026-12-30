# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""FourthOrder and its files, a second order from another supercell, and what
force_constants refuses of fourth order. The layout of FORCE_CONSTANTS_4TH is
that of the manual of FourPhonon."""

import itertools

import numpy as np
import pytest

from mdapy.build import build_crystal
from mdapy.errors import FileFormatError, InvalidParameter
from mdapy.properties import _force_constants
from mdapy.properties.phonons import (
    ForceConstants,
    FourthOrder,
    displaced_supercells,
    force_constants,
    primitive_cell,
    read_force_constants,
    read_fourth_order,
)
from mdapy.properties.transport import thermal_conductivity

STIFFNESS, LENGTH = 2.0, 3.6 / np.sqrt(2)  # eV/Å⁴, Å


def springs(system):
    """Forces of springs between nearest neighbors, a quarter of the
    stiffness times the square of the change of the squared length."""
    positions = system["positions"]
    n = len(system)
    vectors = system.box.minimum_image(
        (positions[None] - positions[:, None]).reshape(-1, 3)
    ).reshape(n, n, 3)
    square = (vectors**2).sum(axis=2)
    near = (square > 1) & (square < 3.1**2)
    forces = np.einsum(
        "ij,ijk->ik", np.where(near, STIFFNESS * (square - LENGTH**2), 0.0), vectors
    )
    return system.with_columns(forces=forces)


@pytest.fixture(scope="module")
def cell():
    return primitive_cell(build_crystal("fcc", 3.6, elements="Cu"))


def frames(cell, supercell):
    return [
        springs(f)
        for f in displaced_supercells(
            cell,
            supercell=supercell,
            method="random",
            displacement=0.1,
            count=2,
            seed=1,
        )
    ]


@pytest.fixture(scope="module")
def constants(cell):
    return force_constants(
        cell, frames(cell, 3), cutoff=3.0, cutoff_third=3.0, cutoff_fourth=3.0
    )


def test_an_energy_of_fourth_degree_is_exact(constants):
    """The energy of these springs is a polynomial of fourth degree."""
    assert constants.error < 1e-11
    one = np.eye(3)
    shape = sum(
        np.einsum(f"{p[:2]},{p[2:]}->abcd", one, one) for p in ("abcd", "acbd", "adbc")
    )
    fourth = constants.fourth
    alone = (fourth.atoms == 0).all(axis=1) & (fourth.cells == 0).all(axis=(1, 2))
    # each of twelve bonds gives 2 k (δδ + δδ + δδ) at its atoms
    np.testing.assert_allclose(
        fourth.values[alone][0], 12 * 2 * STIFFNESS * shape, rtol=0, atol=1e-8
    )
    bond = (fourth.cells == fourth.cells[:, :1]).all(axis=(1, 2)) & ~alone
    assert bond.sum() == 12
    np.testing.assert_allclose(
        fourth.values[bond],
        np.tile(-2 * STIFFNESS * shape, (12, 1, 1, 1, 1)),
        atol=1e-8,
    )


def test_the_file_comes_back(constants, cell, tmp_path):
    path = tmp_path / "FORCE_CONSTANTS_4TH"
    constants.fourth.write(path)
    back = read_fourth_order(path, cell)
    np.testing.assert_array_equal(back.atoms, constants.fourth.atoms)
    np.testing.assert_array_equal(back.cells, constants.fourth.cells)
    np.testing.assert_array_equal(back.values, constants.fourth.values)
    # the layout of the manual: the number of blocks, then for each a blank
    # line, its index, three cells, four atoms and 81 lines
    lines = path.read_text().splitlines()
    assert int(lines[0]) == len(back) and len(lines) == 1 + 87 * len(back)
    second = lines[1 + 87 : 1 + 2 * 87]
    assert second[0] == "" and second[1] == "2"
    place = np.array([row.split() for row in second[2:5]], dtype=float)
    np.testing.assert_allclose(place, back.cells[1] @ cell.box.matrix, atol=1e-12)
    assert second[5].split() == ["1"] * 4
    axes = [tuple(map(int, row.split()[:4])) for row in second[6:]]
    assert axes == list(itertools.product((1, 2, 3), repeat=4))


def manual_file(places="0.0 0.0 0.0", atoms="1 1 1 1", swap=False):
    """One block as the manual shows it."""
    axes = list(itertools.product((1, 2, 3), repeat=4))
    if swap:
        axes[1], axes[2] = axes[2], axes[1]
    rows = [
        f" {a}  {b}  {c}  {d}  {-42.5 + k:18.10f}"
        for k, (a, b, c, d) in enumerate(axes)
    ]
    return "\n".join(
        [
            "    1",
            "",
            "1",
            places,
            "0.0000000000e+00 0.0000000000e+00 0.0000000000e+00",
            "0.0000000000e+00 0.0000000000e+00 0.0000000000e+00",
            atoms,
            *rows,
            "",
        ]
    )


def test_a_file_as_in_the_manual(cell, tmp_path):
    path = tmp_path / "FORCE_CONSTANTS_4TH"
    path.write_text(manual_file("1.8000001 1.8 0.0"))
    found = read_fourth_order(path, cell)
    assert len(found) == 1 and (found.atoms == 0).all()
    np.testing.assert_allclose(
        found.cells[0, 0] @ cell.box.matrix, [1.8, 1.8, 0], atol=1e-12
    )
    assert found.values[0, 0, 0, 0, 1] == -41.5  # the last axis fastest
    assert found.values[0, 2, 2, 2, 2] == 37.5
    for text in (
        "",
        "2\n",
        "x\n",
        manual_file(swap=True),
        manual_file(atoms="1 1 1 1.5"),
    ):
        path.write_text(text)
        with pytest.raises(FileFormatError, match="not a FORCE_CONSTANTS_4TH"):
            read_fourth_order(path, cell)
    path.write_text(manual_file("1.0 1.8 0.0"))
    with pytest.raises(InvalidParameter, match="of another cell"):
        read_fourth_order(path, cell)
    path.write_text(manual_file(atoms="1 1 1 2"))
    with pytest.raises(InvalidParameter, match="atoms must be from 0 to 0"):
        read_fourth_order(path, cell)


def test_fourth_order_from_arrays(cell):
    atoms = np.zeros((2, 4), dtype=int)
    cells = np.zeros((2, 3, 3), dtype=int)
    cells[1, 0] = 1
    values = np.ones((2, 3, 3, 3, 3))
    made = FourthOrder(cell, atoms, cells, values)
    assert repr(made) == "FourthOrder(1 atom, 2 sets of four)"
    assert made.atoms.dtype == made.cells.dtype == np.int64
    with pytest.raises(ValueError):
        made.values[0] = 0
    for bad, message in (
        ((atoms.astype(float), cells, values), "atoms must be integers"),
        ((atoms, cells[:, :2], values), "cells must be of shape"),
        ((atoms[0], cells, values), "atoms must be of shape"),
        ((atoms, cells, values[:1]), "values must be of shape"),
        ((atoms + 1, cells, values), "atoms must be from 0"),
        ((atoms, cells, values * np.nan), "values must be finite"),
        ((atoms, cells * 0, values), "comes twice"),
    ):
        with pytest.raises(InvalidParameter, match=message):
            FourthOrder(cell, *bad)
    none = FourthOrder(
        cell, np.zeros((0, 4), int), np.zeros((0, 3, 3), int), np.zeros((0, 3, 3, 3, 3))
    )
    assert len(none) == 0


def test_force_constants_with_fourth_order(cell, constants):
    made = ForceConstants(
        cell, 3, constants.second, constants.third, fourth=constants.fourth
    )
    assert made.fourth is constants.fourth
    assert ForceConstants(cell, 3, constants.second).fourth is None
    larger = build_crystal("fcc", 3.7, elements="Cu")
    for fourth in (
        constants.fourth.values,
        FourthOrder(
            primitive_cell(larger),
            *(getattr(constants.fourth, x) for x in ("atoms", "cells", "values")),
        ),
        FourthOrder(
            larger,
            *(getattr(constants.fourth, x) for x in ("atoms", "cells", "values")),
        ),
    ):
        with pytest.raises(InvalidParameter, match="FourthOrder of the same cell"):
            ForceConstants(cell, 3, constants.second, fourth=fourth)


def test_what_fourth_order_needs(cell, monkeypatch):
    moved = frames(cell, 3)
    with pytest.raises(InvalidParameter, match="needs cutoff_third"):
        force_constants(cell, moved, cutoff_fourth=3.0)
    with pytest.raises(InvalidParameter, match="cutoff_fourth must be positive and at"):
        force_constants(cell, moved, cutoff_third=3.0, cutoff_fourth=3.9)
    one = [springs(f) for f in displaced_supercells(cell, supercell=3)]
    with pytest.raises(
        InvalidParameter,
        match="determine .* of the .* second, third and fourth .* need random",
    ):
        force_constants(cell, one, cutoff_third=3.0, cutoff_fourth=3.0)
    monkeypatch.setattr(_force_constants, "_MEMORY", 2.5e5)
    with pytest.raises(InvalidParameter, match="sets of 4 atoms are within the cutoff"):
        force_constants(cell, moved, cutoff=3.0, cutoff_third=1.0, cutoff_fourth=3.0)


def test_too_many_parameters(monkeypatch):
    """A crystal without symmetry has many free force constants for few sets
    of atoms."""
    cell = primitive_cell(build_crystal("fcc", 3.6, elements="Cu"))
    monkeypatch.setattr(_force_constants, "_MEMORY", 5e6)
    with pytest.raises(InvalidParameter, match="shorter cutoff_fourth"):
        force_constants(
            cell,
            frames(cell, 3),
            cutoff=3.0,
            cutoff_third=1.0,
            cutoff_fourth=3.0,
            symmetry=False,
        )


def test_second_order_from_a_larger_supercell(cell, constants, tmp_path):
    larger = force_constants(
        cell, [springs(f) for f in displaced_supercells(cell, supercell=4)], cutoff=5.0
    )
    both = constants.with_second(larger)
    np.testing.assert_array_equal(both.supercell, 3 * np.eye(3))
    np.testing.assert_array_equal(both.supercell_second, 4 * np.eye(3))
    np.testing.assert_array_equal(both.second, larger.second)
    np.testing.assert_array_equal(both.third, constants.third)
    assert both.fourth is constants.fourth
    assert (both.cutoff, both.parameters) == (5.0, larger.parameters)
    assert both.cutoff_fourth == both.cutoff_third == 3.0
    assert both.parameters_fourth == constants.parameters_fourth
    assert both.parameters_third == constants.parameters_third
    assert both.error == constants.error
    assert "supercell of 64 cells" in repr(both)
    q = [0.3, 0.1, 0.2]
    np.testing.assert_array_equal(
        both.phonons().frequencies(q), larger.phonons().frequencies(q)
    )
    # the file holds the second order in its own supercell
    both.write(tmp_path / "FORCE_CONSTANTS")
    back = read_force_constants(tmp_path / "FORCE_CONSTANTS", cell, 4)
    np.testing.assert_allclose(back.second, larger.second, atol=1e-14)
    # from arrays, and from Phonons
    made = ForceConstants(cell, 3, larger.second, constants.third, supercell_second=4)
    np.testing.assert_array_equal(made.second, both.second)
    harmonic = larger.phonons()
    assert constants.with_second(harmonic).parameters is None
    np.testing.assert_array_equal(constants.with_second(harmonic).second, larger.second)
    with pytest.raises(InvalidParameter, match="supercell of 27 cells"):
        ForceConstants(cell, 4, larger.second, supercell_second=3)
    with pytest.raises(InvalidParameter, match="needs ForceConstants or Phonons"):
        constants.with_second(larger.second)
    other = primitive_cell(build_crystal("fcc", 3.6, elements="Ni"))
    with pytest.raises(InvalidParameter, match="the same cell"):
        constants.with_second(ForceConstants(other, 4, larger.second))


def test_thermal_conductivity_with_a_second_order_of_its_own(cell, constants):
    """Springs between nearest neighbors have the same phonons in any
    supercell, and so the same conductivity."""
    larger = force_constants(
        cell, frames(cell, 4), cutoff=3.0, cutoff_third=3.0, cutoff_fourth=3.0
    )
    np.testing.assert_allclose(
        larger.phonons().frequencies([0.3, 0.1, 0.2]),
        constants.phonons().frequencies([0.3, 0.1, 0.2]),
        rtol=1e-9,
    )
    kappa, same = (
        thermal_conductivity(c, 300.0, mesh=5, sigma=0.5).kappa
        for c in (constants, constants.with_second(larger))
    )
    np.testing.assert_allclose(same, kappa, rtol=0, atol=1e-6 * np.abs(kappa).max())
