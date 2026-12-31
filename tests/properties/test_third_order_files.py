# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Third order force constants in files of the layout of FORCE_CONSTANTS_3RD,
that of the README of ShengBTE."""

import itertools

import numpy as np
import pytest

from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.errors import FileFormatError, InvalidParameter
from mdapy.properties import _force_constants
from mdapy.properties.phonons import (
    ForceConstants,
    displaced_supercells,
    force_constants,
    primitive_cell,
    read_third_order,
)
from mdapy.properties.transport import thermal_conductivity


@pytest.fixture(scope="module")
def cell():
    """Two atoms, away from the origin of the cell."""
    titanium = primitive_cell(build_crystal("hcp", 2.95, c=4.68, elements="Ti"))
    return titanium.with_columns(positions=titanium["positions"] + [0.3, -0.2, 0.9])


@pytest.fixture(scope="module")
def constants(cell):
    potential = EAM.zhou(["Ti"])
    frames = [
        f.with_columns(forces=potential.compute(f).forces)
        for f in displaced_supercells(
            cell,
            supercell=(3, 3, 2),
            method="random",
            displacement=0.03,
            count=6,
            seed=1,
        )
    ]
    return force_constants(cell, frames, cutoff=3.5, cutoff_third=3.2)


def test_the_file_comes_back(constants, cell, tmp_path):
    path = tmp_path / "FORCE_CONSTANTS_3RD"
    constants.write_third(path)
    np.testing.assert_array_equal(
        read_third_order(path, cell, constants.supercell), constants.third
    )
    # the number of blocks, then for each a blank line, its index, the places
    # of two cells, three atoms and 27 lines
    lines = path.read_text().splitlines()
    count = int(lines[0])
    assert len(lines) == 1 + 32 * count
    n = len(cell)
    positions = cell["positions"]
    axes = list(itertools.product((1, 2, 3), repeat=3))
    distances = []
    for k in range(count):
        block = lines[1 + 32 * k : 1 + 32 * (k + 1)]
        assert block[0] == "" and int(block[1]) == k + 1
        a, b, c = (int(x) - 1 for x in block[4].split())
        assert max(a, b, c) < n
        assert [tuple(map(int, row.split()[:3])) for row in block[5:]] == axes
        second, third = np.array([row.split() for row in block[2:4]], dtype=float)
        apart = (
            second + positions[b] - positions[a],
            third + positions[c] - positions[a],
        )
        distances.extend(np.linalg.norm(x) for x in (*apart, apart[1] - apart[0]))
    assert 2.5 < max(distances) < 3.2


def test_a_larger_supercell_has_the_same_conductivity(constants, cell, tmp_path):
    """The groups of a file are placed in any supercell that holds them."""
    path = tmp_path / "FORCE_CONSTANTS_3RD"
    constants.write_third(path)
    larger = ForceConstants(
        cell,
        [4, 3, 3],
        np.zeros((2, 72, 3, 3)),
        read_third_order(path, cell, [4, 3, 3]),
    ).with_second(constants)
    kappa = [
        thermal_conductivity(c, [300.0], mesh=4, sigma=0.2).kappa
        for c in (constants, larger)
    ]
    np.testing.assert_allclose(kappa[1], kappa[0], rtol=1e-10)


def block(places=("0.0 0.0 0.0", "0.0 0.0 4.68"), atoms="1 2 1", swap=False):
    """A file of one block as the README shows it."""
    axes = list(itertools.product((1, 2, 3), repeat=3))
    if swap:
        axes[1], axes[2] = axes[2], axes[1]
    rows = [f"{a:3d}{b:3d}{c:3d}{k - 4.5:20.10E}" for k, (a, b, c) in enumerate(axes)]
    return "\n".join(["    1", "", "    1", *places, atoms, *rows, ""])


def test_a_file_of_another_program(cell, tmp_path):
    path = tmp_path / "FORCE_CONSTANTS_3RD"
    path.write_text(block())
    third = read_third_order(path, cell, 3)
    assert third.shape == (2, 54, 54, 3, 3, 3)
    a, b, c = np.nonzero((third != 0).any(axis=(3, 4, 5)))
    assert len(a) == 1 and a[0] == 0 and b[0] == 1 and c[0] % 2 == 0
    np.testing.assert_array_equal(third[a[0], b[0], c[0]].ravel(), np.arange(27) - 4.5)


def test_refusals(constants, cell, tmp_path, monkeypatch):
    path = tmp_path / "FORCE_CONSTANTS_3RD"
    for text in (
        "",
        "words\n",
        block(swap=True),
        block(atoms="1 1.5 1"),
        block()[:-60],
    ):
        path.write_text(text)
        with pytest.raises(FileFormatError, match="not a FORCE_CONSTANTS_3RD"):
            read_third_order(path, cell, 3)
    path.write_text(block(atoms="1 3 1"))
    with pytest.raises(InvalidParameter, match="from 1 to 2"):
        read_third_order(path, cell, 3)
    path.write_text(block(places=("0.0 0.0 0.0", "0.0 0.0 4.2")))
    with pytest.raises(InvalidParameter, match="another cell"):
        read_third_order(path, cell, 3)
    path.write_text(block())
    with pytest.raises(InvalidParameter, match="too small"):
        read_third_order(path, cell, 1)
    with pytest.raises(InvalidParameter, match="no third order"):
        ForceConstants(cell, (3, 3, 2), constants.second).write_third(path)
    monkeypatch.setattr(_force_constants, "_MEMORY", 1e5)
    with pytest.raises(InvalidParameter, match="too many"):
        read_third_order(path, cell, 3)
