# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The ordered, Laves and other structures of build_crystal: their space
groups, their neighbors, and the same crystals from the space group."""

import numpy as np
import pytest

import mdapy
from mdapy.analysis import SpaceGroup
from mdapy.build import STRUCTURES, Dislocation, build_crystal, build_from_space_group
from mdapy.errors import InvalidParameter

from lattices import same_crystal

H, Q = 1 / 2, 1 / 4
T = 1 / 3
# structure: (space group, Wyckoff positions with the sublattice of each), in the
# standard setting of the International Tables
GROUPS = {
    "l1_0": (123, [(0, (0, 0, 0)), (0, (H, H, 0)), (1, (0, H, H))]),
    "d0_3": (225, [(1, (0, 0, 0)), (0, (H, H, H)), (0, (Q, Q, Q))]),
    "l2_1": (225, [(2, (0, 0, 0)), (1, (H, H, H)), (0, (Q, Q, Q))]),
    "d0_19": (194, [(1, (T, 2 * T, Q)), (0, (5 / 6, 2 * T, Q))]),
    "d0_22": (139, [(1, (0, 0, 0)), (0, (0, 0, H)), (0, (0, H, Q))]),
    "a15": (223, [(1, (0, 0, 0)), (0, (Q, 0, H))]),
    "c14": (194, [(0, (T, 2 * T, 1 / 16)), (1, (0, 0, 0)), (1, (5 / 6, 2 * T, Q))]),
    "c15": (227, [(0, (1 / 8,) * 3), (1, (H,) * 3)]),
    "c36": (
        194,
        [
            (0, (0, 0, 3 / 32)),
            (0, (T, 2 * T, 27 / 32)),
            (1, (T, 2 * T, 1 / 8)),
            (1, (H, 0, 0)),
            (1, (1 / 6, T, Q)),
        ],
    ),
    "spinel": (227, [(0, (1 / 8,) * 3), (1, (H,) * 3), (2, (Q,) * 3)]),
    "bct": (123, [(0, (0, 0, 0)), (1, (H, H, H))]),
    "omega": (191, [(0, (0, 0, 0)), (1, (T, 2 * T, H))]),
    "nias": (194, [(0, (0, 0, 0)), (1, (T, 2 * T, Q))]),
}
NAMES = ("Cu", "Al", "O")
A = 4.0


def _elements(structure):
    return NAMES[: max(STRUCTURES[structure].sublattice) + 1]


def _built(structure, **keywords):
    keywords.setdefault("c", 0.8 * A if structure == "bct" else None)
    return build_crystal(structure, A, elements=_elements(structure), **keywords)


@pytest.mark.parametrize("structure", GROUPS)
def test_space_group(structure):
    number, sites = GROUPS[structure]
    system = _built(structure)
    assert SpaceGroup().compute(system).number == number
    assert len(system) == len(STRUCTURES[structure].basis)
    matrix = system.box.matrix
    same = build_from_space_group(
        number,
        [_elements(structure)[kind] for kind, _ in sites],
        [position for _, position in sites],
        a=np.linalg.norm(matrix[0]),
        c=np.linalg.norm(matrix[2]),
    )
    assert same_crystal(system, same)


def test_one_element():
    assert SpaceGroup().compute(build_crystal("bct", 3.0, c=4.0)).number == 139
    # D0_3 of one element is bcc, of two elements Fe3Al
    assert SpaceGroup().compute(build_crystal("d0_3", 3.0)).number == 229


def _shells(structure, **keywords):
    """For each atom of a cell, its sublattice and the distances over a and
    sublattices of its neighbors."""
    cell = _built(structure, **keywords)
    names = _elements(structure)
    large = mdapy.transform.replicate(cell, (3, 3, 3))
    near = mdapy.NeighborList.build(large, 1.0 * A)
    kinds = [names.index(e) for e in large.table["element"].to_list()]
    kinds = np.array(kinds)
    out = []
    for atom in range(len(cell)):  # the first copy of the cell
        mine = near.i == atom
        out.append((kinds[atom], near.distances[mine] / A, kinds[near.j[mine]]))
    return out


def _count(distances, kinds, distance):
    """The sublattices of the neighbors at a distance."""
    return np.bincount(kinds[np.abs(distances - distance) < 1e-6], minlength=3)


# structure: sublattice: distance / a: numbers of neighbors of each sublattice
S2, S3 = np.sqrt(2), np.sqrt(3)
LAVES = {  # hexagonal Laves phases, in units of a
    0: {np.sqrt(22) / 8: (0, 12), np.sqrt(3 / 8): (4, 0)},
    1: {0.5: (0, 6), np.sqrt(22) / 8: (6, 0)},
}
NEIGHBORS = {
    "c14": LAVES,
    "c36": LAVES,
    "c15": {
        0: {np.sqrt(11) / 8: (0, 12), S3 / 4: (4, 0)},
        1: {S2 / 4: (0, 6), np.sqrt(11) / 8: (6, 0)},
    },
    "a15": {
        0: {0.5: (2, 0), np.sqrt(5) / 4: (0, 4), np.sqrt(6) / 4: (8, 0)},
        1: {np.sqrt(5) / 4: (12, 0)},
    },
    "spinel": {
        0: {S3 / 8: (0, 0, 4)},
        1: {0.25: (0, 0, 6)},
        2: {S3 / 8: (1,), 0.25: (0, 3)},
    },
    "nias": {0: {1 / S2: (0, 6)}, 1: {1 / S2: (6,)}},
    "omega": {
        0: {np.sqrt(3 / 8): (2,), np.sqrt(1 / 3 + 3 / 32): (0, 12)},
        1: {1 / S3: (0, 3), np.sqrt(3 / 8): (0, 2)},
    },
    "bct": {
        0: {0.8: (2, 0), np.sqrt(0.66): (0, 8)},
        1: {0.8: (0, 2), np.sqrt(0.66): (8,)},
    },
}


@pytest.mark.parametrize("structure", NEIGHBORS)
def test_neighbors(structure):
    for kind, distances, kinds in _shells(structure):
        for distance, numbers in NEIGHBORS[structure][kind].items():
            expected = np.zeros(3, int)
            expected[: len(numbers)] = numbers
            np.testing.assert_array_equal(_count(distances, kinds, distance), expected)
        # and no other neighbor closer than the farthest shell listed
        last = max(NEIGHBORS[structure][kind])
        total = sum(sum(n) for n in NEIGHBORS[structure][kind].values())
        assert (distances < last + 1e-6).sum() == total


@pytest.mark.parametrize(
    "structure, nearest",
    [("l1_0", 1 / S2), ("d0_22", 1 / S2), ("d0_19", 0.5), ("d0_3", S3 / 4),
     ("l2_1", S3 / 4)],
)  # fmt: skip
def test_superstructures(structure, nearest):
    """Close packed or bcc sites, whose minority atoms have no neighbor of
    their own kind among the nearest."""
    coordination = 8 if structure in ("d0_3", "l2_1") else 12
    for kind, distances, kinds in _shells(structure):
        assert distances.min() == pytest.approx(nearest)
        counts = _count(distances, kinds, nearest)
        assert counts.sum() == coordination
        if structure == "l1_0":
            assert counts[kind] == 4  # the atoms of its layer
        elif structure == "l2_1":
            assert counts[kind] == 0
        elif kind == 1:
            assert counts[1] == 0


@pytest.mark.parametrize(
    "structure, c",
    [("l1_0", 1.0), ("d0_22", 2.0), ("d0_19", np.sqrt(2 / 3)), ("c14", np.sqrt(8 / 3)),
     ("c36", np.sqrt(32 / 3)), ("nias", np.sqrt(8 / 3)), ("omega", np.sqrt(3 / 8))],
)  # fmt: skip
def test_ideal_c(structure, c):
    assert build_crystal(structure, 3.0).box.matrix[2, 2] == pytest.approx(3 * c)
    assert build_crystal(structure, 3.0, c=5.0).box.matrix[2, 2] == 5.0


@pytest.mark.parametrize(
    "structure, orientation, lengths",
    [
        ("c15", [(1, 1, 0), (-1, 1, 0), (0, 0, 1)], [S2 / 2, S2 / 2, 1]),
        ("d0_22", [(1, 1, 0), (-1, 1, 0), (0, 0, 1)], [S2, S2, 2]),
        ("l1_0", [(1, 0, 0), (0, 1, 0), (0, 0, 1)], [1, 1, 1]),
        ("c14", [(1, 0, -1, 0), (-1, 2, -1, 0), (0, 0, 0, 1)], [S3, 1, np.sqrt(8 / 3)]),
    ],
)
def test_oriented(structure, orientation, lengths):
    system = _built(structure, orientation=orientation)
    np.testing.assert_allclose(
        system.box.matrix, np.diag(np.array(lengths) * A), atol=1e-9
    )
    assert SpaceGroup().compute(system).number == GROUPS[structure][0]


def test_tetragonal_cells():
    # [uvw] of a tetragonal cell need not be orthogonal
    tilted = build_crystal("bct", 3.0, c=4.0, orientation=[(1, 0, 1), (0, 1, 0), (0, 0, 1)])  # fmt: skip
    assert tilted.box.matrix[2, 0] != 0
    with pytest.raises(InvalidParameter, match="bct needs c"):
        build_crystal("bct", 3.0)
    with pytest.raises(InvalidParameter, match="three indices"):
        build_crystal("l1_0", 3.0, orientation=[(1, 0, -1, 0), (0, 1, 0), (0, 0, 1)])
    with pytest.raises(InvalidParameter, match="cubic structure"):
        Dislocation("bct", ((1, 0, 0), (0, 1, 0), (0, 0, 1)), (1.0, 0.0, 0.0))
