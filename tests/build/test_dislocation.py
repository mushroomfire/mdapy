# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

import itertools

import numpy as np
import pytest

import mdapy
from mdapy.build import build_crystal, edge_dislocation, insert_dislocation
from mdapy.errors import InvalidParameter
from mdapy.identify import CommonNeighborAnalysis

from atomsk_reference import ATOMSK, atomsk_apply

A_CU, A_FE = 3.615, 2.87
FCC = [(1, -1, 0), (1, 1, -2), (1, 1, 1)]  # x along b, z normal to the glide plane


def fcc_slab():
    return build_crystal(
        "fcc", A_CU, elements="Cu", orientation=FCC, repeat=(16, 2, 10)
    )


def bcc_screw_cell():
    return build_crystal(
        "bcc",
        A_FE,
        elements="Fe",
        orientation=[(1, 1, -2), (-1, 1, 0), (1, 1, 1)],
        repeat=(6, 10, 2),
    )


def bcc_edge_cell():
    return build_crystal(
        "bcc",
        A_FE,
        elements="Fe",
        orientation=[(1, 1, 1), (-1, 0, 1), (1, -2, 1)],
        repeat=(14, 6, 2),
    )


# atomsk takes the position in the plane in the order of the axes after the
# line: (x, y) for z, (z, x) for y, (y, z) for x
ORDER = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}


@pytest.mark.skipif(ATOMSK is None, reason="atomsk is not installed")
@pytest.mark.parametrize(
    "kind, line, normal, sign",
    [
        ("screw", "z", "y", 1),
        ("screw", "z", "x", -1),
        ("edge", "y", "z", 1),
        ("edge", "y", "z", -1),
        ("edge", "z", "y", 1),
    ],
)
def test_as_atomsk(tmp_path, kind, line, normal, sign):
    """The same displacements as atomsk -dislocation of the opposite
    Burgers vector, to rounding, where the axes are in a right-handed order:
    atomsk follows Hirth and Lothe, mdapy the dislocation analysis, as OVITO."""
    if kind == "screw":
        cell, b = bcc_screw_cell(), A_FE * np.sqrt(3) / 2
    elif line == "y":
        cell, b = fcc_slab(), A_CU / np.sqrt(2)
    else:
        cell, b = bcc_edge_cell(), A_FE * np.sqrt(3) / 2
    lengths = cell.box.matrix.diagonal()
    center = lengths / 2 + [0.11, 0.13, 0.17]
    a1 = 3 - "xyz".index(line) - "xyz".index(normal)
    burgers = np.zeros(3)
    burgers["xyz".index(line) if kind == "screw" else a1] = sign * b
    # atomsk does not look at the order of the axes: in a left-handed one its
    # Burgers vector is that of mdapy
    right = (a1 + 1) % 3 == "xyz".index(normal)
    ours = insert_dislocation(
        cell, burgers, line=line, normal=normal, center=center, poisson=0.3
    )
    p1, p2 = (center[k] for k in ORDER[line])
    theirs_b = -sign * b if right else sign * b
    options = ["-disloc", p1, p2, kind, line, normal, theirs_b]
    if kind == "edge":
        options.append(0.3)
    theirs = atomsk_apply(tmp_path, cell, *options)
    # atomsk moves back above the plane of cut the atoms its displacement lifts
    # across it, which leaves a fault; mdapy keeps them below (see
    # test_atoms_lifted_across_the_cut_stay_below): only they differ, by half b
    diff = ours["positions"] - theirs["positions"]
    apart = np.abs(diff).max(axis=1) > 1e-9
    a2 = "xyz".index(normal)
    assert np.all(np.abs(cell["positions"][apart, a2] - center[a2]) < 1.0)
    np.testing.assert_allclose(np.abs(diff[apart, a1]), b / 2, atol=1e-9)
    np.testing.assert_allclose(np.delete(diff[apart], a1, axis=1), 0, atol=1e-9)
    np.testing.assert_allclose(
        ours["positions"][~apart], theirs["positions"][~apart], atol=1e-9
    )


@pytest.mark.parametrize(
    "line, normal, structure", [("y", "z", "fcc"), ("z", "y", "bcc")]
)
def test_atoms_lifted_across_the_cut_stay_below(line, normal, structure):
    """A plane of atoms just below the plane of cut, which the displacement
    lifts across it, moves with the atoms below: one dislocation and no
    fault, where atomsk leaves a fault (fcc) or no dislocation at all (bcc)."""
    from mdapy.analysis import DislocationAnalysis
    from mdapy.transform import replicate

    if structure == "fcc":
        cell, b = fcc_slab(), A_CU / np.sqrt(2)
    else:
        cell, b = bcc_edge_cell(), A_FE * np.sqrt(3) / 2
    center = cell.box.matrix.diagonal() / 2 + [0.11, 0.13, 0.17]
    a1 = 3 - "xyz".index(line) - "xyz".index(normal)
    burgers = np.zeros(3)
    burgers[a1] = b
    moved = insert_dislocation(
        cell, burgers, line=line, normal=normal, center=center, poisson=0.3
    )
    a2 = "xyz".index(normal)
    x2 = cell["positions"][:, a2] - center[a2]
    u2 = moved["positions"][:, a2] - cell["positions"][:, a2]
    assert np.any((x2 * (x2 + u2) < 0)), "no atom is lifted across the cut"
    k = "xyz".index(line)
    periodic = mdapy.Box(moved.box.matrix, pbc=tuple(q == k for q in range(3)))
    long = replicate(
        moved.with_box(periodic), tuple(4 if q == k else 1 for q in range(3))
    )
    (found,) = DislocationAnalysis(structure).compute(long).lines
    expected = np.zeros(3)
    expected[a1] = -b if structure == "fcc" else b
    assert found.family == ("1/2<110>" if structure == "fcc" else "1/2<111>")
    np.testing.assert_allclose(
        np.abs(found.spatial_burgers), np.abs(expected), atol=0.05
    )


@pytest.mark.parametrize("elastic", [None, (243.3, 145.0, 116.1)])
@pytest.mark.parametrize("kind", ["screw", "edge"])
@pytest.mark.parametrize("line, normal", list(itertools.permutations(range(3), 2)))
def test_the_burgers_vector_for_any_axes(line, normal, kind, elastic):
    """The dislocation analysis finds ``burgers`` along +line, whatever axes the
    line and the plane of cut take."""
    from mdapy.analysis import DislocationAnalysis

    a1 = 3 - line - normal
    slip, plane = np.array([1, 1, 1]), np.array([-1, 1, 0])
    third = np.array([1, 1, -2])
    orientation = [None] * 3
    orientation[normal] = plane
    along, free = (line, a1) if kind == "screw" else (a1, line)
    orientation[along], orientation[free] = slip, third
    if np.linalg.det(np.array(orientation, dtype=float)) < 0:
        orientation[free] = -third
    orientation = [tuple(int(n) for n in d) for d in orientation]
    cell = build_crystal("bcc", A_FE, elements="Fe", orientation=orientation)
    lengths = cell.box.matrix.diagonal()
    repeat = np.ceil(45 / lengths).astype(int)
    repeat[line] = int(np.ceil(10 / lengths[line]))
    cell = build_crystal(
        "bcc", A_FE, elements="Fe", orientation=orientation,
        repeat=tuple(int(n) for n in repeat),
    )  # fmt: skip
    burgers = np.zeros(3)
    burgers[along] = A_FE * np.sqrt(3) / 2
    moved = insert_dislocation(
        cell,
        burgers,
        line=line,
        normal=normal,
        center=cell.box.matrix.diagonal() / 2 + [0.13, 0.17, 0.11],
        elastic=elastic,
        orientation=None if elastic is None else orientation,
    )
    moved = moved.with_box(
        mdapy.Box(moved.box.matrix, pbc=tuple(k == line for k in range(3)))
    )
    lines = DislocationAnalysis("bcc").compute(moved).lines
    lines = [d for d in lines if np.ptp(d.points[:, line]) > 8]
    assert len(lines) == 1
    way = np.sign(lines[0].points[-1, line] - lines[0].points[0, line])
    np.testing.assert_allclose(way * lines[0].spatial_burgers, burgers, atol=0.1)


def test_mixed_is_screw_and_edge():
    cell = fcc_slab()
    b = A_CU / np.sqrt(2)
    center = cell.box.matrix.diagonal() / 2 + 0.1
    screw = insert_dislocation(cell, [0, b / 2, 0], line="y", normal="z", center=center)
    both = insert_dislocation(
        screw, [b * np.sqrt(3) / 2, 0, 0], line="y", normal="z", center=center
    )
    mixed = insert_dislocation(
        cell, [b * np.sqrt(3) / 2, b / 2, 0], line="y", normal="z", center=center
    )
    np.testing.assert_allclose(mixed["positions"], both["positions"], atol=1e-12)


def test_screw_displacement():
    """Counterclockwise around the line the screw displacement drops by b
    once: Hirth and Lothe's field of -b."""
    cell = bcc_screw_cell()
    b = A_FE * np.sqrt(3) / 2
    center = cell.box.matrix.diagonal() / 2 + [0.11, 0.13, 0.0]
    moved = insert_dislocation(cell, [0, 0, b], center=center)
    u = moved["positions"][:, 2] - cell["positions"][:, 2]
    x = cell["positions"] - center
    np.testing.assert_allclose(
        u, -b / (2 * np.pi) * np.arctan2(x[:, 1], x[:, 0]), atol=1e-12
    )
    assert np.ptp(u) == pytest.approx(b, rel=0.05)
    assert np.abs(moved["positions"][:, :2] - cell["positions"][:, :2]).max() == 0


def test_two_crystals():
    cell = build_crystal("fcc", A_CU, elements="Cu", orientation=FCC)
    system = edge_dislocation(cell, (12, 2, 8))
    per = len(cell)
    assert len(system) == per * 2 * (13 * 4 + 12 * 4)
    length = cell.box.matrix.diagonal()
    np.testing.assert_allclose(
        system.box.matrix.diagonal(), [12.5 * length[0], 2 * length[1], 8 * length[2]]
    )
    assert list(system.box.pbc) == [True, True, False]
    # far from the line along z, both crystals are fcc
    structures = CommonNeighborAnalysis().compute(system).structure
    z = system["positions"][:, 2]
    middle = 4 * length[2]
    far = (np.abs(z - middle) > 4.0) & (z > 3.0) & (z < system.box.matrix[2, 2] - 3.0)
    assert (structures[far] == 1).mean() > 0.95
    with pytest.raises(InvalidParameter, match="orthogonal periodic"):
        edge_dislocation(
            cell.with_box(mdapy.Box(cell.box.matrix, pbc=(True, True, False))),
            (2, 2, 2),
        )
    with pytest.raises(InvalidParameter, match="repeat needs"):
        edge_dislocation(cell, (2, 2, 1))


def test_two_crystals_relax_into_partials():
    """With an EAM potential, the edge dislocation of fcc copper splits into
    two Shockley partials around a ribbon of stacking fault."""
    from mdapy.calculators import EAM
    from mdapy.simulation import minimize

    cell = build_crystal("fcc", A_CU, elements="Cu", orientation=FCC)
    system = edge_dislocation(cell, (30, 1, 12))
    result = minimize(system, EAM.zhou(["Cu"]), max_force=1e-3, max_steps=5000)
    assert result.converged
    structures = CommonNeighborAnalysis().compute(result.system).structure
    hcp = result.system["positions"][structures == 2]
    # two neighboring {111} planes, a/sqrt(3) apart, some nanometers wide
    layers = np.unique(np.round(hcp[:, 2] / (A_CU / np.sqrt(3))))
    assert len(layers) == 2 and np.ptp(layers) == 1
    assert np.ptp(hcp[:, 0]) > 15.0


def test_errors():
    cell = fcc_slab()
    b = A_CU / np.sqrt(2)
    for arguments, message in [
        ({"line": "z", "normal": "z"}, "normal must differ"),
        ({"burgers": [0, 0, b]}, "lie in the plane of cut"),
        ({"burgers": [b, 0]}, "three components"),
        ({"poisson": 0.5}, "poisson must be"),
        ({"center": cell["positions"][0]}, "lies on the dislocation line"),
        ({"line": "w"}, "axis must be"),
    ]:
        options = {"burgers": [b, 0, 0], "line": "y", "normal": "z"} | arguments
        with pytest.raises(InvalidParameter, match=message):
            insert_dislocation(cell, **options)
