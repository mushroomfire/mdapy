# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Differential displacements and the disregistry of dislocation cores."""

import numpy as np
import pytest

import mdapy
from mdapy.analysis import (
    DifferentialDisplacement,
    DislocationAnalysis,
    disregistry,
)
from mdapy.build import (
    DISLOCATIONS,
    build_crystal,
    dislocation_cylinder,
    dislocation_quadrupole,
)
from mdapy.calculators import EAM
from mdapy.errors import InvalidParameter
from mdapy.simulation import minimize
from mdapy.transform import replicate, wrap

FE = (2.87, (243.3, 145.0, 116.1))
CU = (3.615, (168.4, 121.4, 75.4))
ISOTROPIC = (300.0, 100.0, 100.0)


def cores(name, material, radius, **options):
    system = dislocation_cylinder(name, *material, radius, **options)
    reference = dislocation_cylinder(
        name, *material, radius, displaced=False, **options
    )
    spec = DISLOCATIONS[name]
    axes = np.array(spec.orientation, dtype=float)
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    return system, reference, material[0] * axes @ np.array(spec.burgers)


def middle(system):
    return system.box.origin + system.box.matrix.sum(axis=0) / 2


def test_as_pairs():
    """Every pair of neighbors, one after the other, less whole Burgers
    vectors: an edge dislocation, whose pairs in one projection agree."""
    system, reference, b = cores("fcc edge", CU, 14.0, length=2)
    result = DifferentialDisplacement(reference, b, 0.85 * CU[0]).compute(system)
    x, x0 = system["positions"], reference["positions"]
    pairs = mdapy.NeighborList.build(reference, 0.85 * CU[0])
    expected = {}
    for i, j, s in zip(pairs.i, pairs.j, pairs.shifts):
        shift = s @ reference.box.matrix
        before = x0[j] + shift - x0[i]
        if np.linalg.norm(before[:2]) < 0.01:
            continue
        d = x[j] + shift - x[i] - before
        d -= np.round(d @ b / (b @ b)) * b
        key = tuple(np.round(np.r_[x0[i][:2], before[:2]], 3) + 0.0)
        expected.setdefault(key, []).append(d)
    assert 2 * len(result.start) == len(expected)
    for k in range(len(result.start)):
        before = result.end[k] - result.start[k]
        key = tuple(np.round(np.r_[result.start[k][:2], before[:2]], 3) + 0.0)
        found = expected[key]
        np.testing.assert_allclose(result.displacement[k], found[0], atol=1e-9)
    np.testing.assert_allclose(result.screw, result.displacement[:, 2])
    np.testing.assert_allclose(
        result.edge, result.displacement @ b / np.linalg.norm(b), atol=1e-14
    )
    assert result.spacing == pytest.approx(CU[0] * np.sqrt(6) / 2)


def test_a_screw_dislocation():
    """b times the angle a pair of columns spans about the line, over 2 pi,
    whatever the unit in which atoms were wrapped, and in the edge part 0."""
    system, reference, b = cores("bcc screw", (FE[0], ISOTROPIC), 20.0, length=2)
    moved = system.with_columns(id=np.arange(len(system)))
    # the atoms in another order, some a period away along the line
    rng = np.random.default_rng(3)
    order = rng.permutation(len(system))
    shifted = np.array(system["positions"])
    shifted[:, 2] += rng.integers(-1, 2, len(system)) * system.box.matrix[2, 2]
    moved = mdapy.System(shifted[order], system.box).with_columns(id=order)
    named = reference.with_columns(id=np.arange(len(reference)))
    cutoff = 1.2 * FE[0]
    result = DifferentialDisplacement(named, b, cutoff).compute(moved)
    c = middle(reference)
    ends = [(p - c)[:, :2] for p in (result.start, result.end)]
    turn = np.arctan2(
        ends[0][:, 0] * ends[1][:, 1] - ends[0][:, 1] * ends[1][:, 0],
        (ends[0] * ends[1]).sum(axis=1),
    )
    expected = -b[2] * turn / (2 * np.pi)
    np.testing.assert_allclose(result.screw, expected, atol=1e-9)
    np.testing.assert_allclose(result.edge, 0.0, atol=1e-9)
    assert result.spacing == pytest.approx(np.linalg.norm(b))


def test_on_any_axis():
    system, reference, b = cores("bcc mixed", FE, 15.0)
    result = DifferentialDisplacement(reference, b, 1.2 * FE[0]).compute(system)
    planes = disregistry(system, reference, b)

    def turned(s):  # x, y, z to y, z, x
        p = np.roll(s["positions"], 1, axis=1)
        box = mdapy.Box(
            np.roll(np.roll(s.box.matrix, 1, axis=1), 1, axis=0),
            origin=np.roll(s.box.origin, 1),
            pbc=np.roll(s.box.pbc, 1),
        )
        return mdapy.System(p, box)

    c = np.roll(b, 1)
    other = DifferentialDisplacement(turned(reference), c, 1.2 * FE[0], line="x")
    assert "line=0" in repr(other)
    found = other.compute(turned(system))
    for name in ("screw", "edge"):
        np.testing.assert_allclose(
            np.sort(getattr(found, name)), np.sort(getattr(result, name)), atol=1e-9
        )
    same = disregistry(turned(system), turned(reference), c, line="x", normal="z")
    np.testing.assert_allclose(same.x, planes.x, atol=1e-9)
    np.testing.assert_allclose(
        same.disregistry, np.roll(planes.disregistry, 1, axis=1), atol=1e-9
    )
    assert same.width == pytest.approx(planes.width)


def test_across_the_faces_of_a_tilted_box():
    """The quadrupole's box is tilted by the plastic strain; far from the
    cores the displacements across its faces are as small as inside."""
    options = {"repeat": (8, 14, 1)}
    system = dislocation_quadrupole("bcc screw", *FE, **options)
    reference = dislocation_quadrupole("bcc screw", *FE, displaced=False, **options)
    assert len(system) == len(reference)
    b = np.array([0, 0, FE[0] * np.sqrt(3) / 2])
    result = DifferentialDisplacement(reference, b, 1.2 * FE[0]).compute(system)
    size = np.abs(result.screw) / b[2]
    assert size.max() == pytest.approx(1 / 3, abs=0.02)
    # six pairs about each of the two cores, three columns by three
    assert (size > 0.25).sum() == 6
    faces = (result.end[:, 1] > reference.box.matrix[1, 1]) | (result.end[:, 1] < 0)
    assert faces.sum() > 10 and size[faces].max() < 0.1


def kicked(system, size=0.05):
    """The atoms moved a little, which breaks the symmetry of the core."""
    noise = np.random.default_rng(1).normal(0, size, (len(system), 3))
    return system.with_columns(
        positions=system["positions"] + noise * system["movable"]
    )


@pytest.mark.parametrize("element, a, elastic, outer", [
    ("Fe", 2.866, (229.6, 135.5, 116.7), (0.167, 0.167)),
    ("W", 3.165, (522.0, 204.0, 161.0), (0.312, 0.171)),
])  # fmt: skip
def test_compact_and_degenerate_cores(element, a, elastic, outer):
    """About a screw of bcc three pairs of columns are a third of b apart;
    beyond them the six next are alike in the compact core of iron, and three
    of them larger in the degenerate one that Zhou's tungsten has."""
    system, reference, b = cores(
        "bcc screw", (a, elastic), 30.0, elements=element, fixed=8.0
    )
    relaxed = minimize(kicked(system), EAM.zhou([element]), max_force=1e-3).system
    result = DifferentialDisplacement(reference, b, 1.2 * a).compute(relaxed)
    size = np.sort(np.abs(result.screw) / np.linalg.norm(b))[::-1]
    np.testing.assert_allclose(size[:3], 1 / 3, atol=0.003)
    np.testing.assert_allclose(size[3:6], outer[0], atol=0.01)
    np.testing.assert_allclose(size[6:9], outer[1], atol=0.01)


def test_disregistry_of_a_volterra_screw():
    """From one side to the other, b times the angle between the planes of
    atoms at each row, seen from the line midway between them, over 2 pi."""
    system, reference, b = cores("fcc screw", (CU[0], ISOTROPIC), 40.0)
    result = disregistry(system, reference, b)
    c = middle(reference)
    y = np.unique(np.round(reference["positions"][:, 1] - c[1], 6))
    up, down = y[y > 0].min(), y[y <= 0].max()
    x = result.x - c[0]

    def field(height):
        rows = np.unique(
            np.round(reference["positions"][:, 0][
                np.abs(reference["positions"][:, 1] - c[1] - height) < 1e-3], 6)
        ) - c[0]  # fmt: skip
        return np.interp(x, rows, np.arctan2(height, rows))

    part = 1 - (field(up) - field(down)) / (2 * np.pi)
    np.testing.assert_allclose(result.disregistry[:, 2] / b[2], part, atol=1e-6)
    np.testing.assert_allclose(result.disregistry[:, :2], 0, atol=1e-9)
    assert (np.diff(result.disregistry @ b) > 0).all()


def test_the_partials_of_a_relaxed_edge_dislocation():
    """The width is the distance between the lines the dislocation analysis
    finds, and between them the crystal is slipped by a partial."""
    nickel = (3.5197, (243.9, 145.8, 123.9))
    system, reference, b = cores(
        "fcc edge", nickel, 50.0, elements="Ni", dissociation=24.0
    )
    relaxed = minimize(system, EAM.zhou(["Ni"]), max_force=1e-3).system
    result = disregistry(relaxed, reference, b)
    lines = DislocationAnalysis("fcc").compute(replicate(relaxed, (1, 1, 5))).lines
    places = sorted(line.points[:, 0].mean() for line in lines if line.infinite)
    assert len(places) == 2
    assert result.width == pytest.approx(places[1] - places[0], abs=1.0)
    half = result.disregistry[np.argmin(np.abs(result.x - np.mean(places)))]
    partial = nickel[0] / np.sqrt(6)
    assert np.linalg.norm(half) == pytest.approx(partial, rel=0.05)
    assert abs(half[2]) == pytest.approx(partial / 2, rel=0.1)
    named = disregistry(
        relaxed.with_columns(id=np.arange(len(relaxed))[::-1]),
        reference.with_columns(id=np.arange(len(relaxed))[::-1]),
        b,
    )
    assert named.width == pytest.approx(result.width)


@pytest.mark.parametrize("name", DISLOCATIONS)
def test_every_dislocation_steps_by_its_burgers_vector(name):
    spec = DISLOCATIONS[name]
    material = {"bcc": FE, "fcc": CU, "diamond": (5.431, (165.7, 63.9, 79.6))}
    system, reference, b = cores(name, material[spec.structure], 35.0)
    result = disregistry(system, reference, b)
    step = result.disregistry[-1] - result.disregistry[0]
    np.testing.assert_allclose(step, b, atol=0.12 * np.linalg.norm(b))
    assert 0 < result.width < 5


def test_errors():
    system, reference, b = cores("fcc edge", CU, 12.0)
    with pytest.raises(InvalidParameter, match="burgers"):
        DifferentialDisplacement(reference, [0, 0, 0], 3.0)
    with pytest.raises(InvalidParameter, match="cutoff"):
        DifferentialDisplacement(reference, b, 0)
    with pytest.raises(InvalidParameter, match="no two columns"):
        DifferentialDisplacement(reference, b, 1.0).compute(system)
    half = system.filter(np.arange(len(system)) % 2 == 0)
    with pytest.raises(InvalidParameter, match="atoms"):
        DifferentialDisplacement(reference, b, 3.0).compute(half)
    ids = np.arange(1, len(system) + 1)
    numbered = reference.with_columns(id=ids)
    repeated = system.with_columns(id=np.where(ids == 6, 1, ids))
    with pytest.raises(InvalidParameter, match="repeated ids"):
        DifferentialDisplacement(numbered, b, 3.0).compute(repeated)
    with pytest.raises(InvalidParameter, match="repeated ids"):
        disregistry(repeated, numbered, b)
    with pytest.raises(InvalidParameter, match="atoms"):
        disregistry(half, reference, b)
    with pytest.raises(InvalidParameter, match="normal"):
        disregistry(system, reference, b, normal="z")
    with pytest.raises(InvalidParameter, match="one side"):
        disregistry(system, reference, b, height=1e3)
    with pytest.raises(InvalidParameter, match="no dislocation"):
        disregistry(reference, reference, b)
    with pytest.raises(InvalidParameter, match="grows by -"):
        disregistry(system, reference, -b)
    pair = mdapy.System([[0.0, 0, 0], [0, 2, 0]], mdapy.Box(np.eye(3) * 5, pbc=False))
    with pytest.raises(InvalidParameter, match="two rows"):
        disregistry(pair, pair, b, height=1.0)


@pytest.mark.parametrize("name", ["bcc screw", "fcc edge"])
def test_disregistry_refuses_a_quadrupole(name):
    """Two dislocations of opposite signs cross the planes, or none."""
    material = FE if name.startswith("bcc") else CU
    axes = np.array(DISLOCATIONS[name].orientation, dtype=float)
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    b = material[0] * axes @ np.array(DISLOCATIONS[name].burgers)
    repeat = (16, 10, 1)
    system = dislocation_quadrupole(name, *material, repeat)
    reference = dislocation_quadrupole(name, *material, repeat, displaced=False)
    for part in (0.25, 0.5, 0.75):
        height = reference.box.origin[1] + part * reference.box.matrix[1, 1] + 0.01
        for sign in (1, -1):
            with pytest.raises(InvalidParameter, match="as in a dipole"):
                disregistry(system, reference, sign * b, height=height)


@pytest.mark.parametrize("name", ["bcc screw", "bcc mixed", "fcc screw", "diamond 60"])
@pytest.mark.parametrize("length", [1, 3])
def test_disregistry_refuses_wrapped_atoms(name, length):
    """Atoms that left the box along the line and were put back."""
    material = {"bcc": FE, "fcc": CU, "diamond": (5.431, (165.7, 63.9, 79.6))}
    structure = DISLOCATIONS[name].structure
    for radius in (12.0, 20.0):
        system, reference, b = cores(name, material[structure], radius, length=length)
        disregistry(system, reference, b)
        with pytest.raises(InvalidParameter, match="wrapped into the box"):
            disregistry(wrap(system), reference, b)


def test_the_perfect_crystal_of_the_models():
    """The same atoms where the perfect crystal has them."""
    for name in ("fcc edge", "diamond 30 partial"):
        material = CU if name.startswith("fcc") else (5.431, (165.7, 63.9, 79.6))
        system, reference, _ = cores(name, material, 15.0)
        assert np.array_equal(system["movable"], reference["movable"])
        spec = DISLOCATIONS[name]
        whole = build_crystal(
            spec.structure, material[0], orientation=spec.orientation, repeat=(9, 9, 1)
        )
        f = reference["positions"] @ np.linalg.inv(whole.box.matrix)
        g = whole["positions"] @ np.linalg.inv(whole.box.matrix)
        d = f[:, None] - g[None]
        d -= np.round(d)
        assert np.abs(d).max(axis=2).min(axis=1).max() < 1e-9
        moved = np.linalg.norm(system["positions"] - reference["positions"], axis=1)
        assert 0.1 < moved.max() < material[0]
    edge = dislocation_quadrupole("fcc edge", *CU, (12, 6, 1), displaced=False)
    assert len(edge) == len(dislocation_quadrupole("fcc edge", *CU, (12, 6, 1)))
    assert len(edge) < len(build_crystal(
        "fcc", CU[0], orientation=DISLOCATIONS["fcc edge"].orientation,
        repeat=(12, 6, 1)))  # fmt: skip
    np.testing.assert_allclose(edge.box.matrix, np.diag(np.diag(edge.box.matrix)))
