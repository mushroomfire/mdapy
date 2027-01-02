# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

import numpy as np
import pytest
from mdapy._core import build as _native

from mdapy import Box, System
from mdapy.analysis import DislocationAnalysis
from mdapy.build import (
    build_crystal,
    insert_dislocation_loop,
    insert_particle,
    insert_stacking_fault_tetrahedron,
    random_alloy,
)
from mdapy.build._extended_defects import _Field, _Fold
from mdapy.calculators import EAM
from mdapy.errors import InvalidParameter
from mdapy.identify import CommonNeighborAnalysis
from mdapy.neighbor import NeighborList
from mdapy.simulation import minimize

from atomsk_reference import ATOMSK, atomsk_apply

FE, CU = 2.866, 3.615
ONES = np.ones(3)


@pytest.fixture(scope="module")
def iron():
    return build_crystal("bcc", FE, elements="Fe", repeat=(18, 18, 18))


@pytest.fixture(scope="module")
def copper():
    return build_crystal("fcc", CU, elements="Cu", repeat=(14, 14, 14))


@pytest.fixture(scope="module")
def magnesium():
    """x along [10-10], y along [-12-10], z along [0001]."""
    return build_crystal(
        "hcp",
        3.196,
        c=5.197,
        elements="Mg",
        orientation=[(1, 0, -1, 0), (-1, 2, -1, 0), (0, 0, 0, 1)],
        repeat=(8, 15, 8),
    )


def closest(system, cutoff=3.5):
    return NeighborList.build(system, cutoff).distances.min()


def sense(line, normal):
    """+1 for a closed line that runs counterclockwise about the normal, and its
    area along it."""
    p = line.points - line.points.mean(axis=0)
    area = 0.5 * np.cross(p, np.roll(p, -1, axis=0)).sum(axis=0) @ normal
    return np.sign(area), abs(area) / np.linalg.norm(normal)


# ---------------------------------------------------------------- the field


def infinitesimal(r, area, b, nu):
    """The displacements at r of a small loop: the strain of a point source with the
    Green function of isotropic elasticity."""
    d = np.linalg.norm(r, axis=-1, keepdims=True)
    e = r / d
    eb, en = (e @ b)[..., None], (e @ area)[..., None]
    part = eb * area + en * b - (b @ area) * e
    return ((1 - 2 * nu) * part + 3 * eb * en * e) / (8 * np.pi * (1 - nu) * d**2)


def field(points, corners, b, nu, shifts=((0.0, 0.0, 0.0),)):
    return _native.loop_displacements(
        np.ascontiguousarray(points, dtype=float),
        np.ascontiguousarray(corners, dtype=float),
        np.array([0, len(corners)]),
        np.array([b], dtype=float),
        np.array(shifts, dtype=float),
        nu,
    )


TRIANGLE = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 1.0], [2.0, 8.0, -2.0]])


@pytest.mark.parametrize("b", [(1.0, 0, 0), (0, 1.0, 0), (0.7, -0.4, 1.3)])
@pytest.mark.parametrize("nu", [0.0, 0.3, 0.45])
def test_triangle_is_the_integral_over_its_area(b, nu):
    """Barnett's formula against the sum over small loops that fill the triangle."""
    b = np.array(b)
    n = 150
    i, j = np.indices((n, n)).reshape(2, -1)
    up, down = i + j < n, i + j < n - 1
    s = np.concatenate([(i + 1 / 3)[up], (i + 2 / 3)[down]]) / n
    t = np.concatenate([(j + 1 / 3)[up], (j + 2 / 3)[down]]) / n
    e, f = TRIANGLE[1] - TRIANGLE[0], TRIANGLE[2] - TRIANGLE[0]
    small = TRIANGLE[0] + s[:, None] * e + t[:, None] * f
    area = 0.5 * np.cross(e, f)
    points = np.random.default_rng(1).uniform(-8, 14, (30, 3))
    plane = (points - TRIANGLE[0]) @ area / np.linalg.norm(area)
    points = points[np.abs(plane) > 1]
    reference = [
        infinitesimal(p - small, area / len(small), b, nu).sum(axis=0) for p in points
    ]
    assert np.allclose(field(points, TRIANGLE, b, nu), reference, atol=3e-5)


def test_jump_across_the_loop():
    """The side the normal points to moves by b against the other inside the loop, and
    not at all outside, for a polygon that is not convex too."""
    corners = np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0], [5, 3, 0], [0, 10, 0]])
    b = np.array([0.5, -1.0, 2.0])
    at = np.array([[2, 2, 0], [8, 2, 0], [1, 7, 0], [5, 8, 0], [-1, 3, 0], [12, 5, 0]])
    high, low = (field(at + [0, 0, z], corners, b, 0.3) for z in (1e-9, -1e-9))
    inside = np.array([1, 1, 1, 0, 0, 0])
    assert np.allclose(high - low, inside[:, None] * b, atol=1e-7)


def test_axis_of_a_circle():
    """The closed form on the axis of a circle, from the integral over its area."""
    nu, radius = 0.3, 25.0
    angle = 2 * np.pi * np.arange(2000) / 2000
    circle = radius * np.stack([np.cos(angle), np.sin(angle), 0 * angle], axis=1)
    z = np.array([0.5, 3.0, 20.0, 60.0])
    d = np.sqrt(z**2 + radius**2)
    points = np.stack([0 * z, 0 * z, z], axis=1)
    prismatic = ((1 - 2 * nu) * (1 - z / d) + 1 - (z / d) ** 3) / (4 * (1 - nu))
    u = field(points, circle, [0, 0, 1], nu)
    assert np.allclose(u[:, 2], prismatic, rtol=1e-5)
    assert np.allclose(u[:, :2], 0, atol=1e-12)
    arc = 1.5 * z * (2 / (3 * z) - 1 / d + z**2 / (3 * d**3))
    glide = ((1 - 2 * nu) * (1 - z / d) + arc) / (4 * (1 - nu))
    u = field(points, circle, [1, 0, 0], nu)
    assert np.allclose(u[:, 0], glide, rtol=1e-5)
    assert np.allclose(u[:, 1:], 0, atol=1e-12)


def test_far_field():
    """Far away the field is that of a small loop, as 1/r^2, without a step where the
    kernel changes to it."""
    b = np.array([0.7, -0.4, 1.3])
    area = 0.5 * np.cross(TRIANGLE[1] - TRIANGLE[0], TRIANGLE[2] - TRIANGLE[0])
    middle = TRIANGLE.mean(axis=0)
    way = np.array([0.6, 0.48, 0.64])
    u = field(middle + np.outer([200.0, 400.0], way), TRIANGLE, b, 0.3)
    assert np.allclose(u[0] / u[1], 4)
    assert np.allclose(u[0], infinitesimal(200 * way, area, b, 0.3))
    radius = np.linalg.norm(TRIANGLE - middle, axis=1).max()
    r = np.outer(radius * np.array([3.999, 4.001]), way)
    near, far = field(middle + r, TRIANGLE, b, 0.3)
    assert np.linalg.norm(near - far) < 1e-3


@pytest.mark.skipif(ATOMSK is None, reason="atomsk is not installed")
@pytest.mark.parametrize("b", [(2.0, 0.0, 0.0), (1.0, 1.5, 0.0)])
def test_square_as_atomsk(tmp_path, b):
    """The displacements of atomsk for a square glide loop, to rounding."""
    crystal = build_crystal("fcc", CU, elements="Cu", repeat=(8, 8, 8))
    crystal = crystal.with_box(Box(crystal.box.matrix, pbc=False))
    center = crystal.box.matrix.diagonal() / 2 + [0.1, 0.05, CU / 8]
    square = 10 * np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]])
    u = field(crystal["positions"], center + square, b, 0.33)
    options = ["-disloc", "loop", *center, "Z", -10.0, *b, 0.33]
    theirs = atomsk_apply(tmp_path, crystal, *options)
    assert np.allclose(crystal["positions"] + u, theirs["positions"], atol=1e-9)


@pytest.mark.parametrize(
    "matrix, pbc",
    [
        (np.diag([60.0, 60.0, 60.0]), True),
        (np.diag([50.0, 60.0, 120.0]), True),
        ([[60, 0, 0], [20, 60, 0], [-10, 15, 70]], True),
        (np.diag([60.0, 60.0, 60.0]), (True, True, False)),
        (np.diag([60.0, 60.0, 60.0]), (False, True, False)),
    ],
)
def test_periodic_displacements(matrix, pbc):
    """The displacements are the same on opposite faces of a periodic box."""
    box = Box(matrix, origin=(3.0, -2.0, 1.0), pbc=pbc)
    b = np.array([0.5, -0.5, 2.0])
    center = box.to_cartesian(np.array([[0.5, 0.5, 0.5]]))[0]
    angle = 2 * np.pi * np.arange(6) / 6
    loop = center + 15 * np.stack([np.cos(angle), np.sin(angle), 0 * angle], axis=1)
    u = _Field(_Fold(box, loop, "the loop"), [loop], [b], 1 / 3)
    fractional = np.random.default_rng(2).uniform(0, 1, (200, 3))
    for k in np.flatnonzero(box.pbc):
        face = fractional.copy()
        face[:, k] = 0
        points = box.to_cartesian(face)
        step = u(points + box.matrix[k]) - u(points)
        assert np.abs(step).max() < 0.005  # Å, of a Burgers vector of 2.1


# ---------------------------------------------------------------- loops


@pytest.mark.parametrize(
    "b, normal, family",
    [
        ((1, 1, 1), (1, 1, 1), "1/2<111>"),
        ((-1, -1, -1), (1, 1, 1), "1/2<111>"),
        ((1, 1, 1), (1, 1, 0), "1/2<111>"),
        ((2, 0, 0), (1, 0, 0), "<100>"),
        ((-2, 0, 0), (1, 0, 0), "<100>"),
    ],
)
def test_loops_in_bcc(iron, b, normal, family):
    """The number of point defects, and one closed line of the Burgers vector, along
    the outline of the loop, before and after a minimization."""
    b, normal = FE / 2 * np.array(b), np.array(normal) / np.linalg.norm(normal)
    radius = 17.0
    loop = insert_dislocation_loop(iron, b, normal, radius)
    exact = np.pi * radius**2 * (b @ normal) / (FE**3 / 2)
    assert abs(len(loop) - len(iron) - exact) < 0.08 * abs(exact)
    assert closest(loop) > 0.79 * FE * np.sqrt(3) / 2
    assert np.array_equal(loop.box.matrix, iron.box.matrix)
    relaxed = minimize(loop, EAM.zhou(["Fe"]), max_force=0.05, max_steps=100).system
    for system in (loop, relaxed):
        (line,) = DislocationAnalysis("bcc").compute(system).lines
        assert line.family == family and line.loop and not line.infinite
        assert line.length == pytest.approx(2 * np.pi * radius, rel=0.1)
        sign, area = sense(line, normal)
        # counterclockwise about the normal, it is the vector that was given
        assert np.allclose(sign * line.spatial_burgers, b, atol=0.15)
        assert area == pytest.approx(np.pi * radius**2, rel=0.15)


def test_relaxed_box_takes_the_plastic_strain():
    """Without stress, the box of an interstitial loop grows and tilts by the strain
    A (b n + n b) / 2V, and a little more by its core."""
    crystal = build_crystal("bcc", 2.8665, elements="Fe", repeat=(14, 14, 14))
    b, n = 2.8665 / 2 * ONES, ONES / np.sqrt(3)
    loop = insert_dislocation_loop(crystal, b, ONES, 12.0)
    relaxed = minimize(loop, EAM.zhou(["Fe"]), cell="full", max_force=0.02).system
    area = (len(loop) - len(crystal)) * 2.8665**3 / 2 / (b @ n)
    strain = area / crystal.box.volume * np.outer(b, n)
    found = np.linalg.solve(crystal.box.matrix, relaxed.box.matrix) - np.eye(3)
    assert np.allclose(found, strain, atol=0.15 * strain[0, 0])


@pytest.mark.parametrize("sign", [1, -1])
def test_frank_loops(copper, sign):
    """A plane of copper more or less leaves a fault: one plane of hcp on each side
    of a missing plane or of an extra one, which is fcc itself."""
    b, n = sign * CU / 3 * ONES, ONES / np.sqrt(3)
    loop = insert_dislocation_loop(copper, b, ONES, 16.0)
    exact = np.pi * 16**2 / (CU**2 * np.sqrt(3) / 4)
    assert len(loop) - len(copper) == pytest.approx(sign * exact, rel=0.08)
    assert closest(loop) > 0.79 * CU / np.sqrt(2)
    result = DislocationAnalysis("fcc").compute(loop)
    (line,) = result.lines
    assert line.family == "1/3<111>" and line.loop
    assert np.allclose(sense(line, n)[0] * line.spatial_burgers, b, atol=0.1)
    hcp = np.asarray(CommonNeighborAnalysis().compute(loop).structure) == 2
    height = (loop["positions"] - copper.box.matrix.sum(axis=0) / 2) @ n
    middle = np.median(height[hcp])
    spacing = CU / np.sqrt(3)
    planes = np.round((height[hcp] - height[hcp].min()) / spacing).astype(int)
    # two planes: next to each other, or with one between them
    assert len(np.unique(planes)) == 2 and planes.max() == (2 if sign > 0 else 1)
    assert hcp.sum() > 0.6 * 2 * exact
    assert abs(middle) < 2 * spacing


def test_partial_and_perfect_loops_in_fcc(copper):
    """A glide loop of a Shockley partial holds two planes of hcp, a perfect prismatic
    loop none, and the opposite shear puts atoms on each other."""
    shear = CU / 6 * np.array([1, 1, -2])
    glide = insert_dislocation_loop(copper, shear, ONES, 15.0)
    assert len(glide) == len(copper)
    result = DislocationAnalysis("fcc").compute(glide)
    assert [line.family for line in result.lines] == ["1/6<112>"]
    assert result.counts()["hcp"] > 100
    with pytest.raises(InvalidParameter, match="on each other"):
        insert_dislocation_loop(copper, -shear, ONES, 15.0)
    perfect = insert_dislocation_loop(copper, [CU / 2, CU / 2, 0], [1, 1, 0], 15.0)
    result = DislocationAnalysis("fcc").compute(perfect)
    assert [line.family for line in result.lines] == ["1/2<110>"]
    assert result.counts()["hcp"] == 0


@pytest.mark.parametrize(
    "b, normal, fcc_planes",
    [
        ((0, 0, 0.5), (0, 0, 1), 3),  # an extra plane C in ...ABABCABAB...
        ((0, 0, -0.5), (0, 0, 1), 3),  # a missing one, the next changed to C
        ((1, 0, -0.5), (0, 0, 1), 1),  # with a shear, ...ABABCBCB...
        ((-1, 0, -0.5), (0, 0, 1), 1),
        ((1, 0, 0.5), (0, 0, 1), 1),
        ((0, 0, 1), (0, 0, 1), 0),
        ((0, 0, -1), (0, 0, 1), 0),
    ],
)
def test_loops_in_hcp(magnesium, b, normal, fcc_planes):
    a, c = 3.196, 5.197
    b = np.array(b) * [a / np.sqrt(3), 1, c]
    radius = 14.0
    loop = insert_dislocation_loop(magnesium, b, normal, radius)
    plane = np.pi * radius**2 / (a**2 * np.sqrt(3) / 2)  # atoms of one plane
    extra = len(loop) - len(magnesium)
    assert extra == pytest.approx(plane * b[2] / (c / 2), rel=0.1)
    assert closest(loop) > 0.79 * 3.19
    result = DislocationAnalysis("hcp").compute(loop)
    (line,) = result.lines
    assert line.loop
    assert np.allclose(sense(line, [0, 0, 1])[0] * line.spatial_burgers, b, atol=0.2)
    fcc = result.structure == result.names.index("fcc")
    planes = np.unique(np.round(loop["positions"][fcc, 2] / (c / 2) * 4) / 4)
    assert 0.4 * fcc_planes * plane <= fcc.sum() <= 1.2 * fcc_planes * plane
    assert (len(planes) > 0) == (fcc_planes > 0)


def test_prismatic_loops_in_hcp(magnesium):
    for b, normal in (([0, 3.196, 0], [0, 1, 0]), ([2.768, 1.598, 0], [1, 0, 0])):
        loop = insert_dislocation_loop(magnesium, b, normal, 14.0)
        result = DislocationAnalysis("hcp").compute(loop)
        assert [line.family for line in result.lines] == ["1/3<11-20>"]


def test_shapes(iron):
    """A hexagon with sides along <112>, the same by its corners in either order, and a
    square; the atoms of both characters fill the same outline."""
    b = FE / 2 * ONES
    hexagon = insert_dislocation_loop(iron, b, ONES, 16.0, sides=6, edge=[1, 1, -2])
    n, along = ONES / np.sqrt(3), np.array([1, 1, -2]) / np.sqrt(6)
    across = np.cross(along, n)
    angle = 2 * np.pi * (np.arange(6) + 0.5) / 6
    center = iron.box.matrix.sum(axis=0) / 2
    corners = (
        center
        + 16 * np.cos(angle)[:, None] * across
        + 16 * np.sin(angle)[:, None] * along
    )
    for points in (corners, corners[::-1]):
        same = insert_dislocation_loop(iron, b, ONES, corners=points)
        assert np.allclose(same["positions"], hexagon["positions"], atol=1e-6)
    area = 1.5 * np.sqrt(3) * 16**2
    extra = len(hexagon) - len(iron)
    assert extra == pytest.approx(area * np.sqrt(3) / FE**2, rel=0.12)
    fewer = insert_dislocation_loop(iron, -b, ONES, 16.0, sides=6, edge=[1, 1, -2])
    assert len(iron) - len(fewer) == extra
    square = insert_dislocation_loop(
        iron, [FE, 0, 0], [1, 0, 0], 20.0, sides=4, edge=[0, 1, 0]
    )
    (line,) = DislocationAnalysis("bcc").compute(square).lines
    assert line.length == pytest.approx(4 * np.sqrt(2) * 20, rel=0.1)


def test_place_of_the_loop(iron):
    """The loop may lie anywhere, across a periodic boundary too: the same atoms about
    it, and the plane goes between planes of atoms."""
    b = FE / 2 * ONES
    first = insert_dislocation_loop(iron, b, ONES, 12.0)
    corner = insert_dislocation_loop(iron, b, ONES, 12.0, center=[0, 0, 0])
    assert len(first) == len(corner)
    a = np.sort(NeighborList.build(first, 3.5).distances)
    assert np.allclose(a, np.sort(NeighborList.build(corner, 3.5).distances), atol=1e-4)
    center = iron.box.matrix.sum(axis=0) / 2
    moved = insert_dislocation_loop(iron, b, ONES, 12.0, center=center + 0.1 * ONES)
    assert len(moved) == len(first)


def test_finite_crystal(iron):
    """Without periodic boundaries the displacements are those of one loop."""
    finite = iron.with_box(Box(iron.box.matrix, pbc=False))
    glide = insert_dislocation_loop(finite, FE / 2 * ONES, [1, -1, 0], 15.0)
    u = glide["positions"] - iron["positions"]
    center = iron.box.matrix.sum(axis=0) / 2
    r = iron["positions"] - center
    far = np.linalg.norm(r, axis=1) > 38
    n = np.array([1, -1, 0]) / np.sqrt(2)
    small = infinitesimal(r[far], np.pi * 15**2 * n, FE / 2 * ONES, 1 / 3)
    assert np.abs(u[far] - small).max() < 0.25 * np.abs(small).max()


def test_inserted_atoms_keep_their_columns():
    alloy = random_alloy(
        build_crystal("bcc", 3.0, elements="Fe", repeat=(12, 12, 12)),
        {"Fe": 0.5, "Cr": 0.5},
        seed=1,
    )
    n = len(alloy)
    alloy = alloy.with_columns(id=np.arange(1, n + 1), charge=np.arange(n) * 1.0)
    loop = insert_dislocation_loop(alloy, 1.5 * ONES, ONES, 10.0)
    added = loop.gather(np.arange(n, len(loop)))
    assert len(added) > 40
    source = alloy.gather(added["charge"].astype(int))
    assert added.table["element"].to_list() == source.table["element"].to_list()
    assert np.array_equal(loop["id"], np.arange(1, len(loop) + 1))
    # the copies are those next to the loop, moved by no more than the Burgers vector
    step = np.linalg.norm(added["positions"] - source["positions"], axis=1)
    assert step.max() < 1.05 * 1.5 * np.sqrt(3)


def test_warm_crystal(copper):
    """Atoms off their sites, as in a simulation, do not change what is built."""
    rng = np.random.default_rng(4)
    warm = copper.with_columns(
        positions=copper["positions"] + rng.normal(0, 0.08, (len(copper), 3))
    )
    for sign in (1, -1):
        b = sign * CU / 3 * ONES
        loop = insert_dislocation_loop(warm, b, ONES, 15.0)
        cold = insert_dislocation_loop(copper, b, ONES, 15.0)
        assert len(loop) - len(cold) == pytest.approx(0, abs=4)
        counts = DislocationAnalysis("fcc").compute(loop).counts()
        assert counts["hcp"] > 120


def test_loop_errors(iron):
    b = FE / 2 * ONES

    def fails(match, *arguments, system=iron, **options):
        with pytest.raises(InvalidParameter, match=match):
            insert_dislocation_loop(system, *arguments, **options)

    fails("burgers must be three", [1, 2], ONES, 10.0)
    fails("burgers must be three", "b", ONES, 10.0)
    fails("burgers must not be zero", [0, 0, 0], ONES, 10.0)
    fails("normal must not be zero", b, [0, 0, 0], 10.0)
    fails("poisson", b, ONES, 10.0, poisson=0.5)
    fails("radius or the corners", b, ONES)
    fails("radius must be positive", b, ONES, -1.0)
    fails("edge goes with sides", b, ONES, 10.0, edge=[1, -1, 0])
    fails("sides needs edge", b, ONES, 10.0, sides=6)
    fails("whole number from 3", b, ONES, 10.0, sides=2, edge=[1, -1, 0])
    fails("edge must lie", b, ONES, 10.0, sides=6, edge=[1, 0, 0])
    corners = np.array([[10.0, 10, 10], [20, 10, 10], [10, 20, 10]])
    fails("either corners", b, [0, 0, 1], 10.0, corners=corners)
    fails("own center", b, [0, 0, 1], corners=corners, center=[0, 0, 0])
    fails("at least three", b, [0, 0, 1], corners=corners[:2])
    fails("with the given normal", b, ONES, corners=corners)
    fails("larger than the periodic box", b, ONES, 40.0)
    fails("too small to contain", b, ONES, 0.3, center=[1.1, 0.5, 0.2])
    fails("on each other", [1.0, 0, 0], [0, 1, 0], 10.0)
    small = build_crystal("bcc", FE, elements="Fe")
    fails("too small for a loop", b, ONES, 1.0, system=small)
    double = System(np.repeat(iron["positions"], 2, axis=0), iron.box)
    fails("same position", b, ONES, 10.0, system=double)
    hollow = iron.filter(
        np.linalg.norm(iron["positions"] - iron.box.matrix.sum(axis=0) / 2, axis=1) > 20
    )
    fails("no crystal at the center", b, ONES, 10.0, system=hollow)


# ---------------------------------------------------------------- tetrahedra


@pytest.mark.parametrize("normal", [None, (1, -1, -1)])
def test_stacking_fault_tetrahedron(copper, normal):
    """Six stair-rods that meet in four corners, and faces of hcp, before and after a
    minimization."""
    size = 9
    built = insert_stacking_fault_tetrahedron(copper, size, normal=normal)
    assert len(copper) - len(built) == size * (size + 1) // 2
    assert closest(built) > 0.79 * CU / np.sqrt(2)
    relaxed = minimize(built, EAM.zhou(["Cu"]), max_force=0.02, max_steps=200).system
    edge = (size - 1) * CU / np.sqrt(2)
    for system in (built, relaxed):
        result = DislocationAnalysis("fcc").compute(system)
        assert [line.family for line in result.lines] == ["1/6<110>"] * 6
        assert len(result.junctions) == 4
        for line in result.lines:
            assert line.length == pytest.approx(edge, rel=0.12)
        center = copper.box.matrix.sum(axis=0) / 2
        assert np.linalg.norm(result.junctions.mean(axis=0) - center) < CU
        hcp = result.structure == result.names.index("hcp")
        # two planes along each face, without the atoms at the edges
        face = size * (size + 1) / 2
        assert 0.45 * 8 * face < hcp.sum() < 8 * face
    apex = np.array([0, 0, 1.0]) if normal is None else np.array(normal)
    up = (result.junctions - center) @ apex / np.linalg.norm(apex)
    if normal is not None:
        assert np.sort(up)[:3].std() < 0.5 and up.max() > 0.5 * edge


def test_tetrahedron_in_an_oriented_crystal():
    crystal = build_crystal(
        "fcc",
        CU,
        elements="Cu",
        orientation=[(1, -1, 0), (1, 1, -2), (1, 1, 1)],
        repeat=(12, 7, 6),
    )
    for z in (1, -1):
        built = insert_stacking_fault_tetrahedron(crystal, 7, normal=[0, 0, z])
        result = DislocationAnalysis("fcc").compute(built)
        assert [line.family for line in result.lines] == ["1/6<110>"] * 6
        heights = np.sort(z * result.junctions[:, 2])
        assert heights[2] - heights[0] < 1 and heights[3] - heights[2] > 10


def test_tetrahedron_errors(copper, iron):
    def fails(match, *arguments, **options):
        with pytest.raises(InvalidParameter, match=match):
            insert_stacking_fault_tetrahedron(*arguments, **options)

    fails("whole number from 2", copper, 1)
    fails("whole number from 2", copper, 5.0)
    fails("poisson", copper, 5, poisson=0.6)
    fails("<111> direction", copper, 5, normal=[0, 0, 1])
    fails("not fcc", iron, 5)
    fails("too small for a tetrahedron", build_crystal("fcc", CU), 2)
    fails("larger than the periodic box", copper, 29)
    finite = copper.with_box(Box(copper.box.matrix, pbc=False))
    fails("does not fit", finite, 32)


# ---------------------------------------------------------------- particles


def ball(crystal, radius):
    middle = crystal.box.matrix.sum(axis=0) / 2
    return crystal.filter(
        np.linalg.norm(crystal["positions"] - middle, axis=1) < radius
    )


@pytest.mark.parametrize("center", [None, (2.0, 50.0, 30.0)])
def test_particle(copper, center):
    """A turned particle of silver: both crystals are what they were, none of the
    copper is left inside, and the contacts are no closer than asked."""
    silver = build_crystal(
        "fcc",
        4.09,
        elements="Ag",
        orientation=[(1, 1, -2), (-1, 1, 0), (1, 1, 1)],
        repeat=(8, 14, 6),
    )
    particle = ball(silver, 14.0)
    both = insert_particle(copper, particle, center, min_distance=2.2)
    n = len(both) - len(particle)
    added = both.gather(np.arange(n, len(both)))
    assert set(added.table["element"]) == {"Ag"}
    step = added["positions"] - particle["positions"]
    assert np.allclose(step, step[0])
    middle = copper.box.matrix.sum(axis=0) / 2 if center is None else center
    assert np.allclose(added["positions"].mean(axis=0), middle)
    assert 2.2 <= closest(both) < 2.5
    rest = both.gather(np.arange(n))
    distance = np.linalg.norm(
        copper.box.minimum_image(rest["positions"] - middle), axis=1
    )
    assert 12 < distance.min() < 16.5
    away = np.linalg.norm(
        copper.box.minimum_image(copper["positions"] - middle), axis=1
    )
    assert (away > 17).sum() == (distance > 17).sum()
    structure = np.asarray(CommonNeighborAnalysis().compute(both).structure)
    assert (structure[:n][distance > 20] == 1).all()
    inner = np.linalg.norm(added["positions"] - middle, axis=1) < 10
    assert (structure[n:][inner] == 1).all()


def test_particle_with_holes(copper):
    """Diamond has room for other atoms between its own: none stays there, while a
    shell with a hollow keeps the crystal in it."""
    silicon = build_crystal("diamond", 5.43, elements="Si", repeat=(8, 8, 8))
    both = insert_particle(copper, ball(silicon, 14.0), min_distance=1.0)
    middle = copper.box.matrix.sum(axis=0) / 2
    copper_left = both.gather(np.arange(len(both) - len(ball(silicon, 14.0))))
    assert np.linalg.norm(copper_left["positions"] - middle, axis=1).min() > 11
    shell = ball(build_crystal("fcc", CU, elements="Ag", repeat=(12, 12, 12)), 19.0)
    away = np.linalg.norm(shell["positions"] - shell["positions"].mean(axis=0), axis=1)
    shell = shell.filter(away > 12)
    hollow = insert_particle(copper, shell, min_distance=1.0)
    left = hollow.gather(np.arange(len(hollow) - len(shell)))
    distance = np.linalg.norm(left["positions"] - middle, axis=1)
    assert (distance < 10).sum() > 300
    assert not ((distance > 13) & (distance < 17.5)).any()


def test_small_particles(copper):
    """One atom, a flat one and an empty matrix."""
    box = Box(50.0)
    one = System([[1.0, 2.0, 3.0]], box, elements=["Ag"])
    assert len(insert_particle(copper, one, [0.0, 0.0, 0.0])) == len(copper)
    octahedral = insert_particle(copper, one, [CU / 2, 0.0, 0.0], min_distance=1.5)
    assert len(octahedral) == len(copper) + 1
    flat = System(
        [[0.0, 0, 0], [2.5, 0, 0], [0, 2.5, 0], [2.5, 2.5, 0]], box, elements=["Ag"] * 4
    )
    assert len(insert_particle(copper, flat, min_distance=0.1)) >= len(copper)
    empty = copper.gather(np.zeros(0, dtype=int))
    assert len(insert_particle(empty, one)) == 1


def test_particle_errors(copper):
    particle = ball(copper, 10.0)
    with pytest.raises(InvalidParameter, match="System with atoms"):
        insert_particle(copper, copper.gather(np.zeros(0, dtype=int)))
    with pytest.raises(InvalidParameter, match="System with atoms"):
        insert_particle(copper, particle["positions"])
    with pytest.raises(InvalidParameter, match="must not be negative"):
        insert_particle(copper, particle, min_distance=-1.0)
    with pytest.raises(InvalidParameter, match="center must be three"):
        insert_particle(copper, particle, [1.0])
    with pytest.raises(InvalidParameter, match="larger than the periodic box"):
        insert_particle(ball(copper, 30.0).with_box(Box(15.0)), particle)


def test_kernel_checks():
    points = np.zeros((1, 3))
    good = (TRIANGLE, np.array([0, 3]), np.ones((1, 3)), np.zeros((1, 3)), 0.3)
    for bad in (
        (TRIANGLE, np.array([0, 2]), *good[2:]),
        (TRIANGLE, np.array([0, 1, 3]), np.ones((2, 3)), *good[3:]),
        (TRIANGLE, np.array([0, 3]), np.ones((2, 3)), *good[3:]),
    ):
        with pytest.raises(ValueError):
            _native.loop_displacements(points, *bad)
