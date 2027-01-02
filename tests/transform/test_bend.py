"""Bending and twisting: lengths on the neutral plane, strains linear in the
height or the radius, closed sheets against nanotubes, and inverses."""

import numpy as np
import polars as pl
import pytest

from mdapy import Box, System, Topology
from mdapy.build import build_nanotube
from mdapy.errors import InvalidParameter
from mdapy.transform import affine, bend, replicate, twist

BOND = 1.42


def honeycomb():
    """An orthogonal cell of a flat honeycomb, bonds along x."""
    h = np.sqrt(3) / 2 * BOND
    positions = [[0, 0, 0], [BOND, 0, 0], [1.5 * BOND, h, 0], [2.5 * BOND, h, 0]]
    box = Box(np.diag([3 * BOND, 2 * h, 10.0]))
    return System(np.array(positions, dtype=float), box, elements="C")


def block(pbc=(True, True, False), n=(40, 3, 5)):
    """A simple cubic block of spacing 1."""
    grid = np.stack(np.meshgrid(*map(np.arange, n), indexing="ij"), -1).reshape(-1, 3)
    box = Box(np.diag([float(n[0]), n[1], n[2]]), pbc=pbc)
    return System(grid.astype(float), box)


def distances(positions, axis, period):
    d = positions[:, None] - positions[None]
    d[..., axis] -= np.round(d[..., axis] / period) * period
    return np.sort(np.linalg.norm(d, axis=2), axis=None)


@pytest.mark.parametrize(
    "indices, along, axis, repeat",
    [((8, 8), "x", "y", (8, 2, 1)), ((12, 0), "y", "x", (2, 12, 1))],
)
def test_a_closed_sheet_is_the_nanotube(indices, along, axis, repeat):
    sheet = replicate(honeycomb(), repeat)
    rolled = bend(sheet, 360, along=along, axis=axis)
    tube = build_nanotube(*indices, repeat=2)
    k = "xyz".index(axis)
    period = tube.box.lengths[2]
    assert len(rolled) == len(tube)
    assert list(rolled.box.pbc) == [i == k for i in range(3)]
    np.testing.assert_allclose(rolled.box.lengths[k], period)
    np.testing.assert_allclose(
        distances(rolled["positions"], k, period),
        distances(tube["positions"], 2, period),
        atol=1e-9,
    )


@pytest.mark.parametrize("angle", [60.0, -130.0, 360.0])
def test_arc(angle):
    system = block()
    bent = bend(system, angle)
    old, new = system["positions"], bent["positions"]
    radius = 40 / np.radians(angle)
    middle, h0 = 20.0, 2.0  # the middle of the box and of the atoms
    r = radius - (old[:, 2] - h0)
    phi = (old[:, 0] - middle) / radius
    np.testing.assert_allclose(new[:, 0], middle + r * np.sin(phi), atol=1e-12)
    np.testing.assert_allclose(new[:, 2], h0 + radius - r * np.cos(phi), atol=1e-12)
    np.testing.assert_allclose(new[:, 1], old[:, 1])
    assert list(bent.box.pbc) == [False, True, False]
    assert bent.box.lengths[1] == 3
    fractional = bent.box.to_fractional(new)[:, [0, 2]]
    assert fractional.min() > 0 and fractional.max() < 1


def test_strain_is_linear_in_the_height():
    system = block(n=(400, 1, 5))
    bent = bend(system, 90)["positions"].reshape(400, 5, 3)
    radius = 400 / (np.pi / 2)
    # the spacing of neighbors along the arc of each layer, and across layers
    arc = np.linalg.norm(np.diff(bent, axis=0), axis=2)
    height = np.arange(5) - 2.0
    np.testing.assert_allclose(arc - 1, np.tile(-height / radius, (399, 1)), atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(np.diff(bent, axis=1), axis=2), 1)


def test_neutral_plane_and_other_directions():
    system = block(pbc=(False, False, False), n=(4, 20, 3))
    bent = bend(system, 45, along="y", axis=2, neutral=0.0, vacuum=4.0)
    radius = 20 / (np.pi / 4)
    old, new = system["positions"], bent["positions"]
    # the thickness direction is x: atoms at x = 0 keep their spacing
    center = np.array([radius, 10.0])
    r = np.linalg.norm(new[:, [0, 1]] - center, axis=1)
    np.testing.assert_allclose(r, radius - old[:, 0])
    np.testing.assert_allclose(new[:, 2], old[:, 2])
    assert not bent.box.pbc.any()
    np.testing.assert_allclose(bent.box.lengths[0], np.ptp(new[:, 0]) + 4)
    assert bent.box.lengths[2] == 3


def test_columns_follow():
    rng = np.random.default_rng(1)
    system = block()
    velocities = rng.normal(size=(len(system), 3))
    image = np.tile(np.array([1, 2, 3], np.int32), (len(system), 1))
    system = system.with_columns(
        velocities=velocities,
        magmoms=velocities,
        image=image,
        charge=0.5,
        molecule=np.arange(len(system)) // 2,
    ).with_topology(Topology(bonds=[[0, 1], [2, 3]]))
    bent = bend(system, 100, vectors=("velocities", "magmoms", "forces"))
    phi = (system["positions.x"] - 20) / (40 / np.radians(100))
    v = bent["velocities"]
    np.testing.assert_allclose(
        v[:, 0], np.cos(phi) * velocities[:, 0] - np.sin(phi) * velocities[:, 2]
    )
    np.testing.assert_allclose(
        v[:, 2], np.sin(phi) * velocities[:, 0] + np.cos(phi) * velocities[:, 2]
    )
    np.testing.assert_allclose(v[:, 1], velocities[:, 1])
    np.testing.assert_allclose(bent["magmoms"], v)
    assert (bent["image"] == [0, 2, 0]).all()
    for name in ("charge", "molecule"):
        np.testing.assert_array_equal(bent[name], system[name])
    assert len(bent.topology.bonds) == 2


@pytest.mark.parametrize("function", [bend, twist])
def test_order_of_the_atoms_does_not_matter(function):
    system = block()
    order = np.random.default_rng(0).permutation(len(system))
    a = function(system, 70)["positions"][order]
    b = function(system.gather(order), 70)["positions"]
    np.testing.assert_allclose(a, b, atol=1e-12)


def test_atoms_outside_a_periodic_box_are_wrapped():
    system = block()
    moved = system["positions"].copy()
    moved[::3, 0] += 40
    moved[1::3, 0] -= 40
    shifted = system.with_columns(positions=moved)
    for function in (bend, twist):
        a = function(system, 50)["positions"]
        b = function(shifted, 50, **({"axis": "x"} if function is twist else {}))
        if function is bend:
            np.testing.assert_allclose(a, b["positions"], atol=1e-12)
        else:
            assert b["positions.x"].max() < 40 and b["positions.x"].min() >= 0


def test_no_bend_no_twist():
    system = block()
    assert bend(system, 0) is system
    assert twist(system, 0) is system


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_twist(axis):
    system = block(pbc=(True, True, True), n=(7, 7, 7))
    angle = 35.0
    center = np.array([3.0, 3.0, 3.0])
    twisted = twist(system, angle, axis=axis, center=center)
    assert not twisted.box.pbc.any()
    assert np.array_equal(twisted.box.matrix, system.box.matrix)
    i, j = (axis + 1) % 3, (axis + 2) % 3
    old, new = system["positions"] - center, twisted["positions"] - center
    np.testing.assert_allclose(new[:, axis], old[:, axis])
    r = np.hypot(old[:, i], old[:, j])
    np.testing.assert_allclose(np.hypot(new[:, i], new[:, j]), r)
    turned = np.angle((new[:, i] + 1j * new[:, j]) * (old[:, i] - 1j * old[:, j]))
    off = r > 0
    np.testing.assert_allclose(
        turned[off], np.radians(angle) * system["positions"][off, axis] / 7, atol=1e-12
    )
    # the same rotation as affine's at one height
    layer = system["positions"][:, axis] == 6
    a = np.radians(angle * 6 / 7)
    matrix = np.eye(3)
    matrix[i, i] = matrix[j, j] = np.cos(a)
    matrix[j, i], matrix[i, j] = np.sin(a), -np.sin(a)
    rigid = affine(system, matrix, center - matrix @ center, box=False)
    np.testing.assert_allclose(
        twisted["positions"][layer], rigid["positions"][layer], atol=1e-12
    )
    back = twist(twisted, -angle, axis=axis, center=center)
    np.testing.assert_allclose(back["positions"], system["positions"], atol=1e-12)


def test_shear_strain():
    # two atoms a small height apart at the distance r from the axis
    box = Box([10.0, 10.0, 50.0], pbc=False)
    pair = System(np.array([[7.0, 5.0, 10.0], [7.0, 5.0, 10.001]]), box)
    new = twist(pair, 90, center=(5, 5, 0))["positions"]
    d = new[1] - new[0]
    np.testing.assert_allclose(
        np.hypot(d[0], d[1]) / d[2], np.pi / 2 * 2 / 50, rtol=1e-6
    )


def test_twist_of_a_nanotube():
    tube = build_nanotube(6, 6, repeat=6)
    velocities = tube["positions"] * [1, 1, 0]  # radial
    tube = tube.with_columns(
        velocities=velocities, image=np.ones((len(tube), 3), np.int32)
    )
    # the default axis is the middle of the atoms, here that of the tube
    twisted = twist(tube, 40)
    assert (twisted["image"] == 0).all()
    np.testing.assert_allclose(
        twisted["velocities"], twisted["positions"] * [1, 1, 0], atol=1e-10
    )
    full = twist(tube, -720)
    assert list(full.box.pbc) == [False, False, True]
    assert (full["image"] == [0, 0, 1]).all()


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"angle": 361}, "from -360"),
        ({"angle": np.nan}, "finite"),
        ({"angle": "a"}, "finite"),
        ({"angle": 10, "along": "w"}, "along must be"),
        ({"angle": 10, "axis": 1.0}, "axis must be"),
        ({"angle": 10, "axis": "x"}, "another direction"),
        ({"angle": 10, "vacuum": 0}, "vacuum"),
        ({"angle": 360, "neutral": -20}, "radius of curvature"),
    ],
)
def test_bend_errors(kwargs, message):
    with pytest.raises(InvalidParameter, match=message):
        bend(block(), **kwargs)


def test_thick_and_open_systems():
    with pytest.raises(InvalidParameter, match="radius of curvature"):
        bend(block(n=(6, 2, 5)), 360)
    open_block = block(pbc=(False, False, False))
    bend(open_block, 360)  # the ends stay one spacing apart
    longer = open_block.with_box(Box(np.diag([39.0, 3, 5]), pbc=False))
    with pytest.raises(InvalidParameter, match="would meet"):
        bend(longer, 360)
    empty = block().gather(np.array([], dtype=int))
    for function in (bend, twist):
        with pytest.raises(InvalidParameter, match="no atoms"):
            function(empty, 10)


def test_boxes_and_vectors_refused():
    system = block()
    sheared = affine(system, [[1, 0.3, 0], [0, 1, 0], [0, 0, 1]])
    for function in (bend, twist):
        with pytest.raises(InvalidParameter, match="box vector"):
            function(sheared, 10, **({"axis": "y"} if function is twist else {}))
        bad = system.with_columns(velocities_x=pl.Series(np.zeros(len(system))))
        with pytest.raises(InvalidParameter, match="not a vector"):
            function(bad, 10, vectors=("velocities_x",))
    # a twist only needs the axis normal to the other two
    hexagonal = System(system["positions"], Box([[40, 0, 0], [1.5, 3, 0], [0, 0, 5]]))
    twist(hexagonal, 10)
    with pytest.raises(InvalidParameter, match="center"):
        twist(system, 10, center=(1, 2))
