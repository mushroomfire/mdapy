# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Wulff particles, nanowires and icosahedra against exact geometry."""

import numpy as np
import pytest

import mdapy as mp
from mdapy.build import (
    WulffShape,
    build_crystal,
    build_icosahedron,
    build_nanowire,
)
from mdapy.build._nanoparticle import _polyhedron
from mdapy.errors import InvalidParameter
from mdapy.neighbor import NeighborList

A = 3.615
# gamma_100 / gamma_111 of the regular truncated octahedron and cuboctahedron
TRUNCATED_OCTAHEDRON = {(1, 0, 0): 2 / 3**0.5, (1, 1, 1): 1.0}
CUBOCTAHEDRON = {(1, 0, 0): 3**0.5 / 2, (1, 1, 1): 1.0}


def fcc(**options):
    return build_crystal("fcc", A, elements="Cu", **options)


def hcp():
    return build_crystal("hcp", 3.2, elements="Mg")


def from_center(system):
    positions = system["positions"]
    return positions - 0.5 * (positions.max(axis=0) + positions.min(axis=0))


def coordination(system, cutoff):
    nl = NeighborList.build(system, cutoff=cutoff)
    return np.bincount(nl.i, minlength=len(system))


def test_cube_and_octahedron_are_exact():
    cube = WulffShape(fcc(), {(1, 0, 0): 2.0})
    assert len(cube.miller) == 6
    np.testing.assert_allclose(cube.area_fractions, 1 / 6)
    assert cube.mean_energy == pytest.approx(2.0)
    edge = (np.pi / 6) ** (1 / 3) * 10  # the cube of the volume of the sphere
    assert cube.surface_area(10.0) == pytest.approx(6 * edge**2)

    octahedron = WulffShape(fcc(), {(1, 1, 1): 1.0})
    assert len(octahedron.miller) == 8
    edge = (np.pi * 1000 / 6 * 3 / 2**0.5) ** (1 / 3)  # V = sqrt(2)/3 edge^3
    assert octahedron.surface_area(10.0) == pytest.approx(2 * 3**0.5 * edge**2)


def test_half_spaces_cube():
    normals = np.concatenate([np.eye(3), -np.eye(3)])
    volume, areas, radius = _polyhedron(normals, np.full(6, 2.0))
    assert volume == pytest.approx(64)
    np.testing.assert_allclose(areas, 16)
    assert radius == pytest.approx(2 * 3**0.5)


@pytest.mark.parametrize(
    "ratio, present",
    [
        (3**0.5 * 1.001, ["111"]),
        (3**0.5 * 0.999, ["100", "111"]),
        (1 / 3**0.5 * 1.001, ["100", "111"]),
        (1 / 3**0.5 * 0.999, ["100"]),
    ],
)
def test_facets_vanish_at_the_limits(ratio, present):
    shape = WulffShape(fcc(), {(1, 0, 0): ratio, (1, 1, 1): 1.0})
    names = {(1, 0, 0): "100", (1, 1, 1): "111"}
    assert [names[k] for k, f in shape.family_fractions.items() if f > 0] == present
    assert len(shape.miller) == 14


def test_area_fractions_of_truncated_octahedron():
    shape = WulffShape(fcc(), TRUNCATED_OCTAHEDRON)
    # 8 regular hexagons and 6 squares of the same edge
    hexagons, squares = 8 * 1.5 * 3**0.5, 6
    assert shape.family_fractions[1, 1, 1] == pytest.approx(
        hexagons / (hexagons + squares)
    )


@pytest.mark.parametrize(
    "energies, atoms, center",
    [
        (TRUNCATED_OCTAHEDRON, 38, (0.5, 0.5, 0.5)),
        (TRUNCATED_OCTAHEDRON, 201, None),
        (TRUNCATED_OCTAHEDRON, 586, (0.5, 0.5, 0.5)),
        (CUBOCTAHEDRON, 13, None),
        (CUBOCTAHEDRON, 55, None),
        (CUBOCTAHEDRON, 147, None),
    ],
)
def test_magic_numbers(energies, atoms, center):
    particle = WulffShape(fcc(), energies).particle(atoms=atoms, center=center)
    assert len(particle) == atoms
    # centrosymmetric
    positions = from_center(particle)
    inverted = {tuple(p) for p in np.round(-positions, 5) + 0.0}
    assert {tuple(p) for p in np.round(positions, 5) + 0.0} == inverted


@pytest.mark.parametrize(
    "energies, atoms, center, length, cutoff",
    [
        (TRUNCATED_OCTAHEDRON, 38, (0.5, 0.5, 0.5), 4, 1),
        (TRUNCATED_OCTAHEDRON, 201, None, 7, 2),
        (CUBOCTAHEDRON, 147, None, 7, 3),
    ],
)
def test_against_ase(energies, atoms, center, length, cutoff):
    cluster = pytest.importorskip("ase.cluster")
    expected = cluster.Octahedron("Cu", length, cutoff, latticeconstant=A).positions
    particle = WulffShape(fcc(), energies).particle(atoms=atoms, center=center)
    np.testing.assert_allclose(
        np.sort(np.linalg.norm(from_center(particle), axis=1)),
        np.sort(np.linalg.norm(expected - expected.mean(axis=0), axis=1)),
        atol=1e-8,
    )


def test_particle_by_number_and_diameter():
    shape = WulffShape(fcc(), CUBOCTAHEDRON)
    # nearest number the shape can have: 13 and 55 are shells around an atom
    numbers = {len(shape.particle(atoms=n)) for n in range(1, 60)}
    assert {1, 13, 55} <= numbers
    particle = shape.particle(diameter=40.0, vacuum=6.0)
    assert len(particle) == pytest.approx(np.pi * 40**3 / 6 / (A**3 / 4), rel=0.05)
    assert not particle.box.pbc.any()
    positions = particle["positions"]
    np.testing.assert_allclose(particle.box.lengths, np.ptp(positions, axis=0) + 6)
    np.testing.assert_allclose(positions.min(axis=0), 3)
    assert (np.diff(positions[:, 2]) > -1e-6).all()
    assert particle["element"].tolist() == ["Cu"] * len(particle)
    # every neighbor distance is that of the crystal
    assert coordination(particle, A / 2**0.5 * 1.01).max() == 12


def test_first_group_larger_than_the_number_wanted():
    # around an octahedral site the atoms of a cube come in whole groups
    shape = WulffShape(fcc(), {(1, 0, 0): 1.0})
    for atoms in range(1, 30):
        particle = shape.particle(atoms=atoms, center=(0.5, 0.5, 0.5))
        assert len(particle) in (6, 8, 14, 32, 38, 44, 56)


def test_least_surface_energy():
    energies = {(1, 0, 0): 1.1, (1, 1, 1): 1.0, (1, 1, 0): 1.25}
    shape = WulffShape(fcc(), energies)
    normals, gamma = shape._normals, shape.energies

    def cost(distances):
        volume, areas, _ = _polyhedron(normals, distances)
        return areas @ gamma / volume ** (2 / 3)

    rng = np.random.default_rng(3)
    best = cost(gamma)
    for spread in (0.01, 0.1, 0.5):
        for _ in range(20):
            moved = gamma * (1 + spread * rng.uniform(-1, 1, len(gamma)))
            assert cost(moved) > best


def test_energies_by_point_group():
    zincblende = build_crystal("zincblende", 5.65, elements=["Ga", "As"])
    # no inversion: (111) and (-1-1-1) are different planes of four each
    shape = WulffShape(zincblende, {(1, 1, 1): 1.0, (-1, -1, -1): 1.2})
    assert len(shape.miller) == 8
    assert np.sum(shape.energies == 1.0) == 4
    shape = WulffShape(fcc(), {(1, 1, 1): 1.0, (-1, -1, -1): 1.0, (2, 0, 0): 1.5})
    assert len(shape.miller) == 14
    assert shape.family_fractions[-1, -1, -1] == 0
    # the indices are those of the box vectors, even of a repeated cell
    assert len(WulffShape(fcc(repeat=(2, 1, 1)), {(2, 0, 0): 1.0}).miller) == 6


def test_hcp_particle():
    energies = {(0, 0, 0, 1): 1.0, (1, 0, -1, 0): 1.1, (1, 0, -1, 1): 1.15}
    shape = WulffShape(hcp(), energies)
    assert len(shape.miller) == 2 + 6 + 12
    assert sum(shape.family_fractions.values()) == pytest.approx(1)
    three = WulffShape(hcp(), {(0, 0, 1): 1.0, (1, 0, 0): 1.1, (1, 0, 1): 1.15})
    np.testing.assert_allclose(three.area_fractions, shape.area_fractions)
    particle = shape.particle(diameter=60.0)
    volume = 3**0.5 / 2 * 3.2**2 * 3.2 * (8 / 3) ** 0.5  # of a cell of 2 atoms
    assert len(particle) == pytest.approx(np.pi * 60**3 / 6 / (volume / 2), rel=0.02)


def test_columns_of_the_crystal_go_with_the_atoms():
    crystal = fcc().with_columns(charge=np.arange(4.0))
    particle = WulffShape(crystal, {(1, 0, 0): 1.0}).particle(diameter=12.0)
    assert set(particle["charge"]) == {0.0, 1.0, 2.0, 3.0}
    typed = mp.System(positions=np.zeros((1, 3)), box=mp.Box(3.0))
    assert len(WulffShape(typed, {(1, 0, 0): 1.0}).particle(atoms=27)) == 27


@pytest.mark.parametrize(
    "direction, period",
    [((0, 0, 1), A), ((1, 1, 0), A / 2**0.5), ((2, 2, 2), A * 3**0.5)],
)
def test_wire_is_periodic(direction, period):
    wire = build_nanowire(fcc(), direction, 24.0, vacuum=8.0)
    assert wire.box.pbc.tolist() == [False, False, True]
    assert wire.box.lengths[2] == pytest.approx(period)
    density = np.pi * 12**2 * period / (A**3 / 4)
    assert len(wire) == pytest.approx(density, rel=0.08)
    assert coordination_of_core(wire) == {12}
    positions = wire["positions"]
    assert positions[:, 2].min() >= 0 and positions[:, 2].max() < period


def coordination_of_core(wire):
    long = mp.transform.replicate(wire, (1, 1, 6))
    axis = long.box.lengths[:2] / 2
    core = np.linalg.norm(long["positions"][:, :2] - axis, axis=1) < 7
    return set(coordination(long, A / 2**0.5 * 1.01)[core].tolist())


def test_polygon_wire():
    square = build_nanowire(fcc(), (0, 0, 1), 20.0, sides=4)
    half = 20 * np.pi**0.5 / 4  # half the edge of a square of the circle's area
    assert np.abs(from_center(square)[:, :2]).max() <= half + 1e-8
    assert np.abs(from_center(square)[:, :2]).max() > half - A / 2
    assert coordination_of_core(square) == {12}
    # a hexagon with one side normal to x
    hexagon = build_nanowire(fcc(), (1, 1, 1), 30.0, sides=6)
    assert coordination_of_core(hexagon) == {12}


def test_wulff_wire():
    # along [001] only the {100} planes of the cube contain the axis
    wire = build_nanowire(fcc(), (0, 0, 1), 20.0, surface_energies={(1, 0, 0): 1.0})
    square = build_nanowire(fcc(), (0, 0, 1), 20.0, sides=4)
    np.testing.assert_allclose(wire["positions"], square["positions"])
    # along [110]: {111} and {100} planes, as the planes given contain it
    energies = {(1, 1, 1): 1.0, (1, 0, 0): 1.2}
    wire = build_nanowire(fcc(), (1, 1, 0), 24.0, surface_energies=energies)
    assert coordination_of_core(wire) == {12}
    wire = build_nanowire(
        hcp(), (0, 0, 0, 1), 20.0, surface_energies={(1, 0, -1, 0): 1.0}
    )
    assert wire.box.lengths[2] == pytest.approx(3.2 * (8 / 3) ** 0.5)
    # along a, the first box vector is the axis
    wire = build_nanowire(hcp(), (1, 0, 0), 20.0)
    assert wire.box.lengths[2] == pytest.approx(3.2)


@pytest.mark.parametrize("shells, atoms", [(1, 13), (2, 55), (3, 147), (4, 309)])
def test_icosahedron(shells, atoms):
    particle = build_icosahedron(shells, 2.5, element="Cu")
    assert len(particle) == atoms
    assert not particle.box.pbc.any()
    radius = np.linalg.norm(from_center(particle), axis=1)
    golden = (1 + 5**0.5) / 2
    vertex = 2.5 * (1 + golden**2) ** 0.5 / 2
    assert radius.max() == pytest.approx(shells * vertex)
    assert np.sum(radius > radius.max() - 1e-8) == 12
    # the shortest bonds are radial
    assert coordination(particle, vertex * 1.001)[0] == 12


def test_icosahedron_against_ase():
    cluster = pytest.importorskip("ase.cluster")
    expected = cluster.Icosahedron("Cu", 4, latticeconstant=A).positions
    golden = (1 + 5**0.5) / 2
    radial = A / 2**0.5  # ASE's distance between shells
    particle = build_icosahedron(3, radial * 2 / (1 + golden**2) ** 0.5)
    distances = [
        np.sort(np.linalg.norm(p[:, None] - p[None], axis=2), axis=None)
        for p in (particle["positions"], expected)
    ]
    np.testing.assert_allclose(*distances, atol=1e-8)


@pytest.mark.parametrize(
    "energies, message",
    [
        ({}, "dict"),
        ({(1, 0): 1.0}, "not a plane"),
        ({(0, 0, 0): 1.0}, "not a plane"),
        ({(1.5, 0, 0): 1.0}, "not a plane"),
        ({"abc": 1.0}, "not a plane"),
        ({(1, 0, 0): 0.0}, "positive"),
        ({(1, 0, 0): np.inf}, "positive"),
        ({(1, 0, 0): 1.0, (0, 1, 0): 2.0}, "another energy"),
    ],
)
def test_wrong_energies(energies, message):
    with pytest.raises(InvalidParameter, match=message):
        WulffShape(fcc(), energies)


def test_wrong_input():
    with pytest.raises(InvalidParameter, match="h \\+ k \\+ i"):
        WulffShape(hcp(), {(1, 1, 1, 0): 1.0})
    with pytest.raises(InvalidParameter, match="do not close"):
        WulffShape(hcp(), {(0, 0, 1): 1.0})
    open_box = fcc().with_box(mp.Box(A, pbc=(True, True, False)))
    with pytest.raises(InvalidParameter, match="periodic"):
        WulffShape(open_box, {(1, 0, 0): 1.0})
    shape = WulffShape(fcc(), {(1, 0, 0): 1.0})
    for options, message in [
        ({}, "either"),
        ({"diameter": 10, "atoms": 10}, "either"),
        ({"atoms": 2.5}, "atoms"),
        ({"atoms": 0}, "atoms"),
        ({"diameter": -1}, "diameter"),
        ({"diameter": 10, "vacuum": -1}, "vacuum"),
        ({"diameter": 10, "center": (0, 0)}, "center"),
        ({"diameter": 0.5, "center": (0.25, 0.25, 0.25)}, "no atom"),
    ]:
        with pytest.raises(InvalidParameter, match=message):
            shape.particle(**options)
    for arguments, options, message in [
        (((0, 0, 1), -1), {}, "diameter"),
        (((0, 0, 0), 10), {}, "zero"),
        (((0, 0, 1), 10), {"sides": 2}, "sides"),
        (((0, 0, 1), 10), {"sides": 4, "surface_energies": {(1, 0, 0): 1}}, "both"),
        (((0, 0, 1), 10), {"surface_energies": {(1, 1, 1): 1}}, "do not close"),
        (((0, 0, 1), 0.5), {"center": (0.25, 0.25, 0.25)}, "no atom"),
    ]:
        with pytest.raises(InvalidParameter, match=message):
            build_nanowire(fcc(), *arguments, **options)
    for arguments, options, message in [
        ((0, 2.5), {}, "shells"),
        ((1, 0), {}, "bond"),
        ((1, 2.5), {"element": "Qq"}, "element"),
    ]:
        with pytest.raises(InvalidParameter, match=message):
            build_icosahedron(*arguments, **options)
