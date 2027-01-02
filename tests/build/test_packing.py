# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Packed molecules: no overlaps by brute force, rigid molecules, exact numbers,
regions in plain NumPy, and the penalty against finite differences."""

import itertools

import numpy as np
import polars as pl
import pytest
from mdapy._core import build as _native

import mdapy as mp
from mdapy.build import (
    MOLECULES,
    Block,
    Cylinder,
    Sphere,
    add_vacuum,
    build_crystal,
    build_molecule,
    pack_molecules,
    random_rotations,
)
from mdapy.errors import InvalidParameter
from mdapy.io import read, write
from mdapy.neighbor import NeighborList

TRICLINIC = [[20.0, 0.0, 0.0], [7.0, 18.0, 0.0], [-5.0, 6.0, 19.0]]
TILTED = [[17.0, 3.0, -2.0], [4.0, 19.0, 5.0], [-5.0, 2.0, 18.0]]
AVOGADRO = 6.02214076e23


def nearest(system, first=0):
    """The smallest distance between atoms of different molecules, or a molecule and its
    own image, one of them from index first on, over all images in reach."""
    r, matrix = system["positions"], system.box.matrix
    owner = np.array(system["molecule"])
    owner[:first] = 0
    images = [range(-2, 3) if periodic else (0,) for periodic in system.box.pbc]
    # whole molecules, so that a molecule and its image can be told apart
    r = r + system["image"] @ matrix
    fractional = r @ system.box.inverse
    center = np.zeros((owner.max() + 1, 3))
    np.add.at(center, owner, fractional)
    center /= np.maximum(np.bincount(owner), 1)[:, None]
    center[0] = 0.0
    r = r - np.where(system.box.pbc, np.floor(center), 0.0)[owner] @ matrix
    least = np.inf
    for shift in itertools.product(*images):
        d = np.linalg.norm(r[None, first:] + shift @ matrix - r[:, None], axis=2)
        if shift == (0, 0, 0):
            d[owner[:, None] == owner[None, first:]] = np.inf
        least = min(least, d.min())
    return least


def whole(system, first=0):
    """(M, A, 3) the positions of packed molecules of one kind, each in one piece."""
    r = system["positions"] + system["image"] @ system.box.matrix
    molecule = system["molecule"][first:]
    return r[first:].reshape(len(np.unique(molecule)), -1, 3)


def rotation(reference, moved):
    """The matrix that best takes the centered reference to moved, and its error."""
    a = reference - reference.mean(axis=0)
    b = moved - moved.mean(axis=0)
    u, _, vt = np.linalg.svd(a.T @ b)
    flip = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    turn = u @ flip @ vt
    return turn, np.abs(a @ turn - b).max()


# ---------------------------------------------------------------------------
# molecules

GEOMETRY = {  # bond lengths in Å and angles in degrees of the sources
    "water": ({"HO": 0.9578}, {"HOH": 104.478}),
    "SPC/E": ({"HO": 1.0}, {"HOH": 109.4712}),
    "TIP3P": ({"HO": 0.9572}, {"HOH": 104.52}),
    "methanol": ({"CO": 1.427, "CH": 1.096, "HO": 0.956}, {"COH": 108.87}),
    "ethanol": ({"CC": 1.512, "CO": 1.431, "HO": 0.971}, {"CCO": 107.8, "COH": 105.4}),
    "methane": ({"CH": 1.087}, {"HCH": 109.4712}),
    "ammonia": ({"HN": 1.0124}, {"HNH": 106.67}),
    "carbon dioxide": ({"CO": 1.162}, {"OCO": 180.0}),
    "nitrogen": ({"NN": 1.098}, {}),
    "oxygen": ({"OO": 1.208}, {}),
    "benzene": ({"CC": 1.397, "CH": 1.084}, {"CCC": 120.0, "CCH": 120.0}),
}


@pytest.mark.parametrize("name", MOLECULES)
def test_geometry_of_the_molecules(name):
    molecule = build_molecule(name)
    r, element = molecule["positions"], molecule.table["element"].to_list()
    lengths, angles = GEOMETRY[name]
    bonds = molecule.topology.bonds
    seen = {}
    for (i, j), kind in zip(bonds["atoms"].to_numpy(), bonds["type"]):
        pair = "".join(sorted(element[i] + element[j]))
        seen.setdefault(pair, set()).add(kind)
        if pair in lengths:
            assert np.linalg.norm(r[i] - r[j]) == pytest.approx(lengths[pair], abs=3e-4)
    assert set(lengths) <= set(seen)
    assert sorted(k for kinds in seen.values() for k in kinds) == list(
        range(1, len(seen) + 1)
    )
    # bonded as the covalent radii say, and every angle between two bonds
    near = NeighborList.build(molecule, 1.7)
    bonded = {
        frozenset((int(i), int(j)))
        for i, j, d in zip(near.i, near.j, near.distances)
        if d < 1.25 or "H" not in (element[i], element[j])
    }
    assert bonded == {frozenset(pair) for pair in bonds["atoms"].to_list()}
    degree = np.bincount(bonds["atoms"].to_numpy().ravel())
    assert len(molecule.topology.angles) == (degree * (degree - 1) // 2).sum()
    for i, j, k in molecule.topology.angles["atoms"].to_numpy():
        u, v = r[i] - r[j], r[k] - r[j]
        cosine = u @ v / np.linalg.norm(u) / np.linalg.norm(v)
        names = (
            element[i] + element[j] + element[k],
            element[k] + element[j] + element[i],
        )
        expected = angles.get(names[0], angles.get(names[1]))
        if expected is not None:
            angle = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
            assert angle == pytest.approx(expected, abs=0.06)
    assert molecule["molecule"].tolist() == [1] * len(molecule)
    if "charge" in molecule.table.columns:
        assert molecule["charge"].sum() == pytest.approx(0.0, abs=1e-12)


def test_an_unknown_molecule():
    with pytest.raises(
        InvalidParameter, match="unknown molecule 'beer'; choose from wat"
    ):
        build_molecule("beer")


# ---------------------------------------------------------------------------
# packing


@pytest.mark.parametrize(
    "box",
    [
        mp.Box(20.0),
        mp.Box(TRICLINIC),
        mp.Box(TILTED, origin=[3.0, -8.0, 1.0]),
        mp.Box(TRICLINIC, pbc=(True, False, True)),
        mp.Box([20.0, 18.0, 22.0], origin=[-4.0, 2.0, 7.0], pbc=False),
    ],
    ids=["cubic", "triclinic", "general", "slab", "open"],
)
def test_no_overlaps(box):
    system = pack_molecules(box, "water", density=1.0, seed=3)
    expected = round(box.volume * 1e-24 * AVOGADRO / (15.999 + 2 * 1.008))
    assert len(system) == 3 * expected
    assert nearest(system) >= 2.0
    assert (
        system["molecule"].tolist() == np.repeat(np.arange(1, expected + 1), 3).tolist()
    )
    fractional = box.to_fractional(system["positions"])
    assert fractional.min() >= -1e-12 and fractional.max() <= 1 + 1e-12
    assert (system["image"][:, ~box.pbc] == 0).all()


@pytest.mark.parametrize("name", ["water", "ethanol", "benzene"])
def test_molecules_stay_rigid(name):
    reference = build_molecule(name)["positions"]
    system = pack_molecules(mp.Box(TRICLINIC), name, 30, seed=1)
    for molecule in whole(system):
        assert rotation(reference, molecule)[1] < 1e-10


def test_a_chiral_molecule_keeps_its_hand():
    reference = np.array([[0.0, 0, 0], [1.1, 0, 0], [0, 1.4, 0], [0, 0, 1.8]])
    system = pack_molecules(
        mp.Box(18.0), mp.System(reference, mp.Box(9.0), elements="C"), 60, seed=1
    )
    r = whole(system)
    hand = np.einsum(
        "mi,mi->m", np.cross(r[:, 1] - r[:, 0], r[:, 2] - r[:, 0]), r[:, 3] - r[:, 0]
    )
    np.testing.assert_allclose(hand, 1.1 * 1.4 * 1.8, rtol=1e-10)


def test_a_molecule_longer_than_the_box_meets_its_own_image():
    rod = mp.System(1.5 * np.arange(8)[:, None] * [[1.0, 0, 0]], elements="C")
    system = pack_molecules(mp.Box([9.0, 9.0, 9.0]), rod, 2, seed=2)
    assert nearest(system) >= 2.0
    assert rotation(rod["positions"], whole(system)[0])[1] < 1e-10


def test_orientations_are_isotropic():
    system = pack_molecules(mp.Box(50.0), "ethanol", 1000, seed=5)
    reference = build_molecule("ethanol")["positions"]
    turns = np.array([rotation(reference, m)[0] for m in whole(system)])
    # the elements of a random rotation have mean 0 and variance 1/3
    assert np.abs(turns.mean(axis=0)).max() < 5 * np.sqrt(1 / 3 / 1000)
    assert np.abs((turns**2).mean(axis=0) - 1 / 3).max() < 5 * np.sqrt(4 / 45 / 1000)


def test_molecules_are_spread_evenly_without_a_lattice():
    system = pack_molecules(mp.Box(50.0), "water", 4096, seed=5)
    oxygen = system["positions"][::3] / 50.0
    waves = np.arange(1, 40)
    factor = (
        np.abs(np.exp(2j * np.pi * oxygen[:, :, None] * waves).sum(axis=0)) ** 2 / 4096
    )
    # a random number has the distribution exp(-S / mean); the grids of the starts
    # have 8 and 16 cells along the box
    assert factor[:, [7, 15]].max() < 10
    # the density is even at long waves, where independent points have 1
    assert factor[:, :3].mean() < 0.5


def test_seeds_and_threads():
    def positions(seed, threads=2):
        with mp.num_threads(threads):
            return pack_molecules(mp.Box(TRICLINIC), "water", 240, seed=seed)[
                "positions"
            ]

    first = positions(1)
    np.testing.assert_array_equal(first, positions(1))
    np.testing.assert_array_equal(first, positions(1, threads=1))
    np.testing.assert_array_equal(first, positions(1, threads=5))
    np.testing.assert_array_equal(first, positions(np.random.default_rng(1)))
    assert np.abs(first - positions(2)).max() > 0.1


def test_a_dense_packing_moves_stuck_molecules():
    # close to what fits: a minimization from the start alone ends stuck
    box, n = mp.Box(24.25), 1000
    seen = []
    system = pack_molecules(
        box, "water", n, seed=3, progress=lambda done, total: seen.append((done, total))
    )
    assert nearest(system) >= 2.0
    assert seen[-1] == (n, n)
    assert len(seen) > 400 and all(total == n for _, total in seen)


# ---------------------------------------------------------------------------
# regions


def test_sphere_across_the_boundary():
    box = mp.Box(TRICLINIC)
    center = np.array([1.0, 2.0, 0.5])
    system = pack_molecules(
        box, "water", density=1.0, region=Sphere(center, 7.0), seed=1
    )
    d = np.linalg.norm(box.minimum_image(system["positions"] - center), axis=1)
    assert d.max() <= 7.0 + 1e-12
    grams = len(system) / 3 * 18.015 / AVOGADRO
    assert grams / (4 / 3 * np.pi * 7.0**3 * 1e-24) == pytest.approx(1.0, abs=0.02)
    assert nearest(system) >= 2.0


@pytest.mark.parametrize("matrix", [20.0, TILTED])
def test_outside_a_sphere(matrix):
    box = mp.Box(matrix)
    region = Sphere([0.0, 0.0, 0.0], 6.0, outside=True)
    system = pack_molecules(box, "water", density=1.0, region=region, seed=1)
    d = [
        np.linalg.norm(system["positions"] - np.array(shift) @ box.matrix, axis=1)
        for shift in itertools.product(range(-2, 3), repeat=3)
    ]
    assert np.min(d) >= 6.0 - 1e-12
    volume = box.volume - 4 / 3 * np.pi * 6.0**3
    assert len(system) / 3 == pytest.approx(volume * 0.0334277, rel=0.005)


@pytest.mark.parametrize("outside", [False, True])
@pytest.mark.parametrize("axis", ["x", 1, "z"])
def test_cylinder(axis, outside):
    box = mp.Box(TILTED, origin=[1.0, 2.0, 3.0])
    k = axis if isinstance(axis, int) else "xyz".index(axis)
    center = np.array([2.0, 3.0, 4.0])
    region = Cylinder(center, 5.0, axis, outside=outside)
    system = pack_molecules(box, "water", density=0.9, region=region, seed=1)
    along = box.matrix[k] / np.linalg.norm(box.matrix[k])
    least = np.full(len(system), np.inf)
    for shift in itertools.product(range(-2, 3), repeat=3):
        d = system["positions"] - center + np.array(shift) @ box.matrix
        across = d - np.outer(d @ along, along)
        least = np.minimum(least, np.linalg.norm(across, axis=1))
    if outside:
        assert least.min() >= 5.0 - 1e-12
    else:
        assert least.max() <= 5.0 + 1e-12
    volume = np.pi * 25.0 * np.linalg.norm(box.matrix[k])
    volume = box.volume - volume if outside else volume
    assert len(system) / 3 == pytest.approx(0.9 * volume * 0.0334277, rel=0.01)


def test_block():
    box = mp.Box([20.0, 22.0, 30.0], origin=[0.0, 0.0, -5.0])
    region = Block(x=(3, 15), z=(None, 12.5))
    system = pack_molecules(box, "water", density=1.0, region=region, seed=1)
    x, _, z = system["positions"].T
    assert x.min() >= 3 - 1e-12 and x.max() <= 15 + 1e-12 and z.max() <= 12.5 + 1e-12
    assert len(system) / 3 == pytest.approx(12 * 22 * 17.5 * 0.0334277, abs=1)
    assert region == Block(x=(3.0, 15.0), z=(None, 12.5))
    # across the boundary, and what is left
    across = Block(x=(15, 25))
    system = pack_molecules(box, "water", density=1.0, region=across, seed=1)
    x = system["positions.x"]
    assert ((x >= 15 - 1e-12) | (x <= 5 + 1e-12)).all()
    rest = Block(x=(15, 25), z=(0, 10), outside=True)
    system = pack_molecules(box, "water", density=1.0, region=rest, seed=1)
    x, _, z = system["positions"].T
    inside = ((x > 15 + 1e-9) | (x < 5 - 1e-9)) & (z > 1e-9) & (z < 10 - 1e-9)
    assert not inside.any() and nearest(system) >= 2.0
    assert len(system) / 3 == pytest.approx(
        (box.volume - 10 * 22 * 10) * 0.0334277, rel=0.005
    )


def test_block_in_a_triclinic_box():
    box = mp.Box(TRICLINIC)
    region = Block(y=(4, 11))
    system = pack_molecules(box, "water", density=1.0, region=region, seed=1)
    normal = np.cross(box.matrix[2], box.matrix[0])
    normal /= np.linalg.norm(normal)
    s = (system["positions"] + system["image"] @ box.matrix) @ normal
    s -= np.floor((s - 4) / box.thickness[1]) * box.thickness[1]
    assert s.max() <= 11 + 1e-9
    assert len(system) / 3 == pytest.approx(
        7 / box.thickness[1] * box.volume * 0.0334277, abs=1
    )


def test_one_region_after_another():
    box = mp.Box([18.0, 18.0, 30.0])
    water = pack_molecules(box, "water", density=1.0, region=Block(z=(0, 15)), seed=1)
    both = pack_molecules(
        water, "benzene", density=0.8, region=Block(z=(15, 30)), seed=1
    )
    n = len(water)
    assert both["positions.z"][:n].max() <= 15 and both["positions.z"][n:].min() >= 15
    assert nearest(both) >= 2.0
    assert both["molecule"][n] == water["molecule"].max() + 1


# ---------------------------------------------------------------------------
# around other atoms


def test_fixed_atoms_stay():
    slab = add_vacuum(build_crystal("fcc", 3.92, elements="Pt", repeat=(4, 4, 3)), 15.0)
    slab = slab.with_columns(positions=slab["positions"] + [0, 0, 20.0]).with_info(a=1)
    system = pack_molecules(slab, "SPC/E", density=1.0, seed=1)
    n = len(slab)
    assert system.box == slab.box and system.info["a"] == 1
    np.testing.assert_array_equal(system["positions"][:n], slab["positions"])
    assert system.table["element"][:n].to_list() == ["Pt"] * n
    assert system["molecule"][:n].tolist() == [0] * n
    assert system["charge"][:n].tolist() == [0.0] * n
    assert system["charge"].sum() == pytest.approx(0.0, abs=1e-9)
    assert nearest(system, n) >= 2.0
    # the free volume: what is farther than the tolerance from every platinum atom
    points = slab.box.to_cartesian(np.random.default_rng(1).random((200_000, 3)))
    close = np.zeros(len(points), dtype=bool)
    for atom in slab["positions"]:
        d = slab.box.minimum_image(points - atom)
        close |= (d**2).sum(axis=1) < 4.0
    volume = slab.box.volume * (1 - close.mean())
    assert (len(system) - n) / 3 == pytest.approx(volume * 0.0334277, rel=0.01)


def test_a_solute_keeps_its_topology_and_types():
    solute = build_molecule("ethanol").with_columns(charge=np.full(9, 0.1))
    solute = solute.with_box(mp.Box(20.0))
    system = pack_molecules(solute, ["SPC/E", "methanol"], [100, 20], seed=1)
    bonds = system.topology.bonds
    types = bonds["type"].to_numpy()
    atoms = bonds["atoms"].to_numpy()
    first = solute.topology.bonds
    assert bonds[: len(first)].equals(first)  # C-C, C-O, O-H, C-H of ethanol
    assert set(types[len(first) : len(first) + 200]) == {5}
    assert set(types[len(first) + 200 :]) == {6, 7, 8}
    assert system.topology.angles["type"].max() == 5 + 1 + 3
    assert (system["molecule"][atoms[:, 0]] == system["molecule"][atoms[:, 1]]).all()
    assert system["molecule"].max() == 121
    r = system["positions"]
    lengths = system.box.minimum_image(r[atoms[:, 1]] - r[atoms[:, 0]])
    assert np.linalg.norm(lengths, axis=1).max() < 1.6
    assert "type" not in system.table.columns


def test_types_of_atoms_are_numbered_on():
    typed = build_molecule("SPC/E").with_columns(type=[1, 2, 2])
    system = pack_molecules(mp.Box(15.0), [typed, "methanol", typed], [3, 2, 1], seed=1)
    assert system["type"].tolist() == [1, 2, 2] * 3 + [3, 4, 5, 5, 5, 5] * 2 + [6, 7, 7]
    # platinum has type 1, and an atom without an element a type of its own
    slab = build_crystal("fcc", 3.92, elements="Pt", repeat=(1, 1, 1))
    slab = slab.with_columns(type=np.ones(4, dtype=int)).with_box(mp.Box(15.0))
    system = pack_molecules(slab, [mp.System(np.zeros((1, 3))), typed], [1, 1], seed=1)
    assert system["type"].tolist() == [1] * 4 + [2, 3, 4, 4]


def test_columns_of_a_system_as_molecule():
    molecule = build_molecule("water")
    n = len(molecule)
    r = molecule["positions"]
    box = mp.Box(6.0)
    wrapped, image = box.wrap(r)
    assert (image != 0).any()
    molecule = molecule.with_box(box).with_columns(
        positions=wrapped,
        image=image,
        mass=[18.0, 2.0, 2.0],
        tag=["a", "b", "c"],
        velocities=np.ones((n, 3)),
        id=np.arange(1, 4),
    )
    system = pack_molecules(mp.Box(12.0), molecule, density=1.0, seed=1)
    assert system.table["tag"].to_list() == ["a", "b", "c"] * (len(system) // 3)
    assert {"velocities", "id"}.isdisjoint(system.table.columns)
    # heavy water, by the masses of its column
    assert len(system) // 3 == round(12.0**3 * 1e-24 * AVOGADRO / 22.0)
    assert rotation(r, whole(system)[0])[1] < 1e-10
    with pytest.raises(InvalidParameter, match="the box cuts a bond"):
        pack_molecules(mp.Box(12.0), molecule.drop("image"), 1)


@pytest.mark.parametrize("fractions", [[3, 1], [0.123, 0.877]])
def test_mixtures_by_density(fractions):
    box = mp.Box(24.0)
    system = pack_molecules(
        box, ["water", "ethanol"], density=0.9, fractions=fractions, seed=1
    )
    water = (system["molecule"] <= 10**9) & (
        np.repeat(
            np.bincount(system["molecule"])[1:], np.bincount(system["molecule"])[1:]
        )
        == 3
    )
    waters, ethanols = water.sum() / 3, (~water).sum() / 9
    share = fractions[0] / sum(fractions)
    assert waters == pytest.approx(share * (waters + ethanols), abs=0.5)
    grams = (waters * 18.015 + ethanols * 46.069) / AVOGADRO
    assert abs(grams - 0.9 * box.volume * 1e-24) < 46.1 / AVOGADRO
    assert nearest(system) >= 2.0


def test_single_atoms():
    sodium = mp.System(np.zeros((1, 3)), elements="Na").with_columns(charge=[1.0])
    system = pack_molecules(mp.Box(15.0), ["SPC/E", sodium], [80, 5], seed=1)
    assert system.table["element"].to_list()[-5:] == ["Na"] * 5
    assert system["charge"].sum() == pytest.approx(5.0)
    assert nearest(system) >= 2.0


@pytest.mark.parametrize("matrix", [20.0, TRICLINIC])
def test_lammps_data_round_trip(tmp_path, matrix):
    system = pack_molecules(mp.Box(matrix), ["SPC/E", "methanol"], [60, 20], seed=1)
    write(tmp_path / "liquid.data", system)
    assert "Atoms # full" in (tmp_path / "liquid.data").read_text()
    back = read(tmp_path / "liquid.data")
    np.testing.assert_allclose(back["positions"], system["positions"], atol=1e-9)
    for name in ("molecule", "charge", "image"):
        np.testing.assert_allclose(back[name], system[name])
    assert back.table["element"].to_list() == system.table["element"].to_list()
    for name, terms in system.topology.tables().items():
        assert back.topology.tables()[name].select("atoms", "type").equals(terms)


# ---------------------------------------------------------------------------
# the penalty


REGIONS = {
    "whole": None,
    "sphere": Sphere([9.0, 9.0, 9.0], 5.0),
    "bubble": Sphere([1.0, 2.0, 1.0], 7.0, outside=True),
    "cylinder": Cylinder([9.0, 9.0, 9.0], 4.0, "x"),
    "around": Cylinder([1.0, 1.0, 1.0], 7.0, "y", outside=True),
    "block": Block(x=(5, 12), z=(4, None)),
    "without": Block(x=(5, 12), y=(3, 9), z=(4, 12), outside=True),
}


@pytest.mark.parametrize("name", REGIONS)
@pytest.mark.parametrize("pbc", [True, (True, False, True)])
def test_gradient_of_the_penalty(name, pbc):
    from mdapy.build._packing import _Room

    box = mp.Box(TILTED, pbc=pbc)
    rng = np.random.default_rng(4)
    fixed = box.to_cartesian(rng.random((30, 3)))
    space = _Room(box, REGIONS[name], fixed, 2.0).space
    molecule = build_molecule("methanol")["positions"]
    molecule = molecule - molecule.mean(axis=0)
    count = 60
    local = np.concatenate([np.tile(molecule, (count, 1)), np.zeros((1, 3))])
    offsets = np.append(6 * np.arange(count + 1), 6 * count + 1)
    centers = box.to_cartesian(rng.random((count + 1, 3)) * 1.2 - 0.1)
    turns = rng.normal(size=(count + 1, 4))
    turns /= np.linalg.norm(turns, axis=1, keepdims=True)

    def penalty(centers, turns):
        return _native.packing_penalty(
            offsets, local, centers, turns, fixed, space, 2.0
        )

    value, gradient = penalty(centers, turns)
    assert value > 1.0
    np.testing.assert_allclose(gradient[-1, 3:], 0.0)  # a single atom does not turn
    step = 1e-5
    for m in (0, 7, 31, count):
        for k in range(6):
            ends = []
            for sign in (1, -1):
                c, q = centers.copy(), turns.copy()
                if k < 3:
                    c[m, k] += sign * step
                else:  # a small rotation after the present one
                    w, v = q[m, 0], q[m, 1:]
                    half = np.zeros(3)
                    half[k - 3] = np.sin(sign * step / 2)
                    cosine = np.cos(step / 2)
                    q[m, 0] = cosine * w - half @ v
                    q[m, 1:] = cosine * v + w * half + np.cross(half, v)
                ends.append(penalty(c, q)[0])
            assert (ends[0] - ends[1]) / (2 * step) == pytest.approx(
                gradient[m, k], abs=2e-6, rel=1e-6
            )


def test_the_penalty_in_plain_numpy():
    box = mp.Box(mp.Box(14.0).matrix, pbc=(True, True, False))
    rng = np.random.default_rng(1)
    local = np.array([[0.5, 0.0, 0.0], [-0.5, 0.0, 0.0]])
    centers, count = rng.random((40, 3)) * 14.0, 40
    turns = rng.normal(size=(count, 4))
    turns /= np.linalg.norm(turns, axis=1, keepdims=True)
    space = _native.packing_space(
        box.matrix, box.origin, box.pbc, 0, False, np.zeros(3), np.zeros(3), 2, 0.0
    )
    value, _ = _native.packing_penalty(
        2 * np.arange(count + 1), np.tile(local, (count, 1)), centers, turns,
        np.zeros((0, 3)), space, 2.0,
    )  # fmt: skip
    w, x, y, z = turns.T
    first = np.stack(
        [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], axis=1
    )
    r = (centers[:, None] + local[:, :1] * first[:, None]).reshape(-1, 3)
    d = r[:, None] - r[None]
    d[..., :2] -= 14.0 * np.rint(d[..., :2] / 14.0)
    d = np.linalg.norm(d, axis=2)
    owner = np.arange(2 * count) // 2
    d[owner[:, None] == owner] = np.inf
    expected = 0.25 * (np.maximum(0, 2.04 - d) ** 2).sum()
    beyond = np.maximum(0, 0.04 - r[:, 2]) + np.maximum(0, r[:, 2] - 13.96)
    assert value == pytest.approx(expected + 0.5 * (beyond**2).sum(), rel=1e-12)


# ---------------------------------------------------------------------------
# errors


def test_too_many_molecules():
    box = mp.Box(15.0)
    with pytest.raises(
        InvalidParameter, match=r"for only \d+ of the 300 molecules"
    ) as e:
        pack_molecules(box, "water", 300, seed=1)
    fitted = int(str(e.value).split()[5])
    assert 200 < fitted < 300
    assert nearest(pack_molecules(box, "water", fitted - 10, seed=1)) >= 2.0
    with pytest.raises(
        InvalidParameter, match="1000000000 molecules cannot fit: .* atoms"
    ):
        pack_molecules(box, "water", 10**9)


def test_a_molecule_larger_than_the_region():
    with pytest.raises(InvalidParameter, match="only 0 of the 3 molecules"):
        pack_molecules(
            mp.Box(15.0), "benzene", 3, region=Sphere([7, 7, 7], 2.0), seed=1
        )


def test_no_free_volume():
    full = build_crystal("fcc", 3.6, elements="Cu", repeat=(3, 3, 3))
    with pytest.raises(InvalidParameter, match="no room for the molecules"):
        pack_molecules(full, "water", 1)
    with pytest.raises(InvalidParameter, match="0 molecules, too few"):
        pack_molecules(full, "water", density=1.0)


WATER = {"into": mp.Box(20.0), "molecules": "water", "counts": 5}


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"counts": None}, "either counts or density"),
        ({"density": 1.0}, "either counts or density"),
        ({"fractions": [1]}, "fractions go with density"),
        ({"counts": 0}, "counts must be a whole number"),
        ({"counts": 2.5}, "counts must be a whole number"),
        ({"counts": [2, 3]}, "counts must be a whole number"),
        ({"counts": None, "density": -1.0}, "density must be positive"),
        ({"counts": None, "density": 1.0, "fractions": [0]}, "fractions must be"),
        (
            {"counts": None, "density": 1.0, "molecules": ["water"] * 2},
            "needs their fra",
        ),
        ({"molecules": []}, "at least one kind"),
        ({"molecules": [3]}, "a name or a System, not int"),
        ({"molecules": mp.System(np.zeros((0, 3)), mp.Box(3.0))}, "needs atoms"),
        ({"region": "sphere"}, "region must be a Sphere"),
        (
            {"region": Sphere([5, 5, 5], 11)},
            "the sphere is larger than the periodic box",
        ),
        ({"region": Cylinder([5, 5, 5], 11)}, "the cylinder is larger"),
        ({"region": Block(x=(0, 25))}, "the block is larger"),
        ({"region": Block(x=(30, None))}, "the block lies outside the box"),
        ({"tolerance": 0}, "tolerance must be positive"),
        ({"into": [20, 20, 1.5]}, "thinner than the tolerance"),
        (
            {"into": mp.Box(20.0, pbc=False), "region": Sphere([40, 5, 5], 3)},
            "the region lies outside the box",
        ),
    ],
)
def test_wrong_input(changes, message):
    with pytest.raises(InvalidParameter, match=message):
        pack_molecules(**{**WATER, **changes})


def test_a_density_needs_masses():
    with pytest.raises(InvalidParameter, match="elements or the masses"):
        pack_molecules(mp.Box(20.0), mp.System(np.zeros((1, 3))), density=1.0)


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: Sphere([1, 2], 3), "center must be three numbers"),
        (lambda: Sphere([1, 2, 3], -1), "radius must be positive"),
        (lambda: Cylinder([1, 2, 3], 0), "radius must be positive"),
        (lambda: Cylinder([1, 2, 3], 1, "w"), "axis"),
        (lambda: Block(x=(3, 1)), "x must rise from 3 to 1"),
        (lambda: Block(z=5), "z must be the lowest and the highest"),
    ],
)
def test_wrong_regions(make, message):
    with pytest.raises(InvalidParameter, match=message):
        make()


def test_the_kernel_checks_its_input():
    space = _native.packing_space(
        np.eye(3) * 9, np.zeros(3), np.ones(3, bool), 0, False, np.zeros(3), np.zeros(3), 2, 0.0
    )  # fmt: skip
    one, none = np.zeros((1, 3)), np.zeros((0, 3))
    turn = np.array([[1.0, 0, 0, 0]])
    with pytest.raises(ValueError, match="no such region"):
        _native.packing_space(
            np.eye(3), np.zeros(3), np.ones(3, bool), 7, False, one[0], one[0], 2, 0.0
        )
    with pytest.raises(ValueError, match="do not fit"):
        _native.packing_penalty(np.array([0, 2]), one, one, turn, none, space, 2.0)
    with pytest.raises(ValueError, match="needs sites"):
        _native.pack(np.array([0, 1]), one, one, turn, none, none, space, 2.0, 1)


def test_cancel():
    token = mp.CancelToken()

    def stop(done, total):
        token.cancel()

    with pytest.raises(mp.errors.Cancelled):
        pack_molecules(mp.Box(20.0), "water", 250, seed=1, progress=stop, cancel=token)


def test_random_rotations_of_a_molecule():
    # as molecules of a system, a whole turned molecule packs like its original
    turned = build_molecule("water")
    turned = turned.with_columns(
        positions=turned["positions"] @ random_rotations(1, seed=1)[0]
    )
    system = pack_molecules(mp.Box(12.0), turned, 20, seed=1)
    assert rotation(build_molecule("water")["positions"], whole(system)[0])[1] < 1e-10
    assert isinstance(system.table, pl.DataFrame)
