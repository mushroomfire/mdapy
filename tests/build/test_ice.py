# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Ice: the ice rules and the dipole from the positions alone, rigid molecules, and
the sampling against all configurations found by brute force."""

import itertools

import numpy as np
import pytest

import mdapy as mp
from mdapy.build import _ice, build_ice, build_molecule
from mdapy.errors import InvalidParameter
from mdapy.identify import ChillPlus, DiamondStructure
from mdapy.io import read, write

MASS = 15.999 + 2 * 1.008
AVOGADRO = 6.02214076e23


def bonds_of(system):
    """The oxygen atoms and the hydrogen bonds between them, by brute force: the
    two molecules, and the vector from the first to the second."""
    oxygen = system["positions"][::3]
    matrix = system.box.matrix
    found = []
    for shift in itertools.product((-1, 0, 1), repeat=3):
        vectors = oxygen[None] + np.array(shift) @ matrix - oxygen[:, None]
        i, j = np.nonzero(np.linalg.norm(vectors, axis=2) < 3.0)
        found += [(a, b, vectors[a, b]) for a, b in zip(i, j) if a < b]
    return oxygen, found


def donors(system, bonds):
    """For each bond +1 if the first molecule has a hydrogen atom on it, -1 if the
    second has, after checking that each bond has exactly one and each molecule two."""
    positions = system["positions"] + system["image"] @ system.box.matrix
    hydrogen = positions.reshape(-1, 3, 3)[:, 1:] - positions[::3, None]
    ways = np.zeros(len(bonds), dtype=int)
    taken = np.zeros((len(hydrogen), 2), dtype=int)
    ends = [[] for _ in hydrogen]
    for number, (i, j, vector) in enumerate(bonds):
        ends[i].append((number, 1, vector))
        ends[j].append((number, -1, -vector))
    for molecule, own in enumerate(ends):
        assert len(own) == 4
        for h in hydrogen[molecule]:
            cosines = [h @ v / np.linalg.norm(h) / np.linalg.norm(v) for *_, v in own]
            best = int(np.argmax(cosines))
            assert cosines[best] > np.cos(np.radians(4))
            number, way, _ = own[best]
            assert ways[number] == 0  # one hydrogen atom on each bond
            ways[number] = way
            taken[molecule, 0] += 1
    assert (ways != 0).all() and (taken[:, 0] == 2).all()
    return ways


@pytest.mark.parametrize(
    "structure, repeat", [("Ih", (1, 1, 1)), ("Ih", (4, 3, 3)), ("Ic", (3, 2, 4))]
)
@pytest.mark.parametrize("water", ["water", "SPC/E", "TIP3P"])
def test_ice_rules_dipole_and_molecules(structure, repeat, water):
    ice = build_ice(structure, repeat, water=water, seed=3)
    molecules = 8 * int(np.prod(repeat))
    assert len(ice) == 3 * molecules
    assert ice["element"].tolist() == ["O", "H", "H"] * molecules
    assert ice["molecule"].tolist() == np.repeat(np.arange(molecules) + 1, 3).tolist()
    _, bonds = bonds_of(ice)
    assert len(bonds) == 2 * molecules
    ways = donors(ice, bonds)
    assert np.abs(ways @ np.array([v for *_, v in bonds])).max() < 1e-9

    positions = ice["positions"] + ice["image"] @ ice.box.matrix
    oh = positions.reshape(-1, 3, 3)[:, 1:] - positions[::3, None]
    one = build_molecule(water)["positions"]
    length = np.linalg.norm(one[1] - one[0])
    assert np.abs(np.linalg.norm(oh, axis=2) - length).max() < 1e-10
    hh = np.linalg.norm(oh[:, 0] - oh[:, 1], axis=1)
    assert np.abs(hh - np.linalg.norm(one[2] - one[1])).max() < 1e-10
    # the molecular dipoles are along the sum of the two O-H vectors
    assert np.abs(oh.sum(axis=(0, 1))).max() < 1e-9

    topology = ice.topology
    assert len(topology.bonds) == 2 * molecules and len(topology.angles) == molecules
    i, j = topology.bonds["atoms"].to_numpy().T
    assert (i // 3 == j // 3).all() and set(topology.bonds["type"]) == {1}
    if water == "water":
        assert "charge" not in ice.table.columns
    else:
        assert abs(ice["charge"].sum()) < 1e-9


@pytest.mark.parametrize("structure", ["Ih", "Ic"])
def test_oxygen_lattice_and_density(structure):
    ice = build_ice(structure, (3, 2, 2), seed=0)
    volume = ice.box.volume
    density = len(ice) / 3 * MASS / AVOGADRO / (volume * 1e-24)
    assert density == pytest.approx(0.920, abs=0.001)  # ice Ih at 250 K
    oxygen, bonds = bonds_of(ice)
    lengths = [np.linalg.norm(v) for *_, v in bonds]
    assert min(lengths) > 2.75 and max(lengths) < 2.77
    only = ice.filter("element == 'O'")
    diamond = DiamondStructure().compute(only)
    name = "hexagonal_diamond" if structure == "Ih" else "cubic_diamond"
    assert (diamond.structure == DiamondStructure.NAMES.index(name)).all()
    name = "hexagonal_ice" if structure == "Ih" else "cubic_ice"
    assert (ChillPlus().compute(only).structure == ChillPlus.NAMES.index(name)).all()
    # the oxygen atoms do not depend on the directions of the bonds
    other = build_ice(structure, (3, 2, 2), seed=5)
    assert np.array_equal(other["positions"][::3], oxygen)


def test_lattice_constants_and_density():
    box = build_ice(repeat=2, seed=0).box.matrix.diagonal()
    assert box == pytest.approx(
        [2 * 4.51842, 2 * np.sqrt(3) * 4.51842, 2 * 7.35556], rel=1e-12
    )
    box = build_ice(a=4.5, c=7.3, seed=0).box.matrix.diagonal()
    assert box == pytest.approx([4.5, np.sqrt(3) * 4.5, 7.3], rel=1e-12)
    box = build_ice(a=4.5, seed=0).box.matrix.diagonal()
    assert box[2] / box[0] == pytest.approx(7.35556 / 4.51842, rel=1e-12)
    assert build_ice("Ic", a=6.4, seed=0).box.matrix.diagonal() == pytest.approx(6.4)
    for structure in ("Ih", "Ic"):
        ice = build_ice(structure, density=1.0, seed=0)
        density = 8 * MASS / AVOGADRO / (ice.box.volume * 1e-24)
        assert density == pytest.approx(1.0, rel=1e-4)
    # c/a away from the regular tetrahedra: the dipole stays exactly zero
    ice = build_ice(repeat=2, a=4.5, c=8.0, seed=0)
    positions = ice["positions"] + ice["image"] @ ice.box.matrix
    oh = positions.reshape(-1, 3, 3)[:, 1:] - positions[::3, None]
    assert np.abs(oh.sum(axis=(0, 1))).max() < 1e-9


def test_seed():
    first = build_ice(repeat=3, seed=1)
    assert np.array_equal(first["positions"], build_ice(repeat=3, seed=1)["positions"])
    again = build_ice(repeat=3, seed=np.random.default_rng(1))
    assert np.array_equal(first["positions"], again["positions"])
    assert not np.array_equal(
        first["positions"], build_ice(repeat=3, seed=2)["positions"]
    )


def every_configuration(bonds, molecules):
    """All orientations of the bonds with two donors at each molecule and no net
    dipole, by trying both directions of one bond after another."""
    last = {}
    for number, (i, j, _) in enumerate(bonds):
        last[i] = last[j] = number
    out, used = [0] * molecules, [0] * molecules
    ways, found = [], []

    def place(number):
        if number == len(bonds):
            if np.abs(np.array(ways) @ np.array([v for *_, v in bonds])).max() < 1e-6:
                found.append(tuple(ways))
            return
        i, j, _ = bonds[number]
        for way, donor, acceptor in ((1, i, j), (-1, j, i)):
            if out[donor] == 2 or used[acceptor] - out[acceptor] == 2:
                continue
            out[donor] += 1
            used[i] += 1
            used[j] += 1
            ways.append(way)
            place(number + 1)
            ways.pop()
            out[donor] -= 1
            used[i] -= 1
            used[j] -= 1

    place(0)
    return found


def test_every_configuration_equally_often(monkeypatch):
    """16 molecules of ice Ih, twice the cell that the moves start from: all
    configurations without a dipole appear, as often as chance has it."""
    monkeypatch.setattr(_ice, "_LEAST", 100)
    ice = build_ice(repeat=(2, 1, 1), seed=0)
    _, bonds = bonds_of(ice)
    every = every_configuration(bonds, 16)
    number = {way: k for k, way in enumerate(every)}
    samples = 10 * len(every)
    counts = np.zeros(len(every))
    for seed in range(samples):
        counts[
            number[tuple(donors(build_ice(repeat=(2, 1, 1), seed=seed), bonds))]
        ] += 1
    assert (counts > 0).all()
    chi2 = ((counts - 10) ** 2 / 10).sum()
    freedom = len(every) - 1
    assert abs(chi2 - freedom) < 5 * np.sqrt(2 * freedom)


@pytest.mark.parametrize("structure", ["Ih", "Ic"])
def test_large_box(structure):
    """Above the size where the moves may pass through a net dipole: still none, and
    the six ways to choose the donor bonds of a molecule are equally common."""
    ice = build_ice(structure, (6, 6, 6), seed=2)
    positions = ice["positions"] + ice["image"] @ ice.box.matrix
    oh = positions.reshape(-1, 3, 3)[:, 1:] - positions[::3, None]
    assert np.abs(oh.sum(axis=(0, 1))).max() < 1e-8
    sums = np.round(oh.sum(axis=1), 2)
    # the signs of the dipole tell the molecules apart by direction
    _, counts = np.unique(np.sign(sums), axis=0, return_counts=True)
    assert counts.sum() == 1728
    if structure == "Ic":  # six directions along the cube axes
        assert len(counts) == 6
        assert np.abs(counts - 288).max() < 5 * np.sqrt(288)


@pytest.mark.parametrize("water", ["water", "SPC/E"])
def test_lammps_data(tmp_path, water):
    ice = build_ice(repeat=2, water=water, seed=4)
    write(tmp_path / "ice.data", ice)
    text = (tmp_path / "ice.data").read_text()
    style = "molecular" if water == "water" else "full"
    assert f"Atoms # {style}" in text and "Bonds" in text and "Angles" in text
    back = read(tmp_path / "ice.data")
    assert np.abs(back["positions"] - ice["positions"]).max() < 1e-8
    assert len(back.topology.bonds) == 128 and len(back.topology.angles) == 64


def test_ice_against_water():
    """The start of a melting run: water packed above a slab of ice."""
    ice = mp.transform.unwrap(build_ice(repeat=(2, 2, 2), water="TIP3P", seed=1))
    lengths = ice.box.matrix.diagonal().copy()
    box = mp.Box(lengths * [1, 1, 2])
    both = mp.build.pack_molecules(
        ice.with_box(box),
        "TIP3P",
        density=1.0,
        region=mp.build.Block(z=(lengths[2], None)),
        seed=1,
    )
    assert np.array_equal(both["positions"][: len(ice)], ice["positions"])
    assert both["molecule"].max() > 64


@pytest.mark.parametrize(
    "arguments, message",
    [
        ({"structure": "VII"}, "structure"),
        ({"water": "ethanol"}, "water"),
        ({"repeat": 0}, "repeat"),
        ({"repeat": (1, 1)}, "repeat"),
        ({"repeat": 1.5}, "repeat"),
        ({"a": -1}, "a must"),
        ({"c": 0}, "c must"),
        ({"density": np.inf}, "density must"),
        ({"structure": "Ic", "c": 7.0}, "Ih only"),
        ({"density": 0.9, "a": 4.5}, "either"),
    ],
)
def test_errors(arguments, message):
    with pytest.raises(InvalidParameter, match=message):
        build_ice(**arguments)
