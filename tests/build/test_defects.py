# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

import tempfile

import numpy as np
import pytest

import mdapy
from mdapy.build import (
    add_interstitials,
    add_vacancies,
    add_vacuum,
    build_crystal,
    slip,
    substitute,
)
from mdapy.errors import InvalidParameter
from mdapy.identify import CommonNeighborAnalysis

FCC111 = [(1, 1, -2), (-1, 1, 0), (1, 1, 1)]  # z normal to a {111} plane


def test_vacancies():
    crystal = build_crystal("fcc", 3.6, elements="Cu", repeat=(3, 3, 3))
    holes = add_vacancies(crystal, 5, seed=1)
    assert len(holes) == len(crystal) - 5
    np.testing.assert_array_equal(
        holes["positions"], add_vacancies(crystal, 5, seed=1)["positions"]
    )
    kept = np.ones(len(crystal), bool)
    kept[[0, 7]] = False
    np.testing.assert_array_equal(
        add_vacancies(crystal, atoms=[7, 0])["positions"], crystal["positions"][kept]
    )
    np.testing.assert_array_equal(
        add_vacancies(crystal, atoms=~kept)["positions"], crystal["positions"][kept]
    )
    assert len(add_vacancies(crystal, 0)) == len(crystal)
    for arguments, message in [
        ({}, "either count or atoms"),
        ({"count": 1, "atoms": [0]}, "either count or atoms"),
        ({"count": 1000}, "count must be an integer"),
        ({"count": 1.5}, "count must be an integer"),
        ({"atoms": [0, 0]}, "distinct indices"),
        ({"atoms": [-1]}, "distinct indices"),
        ({"atoms": np.ones(3, bool)}, "mask of atoms"),
    ]:
        with pytest.raises(InvalidParameter, match=message):
            add_vacancies(crystal, **arguments)


def test_substitutions():
    crystal = build_crystal("fcc", 3.6, elements="Cu", repeat=(3, 3, 3))
    alloy = substitute(crystal, "Ni", 10, seed=2)
    kinds = alloy.table["element"].to_list()
    assert kinds.count("Ni") == 10 and kinds.count("Cu") == len(crystal) - 10
    np.testing.assert_array_equal(alloy["positions"], crystal["positions"])
    assert substitute(crystal, "Au", atoms=[3]).table["element"][3] == "Au"
    bare = mdapy.System(crystal["positions"], crystal.box)
    assert substitute(bare, "Ag", atoms=[0]).table["element"].to_list()[:2] == [
        "Ag",
        "X",
    ]
    with pytest.raises(InvalidParameter, match="unknown element"):
        substitute(crystal, "Qq", 1)


def test_interstitials():
    crystal = build_crystal("fcc", 3.6, elements="Cu", repeat=(3, 3, 3)).with_columns(
        id=np.arange(1, 109)
    )
    octahedral = [[1.8, 1.8, 1.8]]  # the center of a cubic cell
    one = add_interstitials(crystal, "Cu", positions=octahedral)
    assert len(one) == 109 and one.table["id"][-1] == 109
    np.testing.assert_array_equal(one["positions"][-1], octahedral[0])
    nl = mdapy.NeighborList.build(one, 1.85)
    assert nl.counts[-1] == 6  # an octahedron of nearest atoms
    many = add_interstitials(crystal, "H", 20, min_distance=1.0, seed=3)
    assert many.table["element"].to_list()[-20:] == ["H"] * 20
    distances = mdapy.NeighborList.build(many, 1.0).distances
    assert len(distances) == 0
    np.testing.assert_array_equal(
        many["positions"],
        add_interstitials(crystal, "H", 20, min_distance=1.0, seed=3)["positions"],
    )
    empty = mdapy.System(np.zeros((0, 3)), mdapy.Box(10.0), elements=[])
    assert len(add_interstitials(empty, "Ar", 3, min_distance=2.0, seed=4)) == 3
    for arguments, message in [
        ({"element": "Qq", "count": 1}, "unknown element"),
        ({"element": "H"}, "either count or positions"),
        ({"element": "H", "count": -1}, "non-negative integer"),
        ({"element": "H", "count": 1, "min_distance": -1.0}, "must not be negative"),
        ({"element": "H", "count": 1, "min_distance": 5.0, "attempts": 10}, "no place"),
    ]:
        with pytest.raises(InvalidParameter, match=message):
            add_interstitials(crystal, **arguments)


@pytest.mark.parametrize("periodic", [True, False])
def test_stacking_fault(periodic):
    """An intrinsic stacking fault: two layers of hcp atoms in fcc."""
    a = 3.615
    crystal = build_crystal(
        "fcc", a, elements="Cu", orientation=FCC111, repeat=(2, 3, 4)
    )
    if not periodic:
        crystal = crystal.with_box(
            mdapy.Box(crystal.box.matrix, pbc=(True, True, False))
        )
    partial = np.array([a / np.sqrt(6), 0, 0])  # 1/6 [11-2]
    faulted = slip(crystal, partial)
    structures = CommonNeighborAnalysis().compute(faulted)
    counts = structures.counts()
    layer = len(crystal) // 12
    if periodic:
        assert counts["hcp"] == 2 * layer and counts["fcc"] == len(crystal) - 2 * layer
        np.testing.assert_allclose(
            faulted.box.matrix[2], crystal.box.matrix[2] + partial
        )
    else:
        np.testing.assert_array_equal(faulted.box.matrix, crystal.box.matrix)
        assert counts["hcp"] == 2 * layer
    # a lattice translation, 1/2 [-110] along y, restores the crystal
    whole = slip(crystal, [0, a / np.sqrt(2), 0], height=0.3, axis="z")
    np.testing.assert_array_equal(
        CommonNeighborAnalysis().compute(whole).structure,
        CommonNeighborAnalysis().compute(crystal).structure,
    )
    with pytest.raises(InvalidParameter, match="lie in the plane"):
        slip(crystal, [0, 0, 1.0])
    with pytest.raises(InvalidParameter, match="three components"):
        slip(crystal, [1.0, 0])
    with pytest.raises(InvalidParameter, match="axis must be"):
        slip(crystal, partial, axis="w")
    with pytest.raises(InvalidParameter, match="axis must be"):
        slip(crystal, partial, axis=3)


def test_vacuum():
    crystal = build_crystal("fcc", 3.6, elements="Cu", repeat=(3, 3, 4))
    shifted = crystal.with_columns(
        positions=crystal["positions"] + [0, 0, -0.5]
    )  # some atoms below 0
    slab = add_vacuum(shifted, 10.0)
    assert slab.box.matrix[2, 2] == pytest.approx(14.4 + 10.0)
    fractional = slab.box.to_fractional(slab["positions"])[:, 2]
    assert fractional.min() >= 0 and fractional.max() < 14.4 / 24.4
    # the atoms of the two surfaces lose their fcc neighborhood
    counts = CommonNeighborAnalysis().compute(slab).counts()
    assert counts["fcc"] == len(crystal) - 2 * 18
    side = add_vacuum(crystal, 5.0, axis="x")
    assert side.box.matrix[0, 0] == pytest.approx(10.8 + 5.0)
    with pytest.raises(InvalidParameter, match="must not be negative"):
        add_vacuum(crystal, -1.0)


def test_vacuum_along_a_direction_that_is_not_periodic():
    """No atom has an image across that boundary: none moves."""
    x = [[1.0, 1.0, -1.0], [1.0, 1.0, 1.0], [1.0, -1.0, 11.0]]
    for pbc in ((True, True, False), (False, False, False)):
        box = mdapy.Box([5.0, 5.0, 10.0], pbc=pbc)
        slab = add_vacuum(mdapy.System(x, box, elements="Cu"), 10.0)
        np.testing.assert_array_equal(slab["positions"], x)
        assert slab.box.matrix[2, 2] == 20.0 and slab.box.pbc.tolist() == list(pbc)


def test_vacuum_keeps_planes_whole_and_images():
    """Atoms a rounding error below a boundary stay in their plane, at the
    bottom, and the image flags count the boxes the others go through."""
    a = 3.6
    crystal = build_crystal("fcc", a, elements="Cu", repeat=(2, 2, 3))
    x = crystal["positions"].copy()
    bottom = np.flatnonzero(np.abs(x[:, 2]) < 1e-9)
    x[bottom[0], 2] = -1e-16
    x[bottom[1], 2] = np.nextafter(3 * a, 0)  # the same place, from above
    slab = add_vacuum(crystal.with_columns(positions=x), 10.0)
    np.testing.assert_allclose(slab["positions"][bottom, 2], 0, atol=1e-12)
    assert slab["positions"][:, 2].max() < 2.51 * a
    # atoms given outside the box, with their images: the unwrapped positions
    # are the same in the box before
    rng = np.random.default_rng(0)
    tilted = mdapy.Box([[8.0, 0, 0], [1.0, 9.0, 0], [2.0, 1.0, 10.0]])
    image = rng.integers(-2, 3, (50, 3))
    system = mdapy.System(rng.uniform(-15, 25, (50, 3)), tilted, elements="Cu")
    system = system.with_columns(image=image)
    for k in range(3):
        slab = add_vacuum(system, 5.0, axis=k)
        inside = tilted.to_fractional(slab["positions"])[:, k]
        assert inside.min() > -2e-9 and inside.max() < 1
        np.testing.assert_allclose(
            slab["positions"] + slab["image"] @ tilted.matrix,
            system["positions"] + image @ tilted.matrix,
            atol=1e-10,
        )


def test_interstitials_among_atoms_far_outside_the_box():
    rng = np.random.default_rng(1)
    system = mdapy.System(rng.random((20, 3)) * 1e6, mdapy.Box(20.0), elements="Cu")
    with pytest.raises(InvalidParameter, match="int8 range"):
        add_interstitials(system, "Cu", 1, seed=1)


def test_a_slip_keeps_atoms_outside_the_box_with_their_images():
    """Atoms a box length away, or a rounding error below the box, end up where
    their images in the box do, up to the new box vector."""
    crystal = build_crystal(
        "fcc", 3.6, orientation=[(1, 1, -2), (-1, 1, 0), (1, 1, 1)], repeat=(2, 3, 4)
    )
    shift = np.array([1.47, 0.0, 0.0])
    plain = slip(crystal, shift, height=0.46)
    # some atoms are moved a whole box up or down, or just below the bottom
    moved = crystal["positions"].copy()
    moved[::5] += crystal.box.matrix[2]
    moved[1::5] -= crystal.box.matrix[2]
    bottom = np.flatnonzero(moved[:, 2] == 0.0)
    moved[bottom] -= [0, 0, 1e-14]
    outside = slip(crystal.with_columns(positions=moved), shift, height=0.46)
    assert (outside.box.matrix == plain.box.matrix).all()
    apart = outside.box.to_fractional(outside["positions"]) - plain.box.to_fractional(
        plain["positions"]
    )
    np.testing.assert_allclose(apart - np.round(apart), 0.0, atol=1e-9)


def lammps_copper():
    """Copper as read from a LAMMPS data file: types, masses, charges,
    velocities, ids and a bond."""
    crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(2, 2, 2))
    n = len(crystal)
    return mdapy.System(
        table=crystal.with_columns(
            id=np.arange(1, n + 1),
            type=np.ones(n, dtype=np.int32),
            mass=np.full(n, 63.546),
            charge=np.full(n, 0.5),
            velocities=np.ones((n, 3)),
        ).table,
        box=crystal.box,
        topology=mdapy.Topology(bonds=[[0, 1]]),
    )


def test_new_elements_get_their_masses_and_types():
    """Changed atoms take the mass of their element; types stay where each
    element keeps one, and go otherwise, so that a data file tells the
    elements apart."""
    from mdapy.build import random_alloy

    copper = lammps_copper()
    alloy = random_alloy(copper, {"Cu": 1, "Ni": 1}, seed=1)
    nickel = np.asarray(alloy["element"]) == "Ni"
    np.testing.assert_allclose(alloy["mass"][nickel], 58.6934)
    np.testing.assert_allclose(alloy["mass"][~nickel], 63.546)
    assert "type" not in alloy.table.columns
    with tempfile.TemporaryDirectory() as folder:
        path = f"{folder}/alloy.data"
        mdapy.io.write(path, alloy)
        back = mdapy.io.read(path)
    assert sorted(set(np.asarray(back["element"]).tolist())) == ["Cu", "Ni"]
    # a known element keeps its type
    two = alloy.with_columns(type=np.where(nickel, 2, 1).astype(np.int32))
    more = substitute(two, "Ni", atoms=[0, 1, 2])
    assert set(np.asarray(more["type"])[np.asarray(more["element"]) == "Ni"]) == {2}
    assert np.asarray(more["mass"])[:3].tolist() == [58.6934] * 3


def test_interstitials_are_atoms_of_their_own():
    """Added atoms take no charge, velocity or type of another atom; the
    bonds stay."""
    copper = lammps_copper()
    hydrogen = add_interstitials(copper, "H", positions=[[0.9, 0.9, 0.9]])
    added = hydrogen.table[-1]
    assert added["mass"][0] == pytest.approx(1.008)
    assert added["charge"][0] == 0.0
    assert added["velocities"].to_list() == [[0.0, 0.0, 0.0]]
    assert added["id"][0] == len(copper) + 1
    assert "type" not in hydrogen.table.columns
    assert hydrogen.topology is not None and len(hydrogen.topology.bonds) == 1
    again = add_interstitials(copper, "Cu", positions=[[0.9, 0.9, 0.9]])
    assert np.asarray(again["type"]).tolist() == [1] * (len(copper) + 1)
    assert again.table[-1]["mass"][0] == pytest.approx(63.546)
