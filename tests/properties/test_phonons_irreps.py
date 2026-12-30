# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The irreducible representations of the phonons at a wave vector: the modes at Γ
of known crystals; the labels and characters of phonopy in crystals of every point
group and at many wave vectors; characters that are orthogonal; the infrared
intensities, which vanish where symmetry forbids them; sheets and the errors."""

from collections import Counter

import numpy as np
import pytest

import mdapy
from mdapy.build import build_crystal
from mdapy.errors import InvalidParameter
from mdapy.properties._irreps import _irreps
from mdapy.properties.phonons import PhononIrreps, phonons, primitive_cell

from . import phonopy_reference
from calculators.test_testing import Harmonic


def rutile():
    a, c, u = 4.59, 2.96, 0.305
    metal = [[0, 0, 0], [0.5, 0.5, 0.5]]
    anions = [[u, u, 0], [-u, -u, 0], [0.5 + u, 0.5 - u, 0.5], [0.5 - u, 0.5 + u, 0.5]]
    box = np.diag([a, a, c])
    return mdapy.System(
        np.array(metal + anions) @ box, mdapy.Box(box), elements=["Ti"] * 2 + ["O"] * 4
    )


CRYSTALS = {
    "fcc": lambda: build_crystal("fcc", 3.6, elements="Ar"),
    "hcp": lambda: build_crystal("hcp", 2.55, elements="Ar"),
    "diamond": lambda: build_crystal("diamond", 4.4, elements="Ar"),
    "l1_2": lambda: build_crystal("l1_2", 3.6, elements=["Ar", "Ne"]),
    "wurtzite": lambda: build_crystal("wurtzite", 3.1, elements=["Ar", "Ne"]),
    "rutile": rutile,
}
# the modes at Γ beyond the translations, those that infrared light excites and
# those that scatter light: the tables of the factor group analysis
OPTICAL = {
    "fcc": ("m-3m", "", "", ""),
    "hcp": ("6/mmm", "B1g E2g", "", "E2g"),
    "diamond": ("m-3m", "T2g", "", "T2g"),
    "l1_2": ("m-3m", "T1u T1u T2u", "T1u", ""),
    "wurtzite": ("6mm", "A1 B1 B1 E1 E2 E2", "A1 E1", "A1 E1 E2"),
    "rutile": (
        "4/mmm",
        "A1g A2g A2u B1g B1u B1u B2g Eg Eu Eu Eu",
        "A2u Eu",
        "A1g B1g B2g Eg",
    ),
}


def crystal(name):
    return primitive_cell(CRYSTALS[name]())


@pytest.mark.parametrize("name", CRYSTALS)
def test_the_modes_at_gamma(name):
    group, optical, infrared, raman = OPTICAL[name]
    result = phonons(crystal(name), Harmonic(), supercell=2)
    found = result.irreps([0, 0, 0])
    assert isinstance(found, PhononIrreps) and found.point_group == group
    moving = found.frequencies > 1e-3
    assert found.dimensions[~moving].sum() == 3
    labels = np.array(found.labels)
    assert sorted(labels[moving]) == optical.split()
    assert sorted(set(labels[found.infrared])) == infrared.split()
    assert sorted(set(labels[found.raman])) == raman.split()
    assert not found.infrared[~moving].any() and not found.raman[~moving].any()
    frequencies = result.frequencies([0, 0, 0])
    np.testing.assert_allclose(
        np.repeat(found.frequencies, found.dimensions), frequencies, atol=1e-3
    )
    np.testing.assert_array_equal(
        found.first, np.concatenate([[0], np.cumsum(found.dimensions)[:-1]])
    )
    # light excites no mode of another representation, whatever the charges that
    # keep the symmetry: here the same in every direction
    charge = np.where(np.array(result.cell["element"]) == "Ar", 1.0, -1.0)
    if name == "rutile":
        charge = np.array([2.0, 2.0, -1.0, -1.0, -1.0, -1.0])
    charge -= charge.mean()
    intensities = result.infrared_intensities(charge[:, None, None] * np.eye(3))
    active = np.repeat(found.infrared, found.dimensions)
    assert intensities[~active].max() < 1e-10
    if active.any():
        assert intensities[active].max() > 1e-3


# a space group of each point group, with screw axes and glide planes where it has
# such ones, and settings with the axes across the main one in either place
GROUPS = (1, 2, 4, 7, 14, 19, 33, 62, 76, 81, 88, 92, 109, 115, 122, 136, 144, 147,
          152, 161, 163, 169, 174, 176, 178, 186, 188, 190, 194, 198, 205, 212, 220,
          227)  # fmt: skip


def lattice(number):
    if number < 3:
        return [[4.1, 0, 0], [0.7, 4.6, 0], [0.5, 0.9, 5.2]]
    if number < 16:
        return [[4.1, 0, 0], [0, 4.6, 0], [1.1, 0, 5.2]]
    if number < 75:
        return np.diag([4.1, 4.6, 5.2])
    if number < 143:
        return np.diag([4.3, 4.3, 5.2])
    if number < 195:
        return [[4.6, 0, 0], [-2.3, 2.3 * np.sqrt(3), 0], [0, 0, 5.2]]
    return np.diag([5.0, 5.0, 5.0])


def generic(number):
    """A crystal of a space group: two atoms anywhere and their images."""
    import spglib

    hall = next(
        h for h in range(1, 531) if spglib.get_spacegroup_type(h).number == number
    )
    operations = spglib.get_symmetry_from_database(hall)
    points, elements = [], []
    for x, element in ((0.113, 0.232, 0.341), "Ar"), ((0.33, 0.05, 0.07), "Ne"):
        images = operations["rotations"] @ np.array(x) + operations["translations"]
        images = np.unique(np.round(images % 1.0, 9), axis=0)
        points.append(images)
        elements += [element] * len(images)
    box = np.array(lattice(number), dtype=float)
    system = mdapy.System(np.vstack(points) @ box, mdapy.Box(box), elements=elements)
    return primitive_cell(system)


def joined(ours, theirs, cell):
    """The largest difference of the characters, ours summed over each set of
    modes of phonopy, and the pairs of labels of the sets that are one of ours."""
    columns = cell.box.matrix.T
    turns = columns @ theirs._rotations_at_q @ np.linalg.inv(columns)
    order = [int(np.argmin(np.abs(ours.rotations - r).sum((1, 2)))) for r in turns]
    assert sorted(order) == list(range(len(ours.rotations)))
    worst, labels = 0.0, []
    for k, (modes, characters) in enumerate(
        zip(theirs.band_indices, theirs.characters)
    ):
        mine = np.flatnonzero((ours.first >= modes[0]) & (ours.first <= modes[-1]))
        summed = ours.characters[mine][:, order].sum(axis=0)
        worst = max(worst, float(np.abs(summed - characters).max()))
        if len(mine) == 1 and theirs._ir_labels is not None:
            labels.append((ours.labels[mine[0]], theirs._ir_labels[k]))
    return worst, labels


def test_every_point_group_against_phonopy():
    pytest.importorskip("phonopy")
    groups, labels = set(), Counter()
    for number in GROUPS:
        cell = generic(number)
        result = phonons(cell, Harmonic(), supercell=1)
        ours = result.irreps([0, 0, 0])
        groups.add(ours.point_group)
        # irreducible, or over the complex numbers two conjugate ones
        norms = (np.abs(ours.characters) ** 2).mean(axis=1)
        assert np.minimum(np.abs(norms - 1), np.abs(norms - 2)).max() < 1e-9
        theirs = phonopy_reference.of(result)
        theirs.run_irreps([0, 0, 0], degeneracy_tolerance=1e-3)
        worst, pairs = joined(ours, theirs.irreps, cell)
        assert worst < 1e-8, number
        assert pairs
        assert all(a == b for a, b in pairs), (number, pairs)
        labels.update(a for a, _ in pairs)
    assert len(groups) == 32
    assert len(labels) >= 35


def test_the_modes_of_a_general_position():
    cell = generic(152)
    found = phonons(cell, Harmonic(), supercell=1).irreps([0, 0, 0])
    assert found.point_group == "32"
    # 36 modes of two general positions: A1, A2 and E each 6, 6 and 12 times
    assert Counter(found.labels) == {"A1": 6, "A2": 6, "E": 12}
    optical = ~(np.abs(found.frequencies) < 1e-3)
    labels = np.array(found.labels)
    np.testing.assert_array_equal(found.infrared[optical], labels[optical] != "A1")
    np.testing.assert_array_equal(found.raman[optical], labels[optical] != "A2")


WAVES = (
    (0.5, 0, 0),
    (0.5, 0.5, 0),
    (0.5, 0.5, 0.5),
    (1 / 3, 1 / 3, 0),
    (1 / 3, 1 / 3, 0.5),
    (0, 0, 0.25),
    (0.5, 0.25, 0.75),
    (0.13, 0.21, 0.37),
)


@pytest.mark.parametrize("name", CRYSTALS)
def test_other_wave_vectors(name):
    cell = crystal(name)
    # the operations and characters do not depend on where the box begins
    cell = cell.with_box(mdapy.Box(cell.box.matrix, origin=(0.3, -1.0, 2.0)))
    result = phonons(cell, Harmonic(), supercell=2)
    try:
        theirs = phonopy_reference.of(result)
    except ImportError:
        theirs = None
    for q in WAVES:
        found = result.irreps(q)
        assert found.labels is None and found.infrared is None and found.raman is None
        # irreducible, and each the same as another or orthogonal to it
        gram = found.characters.conj() @ found.characters.T / len(found.rotations)
        np.testing.assert_allclose(np.diag(gram), 1.0, atol=1e-9)
        np.testing.assert_allclose(gram, np.round(gram.real), atol=1e-9)
        # the identity gives the dimension
        identity = np.flatnonzero(
            np.abs(found.rotations - np.eye(3)).max(axis=(1, 2)) < 1e-9
        )
        np.testing.assert_allclose(
            found.characters[:, identity[0]], found.dimensions, atol=1e-9
        )
        # the operations keep the crystal
        for rotation, translation in zip(found.rotations, found.translations):
            moved = cell["positions"] @ rotation.T + translation
            apart = moved[:, None] - cell["positions"]
            apart = apart @ np.linalg.inv(cell.box.matrix)
            assert np.abs(apart - np.round(apart)).sum(axis=2).min(axis=1).max() < 1e-6
        np.testing.assert_allclose(
            np.repeat(found.frequencies, found.dimensions),
            result.frequencies(q),
            atol=1e-3,
        )
        if theirs is not None:
            theirs.run_irreps(q, degeneracy_tolerance=1e-3)
            assert joined(found, theirs.irreps, cell)[0] < 1e-8
    # nonsymmorphic: every mode on the face A of the zone of wurtzite and hcp is one
    # of two, in hcp by its operations, in wurtzite along the edge by time reversal
    if name == "hcp":
        assert (result.irreps((0.5, 0, 0.5)).dimensions == 2).all()
    if name == "wurtzite":
        edge = result.irreps((0.5, 0, 0.5))
        assert (edge.dimensions == 1).all()
        np.testing.assert_allclose(
            edge.frequencies[::2], edge.frequencies[1::2], atol=1e-6
        )


def test_sheets_and_errors():
    graphene = build_crystal("graphene", 2.46, c=10.0, elements="C")
    sheet = graphene.with_box(mdapy.Box(graphene.box.matrix, pbc=(1, 1, 0)))
    springs = Harmonic(k=5.0, r0=1.42)
    found = phonons(primitive_cell(sheet), springs, supercell=4).irreps([0, 0, 0])
    assert found.point_group == "6/mmm"
    # springs give the modes across the sheet no frequency: they mix with the
    # translations, and are still told apart
    assert Counter(found.labels) == {"A2u": 1, "B1g": 1, "E1u": 1, "E2g": 1}
    assert found.labels[-1] == "E2g" and found.raman[-1] and not found.infrared.any()

    cubic = phonons(build_crystal("fcc", 3.6, elements="Ar"), Harmonic(), supercell=1)
    with pytest.raises(InvalidParameter, match="primitive cell"):
        cubic.irreps([0, 0, 0])
    result = phonons(crystal("fcc"), Harmonic(), supercell=2)
    with pytest.raises(InvalidParameter, match="one wave vector"):
        result.irreps([[0, 0, 0]])
    with pytest.raises(InvalidParameter, match="q must be"):
        result.irreps([0, 0])
    # a reciprocal lattice vector is Γ
    assert result.irreps([1, 0, -1]).labels == ("T1u",)


def test_one_atom_at_gamma():
    # only translations, whose eigenvalues are zero but for rounding, which
    # must not tell them apart
    cell = primitive_cell(build_crystal("fcc", 3.6, elements="Ar"))
    rng = np.random.default_rng(1)
    for _ in range(5):
        noise = rng.normal(size=(3, 3))
        noise = 1e-17 * (noise + noise.T - 2 * np.trace(noise) / 3 * np.eye(3))
        found = _irreps(cell, np.zeros(3), noise, np.array([39.95]), 1.0)
        assert found.labels == ("T1u",)
        assert not found.infrared.any()
