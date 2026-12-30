# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""What moves in the phonon modes: the part of each atom, the longitudinal part and
the participation ratio, against the diatomic chain, waves along [100] of fcc and
rigid translations, in band structures and with modes of one frequency mixed."""

import numpy as np
import pytest

import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.elements import atomic_masses
from mdapy.errors import InvalidParameter
from mdapy.properties._mode_parts import _parts
from mdapy.properties._phonons import _masses
from mdapy.properties.phonons import phonons, primitive_cell

from calculators.test_testing import Harmonic


@pytest.fixture(scope="module")
def ordered():
    """Cu3Au and its phonons."""
    cell = build_crystal("l1_2", 3.75, elements=["Cu", "Au"])
    return phonons(cell, EAM.zhou(["Cu", "Au"]), supercell=3)


def test_the_diatomic_chain():
    # rock salt with springs between nearest neighbors: along [100] the atoms
    # that move along x are a chain of two masses
    a, k = 5.0, 1.3
    cell = primitive_cell(build_crystal("rocksalt", a, elements=["Na", "Br"]))
    result = phonons(cell, Harmonic(k=k, r0=a / 2), supercell=4, displacement=1e-5)
    light, heavy = atomic_masses(["Na", "Br"])
    for x in (0.1, 0.25, 0.4):  # q = x 2π/(a/2) along the chain
        q = cell.box.matrix @ [2 * x / a, 0, 0]
        c = -2 * k * np.cos(2 * np.pi * x) / np.sqrt(light * heavy)
        _, e = np.linalg.eigh([[2 * k / light, c], [c, 2 * k / heavy]])
        parts = result.mode_parts(q)
        along = np.flatnonzero(parts.longitudinal > 0.5)
        along = along[parts.frequencies[along] > 0.1]  # not still ones
        np.testing.assert_allclose(parts.longitudinal[along], 1, atol=1e-9)
        assert len(along) == 2
        # the square of the vector is the part of the kinetic energy
        np.testing.assert_allclose(parts.element("Na")[along], e[0] ** 2, atol=1e-7)
        np.testing.assert_allclose(parts.element("Br")[along], e[1] ** 2, atol=1e-7)
        ratio = 1 / (2 * (e**4).sum(axis=0))
        np.testing.assert_allclose(parts.participation_ratio[along], ratio, atol=1e-7)
        if x == 0.25:  # at the boundary only one of them moves
            np.testing.assert_allclose(ratio, 0.5)
    assert parts.elements == ("Na", "Br")
    with pytest.raises(InvalidParameter, match="no atoms of 'Cl'"):
        parts.element("Cl")


def test_waves_along_a_cubic_axis():
    cell = primitive_cell(build_crystal("fcc", 3.615, elements="Cu"))
    result = phonons(cell, EAM.zhou(["Cu"]), supercell=4)
    q = cell.box.matrix @ [0.3 / 3.615, 0, 0]
    parts = result.mode_parts([q, [0, 0, 0], [1, 0, -1]])
    np.testing.assert_allclose(parts.longitudinal[0], [0, 0, 1], atol=1e-9)
    assert np.isnan(parts.longitudinal[1:]).all()  # Γ, and Γ again
    np.testing.assert_allclose(parts.participation_ratio, 1)
    np.testing.assert_allclose(parts.frequencies[0], result.frequencies(q))


def test_sums_and_translations(ordered):
    q = [[0, 0, 0], [0.5, 0, 0], [0.31, -0.12, 0.2]]
    parts = ordered.mode_parts(q)
    assert parts.projected.shape == (3, 12, 4)
    np.testing.assert_allclose(parts.projected.sum(axis=2), 1)
    # of a wave vector three modes in all move along it for each atom of the cell
    np.testing.assert_allclose(parts.longitudinal[1:].sum(axis=1), 4)
    np.testing.assert_allclose(parts.projected.sum(axis=1), 3)
    np.testing.assert_allclose(
        parts.element("Cu") + parts.element("Au"), np.ones((3, 12))
    )
    # the translations move every atom alike: energies as the masses
    mass = _masses(ordered.cell)
    np.testing.assert_allclose(
        parts.projected[0, :3], np.tile(mass / mass.sum(), (3, 1)), atol=1e-5
    )
    assert (parts.participation_ratio > 0.25).all()
    assert (parts.participation_ratio < 1 + 1e-12).all()
    one = ordered.mode_parts(q[2])
    np.testing.assert_allclose(one.longitudinal, parts.longitudinal[2], atol=1e-12)
    with pytest.raises(ValueError, match="read-only"):
        one.projected[0] = 0


def test_a_single_atom_that_moves():
    # one bond in a large box: the other atoms are still
    x = np.array([[1.0, 1, 1], [3.5, 1, 1], [1, 9, 1], [9, 9, 9]])
    cell = mdapy.System(x, mdapy.Box(14.0), elements=["H", "U", "Ar", "Ar"])
    result = phonons(cell, Harmonic(k=1.0, r0=2.5), supercell=1, symmetry=False)
    top = result.mode_parts([0, 0, 0])
    h, u = atomic_masses(["H", "U"])
    share = np.array([u, h]) / (h + u)
    np.testing.assert_allclose(top.projected[-1], [*share, 0, 0], atol=1e-9)
    assert top.participation_ratio[-1] == pytest.approx(1 / (4 * (share**2).sum()))
    assert top.participation_ratio[-1] == pytest.approx(1 / 4, rel=0.01)


def test_modes_of_one_frequency_do_not_depend_on_their_mixture():
    rng = np.random.default_rng(3)
    basis = np.linalg.qr(rng.normal(size=(9, 9)) + 1j * rng.normal(size=(9, 9)))[0]
    frequencies = np.array([1.0, 1.0, 2.0, 2.5, 2.5, 2.5, 3.0, 4.0, 5.0])[None]
    turned = basis.copy()
    for group in ([0, 1], [3, 4, 5]):
        m = len(group)
        mix = np.linalg.qr(rng.normal(size=(m, m)) + 1j * rng.normal(size=(m, m)))[0]
        turned[group] = mix @ basis[group]
    q = np.array([[0.2, 0.1, 0.0]])
    before, after = (
        _parts(q, q, frequencies, v.reshape(1, 9, 3, 3)) for v in (basis, turned)
    )
    for one, other in zip(before, after):
        np.testing.assert_allclose(one, other, atol=1e-12)


def test_parts_of_a_band_structure(ordered):
    path = [[("X", [0, 0.5, 0]), ("Γ", [0, 0, 0]), ("R", [0.5, 0.5, 0.5])]]
    assert ordered.band_structure(path, points=4).parts is None
    plain = ordered.band_structure(path, points=9, parts=True)
    joined = ordered.band_structure(path, points=9, parts=True, connected=True)
    expected = ordered.mode_parts(plain.q)
    for bands in (plain, joined):
        np.testing.assert_array_equal(bands.parts.frequencies, bands.frequencies)
        order = np.argsort(bands.frequencies, axis=1, kind="stable")
        for name in ("longitudinal", "participation_ratio"):
            values = np.take_along_axis(getattr(bands.parts, name), order, axis=1)
            np.testing.assert_allclose(values, getattr(expected, name), atol=1e-9)
        np.testing.assert_allclose(
            np.take_along_axis(bands.parts.element("Au"), order, axis=1),
            expected.element("Au"),
            atol=1e-9,
        )


def test_the_parts_follow_connected_branches():
    # simple cubic springs: branches polarized along x, y and z that cross
    a = 2.5
    cell = build_crystal("sc", a, elements="Ar")
    result = phonons(cell, Harmonic(k=1.3, r0=a), supercell=3, displacement=1e-5)
    path = [[("A", [0.1, 0.4, 0.2]), ("B", [0.4, 0.1, 0.2])]]
    bands = result.band_structure(path, points=20, connected=True, parts=True)
    share = bands.q**2 / (bands.q**2).sum(axis=1)[:, None]
    np.testing.assert_allclose(bands.parts.longitudinal, share[:, [0, 2, 1]], atol=1e-6)


def test_atoms_without_elements():
    cell = build_crystal("sc", 2.5, elements="Ar")
    bare = mdapy.System(cell["positions"], cell.box).with_columns(mass=[40.0])
    parts = phonons(bare, Harmonic(), supercell=3).mode_parts([0.1, 0, 0])
    assert parts.elements is None
    np.testing.assert_allclose(parts.longitudinal.max(), 1)
    with pytest.raises(InvalidParameter, match="no atoms of"):
        parts.element("Ar")


def test_the_atoms_at_a_surface_turn_backward():
    # a Rayleigh wave: at the top of its ellipse an atom at the surface moves
    # against the wave, which tells whether the wave runs the right way
    slab = build_crystal("fcc", 3.615, elements="Cu", repeat=(1, 1, 5))
    matrix = slab.box.matrix.copy()
    matrix[2, 2] += 12.0
    slab = slab.with_box(matrix)
    result = phonons(slab, EAM.zhou(["Cu"]), supercell=(4, 4, 1))
    frames = [  # along +x
        result.displace([0.25, 0, 0], 0, 0.1, phase=-2 * np.pi * k / 24)
        for k in range(24)
    ]
    top = np.argmax(slab["positions.z"])
    u = np.array([f["displacement"][top] for f in frames])
    highest = np.argmax(u[:, 2])
    assert u[(highest + 1) % 24, 0] < u[highest - 1, 0] - 0.01
