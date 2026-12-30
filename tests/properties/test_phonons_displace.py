# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Supercells displaced along the phonons: the energy of each mode, the patterns of
phonopy, the amplitude, the phase, the supercell, sums of modes, a soft mode that
leads to a lower structure, and the errors."""

import numpy as np
import pytest

import mdapy
from mdapy import units
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.errors import InvalidParameter
from mdapy.properties._phonons import _masses, _supercell
from mdapy.properties.phonons import phonons, primitive_cell
from mdapy.simulation import minimize

from . import phonopy_reference
from calculators.test_testing import Harmonic

WAVES = {
    (0.0, 0.0, 0.0): (1, 1, 1),
    (0.5, 0.0, 0.0): (2, 1, 1),
    (0.5, 0.5, 0.5): (2, 2, 2),
    (1 / 3, 1 / 3, 0.0): (3, 3, 1),
    (0.25, -0.5, 1.0): (4, 2, 1),
}


@pytest.fixture(scope="module")
def crystal():
    """Cu3Ni at rest and its phonons."""
    potential = EAM.zhou(["Cu", "Ni"])
    cell = build_crystal("l1_2", 3.6, elements=["Cu", "Ni"])
    cell = minimize(
        cell, potential, cell="full", max_force=1e-8, max_stress=1e-6, max_steps=5000
    ).system
    return cell, potential, phonons(cell, potential, supercell=4)


def displacements(system, cell, counts):
    return system["positions"] - _supercell(cell, np.diag(counts))["positions"]


@pytest.mark.parametrize("q", WAVES)
def test_the_energy_is_that_of_the_mode(crystal, q):
    cell, potential, result = crystal
    # force constants of a supercell that holds the waves are those of its atoms
    counts = WAVES[q]
    size = [max(k for k in (4, 6, 2 * n) if k % n == 0) for n in counts]
    result = phonons(cell, potential, supercell=size, displacement=1e-3)
    frequencies = result.frequencies(q)
    mass = np.tile(_masses(cell), int(np.prod(counts)))[:, None]
    rest = _supercell(cell, np.diag(counts))
    e0 = potential.compute(rest, ("energy",)).energy
    for mode in range(12):
        # both signs, as the energy has a term of the third order too
        moved = [result.displace(q, mode, 0.003, phase=phase) for phase in (0.0, np.pi)]
        assert len(moved[0]) == len(rest)
        np.testing.assert_allclose(moved[0].box.matrix, rest.box.matrix)
        u = displacements(moved[0], cell, counts)
        np.testing.assert_allclose(
            displacements(moved[1], cell, counts), -u, atol=1e-12
        )
        energy = np.mean([potential.compute(s, ("energy",)).energy for s in moved]) - e0
        omega = 2 * np.pi * frequencies[mode]  # rad/ps
        expected = 0.5 * omega**2 * (mass * u**2).sum() * units.AMU_A2_PER_PS2_TO_EV
        assert energy == pytest.approx(expected, rel=1e-3, abs=1e-9)
        largest = np.linalg.norm(u, axis=1).max()
        assert largest < 0.003 + 1e-12
        if all(2 * x % 1 == 0 for x in q):  # a wave that stands
            assert largest == pytest.approx(0.003)


def test_against_phonopy(crystal):
    pytest.importorskip("phonopy")
    cell, _, result = crystal
    theirs = phonopy_reference.of(result)
    for q, counts in WAVES.items():
        frequencies = result.frequencies(q)
        rest = _supercell(cell, np.diag(counts))
        fractional = rest.box.to_fractional(rest["positions"])
        theirs.run_modulations(np.diag(counts), [[q, k, 1.0, 0.0] for k in range(12)])
        order = phonopy_reference.matching(
            fractional, theirs.modulation.supercell.scaled_positions
        )
        waves = theirs.modulation.modulations[:, order].reshape(12, -1)
        for mode in range(12):
            u = displacements(result.displace(q, mode, 0.1), cell, counts).ravel()
            # in the space of the waves of the same frequency
            same = waves[np.abs(frequencies - frequencies[mode]) < 1e-3]
            space = np.concatenate([same.real, same.imag]).T
            rest_of = u - space @ np.linalg.lstsq(space, u, rcond=1e-10)[0]
            assert np.abs(rest_of).max() < 1e-9
            if len(same) == 1 and all(2 * x % 1 == 0 for x in q):
                theirs_u = same[0].real
                theirs_u = theirs_u * (u @ theirs_u) / (theirs_u @ theirs_u)
                np.testing.assert_allclose(u, theirs_u, atol=1e-9)


def test_the_phase_the_supercell_and_sums(crystal):
    cell, _, result = crystal
    q = (0.25, 0.0, 0.0)
    counts = (4, 1, 1)
    frames = [
        displacements(result.displace(q, 3, 0.1, phase=p), cell, counts)
        for p in np.linspace(0, 2 * np.pi, 41)
    ]
    np.testing.assert_allclose(frames[0], frames[-1], atol=1e-12)
    # over a period the atom that moves most goes as far as the amplitude
    reach = np.linalg.norm(frames, axis=2).max()
    assert 0.0995 < reach < 0.1 + 1e-12
    # a quarter of a period later the wave is one cell further back
    ahead = displacements(result.displace(q, 3, 0.1, phase=np.pi / 2), cell, counts)
    np.testing.assert_allclose(
        ahead, np.roll(frames[0], -len(cell), axis=0), atol=1e-12
    )
    # a longer supercell and one of a matrix hold the same wave
    longer = displacements(
        result.displace(q, 3, 0.1, supercell=(8, 2, 1)), cell, (8, 2, 1)
    ).reshape(8, 2, 4, 3)
    np.testing.assert_allclose(longer[:4, 0].reshape(-1, 3), frames[0], atol=1e-12)
    np.testing.assert_allclose(longer[4:], longer[:4], atol=1e-12)
    skewed = result.displace((0.5, 0.5, 0), 2, 0.1, supercell=[[1, 1, 0], [-1, 1, 0], [0, 0, 1]])  # fmt: skip
    assert len(skewed) == 2 * len(cell)
    whole = result.displace((0.5, 0.5, 0), 2, 0.1)
    np.testing.assert_allclose(
        skewed["positions"][:4] - cell["positions"],
        whole["positions"][:4] - cell["positions"],
        atol=1e-12,
    )
    # several modes at once: the sum of each
    both = result.displace(
        [(0.25, 0, 0), (0, 0.5, 0)], [3, 7], [0.1, 0.05], phase=[0.2, 0.0]
    )
    parts = [
        result.displace((0.25, 0, 0), 3, 0.1, phase=0.2, supercell=(4, 2, 1)),
        result.displace((0, 0.5, 0), 7, 0.05, supercell=(4, 2, 1)),
    ]
    np.testing.assert_allclose(
        displacements(both, cell, (4, 2, 1)),
        sum(displacements(part, cell, (4, 2, 1)) for part in parts),
        atol=1e-12,
    )
    # three modes of one frequency move the atom that moves most along x, y and z
    u = [
        displacements(result.displace((0, 0, 0), m, 0.1), cell, (1, 1, 1))
        for m in range(9, 12)
    ]
    most = int(np.argmax(np.linalg.norm(u[0], axis=1)))
    np.testing.assert_allclose(np.array(u)[:, most], 0.1 * np.eye(3), atol=1e-9)
    # how far each atom is from its place
    np.testing.assert_allclose(
        both["displacement"], displacements(both, cell, (4, 2, 1)), atol=1e-12
    )
    # the columns of the cell stay
    assert (np.array(both["element"]) == np.tile(np.array(cell["element"]), 8)).all()


def test_a_soft_mode_leads_to_a_lower_structure():
    # bcc nickel, not stable at the point N of the zone: its layers slip to hcp
    potential = EAM.zhou(["Ni"])
    bcc = minimize(
        build_crystal("bcc", 2.8, elements="Ni"),
        potential,
        cell="full",
        max_stress=1e-4,
    ).system
    cell = primitive_cell(bcc)
    result = phonons(cell, potential)
    n = [0.5, 0, 0]
    assert result.frequencies(n)[0] < -2.0
    energy = potential.compute(cell, ("energy",)).energy
    moved = result.displace(n, 0, 0.1)
    assert potential.compute(moved, ("energy",)).energy / 2 < energy - 1e-3
    lower = minimize(moved, potential, cell="full", max_steps=5000)
    hcp = minimize(
        build_crystal("hcp", 2.5, elements="Ni"), potential, cell="full", max_steps=5000
    )
    assert lower.energy / 2 == pytest.approx(hcp.energy / len(hcp.system), abs=1e-5)


def test_sheets_and_errors(crystal):
    graphene = build_crystal("graphene", 2.46, c=10.0, elements="C")
    sheet = primitive_cell(
        graphene.with_box(mdapy.Box(graphene.box.matrix, pbc=(1, 1, 0)))
    )
    flat = phonons(sheet, Harmonic(k=5.0, r0=1.42), supercell=3)
    moved = flat.displace([1 / 3, 1 / 3, 0], 5, 0.1)
    assert len(moved) == 18 and not moved.box.pbc[2]
    with pytest.raises(InvalidParameter, match="along its plane"):
        flat.displace([0, 0, 0.5], 0, 0.1)

    _, _, result = crystal
    for mode in (12, -1, 0.5, [], [[20]]):
        with pytest.raises(InvalidParameter, match="mode must be"):
            result.displace([0, 0, 0], mode, 0.1)
    with pytest.raises(InvalidParameter, match="q must be"):
        result.displace([0, 0], 0, 0.1)
    with pytest.raises(InvalidParameter, match="the same number of modes"):
        result.displace([0, 0, 0], [3, 4, 5], [0.1, 0.2])
    with pytest.raises(InvalidParameter, match="the same number of modes"):
        result.displace([[0, 0, 0], [0.5, 0, 0]], [3, 4, 5], 0.1)
    with pytest.raises(InvalidParameter, match="finite"):
        result.displace([0, 0, 0], 3, np.nan)
    with pytest.raises(InvalidParameter, match="whole waves"):
        result.displace([0.5, 0, 0], 3, 0.1, supercell=3)
    with pytest.raises(InvalidParameter, match="give the supercell"):
        result.displace([0.123, 0, 0], 3, 0.1)
