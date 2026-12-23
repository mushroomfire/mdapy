# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Phonons.infrared_intensities: of a bent molecule whose charges change with
its bonds, the squared change of its dipole along each mode, by differences;
of zincblende and of a linear symmetric molecule, what symmetry leaves and
the values in closed form; the sum over all modes."""

import numpy as np
import pytest

from mdapy import Box, System
from mdapy.errors import InvalidParameter
from mdapy.properties.phonons import Phonons

ONE = np.eye(3, dtype=int)


def springs(positions, pairs):
    """(n, n, 3, 3) force constants of springs k along and t across pairs."""
    out = np.zeros((len(positions),) * 2 + (3, 3))
    for i, j, k, t in pairs:
        u = positions[j] - positions[i]
        u = u / np.linalg.norm(u)
        block = k * np.outer(u, u) + t * (np.eye(3) - np.outer(u, u))
        out[i, i] += block
        out[j, j] += block
        out[i, j] -= block
        out[j, i] -= block
    return out


def molecule(positions, masses, pairs, elements):
    system = System(positions, Box(20.0 * np.eye(3)), elements=elements)
    return Phonons(system, ONE, springs(positions, pairs), np.asarray(masses))


def test_the_change_of_the_dipole_along_the_modes():
    """A bent molecule in a general orientation, the charge of each hydrogen
    0.3 + 0.4 (d - 1) + 0.2 (d' - 1) e, d Å its bond and d' that of the
    other: neutral, as the oxygen takes them."""
    positions = np.array([[9.0, 9.0, 9.0], [9.8, 9.5, 9.1], [8.4, 9.7, 9.3]])
    masses = np.array([15.999, 1.008, 1.008])

    def dipole(x):
        bonds = x[1:] - x[0]
        longer = np.linalg.norm(bonds, axis=1) - 1.0
        charge = 0.3 + 0.4 * longer + 0.2 * longer[::-1]
        return charge @ bonds

    step = 1e-4
    born = np.zeros((3, 3, 3))
    for a in range(3):
        for g in range(3):
            moved = np.zeros((3, 3))
            moved[a, g] = step
            born[a, :, g] = (dipole(positions + moved) - dipole(positions - moved)) / (2 * step)  # fmt: skip
    assert np.abs(born - born.transpose(0, 2, 1)).max() > 0.01  # which index is which
    ph = molecule(positions, masses, [(0, 1, 40.0, 1.0), (0, 2, 40.0, 1.0), (1, 2, 6.0, 0.5)], ["O", "H", "H"])  # fmt: skip
    intensities = ph.infrared_intensities(born)
    assert intensities.shape == (9,) and intensities.dtype == np.float64
    frequencies, vectors = ph.modes([0.0, 0.0, 0.0])
    assert np.diff(frequencies[-3:]).min() > 1.0  # the vibrations apart
    for mode in range(9):
        along = vectors[mode].real / np.sqrt(masses)[:, None]
        norm = np.linalg.norm(vectors[mode].real)
        assert norm == pytest.approx(1.0, abs=1e-12)  # D is real at Γ
        change = (dipole(positions + step * along) - dipole(positions - step * along)) / (2 * step)  # fmt: skip
        assert intensities[mode] == pytest.approx(change @ change, abs=1e-8)
    assert intensities[-3:].max() > 0.01
    # the modes are complete: sum_s I_s = sum_a |Z_a|^2 / m_a
    total = ((born**2).sum(axis=(1, 2)) / masses).sum()
    assert intensities.sum() == pytest.approx(total, rel=1e-12)


def test_zincblende():
    """Three acoustic modes without a dipole, three optical ones of one
    frequency, each of them of Z^2 / mu, mu the reduced mass."""
    cell = 2.18 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=float)
    positions = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ cell
    masses = np.array([28.085, 12.011])
    constants = np.zeros((2, 2, 3, 3))
    constants[0, 0] = constants[1, 1] = 30.0 * np.eye(3)
    constants[0, 1] = constants[1, 0] = -30.0 * np.eye(3)
    ph = Phonons(System(positions, Box(cell), elements=["Si", "C"]), ONE, constants, masses)  # fmt: skip
    born = np.array([2.7 * np.eye(3), -2.7 * np.eye(3)])
    expected = 2.7**2 * (1 / masses).sum()
    np.testing.assert_allclose(ph.infrared_intensities(born), [0, 0, 0, *[expected] * 3], atol=1e-12)  # fmt: skip
    # the correction of a polar crystal has no part in the modes at Γ
    polar = ph.with_dielectric(6.9 * np.eye(3), born)
    np.testing.assert_allclose(polar.infrared_intensities(born), ph.infrared_intensities(born), atol=1e-12)  # fmt: skip


def test_a_linear_symmetric_molecule():
    """O-C-O: the stretch in which both oxygens move against each other is
    silent, the other of 2 Z^2 / m_O' with Z of an oxygen along the axis, by
    the masses, the two bending modes alike of that across it."""
    positions = np.array([[10.0, 10.0, 10.0], [10.0, 10.0, 11.16], [10.0, 10.0, 8.84]])
    masses = np.array([12.011, 15.999, 15.999])
    ph = molecule(positions, masses, [(0, 1, 90.0, 0.0), (0, 2, 90.0, 0.0), (1, 2, 8.0, 0.0)], ["C", "O", "O"])  # fmt: skip
    across, along = 0.6, 2.4
    oxygen = -0.5 * np.diag([across, across, along])
    born = np.array([-2 * oxygen, oxygen, oxygen])
    # springs along the axis alone leave the stretches: the last two modes
    intensities = ph.infrared_intensities(born)
    frequencies = ph.frequencies([0.0, 0.0, 0.0])
    silent, active = -2, -1
    assert frequencies[silent] == pytest.approx(
        np.sqrt((90.0 + 2 * 8.0) / masses[1]) * 15.6333, rel=1e-4
    )
    assert intensities[silent] == pytest.approx(0.0, abs=1e-12)
    # the carbon against both oxygens: 1/mu = 1/m_C + 1/(2 m_O)
    expected = along**2 * (1 / masses[0] + 1 / (2 * masses[1]))
    assert intensities[active] == pytest.approx(expected, rel=1e-12)
    # the modes across the axis, all of zero frequency here, share the rest
    rest = 2 * across**2 * (1 / masses[0] + 1 / (2 * masses[1]))
    assert intensities[:-2].sum() == pytest.approx(rest, rel=1e-10)


def test_the_shape_of_the_charges():
    positions = np.array([[10.0, 10.0, 10.0], [10.0, 10.0, 11.0]])
    ph = molecule(positions, [1.0, 2.0], [(0, 1, 1.0, 0.0)], ["H", "H"])
    for wrong in (np.eye(3), np.zeros((3, 3, 3)), np.full((2, 3, 3), np.nan)):
        with pytest.raises(InvalidParameter, match="born_charges"):
            ph.infrared_intensities(wrong)
