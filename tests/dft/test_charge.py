# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The charge of a cell on the processor: the electrons it leaves, and the
energy of one point charge in its uniform background by the Ewald sum of the
ions, the Madelung energy -alpha q^2 / (2 L) of a simple cubic lattice, which
the charged cells on the GPU are compared with (test_charged_cells)."""

from types import SimpleNamespace

import numpy as np
import pytest

from mdapy.calculators._dft import ewald
from mdapy.calculators._dft.calculator import _electrons
from mdapy.errors import InvalidParameter

# of a simple cubic lattice of point charges in a uniform background
MADELUNG = 2.8372974794806


def test_the_electrons_of_a_charged_cell():
    pseudos = [SimpleNamespace(valence=4.0), SimpleNamespace(valence=5.0)]
    kinds = [0, 0, 1]
    neutral = _electrons(pseudos, kinds, 0.0)
    assert neutral == float(sum(pseudos[k].valence for k in kinds)) == 13.0
    assert _electrons(pseudos, kinds, -1.0) == 14.0
    assert _electrons(pseudos, kinds, 0.25) == 12.75
    for charge in (13.0, 14.5):
        with pytest.raises(
            InvalidParameter,
            match=f"charge = {charge:g} leaves no electrons: the atoms have 13 valence",
        ):
            _electrons(pseudos, kinds, charge)


@pytest.mark.parametrize(("charge", "length"), [(1.0, 7.0), (-2.0, 11.5), (0.5, 20.0)])
def test_a_point_charge_in_its_background(charge, length):
    """The Madelung energy, wherever the charge is in the cell; its strain
    derivative that of -alpha q^2 / (2 L) of a cube under each strain."""
    cell = np.eye(3) * length
    expected = -MADELUNG * charge**2 / (2 * length)
    for position in ([0.0, 0.0, 0.0], [1.3, -0.4, 5.1]):
        energy, forces, strain = ewald.ewald(cell, [position], [charge], True, True)
        assert energy == pytest.approx(expected, abs=1e-12)
        np.testing.assert_allclose(forces, 0.0, atol=1e-12)
        # E of the volume alone for a cube: dE/d epsilon_aa = -E / 3
        np.testing.assert_allclose(strain, -expected / 3 * np.eye(3), atol=1e-12)
