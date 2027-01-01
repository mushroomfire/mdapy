# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The structure factors of crystals with the density of the DFT: silicon with each
kind of pseudopotential against the all-electron ones of WIEN2k with PBE and against
experiment, copper with two kinds against each other."""

import numpy as np
import pytest

import mdapy as mp
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.errors import InvalidParameter
from mdapy.properties.electronic import electronic_structure

from dft import espresso, gpu

_dft = gpu.device()

MOTT = 1 / (2 * np.pi**2 * 0.529177210903)  # Å

# X-ray structure factors in electrons per atom, with the Debye-Waller factor of
# B = 0.4632 Å^2: of experiment (Saka and Kato; Cummings and Hart) and of WIEN2k with PBE,
# from table S3 of the supplement of Tran et al., arXiv:1712.06508
SILICON = {
    (1, 1, 1): (10.6025, 10.6011),
    (2, 2, 0): (8.3881, 8.3881),
    (3, 1, 1): (7.6814, 7.6877),
    (2, 2, 2): (0.1820, 0.1641),
    (4, 0, 0): (6.9958, 7.0009),
    (3, 3, 1): (6.7264, 6.7112),
    (4, 2, 2): (6.1123, 6.1011),
    (3, 3, 3): (5.7806, 5.7688),
    (5, 1, 1): (5.7906, 5.7894),
    (4, 4, 0): (5.3324, 5.3247),
    (5, 3, 1): (5.0655, 5.0596),
    (6, 2, 0): (4.6707, 4.6666),
    (4, 4, 4): (4.1239, 4.1172),
    (8, 0, 0): (3.2485, 3.2518),
}


def electrons(bonding, indices, number):
    """(R,) the X-ray structure factors per cell, from those for electrons."""
    _, whole = bonding.structure_factors(indices)
    system = bonding.system
    fractions = system.box.to_fractional(np.asarray(system["positions"]))
    nuclei = number * np.exp(-2j * np.pi * (np.array(indices) @ fractions.T)).sum(1)
    k = np.linalg.norm(indices @ np.linalg.inv(system.box.matrix).T, axis=1)
    return np.abs(nuclei - whole * k**2 / MOTT), k


@pytest.mark.parametrize(
    "file, cutoffs, limit",
    [
        ("Si_std.upf", (900.0, None), 0.008),
        ("pslibrary/Si.pbe-n-rrkjus_psl.1.0.0.UPF", (600.0, 4800.0), 0.014),
        ("pslibrary/Si.pbe-n-kjpaw_psl.1.0.0.UPF", (600.0, 4800.0), 0.014),
    ],
)
def test_silicon(file, cutoffs, limit):
    silicon = build_crystal("diamond", 5.431, elements="Si")
    dft = DFT(
        cutoffs[0], ecutrho=cutoffs[1], kpoints=(5, 5, 5), smearing="fixed",
        pseudopotentials={"Si": espresso.pseudo(file)},
    )  # fmt: skip
    bonding = electronic_structure(silicon, dft).bonding_potential()
    indices = np.array(list(SILICON))
    found, k = electrons(bonding, indices, 14)
    # the phases of the two atoms: 8 a cell for even indices, 4 √2 for odd ones
    found *= np.exp(-0.4632 * k**2 / 4) / np.where(indices[:, 0] % 2, 32**0.5, 8)
    measured, wien = np.array(list(SILICON.values())).T
    print(
        f"\n{file}: from WIEN2k rms {np.sqrt(np.mean((found - wien) ** 2)):.4f}, largest"
        f" {np.abs(found - wien).max():.4f}; from experiment rms"
        f" {np.sqrt(np.mean((found - measured) ** 2)):.4f}"
    )
    assert np.abs(found - wien).max() < limit
    assert np.sqrt(np.mean((found - measured) ** 2)) < 0.012


def test_copper():
    """Of a norm-conserving and a PAW file, whose free atoms have different
    configurations, and of Elk 10.2.4, all electrons, with PBE."""
    copper = build_crystal("fcc", 3.615, elements="Cu")
    indices = np.array([(1, 1, 1), (2, 0, 0), (2, 2, 0), (3, 1, 1)])
    found = []
    for file, cutoffs in (
        ("Cu_std.upf", (1300.0, None)),
        ("sssp/Cu.paw.z_11.ld1.psl.v1.0.0-low.upf", (900.0, 7200.0)),
    ):
        dft = DFT(
            cutoffs[0], ecutrho=cutoffs[1], kpoints=(12, 12, 12), sigma=0.2,
            smearing="marzari-vanderbilt", pseudopotentials={"Cu": espresso.pseudo(file)},
        )  # fmt: skip
        bonding = electronic_structure(copper, dft).bonding_potential()
        found.append(electrons(bonding, indices, 29)[0] / 4)
    print(f"\nCu: NC {found[0].round(4)}, PAW {found[1].round(4)}")
    np.testing.assert_allclose(found[0], found[1], atol=0.018)
    elk = [21.7295, 20.4085, 16.7077, 14.7878]
    np.testing.assert_allclose(found[1], elk, atol=0.008)


def test_refused():
    """A charged cell has no potential of its own."""
    atom = mp.System([[0.0, 0.0, 0.0]], mp.Box(np.eye(3) * 4.0), elements="Si")
    dft = DFT(
        200.0, charge=1.0, smearing="fermi-dirac", sigma=0.1,
        pseudopotentials={"Si": espresso.pseudo("Si_std.upf")},
    )  # fmt: skip
    with pytest.raises(InvalidParameter, match="charged cell"):
        electronic_structure(atom, dft).bonding_potential()
