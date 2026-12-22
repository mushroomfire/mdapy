# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The hyperfine tensors of fields of the DFT: of the radicals CH3 and CN with
the PAW datasets of PSlibrary, against all-electron calculations in Gaussian
functions (PySCF 2.15, PBE, uncontracted aug-cc-pCVTZ with tight s functions,
without relativity); the molecule turned, the spin down, and with DFT+U the
occupations of the projector functions behind those of the orbital."""

import numpy as np
import pytest

import mdapy
from mdapy.calculators import DFT
from mdapy.errors import InvalidParameter
from mdapy.properties.electronic import electronic_structure

from dft import espresso, gpu, public

if gpu.module().device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

ANGLES = np.radians([0, 120, 240])
CH3 = np.vstack(
    [np.zeros(3), 1.079 * np.c_[np.cos(ANGLES), np.sin(ANGLES), 0 * ANGLES]]
)
FILES = {"C": "C.pbe-n-kjpaw_psl.1.0.0.UPF", "N": "N.pbe-n-kjpaw_psl.1.0.0.UPF",
         "H": "H.pbe-kjpaw_psl.1.0.0.UPF"}  # fmt: skip


def structure(elements, positions, moment=1, encut=600.0, **options):
    system = mdapy.System(
        np.asarray(positions) + 3.51, np.eye(3) * 7.0, elements=list(elements)
    )
    files = {e: public.path(FILES[e]) for e in set(elements)}
    dft = DFT(
        encut, pseudopotentials=files, kpoints=(1, 1, 1), smearing="fixed",
        total_magnetization=moment, **options,
    )  # fmt: skip
    return electronic_structure(system, dft)


def test_methyl():
    r = structure("CHHH", CH3).hyperfine()
    assert r.isotopes == ("13C", "1H", "1H", "1H") and r.spin == pytest.approx(
        0.5, abs=1e-6
    )
    # MHz, all-electron: 68.2 and 166.3 / 2 along the plane; -64.3 (-40.3, 3.0, 37.3)
    assert r.isotropic[0] == pytest.approx(68.2, abs=5.0)
    np.testing.assert_allclose(
        np.linalg.eigvalsh(r.dipolar[0]), [-83.1, -83.1, 166.3], rtol=0.02
    )
    np.testing.assert_allclose(r.isotropic[1:], -64.3, atol=2.0)
    for tensor in r.dipolar[1:]:
        np.testing.assert_allclose(
            np.linalg.eigvalsh(tensor), [-40.3, 3.0, 37.3], atol=1.0
        )
    assert r.core[0] < -80 and not r.core[1:].any()
    np.testing.assert_allclose(np.abs(r.axes[0, 2]), [0, 0, 1], atol=1e-3)
    # turned about [111], and with the spin down
    turned = structure("CHHH", CH3[:, [2, 0, 1]], moment=-1).hyperfine({"H": "2H"})
    np.testing.assert_allclose(turned.principal[0], r.principal[0], atol=1.0)
    np.testing.assert_allclose(np.abs(turned.axes[0, 2]), [1, 0, 0], atol=1e-3)
    ratio = turned.g_factors[1] / r.g_factors[1]
    np.testing.assert_allclose(turned.isotropic[1:], ratio * r.isotropic[1:], atol=0.2)


def test_cyanide():
    r = structure("CN", [[0, 0, 0], [0, 0, 1.1718]]).hyperfine()
    # all-electron: 505.0 with 122.7 along the bond, and -12.3 with 43.9
    assert r.isotropic[0] == pytest.approx(505.0, abs=15.0)
    assert r.isotropic[1] == pytest.approx(-12.3, abs=4.0)
    np.testing.assert_allclose(
        r.principal[:, 2] - r.isotropic, [122.7, 43.9], rtol=0.03
    )


def test_with_hubbard():
    # a U of nearly nothing changes the layout of the occupations, not the field
    positions = [[0, 0, 0], [0, 0, 1.1718]]
    free = structure("CN", positions, encut=500.0).hyperfine()
    held = structure(
        "CN", positions, encut=500.0, hubbard={"N": ("2P", 1e-5)}
    ).hyperfine()
    np.testing.assert_allclose(held.tensor, free.tensor, atol=0.3)


def test_methyl_with_hse06():
    r = structure("CHHH", CH3, functional="hse").hyperfine()
    # MHz, all-electron with HSE06: 74.8 for 13C, the core more than with PBE (-97)
    assert r.isotropic[0] == pytest.approx(74.8, abs=12.0)
    assert -125 < r.core[0] < -100 and not r.core[1:].any()
    np.testing.assert_allclose(
        np.linalg.eigvalsh(r.dipolar[0]), [-83.1, -83.1, 166.3], rtol=0.05
    )  # of PBE


def test_after_a_restart():
    """The bands of a run stay in the calculator for the next: the tensors are
    those of a calculator that starts anew, at both positions."""
    files = {e: public.path(FILES[e]) for e in "CH"}

    def dft(restart):
        return DFT(500.0, pseudopotentials=files, kpoints=(1, 1, 1), smearing="fixed",
                   total_magnetization=1, restart=restart)  # fmt: skip

    kept = dft(True)
    for stretch in (1.0, 1.02):
        system = mdapy.System(
            stretch * CH3 + 3.51, np.eye(3) * 7.0, elements=["C", "H", "H", "H"]
        )
        found = electronic_structure(system, kept).hyperfine()
        new = electronic_structure(system, dft(False)).hyperfine()
        np.testing.assert_allclose(found.tensor, new.tensor, atol=0.3)


def test_refusals():
    with pytest.raises(InvalidParameter, match="collinear spins"):
        system = mdapy.System(np.full((1, 3), 2.5), np.eye(3) * 5, elements=["C"])
        dft = DFT(
            400.0,
            pseudopotentials={"C": espresso.pseudo("C_std.upf")},
            kpoints=(1, 1, 1),
        )
        electronic_structure(system, dft).hyperfine()
