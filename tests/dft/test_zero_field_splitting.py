# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The zero-field splitting of the DFT's orbitals: of O2 and CH2 in boxes, the
axes along those of the molecule, its turning, the spin down, against the
published spin-spin parts of ab initio wavefunctions and the measured D and
E of CH2; the refusals. The integrals, and PyZFS, on orbitals of Gaussians in
tests/properties/test_zero_field.py and test_zero_field_pyzfs.py."""

import numpy as np
import pytest

import mdapy
from mdapy.calculators import DFT
from mdapy.errors import InvalidParameter
from mdapy.properties.electronic import electronic_structure

from dft import espresso, gpu

if gpu.module().device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

CM = 29979.2458  # MHz in 1/cm
O2 = np.array([[0.0, 0.0, -0.60375], [0.0, 0.0, 0.60375]])
ANGLE = np.radians(133.93) / 2  # CH2, 1.0753 Å
CH2 = 1.0753 * np.array([[0, 0, 0], [np.sin(ANGLE), 0, np.cos(ANGLE)],
                         [-np.sin(ANGLE), 0, np.cos(ANGLE)]])  # fmt: skip


def splitting(elements, positions, moment=2, paw=False):
    box = np.diag([6.0, 6.5, 6.0])
    system = mdapy.System(positions + 3.1, box, elements=elements)
    files = {e: espresso.pseudo(f"{e}_std.upf") for e in set(elements)}
    if paw:
        files["C"] = espresso.pseudo("sssp/C.pbe-n-kjpaw_psl.1.0.0.UPF")
    dft = DFT(
        700.0, pseudopotentials=files, kpoints=(1, 1, 1), smearing="fixed",
        total_magnetization=moment,
    )  # fmt: skip
    structure = electronic_structure(system, dft)
    assert structure.magnetization().integral() == pytest.approx(moment, abs=1e-6)
    return structure.zero_field_splitting()


def test_oxygen():
    r = splitting(["O", "O"], O2)
    assert r.spin == 1.0 and 2.0 < r.spin_squared < 2.02
    np.testing.assert_allclose(np.abs(r.axes[2]), [0, 0, 1], atol=1e-3)
    assert abs(r.E) < 1e-3 * r.D
    assert np.trace(r.tensor) == pytest.approx(0.0, abs=1e-6)
    # 1.52 1/cm of the two unpaired electrons of the Hartree-Fock determinant
    # (Gilka 2008, table 3.1), of which the pseudo-orbitals of oxygen keep 87 %
    alone = 1.5 * np.linalg.eigvalsh(r.unpaired)[-1] / CM
    assert alone == pytest.approx(0.87 * 1.52, rel=0.06)
    assert alone < r.D / CM < 1.8
    # turned with its axis along x, and with the spin down
    turned = splitting(["O", "O"], O2[:, [2, 1, 0]], moment=-2)
    np.testing.assert_allclose(np.abs(turned.axes[2]), [1, 0, 0], atol=1e-3)
    assert turned.D == pytest.approx(r.D, rel=2e-3)


def test_methylene():
    r = splitting(["C", "H", "H"], CH2)
    # its electrons in the orbital p_y normal to the plane and in that along the
    # bisector, z: D along H-H, as of the two p orbitals of the linear molecule
    np.testing.assert_allclose(np.abs(r.axes[2]), [1, 0, 0], atol=1e-3)
    # measured 0.778 and 0.040 1/cm, nearly all of it spin-spin (Sears et al.
    # 1982): the unpaired electrons alone below, the determinant above
    alone = 1.5 * np.linalg.eigvalsh(r.unpaired)[-1] / CM
    assert 0.70 < alone < 0.778 < r.D / CM < 0.93
    assert r.E / CM == pytest.approx(0.045, abs=0.01)


def test_refusals():
    # the closed shell of H2, and carbon of PAW
    hydrogen = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.75]])
    with pytest.raises(InvalidParameter, match="a spin below 1"):
        splitting(["H", "H"], hydrogen, moment=0)
    with pytest.raises(InvalidParameter, match="norm-conserving"):
        splitting(["C", "H", "H"], CH2, paw=True)
