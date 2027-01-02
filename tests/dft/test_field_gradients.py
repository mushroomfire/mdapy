# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The electric field gradients of fields of the DFT: of N2, NH3 and CN with the
PAW datasets of PSlibrary, against all-electron calculations in Gaussian functions
(PySCF 2.15, PBE, uncontracted aug-cc-pCVQZ, without relativity); the molecule
turned; DFT+U, noncollinear spins, r2SCAN; the ion NH4+, whose nitrogen atom
feels nothing; and a hexagonal crystal without symmetry and repeated."""

import numpy as np
import pytest

import mdapy
from mdapy.calculators import DFT
from mdapy.errors import InvalidParameter
from mdapy.properties.electronic import electronic_structure

from dft import espresso, gpu, public

if gpu.module().device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

FILES = {"C": "C.pbe-n-kjpaw_psl.1.0.0.UPF", "N": "N.pbe-n-kjpaw_psl.1.0.0.UPF",
         "H": "H.pbe-kjpaw_psl.1.0.0.UPF"}  # fmt: skip
ANGLES = np.radians([0, 120, 240])
NH3 = np.vstack([np.zeros(3), np.c_[0.9377 * np.cos(ANGLES), 0.9377 * np.sin(ANGLES),
                                    np.full(3, 0.3816)]])  # fmt: skip
N2 = np.array([[0, 0, 0], [0, 0, 1.0977]])
CN = np.array([[0, 0, 0], [0, 0, 1.1718]])


def gradients(elements, positions, encut=600.0, box=7.0, **options):
    system = mdapy.System(
        np.asarray(positions) + box / 2 + 0.01, np.eye(3) * box, elements=list(elements)
    )
    files = {e: public.path(FILES[e]) for e in set(elements)}
    options = {"smearing": "fixed"} | options
    dft = DFT(encut, pseudopotentials=files, kpoints=(1, 1, 1), **options)
    return electronic_structure(system, dft).field_gradients()


def test_molecules():
    # V/Å^2, all-electron: N2 -111.2, NH3 -82.8 and H 38.0 (asymmetry 0.130)
    found = gradients("NN", N2)
    assert found.isotopes == ("14N", "14N")
    np.testing.assert_allclose(found.principal[:, 2], -111.2, rtol=0.09)
    np.testing.assert_allclose(found.asymmetry, 0, atol=1e-3)
    np.testing.assert_allclose(np.abs(found.axes[:, 2, 2]), 1, atol=1e-6)
    np.testing.assert_allclose(
        found.coupling, 2.41799 * 0.02044 * found.principal[:, 2], rtol=5e-3
    )
    found = gradients("NHHH", NH3)
    assert found.principal[0, 2] == pytest.approx(-82.8, rel=0.03)
    assert found.asymmetry[0] < 0.01
    np.testing.assert_allclose(found.principal[1:, 2], 38.0, rtol=0.04)
    np.testing.assert_allclose(found.asymmetry[1:], 0.130, atol=0.01)
    # turned: the same values along other axes
    q, _ = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))
    turned = gradients("NHHH", NH3 @ q)
    np.testing.assert_allclose(turned.principal, found.principal, atol=0.3)
    np.testing.assert_allclose(turned.tensor[0], q.T @ found.tensor[0] @ q, atol=0.3)


def test_an_ion_with_nothing_at_its_center():
    corners = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    positions = np.vstack([np.zeros(3), 1.03 / np.sqrt(3) * corners])
    found = gradients("NHHHH", positions, charge=1)
    np.testing.assert_allclose(found.tensor[0], 0, atol=0.02)
    np.testing.assert_allclose(found.principal[1:, 2], found.principal[1, 2], atol=0.02)
    assert found.principal[1, 2] > 20
    np.testing.assert_allclose(found.asymmetry[1:], 0, atol=1e-3)
    along = np.abs(np.einsum("ia,ia->i", found.axes[1:, 2], corners / np.sqrt(3)))
    np.testing.assert_allclose(along, 1, atol=1e-6)


def test_spins_and_hubbard():
    # the field of two collinear spins, of spinors without spin-orbit coupling
    # and of a U of nearly nothing, whose occupations lie otherwise
    options = dict(encut=500.0, smearing="gaussian", sigma=0.05)
    two = gradients("CN", CN, magmoms=[0.5, 0.5], **options)
    four = gradients("CN", CN, magmoms=[[0.5, 0, 0], [0.5, 0, 0]], **options)
    np.testing.assert_allclose(four.tensor, two.tensor, atol=0.3)
    held = gradients(
        "CN", CN, magmoms=[0.5, 0.5], hubbard={"N": ("2P", 1e-5)}, **options
    )
    np.testing.assert_allclose(held.tensor, two.tensor, atol=0.3)
    # of an even number of electrons as without spins
    np.testing.assert_allclose(
        gradients("NN", N2, encut=500.0, total_magnetization=0).tensor,
        gradients("NN", N2, encut=500.0).tensor,
        atol=0.3,
    )


@pytest.mark.parametrize("functional", [None, "r2scan"])
def test_a_hexagonal_crystal(functional):
    # diamond in the stacking of wurtzite, stretched along the axis
    a, c = 2.52, 4.3
    cell = np.array([[a, 0, 0], [-a / 2, a * np.sqrt(0.75), 0], [0, 0, c]])
    sites = np.array([[1/3, 2/3, 0.0], [2/3, 1/3, 0.5], [1/3, 2/3, 0.375], [2/3, 1/3, 0.875]])  # fmt: skip
    found = []
    for repeat, symmetry in ((1, None), (1, False), (2, None)):
        large = cell * np.array([1, 1, repeat])[:, None]
        x = np.vstack([(sites + [0, 0, k]) @ cell for k in range(repeat)])
        system = mdapy.System(x, large, elements=["C"] * len(x))
        dft = DFT(
            500.0, pseudopotentials={"C": public.path(FILES["C"])}, symmetry=symmetry,
            kpoints=(4, 4, 4 // repeat), smearing="fixed", functional=functional,
        )  # fmt: skip
        found.append(electronic_structure(system, dft).field_gradients())
    one, whole, two = found
    assert one.isotopes == ("C",) * 4 and np.isnan(one.coupling).all()
    size = np.abs(one.principal[0, 2])
    assert size > 1
    np.testing.assert_allclose(one.principal[:, 2], one.principal[0, 2], atol=1e-2)
    np.testing.assert_allclose(one.asymmetry, 0, atol=1e-3)
    np.testing.assert_allclose(whole.tensor, one.tensor, atol=5e-3 * size)
    np.testing.assert_allclose(two.tensor[:4], one.tensor, atol=5e-3 * size)


def test_refusals():
    system = mdapy.System(np.full((1, 3), 2.5), np.eye(3) * 5, elements=["C"])
    files = {"C": espresso.pseudo("C_std.upf")}
    dft = DFT(400.0, pseudopotentials=files, kpoints=(1, 1, 1))
    with pytest.raises(InvalidParameter, match="take PAW datasets"):
        electronic_structure(system, dft).field_gradients()
