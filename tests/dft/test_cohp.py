# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The crystal orbital Hamilton and overlap populations of the DFT, whose
kernel tests/properties/test_bonding.py checks on tight-binding models:
silicon's four bonds an atom alike, bonding below the gap and antibonding
above it, the same with Gaussians; unchanged by a shift of the origin, by an
atom wrapped into another cell and by a supercell with a mesh as much
coarser; the two spins of iron; the bonds of ultrasoft aluminium alike; the
errors."""

import os

import numpy as np
import pytest

import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.calculators._dft.calculator import HARTREE
from mdapy.errors import InvalidParameter
from mdapy.properties.electronic import CrystalOrbitalPopulations, electronic_structure
from mdapy.properties.phonons import primitive_cell

from dft import espresso, gpu, public

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

BOND = 5.431 * np.sqrt(3) / 4


@pytest.fixture(scope="module")
def folder():
    espresso.pseudo("Si_std.upf")
    return os.environ["MDAPY_PSEUDO_DIR"]


def silicon_dft(folder, kpoints=(4, 4, 4)):
    return DFT(encut=12 * HARTREE, kpoints=kpoints, smearing="fixed", tolerance=1e-10,
               pseudopotentials=folder)  # fmt: skip


@pytest.fixture(scope="module")
def silicon(folder):
    crystal = primitive_cell(build_crystal("diamond", 5.431, elements="Si"))
    return crystal, electronic_structure(crystal, silicon_dft(folder))


def test_silicon(silicon):
    """Four bonds from the first atom, alike, bonding (ICOHP < 0, ICOOP > 0);
    the states just above the gap antibonding; Gaussians on energies given
    hold the same integrals."""
    _, structure = silicon
    r = structure.cohp(2.5, 6)
    assert isinstance(r, CrystalOrbitalPopulations)
    assert r.pairs.shape == (4, 5) and r.pairs.dtype == np.int32
    assert (r.pairs[:, :2] == [0, 1]).all()
    np.testing.assert_allclose(r.distances, BOND, atol=1e-9)
    assert r.cohp.shape == (1, 4, len(r.energies)) == r.coop.shape
    assert r.icohp.shape == (1, 4) and (r.mesh == 6).all()
    print(f"\nSi: ICOHP {r.icohp[0]}, ICOOP {r.icoop[0]}, completeness "
          f"{r.completeness:.3f}, spilling {r.spilling:.4f}")  # fmt: skip
    np.testing.assert_allclose(r.icohp, r.icohp[0, 0], atol=1e-7)
    np.testing.assert_allclose(r.icoop, r.icoop[0, 0], atol=1e-8)
    assert r.icohp[0, 0] < -1.0 and r.icoop[0, 0] > 0.1
    assert 0 < r.spilling < 0.05 and 0 < r.completeness <= 1
    # the conduction bands up to 3 eV above the valence top antibonding
    above = (r.energies > 0.3) & (r.energies < 3.0)
    assert np.trapezoid(r.cohp[0, 0, above], r.energies[above]) > 0
    # the curves of Gaussians up to the middle of the gap hold the integral
    gaussian = structure.cohp(
        2.5, 6, sigma=0.05, energies=np.linspace(-14.0, 6.0, 2001)
    )
    np.testing.assert_array_equal(gaussian.icohp, r.icohp)
    below = gaussian.energies < 0.3
    assert np.trapezoid(
        gaussian.cohp[0, 0, below], gaussian.energies[below]
    ) == pytest.approx(r.icohp[0, 0], rel=0.02)


def test_invariances(silicon, folder):
    """A shift of the origin, an atom wrapped into another cell, and the
    supercell of two conventional cells with a mesh half as dense along the
    doubled vector: the same bonds."""
    crystal, structure = silicon
    ours = structure.cohp(2.5, 4).icohp[0]
    shifted = crystal.with_columns(positions=crystal["positions"] + [0.3, 0.1, -0.2])
    np.testing.assert_allclose(
        np.sort(
            electronic_structure(shifted, silicon_dft(folder)).cohp(2.5, 4).icohp[0]
        ),
        np.sort(ours),
        atol=2e-7,
    )
    x = crystal["positions"].copy()
    x[1] += crystal.box.matrix[0] - crystal.box.matrix[2]
    wrapped = crystal.with_columns(positions=x)
    r = electronic_structure(wrapped, silicon_dft(folder)).cohp(2.5, 4)
    np.testing.assert_allclose(np.sort(r.icohp[0]), np.sort(ours), atol=2e-7)
    cubic = build_crystal("diamond", 5.431, elements="Si")
    double = build_crystal("diamond", 5.431, elements="Si", repeat=(1, 1, 2))
    one = electronic_structure(cubic, silicon_dft(folder, (2, 2, 2))).cohp(2.5, 4)
    two = electronic_structure(double, silicon_dft(folder, (2, 2, 1))).cohp(
        2.5, (4, 4, 2)
    )
    assert len(one.pairs) == 16 and len(two.pairs) == 32
    np.testing.assert_allclose(one.icohp, one.icohp[0, 0], atol=1e-7)
    # the states taken stop at the lowest top of the bands, which the two
    # cells reach at energies a little apart
    print(f"\nSi: ICOHP {one.icohp[0, 0]:.6f} and {two.icohp.mean():.6f} eV")
    np.testing.assert_allclose(two.icohp, one.icohp[0, 0], rtol=2e-3)
    np.testing.assert_allclose(two.icoop, one.icoop[0, 0], rtol=2e-3)
    np.testing.assert_allclose(two.icohp, two.icohp[0, 0], atol=1e-7)


def test_the_spins_of_iron():
    """Collinear spin: each spin its own populations; without moments one
    set, both spins together."""
    files = {"Fe": espresso.pseudo("Fe_std.upf")}
    iron = primitive_cell(build_crystal("bcc", 2.83, elements="Fe"))
    options = dict(encut=25 * HARTREE, kpoints=(6, 6, 6), smearing="marzari-vanderbilt",
                   sigma=0.2, pseudopotentials=files)  # fmt: skip
    magnetic = electronic_structure(iron, DFT(**options, magmoms={"Fe": 2.5})).cohp(
        2.5, 8
    )
    plain = electronic_structure(iron, DFT(**options)).cohp(2.5, 8)
    assert magnetic.cohp.shape[0] == 2 and plain.cohp.shape[0] == 1
    assert len(plain.pairs) == 4  # the eight nearest neighbours, each pair once
    up, down = magnetic.icohp.mean(axis=1)
    print(f"\nFe: ICOHP up {up:.4f}, down {down:.4f}, without spin "
          f"{plain.icohp.mean():.4f} eV")  # fmt: skip
    assert abs(up - down) > 0.01
    np.testing.assert_allclose(plain.icohp, plain.icohp[0, 0], atol=1e-6)


def test_ultrasoft_aluminium():
    """The twelve nearest neighbours of ultrasoft aluminium of pslibrary, six
    pairs of an atom and its images, alike and bonding."""
    files = {"Al": public.path("Al.pbe-n-rrkjus_psl.1.0.0.UPF")}
    aluminium = primitive_cell(build_crystal("fcc", 4.04, elements="Al"))
    dft = DFT(encut=15 * HARTREE, kpoints=(6, 6, 6), smearing="marzari-vanderbilt",
              sigma=0.2, pseudopotentials=files)  # fmt: skip
    r = electronic_structure(aluminium, dft).cohp(3.0, 8)
    assert len(r.pairs) == 6 and (r.pairs[:, :2] == 0).all()
    print(f"\nAl US: ICOHP {r.icohp[0, 0]:.4f} eV, completeness {r.completeness:.3f}")
    np.testing.assert_allclose(r.icohp, r.icohp[0, 0], atol=1e-6)
    assert r.icohp[0, 0] < 0 and r.icoop[0, 0] > 0


def test_errors(silicon, folder):
    _, structure = silicon
    with pytest.raises(InvalidParameter, match="cutoff must be positive"):
        structure.cohp(0.0)
    with pytest.raises(InvalidParameter, match="sigma must be positive"):
        structure.cohp(2.5, sigma=0.0)
    with pytest.raises(
        InvalidParameter, match="bands must be more than the 8 functions"
    ):
        structure.cohp(2.5, bands=8)
    with pytest.raises(InvalidParameter, match="thinner than twice the cutoff"):
        structure.cohp(2.5, 1)
    with pytest.raises(InvalidParameter, match="no pair of atoms"):
        structure.cohp(1.0)
    gold = mdapy.System(np.zeros((1, 3)), mdapy.Box(np.eye(3) * 2.6), elements=["Au"])
    spinors = electronic_structure(
        gold,
        DFT(encut=10 * HARTREE, kpoints=(2, 2, 2), spin_orbit=True, symmetry=False,
            pseudopotentials={"Au": espresso.pseudo("pd-fr/Au-sp_r.upf")}),
    )  # fmt: skip
    with pytest.raises(InvalidParameter, match="no spinors"):
        spinors.cohp(3.0)
