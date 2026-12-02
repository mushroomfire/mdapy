# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""ElectronicStructure.phonons, phonons by density-functional perturbation
theory on the wave vectors of a supercell: against the phonons of atoms
displaced in that supercell with the same calculator and the same wave
vectors of the electrons, of silicon and of aluminium; with and without the
symmetry of the crystal; the splitting of the longitudinal mode of SiC with
its dielectric response; the wave vectors it asks for, and how the failures
of the run reach the caller."""

import math
import warnings

import numpy as np
import pytest

import mdapy
from mdapy import units
from mdapy.calculators import DFT
from mdapy.calculators._dft import scf
from mdapy.errors import CalculationFailed, InvalidParameter
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import Phonons, phonons

from dft import espresso, gpu

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

HARTREE = 27.211386245988
FCC = 0.5 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=float)
# the wave vectors of the supercell of two cells a side
COMMENSURATE = np.array([[0, 0, 0], [0.5, 0, 0], [0.5, 0.5, 0], [0.5, 0.5, 0.5]])


def crystal(a, positions, elements):
    cell = a * FCC
    return mdapy.System(
        np.asarray(positions) @ cell, mdapy.Box(cell), elements=elements
    )


def calculator(elements, cutoff, kpoints, **settings):
    files = {e: espresso.pseudo(f"{e}_std.upf") for e in elements}
    return DFT(cutoff * HARTREE, kpoints=kpoints, pseudopotentials=files, tolerance=1e-10, **settings)  # fmt: skip


@pytest.fixture(scope="module")
def silicon():
    """Silicon and its phonons on the wave vectors of 2 x 2 x 2 cells, the
    electrons on 4 x 4 x 4."""
    system = crystal(5.43, [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]], ["Si", "Si"])
    structure = electronic_structure(
        system, calculator(["Si"], 8.0, (4, 4, 4), smearing="fixed")
    )
    return system, structure, structure.phonons(2)


def test_silicon_against_displacements(silicon):
    system, structure, found = silicon
    assert isinstance(found, Phonons)
    np.testing.assert_array_equal(found.supercell, 2 * np.eye(3))
    assert found.force_constants.shape == (2, 16, 3, 3)
    # the same wave vectors of the electrons in the supercell: 2 x 2 x 2
    displaced = phonons(
        system, calculator(["Si"], 8.0, (2, 2, 2), smearing="fixed"), supercell=2,
        displacement=0.01,
    )  # fmt: skip
    ours, theirs = found.frequencies(COMMENSURATE), displaced.frequencies(COMMENSURATE)
    assert 14.0 < ours[0, -1] < 17.0  # the optical modes at Gamma, THz
    # displacements of 0.01 Å leave the anharmonic part of the forces, 1e-3 of them
    np.testing.assert_allclose(ours, theirs, atol=0.02)
    np.testing.assert_allclose(
        found.force_constants, displaced.force_constants, atol=2e-3
    )
    # a translation costs nothing
    np.testing.assert_allclose(ours[0, :3], 0.0, atol=1e-4)
    np.testing.assert_allclose(found.force_constants.sum(axis=1), 0.0, atol=1e-10)
    # between the wave vectors of the supercell both interpolate alike
    q = np.array([[0.1, 0.2, 0.3], [0.25, 0.0, 0.0]])
    np.testing.assert_allclose(found.frequencies(q), displaced.frequencies(q), atol=0.03)  # fmt: skip


def test_without_symmetry(silicon):
    """Every wave vector of the mesh up to time reversal solved, against
    three of them carried to the others by the operations of the crystal."""
    _, structure, found = silicon
    whole = structure.phonons(2, symmetry=False)
    q = np.vstack([COMMENSURATE, [[0.1, 0.2, 0.3]]])
    np.testing.assert_allclose(whole.frequencies(q), found.frequencies(q), atol=2e-4)
    np.testing.assert_allclose(whole.force_constants, found.force_constants, atol=2e-5)


def test_aluminium_against_displacements():
    """A metal: the occupations of its perturbed bands, and the supercell
    of the displacements with the same smearing."""
    system = crystal(4.05, [[0.0, 0.0, 0.0]], ["Al"])
    settings = dict(smearing="marzari-vanderbilt", sigma=0.5)
    structure = electronic_structure(system, calculator(["Al"], 8.0, (6, 6, 6), **settings))  # fmt: skip
    found = structure.phonons(2)
    displaced = phonons(
        system, calculator(["Al"], 8.0, (3, 3, 3), **settings), supercell=2, displacement=0.01
    )  # fmt: skip
    ours, theirs = found.frequencies(COMMENSURATE), displaced.frequencies(COMMENSURATE)
    assert ours[1, -1] > 5.0  # the longitudinal mode at X, THz
    np.testing.assert_allclose(ours, theirs, atol=0.02)


def test_the_longitudinal_mode_of_a_polar_crystal():
    """SiC: at Gamma the response holds no field, and the three optical modes
    are one; with the dielectric response of the same bands the longitudinal
    one rises by 4 pi Z*^2 / (eps Omega mu) in the square of its frequency."""
    system = crystal(4.36, [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]], ["Si", "C"])
    structure = electronic_structure(
        system, calculator(["Si", "C"], 12.0, (4, 4, 4), smearing="fixed")
    )
    found = structure.phonons(2)
    optical = found.frequencies([0.0, 0.0, 0.0])[3:]
    np.testing.assert_allclose(optical, optical[0], atol=1e-4)
    response = structure.dielectric(4)
    # at 12 hartree, far below what carbon needs, the charges of the two
    # atoms (2.35 and -3.44) do not sum to zero: their mean taken from each,
    # the sum rule of a translation
    born = response.born_charges - response.born_charges.mean(axis=0)
    assert np.abs(response.born_charges.mean(axis=0)).max() < 0.7
    polar = found.with_dielectric(response.epsilon, born)
    along = polar.frequencies([0.0, 0.0, 0.0], direction=[1.0, 0.0, 0.0])
    np.testing.assert_allclose(along[3:5], optical[0], atol=1e-4)
    charge = born[0, 0, 0]
    assert 2.0 < charge < 3.5
    masses = mdapy.elements.atomic_masses(["Si", "C"])
    reduced = masses[0] * masses[1] / masses.sum()
    volume = abs(np.linalg.det(system.box.matrix))
    # e^2 / (4 pi eps0) = 14.3996 eV Å; eV / (Å^2 amu) to THz^2
    rise = 4 * math.pi * 14.39964547842567 * charge**2
    rise /= response.epsilon[0, 0] * volume * reduced
    rise /= units.AMU_A2_PER_PS2_TO_EV * (2 * math.pi) ** 2
    assert along[5] ** 2 - optical[0] ** 2 == pytest.approx(rise, rel=2e-3)
    assert along[5] - optical[0] > 3.0  # THz


def test_the_wave_vectors_and_the_failures(silicon, monkeypatch):
    """The wave vectors asked of the calculator, the default mesh of the
    electrons, and how the failures of the run reach the caller."""
    system, structure, _ = silicon
    dft = calculator(["Si"], 8.0, (4, 4, 4), smearing="fixed")
    seen = []

    def record(fixed, counts, q, **kwargs):
        seen.append((np.asarray(counts).tolist(), np.asarray(q).tolist()))
        return np.zeros((6, 6), dtype=complex)

    with monkeypatch.context() as m:
        m.setattr(DFT, "_dynamical", lambda self, *a, **k: record(*a, **k))
        structure.phonons((2, 1, 1), symmetry=False)
        structure.phonons(2, mesh=(3, 3, 3), symmetry=False)
    # (0, 0, 0) and (1/2, 0, 0) on the mesh of the field; then the eight wave
    # vectors of two cells a side, each its own opposite, on the mesh given
    assert seen[:2] == [([4, 4, 4], [0.0, 0.0, 0.0]), ([4, 4, 4], [0.5, 0.0, 0.0])]
    assert [s[0] for s in seen[2:]] == [[3, 3, 3]] * 8
    assert seen[-1][1] == [0.5, 0.5, 0.5]
    for words, arguments in [
        ("supercell must be", dict(supercell=0)),
        ("supercell must be", dict(supercell=(2, 2))),
        ("mesh must be", dict(supercell=2, mesh=0)),
    ]:
        with pytest.raises(InvalidParameter, match=words):
            structure.phonons(**arguments)

    def failing(**result):
        def run(*args, **kwargs):
            if "error" in result:
                raise result["error"]
            return {"unconverged": np.array([0]), "phonon_converged": True, "phonon_residual": 0.0,
                    "dynamical": np.zeros((6, 6), dtype=complex), **result}  # fmt: skip

        return run

    for result, kind, words in [
        ({"error": ValueError("phonon takes none of dipole yet")}, InvalidParameter, "dipole"),
        ({"error": RuntimeError("the response to displacements needs more bands: the highest holds electrons")},
         CalculationFailed, "still leave electrons"),
        ({"error": RuntimeError("out of memory")}, RuntimeError, "out of memory"),
        ({"unconverged": np.array([2])}, CalculationFailed, "2 bands did not converge"),
        ({"phonon_converged": False, "phonon_residual": 1e-3}, CalculationFailed, "did not converge"),
    ]:  # fmt: skip
        with monkeypatch.context() as m:
            m.setattr(scf, "run", failing(**result))
            with pytest.raises(kind, match=words):
                structure.phonons(2)
    # with spin, and in a box that is not periodic
    magnetic = calculator(["Si"], 8.0, (2, 2, 2), smearing="gaussian", sigma=0.1, magmoms=[1.0, 0.0])  # fmt: skip
    with warnings.catch_warnings():  # the moments of silicon are gone
        warnings.simplefilter("ignore")
        spins = electronic_structure(system, magnetic)
    with pytest.raises(InvalidParameter, match="no spin"):
        spins.phonons(2)
    with pytest.raises(InvalidParameter, match="no spin"):
        dft._dynamical({"spins": 2}, np.array([2, 2, 2]), np.zeros(3))
    sheet = mdapy.System(system["positions"], mdapy.Box(system.box.matrix, pbc=(True, True, False)),
                         elements=["Si", "Si"])  # fmt: skip
    with monkeypatch.context() as m:
        m.setattr(structure, "system", sheet)
        with pytest.raises(InvalidParameter, match="periodic in every direction"):
            structure.phonons(2)


def test_perturbations_in_batches(silicon, monkeypatch):
    """With little memory the perturbations go one batch after another, and
    more bands are solved when the highest holds electrons."""
    system, structure, found = silicon
    dft = calculator(["Si"], 8.0, (4, 4, 4), smearing="fixed")
    fixed = dft._fixed_density(system)
    q = np.array([0.5, 0.0, 0.0])
    whole = dft._dynamical(fixed, np.array([4, 4, 4]), q)
    np.testing.assert_allclose(whole, whole.conj().T, atol=1e-12)
    batches, run = [], scf.run

    def recorded(*args, **kwargs):
        batches.append((kwargs["phonon"]["batch"], kwargs["bands"]))
        if len(batches) == 1:
            raise RuntimeError("the response to displacements needs more bands: the highest holds electrons")  # fmt: skip
        return run(*args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(scf, "run", recorded)
        little = dft._dynamical(fixed, np.array([4, 4, 4]), q, memory=1.0)
    assert [b[0] for b in batches] == [1, 1] and batches[1][1] > batches[0][1]
    np.testing.assert_allclose(little, whole, atol=1e-6 * np.abs(whole).max())
