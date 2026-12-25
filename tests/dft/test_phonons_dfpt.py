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
of the run reach the caller.

The dynamical matrix of one wave vector with the operations that keep it
(the irreducible wave vectors of the electrons, the atoms the operations do
not relate) against that of the whole mesh with every atom displaced, made
symmetric afterwards: of silicon, of aluminium with a smearing, of SiC, of a
metal whose Fermi level moves and of strained wurtzite SiC, two atoms a kind
with a glide plane, at Gamma, on lines and planes of symmetry, at general
wave vectors and on the zone boundary; and against Quantum ESPRESSO's ph.x
7.6 with its symmetry on. A density that swings through zero in a vacuum, of
which phonons warns."""

import math
import warnings

import numpy as np
import pytest

import mdapy
from mdapy import units
from mdapy.analysis._symmetry import _symmetry
from mdapy.calculators import DFT
from mdapy.calculators._dft import calculator as settings
from mdapy.calculators._dft import scf
from mdapy.errors import CalculationFailed, InvalidParameter
from mdapy.properties import _dynamical
from mdapy.properties._electronic import _keeping_moments
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import Phonons, phonons

from dft import espresso, gpu

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

HARTREE = 27.211386245988
BOHR = 0.529177210903
# eV/Å² in hartree/bohr²
ATOMIC = HARTREE / BOHR**2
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


def test_the_field_is_converged_for_the_response():
    """Silicon off its sites at a loose tolerance: the field goes on from its
    density to 1e-12 eV, and the matrix at Gamma is that of a field of 1e-12
    eV, which that of the loose one is not; phonons does so once and keeps
    the field."""
    system = crystal(5.43, [[0.0, 0.0, 0.0], [0.27, 0.24, 0.25]], ["Si", "Si"])
    given = dict(kpoints=(2, 2, 2), smearing="fixed", symmetry=False,
                 pseudopotentials={"Si": espresso.pseudo("Si_std.upf")})  # fmt: skip
    counts, gamma = np.array([2, 2, 2]), np.zeros(3)
    tight = DFT(8 * HARTREE, tolerance=1e-12, **given)
    field = tight._fixed_density(system)
    assert tight._response_density(system, field) is field  # tight enough
    expected = tight._dynamical(field, counts, gamma)
    dft = DFT(8 * HARTREE, tolerance=1e-2, **given)
    loose = dft._fixed_density(system)
    fresh = dft.last["calculation"]
    apart = np.abs(dft._dynamical(loose, counts, gamma) - expected).max()
    found = dft._dynamical(dft._response_density(system, loose), counts, gamma)
    # each response is solved to 2e-6 eV/Å² (_PHONON_TOLERANCE), its field apart
    np.testing.assert_allclose(found, expected, atol=1e-5)
    assert apart > 1e-4
    assert dft.last["calculation"] == fresh + 1
    record = dft.last["parameters"]
    assert record["arguments"]["tolerance"] == 1e-2
    assert record["internal"]["density_tolerance"] == pytest.approx(1e-12)

    structure = electronic_structure(system, dft)
    before = dft.last["calculation"]
    structure.phonons(1, symmetry=False)
    assert dft.last["calculation"] == before + 1
    assert abs(structure.fermi - field["fermi"]) < 1e-5
    structure.phonons(1, symmetry=False)
    assert dft.last["calculation"] == before + 1


def test_no_field_for_a_response_that_is_refused():
    """A field that no response takes is not converged further first."""
    system = crystal(4.05, [[0.0, 0.0, 0.0]], ["Al"])
    dft = DFT(8 * HARTREE, kpoints=(2, 2, 2), charge=0.1,
              pseudopotentials={"Al": espresso.pseudo("Al_std.upf")})  # fmt: skip
    structure = electronic_structure(system, dft)
    count = dft.last["calculation"]
    with pytest.raises(InvalidParameter, match="charge"):
        structure.phonons(2)
    assert dft.last["calculation"] == count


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


@pytest.mark.parametrize("kind", ["rrkjus", "kjpaw"])
def test_ultrasoft_and_paw_silicon_against_displacements(kind):
    """Ultrasoft pseudopotentials and PAW datasets through phonons: the
    density to 8 times the cutoff of the bands (the default with them), the
    bands on their smooth grid, the wave vectors that the operations of the
    crystal do not relate, against the atoms displaced in the supercell. The two part by what falls with the cutoff:
    with the ultrasoft one 0.03 THz and 0.016 eV/Å² at 12.5 hartree, 0.004
    and 0.002 at 25."""
    system = crystal(5.43, [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]], ["Si", "Si"])
    files = {"Si": espresso.pseudo(f"pslibrary/Si.pbe-n-{kind}_psl.1.0.0.UPF")}

    def dft(kpoints):
        return DFT(25 * HARTREE, kpoints=kpoints, pseudopotentials=files, tolerance=1e-10, smearing="fixed")  # fmt: skip

    structure = electronic_structure(system, dft((4, 4, 4)))
    found = structure.phonons(2)
    displaced = phonons(system, dft((2, 2, 2)), supercell=2, displacement=0.01)
    ours, theirs = found.frequencies(COMMENSURATE), displaced.frequencies(COMMENSURATE)
    assert 14.0 < ours[0, -1] < 17.0  # the optical modes at Gamma, THz
    np.testing.assert_allclose(ours, theirs, atol=0.01)
    np.testing.assert_allclose(ours[0, :3], 0.0, atol=1e-4)
    np.testing.assert_allclose(found.force_constants, displaced.force_constants, atol=5e-3)  # fmt: skip
    # the same without the operations
    plain = structure.phonons(2, symmetry=False)
    np.testing.assert_allclose(found.force_constants, plain.force_constants, atol=1e-5)  # fmt: skip


def test_iron_against_displacements():
    """Two spins: bcc iron with its moment, against the atoms displaced in
    the supercell with the same moments and wave vectors of the electrons.
    At H at 25 hartree, below what its pseudopotential needs, the two are
    0.003 THz apart as well (0.5 when the changes at q were cut at |G|)."""
    cell = 2.87 * 0.5 * np.array([[-1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, -1.0]])
    system = mdapy.System(np.zeros((1, 3)), mdapy.Box(cell), elements=["Fe"])
    settings = dict(smearing="marzari-vanderbilt", sigma=0.3, magmoms={"Fe": 3.0})
    dft = calculator(["Fe"], 45.0, (6, 6, 6), **settings)
    structure = electronic_structure(system, dft)
    assert structure.spins == 2 and 2.0 < dft.last["magnetization"] < 2.6
    found = structure.phonons(2)
    displaced = phonons(
        system, calculator(["Fe"], 45.0, (3, 3, 3), **settings), supercell=2, displacement=0.01
    )  # fmt: skip
    ours, theirs = found.frequencies(COMMENSURATE), displaced.frequencies(COMMENSURATE)
    assert 8.5 < ours[3, 0] < 10.5  # THz, at H
    np.testing.assert_allclose(ours, theirs, atol=5e-3)
    np.testing.assert_allclose(ours[0], 0.0, atol=1e-4)


def test_operations_that_keep_the_moments(tight):
    """Two atoms of iron in the cube with unlike first moments: the operations
    that take one to the other are left out, and with the others the matrix
    is that of the whole mesh."""
    system = mdapy.System(
        2.87 * np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]), mdapy.Box(2.87 * np.eye(3)),
        elements=["Fe", "Fe"],
    )  # fmt: skip
    dft = calculator(["Fe"], 18.0, (3, 3, 3), smearing="marzari-vanderbilt", sigma=0.4,
                     magmoms=[3.0, 2.0])  # fmt: skip
    fixed = dft._fixed_density(system)
    assert fixed["spins"] == 2
    every = _symmetry(system, True)
    kept = _keeping_moments(every, np.asarray(fixed["moments"], dtype=float))
    assert len(every.rotations) == 96 and len(kept.rotations) == 48
    assert (kept.atoms == np.arange(2)).all()
    same = _keeping_moments(every, np.array([3.0, 3.0]))
    assert len(same.rotations) == 96
    counts = np.asarray(fixed["mesh"])
    for q, apart in [((0.0, 0.0, 0.0), 1e-9), ((1 / 3, 0.0, 0.0), 1e-9), ((1 / 3, 1 / 3, 0.0), 1e-9)]:  # fmt: skip
        q = np.array(q)
        found, runs = with_operations(dft, fixed, system, counts, q, operations=kept)
        expected, broken = whole_mesh(dft, fixed, system, counts, q, operations=kept)
        assert np.abs(expected).max() > 0.02
        np.testing.assert_allclose(found, expected, atol=apart, err_msg=f"{q}")
        # no operation left takes one atom to the other: both are displaced
        assert broken < 1e-8 and [moved for moved, _ in runs] == [[0, 1]]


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
    # with spinors or constrained moments, and in a box that is not periodic
    magnetic = calculator(["Si"], 8.0, (2, 2, 2), smearing="gaussian", sigma=0.1,
                          magmoms=[[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])  # fmt: skip
    with warnings.catch_warnings():  # the moments of silicon are gone
        warnings.simplefilter("ignore")
        spinors = electronic_structure(system, magnetic)
    with pytest.raises(InvalidParameter, match="not take noncollinear magmoms"):
        spinors.phonons(2)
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


def wurtzite(strain=0.0):
    """SiC in the wurtzite structure, two atoms a kind; stretched along its
    first vector, four operations are left, two of them with half a cell
    along c."""
    a, c, u = 3.08, 5.05, 0.375
    cell = np.array([[a, 0.0, 0.0], [-a / 2, a * math.sqrt(3) / 2, 0.0], [0.0, 0.0, c]])
    cell = cell @ np.diag([1.0 + strain, 1.0, 1.0])
    fractions = np.array(
        [[1 / 3, 2 / 3, 0.0], [2 / 3, 1 / 3, 0.5], [1 / 3, 2 / 3, u], [2 / 3, 1 / 3, 0.5 + u]]
    )  # fmt: skip
    return mdapy.System(fractions @ cell, mdapy.Box(cell), elements=["Si", "Si", "C", "C"])  # fmt: skip


def layers(height=0.45):
    """Two atoms of aluminium in a tetragonal cell, the second off the middle
    along c: the fourfold axis, its mirrors and the inversion between the
    two atoms stay, and a displacement along c moves the Fermi level."""
    cell = 4.05 * np.array([[0.5, 0.5, 0.0], [-0.5, 0.5, 0.0], [0.0, 0.0, 1.0]])
    fractions = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, height]])
    return mdapy.System(fractions @ cell, mdapy.Box(cell), elements=["Al", "Al"])


def at_wave_vector(q, fractions, operations, parts):
    """The dynamical matrix at q from parts (matrix, atoms whose rows are
    known): each carried by the operations that keep q, with time reversal,
    and the images averaged; made Hermitian."""
    n = len(fractions)
    out = np.zeros((3 * n, 3 * n), dtype=complex)
    met = np.zeros(3 * n)
    for matrix, rows in parts:
        for image, there, found in _dynamical._carried(
            q, matrix, rows, fractions, operations.rotations, operations.cartesian, operations.atoms
        ):  # fmt: skip
            apart = image - q
            if np.abs(apart - np.rint(apart)).max() < 1e-6:
                out[there] += found[there]
                met[there] += 1
    assert met.all()
    out /= met[:, None]
    return 0.5 * (out + out.conj().T)


def with_operations(dft, fixed, system, counts, q, operations=None, **arguments):
    """The dynamical matrix at q (hartree/bohr²) found with the operations
    that keep q (of those of the crystal, or of the ones given), the atoms
    displaced in each run and its operations."""
    operations = _symmetry(system, True) if operations is None else operations
    group, reversals = _dynamical.small_group(q, counts, operations.rotations)
    parts, runs = [], []
    for moved, keeping in _dynamical.unrelated_atoms(operations.atoms[group]):
        chosen = (
            operations.rotations[group[keeping]],
            operations.translations[group[keeping]],
            reversals[keeping],
        )
        parts.append(
            (dft._dynamical(fixed, counts, q, atoms=moved, operations=chosen, **arguments), moved)
        )  # fmt: skip
        runs.append((moved.tolist(), len(keeping)))
    fractions = np.asarray(fixed["positions"], dtype=float)
    return at_wave_vector(q, fractions, operations, parts) / ATOMIC, runs


def whole_mesh(dft, fixed, system, counts, q, operations=None):
    """The same from every wave vector of the mesh and every atom, made
    symmetric afterwards, and how far it was from symmetric."""
    operations = _symmetry(system, True) if operations is None else operations
    raw = dft._dynamical(fixed, counts, q)
    fractions = np.asarray(fixed["positions"], dtype=float)
    everyone = [(raw, np.arange(len(fractions)))]
    found = at_wave_vector(q, fractions, operations, everyone)
    return found / ATOMIC, np.abs(raw - found).max() / ATOMIC


@pytest.fixture
def tight(monkeypatch):
    """The bands and the response far below the differences looked for."""
    monkeypatch.setattr(settings, "_PHONON_BANDS", 1e-10)
    monkeypatch.setattr(settings, "_PHONON_TOLERANCE", 1e-11)


# Of each crystal the wave vectors, and whether the operations take atoms to one
# another. The two are the same calculation, 1e-11 to 1e-12 hartree/bohr² apart,
# on the zone boundary too, where an operation takes q to q + G: the changes
# hold the plane waves of |q + G| within the cutoff, which the image has too.
SYMMETRIC = {
    "silicon": (
        lambda: crystal(5.43, [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]], ["Si", "Si"]),
        lambda: calculator(["Si"], 8.0, (4, 4, 4), smearing="fixed"),
        [(0.0, 0.0, 0.0), (0.25, 0.0, 0.0), (0.25, 0.25, 0.0),
         (0.25, 0.5, -0.125), (0.5, 0.0, 0.0), (0.5, 0.5, 0.0),
         (0.5, 0.25, 0.75)],
        True,
    ),
    "aluminium": (
        lambda: crystal(4.05, [[0.0, 0.0, 0.0]], ["Al"]),
        lambda: calculator(["Al"], 8.0, (6, 6, 6), smearing="marzari-vanderbilt", sigma=0.5),
        [(0.0, 0.0, 0.0), (1 / 3, 0.0, 0.0), (0.5, 0.0, 0.0), (0.5, 0.5, 0.0),
         (0.5, 0.25, 0.75)],
        False,
    ),
    "silicon carbide": (
        lambda: crystal(4.36, [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]], ["Si", "C"]),
        lambda: calculator(["Si", "C"], 12.0, (4, 4, 4), smearing="fixed"),
        [(0.0, 0.0, 0.0), (0.25, 0.25, 0.0), (0.25, 0.5, -0.125),
         (0.5, 0.0, 0.0), (0.5, 0.5, 0.0)],
        False,
    ),
    "silicon carbide at 30 hartree": (
        lambda: crystal(4.36, [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]], ["Si", "C"]),
        lambda: calculator(["Si", "C"], 30.0, (4, 4, 4), smearing="fixed"),
        [(0.5, 0.0, 0.0), (0.5, 0.5, 0.0)],
        False,
    ),
    "layers of aluminium": (
        layers,
        lambda: calculator(["Al"], 8.0, (3, 3, 3), smearing="gaussian", sigma=0.5),
        [(0.0, 0.0, 0.0), (0.0, 0.0, 1 / 3), (1 / 3, 1 / 3, 0.0)],
        True,  # by the inversion between the two atoms
    ),
    "strained wurtzite": (
        lambda: wurtzite(0.04),
        lambda: calculator(["Si", "C"], 12.0, (3, 3, 2), smearing="fixed"),
        [(0.0, 0.0, 0.0), (0.0, 0.0, 0.25), (1 / 3, 0.0, 0.25),
         (0.0, 0.0, 0.5), (1 / 3, 0.0, 0.5)],
        True,
    ),
}  # fmt: skip


@pytest.mark.parametrize("name", list(SYMMETRIC))
def test_operations_against_the_whole_mesh(name, tight):
    make, dft, wave_vectors, related = SYMMETRIC[name]
    system, dft = make(), dft()
    fixed = dft._fixed_density(system)
    counts = np.asarray(fixed["mesh"])
    atoms = len(system)
    fewer = False
    for q in wave_vectors:
        q = np.array(q)
        found, runs = with_operations(dft, fixed, system, counts, q)
        expected, broken = whole_mesh(dft, fixed, system, counts, q)
        assert np.abs(expected).max() > 0.02 or not q.any()
        np.testing.assert_allclose(found, expected, atol=1e-9, err_msg=f"{name} {q}")
        assert broken < 1e-9  # the whole mesh was symmetric already
        fewer = fewer or sum(len(moved) for moved, _ in runs) < atoms
        if not q.any():
            # a translation costs nothing but what the grid leaves
            sums = found.reshape(atoms, 3, atoms, 3).sum(axis=2)
            assert np.abs(sums).max() < 5e-3
            assert np.abs(found.imag).max() < 1e-12
    # the atoms of a kind that an operation takes to one another: one displaced
    assert fewer == related


# With an overlap and an augmentation the operations also take the occupations
# of the projectors of an atom to those of its image, as they turn with the
# harmonics; of an atom and of its change with an atom displaced.
AUGMENTED = {
    "silicon": (
        lambda: crystal(5.43, [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]], ["Si", "Si"]),
        "Si.pbe-n", dict(encut=12.5 * HARTREE, kpoints=(4, 4, 4), smearing="fixed"),
        [(0.0, 0.0, 0.0), (0.25, 0.25, 0.0), (0.25, 0.5, -0.125), (0.5, 0.5, 0.0)],
    ),
    "layers of aluminium": (
        # the inversion between the atoms takes the grid of the density to itself
        lambda: layers(4 / 9), "Al.pbe-n",
        dict(encut=12.5 * HARTREE, kpoints=(3, 3, 3), smearing="gaussian", sigma=0.5),
        [(0.0, 0.0, 0.0), (0.0, 0.0, 1 / 3), (1 / 3, 1 / 3, 0.0)],
    ),
    "iron": (
        lambda: mdapy.System(2.87 * np.array([[0.0] * 3, [0.5] * 3]), mdapy.Box(2.87 * np.eye(3)),
                             elements=["Fe", "Fe"]),
        "Fe.pbe-spn",
        dict(encut=20 * HARTREE, kpoints=(3, 3, 3), smearing="gaussian", sigma=0.3, magmoms={"Fe": 3.0}),
        [(0.0, 0.0, 0.0), (1 / 3, 0.0, 0.0), (0.5, 0.5, 0.0)],
    ),
}  # fmt: skip


@pytest.mark.parametrize("kind", ["rrkjus", "kjpaw"])
@pytest.mark.parametrize("name", list(AUGMENTED))
def test_operations_with_ultrasoft_and_paw(name, kind, tight):
    """As norm-conserving ones, but for the one-center terms of PAW, whose angular
    mesh has not the symmetry of the crystal: of the d shell of iron with PBE
    the whole mesh is 1.7e-6 hartree/bohr² from symmetric at Gamma and the two
    are 2.3e-7 apart, 3.9e-8 with 6 more orders of that mesh; without these
    terms, ultrasoft, 1e-10."""
    make, file, options, wave_vectors = AUGMENTED[name]
    system = make()
    files = {system["element"][0]: espresso.pseudo(f"pslibrary/{file}-{kind}_psl.1.0.0.UPF")}  # fmt: skip
    options = dict(options)
    dft = DFT(options.pop("encut"), pseudopotentials=files, tolerance=1e-12, **options)
    fixed = dft._fixed_density(system)
    counts, fewer = np.asarray(fixed["mesh"]), False
    shifts = _symmetry(system, True).translations * np.asarray(fixed["grid"])
    np.testing.assert_allclose(shifts, np.rint(shifts), atol=1e-6)
    for q in wave_vectors:
        q = np.array(q)
        found, runs = with_operations(dft, fixed, system, counts, q)
        expected, broken = whole_mesh(dft, fixed, system, counts, q)
        off = np.abs(found - expected).max()
        print(
            name,
            kind,
            q,
            "off",
            off,
            "of",
            np.abs(expected).max(),
            "broken",
            broken,
            runs,
        )
        rough = (name, kind) == ("iron", "kjpaw")
        assert off < (5e-7 if rough else 5e-9) and broken < (5e-6 if rough else 1e-7)
        fewer = fewer or sum(len(moved) for moved, _ in runs) < len(system)
    assert fewer  # one of the two atoms displaced


def test_operations_in_batches_and_together(tight, monkeypatch):
    """With little memory the atoms go one after the other; the equations of
    the wave vectors of the electrons one at a time or several in one
    launch; and what the response refuses of its operations."""
    system = wurtzite()
    dft = calculator(["Si", "C"], 10.0, (3, 3, 2), smearing="fixed")
    fixed = dft._fixed_density(system)
    counts = np.asarray(fixed["mesh"])
    q = np.array([0.0, 0.0, 0.25])
    found, runs = with_operations(dft, fixed, system, counts, q)
    # the screw axis takes each atom to the other of its kind: one of each
    # displaced, both kept by the same six operations, in one run
    assert runs == [([0, 2], 6)]
    seen, run = [], scf.run

    def recorded(*args, **kwargs):
        kwargs["phonon"].update(together)
        seen.append(kwargs["phonon"]["batch"])
        return run(*args, **kwargs)

    for together in ({"together": 1}, {"together": 2}):
        with monkeypatch.context() as m:
            m.setattr(scf, "run", recorded)
            again, _ = with_operations(dft, fixed, system, counts, q, memory=1.0)
        np.testing.assert_allclose(again, found, atol=1e-9)
    # of what the GPU has free by default: as many as go, here all
    together = {}
    with monkeypatch.context() as m:
        m.setattr(scf, "run", recorded)
        with_operations(dft, fixed, system, counts, q)
    assert seen == [3, 3, 6]
    operations = _symmetry(system, True)
    group, reversals = _dynamical.small_group(np.zeros(3), counts, operations.rotations)
    chosen = (operations.rotations[group], operations.translations[group], reversals)
    # at Gamma the screw axis takes each atom to the other of its kind: one
    # atom alone is not kept, nor are two perturbations of the three of an atom
    with pytest.raises(InvalidParameter, match="to one another"):
        dft._dynamical(
            fixed, counts, np.zeros(3), atoms=np.array([0]), operations=chosen
        )
    with monkeypatch.context() as m:
        m.setattr(scf, "run", lambda *a, **k: run(*a, **{**k, "phonon": {**k["phonon"], "batch": 2}}))  # fmt: skip
        with pytest.raises(InvalidParameter, match="whole atoms"):
            dft._dynamical(fixed, counts, np.zeros(3), operations=chosen)
    # an operation that does not keep the wave vector, one that takes an
    # atom to none, and atoms out of order
    with pytest.raises(InvalidParameter, match="does not keep its wave vector"):
        dft._dynamical(fixed, counts, np.array([0.0, 0.0, 0.25]), operations=chosen)
    moved = (chosen[0], chosen[1] + 0.1, chosen[2])
    with pytest.raises(InvalidParameter, match="takes an atom to none"):
        dft._dynamical(fixed, counts, np.zeros(3), operations=moved)
    with pytest.raises(InvalidParameter, match="rising order"):
        dft._dynamical(fixed, counts, np.zeros(3), atoms=np.array([1, 0]))


@pytest.mark.parametrize(
    "name, q, apart",
    [("silicon", (0.0, 0.0, 0.0), 2e-6), ("silicon", (0.5, 0.0, 0.0), 2e-6),
     ("silicon", (0.25, 0.25, 0.0), 2e-6), ("aluminium", (0.5, 0.5, 0.0), 2e-6),
     ("silicon carbide at 30 hartree", (0.25, 0.25, 0.0), 2e-6)],
)  # fmt: skip
def test_against_ph_with_symmetry(name, q, apart, tight):
    """ph.x with the symmetry of the crystal: its irreducible wave vectors of
    the electrons and its irreducible representations, on the same mesh; SiC
    at 30 hartree, as ph.x cuts the changes at |G| and not at |q + G|. There
    the forces of pw.x on displaced atoms are MDAPY's matrix to 1.6e-7, that
    of ph.x to 1.3e-6."""
    make, dft, _, _ = SYMMETRIC[name]
    system, dft = make(), dft()
    # the field as phonons converges it, to 1e-12 eV: one within 1e-10 leaves
    # 1.6e-6 in the matrix of SiC
    fixed = dft._response_density(system, dft._fixed_density(system))
    counts = np.asarray(fixed["mesh"])
    found, _ = with_operations(dft, fixed, system, counts, np.array(q))
    symbols = [str(e) for e in system["element"]]
    k = np.indices(tuple(counts)).reshape(3, -1).T / counts
    metal = name == "aluminium"
    qe = espresso.run(
        cell=np.asarray(fixed["cell"]), positions=np.asarray(fixed["positions"]), symbols=symbols,
        files={e: espresso.pseudo(f"{e}_std.upf") for e in set(symbols)},
        cutoff=dft.encut / HARTREE, kpoints=k, weights=np.full(len(k), 1.0 / len(k)),
        smearing=dft.smearing, sigma=dft.sigma / HARTREE if metal else 0.0,
        conv_thr=1e-15, threads=8, symmetric=True,
        phonon="tr2_ph = 1e-17", phonon_q=q,
    )  # fmt: skip
    assert "No symmetry" not in qe["ph"]
    np.testing.assert_allclose(found, qe["dynamical"], atol=apart)


@pytest.mark.parametrize("ratio, crosses", [(6, True), (12, False)])
def test_a_density_that_crosses_zero_is_warned_of(ratio, crosses):
    """Triplet O2 in a box at a low cutoff: the core charge of oxygen rings
    through zero in the vacuum at six times the cutoff of the bands and not
    at twelve, where the matrix is that of the forces."""
    system = mdapy.System(
        [[2.7, 2.8, 2.6], [2.75, 2.85, 3.81]], mdapy.Box([5.5, 5.7, 6.5]), elements=["O", "O"]
    )  # fmt: skip
    dft = calculator(["O"], 20.0, (1, 1, 1), ecutrho=ratio * 20.0 * HARTREE, functional="lda_pw",
                     smearing="gaussian", sigma=0.05, magmoms=[1.0, 1.0], symmetry=False)  # fmt: skip
    structure = electronic_structure(system, dft)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        structure.phonons(1, symmetry=False)
    assert any("ecutrho" in str(w.message) for w in caught) == crosses
