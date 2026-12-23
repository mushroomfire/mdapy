# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The electronic structure of spinors, of spin-orbit coupling and of
noncollinear spins, at the density of their self-consistent field. Gold with
spin-orbit coupling (a fully relativistic pseudopotential): its bands against
pw.x 7.6 run live on the same k-points, k and -k alike (time reversal) and
its levels in pairs (with the inversion of two atoms of one element), the
electrons of its density of states, its Löwdin charges and spilling against
projwfc.x. Iron with its moment tilted from z, without spin-orbit coupling,
is the collinear field turned: its bands those of both spins, its density of
states their sum, its populations, magnetization density, Bader moments and
kinetic energy density the collinear ones turned; against projwfc.x its
charges, polarization and spilling. Silicon with spin-orbit coupling of a
scalar-relativistic pseudopotential is the field without spin: each band
twice, its kinetic energy density, and its bands unfolded. What spinors
refuse."""

import numpy as np
import pytest

import mdapy
from mdapy.calculators import DFT
from mdapy.calculators._dft.calculator import BOHR, HARTREE
from mdapy.errors import InvalidParameter
from mdapy.properties.electronic import electronic_structure

from dft import espresso, gpu

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

THETA, PHI = np.radians(40.0), np.radians(30.0)
AXIS = np.array(
    [np.sin(THETA) * np.cos(PHI), np.sin(THETA) * np.sin(PHI), np.cos(THETA)]
)
# k-points off the mesh of the field, with their opposites
GENERAL = np.array([[0.13, 0.27, -0.41], [-0.13, -0.27, 0.41], [0.31, -0.06, 0.22]])


def gold_cell():
    """Two atoms of gold in a sheared cell (bohr), one off its site."""
    a = 4.08 / BOHR
    shear = np.array([[1.0, 0.02, 0.0], [0.0, 1.0, -0.01], [0.0, 0.0, 1.0]])
    fcc = 0.5 * a * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=float) @ shear
    cell = np.vstack([fcc[0], fcc[1], 2 * fcc[2]])
    return cell, np.array([[0.0, 0.0, 0.0], [0.01, -0.02, 0.51]])


@pytest.fixture(scope="module")
def gold():
    file = espresso.pseudo("pd-fr/Au-sp_r.upf")
    cell, positions = gold_cell()
    system = mdapy.System(
        positions @ cell * BOHR, mdapy.Box(cell * BOHR), elements=["Au", "Au"]
    )
    dft = DFT(15 * HARTREE, kpoints=(2, 2, 1), smearing="gaussian", sigma=0.01 * HARTREE,
              tolerance=1e-10, pseudopotentials={"Au": file}, spin_orbit=True,
              symmetry=False)  # fmt: skip
    return electronic_structure(system, dft), dft, file


def qe_gold(file, **more):
    cell, positions = gold_cell()
    kpoints, weights = _dft.monkhorst_pack([2, 2, 1], [0.0, 0.0, 0.0], False)
    return espresso.run(cell, positions, ["Au", "Au"], {"Au": file}, 15.0, kpoints, weights,
                        "gaussian", 0.01, conv_thr=1e-14, beta=0.3, maxstep=200,
                        extra=", noncolin = .true., lspinorb = .true.", **more)  # fmt: skip


def test_gold_against_pw(gold):
    structure, dft, file = gold
    assert structure.spinors and structure.spins == 1
    assert "2 atoms, spinors" in repr(structure)
    k = np.vstack([[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.25, 0.25, 0.0]], GENERAL])
    energies = structure.energies(k, bands=44)
    assert energies.shape == (1, len(k), 44)
    # fewer than the 38 that hold the electrons of the cell: as many solved
    np.testing.assert_allclose(
        structure.energies(k[0], bands=10), energies[:, 0, :10], atol=1e-6
    )
    qe = qe_gold(file, band_kpoints=k, band_count=44)
    assert dft.last["grid"] == qe["grid"]
    assert structure.fermi == pytest.approx(qe["fermi"] * HARTREE, abs=1e-5)
    worst = np.abs(
        energies[0] + structure.fermi - qe["band_eigenvalues"] * HARTREE
    ).max()
    print(
        f"\nAu with spin-orbit through the calculator: max |e - e_QE| = {worst:.2e} eV"
    )
    assert worst < 2e-5
    # time reversal: k and -k alike, without inversion
    np.testing.assert_allclose(energies[0, 3], energies[0, 4], atol=1e-6)
    # two atoms of one element: with the inversion through their middle, each
    # level twice at every k (Kramers)
    np.testing.assert_allclose(energies[0, 5, 0::2], energies[0, 5, 1::2], atol=1e-5)


def test_the_density_of_states_of_gold_holds_its_electrons(gold):
    structure, dft, file = gold
    # Gaussians of the smearing on the mesh of the field: its occupations,
    # each state one electron
    dos = structure.dos(
        (2, 2, 1),
        energies=np.linspace(-120.0, 0.0, 600001),
        sigma=0.01 * HARTREE / np.sqrt(2),
    )
    assert dos.dos.shape == (1, 600001)
    from mdapy.calculators._dft.upf import read_upf

    electrons = 2 * read_upf(file).valence
    assert np.trapezoid(dos.dos[0], dos.energies) == pytest.approx(electrons, abs=1e-4)
    # the tetrahedra of a finer mesh, one of each star of k and -k
    tetrahedra = structure.dos(3, energies=np.linspace(-1.0, 1.0, 5))
    assert tetrahedra.dos.shape == (1, 5) and (tetrahedra.dos > 0).all()


def test_gold_against_projwfc(gold):
    structure, _, file = gold
    populations = structure.populations()
    assert populations.moments is None
    # the orbitals of the file, each with its j
    labels = [label for _, label, _ in populations.channels[:6]]
    assert labels == ["5S1/2", "5P3/2", "5P1/2", "5D5/2", "5D3/2", "6S1/2"]
    qe = qe_gold(file, projwfc="degauss = 0.01, DeltaE = 0.01")
    lowdin = qe["lowdin"]
    for atom in (0, 1):
        charge = {}
        for (a, _, ell), n in zip(populations.channels, populations.populations):
            if a == atom:
                charge["spdf"[ell]] = charge.get("spdf"[ell], 0.0) + n
        print(f"\nAu {atom}: ours {charge}; QE {lowdin['charge'][atom]}")
        for label in ("s", "p", "d"):
            assert charge[label] == pytest.approx(
                lowdin["charge"][atom][label], abs=2e-4
            )
    assert populations.spilling == pytest.approx(lowdin["spilling"], abs=2e-4)
    # the projected density of states adds up to the whole less the spilling
    projected = structure.projected_dos(
        2, energies=np.linspace(-8.0, 2.0, 11), sigma=0.2
    )
    assert projected.projected.shape == (1, len(populations.channels), 11)
    assert (projected.projected.sum(axis=1) <= projected.dos + 1e-9).all()


def iron():
    h = 2.83 / 2
    cell = np.array([[-h, h, h], [h, -h, h], [h, h, -h]])
    return mdapy.System(np.zeros((1, 3)), mdapy.Box(cell), elements=["Fe"])


@pytest.fixture(scope="module")
def irons():
    """The tilted field and the collinear one, LDA (QE's spin-polarized PBE
    takes a rounded gamma)."""
    file = espresso.pseudo("Fe_std.upf")
    options = dict(kpoints=(4, 4, 4), smearing="gaussian", sigma=0.02 * HARTREE,
                   functional="lda_pw", tolerance=1e-10, mixing=0.3, symmetry=False,
                   pseudopotentials={"Fe": file})  # fmt: skip
    tilted = DFT(20 * HARTREE, magmoms={"Fe": 2.5 * AXIS}, **options)
    collinear = DFT(20 * HARTREE, magmoms={"Fe": 2.5}, **options)
    system = iron()
    return (electronic_structure(system, tilted), electronic_structure(system, collinear),
            tilted, file)  # fmt: skip


def test_tilted_iron_is_the_collinear_field_turned(irons):
    turned, plain, tilted, _ = irons
    assert turned.spinors and not plain.spinors and plain.spins == 2
    assert turned.fermi == pytest.approx(plain.fermi, abs=1e-6)
    k = np.vstack([[[0.0, 0.0, 0.0], [0.5, -0.5, 0.5]], GENERAL])
    spinor = turned.energies(k, bands=20)
    both = plain.energies(k, bands=16)
    union = np.sort(np.concatenate([both[0], both[1]], axis=1), axis=1)[:, :20]
    np.testing.assert_allclose(spinor[0], union, atol=2e-5)
    # the density of states of both spins
    grid = np.linspace(-8.0, 3.0, 23)
    dos = turned.dos(3, energies=grid, sigma=0.1)
    np.testing.assert_allclose(
        dos.dos[0], plain.dos(3, energies=grid, sigma=0.1).dos.sum(axis=0), atol=5e-5
    )
    # the fields: charge, kinetic energy density, magnetization along the axis;
    # the two converge along different paths (Pulay's mixing keeps 16 steps of
    # spinors, 8 of collinear spins), to 2e-6 of the peak density 2.3, as the
    # tolerance of the field allows
    np.testing.assert_allclose(
        turned.density().values, plain.density().values, atol=5e-6
    )
    np.testing.assert_allclose(
        turned.kinetic_energy_density().values,
        plain.kinetic_energy_density().values,
        atol=1e-5,
    )
    # the ELF of the spins along the magnetization, that of collinear spins
    # where it keeps its direction
    elf = turned.elf().values
    assert np.count_nonzero(elf) > 0.9 * elf.size
    np.testing.assert_allclose(elf, plain.elf().values, atol=1e-5)
    m = turned.magnetization()
    np.testing.assert_allclose(m.values, plain.magnetization().values, atol=5e-6)
    along_z = turned.magnetization([0.0, 0.0, 2.0])
    assert along_z.integral() == pytest.approx(
        AXIS[2] * plain.magnetization().integral(), abs=1e-5
    )
    assert tilted.last["magnetization"] == pytest.approx(
        AXIS * plain.magnetization().integral(), abs=1e-5
    )
    # the populations and their moments, along the axis
    mine, theirs = turned.populations(), plain.populations()
    assert mine.channels == theirs.channels
    np.testing.assert_allclose(mine.populations, theirs.populations, atol=1e-5)
    assert mine.moments.shape == (len(mine.channels), 3)
    np.testing.assert_allclose(mine.moments, theirs.moments[:, None] * AXIS, atol=1e-5)
    assert mine.spilling == pytest.approx(theirs.spilling, abs=1e-6)
    # Bader's basins
    basins, collinear = turned.bader(), plain.bader()
    np.testing.assert_allclose(basins.charges, collinear.charges, atol=1e-5)
    np.testing.assert_allclose(
        basins.moments, collinear.moments[:, None] * AXIS, atol=1e-5
    )


def test_tilted_iron_against_projwfc(irons):
    turned, _, _, file = irons
    populations = turned.populations()
    h = 2.83 / 2 / BOHR
    cell = np.array([[-h, h, h], [h, -h, h], [h, h, -h]])
    kpoints, weights = _dft.monkhorst_pack([4, 4, 4], [0.0, 0.0, 0.0], False)
    qe = espresso.run(cell, [[0.0, 0.0, 0.0]], ["Fe"], {"Fe": file}, 20.0, kpoints, weights,
                      "gaussian", 0.02, conv_thr=1e-12, magmoms=[2.5 * AXIS], beta=0.3,
                      maxstep=200, extra=", input_dft = 'sla+pw'",
                      projwfc="degauss = 0.02, DeltaE = 0.01")  # fmt: skip
    lowdin = qe["lowdin"]
    # projwfc.x gives the polarization along z; pw.x lets the direction of
    # the magnetization drift without spin-orbit coupling
    along = qe["magnetization"][2] / np.linalg.norm(qe["magnetization"])
    charge, polarization = {}, {}
    for (_, _, ell), n, m in zip(populations.channels, populations.populations,
                                 populations.moments):  # fmt: skip
        charge["spdf"[ell]] = charge.get("spdf"[ell], 0.0) + n
        # the moments stay along the axis they started on
        assert np.linalg.norm(np.cross(m, AXIS)) < 1e-6
        polarization["spdf"[ell]] = polarization.get("spdf"[ell], 0.0) + m @ AXIS
    print(f"\nFe tilted: ours {charge} {polarization}; QE {lowdin}")
    for label in ("s", "p", "d"):
        assert charge[label] == pytest.approx(lowdin["charge"][0][label], abs=2e-4)
        assert polarization[label] * along == pytest.approx(
            lowdin["polarization"][0][label], abs=2e-4
        )
    assert populations.spilling == pytest.approx(lowdin["spilling"], abs=2e-4)


def test_what_spinors_refuse(irons, gold):
    turned, plain, _, _ = irons
    with pytest.raises(InvalidParameter, match="dielectric does not take"):
        turned.dielectric(2)
    with pytest.raises(InvalidParameter, match="no direction to choose"):
        plain.magnetization([0.0, 0.0, 1.0])
    with pytest.raises(InvalidParameter, match="must not be zero"):
        turned.magnetization([0.0, 0.0, 0.0])
    structure, _, _ = gold
    with pytest.raises(InvalidParameter, match="no magnetization"):
        structure.magnetization()


@pytest.fixture(scope="module")
def silicons():
    """Silicon in its cubic cell with spin-orbit coupling of a
    scalar-relativistic pseudopotential, and without."""
    file = espresso.pseudo("Si_std.upf")
    a = 5.431
    fractions = np.array(
        [[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]], float
    )
    fractions = np.vstack([fractions, fractions + 0.25])
    fractions[1] += [0.004, -0.003, 0.002]
    system = mdapy.System(fractions * a, mdapy.Box(np.eye(3) * a), elements=["Si"] * 8)
    options = dict(kpoints=(2, 2, 2), smearing="fixed", tolerance=1e-10, symmetry=False,
                   pseudopotentials={"Si": file})  # fmt: skip
    return (electronic_structure(system, DFT(12 * HARTREE, spin_orbit=True, **options)),
            electronic_structure(system, DFT(12 * HARTREE, **options)), a)  # fmt: skip


def test_scalar_relativistic_silicon_with_spin_orbit(silicons):
    spinors, plain, a = silicons
    assert spinors.spinors and spinors.bands == 2 * plain.bands
    k = GENERAL[:1]
    twice = spinors.energies(k, bands=32)
    once = plain.energies(k, bands=16)
    np.testing.assert_allclose(twice[0, :, 0::2], once[0], atol=1e-6)
    np.testing.assert_allclose(twice[0, :, 1::2], once[0], atol=1e-6)
    # each spinor one electron: the elf and the kinetic energy density of the
    # charge
    np.testing.assert_allclose(
        spinors.kinetic_energy_density().values,
        plain.kinetic_energy_density().values,
        atol=1e-6,
    )
    np.testing.assert_allclose(spinors.elf().values, plain.elf().values, atol=1e-5)
    # over 66 eV, to the convergence of the two fields
    np.testing.assert_allclose(
        spinors.electrostatic_potential().values,
        plain.electrostatic_potential().values,
        atol=1e-5,
    )
    assert spinors.bader().moments is None
    # unfolded onto the primitive cell, both spins of each band alike
    h = a / 2
    primitive = mdapy.System(np.zeros((2, 3)) + [[0, 0, 0], [h / 2] * 3],
                             mdapy.Box(np.array([[0, h, h], [h, 0, h], [h, h, 0]])),
                             elements=["Si", "Si"])  # fmt: skip
    path = [[("Γ", (0, 0, 0)), ("X", (0.5, 0, 0.5))]]
    mine = spinors.unfold(primitive, path, points=3, bands=32)
    theirs = plain.unfold(primitive, path, points=3, bands=16)
    # to the convergence of the two fields
    np.testing.assert_allclose(mine.weights[0, :, 0::2], theirs.weights[0], atol=5e-5)
    np.testing.assert_allclose(mine.weights[0, :, 1::2], theirs.weights[0], atol=5e-5)
