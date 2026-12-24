# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The energy of magnetic anisotropy by the force theorem,
ElectronicStructure.magnetic_anisotropy: against Quantum ESPRESSO's pw.x 7.6
(lforcet) run live on the same input, tetragonal iron with the fully
relativistic file of PseudoDojo with LDA, the energy of its collinear field
(both codes average the file) and of each direction the band energy, the Fermi
level and the k-points of its magnetic group; the opposite direction, the
length of a direction, symmetry and the mesh; what it refuses."""

import dataclasses
import functools

import numpy as np
import pytest

import mdapy
from mdapy.calculators import DFT
from mdapy.calculators._dft import scf
from mdapy.errors import CalculationFailed, InvalidParameter
from mdapy.properties.electronic import MagneticAnisotropy, electronic_structure

from dft import espresso, gpu

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

HARTREE = 27.211386245988
BOHR = 0.529177210903
# Å, a tetragonal lattice of iron, one atom in each cell: a case of the
# tests, not a crystal of iron
A, C = 2.83, 3.113
CUT = 20.0  # hartree
MESH = 4
SIGMA = 0.01  # hartree, Gaussian
DIRECTIONS = [[0, 0, 1], [1, 0, 0], [1, 1, 0], [1, 0, 1]]


def iron():
    return mdapy.System(
        np.zeros((1, 3)), mdapy.Box(np.diag([A, A, C])), elements=["Fe"]
    )


@functools.lru_cache(maxsize=None)
def field(symmetry=True):
    """The calculator and the electronic structure of the collinear field."""
    dft = DFT(CUT * HARTREE, kpoints=(MESH, MESH, MESH), smearing="gaussian", sigma=SIGMA * HARTREE,
              pseudopotentials={"Fe": espresso.pseudo("pd-fr/Fe-sp_r.upf")}, magmoms=[2.5], bands=12,
              functional="lda_pw", tolerance=1e-10, symmetry=symmetry)  # fmt: skip
    return dft, electronic_structure(iron(), dft)


def test_against_pw():
    dft, es = field()
    energy = float(dft.compute(iron(), ("energy",)).energy) / HARTREE
    grid = dft.last["grid"]
    mae = es.magnetic_anisotropy(DIRECTIONS)
    assert isinstance(mae, MagneticAnisotropy)
    qe = espresso.force_theorem(np.diag([A, A, C]) / BOHR, np.zeros((1, 3)), "Fe",
                                espresso.pseudo("pd-fr/Fe-sp_r.upf"), CUT, [MESH] * 3, SIGMA, 2.5,
                                DIRECTIONS, 24, grid, extra="input_dft = 'sla+pw'")  # fmt: skip
    # the collinear field of the averaged file
    assert energy == pytest.approx(qe["energy"], abs=1e-7)
    assert es.fermi / HARTREE == pytest.approx(qe["fermi"], abs=1e-7)
    band = mae.band_energies / HARTREE
    fermi = mae.fermi / HARTREE
    # each direction, as close as the two fields
    np.testing.assert_allclose(band, qe["band"], atol=5e-7)
    np.testing.assert_allclose(fermi, qe["fermis"], atol=1e-7)
    # the anisotropy, closer still
    mine, theirs = band - band[0], qe["band"] - qe["band"][0]
    assert np.abs(theirs[1:]).min() > 1e-6  # the direction matters
    assert abs(theirs[2] - theirs[1]) > 1e-8  # in the plane too
    np.testing.assert_allclose(mine, theirs, atol=1e-10)
    np.testing.assert_allclose(
        fermi - fermi[0], qe["fermis"] - qe["fermis"][0], atol=1e-10
    )
    assert mae.kpoints.tolist() == qe["kpoints"]
    assert mae.kpoints.dtype == np.int32 and mae.mesh.tolist() == [MESH] * 3
    # the energies: band free energies less the first
    assert mae.energies[0] == 0.0
    assert np.abs(mae.energies[1:]).min() > 1e-5
    np.testing.assert_allclose(np.linalg.norm(mae.directions, axis=1), 1.0)


def test_a_functional_of_the_temperature():
    """The free energy of exchange and correlation at 3158 K: the energy of
    the anisotropy against self-consistent fields with spin-orbit coupling along the
    two axes, and near that of the LDA of cold electrons."""
    found = {}
    for functional in ("lda_pw", "lda_gdsmfb"):
        options = dict(kpoints=(MESH, MESH, MESH), functional=functional, tolerance=1e-11,
                       electron_temperature=SIGMA * HARTREE / 8.617333262e-5, bands=16,
                       pseudopotentials={"Fe": espresso.pseudo("pd-fr/Fe-sp_r.upf")})  # fmt: skip
        es = electronic_structure(iron(), DFT(CUT * HARTREE, magmoms=[2.5], **options))
        theorem = es.magnetic_anisotropy([[0, 0, 1], [1, 0, 0]]).energies[1]
        options["bands"] = 32
        ends = [
            DFT(CUT * HARTREE, magmoms=[[2.5 * x for x in u]], spin_orbit=True, **options)
            .compute(iron(), ("energy",)).energy
            for u in ([0, 0, 1], [1, 0, 0])
        ]  # fmt: skip
        found[functional] = theorem, ends[1] - ends[0]
        print(
            f"\n{functional}: {theorem:.4e}, self-consistent {ends[1] - ends[0]:.4e} eV"
        )
    for theorem, whole in found.values():
        assert theorem == pytest.approx(whole, rel=0.1)
    assert found["lda_gdsmfb"][0] == pytest.approx(found["lda_pw"][0], rel=0.2)


def test_what_does_not_matter():
    """The opposite direction (time reversal), equivalent directions of the
    crystal, the length of a direction, the operations of the magnetic group
    and the mesh given as one count or three."""
    _, es = field()
    mae = es.magnetic_anisotropy(
        [[0, 0, 1], [0, 0, -1], [0, 0, 3], [1, 0, 0], [0, 1, 0], [-1, 0, 0]]
    )
    np.testing.assert_allclose(mae.energies[:3], 0.0, atol=1e-9)
    np.testing.assert_allclose(mae.energies[3:], mae.energies[3], atol=1e-9)
    np.testing.assert_allclose(mae.directions[2], [0.0, 0.0, 1.0])
    _, plain = field(symmetry=False)
    without = plain.magnetic_anisotropy([[0, 0, 1], [1, 0, 0]])
    assert without.kpoints.tolist() == [MESH**3] * 2
    assert (mae.kpoints[[0, 3]] < MESH**3).all()
    np.testing.assert_allclose(without.energies[1], mae.energies[3], atol=1e-8)
    one = es.magnetic_anisotropy([1, 0, 0], mesh=3)
    assert one.energies.tolist() == [0.0] and one.mesh.tolist() == [3, 3, 3]
    three = es.magnetic_anisotropy([1, 0, 0], mesh=(3, 3, 3))
    assert three.band_energies == pytest.approx(one.band_energies, abs=1e-9)


@pytest.mark.parametrize(
    "directions, message",
    [
        ([[0, 0, 1, 0]], r"\(D, 3\) or \(3,\)"),
        (np.zeros((0, 3)), r"\(D, 3\) or \(3,\)"),
        ([[0, 0, 0]], "finite and not zero"),
        ([[np.nan, 0, 1]], "finite and not zero"),
    ],
)
def test_what_the_directions_refuse(directions, message):
    _, es = field()
    with pytest.raises(InvalidParameter, match=message):
        es.magnetic_anisotropy(directions)


def test_what_the_field_refuses():
    """Of the state of a field: no collinear spin, no fully relativistic
    file, ultrasoft or PAW files, DFT+U and HSE06; settings that spinors do
    not take; a band that does not converge."""
    dft, es = field()
    ground = dict(es._ElectronicStructure__fixed)  # the state of the field
    u = np.array([[1.0, 0.0, 0.0]])
    counts = np.array([MESH] * 3)
    with pytest.raises(
        InvalidParameter, match="turns the magnetization of collinear spins"
    ):
        dft._force_theorem({**ground, "spins": 4}, u, counts)
    with pytest.raises(InvalidParameter, match="needs fully relativistic"):
        dft._force_theorem({**ground, "files": ground["pseudos"]}, u, counts)
    augmented = dataclasses.replace(ground["files"][0], q=np.zeros((1, 1)))
    with pytest.raises(
        InvalidParameter, match="the force theorem takes norm-conserving"
    ):
        dft._force_theorem({**ground, "files": [augmented]}, u, counts)
    with pytest.raises(InvalidParameter, match="no DFT\\+U"):
        dft._force_theorem({**ground, "hubbard": {0: ("3D", 0.1)}}, u, counts)
    files = {"Fe": espresso.pseudo("pd-fr/Fe-sp_r.upf")}
    with pytest.raises(
        InvalidParameter, match='force theorem does not take functional="hse"'
    ):
        DFT(CUT * HARTREE, functional="hse", pseudopotentials=files)._force_theorem(
            ground, u, counts
        )
    # what scf.run refuses of spinors, as InvalidParameter
    with pytest.raises(
        InvalidParameter, match="r2scan takes none of noncollinear spin"
    ):
        DFT(CUT * HARTREE, functional="r2scan", pseudopotentials=files)._force_theorem(
            ground, u, counts
        )


def test_a_band_that_does_not_converge(monkeypatch):
    dft, es = field()
    ground = dict(es._ElectronicStructure__fixed)  # the state of the field
    real = scf.run

    def open_bands(*args, **kwargs):
        return {
            **real(*args, **{**kwargs, "davidson_iterations": 1}),
            "unconverged": [3],
        }

    monkeypatch.setattr(scf, "run", open_bands)
    with pytest.raises(CalculationFailed, match="3 bands did not converge along"):
        dft._force_theorem(ground, np.array([[0.0, 0.0, 1.0]]), np.array([2, 2, 2]))
