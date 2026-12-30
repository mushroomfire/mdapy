# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The mesh of k-points of kspacing over the strained cells of one crystal: that
of the unstrained cell in every finite difference and fit over small strains,
with a DFT whose fields an EAM computes, on any machine, and with the DFT."""

import hashlib
import re
import types

import numpy as np
import pytest

from mdapy.build import build_crystal
from mdapy.calculators import DFT, EAM, Overlay
from mdapy.calculators._dft import ground, loader, scf
from mdapy.calculators._dft.calculator import BOHR
from mdapy.core.box import Box
from mdapy.errors import InvalidParameter
from mdapy.properties._md_elastic import _born
from mdapy.properties.elastic import (
    elastic_constants,
    md_elastic_constants,
    pressure_elastic_constants,
    thermal_elastic_constants,
    third_order_elastic_constants,
)
from mdapy.properties.phonons import primitive_cell
from mdapy.properties.thermodynamics import quasi_harmonic

from calculators.eam_files import write_setfl
from dft import espresso, gpu, upf_files

ZHOU = EAM.zhou(["Al"])


class Recorded(DFT):
    """The settings and copies of the DFT, the energies of an EAM; keeps the atoms
    and the mesh of each cell, together with its copies."""

    def __init__(self, fields=ZHOU, **options):
        super().__init__(400.0, pseudopotentials={"Al": __file__}, **options)
        self.fields, self.seen = fields, []

    def compute(self, system, properties=("energy", "forces"), *, neighbors=None):
        self.seen.append((len(system), self._kpoint_mesh(system)))
        self.last = {"energy": 1.0}
        return self.fields.compute(system, properties)

    def meshes(self, atoms):
        return {mesh for n, mesh in self.seen if n == atoms}


@pytest.fixture
def without_gpu(monkeypatch):
    monkeypatch.setattr(loader, "module", lambda: types.SimpleNamespace())


def aluminium(a=4.0495):
    return build_crystal("fcc", a, elements="Al")


def switching(length, strain):
    """A kspacing whose mesh along a vector of a cubic cell of this length is 9
    and becomes another under the strain and not under its opposite."""
    return 2 * np.pi / length / 9 * (1 + abs(strain) / 2)


def test_elastic_constants_keep_the_mesh(without_gpu):
    crystal = aluminium()
    # compressed by the strain, the cell would take 10 points
    dft = Recorded(kspacing=switching(4.0495, 5e-3))
    short = crystal.with_box(Box(crystal.box.matrix * (1 - 5e-3)))
    assert dft._kpoint_mesh(crystal) == (9, 9, 9) != dft._kpoint_mesh(short)
    before = {k: v for k, v in vars(dft).items() if not k.endswith("__writer")}
    dft.last = kept = {"energy": 3.0}
    before["last"] = kept
    found = elastic_constants(crystal, dft, strain=5e-3, symmetry=False)
    assert len(dft.seen) >= 12 and dft.meshes(4) == {(9, 9, 9)}
    expected = elastic_constants(crystal, ZHOU, strain=5e-3, symmetry=False)
    np.testing.assert_allclose(found.constants, expected.constants, atol=1e-9)
    # the calculator comes out as it went in
    assert dft.kpoints is None and dft.last is kept and kept == {"energy": 3.0}
    after = {k: v for k, v in vars(dft).items() if not k.endswith("__writer")}
    assert before.keys() == after.keys()
    assert all(after[k] is before[k] for k in before)


def test_large_strains_and_pressures_keep_the_mesh(without_gpu):
    crystal = aluminium()
    settings = {"kspacing": switching(4.0495, 5e-3)}
    dft = Recorded(**settings)
    third_order_elastic_constants(crystal, dft)
    assert dft.meshes(4) == {(9, 9, 9)}
    dft = Recorded(**settings)
    result = pressure_elastic_constants(crystal, dft, [0.0, 10.0])
    assert dft._kpoint_mesh(result.systems[1]) != (9, 9, 9)
    assert dft.meshes(4) == {(9, 9, 9)}


def test_a_ground_state_to_start_from(without_gpu, tmp_path, monkeypatch):
    """A file of a ground state not used yet starts the copy, with its checks, and
    is still there for the calculator."""
    crystal = aluminium()
    pseudo = upf_files.write(tmp_path / "Al.upf")
    text = pseudo.read_text(encoding="utf-8")
    pseudo.write_text(text.replace('element="X"', 'element="Al"'), encoding="utf-8")
    digest = hashlib.sha256(pseudo.read_bytes()).hexdigest()
    state = {
        "parameters": {"pseudopotentials": {"Al": {"sha256": digest}}},
        "elements": ["Al"] * 4,
        "cell": crystal.box.matrix,
        "positions": crystal["positions"],
        "energy": -1.0,
        "fermi": 0.0,
        "forces": np.zeros((4, 3)),
        "density": np.full((1, 6, 6, 6), 0.25),
        "kpoints": np.zeros((1, 3)),
        "weights": np.ones(1),
        "eigenvalues": np.zeros((1, 1, 8)),
        "occupations": np.zeros((1, 1, 8)),
    }
    ground.write(tmp_path / "al.npz", state)
    dft = DFT(
        300.0,
        pseudopotentials={"Al": pseudo},
        kspacing=switching(4.0495, 1e-3),
        start=tmp_path / "al.npz",
    )
    # the first strained cell is not that of the file
    with pytest.raises(InvalidParameter, match="al.npz is of another cell"):
        elastic_constants(crystal, dft)

    class Begun(Exception):
        pass

    started = []

    def run(*args, **options):
        started.append(options.get("start_density"))
        raise Begun

    monkeypatch.setattr(scf, "run", run)
    copy = dft._for_small_strains(crystal)
    for calculator in (copy, copy, dft):
        with pytest.raises(Begun):
            calculator.compute(crystal)
    # used once by the copy, and then by the calculator itself
    assert started[1] is None
    np.testing.assert_allclose(started[0], 0.25 * BOHR**3)
    np.testing.assert_array_equal(started[2], started[0])


def test_given_kpoints_stay(without_gpu):
    dft = Recorded(kpoints=(3, 4, 5))
    assert dft._for_small_strains(aluminium()) is dft
    elastic_constants(aluminium(), dft)
    assert dft.meshes(4) == {(3, 4, 5)}


def test_other_calculators_and_a_sum(without_gpu, monkeypatch):
    crystal = aluminium()
    assert ZHOU._for_small_strains(crystal) is ZHOU
    two = Overlay([ZHOU, ZHOU])
    assert two._for_small_strains(crystal) is two
    monkeypatch.setattr(Recorded, "device", "cpu")
    dft = Recorded(kspacing=switching(4.0495, 1e-3))
    elastic_constants(crystal, Overlay([dft, ZHOU]), symmetry=False)
    assert dft.meshes(4) == {(9, 9, 9)}


def test_a_calculator_of_ones_own():
    """A class with the attributes of a Calculator that is none."""

    class Own:
        cutoff, implemented = ZHOU.cutoff, ZHOU.implemented

        def compute(self, system, properties):
            return ZHOU.compute(system, properties)

    own, zhou = (
        elastic_constants(aluminium(), c, relax=False).constants for c in (Own(), ZHOU)
    )
    np.testing.assert_array_equal(own, zhou)


def test_the_born_term_and_the_dynamics(without_gpu, monkeypatch):
    dft = Recorded(kspacing=switching(4.0495, 1e-6))
    _born(aluminium(), dft)
    assert len(dft.seen) == 13 and dft.meshes(4) == {(9, 9, 9)}
    # the runs of the strained boxes, those that find the box aside
    monkeypatch.setattr(Recorded, "device", "cpu")
    big = build_crystal("fcc", 4.0495, elements="Al", repeat=2)
    dft = Recorded(kspacing=0.12)
    held = []
    own = DFT._for_small_strains
    monkeypatch.setattr(
        Recorded,
        "_for_small_strains",
        lambda self, system: held.append(own(self, system)) or held[-1],
    )
    runs = {"equilibration": 2, "production": 4, "every": 2, "blocks": 2}
    md_elastic_constants(big, dft, 50.0, method="strain", **runs)
    assert len(held) == 1 and held[0].kpoints is not None and dft.kpoints is None
    strained = dft.seen[-12 * 6 :]  # six steps each of twelve runs
    assert {mesh for _, mesh in strained} == {held[0].kpoints}


@pytest.fixture
def copper(tmp_path):
    """The primitive cell of a crystal and a potential smooth at its cutoff."""
    potential = EAM(write_setfl(tmp_path / "CuNi.eam.alloy"))
    return primitive_cell(build_crystal("fcc", 3.29, elements="Cu")), potential


def test_quasi_harmonic_and_thermal_elastic_constants(without_gpu, copper):
    cell, potential = copper
    options = {"supercell": 4, "mesh": 4, "max_force": 1e-4, "max_stress": 1e-2}
    # the mesh changes as soon as the cell shrinks
    edge = np.linalg.norm(2 * np.pi * np.linalg.inv(cell.box.matrix), axis=0)[0]
    dft = Recorded(potential, kspacing=edge / 9 * (1 + 1e-4))
    smaller = cell.with_box(Box(cell.box.matrix * 0.99))
    assert dft._kpoint_mesh(cell) != dft._kpoint_mesh(smaller)
    qha = quasi_harmonic(cell, dft, [100.0, 300.0], **options)
    assert dft.meshes(1) == {dft._kpoint_mesh(cell)}
    assert len(dft.meshes(64)) == 1
    expected = quasi_harmonic(cell, potential, [100.0, 300.0], **options)
    np.testing.assert_allclose(qha.volume, expected.volume, rtol=1e-6)

    dft.seen.clear()
    thermal_elastic_constants(qha, dft, supercell=4, mesh=4, max_force=1e-4)
    assert len(dft.meshes(1)) == 1 and len(dft.meshes(64)) == 1

    # over a wide range, and under pressures, each cell takes that of kspacing
    dft.seen.clear()
    quasi_harmonic(cell, dft, [100.0], volumes=np.linspace(0.8, 1.09, 7), **options)
    assert len(dft.meshes(1)) > 1
    dft.seen.clear()
    quasi_harmonic(cell, dft, [100.0], pressures=np.linspace(-4, 12, 6), **options)
    assert len(dft.meshes(1)) > 1


def test_thermal_elastic_constants_of_far_volumes(without_gpu, copper):
    cell, potential = copper
    dft = Recorded(potential, kspacing=0.2)
    wide = quasi_harmonic(
        cell, potential, [100.0], volumes=np.array([0.7, 0.78, 0.86, 0.95, 1.04]),
        supercell=4, mesh=4, max_force=1e-4, max_stress=1e-2,
    )  # fmt: skip
    thermal_elastic_constants(wide, dft, method="quasi-static", max_force=1e-4)
    # one for all strains of a cell, by the cell
    assert len(dft.meshes(1)) == len({dft._kpoint_mesh(c) for c in wide.cells[1:]}) > 1


def test_aluminium_on_the_gpu(monkeypatch, tmp_path):
    """At 0.12 1/Å the cell takes 13 points along each vector, stretched by 0.5 %
    14: C11 is that of 13 throughout, and the calculator goes on from its own
    state as if nothing had run in between."""
    gpu.device()
    pseudo = {"Al": espresso.pseudo("Al_std.upf")}
    options = {
        "pseudopotentials": pseudo,
        "smearing": "marzari-vanderbilt",
        "sigma": 0.25,
        "tolerance": 1e-9,
    }
    crystal = aluminium(4.03)
    log = tmp_path / "dft.log"
    dft = DFT(300.0, kspacing=0.12, restart=True, log=log, **options)
    first = dft.compute(crystal, ("energy",)).energy
    last, content = dft.last, dict(dft.last)
    found = elastic_constants(crystal, dft, strain=5e-3).constants
    assert dft.kpoints is None and dft.kspacing == 0.12
    assert dft.last is last and dft.last.keys() == content.keys()
    assert all(dft.last[k] is content[k] for k in content)
    again = dft.compute(crystal, ("energy",)).energy
    assert dft.last["restarted"] and dft.last["kpoints"] == (13, 13, 13)
    assert dft.last["iterations"] <= 3 and abs(again - first) < 1e-6
    # one log, the strained cells between the two of the calculator
    numbers = [
        int(n)
        for n in re.findall(r"^# calculation (\d+): 4 atoms", log.read_text(), re.M)
    ]
    assert numbers == list(range(1, len(numbers) + 1)) and len(numbers) > 5

    given = DFT(300.0, kpoints=(13, 13, 13), restart=True, **options)
    expected = elastic_constants(crystal, given, strain=5e-3).constants
    np.testing.assert_allclose(found, expected, atol=0.02)
    # and without the mesh held
    monkeypatch.setattr(DFT, "_for_small_strains", lambda self, system: self)
    switched = DFT(300.0, kspacing=0.12, **options)
    changed = elastic_constants(crystal, switched, strain=5e-3).constants
    print("held", found[0, 0], "given", expected[0, 0], "switched", changed[0, 0])
    assert abs(changed[0, 0] - expected[0, 0]) > 3
