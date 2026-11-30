# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The elastic dipole of a point defect in tungsten (Zhou's EAM): of a vacancy
isotropic and negative, of a <111> dumbbell trigonal; their relaxation volumes
against the strain of the box relaxed to zero stress around them, linear
elasticity in both, to 0.6 % in 1024 sites (they part as 1/V); the dipole of a
turned crystal turned; taken as they are; the errors. (Zhou's fcc metals cut
off at their fifth neighbors, which makes their vacancies drift with the size
of the cell, by both measures alike.)"""

import numpy as np
import pytest

import mdapy
from mdapy.build import add_interstitials, add_vacancies, build_crystal
from mdapy.calculators import EAM, Calculator, CalculatorResult
from mdapy.errors import InvalidParameter
from mdapy.properties.defects import ElasticDipoleResult, elastic_dipole
from mdapy.properties.elastic import elastic_constants
from mdapy.simulation import minimize

TIGHT = dict(cell="full", max_force=1e-7, max_stress=1e-7, max_steps=100000)
FINE = dict(max_force=1e-7, max_steps=100000)


@pytest.fixture(scope="module")
def tungsten():
    """The potential, the relaxed lattice of eight cells a side, and its
    elastic constants."""
    eam = EAM.zhou(["W"])
    unit = minimize(build_crystal("bcc", 3.165, elements="W"), eam, **TIGHT).system
    a = unit.box.matrix[0, 0]
    perfect = minimize(
        build_crystal("bcc", a, elements="W", repeat=(8, 8, 8)), eam, **TIGHT
    ).system
    return eam, perfect, elastic_constants(unit, eam)


def _dumbbell(perfect):
    """A <111> dumbbell at the site of atom 0."""
    site = perfect["positions"][0]
    step = 0.8 * np.ones(3) / np.sqrt(3)
    return add_interstitials(add_vacancies(perfect, atoms=[0]), "W",
                             positions=[site + step, site - step])  # fmt: skip


def _box(perfect, defect, eam):
    """The volume times the strain of the box relaxed to zero stress around
    the defect."""
    relaxed = minimize(defect, eam, **TIGHT)
    assert relaxed.converged
    f = np.linalg.solve(perfect.box.matrix, relaxed.system.box.matrix) - np.eye(3)
    return perfect.box.volume * 0.5 * (f + f.T)


def test_a_vacancy(tungsten):
    eam, perfect, elastic = tungsten
    vacancy = add_vacancies(perfect, atoms=[0])
    result = elastic_dipole(perfect, vacancy, eam, elastic=elastic, **FINE)
    assert isinstance(result, ElasticDipoleResult)
    assert not result.dipole.flags.writeable
    # isotropic, pulling the crystal in
    np.testing.assert_allclose(
        result.dipole, result.dipole[0, 0] * np.eye(3), atol=1e-9
    )
    assert result.dipole[0, 0] < -2.0
    assert len(result.system) == len(perfect) - 1
    box = _box(perfect, vacancy, eam)
    print(f"\nvacancy: P = {result.dipole[0, 0]:.4f} eV, relaxation volume "
          f"{np.trace(result.relaxation_volume):.4f} Å³, of the box {np.trace(box):.4f} Å³")  # fmt: skip
    np.testing.assert_allclose(result.relaxation_volume, box, rtol=6e-3, atol=1e-6)


def test_a_dumbbell(tungsten):
    eam, perfect, elastic = tungsten
    dumbbell = _dumbbell(perfect)
    result = elastic_dipole(perfect, dumbbell, eam, elastic=elastic.constants, **FINE)
    p = result.dipole
    # trigonal about [111], pushing the crystal apart
    np.testing.assert_allclose(np.diag(p), p[0, 0], atol=1e-8)
    np.testing.assert_allclose(p[[0, 0, 1], [1, 2, 2]], p[0, 1], atol=1e-8)
    assert p[0, 0] > p[0, 1] > 5.0
    box = _box(perfect, dumbbell, eam)
    print(f"\ndumbbell: P = {p[0]} eV, relaxation volume {result.relaxation_volume[0]} Å³, "
          f"of the box {box[0]} Å³")  # fmt: skip
    np.testing.assert_allclose(
        result.relaxation_volume, box, rtol=0, atol=6e-3 * np.abs(box).max()
    )


def test_the_dipole_turns_with_the_crystal(tungsten):
    eam, perfect, _ = tungsten
    small = build_crystal("bcc", perfect.box.matrix[0, 0] / 8, elements="W",
                          repeat=(4, 4, 4))  # fmt: skip
    p = elastic_dipole(small, _dumbbell(small), eam, **FINE).dipole
    angle = 0.3
    turn = np.array([[np.cos(angle), -np.sin(angle), 0.0],
                     [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]])  # fmt: skip

    def turned(system):
        return mdapy.System(system["positions"] @ turn.T,
                            mdapy.Box(system.box.matrix @ turn.T),
                            elements=system.table["element"].to_list())  # fmt: skip

    q = elastic_dipole(turned(small), turned(_dumbbell(small)), eam, **FINE).dipole
    np.testing.assert_allclose(q, turn @ p @ turn.T, atol=1e-5)


def test_as_they_are(tungsten):
    eam, perfect, _ = tungsten
    dumbbell = _dumbbell(perfect)
    unrelaxed = elastic_dipole(perfect, dumbbell, eam, relax=False)
    assert unrelaxed.relaxation_volume is None
    assert unrelaxed.system is dumbbell
    relaxed = elastic_dipole(perfect, dumbbell, eam)
    # the atoms of the dumbbell pressed together push harder
    assert np.trace(unrelaxed.dipole) > np.trace(relaxed.dipole) + 1.0


class _EnergyOnly(Calculator):
    cutoff = 0.0
    implemented = frozenset({"energy", "forces"})

    def compute(self, system, properties=("energy", "forces"), *, neighbors=None):
        return CalculatorResult(energy=0.0, forces=np.zeros((len(system), 3)))


def test_errors(tungsten):
    eam, perfect, _ = tungsten
    vacancy = add_vacancies(perfect, atoms=[0])
    larger = mdapy.System(
        vacancy["positions"], mdapy.Box(perfect.box.matrix * 1.01), elements=["W"] * len(vacancy)
    )  # fmt: skip
    with pytest.raises(InvalidParameter, match="in the box of the perfect crystal"):
        elastic_dipole(perfect, larger, eam)
    open_box = mdapy.Box(perfect.box.matrix, pbc=[True, True, False])
    with pytest.raises(InvalidParameter, match="periodic in every direction"):
        elastic_dipole(perfect, vacancy.with_box(open_box), eam)
    with pytest.raises(InvalidParameter, match="does not compute"):
        elastic_dipole(perfect, vacancy, _EnergyOnly())
    with pytest.raises(InvalidParameter, match="elastic is an ElasticResult or"):
        elastic_dipole(perfect, vacancy, eam, elastic=np.eye(3))
    with pytest.raises(InvalidParameter, match="cannot be inverted"):
        elastic_dipole(perfect, vacancy, eam, elastic=np.zeros((6, 6)))
    with pytest.raises(InvalidParameter, match="did not converge in 1 steps"):
        elastic_dipole(perfect, _dumbbell(perfect), eam, max_steps=1)
