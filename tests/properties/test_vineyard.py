# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The rate of the jump of a vacancy in tungsten (Zhou's EAM) in harmonic
transition state theory: the modes of a perfect crystal of 54 atoms are its
phonons at the 27 wave vectors its box holds; the jump's states have every
mode stable but one of the saddle point, the barrier of the band, an attempt
frequency of tens of THz that the displacement does not change, the rate of
Arrhenius; the errors."""

import math

import numpy as np
import pytest

import mdapy
from mdapy import units
from mdapy.build import add_vacancies, build_crystal
from mdapy.calculators import EAM, Calculator, CalculatorResult
from mdapy.errors import InvalidParameter
from mdapy.properties._vineyard import _THZ, _modes
from mdapy.properties.phonons import phonons
from mdapy.properties.transport import VineyardResult, vineyard_rate
from mdapy.simulation import minimize, neb

FINE = dict(max_force=1e-8, max_steps=100000)


@pytest.fixture(scope="module")
def tungsten():
    """The potential and its lattice constant."""
    eam = EAM.zhou(["W"])
    unit = minimize(build_crystal("bcc", 3.165, elements="W"), eam, cell="full",
                    max_stress=1e-7, **FINE).system  # fmt: skip
    return eam, unit.box.matrix[0, 0]


@pytest.fixture(scope="module")
def jump(tungsten):
    """The band of the jump of a vacancy along [111] in 4 x 4 x 4 cells."""
    eam, a = tungsten
    crystal = build_crystal("bcc", a, elements="W", repeat=(4, 4, 4))
    positions = crystal["positions"]
    neighbor = int(np.argmin(np.linalg.norm(positions - positions[0] - a / 2, axis=1)))
    jumped = positions.copy()
    jumped[neighbor] = positions[0]
    first = minimize(add_vacancies(crystal, atoms=[0]), eam, **FINE).system
    second = minimize(
        add_vacancies(crystal.with_columns(positions=jumped), atoms=[0]), eam, **FINE
    ).system
    band = neb(first, second, eam, images=5, max_force=1e-5, max_steps=20000)
    assert band.converged
    return band, band.images[0], band.images[band.highest]


def test_the_modes_of_a_crystal_are_its_phonons(tungsten):
    eam, a = tungsten
    unit = build_crystal("bcc", a, elements="W")
    found = phonons(unit, eam, supercell=3, displacement=0.005)
    q = np.stack(np.meshgrid(*[np.arange(3) / 3] * 3, indexing="ij"), -1).reshape(-1, 3)
    # the three translations, at Gamma, left out
    theirs = np.sort(found.frequencies(q).reshape(-1))[3:]
    ours = np.sqrt(_modes(build_crystal("bcc", a, elements="W", repeat=3), eam, 0.005))
    ours *= _THZ
    assert ours.shape == theirs.shape == (3 * 54 - 3,)
    np.testing.assert_allclose(ours, theirs, atol=2e-3)


@pytest.fixture(scope="module")
def rate(jump):
    _, initial, saddle = jump
    return vineyard_rate(initial, saddle, EAM.zhou(["W"]))


def test_the_jump_of_a_vacancy(jump, rate):
    band, initial, saddle = jump
    eam = EAM.zhou(["W"])
    result = rate
    assert isinstance(result, VineyardResult)
    assert not result.initial.flags.writeable
    assert result.barrier == pytest.approx(band.barrier, abs=1e-10)
    n = len(initial)
    assert result.initial.shape == (3 * n - 3,) and result.saddle.shape == (3 * n - 4,)
    assert (np.diff(result.initial) >= 0).all() and result.initial[0] > 0
    assert result.saddle[0] > 0 and result.unstable > 0
    print(f"\nbarrier {result.barrier:.4f} eV, prefactor {result.prefactor:.4f} THz, "
          f"unstable mode {result.unstable:.4f}i THz")  # fmt: skip
    assert 1.0 < result.prefactor < 100.0
    # the product of the frequencies of the initial state over those of the
    # saddle point, by logarithms
    product = np.exp(np.log(result.initial).sum() - np.log(result.saddle).sum())
    assert result.prefactor == pytest.approx(product, rel=1e-12)
    # Arrhenius
    temperature = np.array([600.0, 1200.0])
    expected = (
        result.prefactor
        * 1e12
        * np.exp(-result.barrier / (units.BOLTZMANN * temperature))
    )
    np.testing.assert_allclose(result.rate(temperature), expected, rtol=1e-12)
    assert isinstance(result.rate(900.0), float)
    # the displacement of the derivatives does not matter
    finer = vineyard_rate(initial, saddle, eam, displacement=0.0025)
    assert finer.prefactor == pytest.approx(result.prefactor, rel=1e-3)
    assert finer.unstable == pytest.approx(result.unstable, rel=1e-3)


class _EnergyOnly(Calculator):
    cutoff = 0.0
    implemented = frozenset({"energy"})

    def compute(self, system, properties=("energy",), *, neighbors=None):
        return CalculatorResult(energy=0.0)


def test_the_order_of_the_atoms_does_not_matter(jump, rate):
    _, initial, saddle = jump
    turned = saddle.gather(np.arange(len(saddle))[::-1])
    again = vineyard_rate(initial, turned, EAM.zhou(["W"]))
    np.testing.assert_allclose(again.prefactor, rate.prefactor, rtol=1e-6)
    np.testing.assert_allclose(again.barrier, rate.barrier, atol=1e-9)


def test_errors(jump, rate):
    _, initial, saddle = jump
    eam = EAM.zhou(["W"])
    with pytest.raises(InvalidParameter, match="not a minimum: 1 modes of negative"):
        vineyard_rate(saddle, saddle, eam)
    with pytest.raises(InvalidParameter, match="has 0 unstable modes, not one"):
        vineyard_rate(initial, initial, eam)
    with pytest.raises(InvalidParameter, match="the states have 127 and 126 atoms"):
        vineyard_rate(initial, add_vacancies(saddle, atoms=[0]), eam)
    other = np.array(saddle["element"], dtype=object)
    other[3] = "Mo"
    with pytest.raises(InvalidParameter, match="their elements differ"):
        vineyard_rate(initial, saddle.with_columns(element=other), eam)
    heavy = np.full(len(saddle), 183.84)
    heavy[3] = 186.0
    with pytest.raises(InvalidParameter, match="their masses differ"):
        vineyard_rate(initial, saddle.with_columns(mass=heavy), eam)
    with pytest.raises(InvalidParameter, match="need the mass of every atom"):
        vineyard_rate(initial.drop("element"), saddle.drop("element"), eam)
    larger = saddle.with_box(mdapy.Box(saddle.box.matrix * 1.01))
    with pytest.raises(InvalidParameter, match="in the same box"):
        vineyard_rate(initial, larger, eam)
    open_box = mdapy.Box(saddle.box.matrix, pbc=[True, True, False])
    with pytest.raises(InvalidParameter, match="periodic in every direction"):
        vineyard_rate(initial, saddle.with_box(open_box), eam)
    one = mdapy.System(np.zeros((1, 3)), mdapy.Box(5.0), elements=["W"])
    with pytest.raises(InvalidParameter, match="two atoms or more"):
        vineyard_rate(one, one, eam)
    with pytest.raises(InvalidParameter, match="displacement must be positive"):
        vineyard_rate(initial, saddle, eam, displacement=0.0)
    with pytest.raises(InvalidParameter, match="does not compute"):
        vineyard_rate(initial, saddle, _EnergyOnly())
    with pytest.raises(InvalidParameter, match="temperatures must be positive"):
        rate.rate([300.0, 0.0])
    assert math.isfinite(rate.rate(300.0))
