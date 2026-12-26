# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The activation volume of the jump of a vacancy along [111] in tungsten
(Zhou's EAM): the change of the elastic dipole symmetric about [111]; against
the barriers of bands found again in strained boxes, dE/d epsilon = -dP to
0.5 %; the activation volume tensor against the barrier under a shear
stress, its strain S sigma in the box; the errors."""

import numpy as np
import pytest

import mdapy
from mdapy import units
from mdapy.build import add_vacancies, build_crystal
from mdapy.calculators import EAM, Calculator, CalculatorResult
from mdapy.errors import InvalidParameter
from mdapy.properties.defects import ActivationVolumeResult, activation_volume
from mdapy.properties.elastic import elastic_constants
from mdapy.simulation import minimize, neb

FINE = dict(max_force=1e-8, max_steps=100000)


@pytest.fixture(scope="module")
def tungsten():
    """The potential, its lattice of four cells a side, the neighbor along
    [111] of atom 0 and the elastic constants."""
    eam = EAM.zhou(["W"])
    unit = minimize(build_crystal("bcc", 3.165, elements="W"), eam, cell="full",
                    max_stress=1e-7, **FINE).system  # fmt: skip
    a = unit.box.matrix[0, 0]
    perfect = build_crystal("bcc", a, elements="W", repeat=(4, 4, 4))
    positions = perfect["positions"]
    neighbor = int(np.argmin(np.linalg.norm(positions - positions[0] - a / 2, axis=1)))
    return eam, perfect, neighbor, elastic_constants(unit, eam)


def _band(eam, perfect, neighbor, strain):
    """The band of the jump of the vacancy at atom 0 to the site of its
    neighbor, in the box strained by strain, the atoms with it."""
    deformation = np.eye(3) + strain
    crystal = mdapy.System(perfect["positions"] @ deformation,
                           mdapy.Box(perfect.box.matrix @ deformation),
                           elements=perfect.table["element"].to_list())  # fmt: skip
    first = add_vacancies(crystal, atoms=[0])
    jumped = crystal["positions"].copy()
    jumped[neighbor] = crystal["positions"][0]
    second = add_vacancies(crystal.with_columns(positions=jumped), atoms=[0])
    first = minimize(first, eam, **FINE).system
    second = minimize(second, eam, **FINE).system
    band = neb(first, second, eam, images=5, max_force=1e-5, max_steps=20000)
    assert band.converged
    return band


def _symmetric(e):
    return 0.5 * (e + e.T)


@pytest.fixture(scope="module")
def jump(tungsten):
    eam, perfect, neighbor, elastic = tungsten
    band = _band(eam, perfect, neighbor, np.zeros((3, 3)))
    result = activation_volume(
        band.images[0], band.images[band.highest], eam, elastic=elastic
    )
    return band, result


def test_the_jump_of_a_vacancy(tungsten, jump):
    band, result = jump
    assert isinstance(result, ActivationVolumeResult)
    assert not result.dipole.flags.writeable
    assert result.barrier == pytest.approx(band.barrier, abs=1e-10)
    p = result.dipole
    # symmetric about [111], along which the atom jumps
    np.testing.assert_allclose(np.diag(p), p[0, 0], atol=1e-6)
    np.testing.assert_allclose(p[[0, 0, 1], [1, 2, 2]], p[0, 1], atol=1e-6)
    print(f"\nbarrier {result.barrier:.4f} eV, dP {p[0, 0]:.4f} and {p[0, 1]:.4f} eV, "
          f"activation volume {np.trace(result.volume):.4f} Å³")  # fmt: skip


@pytest.mark.parametrize("pair", [(0, 0), (0, 1)])
def test_the_barrier_under_strain(tungsten, jump, pair):
    eam, perfect, neighbor, _ = tungsten
    _, result = jump
    step = 1e-3
    strain = np.zeros((3, 3))
    strain[pair] = step
    strain = _symmetric(strain)
    barriers = [_band(eam, perfect, neighbor, s * strain).barrier for s in (1, -1)]
    slope = (barriers[0] - barriers[1]) / (2 * step)
    expected = -(result.dipole * strain).sum() / step
    print(f"\n{pair}: dE/d epsilon {slope:.5f} eV, -dP {expected:.5f} eV")
    assert slope == pytest.approx(expected, rel=5e-3)


def test_the_barrier_under_a_stress(tungsten, jump):
    eam, perfect, neighbor, elastic = tungsten
    _, result = jump
    # a shear stress of 0.5 GPa in xy and the strain it makes, S sigma
    stress = np.zeros(6)
    stress[5] = 0.5
    strain = np.linalg.solve(elastic.constants, stress)
    tensor = np.diag(strain[:3])
    tensor[1, 2] = tensor[2, 1] = 0.5 * strain[3]
    tensor[0, 2] = tensor[2, 0] = 0.5 * strain[4]
    tensor[0, 1] = tensor[1, 0] = 0.5 * strain[5]
    changes = [_band(eam, perfect, neighbor, s * tensor).barrier - result.barrier
               for s in (1, -1)]  # fmt: skip
    change = 0.5 * (changes[0] - changes[1])
    # the stress lowers the barrier by its product with the activation volume,
    # sigma_xy and sigma_yx
    expected = -2 * 0.5 * result.volume[0, 1] / units.EV_PER_A3_TO_GPA
    print(
        f"\n0.5 GPa in xy: the barrier changes by {change:.6f} eV, -sigma dV {expected:.6f} eV"
    )
    assert change == pytest.approx(expected, rel=5e-3)


class _EnergyOnly(Calculator):
    cutoff = 0.0
    implemented = frozenset({"energy", "forces"})

    def compute(self, system, properties=("energy", "forces"), *, neighbors=None):
        return CalculatorResult(energy=0.0, forces=np.zeros((len(system), 3)))


def test_errors(tungsten, jump):
    eam, perfect, _, _ = tungsten
    band, _ = jump
    initial, saddle = band.images[0], band.images[band.highest]
    assert activation_volume(initial, saddle, eam).volume is None
    with pytest.raises(InvalidParameter, match="the states have 127 and 128 atoms"):
        activation_volume(initial, perfect, eam)
    other = np.array(saddle["element"], dtype=object)
    other[3] = "Mo"
    with pytest.raises(InvalidParameter, match="their elements differ"):
        activation_volume(initial, saddle.with_columns(element=other), EAM.zhou(["W", "Mo"]))  # fmt: skip
    larger = saddle.with_box(mdapy.Box(saddle.box.matrix * 1.01))
    with pytest.raises(InvalidParameter, match="in the same box"):
        activation_volume(initial, larger, eam)
    open_box = mdapy.Box(saddle.box.matrix, pbc=[True, True, False])
    with pytest.raises(InvalidParameter, match="periodic in every direction"):
        activation_volume(initial, saddle.with_box(open_box), eam)
    with pytest.raises(InvalidParameter, match="does not compute"):
        activation_volume(initial, saddle, _EnergyOnly())
    with pytest.raises(InvalidParameter, match="elastic is an ElasticResult or"):
        activation_volume(initial, saddle, eam, elastic=np.eye(2))
