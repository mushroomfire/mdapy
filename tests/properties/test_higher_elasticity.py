# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Elastic constants of third order and under pressure."""

from itertools import product

import numpy as np
import pytest

from mdapy import Box, units
from mdapy.build import build_crystal
from mdapy.calculators import Morse, StillingerWeber
from mdapy.errors import InvalidParameter
from mdapy.properties import _pressure_elastic
from mdapy.properties._elastic import _PAIRS, _strained, _voigt
from mdapy.properties._thermal_elastic import _deformed, _strain
from mdapy.properties._third_order import _UNITS, _invariant
from mdapy.properties.elastic import (
    elastic_constants,
    pressure_elastic_constants,
    third_order_elastic_constants,
)
from mdapy.properties.phonons import phonons, primitive_cell
from mdapy.simulation import minimize

GPA = units.EV_PER_A3_TO_GPA
# D0 in eV, alpha in 1/Å, r0 in Å and the cutoff, between two shells of fcc
D0, ALPHA, R0, CUTOFF = 0.3429, 1.3588, 2.866, 4.9
MORSE = Morse({"Cu": (D0, ALPHA, R0)}, CUTOFF)


# phonopy and pymatgen ask spglib for the old error handling, which it deprecates; a
# test that waits for another warning sees that one too
OLD_ERRORS = "ignore:Set OLD_ERROR_HANDLING:DeprecationWarning"


def turn(axis, degrees):
    """The rotation about an axis."""
    x, y, z = np.array(axis) / np.linalg.norm(axis)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    angle = np.radians(degrees)
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def rotated(system, rotation):
    return system.with_box(Box(system.box.matrix @ rotation.T)).with_columns(
        positions=system["positions"] @ rotation.T
    )


def lattice_sums(cell):
    """The stress and the elastic constants of second and third order in GPa of
    a crystal of one atom per cell: derivatives with respect to the Lagrangian
    strain, under which a vector X has the squared length X (1 + 2 eta) X."""
    x = np.array([v for v in product(range(-4, 5), repeat=3) if any(v)]) @ cell
    x = x[np.linalg.norm(x, axis=1) < CUTOFF]
    r = np.linalg.norm(x, axis=1)
    e = np.exp(-ALPHA * (r - R0))
    # derivatives with respect to the distance, then to its square
    f1 = D0 * (-2 * ALPHA * e**2 + 2 * ALPHA * e)
    f2 = D0 * (4 * ALPHA**2 * e**2 - 2 * ALPHA**2 * e)
    f3 = D0 * (-8 * ALPHA**3 * e**2 + 2 * ALPHA**3 * e)
    g1 = f1 / (2 * r)
    g2 = (f2 - f1 / r) / (4 * r**2)
    g3 = (f3 - 3 * f2 / r + 3 * f1 / r**2) / (8 * r**3)
    m = np.array([x[:, i] * x[:, j] for i, j in _PAIRS])
    scale = GPA / (2 * abs(np.linalg.det(cell)))
    return (
        scale * 2 * m @ g1,
        scale * 4 * np.einsum("in,jn,n->ij", m, m, g2),
        scale * 8 * np.einsum("in,jn,kn,n->ijk", m, m, m, g3),
    )


@pytest.fixture(scope="module")
def silicon(tmp_path_factory):
    """Silicon of Stillinger and Weber at rest, whose atoms relax under strain."""
    path = tmp_path_factory.mktemp("sw") / "Si.sw"
    path.write_text(
        "Si Si Si 2.1683 2.0951 1.80 21.0 1.20 -0.333333333333 "
        "7.049556277 0.6022245584 4.0 0.0 0.0\n"
    )
    potential = StillingerWeber(path)
    cell = minimize(
        build_crystal("diamond", 5.431, elements="Si"),
        potential,
        cell="full",
        max_force=1e-9,
        max_stress=1e-8,
        max_steps=5000,
    ).system
    return potential, cell


@pytest.mark.parametrize("symmetry", (True, False))
def test_constants_are_the_lattice_sums(symmetry):
    # compressed by 9 GPa and turned, so every constant and the stress differ from zero
    crystal = rotated(build_crystal("fcc", 3.65, elements="Cu"), turn([1, 2, 5], 40))
    cell = primitive_cell(crystal)
    stress, second, third = lattice_sums(cell.box.matrix)
    result = third_order_elastic_constants(cell, MORSE, strain=0.01, symmetry=symmetry)
    assert result.cells == (9 if symmetry else 45)
    np.testing.assert_allclose(_voigt(result.stress), stress, atol=1e-8)
    np.testing.assert_allclose(result.second, second, atol=2e-4)
    np.testing.assert_allclose(result.third, third, atol=2e-3)
    assert np.abs(third).min() > 1e-3 and np.abs(third).max() > 1000
    # the estimates of the errors are above the errors
    assert result.third_errors.max() > np.abs(result.third - third).max()
    assert 0 < result.third_errors.max() < 2e-3 * np.abs(third).max()
    # elastic_constants returns the stress-strain coefficients: C − P(δδ + δδ − δδ)
    pressure = -stress[:3].mean()
    assert pressure > 5
    birch = second + pressure * (
        np.block([[np.ones((3, 3)), np.zeros((3, 3))], [np.zeros((3, 6))]])
        - np.diag([2, 2, 2, 1, 1, 1])
    )
    np.testing.assert_allclose(
        elastic_constants(cell, MORSE, strain=1e-4).constants, birch, atol=1e-4
    )


def test_energy_follows_the_expansion(silicon):
    """Silicon under a stress of low symmetry, whose atoms relax under strain: what
    second and third order leave out of the energy is of fourth order."""
    potential, cell = silicon
    sheared = _deformed(
        primitive_cell(cell), np.array([0.01, -0.02, 0.015, 0.03, -0.02, 0.01])
    )
    crystal = minimize(sheared, potential, max_force=1e-10, max_steps=20000).system
    result = third_order_elastic_constants(
        crystal, potential, strain=0.01, max_force=1e-7
    )
    assert result.cells == 45
    volume = crystal.box.volume / GPA
    direction = np.array([0.5, -0.3, 0.4, 0.6, -0.2, 0.7])

    def energy(eta):
        strained = _deformed(crystal, eta)
        return minimize(strained, potential, max_force=1e-8, max_steps=20000).energy

    left = []
    for size in (0.01, 0.02):
        eta = size * direction
        orders = (
            _voigt(result.stress) @ eta,
            0.5 * eta @ result.second @ eta,
            result.third @ eta @ eta @ eta / 6,
        )
        left.append(energy(eta) - energy(0 * eta) - volume * sum(orders))
        assert abs(left[-1]) < 0.1 * abs(volume * orders[2])
    assert left[1] / left[0] == pytest.approx(16, rel=0.1)


def test_symmetry_of_hcp():
    """hcp, whose atoms relax: the constants computed without symmetry obey the
    relations of the hexagonal crystal and are those with symmetry."""
    potential = Morse({"Cu": (D0, ALPHA, R0)}, 5.0)
    cell = minimize(
        build_crystal("hcp", 2.65, c=4.3, elements="Cu"),
        potential,
        cell="full",
        max_force=1e-9,
        max_stress=1e-7,
        max_steps=20000,
    ).system
    a = third_order_elastic_constants(cell, potential, max_force=1e-8)
    b = third_order_elastic_constants(cell, potential, max_force=1e-8, symmetry=False)
    assert (a.cells, b.cells) == (19, 45)
    # up to the truncation of the finite differences, which differs
    np.testing.assert_allclose(a.second, b.second, atol=0.002)
    np.testing.assert_allclose(a.third, b.third, atol=0.02)
    c = b.third
    # C166 = (−2 C111 − C112 + 3 C222) / 4, C456 = (C155 − C144) / 2
    assert c[0, 5, 5] == pytest.approx(
        (-2 * c[0, 0, 0] - c[0, 0, 1] + 3 * c[1, 1, 1]) / 4, abs=0.02
    )
    assert c[3, 4, 5] == pytest.approx((c[0, 4, 4] - c[0, 3, 3]) / 2, abs=0.02)
    clamped = third_order_elastic_constants(cell, potential, relax=False)
    assert np.abs(clamped.third - a.third).max() > 10
    # the derivatives with pressure, of a crystal whose axes shorten differently
    p = pressure_elastic_constants(
        cell, potential, [-0.2, 0.2], max_force=1e-7, max_stress=1e-6
    )
    slope = (p.constants[1] - p.constants[0]) / 0.4
    np.testing.assert_allclose(a.pressure_derivatives(), slope, atol=5e-3)
    assert a.bulk_modulus_derivative() == pytest.approx(
        (p.results[1].bulk_modulus("reuss") - p.results[0].bulk_modulus("reuss")) / 0.4,
        abs=5e-3,
    )


GROUPS = {  # generators, and the independent constants of second and third order
    "1": ([], 21, 56),
    "2": ([turn([0, 1, 0], 180)], 13, 32),
    "222": ([turn([0, 0, 1], 180), turn([1, 0, 0], 180)], 9, 20),
    "4": ([turn([0, 0, 1], 90)], 7, 16),
    "422": ([turn([0, 0, 1], 90), turn([1, 0, 0], 180)], 6, 12),
    "3": ([turn([0, 0, 1], 120)], 7, 20),
    "32": ([turn([0, 0, 1], 120), turn([1, 0, 0], 180)], 6, 14),
    "6": ([turn([0, 0, 1], 60)], 5, 12),
    "622": ([turn([0, 0, 1], 60), turn([1, 0, 0], 180)], 5, 10),
    "23": ([turn([0, 0, 1], 180), turn([1, 1, 1], 120)], 3, 8),
    "432": ([turn([0, 0, 1], 90), turn([1, 1, 1], 120)], 3, 6),
}


@pytest.mark.parametrize("name", GROUPS)
def test_number_of_independent_constants(name):
    generators, second, third = GROUPS[name]
    group = [np.eye(3)]
    for a in group:  # grows as it is read, until every product is in it
        for b in generators:
            if not any(np.allclose(a @ b, g) for g in group):
                group.append(a @ b)
    turns = np.einsum("pab,kac,kbd,qcd->kpq", _UNITS, group, group, _UNITS)
    assert len(_invariant(turns, 2)) == second
    assert len(_invariant(turns, 3)) == third
    assert _pressure_elastic._is_cubic(np.array(group)) == (second == 3)


def test_silicon_under_pressure(silicon):
    potential, cell = silicon
    third = third_order_elastic_constants(cell, potential, max_force=1e-6)
    result = pressure_elastic_constants(
        cell, potential, [-0.2, 0.2, 10.0], max_force=1e-7, max_stress=1e-6
    )
    # the straight lines of the third order are the tangents at rest
    slope = (result.constants[1] - result.constants[0]) / 0.4
    np.testing.assert_allclose(third.pressure_derivatives(), slope, atol=3e-3)
    bulk = [r.bulk_modulus() for r in result.results]
    assert third.bulk_modulus_derivative() == pytest.approx(
        (bulk[1] - bulk[0]) / 0.4, abs=3e-3
    )
    # and the bulk modulus is −V dP/dV
    assert np.log(result.volumes[0] / result.volumes[1]) / 0.4 == pytest.approx(
        2 / (bulk[0] + bulk[1]), rel=1e-5
    )
    # the stiffnesses of a cubic crystal, at 10 GPa
    c = result.constants[2]
    stiffness = result.results[2].strain_modes()[0]
    c11, c12, c44 = c[0, 0], c[0, 1], c[3, 3]
    np.testing.assert_allclose(
        stiffness,
        np.sort([c11 + 2 * c12, *2 * [c11 - c12], *3 * [2 * c44]]),
        rtol=1e-3,
    )
    assert result.stability[2] == stiffness[0] and result.results[2].is_stable()
    # sound under 10 GPa from the forces of displaced atoms, without strain
    squeezed = primitive_cell(result.systems[2])
    waves = phonons(squeezed, potential, supercell=6, displacement=1e-3)
    for direction in ([1, 0, 0], [1, 1, 0], [3, 1, 2]):
        n = np.array(direction) / np.linalg.norm(direction)
        slow, fast = (
            np.sort(waves.frequencies(squeezed.box.matrix @ n * k)[:3]) / k / 10
            for k in (0.004, 0.008)  # 1/Å; THz Å / 10 = km/s
        )
        velocities = result.results[2].sound_velocities(result.systems[2], direction)
        np.testing.assert_allclose(velocities, (4 * slow - fast) / 3, rtol=2e-4)
    # those of the energy, C11 = B11 + P, would be 3 % faster
    lagrangian = np.sqrt((c11 + 10) / c11)
    assert lagrangian > 1.02


def test_limit_of_stability():
    """bcc with nearest neighbors alone: C11 = C12 in the lattice sum, so that
    B11 − B12 = −2P, and pressure makes it unstable along the path of Bain."""
    crystal = build_crystal("bcc", 3.0, elements="Cu")
    potential = Morse({"Cu": (D0, ALPHA, 2.6)}, 2.8)
    result = pressure_elastic_constants(crystal, potential, [3.0, 1.0, -1.0, -3.0])
    np.testing.assert_allclose(result.stability, [-6.0, -2.0, 2.0, 6.0], atol=3e-3)
    np.testing.assert_allclose(result.stability_limits(), [0.0], atol=2e-3)
    assert not result.results[0].is_stable() and result.results[3].is_stable()
    np.testing.assert_allclose(
        result.volumes, [s.box.volume / len(s) for s in result.systems]
    )
    # the two softest strains stretch the cube along its axes at constant volume
    values, strains = result.results[0].strain_modes()
    np.testing.assert_allclose(values[:2], -6.0, atol=3e-3)
    np.testing.assert_allclose(np.linalg.norm(strains, axis=(1, 2)), 1.0)
    for strain in strains[:2]:
        np.testing.assert_allclose(strain, np.diag(np.diag(strain)), atol=1e-6)
        assert abs(np.trace(strain)) < 1e-6
    # a box stretched a little comes back to the cube where it is stable, and only there
    ratios = []
    for k in (0, 3):
        box = minimize(
            _strained(result.systems[k], np.diag([0.004, -0.002, -0.002])),
            potential,
            cell="full",
            pressure=result.pressures[k],
            max_stress=1e-3,
            max_steps=5000,
        ).system.box.matrix
        ratios.append(box[0, 0] / box[1, 1])
    assert abs(ratios[0] - 1) > 0.02 and ratios[1] == pytest.approx(1, abs=1e-3)
    # the wave along [110] that shears the same way
    waves = result.results[0].sound_velocities(crystal, [[1, 1, 0], [1, 0, 0]])
    assert waves.shape == (2, 3)
    np.testing.assert_array_equal(np.isnan(waves), [[True, False, False], [False] * 3])


@pytest.mark.filterwarnings(OLD_ERRORS)
def test_the_path_ends(monkeypatch):
    crystal = build_crystal("fcc", 3.75, elements="Cu")
    with pytest.warns(UserWarning, match=r"relax to -90 GPa .* ends at 0 GPa"):
        result = pressure_elastic_constants(crystal, MORSE, [0, -90], max_steps=300)
    assert len(result.pressures) == len(result.systems) == 1
    assert result.stability_limits().size == 0
    with pytest.raises(InvalidParameter, match="did not relax to -90 GPa"):
        pressure_elastic_constants(crystal, MORSE, -90, max_steps=300)
    original = _pressure_elastic._minimize.relaxed

    def into_another(system, *args, **options):
        outcome = original(system, *args, **options)
        if options.get("pressure") == 5.0:
            changed = _strained(outcome.system, np.diag([0.01, 0, 0]))
            object.__setattr__(outcome, "system", changed)
        return outcome

    monkeypatch.setattr(_pressure_elastic._minimize, "relaxed", into_another)
    with pytest.warns(UserWarning, match="lost its symmetry as it relaxed to 5 GPa"):
        result = pressure_elastic_constants(crystal, MORSE, [0, 5, 10])
    np.testing.assert_array_equal(result.pressures, [0.0])


def test_errors():
    crystal = build_crystal("fcc", 3.75, elements="Cu")
    slab = crystal.with_box(Box(crystal.box.matrix, pbc=(True, True, False)))
    for compute in (
        lambda: third_order_elastic_constants(slab, MORSE),
        lambda: pressure_elastic_constants(slab, MORSE, [0.0]),
    ):
        with pytest.raises(InvalidParameter, match="periodic in every direction"):
            compute()
    with pytest.raises(InvalidParameter, match="strain must be between"):
        third_order_elastic_constants(crystal, MORSE, strain=0.3)
    for pressures in ([], [np.nan], [[1.0]]):
        with pytest.raises(InvalidParameter, match="pressures must be"):
            pressure_elastic_constants(crystal, MORSE, pressures)
    stretched = _deformed(crystal, np.array([0.01, 0, 0, 0, 0, 0]))
    result = third_order_elastic_constants(stretched, MORSE)
    np.testing.assert_array_equal(_strain(np.arange(6.0))[1, 2], 1.5)
    with pytest.raises(InvalidParameter, match="hydrostatic pressure"):
        result.pressure_derivatives()
    with pytest.raises(InvalidParameter, match="hydrostatic pressure"):
        result.bulk_modulus_derivative()


def test_a_model_in_single_precision():
    """A model of PyTorch in float32, which has no other precision: its atoms
    relax down to its noise, measured, instead of never converging."""
    torch = pytest.importorskip("torch")
    from mdapy.calculators import Torch
    from mdapy.properties._elastic import _noise

    class Pairs(torch.nn.Module):
        elements, cutoff = ("Cu",), CUTOFF

        def forward(self, rij, i, j, types):
            r = torch.linalg.vector_norm(rij, dim=1)
            x = torch.exp(-ALPHA * (r - R0))
            energies = torch.zeros(len(types), dtype=rij.dtype)
            energies = energies.index_add(0, i, 0.5 * D0 * (x * x - 2.0 * x))
            slope = D0 * ALPHA * (x - x * x)
            return energies, (slope / r).unsqueeze(1) * rij

    double, single = Torch(Pairs()), Torch(Pairs(), dtype="float32")
    crystal = minimize(
        build_crystal("hcp", 2.6, c=4.25, elements="Cu"), double,
        cell="full", max_force=1e-8, max_stress=1e-6, max_steps=20000,
    ).system  # fmt: skip
    assert _noise(double, crystal) == 0.0
    assert 1e-7 < _noise(single, crystal) < 1e-5
    a, b = (elastic_constants(crystal, c).constants for c in (double, single))
    np.testing.assert_allclose(b, a, rtol=0, atol=0.1)
    a, b = (third_order_elastic_constants(crystal, c) for c in (double, single))
    np.testing.assert_allclose(b.second, a.second, rtol=0, atol=0.05)
    np.testing.assert_allclose(b.third, a.third, rtol=0, atol=5.0)
