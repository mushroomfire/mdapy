# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The Peierls-Nabarro model against its analytic limits, a direct sum of the
elastic interactions, and relaxed atoms."""

import numpy as np
import pytest

import mdapy
from mdapy.analysis import disregistry
from mdapy.build import build_crystal, dislocation_cylinder
from mdapy.calculators import EAM
from mdapy.errors import InvalidParameter
from mdapy.properties.defects import (
    GammaSurfaceResult,
    StackingFaultResult,
    gamma_surface,
    peierls_nabarro,
)
from mdapy.simulation import minimize

SHEAR, POISSON = 50.0, 0.3
LAME = 2 * SHEAR * POISSON / (1 - 2 * POISSON)
ISOTROPIC = (LAME + 2 * SHEAR, LAME, SHEAR)
EDGE, SCREW = SHEAR / (1 - POISSON), SHEAR  # the factors K, GPa
B = 2.5
NICKEL = (3.5197, (243.9, 145.8, 123.9))
FCC = [(1, -1, 0), (1, 1, -2), (1, 1, 1)]
EV = 160.21766208  # GPa Å³ in an eV


def sine(top, b=B, points=9):
    """A curve top sin²(pi u / b), in J/m²."""
    f = np.linspace(0, 1, points)
    return StackingFaultResult(
        fraction=f,
        displacement=f[:, None] * [b, 0, 0],
        energy=top * np.sin(np.pi * f) ** 2,
        area=1.0,
    )


def barrier(factor, zeta, b=B):
    """The top in J/m² of the curve whose core has the half-width zeta."""
    return factor * b**2 / (4 * np.pi**2 * zeta) / 10


@pytest.mark.parametrize("line, factor", [([0, 1, 0], EDGE), ([1, 0, 0], SCREW)])
def test_the_core_of_peierls_and_nabarro(line, factor):
    """With rows close together, the arctangent of Peierls and its misfit
    energy K b² / 4 pi; no stress is needed to move it."""
    zeta = 4.0
    result = peierls_nabarro(
        sine(barrier(factor, zeta)), [B, 0, 0], line, ISOTROPIC, zeta / 6
    )
    assert result.width == pytest.approx(2 * zeta, rel=0.01)
    expected = np.arctan(result.x / zeta) / np.pi + 0.5
    near = np.abs(result.x) < 20 * zeta  # a quarter of the way to the next one
    np.testing.assert_allclose(
        result.disregistry[near, 0] / B, expected[near], atol=0.004
    )
    np.testing.assert_allclose(result.disregistry[:, 1:], 0, atol=1e-12)
    energy = factor * B**2 / (4 * np.pi) / EV
    assert result.misfit_energy == pytest.approx(energy, rel=0.01)
    assert result.peierls_stress < 1e-10 * factor
    assert result.peierls_energy < 1e-10 * energy


def logarithms(count, h):
    """The interactions of steps, each spread evenly between two rows a
    distance h apart: minus the mean of ln |x - x'| over both."""
    d = np.arange(-count, count + 1) * h
    with np.errstate(divide="ignore", invalid="ignore"):
        twice = np.where(d == 0, 0.0, d**2 / 2 * np.log(np.abs(d))) - 0.75 * d**2
    mean = (twice[2:] - 2 * twice[1:-1] + twice[:-2]) / h**2
    index = np.arange(count)
    return -mean[index[:, None] - index + count - 1]


@pytest.mark.parametrize("ratio", [0.5, 1.0])
def test_against_a_sum_of_logarithms(ratio):
    """One dislocation in an endless crystal, its energy summed over pairs of
    steps: the same core, and under a stress a little below the Peierls
    stress it stays, a little above it leaves."""
    h, count = B, 400
    top = barrier(SHEAR, ratio * h)
    result = peierls_nabarro(sine(top), [B, 0, 0], [1, 0, 0], ISOTROPIC, h)
    steps = np.diff(np.eye(count + 1), axis=0)
    matrix = SHEAR / (2 * np.pi) * steps.T @ logarithms(count, h) @ steps
    inner = matrix[1:-1, 1:-1]
    from_ends = matrix[1:-1, -1] * B
    first = result.x[len(result.x) // 2]
    x = first + (np.arange(1, count) - count // 2) * h
    solve = np.linalg.inv(inner + 10 * top * 2 * np.pi**2 / B**2 * h * np.eye(len(x)))

    def relaxed(u, stress, most=4000):
        for _ in range(most):
            misfit = 10 * top * np.pi / B * np.sin(2 * np.pi * u / B)
            slope = inner @ u + from_ends + h * (misfit - stress)
            if np.abs(slope).max() < 1e-10 * SHEAR:
                return u
            u = u - 0.8 * solve @ slope
            if u[len(x) // 2 - 8] > 0.9 * B:
                return None  # eight rows further
        raise AssertionError("not converged")

    u = relaxed(np.interp(x, result.x, result.disregistry[:, 0], 0, B), 0.0)
    ours = np.interp(x, result.x, result.disregistry[:, 0])
    near = np.abs(x) < 10 * h
    np.testing.assert_allclose(u[near] / B, ours[near] / B, atol=0.004)
    assert relaxed(u, 0.97 * result.peierls_stress) is not None
    assert relaxed(u, 1.03 * result.peierls_stress) is None


@pytest.mark.parametrize("ratio", [0.1, 0.25, 0.5, 1.0])
def test_the_stress_is_the_slope_of_the_energy(ratio):
    """Over the way to the next row of atoms the work is zero, and up to the
    highest equilibrium it is the Peierls energy."""
    result = peierls_nabarro(
        sine(barrier(SHEAR, ratio * B)), [B, 0, 0], [1, 0, 0], ISOTROPIC, B
    )
    x, stress = result.position, result.stress
    assert x[0] == 0 and x[-1] == pytest.approx(B, abs=1e-6)
    assert (np.diff(x) > 0).all()
    np.testing.assert_allclose(stress[[0, -1]], 0, atol=1e-8 * SHEAR)
    work = np.append(0, np.cumsum((stress[1:] + stress[:-1]) / 2 * np.diff(x))) * B
    scale = result.peierls_stress * B * B
    assert work[-1] == pytest.approx(0, abs=2e-3 * scale)
    at = np.flatnonzero(stress[1:-2] * stress[2:-1] < 0) + 1
    assert work[at].max() == pytest.approx(result.peierls_energy * EV, abs=0.02 * scale)
    assert 1e-3 < result.peierls_stress / SHEAR < 0.7


def test_the_table_of_the_page():
    """A sinusoidal curve, rows a Burgers vector apart."""
    for ratio, expected in ((0.5, 0.0463), (1.0, 4.24e-3), (1.5, 2.8e-4), (2, 1.49e-5)):
        result = peierls_nabarro(
            sine(barrier(EDGE, ratio * B)), [B, 0, 0], [0, 1, 0], ISOTROPIC, B
        )
        assert result.peierls_stress / EDGE == pytest.approx(expected, rel=0.01)


def nickel_slab():
    crystal = build_crystal(
        "fcc", NICKEL[0], elements="Ni", orientation=FCC, repeat=(1, 1, 4)
    )
    return crystal.with_box(mdapy.Box(crystal.box.matrix, pbc=(True, True, False)))


@pytest.fixture(scope="module")
def nickel():
    return gamma_surface(nickel_slab(), EAM.zhou(["Ni"]), (12, 18))


def core(fault, character, **options):
    a, elastic = NICKEL
    line, spacing = {
        "edge": ([0, 1, 0], a / np.sqrt(8)),
        "screw": ([1, 0, 0], a * np.sqrt(6) / 4),
    }[character]
    return peierls_nabarro(
        fault,
        [a / np.sqrt(2), 0, 0],
        line,
        elastic,
        spacing,
        orientation=FCC,
        **options,
    )


@pytest.mark.parametrize("character, margin", [("edge", 0.05), ("screw", 0.2)])
def test_partials_as_those_of_the_atoms(nickel, character, margin):
    """The distance between the partials of nickel in the model and between
    those of relaxed atoms with the same potential."""
    model = core(nickel, character, peierls=False)
    assert model.position is None and model.peierls_stress is None
    a, elastic = NICKEL
    name, options = f"fcc {character}", {"elements": "Ni", "dissociation": model.width}
    atoms = dislocation_cylinder(name, a, elastic, 45.0, **options)
    perfect = dislocation_cylinder(name, a, elastic, 45.0, **options, displaced=False)
    atoms = minimize(atoms, EAM.zhou(["Ni"]), max_force=1e-3).system
    b = a / np.sqrt(2) * np.array([-1.0, 0, 0] if character == "edge" else [0, 0, 1.0])
    try:
        found = disregistry(atoms, perfect, b)
    except InvalidParameter:
        found = disregistry(atoms, perfect, -b)
    assert model.width == pytest.approx(found.width, rel=margin)
    # half way, the slip of the stacking fault: a partial; between two rows of
    # atoms, equally far from it, in the screw
    middle = [np.interp(0.0, model.x, u) for u in model.disregistry.T]
    assert np.linalg.norm(middle) == pytest.approx(a / np.sqrt(6), rel=0.06)


def test_in_other_axes(nickel):
    """The elastic constants turned beforehand, and the whole turned so that
    the plane is normal to x."""
    a, elastic = NICKEL
    expected = core(nickel, "screw")
    turned = np.roll(np.eye(3), 1, axis=0)  # x, y, z along y, z, x or so
    fault = GammaSurfaceResult(
        vectors=nickel.vectors @ turned, energy=nickel.energy, area=nickel.area
    )
    result = peierls_nabarro(
        fault,
        np.array([a / np.sqrt(2), 0, 0]) @ turned,
        np.array([1.0, 0, 0]) @ turned,
        elastic,
        a * np.sqrt(6) / 4,
        orientation=turned.T @ np.array(FCC, dtype=float),
        axis=int(np.argmax(np.abs(turned[2]))),
    )
    assert result.width == pytest.approx(expected.width, rel=1e-6)
    assert result.peierls_stress == pytest.approx(expected.peierls_stress, rel=1e-3)
    np.testing.assert_allclose(
        result.disregistry, expected.disregistry @ turned, atol=1e-6
    )
    # the (6, 6) matrix of an isotropic crystal, in any axes
    voigt = np.zeros((6, 6))
    voigt[:3, :3] = LAME
    voigt[np.arange(6), np.arange(6)] += SHEAR * np.array([2, 2, 2, 1, 1, 1])
    options = ([B, 0, 0], [1, 1, 0], voigt, B)
    first = peierls_nabarro(sine(0.5), *options, peierls=False)
    second = peierls_nabarro(sine(0.5), *options, peierls=False, orientation=FCC)
    assert first.width == pytest.approx(second.width, rel=1e-9)


def test_a_surface_with_no_fault_is_its_line():
    """Where slip to the side costs energy, only the curve along the Burgers
    vector counts."""
    x, y = np.arange(8) / 8, np.arange(6) / 6
    energy = np.sin(np.pi * x[:, None]) ** 2 + 2 * np.sin(np.pi * y) ** 2
    surface = GammaSurfaceResult(
        vectors=np.array([[B, 0, 0], [0, 4.0, 0]]), energy=energy, area=4 * B
    )
    options = ([B, 0, 0], [0, 1, 0], ISOTROPIC, 2.0)
    whole, line = peierls_nabarro(surface, *options), peierls_nabarro(sine(1), *options)
    assert whole.width == pytest.approx(line.width, rel=1e-6)
    np.testing.assert_allclose(whole.disregistry[:, 1:], 0, atol=1e-7)
    assert whole.peierls_stress == pytest.approx(line.peierls_stress, rel=1e-3)


def test_errors(nickel):
    curve = sine(0.5)
    good = ([B, 0, 0], [0, 1, 0], ISOTROPIC, B)

    def refuses(match, fault=curve, args=good, **options):
        with pytest.raises(InvalidParameter, match=match):
            peierls_nabarro(fault, *args, **options)

    refuses("line", args=([B, 0, 0], [0, 0, 0], ISOTROPIC, B))
    refuses("in the plane", args=([0, 0, B], [0, 1, 0], ISOTROPIC, B))
    refuses("in the plane", args=([B, 0, 0], [0, 1, 1], ISOTROPIC, B))
    refuses("spacing", args=([B, 0, 0], [0, 1, 0], ISOTROPIC, 0))
    refuses("GammaSurfaceResult", fault=np.zeros(3))
    refuses("period of the fault", args=([0.7 * B, 0, 0], [0, 1, 0], ISOTROPIC, B))
    refuses("along the curve", args=([0, B, 0], [0, 1, 0], ISOTROPIC, B))
    refuses("period of the fault", fault=nickel, args=(
        [2.8, 0, 0], [0, 1, 0], ISOTROPIC, B))  # fmt: skip
    refuses("three directions", orientation=[1, 0, 0])
    refuses("orthogonal", orientation=[[1, 0, 0], [1, 1, 0], [0, 0, 1]])
    refuses("normal to the plane", fault=nickel, args=(
        [0, 2.5, 0], [0, 1, 0], ISOTROPIC, B), axis="x")  # fmt: skip
    half = StackingFaultResult(
        fraction=curve.fraction[:5],
        displacement=curve.displacement[:5],
        energy=curve.energy[:5],
        area=1.0,
    )
    refuses("whole period", fault=half)
    refuses("too wide", fault=sine(1e-4))
    f = curve.fraction
    for rest in (0.0, 1e-12, -0.1):
        free = StackingFaultResult(
            fraction=f,
            displacement=curve.displacement,
            energy=np.sin(2 * np.pi * f) ** 2 + rest * np.sin(np.pi * f) ** 2,
            area=1.0,
        )
        refuses("no positive energy", fault=free)
