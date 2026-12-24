# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

import numpy as np
import pytest

import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.errors import InvalidParameter, MissingProperty
from mdapy.properties.defects import (
    GammaSurfaceResult,
    gamma_surface,
    interstitial_formation_energy,
    stacking_fault_energy,
    surface_energy,
    vacancy_formation_energy,
)
from mdapy.simulation import minimize

A = 3.615
FCC111 = [(1, 1, -2), (-1, 1, 0), (1, 1, 1)]


@pytest.fixture(scope="module")
def copper():
    return EAM.zhou(["Cu"])


def test_movable_atoms_stay(copper):
    crystal = build_crystal("fcc", A, elements="Cu", repeat=(3, 3, 3))
    moved = crystal.with_columns(
        positions=crystal["positions"]
        + np.random.default_rng(1).normal(scale=0.05, size=(108, 3))
    )
    movable = np.ones((108, 3), bool)
    movable[:10] = False
    movable[10:20, :2] = False
    result = minimize(moved.with_columns(movable=movable), copper, max_force=1e-4)
    assert result.converged
    np.testing.assert_array_equal(
        result.system["positions"][:10], moved["positions"][:10]
    )
    np.testing.assert_array_equal(
        result.system["positions"][10:20, :2], moved["positions"][10:20, :2]
    )
    assert (
        np.abs(result.system["positions"][20:] - moved["positions"][20:]).max() > 1e-3
    )


def test_vacancy(copper):
    crystal = build_crystal("fcc", A, elements="Cu", repeat=(4, 4, 4))
    result = vacancy_formation_energy(crystal, copper)
    assert 1.0 < result.energy < 1.5
    assert len(result.system) == len(crystal) - 1
    np.testing.assert_allclose(
        result.energy, result.defect - 255 / 256 * result.perfect
    )
    # every site of a perfect crystal alike
    other = vacancy_formation_energy(crystal, copper, atom=77)
    assert other.energy == pytest.approx(result.energy, abs=1e-6)
    relaxed_box = vacancy_formation_energy(
        crystal, copper, cell="isotropic", max_force=1e-3
    )
    assert relaxed_box.energy <= result.energy + 1e-4
    with pytest.raises(InvalidParameter, match="two atoms or more"):
        vacancy_formation_energy(crystal.gather([0]), copper)
    with pytest.raises(InvalidParameter, match="did not converge"):
        vacancy_formation_energy(crystal, copper, max_steps=1)


def test_interstitial(copper):
    crystal = build_crystal("fcc", A, elements="Cu", repeat=(3, 3, 3))
    crystal = crystal.with_columns(magmoms=np.arange(108.0))
    result = interstitial_formation_energy(crystal, copper, dumbbell=(0, 0, 2))
    assert len(result.system) == len(result.initial) == 109
    assert result.energy == pytest.approx(result.defect - 109 / 108 * result.perfect)
    assert result.initial["magmoms"][-1] == 0.0  # as the atom it stands beside
    # the two share the place of one atom, 0.85 of the nearest distance apart
    pair = result.initial["positions"][[0, -1]]
    np.testing.assert_allclose(pair.mean(axis=0), crystal["positions"][0], atol=1e-12)
    assert np.linalg.norm(pair[1] - pair[0]) == pytest.approx(0.85 * A / 2**0.5)
    # every site and every <100> alike, the start apart or close
    other = interstitial_formation_energy(
        crystal, copper, dumbbell=(1, 0, 0), atom=50, separation=2.0
    )
    assert other.energy == pytest.approx(result.energy, abs=1e-5)
    assert other.initial["magmoms"][-1] == 50.0
    # the dumbbell is the lowest in copper, the octahedral site above it
    site = interstitial_formation_energy(crystal, copper, (A / 2, 0, 0))
    assert result.energy < site.energy < result.energy + 0.3

    def fails(system=crystal, match=None, error=InvalidParameter, **options):
        with pytest.raises(error, match=match):
            interstitial_formation_energy(system, copper, **options)

    fails(match="either")
    fails(match="either", position=(1, 1, 1), dumbbell=(1, 0, 0))
    fails(match="three numbers", position=(1, 1))
    fails(match="direction", dumbbell=(0, 0, 0))
    fails(match="separation", dumbbell=(1, 0, 0), separation=0.0)
    fails(match="atom must be", dumbbell=(1, 0, 0), atom=108)
    fails(crystal.gather([0]), match="two atoms or more", position=(1, 1, 1))
    alloy = build_crystal("cscl", 3.0, elements=("Cu", "Zn"))
    fails(alloy, match="one element", position=(1, 1, 1))
    fails(crystal.drop("element"), error=MissingProperty, position=(1, 1, 1))


def test_surfaces(copper):
    cube = surface_energy(
        build_crystal("fcc", A, elements="Cu", repeat=(3, 3, 6)), copper
    )
    dense = surface_energy(
        build_crystal("fcc", A, elements="Cu", orientation=FCC111, repeat=(2, 3, 4)),
        copper,
    )
    assert (
        0.5 < dense.energy < cube.energy < 2.5
    )  # the close-packed surface costs least
    assert cube.area == pytest.approx(9 * A * A)
    assert cube.system.box.matrix[2, 2] == pytest.approx(6 * A + 15.0)
    side = surface_energy(
        build_crystal("fcc", A, elements="Cu", repeat=(6, 3, 3)), copper, axis="x"
    )
    assert side.energy == pytest.approx(cube.energy, rel=1e-6)
    open_box = cube.system.with_box(
        mdapy.Box(cube.system.box.matrix, pbc=(True, True, False))
    )
    with pytest.raises(InvalidParameter, match="periodic in every direction"):
        surface_energy(open_box, copper)
    with pytest.raises(InvalidParameter, match="vacuum must be positive"):
        surface_energy(build_crystal("fcc", A, elements="Cu"), copper, vacuum=0.0)


def test_stacking_faults(copper):
    layers = build_crystal(
        "fcc", A, elements="Cu", orientation=FCC111, repeat=(2, 3, 4)
    )
    # along [11-2]: the intrinsic fault at one third, a minimum
    curve = stacking_fault_energy(layers, copper, [A * np.sqrt(6) / 2, 0, 0], points=13)
    assert curve.energy[0] == 0 and abs(curve.energy[-1]) < 1e-6
    intrinsic = curve.energy[4]
    assert 0.0 < intrinsic < curve.energy[2] and intrinsic < curve.energy[6]
    np.testing.assert_allclose(curve.displacement[4], [A * np.sqrt(6) / 6, 0, 0])
    assert curve.area == pytest.approx(2 * A * np.sqrt(6) / 2 * 3 * A / np.sqrt(2))
    # along [-110], symmetric about the half
    straight = stacking_fault_energy(layers, copper, [0, A / np.sqrt(2), 0], points=9)
    np.testing.assert_allclose(straight.energy, straight.energy[::-1], atol=1e-6)
    rigid = stacking_fault_energy(
        layers, copper, [0, A / np.sqrt(2), 0], points=9, relax=False
    )
    assert (rigid.energy >= straight.energy - 1e-9).all()
    with pytest.raises(InvalidParameter, match="points must be at least 2"):
        stacking_fault_energy(layers, copper, [0, 1.0, 0], points=1)
    hexagonal = build_crystal("hcp", 2.5, elements="Cu", repeat=(3, 3, 3))
    with pytest.raises(InvalidParameter, match="normal to the Cartesian axis"):
        stacking_fault_energy(hexagonal, copper, [0, 0, 1.0], axis="x")


def _slab(structure, a, element, orientation):
    crystal = build_crystal(
        structure, a, elements=element, orientation=orientation, repeat=(1, 1, 4)
    )
    return crystal.with_box(mdapy.Box(crystal.box.matrix, pbc=(True, True, False)))


def test_the_gamma_surface_has_the_symmetry_of_its_plane():
    def energy(crystal, potential, x, y):
        lx, ly = crystal.box.lengths[:2]
        slipped = stacking_fault_energy(
            crystal, potential, [x * lx, y * ly, 0.0], points=2
        )
        return slipped.energy[1]

    copper = _slab("fcc", 3.615, "Cu", [(1, 1, -2), (-1, 1, 0), (1, 1, 1)])
    potential = EAM.zhou(["Cu"])
    # lattice vectors of {111} bring the crystal back onto itself
    for x, y in ((1.0, 0.0), (0.0, 1.0), (0.5, 0.5)):
        assert energy(copper, potential, x, y) == pytest.approx(0.0, abs=1e-9)
    # the two sites of the intrinsic fault, and a mirror across the slip direction
    fault = energy(copper, potential, 1 / 3, 0.0)
    assert fault > 0.0
    assert energy(copper, potential, 5 / 6, 0.5) == pytest.approx(fault, abs=1e-9)
    assert energy(copper, potential, 0.2, 0.3) == pytest.approx(
        energy(copper, potential, 0.2, 0.7), abs=1e-9
    )
    # the fault is a minimum among its neighbors along the direction of the partial
    assert energy(copper, potential, 1 / 6, 0.0) > fault
    assert energy(copper, potential, 1 / 2, 0.0) > fault

    tungsten = _slab("bcc", 3.165, "W", [(1, -1, 0), (0, 0, 1), (1, 1, 0)])
    potential = EAM.zhou(["W"])
    assert energy(tungsten, potential, 0.5, 0.5) == pytest.approx(0.0, abs=1e-9)
    # no stable fault along a/2 <111> of bcc: the energy rises up to its middle
    along = [energy(tungsten, potential, f / 2, f / 2) for f in np.linspace(0, 0.5, 7)]
    assert (np.diff(along) > 0).all()


def test_the_gamma_surface_holds_its_lines(copper):
    """Each point is that of the curve through it, and between the points the
    Fourier series follows the energy."""
    crystal = _slab("fcc", 3.615, "Cu", [(1, 1, -2), (-1, 1, 0), (1, 1, 1)])
    surface = gamma_surface(crystal, copper, (12, 6))
    assert surface.energy.shape == (12, 6) and surface.energy[0, 0] == 0
    lx, ly = crystal.box.lengths[:2]
    np.testing.assert_allclose(surface.vectors, [[lx, 0, 0], [0, ly, 0]], atol=1e-9)
    assert surface.area == pytest.approx(lx * ly)
    curve = stacking_fault_energy(crystal, copper, [lx, 0, 0], points=13)
    np.testing.assert_allclose(surface.energy[:, 0], curve.energy[:-1], atol=1e-9)
    curve = stacking_fault_energy(crystal, copper, [0, ly, 0], points=7)
    np.testing.assert_allclose(surface.energy[0], curve.energy[:-1], atol=1e-9)
    # the lattice vector (1/2, 1/2) of the plane, and its mirror
    shifted = np.roll(surface.energy, (6, 3), axis=(0, 1))
    np.testing.assert_allclose(shifted, surface.energy, atol=1e-9)
    slips = np.random.default_rng(2).random((4, 2)) @ surface.vectors
    direct = [stacking_fault_energy(crystal, copper, s, points=2).energy[1]
              for s in slips]  # fmt: skip
    np.testing.assert_allclose(surface.at(slips), direct, atol=0.03)
    # along another axis, unrelaxed
    turned = mdapy.System(
        np.roll(crystal["positions"], 1, axis=1),
        mdapy.Box(np.roll(crystal.box.matrix, (1, 1), (0, 1)), pbc=(False, True, True)),
    ).with_columns(element=crystal["element"])
    options = {"relax": False}
    flat = gamma_surface(crystal, copper, (3, 2), **options)
    other = gamma_surface(turned, copper, (3, 2), axis="x", **options)
    np.testing.assert_allclose(other.energy, flat.energy, atol=1e-9)
    assert flat.energy.max() > gamma_surface(crystal, copper, (3, 2)).energy.max()
    for points in ((1, 4), (3,), (2.5, 4), 5):
        with pytest.raises(InvalidParameter, match="points"):
            gamma_surface(crystal, copper, points)


@pytest.mark.parametrize("shape", [(6, 4), (5, 7)])
def test_any_slip_of_a_gamma_surface(shape):
    """The series through a few waves is exact, on a skewed lattice too."""
    vectors = np.array([[3.0, 0, 0], [1.0, 4.0, 0]])
    reciprocal = 2 * np.pi * np.linalg.pinv(vectors).T

    def energy(u):
        p = u @ reciprocal.T
        return 3 - np.cos(p[..., 0]) - np.sin(p[..., 0] + p[..., 1])

    grid = np.stack(
        np.meshgrid(*(np.arange(n) / n for n in shape), indexing="ij"), axis=-1
    )
    surface = GammaSurfaceResult(
        vectors=vectors, energy=energy(grid @ vectors), area=12.0
    )
    np.testing.assert_allclose(surface.at(grid @ vectors), surface.energy, atol=1e-12)
    slips = np.random.default_rng(0).normal(0, 5, (3, 5, 3))
    np.testing.assert_allclose(surface.at(slips), energy(slips), atol=1e-12)
    assert surface.at(slips[0, 0]) == pytest.approx(float(energy(slips[0, 0])))
