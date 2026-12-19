"""Thermal velocities of a system: the temperature exactly, no total
momentum, those of MolecularDynamics.velocities in MDAPY, a part of the
atoms, held directions, and the errors. A primary knock-on atom: its kinetic
energy and direction, the atom nearest the center of the box against a
search over the periodic images, and the errors."""

import numpy as np
import pytest

from mdapy import Box, System, units
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.errors import InvalidParameter, MissingProperty
from mdapy.simulation import MolecularDynamics, set_pka, thermal_velocities


def alloy():
    system = build_crystal("fcc", 3.6, elements="Cu", repeat=(4, 4, 4))
    kinds = np.random.default_rng(0).choice(["Cu", "Ni"], len(system))
    return system.with_columns(element=list(kinds))


def temperature(system, v, dof):
    masses = np.where(
        system.table["element"].cast(str).to_numpy() == "Cu", 63.546, 58.6934
    )
    twice = np.einsum("i,ij,ij->", masses, v, v) * units.AMU_A2_PER_PS2_TO_EV
    return twice / (dof * units.BOLTZMANN), masses


def test_those_of_the_dynamics():
    system = alloy()
    v = thermal_velocities(system, 600.0, seed=7)
    t, masses = temperature(system, v, 3 * len(system) - 3)
    assert t == pytest.approx(600.0, rel=1e-12)
    np.testing.assert_allclose(masses @ v, 0.0, atol=1e-10)
    with MolecularDynamics(system, EAM.zhou(["Cu", "Ni"])) as md:
        md.velocities(600.0, seed=7)
        np.testing.assert_allclose(md.system["velocities"], v, rtol=1e-12, atol=1e-13)
    # a run starts from them
    with MolecularDynamics(
        system.with_columns(velocities=v), EAM.zhou(["Cu", "Ni"])
    ) as md:
        assert md.thermo.is_empty()
        md.run(0)
        assert md.thermo["temperature"][0] == pytest.approx(600.0, rel=1e-12)


def test_a_part_and_held_directions():
    system = alloy()
    flyer = system["positions"][:, 2] > 7.0
    v = thermal_velocities(system, 300.0, seed=2, mask=flyer)
    assert (v[~flyer] == 0).all()
    t, masses = temperature(system, v, 3 * int(flyer.sum()) - 3)
    assert t == pytest.approx(300.0, rel=1e-12)
    np.testing.assert_allclose(masses[flyer] @ v[flyer], 0.0, atol=1e-10)
    movable = np.ones((len(system), 3), dtype=bool)
    movable[:, 2] = False
    held = system.with_columns(movable=movable)
    v = thermal_velocities(held, 300.0, seed=2)
    assert (v[:, 2] == 0).all()
    t, _ = temperature(held, v, int(movable.sum()))
    assert t == pytest.approx(300.0, rel=1e-12)
    with MolecularDynamics(held, EAM.zhou(["Cu", "Ni"])) as md:
        md.velocities(300.0, seed=2)
        np.testing.assert_allclose(md.system["velocities"], v, rtol=1e-12, atol=1e-13)
    # nothing to move, or no temperature
    assert (thermal_velocities(system, 0.0, seed=1) == 0).all()
    one = np.zeros(len(system), dtype=bool)
    one[0] = True
    assert (thermal_velocities(system, 300.0, seed=1, mask=one) == 0).all()
    none = np.zeros(len(system), dtype=bool)
    assert (thermal_velocities(system, 300.0, seed=1, mask=none) == 0).all()
    every = thermal_velocities(
        system.with_columns(movable=np.ones((len(system), 3), dtype=bool)),
        300.0,
        seed=1,
    )
    np.testing.assert_array_equal(every, thermal_velocities(system, 300.0, seed=1))
    masses = system.with_columns(mass=np.full(len(system), 60.0)).drop("element")
    assert thermal_velocities(masses, 300.0, seed=1).shape == (len(system), 3)


def test_errors():
    system = alloy()
    with pytest.raises(InvalidParameter, match="temperature"):
        thermal_velocities(system, -1.0, seed=1)
    with pytest.raises(InvalidParameter, match="seed"):
        thermal_velocities(system, 300.0, seed=0)
    with pytest.raises(InvalidParameter, match="seed"):
        thermal_velocities(system, 300.0, seed=True)
    with pytest.raises(InvalidParameter, match="mask"):
        thermal_velocities(system, 300.0, seed=1, mask=np.ones(3, dtype=bool))
    with pytest.raises(MissingProperty, match="masses"):
        thermal_velocities(system.drop("element"), 300.0, seed=1)


def nearest_center(system, candidates):
    """The candidate nearest the center of the box over the images of the
    periodic directions, by brute force."""
    box = system.box
    center = box.origin + box.matrix.sum(axis=0) / 2
    shifts = [-1, 0, 1]
    images = np.array(
        [
            [i, j, k]
            for i in (shifts if box.pbc[0] else [0])
            for j in (shifts if box.pbc[1] else [0])
            for k in (shifts if box.pbc[2] else [0])
        ]
    )
    best, chosen = np.inf, None
    for atom in candidates:
        seen = system["positions"][atom] + images @ box.matrix - center
        d = np.linalg.norm(seen, axis=1).min()
        if d < best:
            best, chosen = d, atom
    return chosen


def test_the_knock_on_atom():
    system = alloy()
    warm = system.with_columns(velocities=thermal_velocities(system, 300.0, seed=3))
    direction = np.array([1.0, 3.0, 5.0])
    shot = set_pka(warm, 1000.0, direction, index=17)
    v = shot["velocities"]
    mass = 63.546 if str(system.table["element"].cast(str)[17]) == "Cu" else 58.6934
    kinetic = 0.5 * mass * v[17] @ v[17] * units.AMU_A2_PER_PS2_TO_EV
    assert kinetic == pytest.approx(1000.0, rel=1e-12)
    np.testing.assert_allclose(np.cross(v[17], direction), 0.0, atol=1e-10)
    assert v[17] @ direction > 0
    others = np.arange(len(system)) != 17
    np.testing.assert_array_equal(v[others], warm["velocities"][others])
    np.testing.assert_array_equal(shot["positions"], warm["positions"])
    # without velocities the others stay still; a mass column is the mass
    still = set_pka(
        system.with_columns(mass=np.full(len(system), 4.0)), 50.0, [0, 0, -2], index=3
    )
    v = still["velocities"]
    assert np.count_nonzero(v) == 1
    assert v[3, 2] == pytest.approx(
        -np.sqrt(2 * 50.0 / (4.0 * units.AMU_A2_PER_PS2_TO_EV)), rel=1e-12
    )


@pytest.mark.parametrize("pbc", [(True, True, True), (True, False, True)])
def test_the_atom_nearest_the_center(pbc):
    crystal = alloy()
    rng = np.random.default_rng(5)
    # atoms moved off their sites, every one by a lattice vector along the
    # periodic directions, in a slanted box
    matrix = crystal.box.matrix + np.array([[0, 0, 0], [1.3, 0, 0], [0.7, -0.9, 0]])
    fractions = crystal.box.to_fractional(crystal["positions"])
    fractions += rng.normal(0, 0.02, fractions.shape)
    fractions += rng.choice([-1, 1], fractions.shape) * np.array(pbc)
    box = Box(matrix, origin=[2.0, -1.0, 0.5], pbc=pbc)
    elements = list(crystal.table["element"].cast(str))
    system = System(fractions @ matrix + box.origin, box, elements=elements)
    names = np.asarray(elements)
    center = box.origin + matrix.sum(axis=0) / 2
    missed = 0
    for element in (None, "Cu", "Ni"):
        shot = set_pka(system, 10.0, [1, 0, 0], element=element)
        moved = np.flatnonzero(np.any(shot["velocities"] != 0, axis=1))
        candidates = np.arange(len(system))
        if element is not None:
            candidates = np.flatnonzero(names == element)
        assert moved.tolist() == [nearest_center(system, candidates)]
        distances = np.linalg.norm(system["positions"][candidates] - center, axis=1)
        missed += candidates[np.argmin(distances)] != moved[0]
    assert missed > 0  # the nearest without the images is another atom


def test_knock_on_errors():
    system = alloy()
    with pytest.raises(InvalidParameter, match="energy"):
        set_pka(system, 0.0, [1, 0, 0])
    with pytest.raises(InvalidParameter, match="energy"):
        set_pka(system, np.nan, [1, 0, 0])
    with pytest.raises(InvalidParameter, match="direction"):
        set_pka(system, 10.0, [0, 0, 0])
    with pytest.raises(InvalidParameter, match="direction"):
        set_pka(system, 10.0, [1, 0])
    with pytest.raises(InvalidParameter, match="index"):
        set_pka(system, 10.0, [1, 0, 0], index=len(system))
    with pytest.raises(InvalidParameter, match="index"):
        set_pka(system, 10.0, [1, 0, 0], index=True)
    with pytest.raises(InvalidParameter, match="index"):
        set_pka(system, 10.0, [1, 0, 0], index=2.0)
    with pytest.raises(InvalidParameter, match="index"):
        set_pka(system, 10.0, [1, 0, 0], index=-1)
    assert set_pka(system, 10.0, [1, 0, 0], index=np.int64(2))["velocities"][2, 0] > 0
    with pytest.raises(InvalidParameter, match="not both"):
        set_pka(system, 10.0, [1, 0, 0], index=1, element="Cu")
    with pytest.raises(InvalidParameter, match="no atom"):
        set_pka(system, 10.0, [1, 0, 0], element="W")
    with pytest.raises(MissingProperty, match="element column"):
        set_pka(system.drop("element"), 10.0, [1, 0, 0], element="Cu")
    with pytest.raises(MissingProperty, match="mass"):
        set_pka(system.drop("element"), 10.0, [1, 0, 0])
