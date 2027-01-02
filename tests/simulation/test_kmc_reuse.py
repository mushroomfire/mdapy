# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Kinetic Monte Carlo that takes over the events of earlier states, against
walks that search every state afresh and against barriers and prefactors in
closed form; searches side by side against one after another; the prefactors
of events against vineyard_rate of the whole cell."""

import math
from functools import cache

import numpy as np
import pytest

from mdapy.build import add_vacancies, build_crystal
from mdapy.calculators import EAM
from mdapy.calculators._base import Calculator, CalculatorResult
from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.errors import InvalidParameter
from mdapy.properties.transport import vineyard_rate
from mdapy.simulation.monte_carlo import _kmc_events, find_events, kinetic_monte_carlo
from mdapy.simulation.monte_carlo._kmc_matching import (
    Surroundings,
    covered,
    kinds,
    motions,
    paired,
)
from mdapy.units import AMU_A2_PER_PS2_TO_EV

_K, _LENGTH = 3.0, 2.5  # of the springs, eV/Å² and Å
_RADII = (2.2, 2.1)  # of the triangles, Å


class Umbrellas(Calculator):
    """Molecules of a held triangle and an atom tied to its corners by
    springs longer than its radius: the atom has a minimum above and one below
    the plane, and passes from one to the other through the middle. With bump,
    a hill beside the middle of the second while the first is below. A last
    atom, held far above, tells up from down but acts on none."""

    cutoff = 0.0
    implemented = frozenset({"energy", "forces"})

    def __init__(self, bump: float = 0.0):
        self.bump = bump

    def compute(self, system, properties=("energy", "forces"), *, neighbors=None):
        x = np.asarray(system["positions"])[:-1].reshape(-1, 4, 3)
        d = x[:, 3:] - x[:, :3]
        r = np.linalg.norm(d, axis=2, keepdims=True)
        pull = -_K * (r - _LENGTH) / r * d
        forces = np.concatenate([-pull, pull.sum(axis=1, keepdims=True)], axis=1)
        energy = 0.5 * _K * ((r - _LENGTH) ** 2).sum()
        if self.bump and x[0, 3, 2] < x[0, 0, 2]:
            away = x[1, 3] - x[1, :3].mean(axis=0) - [0.25, 0.0, 0.0]
            hill = self.bump * math.exp(-(away @ away) / 0.18)
            energy += hill
            forces[1, 3] += hill * away / 0.09
        forces = np.vstack([forces.reshape(-1, 3), np.zeros(3)])
        return CalculatorResult(energy=float(energy), forces=forces)


def umbrellas() -> System:
    angles = np.array([0.0, 2.0, 4.0]) * math.pi / 3.0
    positions = []
    for k, radius in enumerate(_RADII):
        middle = np.array([10.0 + 20.0 * k, 10.0, 10.0])
        ring = np.stack([np.cos(angles), np.sin(angles), np.zeros(3)], axis=1)
        height = math.sqrt(_LENGTH**2 - radius**2)
        positions += [*(middle + radius * ring), middle + [0.0, 0.0, height]]
    system = System(
        np.array([*positions, [20.0, 10.0, 25.0]]),
        Box(np.diag([40.0, 20.0, 30.0]), pbc=False),
        elements=[*["W", "W", "W", "Cu"] * 2, "W"],
    )
    movable = np.zeros((9, 3), dtype=bool)
    movable[[3, 7]] = True
    return system.with_columns(movable=movable)


def closed_form(radius: float) -> tuple[float, float]:
    # the barrier in eV and the prefactor in THz of a molecule: at the minimum
    # the springs have their length, at the middle they are pressed
    barrier = 1.5 * _K * (_LENGTH - radius) ** 2
    height = math.sqrt(_LENGTH**2 - radius**2)
    across = 1.5 * _K * (radius / _LENGTH) ** 2  # twice
    along = 3.0 * _K * (height / _LENGTH) ** 2
    middle = 1.5 * _K * (2.0 - _LENGTH / radius)  # twice
    ratio = across**2 * along / middle**2 / 63.546
    return barrier, math.sqrt(ratio / AMU_A2_PER_PS2_TO_EV) / (2.0 * math.pi)


def walks(calculator, **options):
    # five searches may all find one of the two events: more of them
    given = dict(
        temperature=3000.0, steps=30, confidence=0.9999, max_force=1e-4,
        max_steps=200, seed=2, **options,
    )  # fmt: skip
    return (
        kinetic_monte_carlo(umbrellas(), calculator, **given),
        kinetic_monte_carlo(umbrellas(), calculator, reuse_radius=None, **given),
    )


def test_a_walk_that_reuses_events_is_the_one_searched_afresh():
    reused, fresh = walks(Umbrellas(), prefactor="vineyard")
    assert len(reused.catalogs) == len(fresh.catalogs) == 4
    np.testing.assert_array_equal(reused.states, fresh.states)
    np.testing.assert_array_equal(reused.events, fresh.events)
    np.testing.assert_allclose(reused.times, fresh.times, rtol=1e-5)
    expected = sorted(closed_form(r) for r in _RADII)
    for walk in (reused, fresh):
        for catalog in walk.catalogs:
            events = catalog.events
            np.testing.assert_allclose(events["barrier"], [e[0] for e in expected])
            np.testing.assert_allclose(events["reverse_barrier"], events["barrier"])
            np.testing.assert_allclose(
                events["prefactor"], [e[1] for e in expected], rtol=1e-4
            )
            assert catalog.confidence >= 0.9999
    # the first state alone is searched: after it one molecule is as it was,
    # and the other its mirror image
    assert reused.catalogs[0].searches > 0 == reused.catalogs[0].reused
    for catalog in reused.catalogs[1:]:
        assert catalog.searches == 0
        assert catalog.reused == reused.catalogs[0].events["count"].sum()
    assert reused.computations < 0.4 * fresh.computations


def test_an_event_that_does_not_come_back_is_searched_for():
    # the surroundings of the second molecule do not show the hill
    reused, fresh = walks(Umbrellas(bump=1.0))
    np.testing.assert_array_equal(reused.states, fresh.states)
    for one, other in zip(reused.catalogs, fresh.catalogs):
        np.testing.assert_allclose(
            one.events["barrier"], other.events["barrier"], atol=1e-6
        )
        assert one.confidence >= 0.99
    assert any(c.searches for c in reused.catalogs[1:])
    barriers = {round(c.events["barrier"].max(), 4) for c in fresh.catalogs}
    assert len(barriers) == 2


@cache
def copper():
    a = 3.615
    crystal = build_crystal("fcc", a, elements="Cu", repeat=(3, 3, 3))
    system = add_vacancies(crystal, atoms=[0])
    d = system.box.minimum_image(system["positions"] - crystal["positions"][0])
    near = np.linalg.norm(d, axis=1) < 0.8 * a
    return EAM.zhou(["Cu"]), system, near


def test_a_vacancy_is_searched_once():
    potential, system, near = copper()
    a = 3.615

    def around(state):
        # the atoms with a neighbor missing
        x = np.asarray(state["positions"])
        d = np.linalg.norm(
            state.box.minimum_image((x[:, None] - x[None]).reshape(-1, 3)), axis=1
        ).reshape(len(x), -1)
        return (d < 0.85 * a).sum(axis=1) - 1 < 12

    np.testing.assert_array_equal(around(system), near)
    walk = kinetic_monte_carlo(
        system, potential, temperature=500.0, steps=25, centers=around
    )
    first = walk.catalogs[0]
    assert first.searches > 0 and first.confidence >= 0.99
    assert len(walk.catalogs) > 10
    for catalog in walk.catalogs[1:]:
        assert catalog.searches == 0 and catalog.computations == 0
        assert catalog.confidence == first.confidence
        assert catalog.events.equals(first.events)
    np.testing.assert_allclose(walk.energies, walk.energies[0], atol=1e-4)
    # the events of a moved state are where the forces vanish, at the energies
    # it tells, and its products, each one hop away
    last = walk.catalogs[-1]
    assert len(last.saddles) == len(last.products) == len(last.events)
    for row in np.flatnonzero(last.events["relevant"].to_numpy()):
        for state in (last.saddles[row], last.products[row]):
            found = potential.compute(state)
            assert np.linalg.norm(found.forces, axis=1).max() < 0.02
            assert state.info["energy"] == pytest.approx(found.energy, abs=1e-4)
            np.testing.assert_allclose(state["forces"], found.forces, atol=1e-2)
    assert len(last.saddles[:2]) == 2
    # each step moves the vacancy to one of its twelve neighbors
    for before, after in zip(walk.states[:-1], walk.states[1:]):
        d = system.box.minimum_image(
            walk.catalogs[after].system["positions"]
            - walk.catalogs[before].system["positions"]
        )
        assert np.linalg.norm(d, axis=1).max() == pytest.approx(
            a / math.sqrt(2.0), abs=0.2
        )


def test_searches_side_by_side():
    potential, system, near = copper()
    options = {"temperature": 500.0, "centers": near, "max_searches": 4}
    one, three = (find_events(system, potential, parallel=n, **options) for n in (1, 3))
    assert one.events.equals(three.events)
    assert one.outcomes == three.outcomes and one.computations == three.computations
    for a, b in zip(one.products, three.products):
        np.testing.assert_array_equal(a["positions"], b["positions"])


def test_the_prefactor_of_a_hop():
    potential, system, near = copper()
    options = {
        "temperature": 500.0, "centers": near, "max_searches": 1,
        "max_force": 1e-4, "prefactor": "vineyard",
    }  # fmt: skip
    whole = find_events(system, potential, **options)
    exact = vineyard_rate(whole.system, whole.saddles[0], potential)
    assert whole.events["prefactor"][0] == pytest.approx(exact.prefactor, rel=1e-6)
    assert whole.events["rate"][0] == pytest.approx(1e-12 * exact.rate(500.0), rel=1e-4)
    # the atoms around the hop alone, the others held
    near_by = find_events(system, potential, prefactor_radius=6.0, **options)
    assert 0.5 < near_by.events["prefactor"][0] / exact.prefactor < 2.0
    assert near_by.computations < whole.computations


class Ridge(Calculator):
    """One atom between two wells along x, on top of a ridge along y at the
    saddle point: two unstable directions there."""

    cutoff = 0.0
    implemented = frozenset({"energy", "forces"})

    def compute(self, system, properties=("energy", "forces"), *, neighbors=None):
        x, y, z = (np.asarray(system["positions"])[0] - 10.0).tolist()
        # (x^2 - 1)^2 + (2 x^2 - 0.3) y^2 + z^2
        energy = (x * x - 1.0) ** 2 + (2.0 * x * x - 0.3) * y * y + z * z
        force = [
            -4.0 * x * (x * x - 1.0) - 4.0 * x * y * y,
            -2.0 * (2.0 * x * x - 0.3) * y,
            -2.0 * z,
        ]
        return CalculatorResult(energy=energy, forces=np.array([force]))


def test_an_event_without_a_prefactor_of_its_own():
    atom = System(np.array([[11.0, 10.0, 10.0]]), np.eye(3) * 20.0, elements="Cu")
    with pytest.warns(RuntimeWarning, match="no prefactor of its own"):
        finder = _kmc_events._Finder(
            Ridge(),
            {
                "prefactor": "vineyard", "prefactor_radius": None, "parallel": 1,
                "window": 20.0, "temperature": 500.0, "distance": 0.1,
                "barrier_difference": 0.01,
            },
        )  # fmt: skip
        start = atom.with_info(energy=0.0)
        events = _kmc_events._Events(
            start, _kmc_events._Compare(start, Ridge()), finder._Finder__options
        )
        middle = atom.with_columns(positions=np.full((1, 3), 10.0))
        events.events.append(_kmc_events._Event(1.0, 1.0, middle, np.eye(1, 3), atom))
        finder._Finder__prefactors(start, events)
    assert events.events[0].prefactor == 10.0


def rotation(rng) -> np.ndarray:
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q


def test_the_motions_that_keep_surroundings():
    """The 48 operations of a cube around an atom of an fcc crystal, the four
    around a neighbor of a vacancy, and the one of a turned, disordered
    cluster."""
    crystal = build_crystal("fcc", 3.6, elements="Cu", repeat=(4, 4, 4))
    here = Surroundings(crystal, kinds(crystal), None, 5.5)
    found = list(motions(here, 5, here, 40, 0.1))
    assert len(found) == 48 and not any(m.local for m in found)
    for motion in found[:3]:
        assert (paired(here, here, motion, 0.1) >= 0).all()
    empty = add_vacancies(crystal, atoms=[0])
    vacancy = Surroundings(empty, kinds(empty), None, 5.5)
    d = empty.box.minimum_image(empty["positions"] - crystal["positions"][0])
    ring = np.flatnonzero(np.linalg.norm(d, axis=1) < 3.0)
    assert len(list(motions(vacancy, ring[0], vacancy, ring[7], 0.1))) == 4
    # an atom by the vacancy is not like one away from it
    far = int(np.linalg.norm(d, axis=1).argmax())
    assert not list(motions(vacancy, ring[0], vacancy, far, 0.1))

    rng = np.random.default_rng(4)
    grid = np.stack(np.meshgrid(*[np.arange(4) * 2.5] * 3), axis=-1).reshape(-1, 3)
    x = grid + rng.uniform(-0.4, 0.4, grid.shape)
    turn, order = rotation(rng), rng.permutation(len(x))
    box = Box(np.eye(3) * 80.0, pbc=False)
    names = np.where(np.arange(len(x)) % 3 == 0, "Ni", "Cu")
    one = System(x, box, elements=names.tolist())
    other = System(
        (x @ turn + 20.0 + rng.uniform(-0.02, 0.02, x.shape))[order],
        box,
        elements=names[order].tolist(),
    )
    # the kinds of both, numbered alike
    a = Surroundings(one, (names == "Ni").astype(np.int64), None, 6.0)
    b = Surroundings(other, (names[order] == "Ni").astype(np.int64), None, 6.0)
    place = int(np.flatnonzero(order == 21)[0])
    (motion,) = motions(a, 21, b, place, 0.1)
    np.testing.assert_allclose(motion.turn, turn, atol=0.02)
    partner = paired(a, b, motion, 0.3)
    np.testing.assert_array_equal(partner, order)
    assert covered(a, b, partner).all()
    # another kind of atom there, or no atoms to tell by
    assert not list(motions(a, 21, b, int(np.flatnonzero(order == 22)[0]), 0.1))
    pair = System(np.array([[0.0, 0, 0], [2.0, 0, 0], [4.0, 0, 0]]), box, elements="Cu")
    line = Surroundings(pair, kinds(pair), None, 5.0)
    assert not list(motions(line, 0, line, 2, 0.1))
    single = Surroundings(pair, kinds(pair), None, 1.0)
    assert not list(motions(single, 0, single, 2, 0.1))


def test_a_box_that_a_motion_does_not_keep():
    """In a box longer along z, an operation that turns z away moves only the
    atoms around the center, each to an atom, but not the box."""
    crystal = build_crystal("fcc", 3.6, elements="Cu", repeat=(4, 4, 5))
    here = Surroundings(crystal, kinds(crystal), None, 5.5)
    found = list(motions(here, 5, here, 40, 0.1))
    assert len(found) == 48 and sum(m.local for m in found) == 32
    local = next(m for m in found if m.local)
    assert covered(here, here, paired(here, here, local, 0.1))[40]


def test_atoms_held_differently_are_not_alike():
    crystal = build_crystal("fcc", 3.6, elements="Cu", repeat=(3, 3, 3))
    movable = np.ones((len(crystal), 3), dtype=bool)
    movable[:, 2] = False
    here = Surroundings(crystal, kinds(crystal), movable, 4.0)
    whole = [
        m
        for m in motions(here, 0, here, 0, 0.1)
        if (paired(here, here, m, 0.1) >= 0).all()
    ]
    assert len(whole) == 16  # z kept or reversed


@pytest.mark.parametrize(
    "options",
    [
        {"prefactor": "harmonic"},
        {"prefactor_radius": 0.0},
        {"parallel": 0},
        {"parallel": 1.5},
        {"reuse_radius": -1.0},
        {"reuse_radius": 4.0},
    ],
)
def test_invalid_options(options):
    given = {"temperature": 300.0, "max_searches": 1, **options}
    with pytest.raises(InvalidParameter):
        kinetic_monte_carlo(umbrellas(), Umbrellas(), steps=1, **given)
    if "reuse_radius" not in options:
        with pytest.raises(InvalidParameter):
            find_events(umbrellas(), Umbrellas(), **given)
