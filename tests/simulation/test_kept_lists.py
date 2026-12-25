# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The neighbor lists that a simulation keeps while its atoms and its box
move: at every step they hold every pair that a new search finds within the
cutoff, with its image, in runs that heat, shear and compress the box hard."""

import numpy as np
import pytest

import mdapy
from mdapy import NeighborList
from mdapy.build import build_crystal
from mdapy.calculators import EAM, Calculator, CalculatorResult
from mdapy.core.threads import num_threads
from mdapy.simulation import MolecularDynamics, minimize
from mdapy.simulation.controls import Deform

from . import processes


def pairs(neighbors, cutoff):
    """The pairs closer than cutoff, (i, j, shift), in rows, in order."""
    near = np.linalg.norm(neighbors.vectors, axis=1) < cutoff
    rows = np.column_stack([neighbors.i, neighbors.j, neighbors.shifts])[near]
    return rows[np.lexsort(rows.T[::-1])]


class Kept:
    """What the lists were at each step."""

    def __init__(self):
        self.steps = self.searches = 0
        self.last = None
        self.boxes = set()

    def see(self, neighbors, matrix):
        self.steps += 1
        self.searches += neighbors.j is not self.last
        self.last = neighbors.j
        self.boxes.add(np.asarray(matrix).tobytes())


def check(kept, system, neighbors, cutoff):
    assert neighbors.system is system and neighbors.fits(system)
    kept.see(neighbors, system.box.matrix)
    fresh = NeighborList.build(system, cutoff)
    np.testing.assert_array_equal(pairs(neighbors, cutoff), pairs(fresh, cutoff))
    # and its distances are those of the atoms now, in the box now
    np.testing.assert_allclose(
        neighbors.distances, np.linalg.norm(neighbors.vectors, axis=1), rtol=1e-14
    )


@pytest.fixture
def kept(monkeypatch):
    """EAM, its lists checked at every computation."""
    seen, compute = Kept(), EAM.compute

    def checked(self, system, properties=("energy", "forces"), *, neighbors=None,
                **options):  # fmt: skip
        check(seen, system, neighbors, self.cutoff)
        return compute(self, system, properties, neighbors=neighbors, **options)

    monkeypatch.setattr(EAM, "compute", checked)
    return seen


def crystal(repeat=5, tilt=0.12, elements="Cu", a=3.615):
    system = build_crystal("fcc", a, elements=elements, repeat=repeat)
    shear = np.eye(3)
    shear[1, 0], shear[2, 0], shear[2, 1] = tilt, -0.7 * tilt, 0.5 * tilt
    return mdapy.System(
        system["positions"] @ shear,
        mdapy.Box(system.box.matrix @ shear),
        elements=elements,
    )


RUNS = {
    "six components": {"ensemble": "npt", "temperature": 2500.0, "barostat": "tri",
                       "pressure": 12.0, "barostat_damping": 0.05},
    "npt": {"ensemble": "npt", "temperature": 2500.0, "pressure": 25.0,
            "barostat_damping": 0.05},
    "deform": {"controls": [Deform(xx=0.6, zz=-0.5, yz=0.7, xz=-0.5, xy=0.8)]},
    "nphug": {"ensemble": "nphug", "pressure": 60.0, "barostat": "z",
              "barostat_damping": 0.05},
    "msst": {"ensemble": "msst", "barostat": "z", "shock_velocity": 70.0},
}  # fmt: skip


def go(system, name, steps, temperature=2500.0):
    md = MolecularDynamics(system, EAM.zhou(["Cu"]), timestep=0.002)
    md.velocities(temperature, seed=3)
    md.run(steps, **RUNS[name])
    return md.system


@pytest.mark.parametrize("name", list(RUNS))
def test_no_pair_is_missed_in_a_violent_run(kept, name):
    system = crystal(tilt=0.0 if name in ("nphug", "msst") else 0.12)
    final = go(system, name, 200)
    strain = np.linalg.inv(system.box.matrix) @ final.box.matrix - np.eye(3)
    assert np.abs(strain).max() > 0.02  # the box went far
    assert kept.steps > 200 and len(kept.boxes) > 150
    # many lists, each for many steps
    assert 4 < kept.searches < kept.steps / 3


class Free(Calculator):
    """Atoms that feel nothing, their lists checked."""

    implemented = ("energy", "forces", "virial")
    elements = None
    cutoff = 4.5

    def __init__(self, wider):
        self._takes_wider_lists = wider
        self.kept = Kept()

    def compute(self, system, properties=("energy", "forces"), *, neighbors=None):
        check(self.kept, system, neighbors, self.cutoff)
        n = len(system)
        return CalculatorResult(
            energy=0.0, forces=np.zeros((n, 3)), virial=np.zeros((3, 3))
        )


@pytest.mark.parametrize("rates", [{"zz": -2.0}, {"xy": 2.0}, {"xx": 1.5, "yz": -1.0}])
def test_the_strain_alone_ends_a_list(rates):
    """Atoms at rest in a box that deforms fast: none leaves its place in the
    box, and the lists are found again for the strain alone."""
    system, free = crystal(6), Free(True)
    steps, dt = 200, 0.001
    md = MolecularDynamics(system, free, timestep=dt)
    md.run(steps, controls=[Deform(**rates)])
    m = np.linalg.inv(system.box.matrix) @ md.system.box.matrix
    s = (md.system["positions"] - md.system.box.origin) @ md.system.box.inverse
    s0 = (system["positions"] - system.box.origin) @ system.box.inverse
    apart = s - s0
    np.testing.assert_allclose(apart - np.round(apart), 0.0, atol=1e-10)
    # a list serves a strain of the skin over its reach
    size = np.linalg.norm(m - np.eye(3))
    least = size / (1.0 / 5.5)
    assert 0.5 * least < free.kept.searches < 3.0 * least + 2
    # and for a calculator that takes the pairs within its cutoff alone
    exact = Free(False)
    MolecularDynamics(system, exact, timestep=dt).run(40, controls=[Deform(**rates)])
    assert exact.kept.steps > 40


class once_list:  # noqa: N801
    """The pairs that a process computes once, as a list to see."""

    def __init__(self, once):
        self.j = once[1]


def watch_the_parts(monkeypatch, size):
    """EAM of many processes, its lists checked at every computation: the
    pairs of the atoms of every process with its atoms and ghosts are those
    of all the atoms in the whole box."""
    split = EAM._split
    seen = [Kept() for _ in range(size)]
    boxes = {}  # of the atoms now, on each process
    dynamics = processes._domain.DomainAtoms.compute
    shared = processes._domain.SharedForces.compute

    def of_dynamics(self, table, box, *args):
        boxes[processes.world().Get_rank()] = box
        return dynamics(self, table, box, *args)

    def of_minimize(self, system, properties):
        boxes[processes.world().Get_rank()] = system.box
        return shared(self, system, properties)

    def checked(self, atoms, properties, neighbors, owned, forward, reverse, ids,
                once=None):  # fmt: skip
        comm = processes.world()
        rank, (_, x, matrix), cutoff = comm.Get_rank(), atoms, self.cutoff
        seen[rank].see(neighbors if once is None else once_list(once), matrix)
        offsets, j, shifts = (
            (neighbors.offsets, neighbors.j, neighbors.shifts) if once is None else once
        )
        i = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
        d = np.linalg.norm(x[j] - x[i] + shifts @ matrix, axis=1)
        near = (d < cutoff) & (i < owned)
        mine = np.column_stack([ids[i[near]], ids[j[near]], np.round(d[near], 8)])
        parts = comm.allgather((ids[:owned], x[:owned], mine))
        if rank == 0:
            order = np.argsort(np.concatenate([p[0] for p in parts]))
            whole = mdapy.System(
                np.concatenate([p[1] for p in parts])[order], boxes[rank]
            )
            np.testing.assert_array_equal(matrix, boxes[rank].matrix)
            fresh = NeighborList.build(whole, cutoff)
            expected = np.column_stack([fresh.i, fresh.j, np.round(fresh.distances, 8)])
            got = np.concatenate([p[2] for p in parts])
            if once is not None:  # each pair from one of its atoms
                got = np.concatenate([got, got[:, [1, 0, 2]]])
            got, expected = (a[np.lexsort(a.T[::-1])] for a in (got, expected))
            assert got.shape == expected.shape
            np.testing.assert_array_equal(got[:, :2], expected[:, :2])
            np.testing.assert_allclose(got[:, 2], expected[:, 2], atol=3e-8)
        return split(
            self, atoms, properties, neighbors, owned, forward, reverse, ids, once
        )

    monkeypatch.setattr(EAM, "_split", checked)
    monkeypatch.setattr(processes._domain.DomainAtoms, "compute", of_dynamics)
    monkeypatch.setattr(processes._domain.SharedForces, "compute", of_minimize)
    return seen


@pytest.mark.parametrize("threads", [1, 2])
@pytest.mark.parametrize("name", ["six components", "deform", "nphug", "msst"])
@pytest.mark.parametrize("size", [2, 4])
def test_no_pair_is_missed_by_many_processes(monkeypatch, name, size, threads):
    shock = name in ("nphug", "msst")
    system = crystal((5, 5, 8) if shock else 6, 0.0 if shock else 0.12)
    seen = watch_the_parts(monkeypatch, size)
    with num_threads(threads):
        processes.run(size, lambda rank: go(system, name, 80), monkeypatch)
    for kept in seen:
        assert kept.steps > 80 and len(kept.boxes) > 60
        assert 1 < kept.searches < kept.steps / 3


def strained(repeat):
    """A crystal pulled and sheared, its atoms shaken, far from its minimum."""
    system = crystal(repeat)
    m = np.array([[1.08, 0.0, 0.0], [0.05, 0.93, 0.0], [-0.04, 0.03, 1.05]])
    shake = np.random.default_rng(6).normal(0, 0.12, (len(system), 3))
    return mdapy.System(
        system["positions"] @ m + shake,
        mdapy.Box(system.box.matrix @ m),
        elements="Cu",
    )


@pytest.mark.parametrize("size", [2, 4])
@pytest.mark.filterwarnings("ignore:the minimization stopped at max_steps")
def test_no_pair_is_missed_by_a_minimization_on_many_processes(monkeypatch, size):
    system = strained(6)
    seen = watch_the_parts(monkeypatch, size)
    processes.run(
        size,
        lambda rank: minimize(
            system, EAM.zhou(["Cu"]), cell="full", pressure=60.0, max_steps=100
        ),
        monkeypatch,
    )
    for kept in seen:
        assert len(kept.boxes) > 40
        assert 2 < kept.searches < kept.steps / 3


@pytest.mark.parametrize("direct", [True, False])
def test_no_pair_is_missed_by_the_beads_of_a_barostat(monkeypatch, direct):
    """The beads of path integrals, each with a list of its own: MDAPY's
    potentials from arrays, others from systems."""
    eam, beads = EAM.zhou(["Cu"]), 4
    seen = {}
    if direct:
        split = EAM._split

        def checked(self, atoms, properties, neighbors, *rest, **options):
            _, x, matrix = atoms
            system = mdapy.System(np.array(x), mdapy.Box(matrix))
            given = NeighborList(
                system,
                neighbors.cutoff,
                neighbors.offsets,
                neighbors.j,
                neighbors.shifts,
                None,
            )
            step = sum(kept.steps for kept in seen.values())
            check(seen.setdefault(step % beads, Kept()), system, given, self.cutoff)
            return split(self, atoms, properties, neighbors, *rest, **options)

        monkeypatch.setattr(EAM, "_split", checked)
    else:
        compute = EAM.compute

        def whole(self, system, properties=("energy", "forces"), *, neighbors=None,
                  **options):  # fmt: skip
            step = sum(kept.steps for kept in seen.values())
            check(seen.setdefault(step % beads, Kept()), system, neighbors, self.cutoff)
            return compute(self, system, properties, neighbors=neighbors, **options)

        monkeypatch.setattr(EAM, "_split", None)
        monkeypatch.setattr(EAM, "compute", whole)
    system = crystal(4, tilt=0.0)
    md = MolecularDynamics(system, eam, timestep=0.002, beads=beads)
    md.velocities(1500, seed=1)
    md.run(150, ensemble="npt", thermostat="langevin", temperature=1500, seed=2,
           pressure=25.0, barostat="iso", barostat_damping=0.05)  # fmt: skip
    assert abs(md.system.box.volume / system.box.volume - 1.0) > 0.05
    assert len(seen) == beads
    for kept in seen.values():
        assert kept.steps > 150 and len(kept.boxes) > 140
        assert 2 < kept.searches < kept.steps / 3


def test_a_minimization_with_its_cell(kept):
    minimize(strained(4), EAM.zhou(["Cu"]), cell="full", max_steps=150)
    assert len(kept.boxes) > 20 and kept.searches < kept.steps / 2


# -- the rule ------------------------------------------------------------------


def test_the_rule_at_its_limit():
    """Two atoms just beyond the reach of a list, brought together by the box
    along the vector between them and by their own motion: when they are
    within the cutoff the list is not kept, and just before it may be."""
    cutoff, skin = 4.0, 1.0
    rng = np.random.default_rng(8)
    reach = cutoff + skin
    for share in (0.0, 0.3, 0.7, 1.0):  # of the skin, by the strain
        for _ in range(20):
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            matrix = np.diag([30.0, 32.0, 31.0]) + rng.uniform(-3, 3, (3, 3))
            x = np.array([[1.0, 2.0, 3.0], [0, 0, 0]])
            x[1] = x[0] + reach * (1 + 1e-9) * axis
            old = mdapy.System(x, mdapy.Box(matrix))
            wide = NeighborList.build(old, reach)
            assert len(wide) == 0
            for scale, lost in ((0.999, False), (1.001, True)):
                strain = share * skin / reach * scale
                m = np.eye(3) - strain * np.outer(axis, axis)
                y = x @ m
                step = 0.5 * (1.0 - share) * skin * scale * axis
                y += [step, -step]
                now = mdapy.System(y, mdapy.Box(matrix @ m))
                within = len(NeighborList.build(now, cutoff)) > 0
                assert within == lost
                assert (wide._reuse(now, cutoff) is None) == lost


@pytest.mark.parametrize("pbc", [True, (True, False, True), False])
def test_any_strain_and_motion(pbc):
    rng = np.random.default_rng(4)
    cutoff, reach = 3.0, 3.8
    served = refused = 0
    for _ in range(60):
        matrix = np.diag([11.0, 9.0, 10.0]) + rng.uniform(-2, 2, (3, 3))
        x = rng.random((150, 3)) @ matrix
        old = mdapy.System(x, mdapy.Box(matrix, origin=rng.normal(size=3), pbc=pbc))
        wide = NeighborList.build(old, reach)
        for size in rng.uniform(0.0, 0.12, 5):
            m = np.eye(3) + size * rng.uniform(-1, 1, (3, 3))
            lo = old.box.origin + rng.normal(size=3)  # the box taken elsewhere
            y = (x - old.box.origin) @ m + lo + size * rng.uniform(-1, 1, x.shape)
            now = mdapy.System(y, mdapy.Box(matrix @ m, origin=lo, pbc=pbc))
            for kept in (wide._reuse(now, cutoff), wide._follow(now, cutoff)):
                if kept is None:
                    refused += 1
                    continue
                served += 1
                fresh = NeighborList.build(now, cutoff)
                np.testing.assert_array_equal(pairs(kept, cutoff), pairs(fresh, cutoff))
    assert served > 50 and refused > 50


def test_what_ends_a_list_at_once():
    system = crystal(5)
    wide = NeighborList.build(system, 5.0)
    assert wide._reuse(system, 4.0) is not None
    # an atom wrapped into the box on its other side
    x = np.array(system["positions"])
    x[7] += system.box.matrix[1]
    assert wide._reuse(system.with_columns(positions=x), 4.0) is None
    # a tilt flipped by a box vector: the same lattice, other images
    flipped = system.box.matrix.copy()
    flipped[1] -= flipped[0]
    assert wide._reuse(system.with_box(mdapy.Box(flipped)), 4.0) is None
    # a direction no longer periodic, a position that is not a number
    pbc = mdapy.Box(system.box.matrix, pbc=(True, True, False))
    assert wide._reuse(system.with_box(pbc), 4.0) is None


def test_an_analysis_of_a_kept_list_leaves_the_others():
    """A list that reuses the pairs of another, sorted: with its own
    distances, and the other as it was."""
    system = crystal(5)
    wide = NeighborList.build(system, 5.0)
    before = wide.j.copy(), wide.distances.copy()
    rng = np.random.default_rng(1)
    m = np.eye(3) * 1.01
    now = mdapy.System(
        system["positions"] @ m + rng.normal(0, 0.03, (len(system), 3)),
        mdapy.Box(system.box.matrix @ m),
    )
    kept = wide._reuse(now, 4.0)
    kept._put_nearest_first(12)
    np.testing.assert_allclose(
        kept.distances, np.linalg.norm(kept.vectors, axis=1), rtol=1e-14
    )
    assert all(
        (np.diff(kept.distances[o : o + 12]) >= 0).all() for o in kept.offsets[:-1]
    )
    np.testing.assert_array_equal(wide.j, before[0])
    np.testing.assert_array_equal(wide.distances, before[1])
    # and the other sorted, whose pairs the list has: those stay as they are
    again = wide._reuse(now, 4.0)
    order, distances = again.j.copy(), again.distances.copy()
    wide._put_nearest_first(12)
    np.testing.assert_array_equal(again.j, order)
    np.testing.assert_array_equal(again.distances, distances)
    np.testing.assert_allclose(
        distances, np.linalg.norm(again.vectors, axis=1), rtol=1e-14
    )
    np.testing.assert_allclose(
        wide.distances, np.linalg.norm(wide.vectors, axis=1), rtol=1e-14
    )
